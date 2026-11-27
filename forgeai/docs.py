"""Document loading and chunking.

Supported: .pdf (pypdf), .md/.txt, .csv/.tsv, .docx (python-docx, optional),
.html/.htm (tag-stripped), .json (pretty-printed text).
Chunk strategies: "heading" (section-aware packing), "fixed" (sentence windows),
and CSV files are always chunked one row per chunk ("row").
"""
from __future__ import annotations

import csv
import io
import json
import logging
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .textutil import sha, split_sentences

log = logging.getLogger("forgeai.docs")

SUPPORTED = {".pdf", ".md", ".txt", ".csv", ".tsv", ".docx", ".html", ".htm", ".json"}


@dataclass
class Document:
    name: str
    path: str
    kind: str
    text: str
    pages: list[str] = field(default_factory=list)
    rows: list[dict] = field(default_factory=list)
    columns: list[str] = field(default_factory=list)
    sha: str = ""

    @property
    def is_table(self) -> bool:
        return self.kind == "csv"


@dataclass
class Chunk:
    id: str
    doc: str
    text: str
    heading: str = ""
    page: int | None = None
    kind: str = "text"

    def to_dict(self) -> dict:
        return asdict(self)

    def cite_label(self) -> str:
        loc = f", section: {self.heading}" if self.heading else ""
        loc += f", page {self.page}" if self.page else ""
        return f"{self.doc}{loc}"


# ---------------------------------------------------------------- loading

def _read_pdf(path: Path) -> list[str]:
    from pypdf import PdfReader
    reader = PdfReader(str(path))
    return [(p.extract_text() or "") for p in reader.pages]


def _read_docx(path: Path) -> str:
    try:
        import docx  # python-docx
    except ImportError as e:
        raise RuntimeError("python-docx is required for .docx files: pip install python-docx") from e
    d = docx.Document(str(path))
    lines = []
    for p in d.paragraphs:
        style = (p.style.name or "").lower() if p.style is not None else ""
        lines.append(("# " + p.text) if style.startswith("heading") and p.text.strip() else p.text)
    for t in d.tables:
        for row in t.rows:
            lines.append(" | ".join(c.text.strip() for c in row.cells))
    return "\n".join(lines)


def _read_csv(path: Path) -> tuple[list[str], list[dict]]:
    raw = path.read_text(encoding="utf-8-sig", errors="replace")
    try:
        dialect = csv.Sniffer().sniff(raw[:4096], delimiters=",;\t|")
    except csv.Error:
        dialect = csv.excel_tab if path.suffix == ".tsv" else csv.excel
    reader = csv.DictReader(io.StringIO(raw), dialect=dialect)
    rows = [{(k or "").strip(): (v or "").strip() for k, v in r.items() if k} for r in reader]
    return [c.strip() for c in (reader.fieldnames or []) if c], rows


def load_document(path: Path) -> Document | None:
    ext = path.suffix.lower()
    if ext not in SUPPORTED:
        log.warning("Skipping unsupported file: %s", path.name)
        return None
    pages: list[str] = []
    rows: list[dict] = []
    cols: list[str] = []
    if ext == ".pdf":
        pages = _read_pdf(path)
        text, kind = "\n\n".join(pages), "pdf"
        if len(text.strip()) < 20:
            log.warning("%s has almost no extractable text (scanned PDF?). OCR is not supported.", path.name)
    elif ext in (".csv", ".tsv"):
        cols, rows = _read_csv(path)
        text = "\n".join("; ".join(f"{c}: {r.get(c, '')}" for c in cols) for r in rows)
        kind = "csv"
    elif ext == ".docx":
        text, kind = _read_docx(path), "docx"
    elif ext in (".html", ".htm"):
        raw = path.read_text(encoding="utf-8", errors="replace")
        raw = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", raw, flags=re.S | re.I)
        raw = re.sub(r"<h[1-6][^>]*>", "\n# ", raw, flags=re.I)
        raw = re.sub(r"<br\s*/?>|</p>|</li>|</h[1-6]>", "\n", raw, flags=re.I)
        text, kind = re.sub(r"<[^>]+>", " ", raw), "html"
    elif ext == ".json":
        text, kind = json.dumps(json.loads(path.read_text(encoding="utf-8")), indent=1), "json"
    else:
        text, kind = path.read_text(encoding="utf-8", errors="replace"), ext.lstrip(".")
    # Hash the extracted CONTENT, not the file bytes: PDF generators embed timestamps/IDs,
    # so byte hashes would report unchanged documents as "changed" in regression mode.
    return Document(name=path.name, path=str(path), kind=kind, text=text, pages=pages, rows=rows,
                    columns=cols, sha=sha(" ".join(text.split()), 16))


def load_folder(folder: str | Path) -> list[Document]:
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"document folder not found: {folder}")
    docs = []
    for p in sorted(folder.rglob("*")):
        if p.is_file() and not p.name.startswith("."):
            d = load_document(p)
            if d is not None:
                d.name = str(p.relative_to(folder)).replace("\\", "/")
                docs.append(d)
    if not docs:
        raise ValueError(f"no supported documents in {folder} (supported: {sorted(SUPPORTED)})")
    return docs


def doc_hashes(docs: list[Document]) -> dict[str, str]:
    return {d.name: d.sha for d in docs}


# ---------------------------------------------------------------- headings

_NUMBERED = re.compile(r"^(?:section|article|part|chapter|clause)?\s*\d+(?:\.\d+)*\.?\s+[A-Za-z]", re.I)


def is_heading(line: str) -> bool:
    s = line.strip()
    if not s or len(s) > 90:
        return False
    if s.startswith("#"):
        return True
    if s.endswith((".", ",", ";", ":")) and not _NUMBERED.match(s):
        return False
    words = s.split()
    if _NUMBERED.match(s) and len(words) <= 10:
        return True
    letters = [c for c in s if c.isalpha()]
    if len(letters) >= 4 and all(c.isupper() for c in letters) and len(words) <= 10:
        return True
    caps = sum(1 for w in words if w[:1].isupper())
    return 1 <= len(words) <= 7 and caps / len(words) >= 0.75 and not s.endswith("?") and \
        not re.search(r"\d{2,}", s)


def split_sections(doc: Document) -> list[tuple[str, str, int | None]]:
    """[(heading, body, page)] — page is 1-based for PDFs."""
    page_texts = doc.pages if doc.pages else [doc.text]
    sections: list[tuple[str, list[str], int | None]] = []
    heading, buf, start_page = "", [], 1 if doc.pages else None
    for pno, ptext in enumerate(page_texts, start=1):
        for line in ptext.splitlines():
            if is_heading(line):
                if any(b.strip() for b in buf):
                    sections.append((heading, buf, start_page))
                heading = line.strip().lstrip("#").strip()
                buf, start_page = [], (pno if doc.pages else None)
            else:
                buf.append(line)
        buf.append("")
    if any(b.strip() for b in buf):
        sections.append((heading, buf, start_page))
    return [(h, "\n".join(b).strip(), p) for h, b, p in sections]


def _paragraphs(text: str) -> list[str]:
    # PDF extraction often loses blank lines; split on blank lines, then on sentence ends.
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    out = []
    for p in paras:
        p = re.sub(r"(?<![.:;!?])\n(?!\s*[-•*\d])", " ", p)   # re-flow wrapped lines
        out.append(p)
    return out


def _pack(units: list[str], size: int, overlap: int) -> list[str]:
    chunks, cur = [], ""
    for u in units:
        if len(u) > size:   # very long paragraph -> split by sentences
            for s in split_sentences(u):
                if len(cur) + len(s) + 1 > size and cur:
                    chunks.append(cur.strip())
                    cur = cur[-overlap:] if overlap else ""
                cur += " " + s
            continue
        if len(cur) + len(u) + 1 > size and cur:
            chunks.append(cur.strip())
            cur = cur[-overlap:] if overlap else ""
        cur += "\n" + u
    if cur.strip():
        chunks.append(cur.strip())
    return chunks


def chunk_documents(docs: list[Document], strategy: str = "heading", size: int = 1200,
                    overlap: int = 150) -> list[Chunk]:
    size = max(300, int(size))
    overlap = max(0, min(int(overlap), size // 3))
    chunks: list[Chunk] = []
    for d in docs:
        if d.is_table:
            for i, r in enumerate(d.rows):
                body = "; ".join(f"{c}: {r.get(c, '')}" for c in d.columns)
                chunks.append(Chunk(id=f"{d.name}#r{i + 1}", doc=d.name, text=f"[{d.name} row {i + 1}] {body}",
                                    heading=f"row {i + 1}", kind="row"))
            continue
        if strategy == "fixed":
            pieces = _pack(split_sentences(d.text), size, overlap)
            for i, t in enumerate(pieces):
                chunks.append(Chunk(id=f"{d.name}#{i + 1}", doc=d.name, text=t))
            continue
        n = 0
        for heading, body, page in split_sections(d):
            for t in _pack(_paragraphs(body), size, overlap):
                n += 1
                prefix = f"[{heading}] " if heading else ""
                chunks.append(Chunk(id=f"{d.name}#{n}", doc=d.name, text=prefix + t, heading=heading,
                                    page=page))
    return chunks


def inventory(docs: list[Document]) -> list[dict]:
    inv = []
    for d in docs:
        entry = {"name": d.name, "kind": d.kind, "chars": len(d.text)}
        if d.pages:
            entry["pages"] = len(d.pages)
        if d.is_table:
            entry.update({"columns": d.columns, "rows": len(d.rows), "sample_rows": d.rows[:3]})
        else:
            entry["headings"] = [h for h, _, _ in split_sections(d) if h][:20]
        inv.append(entry)
    return inv
