"""Render the LLM-synthesized demo sources (demos/sources/**) into the document
folders the factory consumes:

  demos/hr_policy/docs/       3 HR policy PDFs
  demos/hr_policy/docs_v2/    same, with a changed leave policy (for regression mode)
  demos/ship_spares/docs/     catalogue CSV + 2 supplier/procedure PDFs

Synthesis prompts used to write the sources: demos/SYNTHESIS_PROMPTS.md
Requires: reportlab  (pip install reportlab)
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "demos" / "sources"


def md_to_pdf(md_path: Path, pdf_path: Path, replacements: dict[str, str] | None = None) -> None:
    text = md_path.read_text(encoding="utf-8")
    for old, new in (replacements or {}).items():
        if old not in text:
            sys.exit(f"replacement target not found in {md_path.name}: {old!r}")
        text = text.replace(old, new)
    styles = getSampleStyleSheet()
    story = []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            story.append(Spacer(1, 4))
        elif s.startswith("# "):
            story += [Paragraph(escape(s[2:]), styles["Title"]), Spacer(1, 6)]
        elif s.startswith("## "):
            story += [Spacer(1, 6), Paragraph(escape(s[3:]), styles["Heading2"])]
        else:
            story.append(Paragraph(escape(s), styles["BodyText"]))
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    SimpleDocTemplate(str(pdf_path), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                      topMargin=2 * cm, bottomMargin=2 * cm, title=md_path.stem).build(story)


def main() -> None:
    hr_src, sp_src = SRC / "hr_policy", SRC / "ship_spares"
    hr_out, hr_v2, sp_out = (ROOT / "demos" / "hr_policy" / "docs", ROOT / "demos" / "hr_policy" / "docs_v2",
                             ROOT / "demos" / "ship_spares" / "docs")
    for d in (hr_out, hr_v2, sp_out):
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
    for md in sorted(hr_src.glob("*.md")):
        md_to_pdf(md, hr_out / f"{md.stem}.pdf")
    # Regression scenario: HR revises the leave policy (entitlement and carry-forward change).
    changes = {"leave_policy": {
        "Confirmed employees are entitled to 24 working days": "Confirmed employees are entitled to 26 working days",
        "A maximum of 10 days of unused annual leave": "A maximum of 15 days of unused annual leave",
        "Version 4.1 · Effective 1 April 2026": "Version 5.0 · Effective 1 January 2027"}}
    for md in sorted(hr_src.glob("*.md")):
        md_to_pdf(md, hr_v2 / f"{md.stem}.pdf", changes.get(md.stem))
    for md in sorted(sp_src.glob("*.md")):
        md_to_pdf(md, sp_out / f"{md.stem}.pdf")
    shutil.copy(sp_src / "spares_catalogue.csv", sp_out / "spares_catalogue.csv")
    for d in (hr_out, hr_v2, sp_out):
        print(d.relative_to(ROOT), "->", ", ".join(p.name for p in sorted(d.iterdir())))


if __name__ == "__main__":
    main()
