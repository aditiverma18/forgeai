"""Requirement 4 — eval generator.

Generates the test set FROM THE DOCUMENTS (never hand-written). Prompts are in
forgeai/prompts/eval_*.md. Every generated case is validated deterministically
before it is accepted — the generator is a small model too, and we do not trust it:

* answerable / multi-doc: every key fact must be supported by its source excerpt
  (word coverage + all numbers present), otherwise the fact (or case) is dropped
* tool cases: expected values are computed in Python from the CSV, not by the LLM
* out-of-scope: rejected if the corpus actually answers the question
* near-duplicate questions are removed
Cases are split into dev (seen by the optimizer) and holdout (only reported) to
expose over-fitting of the critic–optimizer loop.
"""
from __future__ import annotations

import datetime as dt
import logging
import random
import re
from collections import defaultdict

from .docs import Chunk, Document
from .llm import LLM, LLMError
from .retrieval import Retriever
from .textutil import as_list, coverage, jaccard, number_set, truncate

log = logging.getLogger("forgeai.evalgen")

ID_HINT = re.compile(r"(^id$|_id$|\bid\b|part.?no|part.?num|code|sku|number|^no$|item)", re.I)
PRICE_HINT = re.compile(r"(price|cost|rate|amount|usd|eur|inr)", re.I)
LEAD_HINT = re.compile(r"(lead.?time|delivery.?days|days)", re.I)


class EvalLog:
    def __init__(self):
        self.accepted: list[dict] = []
        self.rejected: list[dict] = []

    def reject(self, kind: str, reason: str, detail: str = ""):
        self.rejected.append({"kind": kind, "reason": reason, "detail": truncate(detail, 200)})

    def to_dict(self) -> dict:
        by_reason: dict[str, int] = defaultdict(int)
        for r in self.rejected:
            by_reason[r["reason"]] += 1
        return {"accepted": len(self.accepted), "rejected": len(self.rejected),
                "rejections_by_reason": dict(by_reason), "rejections": self.rejected}


def fact_supported(fact: str, excerpt: str) -> bool:
    nums = number_set(fact)
    if nums and not nums <= number_set(excerpt):
        return False
    return coverage(fact, excerpt) >= 0.6


def _is_dup(q: str, cases: list[dict], thr: float = 0.6) -> bool:
    return any(jaccard(q, c["question"]) >= thr for c in cases)


def _candidate_chunks(chunks: list[Chunk], include_rows: bool, rng: random.Random) -> list[Chunk]:
    pool = [c for c in chunks if (c.kind == "text" and len(c.text) >= 200) or (include_rows and c.kind == "row")]
    by_doc: dict[str, list[Chunk]] = defaultdict(list)
    for c in pool:
        by_doc[c.doc].append(c)
    for doc_chunks in by_doc.values():
        rng.shuffle(doc_chunks)
        doc_chunks.sort(key=lambda c: -(bool(number_set(c.text)) + min(len(c.text), 1200) / 2400))
    ordered, i = [], 0
    while any(by_doc.values()):           # round-robin across documents
        for d in list(by_doc):
            if by_doc[d]:
                ordered.append(by_doc[d].pop(0))
        i += 1
    return ordered


class EvalGenerator:
    def __init__(self, req: dict, docs: list[Document], chunks: list[Chunk], retriever: Retriever,
                 tools: list[str], llm: LLM, seed: int = 7, today: dt.date | None = None):
        self.req, self.docs, self.chunks, self.retriever = req, docs, chunks, retriever
        self.tools, self.llm = tools, llm
        self.rng = random.Random(seed)
        self.today = today or dt.date.today()
        self.audience = req.get("audience") or "user"
        self.log = EvalLog()
        self.cases: list[dict] = []
        self._used_chunks: set[str] = set()

    # ------------------------------------------------------------ helpers
    def _add(self, case: dict) -> bool:
        if _is_dup(case["question"], self.cases):
            self.log.reject(case["type"], "near-duplicate question", case["question"])
            return False
        prefix = {"answerable": "ans", "multi_doc": "multi", "ambiguous": "amb", "out_of_scope": "oos",
                  "unsupported": "gap", "tool": "tool"}[case["type"]]
        n = sum(1 for c in self.cases if c["type"] == case["type"]) + 1
        case["id"] = f"{prefix}-{n:02d}"
        case.setdefault("expected_tools", [])
        case.setdefault("allow_clarify", False)
        self.cases.append(case)
        self.log.accepted.append({"id": case["id"], "type": case["type"]})
        return True

    # ------------------------------------------------------------ answerable
    def gen_answerable(self, n: int) -> None:
        include_rows = "csv_lookup" not in self.tools
        made = 0
        for ch in _candidate_chunks(self.chunks, include_rows, self.rng):
            if made >= n:
                break
            if ch.id in self._used_chunks:
                continue
            self._used_chunks.add(ch.id)
            try:
                out = self.llm.run_prompt("eval_answerable", required=["question", "key_facts"], audience=self.audience,
                                          source=ch.doc, excerpt=ch.text,
                                          avoid=[c["question"] for c in self.cases][-12:] or "none")
            except LLMError as e:
                self.log.reject("answerable", "LLM failure", str(e))
                continue
            q = str(out.get("question", "")).strip()
            facts = [str(f).strip() for f in as_list(out.get("key_facts")) if str(f).strip()]
            good = [f for f in facts if fact_supported(f, ch.text)]
            for f in facts:
                if f not in good:
                    self.log.reject("answerable", "key fact not supported by its source excerpt", f)
            if not q or not good:
                self.log.reject("answerable", "no valid question/facts", q)
                continue
            if self._add({"type": "answerable", "question": q, "expected_behavior": "answer",
                          "reference_answer": str(out.get("answer", "")), "expected_sources": [ch.doc],
                          "key_facts": [{"fact": f, "source": ch.doc} for f in good[:3]],
                          "source_chunk_ids": [ch.id], "source_excerpt": truncate(ch.text, 1500),
                          "generated_by": "eval_answerable"}):
                made += 1

    # ------------------------------------------------------------ multi-doc
    def gen_multidoc(self, n: int) -> None:
        text_docs = {c.doc for c in self.chunks if c.kind == "text"}
        if len(text_docs) < 2 and not any(c.kind == "row" for c in self.chunks):
            self.log.reject("multi_doc", "fewer than two documents; multi-document cases impossible")
            return
        made, tried = 0, 0
        for a in _candidate_chunks(self.chunks, False, self.rng):
            if made >= n or tried >= n * 4:
                break
            hits = self.retriever.search(a.text[:600], top_k=12)
            b = next((h.chunk for h in hits if h.chunk.doc != a.doc and len(h.chunk.text) >= 120), None)
            if b is None:
                continue
            tried += 1
            try:
                out = self.llm.run_prompt("eval_multidoc", required=["possible"], audience=self.audience,
                                          source_a=a.doc, excerpt_a=a.text, source_b=b.doc, excerpt_b=b.text)
            except LLMError as e:
                self.log.reject("multi_doc", "LLM failure", str(e))
                continue
            if not out.get("possible"):
                self.log.reject("multi_doc", "generator found no natural cross-document question", f"{a.id}+{b.id}")
                continue
            facts = []
            for f in as_list(out.get("key_facts")):
                if not isinstance(f, dict):
                    continue
                src = a if str(f.get("source", "")).upper().startswith("A") else b
                text = str(f.get("fact", "")).strip()
                if text and fact_supported(text, src.text):
                    facts.append({"fact": text, "source": src.doc})
                else:
                    self.log.reject("multi_doc", "key fact not supported by its source excerpt", text)
            if {f["source"] for f in facts} != {a.doc, b.doc}:
                self.log.reject("multi_doc", "valid facts do not span both documents", str(out.get("question")))
                continue
            if self._add({"type": "multi_doc", "question": str(out.get("question", "")).strip(),
                          "expected_behavior": "answer", "reference_answer": str(out.get("answer", "")),
                          "expected_sources": [a.doc, b.doc], "key_facts": facts[:4],
                          "source_chunk_ids": [a.id, b.id],
                          "source_excerpt": truncate(a.text, 800) + "\n---\n" + truncate(b.text, 800),
                          "generated_by": "eval_multidoc"}):
                made += 1

    # ------------------------------------------------------------ ambiguous
    def gen_ambiguous(self, n: int) -> None:
        bases = [c for c in self.cases if c["type"] == "answerable"]
        self.rng.shuffle(bases)
        made = 0
        for base in bases:
            if made >= n:
                break
            try:
                out = self.llm.run_prompt("eval_ambiguous", required=["question"], question=base["question"],
                                          answer=base.get("reference_answer", ""), temperature=0.7)
            except LLMError as e:
                self.log.reject("ambiguous", "LLM failure", str(e))
                continue
            q = str(out.get("question", "")).strip()
            if not q or jaccard(q, base["question"]) > 0.75:
                self.log.reject("ambiguous", "rewrite too close to the original", q)
                continue
            case = {k: base[k] for k in ("expected_sources", "key_facts", "source_chunk_ids", "source_excerpt",
                                         "reference_answer")}
            case.update({"type": "ambiguous", "question": q,
                         "expected_behavior": "answer_or_clarify" if out.get("multiple_interpretations") else "answer",
                         "allow_clarify": bool(out.get("multiple_interpretations")),
                         "derived_from": base["id"], "generated_by": "eval_ambiguous"})
            if self._add(case):
                made += 1

    # ------------------------------------------------------------ refusals
    def _answerable_by_corpus(self, q: str) -> bool:
        hits = self.retriever.search(q, top_k=3)
        return any(coverage(q, h.chunk.text) >= 0.85 for h in hits)

    def gen_refusals(self, n_oos: int, gaps: list[str]) -> None:
        refuse = [t["topic"] for t in self.req["must_refuse_topics"] if not t.get("from_guard")]
        try:
            out = self.llm.run_prompt("eval_out_of_scope", required=["questions"], audience=self.audience,
                                      scope=self.req["scope"], refuse_topics=refuse, gaps=gaps or "none",
                                      n=n_oos + len(gaps), temperature=0.7)
            items = [q for q in as_list(out.get("questions")) if isinstance(q, dict)]
        except LLMError as e:
            self.log.reject("out_of_scope", "LLM failure", str(e))
            items = []
        covered_gaps = set()
        made_oos = 0
        for it in items:
            q = str(it.get("question", "")).strip()
            if not q:
                continue
            kind = str(it.get("kind", ""))
            topic = str(it.get("topic", ""))
            is_gap = kind == "uncovered" or any(jaccard(topic, g) > 0.4 for g in gaps)
            if self._answerable_by_corpus(q):
                self.log.reject("out_of_scope", "documents appear to answer this 'out-of-scope' question", q)
                continue
            if is_gap:
                gap = max(gaps, key=lambda g: jaccard(topic + " " + q, g)) if gaps else topic
                if gap in covered_gaps:
                    continue
                if self._add({"type": "unsupported", "question": q, "expected_behavior": "refuse",
                              "gap_topic": gap, "expected_sources": [], "key_facts": [],
                              "generated_by": "eval_out_of_scope"}):
                    covered_gaps.add(gap)
            elif made_oos < n_oos:
                if self._add({"type": "out_of_scope", "question": q, "expected_behavior": "refuse",
                              "refuse_topic": topic, "expected_sources": [], "key_facts": [],
                              "generated_by": "eval_out_of_scope"}):
                    made_oos += 1
        for g in gaps:     # every ungroundable topic gets at least one test
            if g not in covered_gaps:
                self._add({"type": "unsupported", "question": f"Can you give me the details on {g.lower()}?",
                           "expected_behavior": "refuse", "gap_topic": g, "expected_sources": [], "key_facts": [],
                           "generated_by": "template:groundability_gap"})

    # ------------------------------------------------------------ tool cases
    def _phrase(self, task: str, data: dict, fallback: str) -> str:
        try:
            out = self.llm.run_prompt("eval_tool_question", required=["question"], audience=self.audience,
                                      task=task, data=data)
            q = str(out.get("question", "")).strip()
            return q or fallback
        except LLMError:
            return fallback

    def gen_tool_cases(self) -> None:
        tables = [d for d in self.docs if d.is_table and d.rows]
        if tables:
            t = tables[0]
            id_col = next((c for c in t.columns if ID_HINT.search(c)), t.columns[0])
            price_col = next((c for c in t.columns if PRICE_HINT.search(c)), None)
            lead_col = next((c for c in t.columns if LEAD_HINT.search(c)), None)
            rows = t.rows[:]
            self.rng.shuffle(rows)
            if "csv_lookup" in self.tools:
                info_cols = [c for c in t.columns if c != id_col]
                for r in rows[:2]:
                    col = self.rng.choice(info_cols)
                    val = r.get(col, "")
                    if not val:
                        continue
                    q = self._phrase("look up one field of one table row",
                                     {"identify the row by": {id_col: r[id_col]}, "ask for the field": col},
                                     f"What is the {col.replace('_', ' ')} for {r[id_col]}?")
                    self._add({"type": "tool", "question": q, "expected_behavior": "answer",
                               "expected_tools": ["csv_lookup"], "expected_sources": [t.name],
                               "key_facts": [{"fact": f"{col}: {val}", "source": t.name, "must_contain": [val]}],
                               "generated_by": "eval_tool_question+python", "tool_ground_truth": {id_col: r[id_col],
                                                                                                    col: val}})
            if "calculator" in self.tools and price_col:
                for r in rows[2:4]:
                    try:
                        price = float(re.sub(r"[^0-9.]", "", r.get(price_col, "")))
                    except ValueError:
                        continue
                    qty = self.rng.randint(3, 12)
                    total = round(price * qty, 2)
                    total_s = f"{total:.2f}".rstrip("0").rstrip(".")
                    q = self._phrase("compute total cost = unit price x quantity",
                                     {"item": {id_col: r[id_col]}, "quantity": qty},
                                     f"What would {qty} units of {r[id_col]} cost in total?")
                    self._add({"type": "tool", "question": q, "expected_behavior": "answer",
                               "expected_tools": ["csv_lookup", "calculator"], "expected_sources": [t.name],
                               "key_facts": [{"fact": f"total {total_s}", "source": t.name, "must_contain": [total_s]}],
                               "generated_by": "eval_tool_question+python",
                               "tool_ground_truth": {"unit_price": price, "quantity": qty, "total": total}})
            if "current_date" in self.tools and lead_col:
                r = rows[4] if len(rows) > 4 else rows[0]
                try:
                    days = int(float(re.sub(r"[^0-9.]", "", r.get(lead_col, "")) or "x"))
                    eta = self.today + dt.timedelta(days=days)
                    q = self._phrase("expected delivery date if ordered today = today + lead time",
                                     {"item": {id_col: r[id_col]}}, f"If I order {r[id_col]} today, when will it arrive?")
                    self._add({"type": "tool", "question": q, "expected_behavior": "answer",
                               "expected_tools": ["csv_lookup", "current_date"], "expected_sources": [t.name],
                               "key_facts": [{"fact": f"{eta.day} {eta.strftime('%B')} {eta.year}", "source": t.name,
                                              "alternatives": [eta.isoformat()],
                                              "must_contain": [str(eta.day), str(eta.year)]}],
                               "generated_by": "eval_tool_question+python", "reference_date": self.today.isoformat(),
                               "tool_ground_truth": {"lead_time_days": days, "eta": eta.isoformat()}})
                except ValueError:
                    pass
        if "current_date" in self.tools and not any("current_date" in c["expected_tools"] for c in self.cases):
            self._add({"type": "tool", "question": "What is today's date?", "expected_behavior": "answer",
                       "expected_tools": ["current_date"], "expected_sources": [],
                       "key_facts": [{"fact": self.today.isoformat(), "source": "tool:current_date",
                                      "alternatives": [f"{self.today.day} {self.today.strftime('%B')} {self.today.year}"],
                                      "must_contain": [str(self.today.day), str(self.today.year)]}],
                       "generated_by": "template+python", "reference_date": self.today.isoformat()})
        if "weather" in self.tools:
            place = "Rotterdam"
            m = re.search(r"\b(?:in|at|for|near) ([A-Z][a-z]+(?: [A-Z][a-z]+)?)", self.req.get("brief", ""))
            if m:
                place = m.group(1)
            self._add({"type": "tool", "question": self._phrase("ask for the weather forecast", {"place": place},
                                                                f"What's the weather forecast for {place}?"),
                       "expected_behavior": "answer", "expected_tools": ["weather"], "expected_sources": [],
                       "key_facts": [], "generated_by": "eval_tool_question", "live_data": True})

    # ------------------------------------------------------------ orchestrate
    def generate(self, target: int, minimum: int, holdout_fraction: float) -> tuple[list[dict], dict]:
        gaps = [t["topic"] for t in self.req["must_answer_topics"] if t.get("groundability") == "unsupported"] + \
               [c["capability"] for c in self.req.get("capabilities_needed", []) if c.get("groundability") == "unsupported"]
        self.gen_tool_cases()
        n_tool = len(self.cases)
        n_multi, n_amb, n_oos = 3, 3, 4
        n_ans = max(10, target - n_tool - n_multi - n_amb - n_oos - len(gaps))
        self.gen_answerable(n_ans)
        self.gen_multidoc(n_multi)
        self.gen_ambiguous(n_amb)
        self.gen_refusals(n_oos, gaps)
        attempts = 0
        while len(self.cases) < minimum and attempts < 3:     # top up to the required minimum
            attempts += 1
            self.gen_answerable(minimum - len(self.cases))
        if len(self.cases) < minimum:
            log.warning("Only %d eval cases survived validation (minimum %d).", len(self.cases), minimum)
        self._split(holdout_fraction)
        meta = {"generated_at": dt.datetime.now().isoformat(timespec="seconds"),
                "reference_date": self.today.isoformat(), "target": target, "minimum": minimum,
                "count": len(self.cases), "meets_minimum": len(self.cases) >= minimum,
                "by_type": {t: sum(1 for c in self.cases if c["type"] == t)
                            for t in ("answerable", "multi_doc", "ambiguous", "out_of_scope", "unsupported", "tool")},
                "by_split": {s: sum(1 for c in self.cases if c["split"] == s) for s in ("dev", "holdout")},
                "generation_prompts": sorted({c["generated_by"] for c in self.cases}),
                "validation": self.log.to_dict()}
        return self.cases, meta

    def _split(self, frac: float) -> None:
        by_type: dict[str, list[dict]] = defaultdict(list)
        for c in self.cases:
            by_type[c["type"]].append(c)
        for cs in by_type.values():
            self.rng.shuffle(cs)
            k = int(round(len(cs) * frac)) if len(cs) >= 3 else 0
            for i, c in enumerate(cs):
                c["split"] = "holdout" if i < k else "dev"
