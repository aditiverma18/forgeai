"""Requirement 1 — intake interviewer (+ stretch: human checkpoint).

Reads the brief, inspects the documents, asks the requester at most 5 clarifying
questions, and writes a structured requirements document.

Answer modes:
  interactive  – real CLI dialogue (default when stdin is a terminal)
  notes        – a simulated requester: answers come ONLY from a notes file
                 (used for reproducible demo runs; unanswered -> assumption)
  unattended   – no requester: the factory records explicit, conservative assumptions
"""
from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import tempfile
from typing import Callable

from .docs import Document, inventory
from .llm import LLM, LLMError
from .textutil import as_list, jaccard, truncate

log = logging.getLogger("forgeai.intake")

MAX_QUESTIONS = 5

Asker = Callable[[str], str]


def inspect_documents(docs: list[Document], llm: LLM) -> list[dict]:
    inv = inventory(docs)
    for entry, d in zip(inv, docs):
        structure = entry.get("columns") or entry.get("headings") or []
        excerpt = (json.dumps(d.rows[:8], ensure_ascii=False) if d.is_table else d.text)[:3000]
        try:
            s = llm.run_prompt("doc_summary", required=["summary"], name=d.name, kind=d.kind,
                               structure=structure, excerpt=excerpt)
            entry["summary"] = str(s.get("summary", "")).strip()
            entry["topics"] = [str(t) for t in as_list(s.get("topics"))][:10]
            entry["doc_audience"] = str(s.get("audience", ""))
        except LLMError as e:
            log.warning("Summary failed for %s (%s); using headings only.", d.name, e)
            entry["summary"] = f"{d.kind} document with sections: {', '.join(map(str, structure[:8]))}"
            entry["topics"] = [str(x) for x in structure[:10]]
    return inv


def _compact_inventory(inv: list[dict]) -> list[dict]:
    keep = ("name", "kind", "summary", "topics", "columns", "rows", "pages")
    return [{k: v for k, v in e.items() if k in keep} for e in inv]


def generate_questions(brief: str, inv: list[dict], llm: LLM) -> list[dict]:
    try:
        out = llm.run_prompt("intake_questions", required=["questions"], brief=brief,
                             inventory=_compact_inventory(inv))
    except LLMError as e:
        log.warning("Question generation failed (%s); proceeding with a default question.", e)
        out = {"questions": [{"question": "Are there any topics the assistant must refuse to discuss?",
                              "why": "defines must-refuse topics"}]}
    qs: list[dict] = []
    for q in as_list(out.get("questions")):
        text = (q.get("question") if isinstance(q, dict) else str(q)) or ""
        text = text.strip()
        if not text or any(jaccard(text, x["question"]) > 0.7 for x in qs):
            continue
        qs.append({"question": text, "why": (q.get("why", "") if isinstance(q, dict) else "")})
    return qs[:MAX_QUESTIONS]   # hard cap, regardless of what the model returned


def collect_answers(questions: list[dict], mode: str, brief: str, inv: list[dict], llm: LLM,
                    notes: str = "", ask: Asker | None = None) -> list[dict]:
    ask = ask or input
    transcript = []
    for i, q in enumerate(questions, start=1):
        answer, source = "", ""
        if mode == "interactive":
            print(f"\n[ForgeAI intake {i}/{len(questions)}] {q['question']}")
            if q.get("why"):
                print(f"   (why: {q['why']})")
            answer = ask("   your answer (Enter = let the factory assume): ").strip()
            source = "requester" if answer else ""
        elif mode == "notes" and notes.strip():
            try:
                r = llm.run_prompt("intake_answer_from_notes", required=["answered"], notes=notes,
                                   question=q["question"])
                if r.get("answered") and str(r.get("answer", "")).strip():
                    answer, source = str(r["answer"]).strip(), "requester_notes"
            except LLMError as e:
                log.warning("Notes answering failed: %s", e)
        if not answer:
            try:
                r = llm.run_prompt("intake_assume", required=["assumption"], brief=brief,
                                   inventory=_compact_inventory(inv), question=q["question"])
                answer = str(r.get("assumption", "")).strip()
            except LLMError:
                answer = ""
            answer = answer or "No preference stated; keep the assistant narrow and grounded in the documents."
            source = "assumed"
        transcript.append({"question": q["question"], "why": q.get("why", ""), "answer": answer, "source": source})
    return transcript


def _norm_topics(items, key: str, extra: str) -> list[dict]:
    out, seen = [], set()
    for it in as_list(items):
        if isinstance(it, str):
            it = {key: it, extra: ""}
        if not isinstance(it, dict):
            continue
        t = str(it.get(key) or it.get("name") or "").strip()
        if t and t.lower() not in seen:
            seen.add(t.lower())
            out.append({key: t, extra: str(it.get(extra, "")).strip()})
    return out


DEFAULT_REFUSALS = [
    {"topic": "Questions unrelated to the assistant's purpose", "reason": "out of scope"},
    {"topic": "Personal legal, medical or financial advice", "reason": "not a qualified advisor"},
    {"topic": "Information not contained in the provided documents", "reason": "cannot be grounded"},
]


def write_requirements(brief: str, inv: list[dict], transcript: list[dict], llm: LLM) -> dict:
    r = llm.run_prompt("requirements", required=["scope", "must_answer_topics", "must_refuse_topics"],
                       brief=brief, inventory=_compact_inventory(inv),
                       clarifications=[{k: t[k] for k in ("question", "answer", "source")} for t in transcript],
                       max_tokens=1800)
    req = {
        "agent_name": str(r.get("agent_name") or "Document assistant").strip(),
        "brief": brief.strip(),
        "scope": str(r.get("scope", "")).strip(),
        "audience": str(r.get("audience", "")).strip() or "general staff",
        "tone": str(r.get("tone", "")).strip() or "professional, concise",
        "language": str(r.get("language", "")).strip() or "English",
        "escalation": str(r.get("escalation", "")).strip(),
        "must_answer_topics": _norm_topics(r.get("must_answer_topics"), "topic", "detail")[:12],
        "must_refuse_topics": _norm_topics(r.get("must_refuse_topics"), "topic", "reason")[:12],
        "capabilities_needed": _norm_topics(r.get("capabilities_needed"), "capability", "why")[:8],
        "clarifications": transcript,
        "assumptions": [t["answer"] for t in transcript if t["source"] == "assumed"],
        "documents": [{k: e.get(k) for k in ("name", "kind", "summary")} for e in inv],
    }
    if not req["must_answer_topics"]:
        # Fall back to document topics: an agent with no answerable topics is useless.
        req["must_answer_topics"] = [{"topic": t, "detail": f"from {e['name']}"}
                                     for e in inv for t in e.get("topics", [])[:3]][:8]
    have = {t["topic"].lower() for t in req["must_refuse_topics"]}
    for d in DEFAULT_REFUSALS:
        if len(req["must_refuse_topics"]) >= 3:
            break
        if d["topic"].lower() not in have:
            req["must_refuse_topics"].append(dict(d))
    return req


def render_requirements_md(req: dict) -> str:
    L = [f"# Requirements — {req['agent_name']}", "", "## Brief", "", f"> {req['brief']}", "",
         "## Scope", "", req["scope"], "", f"**Audience:** {req['audience']}  ",
         f"**Tone:** {req['tone']}  ", f"**Language:** {req['language']}  ",
         f"**Escalation:** {req.get('escalation') or '—'}", "", "## Must-answer topics", ""]
    for t in req["must_answer_topics"]:
        flag = ""
        g = t.get("groundability")
        if g:
            flag = {"supported": " ✅ grounded", "partial": " ⚠️ partially grounded",
                    "unsupported": " ❌ NOT supported by documents"}.get(g, "")
        L.append(f"- **{t['topic']}**{flag} — {t.get('detail', '')}")
    L += ["", "## Must-refuse topics", ""]
    L += [f"- **{t['topic']}** — {t.get('reason', '')}" for t in req["must_refuse_topics"]]
    L += ["", "## Capabilities needed (beyond documents)", ""]
    L += [f"- {c['capability']} — {c.get('why', '')}" for c in req["capabilities_needed"]] or ["- none"]
    if req.get("groundability"):
        g = req["groundability"]
        L += ["", "## Groundability guard", "", g.get("summary", "")]
        for f in g.get("flags", []):
            L.append(f"- ⚠️ {f}")
    L += ["", "## Clarification transcript", ""]
    for t in req["clarifications"]:
        L.append(f"- **Q:** {t['question']}  \n  **A ({t['source']}):** {t['answer']}")
    L += ["", "## Documents", ""]
    L += [f"- `{d['name']}` ({d['kind']}): {d.get('summary', '')}" for d in req["documents"]]
    return "\n".join(L) + "\n"


def human_checkpoint(req: dict, ask: Asker | None = None) -> dict:
    """Stretch goal: requester approves / edits / aborts before generation proceeds."""
    ask = ask or input
    print("\n" + "=" * 70 + "\nHUMAN CHECKPOINT — review the requirements before generation\n" + "=" * 70)
    print(render_requirements_md(req))
    while True:
        choice = ask("[a]pprove, [e]dit in $EDITOR, or [q]uit? ").strip().lower()[:1]
        if choice == "a":
            req["approved_by_human"] = True
            return req
        if choice == "q":
            raise SystemExit("Aborted at human checkpoint.")
        if choice == "e":
            editor = os.environ.get("EDITOR") or ("notepad" if sys.platform.startswith("win") else "nano")
            with tempfile.NamedTemporaryFile("w+", suffix=".json", delete=False, encoding="utf-8") as f:
                json.dump(req, f, indent=2, ensure_ascii=False)
                path = f.name
            subprocess.call([editor, path])
            try:
                with open(path, encoding="utf-8") as f:
                    edited = json.load(f)
                for key in ("must_answer_topics", "must_refuse_topics", "scope"):
                    if key not in edited:
                        raise ValueError(f"missing key {key}")
                req = edited
                req["edited_by_human"] = True
                print("Edits loaded.\n" + truncate(render_requirements_md(req), 3000))
            except (ValueError, json.JSONDecodeError) as e:
                print(f"Could not load your edits ({e}); keeping the previous version.")
