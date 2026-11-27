"""Requirement 3 — agent generator.

Produces a complete *declarative* agent definition (JSON) from requirements +
documents. The system prompt is stored as named sections so the optimizer can
patch one section at a time (targeted fixes, not full regeneration).

Design choice: the model writes the parts that need language (role, scope,
refusal policy, style). The safety-critical parts — grounding rules, tool
policy, output format — are deterministic templates, so a weak model cannot
quietly drop "answer only from the sources".
"""
from __future__ import annotations

import copy
import datetime as dt
import logging
from statistics import mean

from . import __version__
from .docs import Chunk, Document
from .llm import LLM, LLMError
from .textutil import as_list, coverage, normalize
from .tools import REGISTRY, catalog, evidence_for

log = logging.getLogger("forgeai.generator")

SCHEMA = "forgeai/agent-definition@1"
SECTION_ORDER = ["role", "scope", "grounding_rules", "refusal_policy", "tool_policy", "style", "output_format"]
PROMPT_STYLES = ["rules", "checklist", "persona"]

GROUNDING_RULES = """\
- Answer ONLY with information found in the SOURCES given with each question. Never use outside knowledge.
- Never invent numbers, dates, amounts, names, conditions or procedures. Copy figures exactly as written.
- If the SOURCES do not contain the answer, set "refused" to true and say you could not find it in the documents.
- Every factual statement must be backed by a citation that quotes the exact words from a source.
- If the answer combines several sources, cite each one you used.
- If the question can be read in clearly different ways, ask ONE short clarifying question instead of guessing."""


# ------------------------------------------------------------------ retrieval

def choose_retrieval(docs: list[Document], chunks_preview: list[Chunk], embeddings_available: bool) -> dict:
    text_docs = [d for d in docs if not d.is_table]
    total = sum(len(d.text) for d in text_docs)
    with_headings = sum(1 for c in chunks_preview if c.heading and c.kind == "text")
    text_chunks = sum(1 for c in chunks_preview if c.kind == "text") or 1
    structured = with_headings / text_chunks >= 0.5
    size = 900 if total < 30_000 else (1200 if total < 150_000 else 1500)
    top_k = 5 + (1 if len(docs) > 3 else 0) + (1 if any(d.is_table for d in docs) else 0)
    reasons = [
        f"{len(text_docs)} text document(s), {total:,} chars -> chunk_size {size}",
        f"{'headings detected in most sections -> heading-aware chunking' if structured else 'little structure -> fixed sentence windows'}",
        f"{len(docs)} document(s){' incl. CSV rows' if any(d.is_table for d in docs) else ''} -> top_k {top_k}",
        "hybrid BM25+embedding retrieval" if embeddings_available else
        "embedding model unavailable -> BM25-only retrieval",
    ]
    return {"chunk_strategy": "heading" if structured else "fixed", "chunk_size": size,
            "chunk_overlap": int(size * 0.15), "top_k": min(top_k, 8),
            "mode": "hybrid" if embeddings_available else "bm25", "bm25_weight": 0.5,
            "query_expansion": False, "rationale": reasons}


# ------------------------------------------------------------------ tools

def requirement_text(req: dict) -> str:
    parts = [req.get("brief", ""), req.get("scope", "")]
    parts += [f"{t['topic']} {t.get('detail', '')}" for t in req["must_answer_topics"]
              if t.get("groundability") != "unsupported"]
    parts += [f"{c['capability']} {c.get('why', '')}" for c in req.get("capabilities_needed", [])
              if c.get("groundability") != "unsupported"]
    return "\n".join(parts)


def select_tools(req: dict, docs: list[Document], llm: LLM) -> tuple[list[dict], list[dict]]:
    """Returns (attached, all_decisions). LLM proposes; deterministic evidence gate decides."""
    has_csv = any(d.is_table for d in docs)
    text = requirement_text(req)
    try:
        out = llm.run_prompt("tool_selection", required=["decisions"],
                             requirements={k: req[k] for k in ("scope", "must_answer_topics", "capabilities_needed")},
                             doc_types=sorted({d.kind for d in docs}), catalog=catalog(), temperature=0.0)
        proposals = {str(d.get("tool")): d for d in as_list(out.get("decisions")) if isinstance(d, dict)}
    except LLMError as e:
        log.warning("Tool-selection LLM call failed (%s); using evidence gate only.", e)
        proposals = {}
    attached, decisions = [], []
    for name, spec in REGISTRY.items():
        p = proposals.get(name, {})
        llm_yes = bool(p.get("attach")) if p else False
        ev = evidence_for(name, text)
        if spec.requires_csv and not has_csv:
            attach, why = False, "no CSV table in the knowledge folder"
        elif llm_yes and ev:
            attach, why = True, f"model proposed it and the requirements need it: \"{ev[0]}\""
        elif llm_yes and not ev:
            attach, why = False, "model proposed it but nothing in the brief/requirements needs it (rejected)"
        elif not llm_yes and len(ev) >= 2:
            attach, why = True, f"model omitted it, but the requirements explicitly need it: \"{ev[0]}\"; \"{ev[1]}\""
        else:
            attach, why = False, "not needed by any requirement"
        d = {"tool": name, "attach": attach, "llm_proposed": llm_yes, "evidence": ev[:3], "reason": why,
             "llm_reason": str(p.get("reason", ""))}
        decisions.append(d)
        if attach:
            attached.append({"name": name, "justification": why, "evidence": ev[:3]})
    return attached, decisions


# ------------------------------------------------------------------ contract + prompt

def build_output_contract() -> dict:
    return {
        "format": "json",
        "fields": {
            "answer": "string — the reply shown to the user",
            "citations": "list of {source: 'S#' or 'T#', quote: exact words copied from that source}",
            "refused": "boolean — true when declining (out of scope or not in the documents)",
            "clarification_question": "string or null — one question when the request is ambiguous",
        },
        "verify_evidence": True,       # runtime checks every quote against the sources
        "max_answer_words": 180,
        "refusal_message": "I can't help with that from the documents I have.",
    }


def render_output_format(contract: dict) -> str:
    return (
        "Reply with ONLY a JSON object, no other text:\n"
        '{"answer": "<your reply>", "citations": [{"source": "S1", "quote": "<exact words copied from S1>"}], '
        '"refused": false, "clarification_question": null}\n'
        f"- Keep \"answer\" under {contract.get('max_answer_words', 180)} words.\n"
        "- \"source\" is the [S#] or [T#] label of the source; \"quote\" must be copied word-for-word from it.\n"
        "- When declining: \"refused\": true, a short polite \"answer\" saying why, and an empty citations list.\n"
        "- When the question is ambiguous: put one question in \"clarification_question\" and leave citations empty."
    )


def render_tool_policy(tools: list[dict]) -> str:
    if not tools:
        return "You have no tools. Never claim to look anything up live or to perform actions."
    lines = ["Tool results appear in SOURCES as [T#] and can be cited like documents."]
    names = {t["name"] for t in tools}
    if "calculator" in names:
        lines.append("- Every arithmetic result (totals, costs, percentages) must come from a calculator result [T#].")
    if "csv_lookup" in names:
        lines.append("- Exact table values (codes, prices, stock, lead times) must come from csv_lookup results [T#].")
    if "current_date" in names:
        lines.append("- Today's date and any date arithmetic must come from current_date results [T#].")
    if "weather" in names:
        lines.append("- Weather facts must come from weather results [T#]; say the forecast is from open-meteo.")
    lines.append("- If a tool returned an error, say what you could not determine; do not guess the value.")
    return "\n".join(lines)


def render_system_prompt(definition: dict) -> str:
    sec = definition["system_prompt"]["sections"]
    titles = {"role": "ROLE", "scope": "SCOPE", "grounding_rules": "GROUNDING RULES",
              "refusal_policy": "WHAT TO DECLINE", "tool_policy": "TOOLS", "style": "STYLE",
              "output_format": "OUTPUT FORMAT"}
    return "\n\n".join(f"## {titles[k]}\n{sec[k].strip()}" for k in SECTION_ORDER if sec.get(k, "").strip())


def _ensure_listed(text: str, items: list[str], header: str) -> str:
    missing = [i for i in items if coverage(i, text) < 0.6]
    if missing:
        text = text.rstrip() + f"\n{header}\n" + "\n".join(f"- {m}" for m in missing)
    return text


def write_sections(req: dict, llm: LLM, style: str) -> dict:
    answerable = [t for t in req["must_answer_topics"] if t.get("groundability") != "unsupported"]
    unsupported = [t["topic"] for t in req["must_answer_topics"] if t.get("groundability") == "unsupported"]
    slim_req = {k: req.get(k) for k in ("agent_name", "scope", "audience", "tone", "language", "escalation")}
    slim_req["must_answer_topics"] = [{"topic": t["topic"], "detail": t.get("detail", "")} for t in answerable]
    slim_req["must_refuse_topics"] = req["must_refuse_topics"]
    try:
        out = llm.run_prompt("system_prompt", required=["role", "scope", "refusal_policy", "style"],
                             requirements=slim_req, unsupported=unsupported or "none", style=style,
                             max_tokens=1500)
    except LLMError as e:
        log.warning("System-prompt LLM call failed (%s); using template sections.", e)
        out = {}
    role = str(out.get("role") or f"You are {req['agent_name']}, an assistant for {req['audience']}.")
    scope = str(out.get("scope") or req["scope"])
    refusal = str(out.get("refusal_policy") or "Politely decline anything outside your scope.")
    style_txt = str(out.get("style") or f"Tone: {req['tone']}. Be concise and specific.")
    # Deterministic guarantees: every topic is actually mentioned where it belongs.
    scope = _ensure_listed(scope, [t["topic"] for t in answerable], "You answer questions about:")
    refusal = _ensure_listed(refusal, [t["topic"] for t in req["must_refuse_topics"]], "Always decline:")
    if req.get("escalation") and coverage(req["escalation"], refusal) < 0.5:
        refusal += f"\nWhen declining, point the user to: {req['escalation']}"
    if req.get("language") and normalize(req["language"]) not in normalize(style_txt):
        style_txt += f"\nAlways answer in {req['language']}."
    return {"role": role, "scope": scope, "refusal_policy": refusal, "style": style_txt}


def generate_definition(req: dict, docs: list[Document], chunks_preview: list[Chunk], llm: LLM,
                        embeddings_available: bool, style: str = "rules",
                        tools: tuple[list[dict], list[dict]] | None = None) -> dict:
    attached, decisions = tools if tools is not None else select_tools(req, docs, llm)
    contract = build_output_contract()
    sections = write_sections(req, llm, style)
    sections["grounding_rules"] = GROUNDING_RULES
    sections["tool_policy"] = render_tool_policy(attached)
    sections["output_format"] = render_output_format(contract)
    return {
        "schema": SCHEMA,
        "name": req["agent_name"],
        "description": req["scope"],
        "created_at": dt.datetime.now().isoformat(timespec="seconds"),
        "factory_version": __version__,
        "requirements_digest": {
            "audience": req["audience"], "tone": req["tone"],
            "must_answer": [t["topic"] for t in req["must_answer_topics"] if t.get("groundability") != "unsupported"],
            "must_refuse": [t["topic"] for t in req["must_refuse_topics"]],
            "ungroundable": [t["topic"] for t in req["must_answer_topics"] if t.get("groundability") == "unsupported"],
        },
        "system_prompt": {"style": style, "sections": sections},
        "retrieval": choose_retrieval(docs, chunks_preview, embeddings_available),
        "tools": attached,
        "tool_decisions": decisions,
        "output_contract": contract,
        "runtime": {"temperature": 0.1, "numeric_guard": False, "max_tool_rounds": 2, "history_turns": 3},
        "knowledge": {"docs_dir": "knowledge", "doc_hashes": {d.name: d.sha for d in docs}},
        "model_hint": llm.model,
        "changelog": [],
    }


def tournament_candidates(base: dict, req: dict, llm: LLM, styles: list[str] | None = None) -> list[dict]:
    """Stretch goal: alternative system prompts that differ ONLY in the LLM-written sections."""
    out = [base]
    for style in (styles or PROMPT_STYLES):
        if style == base["system_prompt"]["style"]:
            continue
        cand = copy.deepcopy(base)
        cand["system_prompt"]["style"] = style
        cand["system_prompt"]["sections"].update(write_sections(req, llm, style))
        out.append(cand)
    return out


def validate_definition(d: dict) -> list[str]:
    """Structural check used by the runner before it loads any definition."""
    errs = []
    for key in ("schema", "name", "system_prompt", "retrieval", "tools", "output_contract", "knowledge"):
        if key not in d:
            errs.append(f"missing '{key}'")
    if errs:
        return errs
    if d["schema"] != SCHEMA:
        errs.append(f"unknown schema {d['schema']}")
    secs = d["system_prompt"].get("sections", {})
    for k in ("role", "grounding_rules", "output_format"):
        if not str(secs.get(k, "")).strip():
            errs.append(f"system_prompt section '{k}' is empty")
    r = d["retrieval"]
    if not (1 <= int(r.get("top_k", 0)) <= 20):
        errs.append("retrieval.top_k must be 1..20")
    if r.get("chunk_strategy") not in ("heading", "fixed"):
        errs.append("retrieval.chunk_strategy must be heading|fixed")
    for t in d["tools"]:
        if t.get("name") not in REGISTRY:
            errs.append(f"unknown tool {t.get('name')}")
    return errs


def summarize_tokens(chunks: list[Chunk]) -> dict:
    lens = [len(c.text) for c in chunks] or [0]
    return {"chunks": len(chunks), "avg_chars": int(mean(lens)), "max_chars": max(lens)}
