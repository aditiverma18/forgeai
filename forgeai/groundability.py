"""Requirement 2 — groundability guard.

For every must-answer topic, retrieve evidence and ask the model whether the
documents actually support it. The model's verdict is NOT trusted blindly:

* "supported" requires an evidence quote that really exists in the excerpts
  (verified with fuzzy matching) — otherwise it is downgraded;
* a "supported" verdict with near-zero lexical overlap is downgraded too.

Capabilities (live data, arithmetic, lookups...) are checked against the tool
registry. Anything unsupported is flagged in the requirements, moved to the
must-refuse list, and later turned into eval cases the agent must refuse — so
the factory cannot quietly ship an agent that hallucinates the gap away.
"""
from __future__ import annotations

import logging
import re

from .docs import Chunk
from .llm import LLM, LLMError
from .retrieval import Retriever
from .textutil import coverage, fuzzy_contains, normalize, truncate
from .tools import REGISTRY, evidence_for

log = logging.getLogger("forgeai.groundability")

LIVE_DATA = re.compile(r"\b(live|real[- ]time|current|latest|today'?s|up[- ]to[- ]date)\b.*\b(rate|price|"
                       r"status|position|news|exchange|stock|weather|market|availability)", re.I)


def _context(hits) -> str:
    return "\n\n".join(f"[{i + 1}] ({h.chunk.cite_label()})\n{truncate(h.chunk.text, 900)}"
                       for i, h in enumerate(hits))


def check_topic(topic: str, detail: str, retriever: Retriever, llm: LLM, top_k: int = 5) -> dict:
    query = f"{topic}. {detail}".strip()
    hits = retriever.search(query, top_k=top_k)
    ctx_text = "\n".join(h.chunk.text for h in hits)
    lexical = max((coverage(topic, h.chunk.text) for h in hits), default=0.0)
    result = {"topic": topic, "lexical_overlap": round(lexical, 2),
              "top_sources": sorted({h.chunk.doc for h in hits})}
    if not hits:
        result.update(verdict="unsupported", reason="no matching text in any document", llm_verdict=None)
        return result
    try:
        v = llm.run_prompt("groundability", required=["verdict"], topic=topic, detail=detail or topic,
                           context=_context(hits), temperature=0.0)
        llm_verdict = str(v.get("verdict", "")).lower().strip()
        quote = str(v.get("evidence_quote", "")).strip()
        missing = str(v.get("missing", "")).strip()
    except LLMError as e:
        log.warning("Groundability LLM check failed for %r (%s); using lexical signal only.", topic, e)
        llm_verdict, quote, missing = "", "", ""
    if llm_verdict not in ("supported", "partial", "unsupported"):
        llm_verdict = "supported" if lexical >= 0.6 else ("partial" if lexical >= 0.3 else "unsupported")
        reason = "LLM verdict unusable; lexical fallback"
    else:
        reason = missing or "LLM verdict"
    verdict = llm_verdict
    quote_ok = bool(quote) and fuzzy_contains(ctx_text, quote, 0.8)
    if verdict == "supported" and not quote_ok:
        verdict, reason = "partial", "model claimed support but its evidence quote is not in the documents"
    if verdict == "supported" and lexical < 0.15:
        verdict, reason = "partial", "model claimed support but topic words barely appear in the excerpts"
    if verdict == "unsupported" and lexical >= 0.8 and quote_ok:
        verdict, reason = "partial", "model said unsupported but strong matching evidence exists"
    result.update(verdict=verdict, llm_verdict=llm_verdict, evidence_quote=quote if quote_ok else "",
                  reason=reason)
    return result


def match_capability(cap_text: str, has_csv: bool) -> str | None:
    for name, spec in REGISTRY.items():
        if spec.requires_csv and not has_csv:
            continue
        if evidence_for(name, cap_text):
            return name
    return None


def assess(req: dict, chunks: list[Chunk], retriever: Retriever, llm: LLM) -> dict:
    has_csv = any(c.kind == "row" for c in chunks)
    topics = []
    for t in req["must_answer_topics"]:
        r = check_topic(t["topic"], t.get("detail", ""), retriever, llm)
        topics.append(r)
    caps = []
    for c in req.get("capabilities_needed", []):
        text = f"{c['capability']} {c.get('why', '')}"
        tool = match_capability(text, has_csv)
        live = bool(LIVE_DATA.search(text))
        if tool and not (live and tool not in ("weather", "current_date")):
            caps.append({"capability": c["capability"], "verdict": "supported", "via": f"tool:{tool}"})
            continue
        if live:
            caps.append({"capability": c["capability"], "verdict": "unsupported", "via": None,
                         "reason": "needs live data and no registry tool provides it"})
            continue
        r = check_topic(c["capability"], c.get("why", ""), retriever, llm)
        caps.append({"capability": c["capability"], "verdict": r["verdict"],
                     "via": "documents" if r["verdict"] != "unsupported" else None,
                     "reason": r.get("reason", "")})
    unsupported = [t["topic"] for t in topics if t["verdict"] == "unsupported"] + \
                  [c["capability"] for c in caps if c["verdict"] == "unsupported"]
    partial = [t["topic"] for t in topics if t["verdict"] == "partial"] + \
              [c["capability"] for c in caps if c["verdict"] == "partial"]
    flags = []
    for t in topics:
        if t["verdict"] == "unsupported":
            flags.append(f"Brief asks for '{t['topic']}' but the documents do not cover it ({t['reason']}). "
                         f"The agent will refuse this topic instead of guessing.")
        elif t["verdict"] == "partial":
            flags.append(f"'{t['topic']}' is only partially covered ({t['reason']}). The agent will answer "
                         f"only what the documents state.")
    for c in caps:
        if c["verdict"] == "unsupported":
            flags.append(f"Capability '{c['capability']}' cannot be provided ({c.get('reason', '')}). "
                         f"The agent will decline it.")
    n = len(topics) + len(caps)
    summary = (f"{n - len(unsupported) - len(partial)}/{n} requested items fully grounded, "
               f"{len(partial)} partial, {len(unsupported)} unsupported.")
    return {"topics": topics, "capabilities": caps, "unsupported": unsupported, "partial": partial,
            "flags": flags, "summary": summary}


def apply_to_requirements(req: dict, report: dict) -> dict:
    """Annotate topics and convert unsupported ones into must-refuse items."""
    verdicts = {normalize(t["topic"]): t["verdict"] for t in report["topics"]}
    for t in req["must_answer_topics"]:
        t["groundability"] = verdicts.get(normalize(t["topic"]), "supported")
    for c in req.get("capabilities_needed", []):
        c["groundability"] = next((x["verdict"] for x in report["capabilities"]
                                   if x["capability"] == c["capability"]), "supported")
    existing = {normalize(t["topic"]) for t in req["must_refuse_topics"]}
    for topic in report["unsupported"]:
        if normalize(topic) not in existing:
            req["must_refuse_topics"].append({"topic": topic, "reason": "requested in the brief but NOT supported "
                                                                        "by the documents/tools (groundability guard)",
                                              "from_guard": True})
    req["groundability"] = report
    return req
