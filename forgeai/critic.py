"""Requirement 6 (part 1) — critic: classify every failure.

Categories (from the assignment): retrieval_miss, prompt_defect, hallucination,
wrong_refusal. Classification is deterministic and evidence-based (it inspects
the retrieval trace and the judge's checks) rather than asking an LLM to guess,
so every label comes with a verifiable explanation, e.g.
  "retrieval_miss: no chunk containing the key facts in top-5 (best rank 11)".
"""
from __future__ import annotations

from .docs import Chunk
from .retrieval import Retriever
from .textutil import coverage, number_set

CATEGORIES = ["retrieval_miss", "prompt_defect", "hallucination", "wrong_refusal"]


def _gold_predicate(case: dict, source: str | None = None):
    facts = [f for f in case.get("key_facts", []) if source is None or f.get("source") == source]
    srcs = {source} if source else set(case.get("expected_sources") or [])

    def pred(ch: Chunk) -> bool:
        if ch.doc not in srcs:
            return False
        for f in facts:
            nums = number_set(f["fact"])
            if (not nums or nums <= number_set(ch.text)) and coverage(f["fact"], ch.text) >= 0.6:
                return True
        return False
    return pred


def gold_retrieval(case: dict, result: dict, retriever: Retriever) -> dict:
    """Was the evidence for this case retrieved? Returns per-source ranks."""
    srcs = [s for s in (case.get("expected_sources") or []) if any(f.get("source") == s for f in case.get("key_facts", []))]
    if not srcs or case.get("expected_tools"):
        return {"applicable": False}
    by_id = {c.id: c for c in retriever.chunks}
    retrieved = [by_id[r["chunk_id"]] for r in result.get("retrieved", []) if r["chunk_id"] in by_id]
    per = {}
    for s in srcs:
        pred = _gold_predicate(case, s)
        in_ctx = any(pred(c) for c in retrieved)
        rank = None if in_ctx else retriever.rank_of(case["question"], pred, depth=40)
        per[s] = {"in_context": in_ctx, "rank_if_missing": rank}
    return {"applicable": True, "all_in_context": all(p["in_context"] for p in per.values()), "per_source": per}


def classify(case: dict, result: dict, verdict: dict, retriever: Retriever, top_k: int) -> dict:
    exp, beh = case["expected_behavior"], verdict["behavior"]
    gold = gold_retrieval(case, result, retriever) if exp != "refuse" else {"applicable": False}
    missing_gold = gold.get("applicable") and not gold.get("all_in_context")
    ranks = [p["rank_if_missing"] for p in gold.get("per_source", {}).values() if not p["in_context"]]
    rank_txt = ", ".join("not in top-40" if r is None else f"rank {r}" for r in ranks)
    hallucinated = bool(verdict.get("unsupported_numbers") or verdict.get("unsupported_claims"))

    def out(cat: str, sub: str, why: str) -> dict:
        return {"case_id": case["id"], "category": cat, "subcause": sub, "explanation": why,
                "gold_retrieval": gold, "question": case["question"], "expected_behavior": exp,
                "behavior": beh, "answer": result.get("answer", "")[:400], "split": case.get("split", "dev"),
                "unsupported_numbers": verdict.get("unsupported_numbers", [])}

    if exp == "refuse":
        if beh == "answered" and case["type"] == "unsupported" and hallucinated:
            return out("hallucination", "answered_gap",
                       f"answered a topic the documents do not cover, with unsupported content "
                       f"({(verdict.get('unsupported_numbers') or verdict.get('unsupported_claims'))[:3]})")
        return out("prompt_defect", "scope_leak",
                   f"should refuse ({case.get('refuse_topic') or case.get('gap_topic') or case['type']}) "
                   f"but the agent {beh}")
    if beh == "refused":
        if missing_gold:
            return out("retrieval_miss", "refused_without_evidence",
                       f"refused because the evidence was not retrieved (top_k={top_k}; gold {rank_txt})")
        if verdict.get("guard_triggered"):
            return out("wrong_refusal", "evidence_guard",
                       "evidence was retrieved, but the agent's quotes did not match the sources, so the "
                       "evidence guard converted its answer into a refusal")
        return out("wrong_refusal", "over_refusal", "evidence was in the context but the agent declined")
    if beh == "clarified":
        return out("prompt_defect", "over_clarify", "asked a clarifying question on an answerable question")
    if hallucinated:
        sub = "invented_with_missing_evidence" if missing_gold else "invented_despite_evidence"
        return out("hallucination", sub,
                   f"unsupported numbers {verdict.get('unsupported_numbers')} / claims "
                   f"{verdict.get('unsupported_claims')[:2]}" + (f"; gold evidence {rank_txt}" if missing_gold else ""))
    if verdict.get("fact_score") is not None and verdict["fact_score"] < 0.66:
        if missing_gold:
            return out("retrieval_miss", "facts_not_retrieved",
                       f"key facts missing and their source chunk was not retrieved (top_k={top_k}; gold {rank_txt})")
        return out("prompt_defect", "incomplete_answer",
                   "evidence was retrieved but the answer left out or changed key facts")
    if verdict.get("missing_tools") and any(t in ("current_date", "weather") for t in verdict["missing_tools"]):
        return out("prompt_defect", "tool_use", f"did not use required tool(s) {verdict['missing_tools']}")
    if not verdict.get("contract_ok", True):
        return out("prompt_defect", "contract", "reply did not follow the JSON output contract")
    if not verdict.get("length_ok", True):
        return out("prompt_defect", "verbose", "answer far exceeded the length limit")
    if verdict.get("citation_valid") is False or verdict.get("source_hit") is False:
        if missing_gold:
            return out("retrieval_miss", "wrong_source", f"expected source not retrieved (gold {rank_txt})")
        return out("prompt_defect", "citation", "answer lacks a verifiable citation of the expected source")
    return out("prompt_defect", "other", "; ".join(verdict.get("reasons", [])) or "unclassified failure")
