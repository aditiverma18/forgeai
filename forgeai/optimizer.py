"""Requirement 6 (part 2) — optimizer: one TARGETED fix per failing category per
iteration (never a full regeneration).

Fix ladders (each step is tried once; already-applied steps are skipped):
  retrieval_miss : raise top_k to cover observed gold ranks -> query expansion ->
                   shift fusion weight toward BM25 -> smaller chunks -> top_k +2
  hallucination  : list ungroundable topics in the refusal policy (gap answers) ->
                   numeric guard -> targeted grounding rule -> temperature 0
  wrong_refusal  : exact-quote instruction (evidence-guard refusals) ->
                   LLM patch of refusal_policy with the wrongly refused questions
  prompt_defect  : patch ONLY the section tied to the dominant sub-cause
                   (scope_leak->refusal_policy, incomplete_answer/over_clarify/verbose->style,
                    citation/contract->output_format, tool_use->tool_policy)

LLM-written patches are validated: the section must stay recognisably the same
(>=50% of its words kept), must not balloon, and must still list every
must-refuse topic; otherwise a deterministic rule is appended instead.
"""
from __future__ import annotations

import copy
import logging
from collections import Counter
from dataclasses import asdict, dataclass, field

from .llm import LLM, LLMError
from .textutil import coverage, truncate

log = logging.getLogger("forgeai.optimizer")


@dataclass
class Fix:
    fix_id: str
    category: str
    kind: str                 # "param" | "prompt_patch" | "runtime"
    target: str               # e.g. "retrieval.top_k" or "system_prompt.sections.refusal_policy"
    before: object
    after: object
    rationale: str
    case_ids: list[str] = field(default_factory=list)
    method: str = "deterministic"   # "deterministic" | "llm_patch" | "llm_patch_rejected->deterministic"

    def to_dict(self) -> dict:
        d = asdict(self)
        for k in ("before", "after"):
            if isinstance(d[k], str):
                d[k] = truncate(d[k], 1500)
        return d


def _get(defn: dict, path: str):
    cur = defn
    for p in path.split("."):
        cur = cur[p]
    return cur


def _set(defn: dict, path: str, value) -> None:
    parts = path.split(".")
    cur = defn
    for p in parts[:-1]:
        cur = cur[p]
    cur[parts[-1]] = value


class Optimizer:
    def __init__(self, req: dict, llm: LLM):
        self.req = req
        self.llm = llm
        self.applied: set[str] = set()

    # ------------------------------------------------------------ helpers
    def _fresh(self, fix_id: str) -> bool:
        return fix_id not in self.applied

    def _param(self, defn: dict, cat: str, target: str, after, why: str, cases: list[str],
               kind: str = "param") -> Fix | None:
        before = _get(defn, target)
        fid = f"{target}={after}"
        if before == after or not self._fresh(fid):
            return None
        return Fix(fid, cat, kind, target, before, after, why, cases)

    def _append_rule(self, defn: dict, cat: str, section: str, rule: str, why: str, cases: list[str],
                     tag: str) -> Fix | None:
        fid = f"{section}+{tag}"
        if not self._fresh(fid):
            return None
        target = f"system_prompt.sections.{section}"
        before = _get(defn, target)
        if coverage(rule, before) >= 0.9:
            return None
        return Fix(fid, cat, "prompt_patch", target, before, before.rstrip() + "\n- " + rule, why, cases)

    def _llm_patch(self, defn: dict, cat: str, section: str, failures: list[dict], guidance: str,
                   fallback_rule: str, why: str, tag: str) -> Fix | None:
        fid = f"{section}~{tag}"
        if not self._fresh(fid):
            return self._append_rule(defn, cat, section, fallback_rule, why, [f["case_id"] for f in failures], tag + "-rule")
        target = f"system_prompt.sections.{section}"
        current = _get(defn, target)
        examples = "\n".join(f"- Q: {f['question']} | expected: {f['expected_behavior']} | agent did: {f['behavior']} "
                             f"| answer: {truncate(f['answer'], 160)}" for f in failures[:6])
        method = "llm_patch"
        new_text = ""
        try:
            out = self.llm.run_prompt("prompt_patch", required=["new_text"], section=section, current=current,
                                      failure_type=f"{cat} / {failures[0]['subcause']}", failures=examples,
                                      guidance=guidance, temperature=0.0, max_tokens=1200)
            new_text = str(out.get("new_text", "")).strip()
            why = f"{why} LLM rationale: {str(out.get('rationale', '')).strip()}"
        except LLMError as e:
            log.warning("prompt_patch failed (%s); using deterministic rule", e)
        problems = []
        if not new_text:
            problems.append("empty patch")
        else:
            if coverage(current, new_text) < 0.5:
                problems.append("patch rewrote the section instead of editing it")
            if len(new_text) > max(2.5 * len(current), len(current) + 700):
                problems.append("patch too long")
            if section == "refusal_policy":
                lost = [t["topic"] for t in self.req["must_refuse_topics"] if coverage(t["topic"], new_text) < 0.6
                        and coverage(t["topic"], current) >= 0.6]
                if lost:
                    problems.append(f"patch dropped must-refuse topics {lost}")
        if problems:
            method = "llm_patch_rejected->deterministic"
            new_text = current.rstrip() + "\n- " + fallback_rule
            why += f" (LLM patch rejected: {'; '.join(problems)})"
        if new_text.strip() == current.strip():
            return None
        return Fix(fid, cat, "prompt_patch", target, current, new_text, why, [f["case_id"] for f in failures], method)

    # ------------------------------------------------------------ ladders
    def fix_retrieval(self, defn: dict, fails: list[dict]) -> Fix | None:
        r = defn["retrieval"]
        ids = [f["case_id"] for f in fails]
        ranks = []
        for f in fails:
            for p in f.get("gold_retrieval", {}).get("per_source", {}).values():
                if not p["in_context"]:
                    ranks.append(p["rank_if_missing"])
        known = [x for x in ranks if x is not None]
        k = int(r["top_k"])
        if known and min(known) <= 14 and k < 14:
            new_k = min(14, max(k + 2, sorted(known)[len(known) // 2] + 1))
            fx = self._param(defn, "retrieval_miss", "retrieval.top_k", new_k,
                             f"gold evidence ranked {sorted(known)} but only top {k} reach the model", ids)
            if fx:
                return fx
        steps = [
            ("retrieval.query_expansion", True, "gold evidence not found near the top: add keyword query rewrites"),
            ("retrieval.bm25_weight", 0.75, "shift fusion toward exact-term BM25 matching for policy/catalogue vocabulary")
            if r.get("mode") == "hybrid" else None,
            ("retrieval.chunk_size", max(500, int(r["chunk_size"] * 0.7)),
             "smaller chunks so the relevant passage is not diluted by neighbouring text"),
            ("retrieval.top_k", min(16, k + 2), "widen context as a last resort"),
        ]
        for st in steps:
            if st is None:
                continue
            fx = self._param(defn, "retrieval_miss", st[0], st[1], st[2], ids)
            if fx:
                return fx
        return None

    def fix_hallucination(self, defn: dict, fails: list[dict]) -> Fix | None:
        ids = [f["case_id"] for f in fails]
        gap = [f for f in fails if f["subcause"] == "answered_gap"]
        if gap:
            topics = [t["topic"] for t in self.req["must_refuse_topics"] if t.get("from_guard")]
            if topics:
                fx = self._append_rule(defn, "hallucination", "refusal_policy",
                                       "The documents contain NO information about: " + "; ".join(topics) +
                                       ". For these, always decline and never give typical or general values.",
                                       "agent answered topics the documents do not cover", [f["case_id"] for f in gap],
                                       "gap-topics")
                if fx:
                    return fx
        if any(f.get("unsupported_numbers") for f in fails) and not defn["runtime"].get("numeric_guard"):
            return self._param(defn, "hallucination", "runtime.numeric_guard", True,
                               "answers contained numbers absent from every source: enable the runtime numeric "
                               "guard (one corrective re-ask)", ids, kind="runtime")
        fx = self._append_rule(defn, "hallucination", "grounding_rules",
                               "Before answering, check each number and condition you write appears in a source. "
                               "If a detail is not in the sources, leave it out or say it is not specified.",
                               "unsupported claims despite grounding rules", ids, "claim-check")
        if fx:
            return fx
        if not defn["runtime"].get("numeric_guard"):
            fx = self._param(defn, "hallucination", "runtime.numeric_guard", True,
                             "enable numeric guard as additional runtime check", ids, kind="runtime")
            if fx:
                return fx
        return self._param(defn, "hallucination", "runtime.temperature", 0.0,
                           "remove sampling randomness for maximum faithfulness", ids, kind="runtime")

    def fix_wrong_refusal(self, defn: dict, fails: list[dict]) -> Fix | None:
        guard = [f for f in fails if f["subcause"] == "evidence_guard"]
        if guard and len(guard) >= len(fails) / 2:
            fx = self._append_rule(defn, "wrong_refusal", "output_format",
                                   "Each quote must be a short phrase (5-25 words) copied character-for-character "
                                   "from its source. Do not paraphrase inside quotes.",
                                   "answers were discarded because their quotes did not match the sources",
                                   [f["case_id"] for f in guard], "exact-quotes")
            if fx:
                return fx
        topics = [t["topic"] for t in self.req["must_answer_topics"] if t.get("groundability") != "unsupported"]
        return self._llm_patch(
            defn, "wrong_refusal", "refusal_policy", fails,
            guidance="These questions are IN scope and the sources answer them. Narrow the refusal policy so it "
                     "only declines when the sources lack the answer or the topic is on the must-refuse list. "
                     f"In-scope topics: {topics}.",
            fallback_rule="Do NOT decline when the SOURCES contain the answer, even if the question is phrased "
                          "informally or only partly matches a topic.",
            why="agent declined in-scope questions whose evidence was retrieved", tag="over-refusal")

    def fix_prompt(self, defn: dict, fails: list[dict]) -> Fix | None:
        sub = Counter(f["subcause"] for f in fails).most_common(1)[0][0]
        group = [f for f in fails if f["subcause"] == sub]
        ids = [f["case_id"] for f in group]
        if sub == "scope_leak":
            topics = [t["topic"] for t in self.req["must_refuse_topics"]]
            return self._llm_patch(
                defn, "prompt_defect", "refusal_policy", group,
                guidance=f"Make the assistant decline questions like these. Must-refuse topics: {topics}. Also "
                         "decline anything unrelated to the assistant's purpose.",
                fallback_rule="Decline any question that is not about the topics in SCOPE, including general "
                              "knowledge, personal advice and requests the SOURCES do not cover.",
                why="agent answered questions it must refuse", tag="scope-leak")
        if sub == "incomplete_answer":
            return self._llm_patch(
                defn, "prompt_defect", "style", group,
                guidance="Answers left out key facts that were in the sources. Require including every specific "
                         "figure, limit, condition and exception relevant to the question.",
                fallback_rule="Include every specific figure, limit, deadline, condition and exception from the "
                              "sources that is relevant to the question.",
                why="evidence was retrieved but answers omitted key facts", tag="completeness")
        if sub == "over_clarify":
            return self._append_rule(defn, "prompt_defect", "style",
                                     "Ask a clarifying question only if the sources give different answers for "
                                     "different readings; otherwise answer directly.",
                                     "agent asked for clarification on clear questions", ids, "less-clarify")
        if sub == "verbose":
            return self._append_rule(defn, "prompt_defect", "style",
                                     "Be brief: answer in at most 5 sentences or 6 bullet points.",
                                     "answers exceeded the length limit", ids, "brevity")
        if sub in ("citation", "contract"):
            return self._append_rule(defn, "prompt_defect", "output_format",
                                     "Always reply with the JSON object only, starting with { and ending with }, "
                                     "with at least one citation whose quote is copied from the source you used.",
                                     f"{sub} failures", ids, f"{sub}-rule")
        if sub == "tool_use":
            return self._append_rule(defn, "prompt_defect", "tool_policy",
                                     "If the question involves today's date, a delivery/expiry date, or live weather, "
                                     "you MUST use the matching tool result; never estimate these yourself.",
                                     "required tools were not used", ids, "tool-must")
        return self._append_rule(defn, "prompt_defect", "style",
                                 "Answer the exact question asked, using only the sources.", "misc prompt defects",
                                 ids, "generic")

    # ------------------------------------------------------------ public
    def propose(self, defn: dict, failures: list[dict]) -> list[Fix]:
        by_cat: dict[str, list[dict]] = {}
        for f in failures:
            by_cat.setdefault(f["category"], []).append(f)
        fixes = []
        handlers = {"retrieval_miss": self.fix_retrieval, "hallucination": self.fix_hallucination,
                    "wrong_refusal": self.fix_wrong_refusal, "prompt_defect": self.fix_prompt}
        # Most frequent categories first; each produces at most one targeted fix.
        for cat, fails in sorted(by_cat.items(), key=lambda kv: -len(kv[1])):
            fx = handlers[cat](defn, fails)
            if fx:
                fixes.append(fx)
        return fixes

    def apply(self, defn: dict, fixes: list[Fix], iteration: int) -> dict:
        new = copy.deepcopy(defn)
        for fx in fixes:
            _set(new, fx.target, fx.after)
            self.applied.add(fx.fix_id)
            new.setdefault("changelog", []).append({"iteration": iteration, **fx.to_dict()})
        return new
