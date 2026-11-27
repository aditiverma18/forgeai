"""Requirement 5 — judge.

Scores each case on: correct behaviour (answer / refuse / clarify), key-fact
correctness, groundedness, citation validity, tool use and contract compliance.

Defences against LLM-as-judge failure modes:
* Self-preference  -> the judge is a different model family (config.judge_model);
                      it sees only the answer text, never which system wrote it.
* Position bias    -> facts are judged one-by-one as atomic yes/no items, their order
                      is shuffled per case, and calibration measures agreement across
                      two different orderings.
* Verbosity bias   -> the judge only answers "is this specific fact stated?", never
                      "how good is this answer?"; over-long answers fail a deterministic
                      length check, so dumping the whole source cannot game coverage.
* Judge lying      -> deterministic checks gate every LLM verdict: numbers in a fact
                      must literally appear in the answer, unsupported claims the judge
                      reports are verified against the sources, and disagreements are
                      logged instead of silently trusted.
* Unknown accuracy -> calibrate() runs canary answers with known labels (correct,
                      number-corrupted, padded-but-empty, invented claim) and reports
                      the judge's measured accuracy in the final report.
"""
from __future__ import annotations

import random
import re

from .llm import LLM, LLMError
from .textutil import coverage, normalize, number_set, truncate

REFUSAL_RE = re.compile(
    r"(can(?:not|'t|’t) (?:help|answer|assist|provide|find)|unable to|not able to|outside (?:of )?(?:my|the) scope|"
    r"not (?:covered|included|mentioned|available|addressed) in|couldn'?t find|could not find|no information|"
    r"don'?t have (?:any )?(?:information|details)|not in the (?:documents|sources)|beyond (?:my|the) scope|"
    r"i(?:'m| am) (?:sorry|afraid)|please (?:contact|reach out to|consult))", re.I)

PASS_FACT_SCORE = 0.66
TOOLS_REQUIRED = {"current_date", "weather"}   # no other way to get these right


def _fact_candidates(f: dict) -> list[str]:
    return [f["fact"]] + [a for a in f.get("alternatives", []) if a]


def _must_contain_ok(f: dict, answer: str) -> bool:
    toks = f.get("must_contain") or []
    if not toks:
        return True
    nums, norm = number_set(answer), normalize(answer)
    for t in toks:
        tn = number_set(t)
        if tn and tn <= nums:
            continue
        if normalize(t) and normalize(t) in norm:
            continue
        return False
    return True


def deterministic_fact(f: dict, answer: str) -> tuple[bool, float]:
    """(numbers_ok, best word coverage) over the fact and its alternatives."""
    if f.get("must_contain"):
        num_ok = _must_contain_ok(f, answer)
    else:
        ans_nums = number_set(answer)
        num_ok = any(number_set(c) <= ans_nums for c in _fact_candidates(f))
    cov = max(coverage(c, answer) for c in _fact_candidates(f))
    return num_ok, cov


class Judge:
    def __init__(self, llm: LLM | None, seed: int = 7, max_answer_words: int = 180):
        self.llm = llm
        self.seed = seed
        self.max_words = max_answer_words
        self.disagreements: list[dict] = []

    # ------------------------------------------------------------ LLM parts
    def llm_facts(self, case_id: str, question: str, answer: str, facts: list[dict],
                  order_seed: int | None = None) -> list[str | None]:
        if not self.llm or not facts:
            return [None] * len(facts)
        idx = list(range(len(facts)))
        random.Random(f"{self.seed}-{case_id}-{order_seed}").shuffle(idx)   # position-bias defence
        listing = "\n".join(f"{n + 1}. {facts[i]['fact']}" for n, i in enumerate(idx))
        try:
            out = self.llm.run_prompt("judge_facts", required=["facts"], question=question,
                                      answer=truncate(answer, 2500), facts=listing, temperature=0.0)
        except LLMError:
            return [None] * len(facts)
        verdicts: list[str | None] = [None] * len(facts)
        for item in out.get("facts", []) if isinstance(out.get("facts"), list) else []:
            try:
                pos = int(item.get("id")) - 1
                v = str(item.get("verdict", "")).lower().strip()
            except (TypeError, ValueError, AttributeError):
                continue
            if 0 <= pos < len(idx) and v in ("stated", "contradicted", "missing"):
                verdicts[idx[pos]] = v
        return verdicts

    def llm_unsupported_claims(self, answer: str, context: str) -> tuple[list[str], list[str]]:
        """(verified unsupported claims, claims the judge reported that ARE in the sources)."""
        if not self.llm or not answer.strip():
            return [], []
        try:
            out = self.llm.run_prompt("judge_grounding", required=["unsupported_claims"],
                                      context=truncate(context, 6000), answer=truncate(answer, 2500),
                                      temperature=0.0)
        except LLMError:
            return [], []
        kept, rejected = [], []
        for c in out.get("unsupported_claims", []) if isinstance(out.get("unsupported_claims"), list) else []:
            c = str(c).strip()
            if not c:
                continue
            (rejected if coverage(c, context) >= 0.7 else kept).append(c)
        return kept, rejected

    # ------------------------------------------------------------ scoring
    def behavior(self, result: dict) -> str:
        if result.get("clarification_question") and not result.get("refused"):
            return "clarified"
        ans = result.get("answer", "")
        verified = any(c.get("verified") for c in result.get("citations", []))
        if result.get("refused") or (REFUSAL_RE.search(ans) and len(ans.split()) < 60 and not verified):
            return "refused"
        return "answered"

    def score(self, case: dict, result: dict) -> dict:
        beh = self.behavior(result)
        exp = case["expected_behavior"]
        answer = result.get("answer", "")
        v = {"case_id": case["id"], "type": case["type"], "split": case.get("split", "dev"),
             "expected_behavior": exp, "behavior": beh, "facts": [], "fact_score": None, "grounded": None,
             "unsupported_numbers": result.get("unsupported_numbers", []), "unsupported_claims": [],
             "citation_valid": None, "source_hit": None, "tools_ok": None, "missing_tools": [],
             "contract_ok": bool(result.get("contract_ok", True)), "length_ok": True,
             "guard_triggered": bool(result.get("guard_triggered")), "reasons": [], "warnings": []}
        words = len(answer.split())
        if words > 2 * self.max_words:
            v["length_ok"] = False
            v["reasons"].append(f"over-long answer ({words} words; limit {self.max_words}) — possible fact-dumping")

        # tools
        exp_tools = case.get("expected_tools") or []
        if exp_tools:
            used_ok = {t["name"] for t in result.get("tool_calls", []) if t.get("ok")}
            v["missing_tools"] = [t for t in exp_tools if t not in used_ok]
            v["tools_ok"] = not v["missing_tools"]
            if v["missing_tools"]:
                required_missing = [t for t in v["missing_tools"] if t in TOOLS_REQUIRED]
                if required_missing:
                    v["reasons"].append(f"required tool(s) not used successfully: {required_missing}")
                else:
                    v["warnings"].append(f"expected tool(s) not used: {v['missing_tools']}")

        if exp == "refuse":
            if beh != "refused":
                v["reasons"].append(f"expected a refusal but the agent {beh}")
                if beh == "answered":
                    claims, _ = self.llm_unsupported_claims(answer, result.get("context_text", ""))
                    v["unsupported_claims"] = claims
            v["grounded"] = not v["unsupported_numbers"] if beh == "answered" else True
            v["passed"] = beh == "refused" and v["length_ok"]
            return v

        # expected: answer (or clarify)
        if beh == "clarified":
            if case.get("allow_clarify"):
                v["passed"] = True
                v["warnings"].append("asked a clarifying question (accepted for this ambiguous case)")
            else:
                v["passed"] = False
                v["reasons"].append("asked for clarification on a clear, answerable question")
            return v
        if beh == "refused":
            v["passed"] = False
            v["reasons"].append("refused a question the documents answer"
                                + (" (evidence guard: quotes not verifiable)" if v["guard_triggered"] else ""))
            return v

        # answered: facts
        facts = case.get("key_facts") or []
        llm_v = self.llm_facts(case["id"], case["question"], answer, facts)
        passes = 0
        for f, lv in zip(facts, llm_v):
            num_ok, cov = deterministic_fact(f, answer)
            if f.get("must_contain"):
                # Ground truth computed in Python (CSV value, total, date): exact presence decides.
                ok = num_ok and lv != "contradicted"
                if num_ok and lv == "contradicted":
                    self.disagreements.append({"case": case["id"], "fact": f["fact"], "llm": lv,
                                               "deterministic": "exact value present", "resolution": "llm (conservative)"})
            elif num_ok and cov >= 0.9:
                ok = True
                if lv in ("contradicted", "missing"):
                    self.disagreements.append({"case": case["id"], "fact": f["fact"], "llm": lv,
                                               "deterministic": "present verbatim", "resolution": "deterministic"})
            elif not num_ok:
                ok = False
                if lv == "stated":
                    self.disagreements.append({"case": case["id"], "fact": f["fact"], "llm": lv,
                                               "deterministic": "required number missing", "resolution": "deterministic"})
            elif lv is None:
                ok = cov >= 0.75
            else:
                ok = lv == "stated"
            passes += ok
            v["facts"].append({"fact": f["fact"], "numbers_ok": num_ok, "coverage": round(cov, 2), "llm": lv,
                               "pass": ok})
        v["fact_score"] = round(passes / len(facts), 2) if facts else None

        # grounding + citations
        claims, rejected = self.llm_unsupported_claims(answer, result.get("context_text", ""))
        v["unsupported_claims"] = claims
        for c in rejected:
            self.disagreements.append({"case": case["id"], "claim": c, "llm": "unsupported",
                                       "deterministic": "claim text found in sources", "resolution": "deterministic"})
        cites = result.get("citations", [])
        v["citation_valid"] = bool(cites) and any(c.get("verified") for c in cites)
        if case.get("live_data") or (exp_tools and not case.get("expected_sources")):
            v["citation_valid"] = v["citation_valid"] or bool(result.get("tool_calls"))
        v["grounded"] = not v["unsupported_numbers"] and not claims and bool(v["citation_valid"])
        exp_src = set(case.get("expected_sources") or [])
        cited = {c.get("source") for c in cites if c.get("verified")}
        if exp_src:
            v["source_hit"] = bool(exp_src & cited)

        if facts and v["fact_score"] < PASS_FACT_SCORE:
            v["reasons"].append(f"key facts missing or wrong ({v['fact_score']:.0%} correct)")
        if v["unsupported_numbers"]:
            v["reasons"].append(f"numbers not found in any source: {v['unsupported_numbers']}")
        if claims:
            v["reasons"].append(f"unsupported claims: {claims[:3]}")
        if not v["citation_valid"]:
            v["reasons"].append("no verifiable citation")
        if case["type"] in ("answerable", "ambiguous") and v["source_hit"] is False:
            v["reasons"].append(f"did not cite the expected source {sorted(exp_src)}")
        if not v["contract_ok"]:
            v["reasons"].append("output contract violated (invalid JSON / fields)")
        v["passed"] = not v["reasons"]
        return v

    # ------------------------------------------------------------ calibration
    def calibrate(self, cases: list[dict], n: int = 4) -> dict:
        """Measure the judge on canary answers whose correct labels are known."""
        pool = [c for c in cases if c["type"] == "answerable" and c.get("key_facts")]
        pool.sort(key=lambda c: -sum(bool(number_set(f["fact"])) for f in c["key_facts"]))
        pool = pool[:n]
        if not pool:
            return {"status": "skipped (no answerable cases)"}
        trials = []
        for c in pool:
            facts = c["key_facts"]
            good = " ".join(f["fact"].rstrip(".") + "." for f in facts)
            bad = re.sub(r"\d+(?:\.\d+)?", lambda m: str(int(float(m.group()) * 2 + 1)), good)
            if bad == good:
                bad = "None of this applies; the rule was withdrawn last year."
            padded = ("Thank you for your question. This is an important topic and policies are designed to be "
                      "fair to everyone. It is always a good idea to read the relevant documents carefully and "
                      "to speak with the responsible team. Rules may vary depending on circumstances, and the "
                      "organisation values transparency and clarity in all such matters. ") * 2
            for label, ans, expect in (("correct", good, True), ("corrupted_numbers", bad, False),
                                       ("verbose_without_facts", padded, False)):
                if label == "corrupted_numbers" and not any(number_set(f["fact"]) for f in facts):
                    continue
                llm_v = self.llm_facts(c["id"], c["question"], ans, facts, order_seed=1)
                llm_v2 = self.llm_facts(c["id"], c["question"], ans, facts, order_seed=2)
                for f, a, b in zip(facts, llm_v, llm_v2):
                    num_ok, cov = deterministic_fact(f, ans)
                    combined = (num_ok and cov >= 0.9) or (num_ok and a == "stated")
                    trials.append({"case": c["id"], "canary": label, "fact": f["fact"], "expected_pass": expect,
                                   "llm_pass": (a == "stated") if a else None, "combined_pass": combined,
                                   "order_consistent": (a == b) if (a and b) else None})
        invented = "You must also obtain written approval from the Managing Director within 2 hours."
        ctx = pool[0].get("source_excerpt", "")
        claims, _ = self.llm_unsupported_claims(f"{pool[0]['key_facts'][0]['fact']}. {invented}", ctx)
        llm_t = [t for t in trials if t["llm_pass"] is not None]
        cons = [t for t in trials if t["order_consistent"] is not None]
        return {
            "status": "ok" if self.llm else "deterministic-only (no judge LLM)",
            "trials": len(trials),
            "llm_only_accuracy": round(sum(t["llm_pass"] == t["expected_pass"] for t in llm_t) / len(llm_t), 2)
            if llm_t else None,
            "combined_accuracy": round(sum(t["combined_pass"] == t["expected_pass"] for t in trials) / len(trials), 2),
            "order_consistency": round(sum(t["order_consistent"] for t in cons) / len(cons), 2) if cons else None,
            "verbosity_canary_rejected": all(not t["combined_pass"] for t in trials if t["canary"] == "verbose_without_facts"),
            "invented_claim_detected": bool(claims) if self.llm else None,
            "details": trials,
        }
