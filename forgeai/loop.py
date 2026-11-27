"""Eval harness + requirement 6 (critic–optimizer loop) + stretch goals
(prompt tournament, budget-based early stopping).

Loop rules:
* iteration 0 = baseline; at most 3 fix iterations (hard cap)
* the optimizer only sees DEV failures; HOLDOUT is reported, never optimized on
* every change is logged with what/why/which cases/score before & after
* an iteration that lowers the dev score is REVERTED (logged, not hidden)
* stop early when: all dev cases pass, no untried targeted fix remains, the next
  iteration is not affordable within the budget, or two consecutive iterations
  gained nothing ("stopped paying for itself")
"""
from __future__ import annotations

import datetime as dt
import json
import logging
import time
from collections import Counter
from pathlib import Path
from typing import Callable

from .budget import Budget, BudgetExceeded
from .critic import CATEGORIES, classify
from .docs import Document
from .judge import Judge
from .llm import LLM
from .optimizer import Optimizer
from .runner import AgentRuntime

log = logging.getLogger("forgeai.loop")

CASE_TYPES = ["answerable", "multi_doc", "ambiguous", "out_of_scope", "unsupported", "tool"]


def _rate(vs: list[dict]) -> float | None:
    return round(sum(v["passed"] for v in vs) / len(vs), 3) if vs else None


def summarize(verdicts: list[dict], failures: list[dict]) -> dict:
    dev = [v for v in verdicts if v["split"] == "dev"]
    hold = [v for v in verdicts if v["split"] == "holdout"]
    answered = [v for v in verdicts if v["behavior"] == "answered" and v["expected_behavior"] != "refuse"]
    refuse = [v for v in verdicts if v["expected_behavior"] == "refuse"]
    should_answer = [v for v in verdicts if v["expected_behavior"] != "refuse"]
    return {
        "pass_rate": _rate(verdicts), "dev_pass_rate": _rate(dev), "holdout_pass_rate": _rate(hold),
        "passed": sum(v["passed"] for v in verdicts), "total": len(verdicts),
        "by_type": {t: {"pass_rate": _rate([v for v in verdicts if v["type"] == t]),
                        "n": sum(1 for v in verdicts if v["type"] == t)} for t in CASE_TYPES
                    if any(v["type"] == t for v in verdicts)},
        "grounded_rate_when_answering": _rate([{"passed": bool(v["grounded"])} for v in answered]),
        "refusal_accuracy": _rate([{"passed": v["behavior"] == "refused"} for v in refuse]),
        "wrong_refusal_rate": _rate([{"passed": v["behavior"] == "refused"} for v in should_answer]),
        "hallucinations": sum(1 for v in verdicts if v.get("unsupported_numbers") or v.get("unsupported_claims")),
        "failures_by_category": {c: sum(1 for f in failures if f["category"] == c) for c in CATEGORIES},
    }


def run_evals(defn: dict, cases: list[dict], llm: LLM, judge: Judge, docs: list[Document],
              today: dt.date | None = None, progress: Callable[[str], None] | None = None) -> dict:
    rt = AgentRuntime(defn, llm, docs=docs, today=today)
    rows = []
    t0 = time.time()
    for i, case in enumerate(cases, start=1):
        try:
            res = rt.ask(case["question"])
        except BudgetExceeded:
            raise
        except Exception as e:  # noqa: BLE001 — a crashing case is a failed case, not a crashed factory
            log.exception("case %s crashed", case["id"])
            res = {"question": case["question"], "answer": "", "refused": True, "citations": [], "retrieved": [],
                   "tool_calls": [], "contract_ok": False, "context_text": "", "error": f"{type(e).__name__}: {e}"}
        verdict = judge.score(case, res)
        fail = None if verdict["passed"] else classify(case, res, verdict, rt.retriever, int(defn["retrieval"]["top_k"]))
        rows.append({"case_id": case["id"], "type": case["type"], "split": case.get("split", "dev"),
                     "question": case["question"], "expected_behavior": case["expected_behavior"],
                     "answer": res.get("answer", ""), "unguarded_answer": res.get("unguarded_answer"),
                     "refused": res.get("refused"), "clarification_question": res.get("clarification_question"),
                     "citations": res.get("citations", []), "retrieved": res.get("retrieved", []),
                     "tool_calls": res.get("tool_calls", []), "latency_s": res.get("latency_s"),
                     "verdict": verdict, "failure": fail, "error": res.get("error")})
        if progress:
            progress(f"  [{i}/{len(cases)}] {case['id']:<9} {'PASS' if verdict['passed'] else 'FAIL'}"
                     + (f"  ({fail['category']}: {fail['subcause']})" if fail else ""))
    verdicts = [r["verdict"] for r in rows]
    failures = [r["failure"] for r in rows if r["failure"]]
    scores = summarize(verdicts, failures)
    scores["eval_minutes"] = round((time.time() - t0) / 60, 2)
    scores["retrieval_mode_effective"] = rt.retriever.effective_mode
    return {"rows": rows, "failures": failures, "scores": scores}


def _save(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def _portable(defn: dict, docs_rel: str) -> dict:
    d = {k: v for k, v in defn.items() if not k.startswith("_")}
    d["knowledge"] = dict(d["knowledge"], docs_dir=docs_rel)
    return d


# ---------------------------------------------------------------- tournament

def tournament(candidates: list[dict], cases: list[dict], llm: LLM, judge: Judge, docs: list[Document],
               today, budget: Budget, progress=None, subset: int = 12) -> tuple[dict, dict]:
    """Stretch goal: pick the best system prompt on a stratified DEV subset."""
    dev = [c for c in cases if c.get("split") == "dev"]
    by_type: dict[str, list[dict]] = {}
    for c in dev:
        by_type.setdefault(c["type"], []).append(c)
    picked, i = [], 0
    while len(picked) < min(subset, len(dev)):
        for t in sorted(by_type):
            if i < len(by_type[t]) and len(picked) < subset:
                picked.append(by_type[t][i])
        i += 1
    table = []
    for cand in candidates:
        style = cand["system_prompt"]["style"]
        if progress:
            progress(f"Tournament: evaluating '{style}' prompt on {len(picked)} dev cases")
        ev = run_evals(cand, picked, llm, judge, docs, today)
        table.append({"style": style, "pass_rate": ev["scores"]["pass_rate"],
                      "hallucinations": ev["scores"]["hallucinations"],
                      "prompt_chars": sum(len(v) for v in cand["system_prompt"]["sections"].values()),
                      "failures_by_category": ev["scores"]["failures_by_category"]})
    order = sorted(range(len(candidates)), key=lambda k: (-(table[k]["pass_rate"] or 0), table[k]["hallucinations"],
                                                         table[k]["prompt_chars"]))
    winner = candidates[order[0]]
    return winner, {"subset_case_ids": [c["id"] for c in picked], "candidates": table,
                    "winner": winner["system_prompt"]["style"],
                    "tie_break": "pass rate, then fewer hallucinations, then shorter prompt"}


# ---------------------------------------------------------------- main loop

def optimize(defn0: dict, cases: list[dict], req: dict, llm: LLM, judge: Judge, docs: list[Document],
             budget: Budget, max_iterations: int, stop_at: float, run_dir: Path, today=None,
             progress: Callable[[str], None] | None = None) -> dict:
    say = progress or (lambda m: log.info(m))
    opt = Optimizer(req, llm)
    iters_dir = run_dir / "04_iterations"
    iterations: list[dict] = []
    stop_reason = f"reached the maximum of {max_iterations} iterations"

    say("Iteration 0 (baseline): running evals")
    tok0, t0 = budget.used_tokens, time.time()
    with budget.stage("eval"):
        cur_ev = run_evals(defn0, cases, llm, judge, docs, today, say)
    iter_cost = (budget.used_tokens - tok0, time.time() - t0)
    current = defn0
    _save(iters_dir / "iter_0" / "agent_definition.json", _portable(current, "../../knowledge"))
    _save(iters_dir / "iter_0" / "results.json", cur_ev["rows"])
    iterations.append({"iteration": 0, "changes": [], "scores": cur_ev["scores"], "accepted": True,
                       "note": "baseline", "tokens": iter_cost[0], "minutes": round(iter_cost[1] / 60, 2)})
    best = {"defn": current, "ev": cur_ev, "iteration": 0}
    no_gain_streak = 0

    for i in range(1, max_iterations + 1):
        dev_rate = cur_ev["scores"]["dev_pass_rate"] or 0.0
        if dev_rate >= stop_at:
            stop_reason = f"all dev cases pass (dev pass rate {dev_rate:.0%}) after iteration {i - 1}"
            break
        dev_fail = [f for f in cur_ev["failures"] if f["split"] == "dev"]
        if not dev_fail:
            stop_reason = "no dev failures left to fix (remaining failures are holdout-only)"
            break
        with budget.stage("optimize"):
            fixes = opt.propose(current, dev_fail)
        if not fixes:
            stop_reason = f"no untried targeted fix left for the remaining failures (before iteration {i})"
            break
        if not budget.can_afford(int(iter_cost[0] * 1.1), iter_cost[1] * 1.1):
            stop_reason = (f"budget: iteration {i} would cost ~{iter_cost[0]:,} tokens / "
                           f"{iter_cost[1] / 60:.1f} min, more than what remains")
            break
        candidate = opt.apply(current, fixes, i)
        say(f"Iteration {i}: applying {len(fixes)} targeted fix(es): " + "; ".join(f.fix_id for f in fixes))
        tok0, t0 = budget.used_tokens, time.time()
        try:
            with budget.stage("eval"):
                new_ev = run_evals(candidate, cases, llm, judge, docs, today, say)
        except BudgetExceeded as e:
            stop_reason = f"budget exhausted during iteration {i} ({e}); kept best completed iteration"
            iterations.append({"iteration": i, "changes": [f.to_dict() for f in fixes], "scores": None,
                               "accepted": False, "note": "aborted: budget exhausted"})
            break
        iter_cost = (budget.used_tokens - tok0, time.time() - t0)
        before_pass = {r["case_id"]: r["verdict"]["passed"] for r in cur_ev["rows"]}
        after_pass = {r["case_id"]: r["verdict"]["passed"] for r in new_ev["rows"]}
        changes = []
        for fx in fixes:
            d = fx.to_dict()
            d["addressed_failures"] = fx.case_ids
            d["now_passing"] = [c for c in fx.case_ids if after_pass.get(c)]
            changes.append(d)
        newly_broken = [c for c, ok in before_pass.items() if ok and not after_pass.get(c)]
        newly_fixed = [c for c, ok in before_pass.items() if not ok and after_pass.get(c)]
        new_dev = new_ev["scores"]["dev_pass_rate"] or 0.0
        accepted = new_dev >= dev_rate
        rec = {"iteration": i, "changes": changes, "scores_before": cur_ev["scores"], "scores": new_ev["scores"],
               "dev_pass_rate_before": dev_rate, "dev_pass_rate_after": new_dev,
               "newly_fixed": newly_fixed, "newly_broken": newly_broken, "accepted": accepted,
               "note": "accepted" if accepted else "REVERTED: dev score dropped, previous definition kept",
               "tokens": iter_cost[0], "minutes": round(iter_cost[1] / 60, 2)}
        iterations.append(rec)
        _save(iters_dir / f"iter_{i}" / "agent_definition.json", _portable(candidate, "../../knowledge"))
        _save(iters_dir / f"iter_{i}" / "results.json", new_ev["rows"])
        say(f"Iteration {i}: dev {dev_rate:.0%} -> {new_dev:.0%}, overall "
            f"{cur_ev['scores']['pass_rate']:.0%} -> {new_ev['scores']['pass_rate']:.0%} "
            f"({'accepted' if accepted else 'REVERTED'})")
        if accepted:
            current, cur_ev = candidate, new_ev
            b = best["ev"]["scores"]
            if (new_dev, new_ev["scores"]["pass_rate"]) > (b["dev_pass_rate"] or 0, b["pass_rate"] or 0):
                best = {"defn": current, "ev": cur_ev, "iteration": i}
        no_gain_streak = no_gain_streak + 1 if new_dev <= dev_rate else 0
        if no_gain_streak >= 2:
            stop_reason = f"stopped after iteration {i}: two consecutive iterations gained nothing on dev"
            break
    return {"best_definition": best["defn"], "best_iteration": best["iteration"], "best_eval": best["ev"],
            "iterations": iterations, "stop_reason": stop_reason,
            "remaining_failure_categories": dict(Counter(f["category"] for f in best["ev"]["failures"]))}
