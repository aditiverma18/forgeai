"""Requirement 7 — honest reporting.

Writes scorecard.json, iteration_log.json and report.md. The report leads with
the final number AND how much to trust it: 95% confidence interval (small eval
sets are noisy), dev-vs-holdout gap (over-fitting), measured judge accuracy on
canaries, judge/deterministic disagreements, and every remaining failure with
its category and evidence-based explanation.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from .loop import CASE_TYPES


def wilson(passed: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = passed / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (round(max(0, centre - half), 3), round(min(1, centre + half), 3))


def _pct(x) -> str:
    return "—" if x is None else f"{x:.0%}"


def scorecard(opt: dict) -> dict:
    rows = []
    for it in opt["iterations"]:
        s = it.get("scores")
        if not s:
            rows.append({"iteration": it["iteration"], "status": it["note"]})
            continue
        rows.append({"iteration": it["iteration"], "accepted": it["accepted"], "pass_rate": s["pass_rate"],
                     "dev_pass_rate": s["dev_pass_rate"], "holdout_pass_rate": s["holdout_pass_rate"],
                     "passed": s["passed"], "total": s["total"],
                     "by_type": {t: v["pass_rate"] for t, v in s["by_type"].items()},
                     "hallucinations": s["hallucinations"], "refusal_accuracy": s["refusal_accuracy"],
                     "wrong_refusal_rate": s["wrong_refusal_rate"],
                     "grounded_rate_when_answering": s["grounded_rate_when_answering"],
                     "failures_by_category": s["failures_by_category"], "tokens": it.get("tokens"),
                     "minutes": it.get("minutes")})
    fs = opt["best_eval"]["scores"]
    return {"iterations": rows, "final": {"from_iteration": opt["best_iteration"], **fs,
                                          "ci95": wilson(fs["passed"], fs["total"])},
            "stop_reason": opt["stop_reason"]}


def iteration_log(opt: dict) -> list[dict]:
    out = []
    for it in opt["iterations"]:
        out.append({k: it.get(k) for k in ("iteration", "note", "accepted", "dev_pass_rate_before",
                                           "dev_pass_rate_after", "newly_fixed", "newly_broken", "tokens",
                                           "minutes")} |
                   {"score_overall_after": (it.get("scores") or {}).get("pass_rate"),
                    "score_overall_before": (it.get("scores_before") or {}).get("pass_rate"),
                    "changes": it.get("changes", [])})
    return out


def render(run: dict) -> str:
    req, opt, defn = run["requirements"], run["optimization"], run["definition"]
    sc = scorecard(opt)
    f = sc["final"]
    cal = run.get("judge_calibration", {})
    meta = run["meta"]
    lo, hi = f["ci95"]
    L = [f"# ForgeAI report — {defn['name']}", "",
         f"Run `{meta['run_name']}` · {meta['finished_at']} · worker `{meta['models']['worker']}` · "
         f"judge `{meta['models']['judge']}` · embeddings `{meta['models']['embeddings']}` "
         f"(effective retrieval: {f.get('retrieval_mode_effective', '?')})", "",
         "## Bottom line", "",
         f"**{f['passed']}/{f['total']} eval cases pass ({_pct(f['pass_rate'])}; 95% CI {_pct(lo)}–{_pct(hi)}).** "
         f"Dev {_pct(f['dev_pass_rate'])}, holdout {_pct(f['holdout_pass_rate'])}. "
         f"Final definition comes from iteration {f['from_iteration']} — the earliest iteration with the best dev "
         f"score (later changes that scored the same add complexity without measured benefit, so they are not "
         f"shipped). Loop stop reason: {sc['stop_reason']}.", ""]

    # ---- trust
    L += ["## How much to trust this number", ""]
    gap = None
    if f["dev_pass_rate"] is not None and f["holdout_pass_rate"] is not None:
        gap = f["dev_pass_rate"] - f["holdout_pass_rate"]
    L.append(f"- **Sample size:** {f['total']} cases → the 95% interval is ±{(hi - lo) / 2:.0%}. Differences smaller "
             f"than that between iterations are noise.")
    if gap is not None:
        L.append(f"- **Over-fitting check:** the optimizer only saw dev failures. Dev−holdout gap = {gap:+.0%}"
                 + (" — the fixes may be tuned to the dev cases." if gap > 0.15 else " — no strong sign of over-fitting."))
    if cal.get("trials"):
        L.append(f"- **Judge calibration** ({cal['trials']} canary judgements with known labels): LLM-only accuracy "
                 f"{_pct(cal.get('llm_only_accuracy'))}, combined (deterministic + LLM) accuracy "
                 f"{_pct(cal.get('combined_accuracy'))}, order consistency {_pct(cal.get('order_consistency'))}, "
                 f"padded-but-empty answers rejected: {cal.get('verbosity_canary_rejected')}, "
                 f"invented claim detected: {cal.get('invented_claim_detected')}.")
    L.append(f"- **Judge vs deterministic disagreements:** {run.get('judge_disagreements', 0)} (resolved in favour of "
             f"the deterministic check; listed in `judge_disagreements.json`).")
    ev = run["evalset_meta"]
    val = ev["validation"]
    L.append(f"- **Eval set:** {ev['count']} generated cases ({', '.join(f'{k} {v}' for k, v in ev['by_type'].items() if v)}); "
             f"{val['rejected']} generated candidates were rejected by validation "
             f"({', '.join(f'{k}: {v}' for k, v in val['rejections_by_reason'].items()) or 'none'})."
             + ("" if ev["meets_minimum"] else f" ⚠️ Below the required minimum of {ev['minimum']}."))
    L.append("- **Same-family bias:** cases are generated by the worker model; questions may be easier for it than "
             "real user questions. Ambiguous-phrasing cases partially offset this.")
    if any(c.get("live_data") for c in run["cases"]):
        L.append("- **Live data:** weather cases check tool use only; the forecast content cannot be verified offline.")
    L.append("")

    # ---- groundability
    g = req.get("groundability", {})
    L += ["## Groundability guard (requirements stage)", "", g.get("summary", "not run")]
    L += [f"- ⚠️ {x}" for x in g.get("flags", [])] or ["- No gaps flagged."]
    L.append("")

    # ---- definition
    r = defn["retrieval"]
    L += ["## Agent definition (final)", "",
          f"- **Prompt style:** {defn['system_prompt']['style']}",
          f"- **Retrieval:** {r['mode']} · chunking {r['chunk_strategy']} {r['chunk_size']} chars "
          f"(overlap {r['chunk_overlap']}) · top_k {r['top_k']} · BM25 weight {r.get('bm25_weight')} · "
          f"query expansion {r.get('query_expansion')}",
          f"- **Runtime guards:** evidence verification {defn['output_contract'].get('verify_evidence')}, numeric guard "
          f"{defn['runtime'].get('numeric_guard')}, temperature {defn['runtime'].get('temperature')}",
          "- **Retrieval rationale:** " + "; ".join(r.get("rationale", [])), "", "**Tool selection**", "",
          "| tool | attached | model proposed | decision reason |", "|---|---|---|---|"]
    for d in defn.get("tool_decisions", []):
        L.append(f"| {d['tool']} | {'✅' if d['attach'] else '—'} | {'yes' if d['llm_proposed'] else 'no'} | {d['reason']} |")
    L.append("")
    if run.get("tournament"):
        t = run["tournament"]
        L += ["## Prompt tournament", "", f"Evaluated on {len(t['subset_case_ids'])} dev cases. Winner: **{t['winner']}** "
              f"(tie-break: {t['tie_break']}).", "", "| style | pass rate | hallucinations | prompt chars |",
              "|---|---|---|---|"]
        L += [f"| {c['style']} | {_pct(c['pass_rate'])} | {c['hallucinations']} | {c['prompt_chars']} |"
              for c in t["candidates"]]
        L.append("")

    # ---- scorecard
    L += ["## Per-iteration scorecard", "",
          "| iter | status | overall | dev | holdout | " + " | ".join(CASE_TYPES) +
          " | halluc. | wrong refusals | tokens |", "|" + "---|" * (8 + len(CASE_TYPES))]
    for row in sc["iterations"]:
        if "status" in row:
            L.append(f"| {row['iteration']} | {row['status']} |" + " |" * (6 + len(CASE_TYPES)))
            continue
        status = "reverted" if not row["accepted"] else ("**shipped**" if row["iteration"] == f["from_iteration"]
                                                         else "accepted")
        L.append(f"| {row['iteration']} | {status} | {_pct(row['pass_rate'])} | "
                 f"{_pct(row['dev_pass_rate'])} | {_pct(row['holdout_pass_rate'])} | "
                 + " | ".join(_pct(row["by_type"].get(t)) for t in CASE_TYPES)
                 + f" | {row['hallucinations']} | {_pct(row['wrong_refusal_rate'])} | {row.get('tokens') or 0:,} |")
    L.append("")

    # ---- changes
    L += ["## Change log (every fix the optimizer applied)", ""]
    any_change = False
    for it in opt["iterations"]:
        for c in it.get("changes", []):
            any_change = True
            L.append(f"- **Iteration {it['iteration']} · {c['category']} → `{c['target']}`** "
                     f"({c['method']}; {'kept' if it['accepted'] else 'reverted'})  \n"
                     f"  Why: {c['rationale']}  \n"
                     f"  Change: `{str(c['before'])[:120]}` → `{str(c['after'])[:160]}`  \n"
                     f"  Addressed {len(c['addressed_failures'])} failure(s) {c['addressed_failures']}; "
                     f"now passing: {c.get('now_passing', [])}. Dev score "
                     f"{_pct(it.get('dev_pass_rate_before'))} → {_pct(it.get('dev_pass_rate_after'))}; "
                     f"newly broken: {it.get('newly_broken') or 'none'}.")
    if not any_change:
        L.append("- No changes were applied.")
    L.append("")

    # ---- remaining failures
    fails = opt["best_eval"]["failures"]
    L += ["## What still fails and why", ""]
    if not fails:
        L.append("No eval case fails. Treat this with suspicion: the eval set may be too easy (see trust section).")
    else:
        cats = {}
        for fl in fails:
            cats.setdefault(fl["category"], []).append(fl)
        L.append("Failure categories: " + ", ".join(f"{k} {len(v)}" for k, v in cats.items()) + ".")
        L.append("")
        for cat, fl_list in cats.items():
            L.append(f"### {cat} ({len(fl_list)})")
            L.append("")
            for fl in fl_list:
                L.append(f"- `{fl['case_id']}` ({fl['split']}) — {fl['explanation']}  \n"
                         f"  Q: {fl['question']}  \n  Agent: {fl['answer'][:240] or '(no answer)'}")
            L.append("")
        L.append("Likely next steps a human engineer should take: " + "; ".join(
            {"retrieval_miss": "inspect chunking of the failing sources or add domain synonyms",
             "hallucination": "review the source passages for these cases; consider a larger model",
             "wrong_refusal": "check whether the source wording is too indirect for the model",
             "prompt_defect": "hand-edit the named prompt section"}[c] for c in cats) + ".")
    L.append("")

    # ---- cost
    b = meta["budget"]
    L += ["## Cost", "", f"{b['tokens_used']:,} tokens over {b['llm_calls']} LLM calls ({b['cache_hits']} cache hits), "
          f"{b['elapsed_minutes']} min wall-clock (budget {b['max_tokens']:,} tokens / {b['max_minutes']} min).", "",
          "| stage | tokens | calls | seconds |", "|---|---|---|---|"]
    L += [f"| {k} | {v['tokens']:,} | {v['calls']} | {v['seconds']} |" for k, v in b["by_stage"].items()]
    L += ["", "## Artifacts", "",
          "`01_requirements/` requirements + intake transcript + groundability · `02_agent/` initial definition(s) · "
          "`03_evals/` generated eval set + validation log + judge calibration · `04_iterations/iter_N/` definition and "
          "per-case results for every iteration · `agent_definition.json` final agent · `scorecard.json` · "
          "`iteration_log.json` · `prompts_used/` exact prompt templates.", ""]
    return "\n".join(L)


def write_all(run_dir: Path, run: dict) -> None:
    (run_dir / "scorecard.json").write_text(json.dumps(scorecard(run["optimization"]), indent=2, default=str),
                                            encoding="utf-8")
    (run_dir / "iteration_log.json").write_text(json.dumps(iteration_log(run["optimization"]), indent=2, default=str),
                                                encoding="utf-8")
    (run_dir / "report.md").write_text(render(run), encoding="utf-8")
