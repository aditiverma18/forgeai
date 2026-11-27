"""Stretch goals: regression mode and factory-vs-human baseline comparison.

regress: documents changed -> regenerate the agent (reusing the old requirements,
re-checking groundability), then run the OLD eval set against the NEW agent and
classify every case that used to pass and now fails:
  * stale: source removed        – the eval's source document no longer exists
  * stale: facts changed         – the key facts are no longer in the new document
  * REGRESSION                   – facts still in the documents, the agent broke

compare: run two agent definitions on the same eval set (e.g. factory-built vs a
hand-written baseline) and report where each one wins.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

from .config import Config
from .docs import load_folder
from .evalgen import fact_supported
from .factory import Factory, load_text
from .judge import Judge
from .llm import LLM
from .loop import run_evals
from .runner import load_definition


def _read(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def regress(old_run: str | Path, new_docs: str | Path, out: str | Path, cfg: Config, **factory_kw) -> dict:
    old_run, out = Path(old_run), Path(out)
    old_req = _read(old_run / "01_requirements" / "requirements.json")
    old_set = _read(old_run / "03_evals" / "evalset.json")
    old_final = _read(old_run / "agent_definition.json")
    it = old_final.get("final_from_iteration", 0)
    old_rows = _read(old_run / "04_iterations" / f"iter_{it}" / "results.json")
    old_pass = {r["case_id"]: r["verdict"]["passed"] for r in old_rows}
    old_hashes = _read(old_run / "00_inputs" / "docs_manifest.json")["documents"]
    brief = (old_run / "00_inputs" / "brief.txt").read_text(encoding="utf-8")

    f = Factory(cfg, out, **factory_kw)
    f.build(brief, new_docs, requirements=old_req)

    docs = load_folder(out / "knowledge")
    new_hashes = {d.name: d.sha for d in docs}
    texts = {d.name: d.text for d in docs}
    diff = {"added": sorted(set(new_hashes) - set(old_hashes)), "removed": sorted(set(old_hashes) - set(new_hashes)),
            "changed": sorted(n for n in set(old_hashes) & set(new_hashes) if old_hashes[n] != new_hashes[n])}
    ref = old_set["meta"].get("reference_date")
    today = dt.date.fromisoformat(ref) if ref else None
    new_defn = load_definition(out / "agent_definition.json")
    judge = Judge(f.judge_llm, seed=cfg.seed)
    ev = run_evals(new_defn, old_set["cases"], f.llm, judge, docs, today, f.say)
    rows = []
    for case, r in zip(old_set["cases"], ev["rows"]):
        was, now = old_pass.get(case["id"]), r["verdict"]["passed"]
        status = "still passing" if was and now else ("fixed" if now else ("still failing" if was is False else "failing"))
        if was and not now:
            srcs = {k["source"] for k in case.get("key_facts", []) if not str(k["source"]).startswith("tool:")}
            if any(s in diff["removed"] for s in srcs):
                status = "stale: source removed"
            elif any(s in diff["changed"] and not fact_supported(k["fact"], texts.get(s, ""))
                     for k in case.get("key_facts", []) for s in [k["source"]]):
                status = "stale: facts changed in documents"
            else:
                status = "REGRESSION"
        rows.append({"case_id": case["id"], "type": case["type"], "question": case["question"], "status": status,
                     "failure": r["failure"]})
    summary = {s: sum(1 for x in rows if x["status"] == s) for s in
               ("still passing", "fixed", "REGRESSION", "stale: facts changed in documents", "stale: source removed",
                "still failing", "failing")}
    result = {"old_run": str(old_run), "new_run": str(out), "doc_diff": diff, "summary": summary,
              "old_eval_on_new_agent": ev["scores"], "cases": rows}
    (out / "regression_report.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    L = [f"# Regression report", "", f"Old run `{old_run}` → new run `{out}`", "",
         f"Documents — added: {diff['added'] or 'none'}; removed: {diff['removed'] or 'none'}; "
         f"changed: {diff['changed'] or 'none'}", "", "| status | cases |", "|---|---|"]
    L += [f"| {k} | {v} |" for k, v in summary.items() if v]
    L += ["", "## Cases that changed status", ""]
    for x in rows:
        if x["status"] not in ("still passing", "still failing", "failing"):
            why = f" — {x['failure']['category']}: {x['failure']['explanation']}" if x["failure"] else ""
            L.append(f"- `{x['case_id']}` **{x['status']}**: {x['question']}{why}")
    (out / "regression_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    f.say(f"Regression report: {out / 'regression_report.md'}")
    return result


def compare(def_a: str, def_b: str, evalset: str, out: str | Path, cfg: Config,
            label_a: str = "factory", label_b: str = "human", **llm_kw) -> dict:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    data = _read(Path(evalset))
    ref = data["meta"].get("reference_date")
    today = dt.date.fromisoformat(ref) if ref else None
    llm = LLM(cfg, "worker", transport=llm_kw.get("transport"), embed_transport=llm_kw.get("embed_transport"))
    judge = Judge(LLM(cfg, "judge", transport=llm_kw.get("judge_transport") or llm_kw.get("transport")), seed=cfg.seed)
    res = {}
    for label, path in ((label_a, def_a), (label_b, def_b)):
        d = load_definition(path)
        docs = load_folder(Path(path).parent / d["knowledge"]["docs_dir"])
        res[label] = run_evals(d, data["cases"], llm, judge, docs, today, print)
    a_pass = {r["case_id"]: r["verdict"]["passed"] for r in res[label_a]["rows"]}
    b_pass = {r["case_id"]: r["verdict"]["passed"] for r in res[label_b]["rows"]}
    a_wins = [c for c in a_pass if a_pass[c] and not b_pass.get(c)]
    b_wins = [c for c in a_pass if b_pass.get(c) and not a_pass[c]]
    types = sorted({r["type"] for r in res[label_a]["rows"]})
    L = [f"# {label_a} vs {label_b}", "", f"Eval set: `{evalset}` ({len(a_pass)} cases)", "",
         f"| metric | {label_a} | {label_b} |", "|---|---|---|"]
    for k in ("pass_rate", "dev_pass_rate", "holdout_pass_rate", "hallucinations", "refusal_accuracy",
              "wrong_refusal_rate"):
        L.append(f"| {k} | {res[label_a]['scores'][k]} | {res[label_b]['scores'][k]} |")
    for t in types:
        L.append(f"| {t} | {res[label_a]['scores']['by_type'][t]['pass_rate']} | "
                 f"{res[label_b]['scores']['by_type'][t]['pass_rate']} |")
    qs = {r["case_id"]: r["question"] for r in res[label_a]["rows"]}
    L += ["", f"## Where {label_a} wins ({len(a_wins)})", ""] + [f"- `{c}` {qs[c]}" for c in a_wins]
    L += ["", f"## Where {label_b} wins ({len(b_wins)})", ""] + [f"- `{c}` {qs[c]}" for c in b_wins]
    (out / "comparison.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    summary = {label_a: res[label_a]["scores"], label_b: res[label_b]["scores"],
               f"{label_a}_wins": a_wins, f"{label_b}_wins": b_wins}
    (out / "comparison.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(f"Comparison written to {out / 'comparison.md'}")
    return summary


__all__ = ["regress", "compare", "load_text"]
