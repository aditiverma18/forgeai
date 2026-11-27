"""End-to-end factory: brief + documents -> tested agent + evidence.

  0 inputs      copy brief + documents into the run folder (self-contained run)
  1 intake      inspect docs, <=5 questions, requirements          (req. 1)
  2 guard       groundability check, flags + refusals               (req. 2)
    checkpoint  optional human approval/edit                        (stretch)
  3 generate    declarative agent definition                        (req. 3)
  4 evals       generated + validated eval set, judge calibration   (req. 4, 5)
    tournament  optional prompt tournament                          (stretch)
  5 loop        critic -> targeted fix -> re-run, <=3 iterations    (req. 6)
  6 report      definition, scorecard, honest report                (req. 7)
"""
from __future__ import annotations

import datetime as dt
import json
import logging
import shutil
import sys
from pathlib import Path
from typing import Callable

from . import __version__
from .budget import Budget, BudgetExceeded
from .config import Config
from .docs import chunk_documents, doc_hashes, load_folder
from .evalgen import EvalGenerator
from .generator import generate_definition, select_tools, tournament_candidates
from .groundability import apply_to_requirements, assess
from .intake import (collect_answers, generate_questions, human_checkpoint, inspect_documents,
                     render_requirements_md, write_requirements)
from .judge import Judge
from .llm import LLM
from .loop import _portable, _save, optimize, tournament
from .prompting import PROMPT_DIR
from .report import write_all
from .retrieval import Retriever

log = logging.getLogger("forgeai.factory")


class Factory:
    def __init__(self, cfg: Config, run_dir: str | Path, transport=None, judge_transport=None,
                 embed_transport=None, ask: Callable[[str], str] | None = None,
                 progress: Callable[[str], None] | None = None):
        self.cfg = cfg
        self.run_dir = Path(run_dir)
        self.budget = Budget(cfg.budget_tokens, cfg.budget_minutes)
        self.llm = LLM(cfg, "worker", self.budget, transport=transport, embed_transport=embed_transport)
        self.judge_llm = LLM(cfg, "judge", self.budget, transport=judge_transport or transport,
                             embed_transport=embed_transport)
        self.ask = ask
        self.say = progress or (lambda m: print(m, flush=True))

    def preflight(self) -> None:
        """Fail fast (before any file is written) if either model is unreachable."""
        for llm in (self.llm, self.judge_llm):
            llm.chat([{"role": "user", "content": "Reply with the word OK."}], max_tokens=5, use_cache=False)

    def _stage(self, n: str, title: str) -> None:
        self.say(f"\n=== [{n}] {title} ===")

    def build(self, brief: str, docs_dir: str | Path, mode: str = "unattended", notes: str = "",
              checkpoint: bool = False, run_tournament: bool = False, requirements: dict | None = None,
              today: dt.date | None = None) -> dict:
        rd = self.run_dir
        if rd.exists() and any(rd.iterdir()):
            raise FileExistsError(f"run folder {rd} is not empty; choose a new --out")
        self.preflight()
        today = today or dt.date.today()
        started = dt.datetime.now().isoformat(timespec="seconds")

        # ---- 0 inputs
        self._stage("0", "Inputs")
        (rd / "00_inputs").mkdir(parents=True)
        (rd / "00_inputs" / "brief.txt").write_text(brief.strip() + "\n", encoding="utf-8")
        if notes:
            (rd / "00_inputs" / "requester_notes.md").write_text(notes, encoding="utf-8")
        shutil.copytree(docs_dir, rd / "knowledge")
        shutil.copytree(PROMPT_DIR, rd / "prompts_used")
        docs = load_folder(rd / "knowledge")
        _save(rd / "00_inputs" / "docs_manifest.json", {"documents": doc_hashes(docs), "source_folder": str(docs_dir)})
        self.say(f"{len(docs)} document(s): " + ", ".join(d.name for d in docs))
        preview = chunk_documents(docs, "heading", 1200, 180)
        retriever = Retriever(preview, embed_fn=self.llm.embed, mode="hybrid")
        emb_ok = retriever.effective_mode == "hybrid"
        self.say(f"Retrieval mode available: {retriever.effective_mode}")

        # ---- 1 intake
        if requirements is None:
            self._stage("1", "Intake interview")
            with self.budget.stage("intake"):
                inv = inspect_documents(docs, self.llm)
                questions = generate_questions(brief, inv, self.llm)
                self.say(f"{len(questions)} clarifying question(s) (max 5), answer mode: {mode}")
                transcript = collect_answers(questions, mode, brief, inv, self.llm, notes=notes, ask=self.ask)
                for t in transcript:
                    self.say(f"  Q: {t['question']}\n  A [{t['source']}]: {t['answer']}")
                req = write_requirements(brief, inv, transcript, self.llm)
            _save(rd / "01_requirements" / "intake_transcript.json",
                  {"answer_mode": mode, "questions": questions, "transcript": transcript, "inventory": inv})

            # ---- 2 groundability
            self._stage("2", "Groundability guard")
            with self.budget.stage("groundability"):
                report = assess(req, preview, retriever, self.llm)
            req = apply_to_requirements(req, report)
            _save(rd / "01_requirements" / "groundability.json", report)
            self.say(report["summary"])
            for fl in report["flags"]:
                self.say(f"  ⚠️  {fl}")
        else:
            self._stage("1-2", "Reusing existing requirements; re-checking groundability on the new documents")
            req = strip_guard(requirements)
            with self.budget.stage("groundability"):
                report = assess(req, preview, retriever, self.llm)
            req = apply_to_requirements(req, report)
            _save(rd / "01_requirements" / "groundability.json", report)
            self.say(report["summary"])
            for fl in report["flags"]:
                self.say(f"  ⚠️  {fl}")
        if checkpoint:
            req = human_checkpoint(req, ask=self.ask)
        _save(rd / "01_requirements" / "requirements.json", req)
        (rd / "01_requirements" / "requirements.md").write_text(render_requirements_md(req), encoding="utf-8")

        # ---- 3 generate
        self._stage("3", "Agent generation")
        with self.budget.stage("generate"):
            tools = select_tools(req, docs, self.llm)
            defn = generate_definition(req, docs, preview, self.llm, emb_ok, style="rules", tools=tools)
        self.say("Tools attached: " + (", ".join(t["name"] for t in defn["tools"]) or "none"))
        for d in defn["tool_decisions"]:
            self.say(f"  {d['tool']:<13} {'ATTACH' if d['attach'] else 'skip  '}  {d['reason']}")
        _save(rd / "02_agent" / "agent_definition.v0.json", _portable(defn, "../knowledge"))

        # ---- 4 evals
        self._stage("4", "Eval generation + judge calibration")
        r = defn["retrieval"]
        chunks = chunk_documents(docs, r["chunk_strategy"], r["chunk_size"], r["chunk_overlap"])
        eval_retriever = Retriever(chunks, embed_fn=self.llm.embed, mode=r["mode"])
        with self.budget.stage("evalgen"):
            gen = EvalGenerator(req, docs, chunks, eval_retriever, [t["name"] for t in defn["tools"]], self.llm,
                                seed=self.cfg.seed, today=today)
            cases, ev_meta = gen.generate(self.cfg.target_eval_cases, self.cfg.min_eval_cases,
                                          self.cfg.holdout_fraction)
        _save(rd / "03_evals" / "evalset.json", {"meta": ev_meta, "cases": cases})
        _save(rd / "03_evals" / "generation_log.json", ev_meta["validation"])
        self.say(f"{len(cases)} eval cases: {ev_meta['by_type']} (dev {ev_meta['by_split']['dev']}, "
                 f"holdout {ev_meta['by_split']['holdout']})")
        judge = Judge(self.judge_llm, seed=self.cfg.seed,
                      max_answer_words=defn["output_contract"].get("max_answer_words", 180))
        with self.budget.stage("judge_calibration"):
            calib = judge.calibrate(cases)
        _save(rd / "03_evals" / "judge_calibration.json", calib)
        self.say(f"Judge calibration: combined accuracy {calib.get('combined_accuracy')}, "
                 f"LLM-only {calib.get('llm_only_accuracy')}, order consistency {calib.get('order_consistency')}")

        tour = None
        if run_tournament:
            self._stage("4b", "Prompt tournament")
            with self.budget.stage("tournament"):
                cands = tournament_candidates(defn, req, self.llm)
                for c in cands:
                    _save(rd / "02_agent" / f"candidate_{c['system_prompt']['style']}.json", _portable(c, "../knowledge"))
                defn, tour = tournament(cands, cases, self.llm, judge, docs, today, self.budget, self.say)
            _save(rd / "02_agent" / "tournament.json", tour)
            self.say(f"Tournament winner: {tour['winner']}")

        # ---- 5 loop
        self._stage("5", "Critic–optimizer loop")
        try:
            opt = optimize(defn, cases, req, self.llm, judge, docs, self.budget, self.cfg.max_iterations,
                           self.cfg.stop_at_dev_pass_rate, rd, today, self.say)
        except BudgetExceeded as e:
            raise SystemExit(f"Budget exhausted before the baseline evaluation finished: {e}. "
                             f"Raise --budget-tokens/--budget-minutes.") from e
        final = _portable(opt["best_definition"], "knowledge")
        final["final_from_iteration"] = opt["best_iteration"]
        _save(rd / "agent_definition.json", final)
        _save(rd / "judge_disagreements.json", judge.disagreements)

        # ---- 6 report
        self._stage("6", "Report")
        meta = {"run_name": rd.name, "started_at": started, "finished_at": dt.datetime.now().isoformat(timespec="seconds"),
                "factory_version": __version__, "python": sys.version.split()[0], "answer_mode": mode,
                "models": {"worker": self.cfg.model, "judge": self.cfg.judge_model,
                           "embeddings": self.cfg.embed_model or "none"},
                "config": self.cfg.to_dict(), "budget": self.budget.snapshot(), "reference_date": today.isoformat()}
        _save(rd / "run_meta.json", meta)
        run = {"requirements": req, "definition": final, "optimization": opt, "judge_calibration": calib,
               "judge_disagreements": len(judge.disagreements), "evalset_meta": ev_meta, "cases": cases,
               "tournament": tour, "meta": meta}
        write_all(rd, run)
        s = opt["best_eval"]["scores"]
        self.say(f"\nDone. Final: {s['passed']}/{s['total']} pass ({s['pass_rate']:.0%}); dev {s['dev_pass_rate']}, "
                 f"holdout {s['holdout_pass_rate']}. Stop reason: {opt['stop_reason']}")
        self.say(f"Agent: {rd / 'agent_definition.json'}\nReport: {rd / 'report.md'}")
        return {"run_dir": str(rd), "scores": s, "stop_reason": opt["stop_reason"]}


def strip_guard(req: dict) -> dict:
    """Remove a previous run's groundability annotations so the guard can re-run on new documents."""
    req = json.loads(json.dumps(req))
    req["must_refuse_topics"] = [t for t in req["must_refuse_topics"] if not t.get("from_guard")]
    for t in req["must_answer_topics"] + req.get("capabilities_needed", []):
        t.pop("groundability", None)
    req.pop("groundability", None)
    return req


def load_text(path_or_text: str) -> str:
    p = Path(path_or_text)
    return p.read_text(encoding="utf-8") if p.exists() and p.is_file() else path_or_text


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
