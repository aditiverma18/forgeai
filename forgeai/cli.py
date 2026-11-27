"""ForgeAI command line.

  python -m forgeai build    --brief brief.txt --docs docs/ --out runs/x [--mode ...] [--checkpoint] [--tournament]
  python -m forgeai chat     runs/x/agent_definition.json
  python -m forgeai eval     runs/x/agent_definition.json --evals runs/x/03_evals/evalset.json
  python -m forgeai regress  --old-run runs/x --docs new_docs/ --out runs/x_v2
  python -m forgeai compare  --a runs/x/agent_definition.json --b baselines/human.json --evals ... --out ...
  python -m forgeai selftest
  python -m forgeai prompts
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import sys
from pathlib import Path

from .config import Config


def _cfg(args) -> Config:
    return Config.load(getattr(args, "config", None), model=getattr(args, "model", None),
                       judge_model=getattr(args, "judge_model", None), backend=getattr(args, "backend", None),
                       base_url=getattr(args, "base_url", None), embed_model=getattr(args, "embed_model", None),
                       budget_tokens=getattr(args, "budget_tokens", None),
                       budget_minutes=getattr(args, "budget_minutes", None),
                       max_iterations=getattr(args, "max_iterations", None))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="forgeai", description="ForgeAI — the agent that builds agents")
    p.add_argument("--config", help="path to forge.json (default ./forge.json)")
    p.add_argument("--model", help="worker model (default qwen2.5:7b-instruct)")
    p.add_argument("--judge-model", help="judge model, ideally a different family (default llama3.1:8b)")
    p.add_argument("--backend", choices=["ollama", "openai"])
    p.add_argument("--base-url")
    p.add_argument("--embed-model", help="embedding model; '' for BM25 only")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="run the factory end to end")
    b.add_argument("--brief", required=True, help="brief text file (or the brief itself in quotes)")
    b.add_argument("--docs", required=True, help="folder of documents")
    b.add_argument("--out", required=True, help="new run folder")
    b.add_argument("--mode", choices=["interactive", "notes", "unattended"],
                   help="how clarifying questions are answered (default: interactive if a terminal, else unattended)")
    b.add_argument("--notes", help="requester notes file for --mode notes (simulated requester)")
    b.add_argument("--checkpoint", action="store_true", help="human approves/edits requirements before generation")
    b.add_argument("--tournament", action="store_true", help="prompt tournament between 3 system-prompt styles")
    b.add_argument("--budget-tokens", type=int)
    b.add_argument("--budget-minutes", type=float)
    b.add_argument("--max-iterations", type=int, help="0-3 (hard cap 3)")
    b.add_argument("--today", help="reference date YYYY-MM-DD for date-based evals (default: today)")

    c = sub.add_parser("chat", help="chat with any produced agent definition")
    c.add_argument("definition")
    c.add_argument("--docs", help="override knowledge folder")

    e = sub.add_parser("eval", help="run an eval set against a definition")
    e.add_argument("definition")
    e.add_argument("--evals", required=True)
    e.add_argument("--out", help="write results JSON here")

    r = sub.add_parser("regress", help="documents changed: regenerate and re-run the old eval set")
    r.add_argument("--old-run", required=True)
    r.add_argument("--docs", required=True, help="the NEW document folder")
    r.add_argument("--out", required=True)
    r.add_argument("--budget-tokens", type=int)
    r.add_argument("--budget-minutes", type=float)

    k = sub.add_parser("compare", help="compare two definitions on one eval set (factory vs human)")
    k.add_argument("--a", required=True)
    k.add_argument("--b", required=True)
    k.add_argument("--evals", required=True)
    k.add_argument("--out", required=True)
    k.add_argument("--label-a", default="factory")
    k.add_argument("--label-b", default="human")

    sub.add_parser("selftest", help="check model connectivity, JSON mode and embeddings")
    sub.add_parser("prompts", help="list the committed prompt templates")

    args = p.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):     # Windows cp1252 consoles cannot print ⚠️/✅
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")
    cfg = _cfg(args)
    from .llm import LLMError
    try:
        return _dispatch(p, args, cfg)
    except LLMError as e:
        print(f"\nModel error: {e}\nCheck that the model server is running and the models are pulled "
              f"(python -m forgeai selftest).", file=sys.stderr)
        return 2
    except (FileNotFoundError, FileExistsError, ValueError) as e:
        print(f"\nError: {e}", file=sys.stderr)
        return 2


def _dispatch(p, args, cfg) -> int:
    if args.cmd == "build":
        from .factory import Factory, load_text
        mode = args.mode or ("interactive" if sys.stdin.isatty() else "unattended")
        notes = load_text(args.notes) if args.notes else ""
        if mode == "notes" and not notes:
            p.error("--mode notes requires --notes FILE")
        today = dt.date.fromisoformat(args.today) if args.today else None
        Factory(cfg, args.out).build(load_text(args.brief), args.docs, mode=mode, notes=notes,
                                     checkpoint=args.checkpoint, run_tournament=args.tournament, today=today)
    elif args.cmd == "chat":
        from .chat import chat
        chat(args.definition, cfg, args.docs)
    elif args.cmd == "eval":
        from .docs import load_folder
        from .judge import Judge
        from .llm import LLM
        from .loop import run_evals
        from .runner import load_definition
        d = load_definition(args.definition)
        data = json.loads(Path(args.evals).read_text(encoding="utf-8"))
        ref = data["meta"].get("reference_date")
        docs = load_folder(Path(args.definition).parent / d["knowledge"]["docs_dir"])
        ev = run_evals(d, data["cases"], LLM(cfg), Judge(LLM(cfg, "judge"), seed=cfg.seed), docs,
                       dt.date.fromisoformat(ref) if ref else None, print)
        print(json.dumps(ev["scores"], indent=2))
        if args.out:
            Path(args.out).write_text(json.dumps(ev["rows"], indent=2, default=str), encoding="utf-8")
    elif args.cmd == "regress":
        from .regression import regress
        regress(args.old_run, args.docs, args.out, cfg)
    elif args.cmd == "compare":
        from .regression import compare
        compare(args.a, args.b, args.evals, args.out, cfg, args.label_a, args.label_b)
    elif args.cmd == "selftest":
        from .llm import selftest
        rep = selftest(cfg)
        print(json.dumps(rep, indent=2))
        return 0 if all(v.get("status") == "ok" for k, v in rep.items() if k in ("worker", "judge")) else 1
    elif args.cmd == "prompts":
        from .prompting import PROMPT_DIR, list_prompts
        for n in list_prompts():
            print(f"{n:<28} {PROMPT_DIR / (n + '.md')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
