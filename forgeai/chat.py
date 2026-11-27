"""Requirement 8 — minimal generic chat runner (CLI). Loads ANY agent definition.

Commands inside the chat:  /sources  (show retrieved chunks for the last answer)
                           /tools    (show tool calls for the last answer)
                           /reset    (clear conversation history)
                           /quit
"""
from __future__ import annotations

import json
import textwrap

from .config import Config
from .llm import LLM
from .runner import AgentRuntime, load_definition


def format_answer(res: dict) -> str:
    lines = []
    if res.get("clarification_question"):
        lines.append(f"? {res['clarification_question']}")
    else:
        lines.append(textwrap.fill(res.get("answer", ""), 100) if "\n" not in res.get("answer", "")
                     else res.get("answer", ""))
    cites = [c for c in res.get("citations", []) if c.get("verified")]
    if cites:
        lines.append("")
        for c in cites:
            lines.append(f"  [{c['label']}] {c['source']}: \"{c['quote'][:140]}\"")
    if res.get("guard_triggered"):
        lines.append(f"  (guard: {res['guard_reason']})")
    if res.get("tool_calls"):
        lines.append("  tools: " + ", ".join(f"{t['name']}({'ok' if t.get('ok') else 'error'})"
                                             for t in res["tool_calls"]))
    return "\n".join(lines)


def chat(definition_path: str, cfg: Config, docs_dir: str | None = None) -> None:
    defn = load_definition(definition_path)
    llm = LLM(cfg, "worker")
    rt = AgentRuntime(defn, llm, docs_dir=docs_dir)
    print(f"\n{defn['name']} — {defn['description'][:200]}")
    print(f"tools: {', '.join(rt.tool_names) or 'none'} · {len(rt.chunks)} chunks · retrieval "
          f"{rt.retriever.effective_mode} · model {llm.model}")
    print("Type a question. Commands: /sources /tools /reset /quit\n")
    history: list[dict] = []
    last: dict = {}
    while True:
        try:
            q = input("you › ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q:
            continue
        if q in ("/quit", "/exit"):
            break
        if q == "/reset":
            history.clear()
            print("(history cleared)")
            continue
        if q == "/sources":
            for r in last.get("retrieved", []):
                print(f"  [{r['label']}] {r['chunk_id']} score={r['score']}")
            continue
        if q == "/tools":
            print(json.dumps(last.get("tool_calls", []), indent=1, ensure_ascii=False)[:3000])
            continue
        last = rt.ask(q, history)
        print("agent › " + format_answer(last).replace("\n", "\n        ") + "\n")
        history += [{"role": "user", "content": q}, {"role": "assistant", "content": last.get("answer", "")}]
