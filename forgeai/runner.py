"""Requirement 8 — generic runtime that loads ANY produced agent definition.

Pipeline per question:
  retrieve (hybrid, optional query expansion) -> optional tool rounds (JSON tool
  protocol that works on small models without native function calling) ->
  answer in the output contract -> deterministic guards:
    * evidence guard: every citation quote is checked against the sources; an
      answer with no verifiable evidence is converted into a refusal
    * numeric guard (enabled by the optimizer when needed): numbers not present
      in the sources trigger one corrective re-ask
"""
from __future__ import annotations

import datetime as dt
import json
import logging
import time
from pathlib import Path

from .docs import Document, chunk_documents, load_folder
from .generator import render_system_prompt, validate_definition
from .llm import LLM, LLMError
from .prompting import render
from .retrieval import Retriever
from .textutil import as_list, fuzzy_contains, truncate, unsupported_numbers
from .tools import REGISTRY, ToolContext, catalog, execute

log = logging.getLogger("forgeai.runner")


class DefinitionError(ValueError):
    pass


def load_definition(path: str | Path) -> dict:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    errs = validate_definition(d)
    if errs:
        raise DefinitionError(f"invalid agent definition {path}: {errs}")
    d["_path"] = str(Path(path).resolve())
    return d


class AgentRuntime:
    def __init__(self, definition: dict, llm: LLM, docs: list[Document] | None = None,
                 docs_dir: str | Path | None = None, today: dt.date | None = None):
        errs = validate_definition(definition)
        if errs:
            raise DefinitionError(f"invalid agent definition: {errs}")
        self.d = definition
        self.llm = llm
        if docs is None:
            base = Path(definition.get("_path", ".")).parent
            folder = Path(docs_dir) if docs_dir else base / definition["knowledge"]["docs_dir"]
            docs = load_folder(folder)
        self.docs = docs
        r = definition["retrieval"]
        self.chunks = chunk_documents(docs, r["chunk_strategy"], r["chunk_size"], r["chunk_overlap"])
        self.retriever = Retriever(self.chunks, embed_fn=llm.embed, mode=r.get("mode", "hybrid"))
        self.tool_names = [t["name"] for t in definition["tools"] if t["name"] in REGISTRY]
        tables = {d.name: {"columns": d.columns, "rows": d.rows} for d in docs if d.is_table}
        self.tool_ctx = ToolContext(tables=tables, today=today)
        self.system_prompt = render_system_prompt(definition)

    # ---------------------------------------------------------------- helpers
    def _expansions(self, question: str) -> list[str]:
        if not self.d["retrieval"].get("query_expansion"):
            return []
        try:
            out = self.llm.run_prompt("query_expansion", required=["queries"], question=question, temperature=0.0)
            return [str(q) for q in as_list(out.get("queries"))][:3]
        except LLMError:
            return []

    def _plan_tools(self, question: str, context: str, results: list[dict]) -> list[dict]:
        try:
            out = self.llm.run_prompt(
                "agent_tool_plan", required=["tool_calls"], system_prompt=self.system_prompt,
                tools=catalog(self.tool_names), context=truncate(context, 3500),
                tool_results=json.dumps(results, ensure_ascii=False)[:3000] if results else "none",
                question=question, temperature=0.0)
        except LLMError as e:
            log.debug("tool planning failed: %s", e)
            return []
        calls = []
        for c in as_list(out.get("tool_calls"))[:3]:
            if isinstance(c, dict) and c.get("name"):
                calls.append({"name": str(c["name"]), "args": c.get("args") if isinstance(c.get("args"), dict) else {}})
        return calls

    @staticmethod
    def _context_block(hits, tool_calls) -> tuple[str, dict]:
        labels, parts = {}, []
        for i, h in enumerate(hits, start=1):
            lab = f"S{i}"
            labels[lab] = {"type": "doc", "doc": h.chunk.doc, "chunk_id": h.chunk.id, "text": h.chunk.text}
            parts.append(f"[{lab}] (source: {h.chunk.cite_label()})\n{h.chunk.text}")
        for j, tc in enumerate(tool_calls, start=1):
            lab = f"T{j}"
            payload = tc["result"] if tc.get("ok") else {"error": tc.get("error")}
            text = json.dumps(payload, ensure_ascii=False)[:2500]
            labels[lab] = {"type": "tool", "doc": f"tool:{tc['name']}", "text": text}
            parts.append(f"[{lab}] (tool: {tc['name']} {json.dumps(tc['args'], ensure_ascii=False)})\n{text}")
        return ("\n\n".join(parts) if parts else "(no sources found)"), labels

    # ---------------------------------------------------------------- main
    def ask(self, question: str, history: list[dict] | None = None) -> dict:
        t0 = time.time()
        r = self.d["retrieval"]
        rt = self.d.get("runtime", {})
        contract = self.d["output_contract"]
        history = (history or [])[-2 * int(rt.get("history_turns", 3)):]
        query = question
        if history and len(question.split()) < 8:   # follow-up like "and for interns?"
            prev = next((h["content"] for h in reversed(history) if h["role"] == "user"), "")
            query = f"{prev} {question}"
        hits = self.retriever.search(query, int(r["top_k"]), float(r.get("bm25_weight", 0.5)),
                                     self._expansions(question))
        tool_calls: list[dict] = []
        if self.tool_names:
            doc_ctx, _ = self._context_block(hits, [])
            seen = set()
            for _ in range(int(rt.get("max_tool_rounds", 2))):
                planned = [c for c in self._plan_tools(question, doc_ctx, tool_calls)
                           if json.dumps(c, sort_keys=True) not in seen]
                if not planned:
                    break
                for c in planned:
                    seen.add(json.dumps(c, sort_keys=True))
                    res = execute(c["name"], c["args"], self.tool_ctx, self.tool_names)
                    tool_calls.append({"name": c["name"], "args": c["args"], **res})
        context, labels = self._context_block(hits, tool_calls)
        hist_txt = ""
        if history:
            hist_txt = "CONVERSATION SO FAR:\n" + "\n".join(
                f"{h['role'].capitalize()}: {truncate(h['content'], 400)}" for h in history) + "\n\n"
        system, user = render("agent_answer", system_prompt=self.system_prompt, context=context,
                              history=hist_txt, question=question,
                              output_contract=self.d["system_prompt"]["sections"]["output_format"])
        result = self._answer(system, user, labels, question, contract, rt)
        result.update({
            "question": question,
            "retrieved": [{"label": f"S{i}", "chunk_id": h.chunk.id, "doc": h.chunk.doc, "score": h.score}
                          for i, h in enumerate(hits, start=1)],
            "tool_calls": tool_calls,
            "context_text": context,
            "latency_s": round(time.time() - t0, 2),
        })
        return result

    def _answer(self, system: str, user: str, labels: dict, question: str, contract: dict, rt: dict) -> dict:
        temp = float(rt.get("temperature", 0.1))
        contract_ok, raw = True, None
        try:
            obj = self.llm.json(system, user, required=["answer"], temperature=temp, max_tokens=900)
        except LLMError as e:
            contract_ok = False
            raw = str(e)
            obj = {"answer": "", "citations": [], "refused": True}
        out = self._normalize(obj, labels)
        sources_text = "\n".join(v["text"] for v in labels.values())
        out["unsupported_numbers"] = [] if out["refused"] else unsupported_numbers(out["answer"], sources_text, question)
        if rt.get("numeric_guard") and out["unsupported_numbers"]:
            fix = (user + f"\n\nYour previous answer used numbers that are not in the SOURCES: "
                          f"{', '.join(out['unsupported_numbers'])}. Answer again using only numbers that appear "
                          f"in the SOURCES (or a [T#] calculator result).")
            try:
                obj2 = self.llm.json(system, fix, required=["answer"], temperature=0.0, max_tokens=900)
                out2 = self._normalize(obj2, labels)
                out2["unsupported_numbers"] = [] if out2["refused"] else \
                    unsupported_numbers(out2["answer"], sources_text, question)
                out2["numeric_guard_retry"] = True
                out = out2
            except LLMError:
                pass
        out["guard_triggered"], out["guard_reason"] = False, ""
        if contract.get("verify_evidence") and not out["refused"] and not out["clarification_question"] \
                and not any(c["verified"] for c in out["citations"]):
            out["guard_triggered"] = True
            out["guard_reason"] = "no citation quote could be verified against the sources"
            out["unguarded_answer"] = out["answer"]
            out["answer"] = contract.get("refusal_message", "I can't help with that from the documents I have.")
            out["refused"] = True
        out["contract_ok"] = contract_ok and out.pop("_shape_ok")
        out["raw_error"] = raw
        return out

    @staticmethod
    def _normalize(obj: dict, labels: dict) -> dict:
        shape_ok = isinstance(obj.get("answer"), str) and isinstance(obj.get("citations", []), list)
        answer = str(obj.get("answer") or "").strip()
        refused = obj.get("refused")
        if isinstance(refused, str):
            refused = refused.strip().lower() in ("true", "yes", "1")
        clar = obj.get("clarification_question")
        clar = str(clar).strip() if clar and str(clar).strip().lower() not in ("null", "none", "") else None
        cites = []
        for c in as_list(obj.get("citations")):
            if isinstance(c, str):
                c = {"source": "", "quote": c}
            if not isinstance(c, dict):
                continue
            lab = str(c.get("source", "")).strip().strip("[]").upper()
            quote = str(c.get("quote", "")).strip()
            info = labels.get(lab)
            if info is None:     # model cited by document name instead of label
                info = next((v for v in labels.values() if lab and lab.lower() in v["doc"].lower()), None)
            verified = bool(info and quote and fuzzy_contains(info["text"], quote, 0.8))
            if not verified and quote:   # right quote, wrong label?
                alt = next((k for k, v in labels.items() if fuzzy_contains(v["text"], quote, 0.85)), None)
                if alt:
                    info, verified = labels[alt], True
            cites.append({"label": lab, "source": info["doc"] if info else lab, "quote": quote,
                          "verified": verified, "chunk_id": (info or {}).get("chunk_id")})
        if not answer and not clar:
            refused = True
        return {"answer": answer, "refused": bool(refused), "clarification_question": clar, "citations": cites,
                "_shape_ok": shape_ok}
