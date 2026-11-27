"""Thin LLM client for small local open models.

* Backends: Ollama (/api/chat) and any OpenAI-compatible server (LM Studio, vLLM,
  llama.cpp server, Groq, ...).
* JSON mode + repair + re-ask on invalid JSON, because 3B–8B models break JSON.
* Disk cache keyed on the full request -> re-runs are cheap and reproducible.
* Every call is charged to the run Budget (stretch goal: budget enforcement).
* A `transport` hook lets tests inject a fake model without monkey-patching.
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Callable, Iterable

import requests

from .budget import Budget
from .config import Config
from .prompting import render
from .textutil import extract_json, sha

log = logging.getLogger("forgeai.llm")

Transport = Callable[[dict], dict]   # request dict -> {"content": str, "prompt_tokens": int, "completion_tokens": int}


class LLMError(RuntimeError):
    pass


class LLM:
    def __init__(self, cfg: Config, role: str = "worker", budget: Budget | None = None,
                 transport: Transport | None = None, embed_transport: Callable | None = None):
        self.cfg = cfg
        self.role = role
        self.budget = budget
        if role == "judge":
            self.backend, self.base_url, self.model, self.api_key = (
                cfg.j_backend, cfg.j_base_url, cfg.judge_model, cfg.j_api_key)
        else:
            self.backend, self.base_url, self.model, self.api_key = (
                cfg.backend, cfg.base_url, cfg.model, cfg.api_key)
        self.base_url = self.base_url.rstrip("/")
        self._transport = transport or self._http_chat
        self._embed_transport = embed_transport or self._http_embed
        self.cache_dir = Path(cfg.cache_dir)
        self._embed_ok: bool | None = None

    # ------------------------------------------------------------------ chat
    def chat(self, messages: list[dict], json_mode: bool = False, temperature: float | None = None,
             max_tokens: int = 1200, seed: int | None = None, use_cache: bool | None = None) -> str:
        temperature = self.cfg.temperature if temperature is None else temperature
        seed = self.cfg.seed if seed is None else seed
        req = {"model": self.model, "messages": messages, "json_mode": json_mode,
               "temperature": temperature, "max_tokens": max_tokens, "seed": seed}
        use_cache = self.cfg.use_cache if use_cache is None else use_cache
        key = sha(json.dumps(req, sort_keys=True), 32)
        cpath = self.cache_dir / "llm" / key[:2] / f"{key}.json"
        if use_cache and cpath.exists():
            try:
                content = json.loads(cpath.read_text(encoding="utf-8"))["content"]
                if self.budget:
                    self.budget.charge(0, 0, 0.0, cached=True)
                return content
            except (json.JSONDecodeError, KeyError):
                pass
        if self.budget:
            self.budget.check()
        t0 = time.time()
        resp = self._transport(req)
        dt = time.time() - t0
        if self.budget:
            self.budget.charge(resp.get("prompt_tokens", 0), resp.get("completion_tokens", 0), dt)
        content = resp.get("content") or ""
        if use_cache and content:
            cpath.parent.mkdir(parents=True, exist_ok=True)
            cpath.write_text(json.dumps({"request": req, "content": content}), encoding="utf-8")
        return content

    def complete(self, system: str, user: str, **kw) -> str:
        return self.chat([{"role": "system", "content": system}, {"role": "user", "content": user}], **kw)

    def json(self, system: str, user: str, required: Iterable[str] = (), retries: int = 2,
             expect: type = dict, **kw):
        """Ask for JSON; repair, validate required keys, and re-ask with the error on failure."""
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        required = list(required)
        last_err = ""
        for attempt in range(retries + 1):
            text = self.chat(messages, json_mode=True, **kw)
            try:
                obj = extract_json(text)
                if expect is dict and isinstance(obj, list) and len(obj) == 1 and isinstance(obj[0], dict):
                    obj = obj[0]
                if not isinstance(obj, expect):
                    raise ValueError(f"expected a JSON {expect.__name__}, got {type(obj).__name__}")
                if expect is dict:
                    missing = [k for k in required if k not in obj]
                    if missing:
                        raise ValueError(f"missing keys: {missing}")
                return obj
            except ValueError as e:
                last_err = str(e)
                log.debug("JSON attempt %d failed (%s)", attempt + 1, last_err)
                messages = messages + [
                    {"role": "assistant", "content": text[:2000]},
                    {"role": "user", "content": f"That reply was invalid ({last_err}). Reply again with ONLY "
                                                f"the JSON, no prose, no code fences."
                                                + (f" Required keys: {required}." if required else "")},
                ]
        raise LLMError(f"[{self.role}:{self.model}] no valid JSON after {retries + 1} attempts: {last_err}")

    def run_prompt(self, prompt_name: str, /, required: Iterable[str] = (), retries: int = 2,
                   expect: type = dict, temperature: float | None = None, max_tokens: int = 1200,
                   **variables):
        """Render a committed prompt template from forgeai/prompts and return parsed JSON."""
        system, user = render(prompt_name, **variables)
        return self.json(system, user, required=required, retries=retries, expect=expect,
                         temperature=temperature, max_tokens=max_tokens)

    # ------------------------------------------------------------ embeddings
    def embed(self, texts: list[str]) -> list[list[float]] | None:
        """Embeddings with per-text disk cache. Returns None if embeddings are unavailable."""
        if not texts:
            return []
        if not self.cfg.embed_model or self._embed_ok is False:
            return None
        out: list = [None] * len(texts)
        todo_idx, todo_txt = [], []
        edir = self.cache_dir / "emb" / sha(self.cfg.embed_model, 8)
        for i, t in enumerate(texts):
            p = edir / f"{sha(t, 32)}.json"
            if p.exists():
                out[i] = json.loads(p.read_text())
            else:
                todo_idx.append(i)
                todo_txt.append(t)
        try:
            for start in range(0, len(todo_txt), 32):
                batch = todo_txt[start:start + 32]
                vecs = self._embed_transport(batch)
                for j, v in enumerate(vecs):
                    i = todo_idx[start + j]
                    out[i] = v
                    p = edir / f"{sha(texts[i], 32)}.json"
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_text(json.dumps(v))
            self._embed_ok = True
            return out
        except Exception as e:  # noqa: BLE001 - any failure -> degrade to BM25, but say so
            log.warning("Embeddings unavailable (%s); falling back to BM25-only retrieval.", e)
            self._embed_ok = False
            return None

    # ------------------------------------------------------------- transports
    def _headers(self) -> dict:
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    def _openai_url(self, path: str) -> str:
        base = self.base_url if self.base_url.endswith("/v1") else self.base_url + "/v1"
        return base + path

    def _http_chat(self, req: dict) -> dict:
        try:
            if self.backend == "ollama":
                body = {"model": req["model"], "messages": req["messages"], "stream": False,
                        "options": {"temperature": req["temperature"], "num_ctx": self.cfg.num_ctx,
                                    "seed": req["seed"], "num_predict": req["max_tokens"]}}
                if req["json_mode"]:
                    body["format"] = "json"
                r = requests.post(self.base_url + "/api/chat", json=body, timeout=self.cfg.timeout_s)
                r.raise_for_status()
                d = r.json()
                return {"content": d.get("message", {}).get("content", ""),
                        "prompt_tokens": d.get("prompt_eval_count", 0),
                        "completion_tokens": d.get("eval_count", 0)}
            body = {"model": req["model"], "messages": req["messages"], "temperature": req["temperature"],
                    "max_tokens": req["max_tokens"], "seed": req["seed"]}
            if req["json_mode"]:
                body["response_format"] = {"type": "json_object"}
            r = requests.post(self._openai_url("/chat/completions"), json=body, headers=self._headers(),
                              timeout=self.cfg.timeout_s)
            if r.status_code == 400 and req["json_mode"]:   # some servers reject response_format
                body.pop("response_format", None)
                r = requests.post(self._openai_url("/chat/completions"), json=body, headers=self._headers(),
                                  timeout=self.cfg.timeout_s)
            r.raise_for_status()
            d = r.json()
            usage = d.get("usage") or {}
            return {"content": d["choices"][0]["message"]["content"],
                    "prompt_tokens": usage.get("prompt_tokens", 0),
                    "completion_tokens": usage.get("completion_tokens", 0)}
        except requests.RequestException as e:
            raise LLMError(f"[{self.role}] {self.backend} call to {self.base_url} failed: {e}") from e

    def _http_embed(self, texts: list[str]) -> list[list[float]]:
        if self.cfg.backend == "ollama":
            r = requests.post(self.cfg.base_url.rstrip("/") + "/api/embed",
                              json={"model": self.cfg.embed_model, "input": texts}, timeout=self.cfg.timeout_s)
            r.raise_for_status()
            return r.json()["embeddings"]
        r = requests.post(self._openai_url("/embeddings"), json={"model": self.cfg.embed_model, "input": texts},
                          headers=self._headers(), timeout=self.cfg.timeout_s)
        r.raise_for_status()
        return [d["embedding"] for d in r.json()["data"]]


def selftest(cfg: Config) -> dict:
    """Connectivity + JSON-mode + embeddings smoke test for `forge selftest`."""
    report = {}
    for role in ("worker", "judge"):
        llm = LLM(cfg, role=role)
        try:
            obj = llm.json("Reply with JSON only.", 'Return exactly {"ok": true, "sum": <2+3 as a number>}.',
                           required=["ok"], use_cache=False)
            report[role] = {"model": llm.model, "status": "ok", "reply": obj}
        except Exception as e:  # noqa: BLE001
            report[role] = {"model": llm.model, "status": "error", "error": str(e)}
    emb = LLM(cfg).embed(["hello world"])
    report["embeddings"] = {"model": cfg.embed_model,
                            "status": "ok" if emb else "unavailable (BM25-only retrieval will be used)"}
    if cfg.model == cfg.judge_model:
        report["warning"] = ("Judge model equals worker model: self-preference bias risk. "
                             "Set judge_model to a different model family.")
    return report
