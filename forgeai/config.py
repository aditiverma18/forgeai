"""Factory configuration.

Precedence (lowest -> highest): dataclass defaults, forge.json in the working
directory (or --config path), FORGE_* environment variables, CLI overrides.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, fields
from pathlib import Path


@dataclass
class Config:
    # Worker model: does intake, generation, eval-generation and runs the agent.
    backend: str = "ollama"                 # "ollama" | "openai" (any OpenAI-compatible server)
    base_url: str = "http://localhost:11434"
    model: str = "qwen2.5:7b-instruct"
    api_key: str = ""
    # Judge model: deliberately a DIFFERENT family to reduce self-preference bias.
    judge_backend: str = ""                 # empty -> same as backend
    judge_base_url: str = ""                # empty -> same as base_url
    judge_model: str = "llama3.1:8b"
    judge_api_key: str = ""
    # Embeddings for hybrid retrieval. Empty string -> BM25 only.
    embed_model: str = "nomic-embed-text"

    temperature: float = 0.2
    num_ctx: int = 8192
    timeout_s: int = 300
    use_cache: bool = True
    cache_dir: str = ".forge_cache"
    seed: int = 7

    # Loop + evals
    max_iterations: int = 3                 # hard-capped at 3 by the assignment
    min_eval_cases: int = 20
    target_eval_cases: int = 26
    holdout_fraction: float = 0.3
    stop_at_dev_pass_rate: float = 1.0

    # Budget (stretch goal: budget enforcement)
    budget_tokens: int = 2_000_000
    budget_minutes: float = 180.0

    def __post_init__(self) -> None:
        self.max_iterations = max(0, min(int(self.max_iterations), 3))

    @property
    def j_backend(self) -> str:
        return self.judge_backend or self.backend

    @property
    def j_base_url(self) -> str:
        return self.judge_base_url or self.base_url

    @property
    def j_api_key(self) -> str:
        return self.judge_api_key or self.api_key

    def to_dict(self) -> dict:
        d = asdict(self)
        d["api_key"] = "***" if self.api_key else ""
        d["judge_api_key"] = "***" if self.judge_api_key else ""
        return d

    @classmethod
    def load(cls, path: str | None = None, **overrides) -> "Config":
        values: dict = {}
        cfg_path = Path(path) if path else Path("forge.json")
        if cfg_path.exists():
            values.update(json.loads(cfg_path.read_text(encoding="utf-8")))
        types = {f.name: f.type for f in fields(cls)}
        for name in types:
            env = os.environ.get("FORGE_" + name.upper())
            if env is not None:
                values[name] = env
        values.update({k: v for k, v in overrides.items() if v is not None})
        clean = {}
        for k, v in values.items():
            if k not in types:
                continue
            t = types[k]
            if isinstance(v, str):
                if t in ("int", int):
                    v = int(v)
                elif t in ("float", float):
                    v = float(v)
                elif t in ("bool", bool):
                    v = v.strip().lower() in ("1", "true", "yes", "on")
            clean[k] = v
        return cls(**clean)
