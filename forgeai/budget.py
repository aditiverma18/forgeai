"""Token / wall-clock budget for one factory run, with per-stage accounting."""
from __future__ import annotations

import time
from contextlib import contextmanager


class BudgetExceeded(RuntimeError):
    pass


class Budget:
    def __init__(self, max_tokens: int, max_minutes: float):
        self.max_tokens = int(max_tokens)
        self.max_seconds = float(max_minutes) * 60
        self.started = time.time()
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.calls = 0
        self.cache_hits = 0
        self.llm_seconds = 0.0
        self.current_stage = "setup"
        self.by_stage: dict[str, dict] = {}

    @contextmanager
    def stage(self, name: str):
        prev, self.current_stage = self.current_stage, name
        try:
            yield
        finally:
            self.current_stage = prev

    def charge(self, prompt_tokens: int, completion_tokens: int, seconds: float, cached: bool = False):
        st = self.by_stage.setdefault(self.current_stage, {"tokens": 0, "calls": 0, "seconds": 0.0,
                                                           "cache_hits": 0})
        if cached:
            self.cache_hits += 1
            st["cache_hits"] += 1
            return
        self.calls += 1
        self.prompt_tokens += int(prompt_tokens or 0)
        self.completion_tokens += int(completion_tokens or 0)
        self.llm_seconds += seconds
        st["tokens"] += int(prompt_tokens or 0) + int(completion_tokens or 0)
        st["calls"] += 1
        st["seconds"] = round(st["seconds"] + seconds, 2)

    @property
    def used_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def elapsed(self) -> float:
        return time.time() - self.started

    def remaining_fraction(self) -> float:
        tok = 1 - self.used_tokens / self.max_tokens if self.max_tokens else 1.0
        tim = 1 - self.elapsed / self.max_seconds if self.max_seconds else 1.0
        return max(0.0, min(tok, tim))

    def exhausted(self) -> bool:
        return self.remaining_fraction() <= 0

    def check(self) -> None:
        if self.exhausted():
            raise BudgetExceeded(
                f"budget exhausted: {self.used_tokens}/{self.max_tokens} tokens, "
                f"{self.elapsed / 60:.1f}/{self.max_seconds / 60:.1f} min")

    def can_afford(self, tokens: int, seconds: float) -> bool:
        return (self.used_tokens + tokens <= self.max_tokens) and (self.elapsed + seconds <= self.max_seconds)

    def snapshot(self) -> dict:
        return {
            "tokens_used": self.used_tokens,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "llm_calls": self.calls,
            "cache_hits": self.cache_hits,
            "elapsed_minutes": round(self.elapsed / 60, 2),
            "max_tokens": self.max_tokens,
            "max_minutes": round(self.max_seconds / 60, 1),
            "by_stage": self.by_stage,
        }
