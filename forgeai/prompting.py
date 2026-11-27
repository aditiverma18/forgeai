"""Loads the committed prompt templates in forgeai/prompts/*.md.

Each template has a `### SYSTEM` and a `### USER` section. Variables use
`${name}` (string.Template), so JSON braces inside templates need no escaping.
Every file's first line is `TASK: <name>` so traces and tests can identify it.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from string import Template

PROMPT_DIR = Path(__file__).parent / "prompts"


@lru_cache(maxsize=None)
def load_prompt(name: str) -> tuple[str, str]:
    path = PROMPT_DIR / f"{name}.md"
    if not path.exists():
        raise FileNotFoundError(f"prompt template not found: {path}")
    text = path.read_text(encoding="utf-8")
    if "### SYSTEM" not in text or "### USER" not in text:
        raise ValueError(f"prompt {name} must contain '### SYSTEM' and '### USER' sections")
    head, rest = text.split("### SYSTEM", 1)
    system, user = rest.split("### USER", 1)
    task = head.strip().splitlines()[0] if head.strip() else f"TASK: {name}"
    return f"{task}\n{system.strip()}", user.strip()


def _stringify(v) -> str:
    if isinstance(v, (dict, list)):
        return json.dumps(v, indent=1, ensure_ascii=False)
    return "" if v is None else str(v)


def render(prompt_name: str, /, **variables) -> tuple[str, str]:
    system, user = load_prompt(prompt_name)
    vals = {k: _stringify(v) for k, v in variables.items()}
    return Template(system).safe_substitute(vals), Template(user).safe_substitute(vals)


def list_prompts() -> list[str]:
    return sorted(p.stem for p in PROMPT_DIR.glob("*.md"))
