"""Tool registry the factory chooses from.

Four tools: csv_lookup, calculator, weather (open-meteo, keyless), current_date.
Each tool declares the *evidence* that justifies attaching it; the generator only
attaches a tool when the brief/requirements contain that evidence (an HR agent
with a weather tool is a factory defect).
"""
from __future__ import annotations

import ast
import datetime as dt
import math
import operator
import re
from dataclasses import dataclass, field
from typing import Any, Callable

import requests

from .textutil import normalize, tokenize


@dataclass
class ToolSpec:
    name: str
    description: str
    args: dict[str, str]
    evidence_patterns: list[str]           # regexes over brief + requirements text
    requires_csv: bool = False
    fn: Callable[..., Any] | None = field(default=None, repr=False)

    def catalog_entry(self) -> dict:
        return {"name": self.name, "description": self.description, "args": self.args}


class ToolContext:
    """Runtime context handed to tools (CSV tables loaded from the knowledge folder)."""

    def __init__(self, tables: dict[str, dict] | None = None, today: dt.date | None = None):
        self.tables = tables or {}          # name -> {"columns": [...], "rows": [...]}
        self.today = today


# ------------------------------------------------------------------ calculator

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow,
        ast.USub: operator.neg, ast.UAdd: operator.pos}
_FUNCS = {"round": round, "min": min, "max": max, "abs": abs, "sum": lambda *a: sum(a),
          "sqrt": math.sqrt, "ceil": math.ceil, "floor": math.floor}


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("exponent too large")
        return _OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS:
        return _FUNCS[node.func.id](*[_eval(a) for a in node.args])
    raise ValueError(f"unsupported expression element: {ast.dump(node)[:60]}")


def calculator(ctx: ToolContext, expression: str) -> dict:
    expr = str(expression).replace("×", "*").replace("÷", "/").replace("^", "**")
    expr = re.sub(r"(?<=\d),(?=\d{3}\b)", "", expr)          # 1,250 -> 1250
    expr = re.sub(r"[$€£₹%]|usd|inr|eur", "", expr, flags=re.I)
    if len(expr) > 200:
        raise ValueError("expression too long")
    value = _eval(ast.parse(expr.strip(), mode="eval"))
    if isinstance(value, float):
        value = round(value, 6)
    return {"expression": expr.strip(), "result": value}


# ------------------------------------------------------------------ current date

def current_date(ctx: ToolContext, add_days: int | str = 0, business_days: bool = False) -> dict:
    today = ctx.today or dt.date.today()
    n = int(float(add_days or 0))
    target = today
    if business_days:
        step = 1 if n >= 0 else -1
        left = abs(n)
        while left:
            target += dt.timedelta(days=step)
            if target.weekday() < 5:
                left -= 1
    else:
        target = today + dt.timedelta(days=n)
    out = {"today": today.isoformat(), "weekday": today.strftime("%A")}
    if n:
        out.update({"add_days": n, "business_days": bool(business_days), "result_date": target.isoformat(),
                    "result_weekday": target.strftime("%A")})
    return out


# ------------------------------------------------------------------ csv lookup

def csv_lookup(ctx: ToolContext, query: str = "", column: str = "", value: str = "", file: str = "",
               limit: int = 8) -> dict:
    if not ctx.tables:
        raise ValueError("no CSV tables loaded")
    names = [n for n in ctx.tables if not file or normalize(file) in normalize(n)] or list(ctx.tables)
    limit = max(1, min(int(limit or 8), 25))
    results = []
    for name in names:
        table = ctx.tables[name]
        cols = table["columns"]
        col_match = None
        if column:
            col_match = next((c for c in cols if normalize(c) == normalize(column)), None) or \
                next((c for c in cols if normalize(column) in normalize(c)), None)
        for r in table["rows"]:
            if col_match and value:
                cell = normalize(r.get(col_match, ""))
                if normalize(value) not in cell:
                    continue
                score = 10.0 if cell == normalize(value) else 5.0
            elif value or query:
                q = tokenize(value or query)
                if not q:
                    continue
                row_toks = set(tokenize(" ".join(r.values())))
                hits = sum(1 for t in q if t in row_toks)
                if hits == 0:
                    continue
                exact_id = any(normalize(value or query) == normalize(v) for v in r.values())
                score = hits / len(q) + (5 if exact_id else 0)
            else:
                score = 0.1
            results.append((score, name, r))
    results.sort(key=lambda x: -x[0])
    rows = [{"file": n, **r} for _, n, r in results[:limit]]
    return {"matches": len(results), "returned": len(rows), "rows": rows,
            "columns": {n: ctx.tables[n]["columns"] for n in names}}


# ------------------------------------------------------------------ weather

def weather(ctx: ToolContext, location: str = "", latitude: float | None = None, longitude: float | None = None,
            days: int = 3) -> dict:
    if latitude is None or longitude is None:
        if not location:
            raise ValueError("give a location name or latitude/longitude")
        g = requests.get("https://geocoding-api.open-meteo.com/v1/search",
                         params={"name": location, "count": 1}, timeout=20).json()
        if not g.get("results"):
            raise ValueError(f"location not found: {location}")
        top = g["results"][0]
        latitude, longitude = top["latitude"], top["longitude"]
        location = f"{top.get('name')}, {top.get('country', '')}".strip(", ")
    r = requests.get("https://api.open-meteo.com/v1/forecast", params={
        "latitude": latitude, "longitude": longitude, "current": "temperature_2m,wind_speed_10m,precipitation",
        "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum,wind_speed_10m_max",
        "forecast_days": max(1, min(int(days or 3), 7)), "timezone": "auto"}, timeout=20)
    r.raise_for_status()
    d = r.json()
    return {"location": location or f"{latitude},{longitude}", "current": d.get("current"), "daily": d.get("daily"),
            "units": {"temperature": "°C", "wind": "km/h", "precipitation": "mm"}}


# ------------------------------------------------------------------ registry

REGISTRY: dict[str, ToolSpec] = {
    "csv_lookup": ToolSpec(
        name="csv_lookup",
        description="Look up rows in the agent's CSV tables. Use for exact values (part numbers, prices, "
                    "stock, codes). Either column+value for an exact field match, or query for keyword search.",
        args={"query": "keywords to search across all columns (optional)",
              "column": "column name for an exact field match (optional)",
              "value": "value to match in that column (optional)",
              "file": "CSV file name if there are several (optional)"},
        evidence_patterns=[r"\blook ?up\b", r"\bcatalog(ue)?\b", r"\bstock\b", r"\binventory\b", r"\bpart (no|number)",
                           r"\bprice", r"\bsku\b", r"\btable\b", r"\bspreadsheet\b", r"\bcsv\b", r"\brecords?\b",
                           r"\blist of\b", r"\bavailability\b", r"\bin stock\b", r"\blead time"],
        requires_csv=True, fn=csv_lookup),
    "calculator": ToolSpec(
        name="calculator",
        description="Evaluate an arithmetic expression exactly, e.g. '12 * 450.5 * 1.18'. Use for totals, costs, "
                    "quantities, percentages and any other number you would otherwise compute in your head.",
        args={"expression": "arithmetic expression using + - * / ** ( ) round min max"},
        evidence_patterns=[r"\bcalculat", r"\btotal", r"\bcost estimate", r"\bestimate (the )?(cost|total|price)",
                           r"\bhow much\b", r"\bcompute", r"\bsum\b", r"\bpercent", r"\bmultiply",
                           r"\border (value|cost|total)", r"\bquantit(y|ies)\b.*\b(cost|price|total)",
                           r"\bpro-?rat", r"\baccru"],
        fn=calculator),
    "current_date": ToolSpec(
        name="current_date",
        description="Return today's date and weekday; optionally add N calendar or business days to get a "
                    "future date (e.g. delivery date from a lead time).",
        args={"add_days": "integer days to add (optional, default 0)",
              "business_days": "true to count only Mon-Fri (optional)"},
        evidence_patterns=[r"\btoday\b", r"\bcurrent date\b", r"\bdeadline", r"\bdue date", r"\bdelivery date",
                           r"\bexpected (delivery|arrival)", r"\bwhen will\b", r"\bdays? from now\b",
                           r"\blead time", r"\bexpir", r"\bhow many days (until|left)", r"\bthis (week|month)\b",
                           r"\bdate arithmetic\b", r"\bdate calculation"],
        fn=current_date),
    "weather": ToolSpec(
        name="weather",
        description="Live weather forecast from open-meteo (no key) for a place name or coordinates: "
                    "temperature, wind, precipitation for up to 7 days.",
        args={"location": "place name, e.g. 'Rotterdam' (or give latitude and longitude)",
              "latitude": "optional float", "longitude": "optional float", "days": "1-7, default 3"},
        evidence_patterns=[r"\bweather\b", r"\bforecast\b", r"\bwind (speed|conditions)", r"\brain(fall)?\b",
                           r"\bstorm", r"\bsea state\b", r"\btemperature (at|in|outside)\b", r"\bmeteo"],
        fn=weather),
}


def evidence_for(tool: str, text: str) -> list[str]:
    """Regex evidence snippets in text that justify attaching `tool`."""
    spec = REGISTRY[tool]
    t = normalize(text)
    found = []
    for pat in spec.evidence_patterns:
        m = re.search(pat, t)
        if m:
            s = t.rfind(" ", 0, max(0, m.start() - 25)) + 1
            e = t.find(" ", min(len(t), m.end() + 25))
            found.append(t[s:e if e != -1 else len(t)].strip(" ,.;:"))
    return found


def catalog(names: list[str] | None = None) -> list[dict]:
    return [REGISTRY[n].catalog_entry() for n in (names or list(REGISTRY))]


def execute(name: str, args: dict | None, ctx: ToolContext, allowed: list[str]) -> dict:
    """Run a tool call from the agent. Never raises: errors come back as data."""
    if name not in allowed:
        return {"ok": False, "error": f"tool '{name}' is not attached to this agent"}
    spec = REGISTRY.get(name)
    if spec is None or spec.fn is None:
        return {"ok": False, "error": f"unknown tool '{name}'"}
    args = dict(args or {})
    valid = set(spec.args) | {"limit"}
    clean = {k: v for k, v in args.items() if k in valid and v not in (None, "")}
    try:
        return {"ok": True, "result": spec.fn(ctx, **clean)}
    except Exception as e:  # noqa: BLE001 - tool errors are returned to the agent, not raised
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}
