"""Deterministic text helpers shared by retrieval, judging and validation.

Everything here is pure Python and LLM-free on purpose: these functions are
the "ground truth" checks the rest of the pipeline uses to catch the small
model when it is wrong.
"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from typing import Any, Iterable

STOPWORDS = set(
    """a an the and or but if then else of to in on at for from by with without about as is are
    was were be been being this that these those it its i you he she we they them our your their
    my me do does did doing have has had having can could should would will shall may might must
    not no nor so than too very just also any all each every some such only own same other into
    over under again further once here there when where why how what which who whom whose up down
    out off above below between through during before after while because until against both few
    more most per via please tell know want need get""".split()
)

NUMBER_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
    "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
    "seventy": 70, "eighty": 80, "ninety": 90, "hundred": 100,
}

_WORD_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
_NUM_RE = re.compile(r"(?<![a-z0-9])(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?(?![a-z])", re.I)
_LIST_MARKER_RE = re.compile(r"^\s*(?:\d+[.)]|[-*•])\s+", re.M)


def sha(text: str | bytes, n: int = 16) -> str:
    if isinstance(text, str):
        text = text.encode("utf-8")
    return hashlib.sha256(text).hexdigest()[:n]


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text or "")
    text = text.encode("ascii", "ignore").decode("ascii").lower()
    text = text.replace("’", "'")
    return re.sub(r"\s+", " ", text).strip()


def stem(word: str) -> str:
    """Tiny suffix stripper — enough to match 'policies'/'policy', 'approved'/'approval'."""
    if len(word) <= 4 or word.isdigit():
        return word
    for suf, rep in (("ies", "y"), ("ings", ""), ("ing", ""), ("ed", ""), ("es", ""),
                     ("al", ""), ("s", "")):
        if word.endswith(suf) and len(word) - len(suf) >= 3:
            return word[: -len(suf)] + rep
    return word


def tokenize(text: str, keep_stopwords: bool = False) -> list[str]:
    toks = _WORD_RE.findall(normalize(text))
    if not keep_stopwords:
        toks = [t for t in toks if t not in STOPWORDS]
    return [stem(t) for t in toks]


def content_words(text: str) -> set[str]:
    return {t for t in tokenize(text) if len(t) > 1}


def coverage(needle: str, haystack: str) -> float:
    """Fraction of needle's content words that occur in haystack (0..1)."""
    n = content_words(needle)
    if not n:
        return 1.0
    h = content_words(haystack)
    return len(n & h) / len(n)


def jaccard(a: str, b: str) -> float:
    sa, sb = content_words(a), content_words(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def _canon_number(int_part: str, frac: str | None) -> str:
    value = float(int_part.replace(",", "") + (frac or ""))
    if value.is_integer():
        return str(int(value))
    return ("%f" % value).rstrip("0").rstrip(".")


def extract_numbers(text: str, strip_list_markers: bool = True) -> list[str]:
    """Canonical numeric strings in text: '1,250.00' -> '1250', 'fifteen' -> '15'."""
    t = text or ""
    if strip_list_markers:
        t = _LIST_MARKER_RE.sub(" ", t)
    out = [_canon_number(m.group(1), m.group(2)) for m in _NUM_RE.finditer(t)]
    for w in re.findall(r"[a-z]+", normalize(t)):
        if w in NUMBER_WORDS:
            out.append(str(NUMBER_WORDS[w]))
    return out


def number_set(text: str) -> set[str]:
    return set(extract_numbers(text))


def _fmt(v: float) -> str:
    v = round(v, 4)
    if float(v).is_integer():
        return str(int(v))
    return ("%.4f" % v).rstrip("0").rstrip(".")


def derived_numbers(numbers: Iterable[str], limit: int = 60) -> set[str]:
    """Numbers reachable by one arithmetic step from the given ones.

    Used so that '1.5 days/month -> 18 days/year' is not flagged as a hallucinated
    number while '17 days' still is. Also accepts 2-decimal roundings.
    """
    vals = []
    for n in list(dict.fromkeys(numbers))[:limit]:
        try:
            vals.append(float(n))
        except ValueError:
            continue
    out: set[str] = set()
    for i, a in enumerate(vals):
        for b in vals[i:]:
            cands = [a + b, abs(a - b), a * b]
            if b:
                cands.append(a / b)
            if a:
                cands.append(b / a)
            for v in cands:
                if abs(v) < 1e9:
                    out.add(_fmt(v))
                    out.add(_fmt(round(v, 2)))
    return out


def fuzzy_contains(haystack: str, needle: str, threshold: float = 0.85) -> bool:
    """True if needle appears verbatim (normalized) or nearly all its words are present
    inside one local window of haystack."""
    h, n = normalize(haystack), normalize(needle)
    if not n:
        return False
    if n in h:
        return True
    ntoks = content_words(n)
    if not ntoks:
        return False
    words = h.split()
    win = max(len(n.split()) * 3, 30)
    step = max(win // 3, 1)
    for start in range(0, max(len(words) - win, 0) + 1, step):
        window = " ".join(words[start:start + win])
        if len(ntoks & content_words(window)) / len(ntoks) >= threshold:
            return True
    return False


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])|\n{2,}|\n(?=\s*[-*•\d])", text or "")
    return [p.strip() for p in parts if p and len(p.strip()) > 2]


def truncate(text: str, max_chars: int) -> str:
    text = text or ""
    return text if len(text) <= max_chars else text[: max_chars - 15] + " …[truncated]"


# ---------------------------------------------------------------- JSON repair

def _balanced_slice(text: str, opener: str, closer: str) -> str | None:
    start = text.find(opener)
    if start < 0:
        return None
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == opener:
            depth += 1
        elif ch == closer:
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return None


def extract_json(text: str) -> Any:
    """Parse JSON from a small-model reply: strips fences/prose, fixes trailing commas."""
    if text is None:
        raise ValueError("empty reply")
    t = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", text.strip(), flags=re.S)
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        pass
    candidates = []
    obj_pos, arr_pos = t.find("{"), t.find("[")
    order = [("{", "}"), ("[", "]")] if (obj_pos != -1 and (arr_pos == -1 or obj_pos < arr_pos)) \
        else [("[", "]"), ("{", "}")]
    for o, c in order:
        s = _balanced_slice(t, o, c)
        if s:
            candidates.append(s)
    for s in candidates:
        for attempt in (s, re.sub(r",\s*([}\]])", r"\1", s)):
            try:
                return json.loads(attempt)
            except json.JSONDecodeError:
                continue
    raise ValueError(f"could not parse JSON from reply: {truncate(text, 200)!r}")


def as_list(value: Any) -> list:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def slug(text: str, max_len: int = 40) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", normalize(text)).strip("-")
    return s[:max_len] or "item"


def unsupported_numbers(answer: str, *sources: str) -> list[str]:
    """Numbers in `answer` that appear in none of `sources` and are not one arithmetic
    step away from source numbers. Deterministic hallucination signal."""
    ans = number_set(answer)
    if not ans:
        return []
    src: set[str] = set()
    for s in sources:
        src |= number_set(s or "")
    allowed = src | derived_numbers(src)
    return sorted(n for n in ans if n not in allowed)
