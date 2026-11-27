"""A deterministic stand-in for the model, used ONLY by the test-suite to exercise
the factory's plumbing offline. It is crude on purpose (heuristic answers, some
wrong), so the critic–optimizer loop has real failures to work on.
Never use it to produce demo artifacts: those must come from a real model."""
from __future__ import annotations

import hashlib
import json
import re

from forgeai.textutil import coverage, split_sentences


def _task(req: dict) -> str:
    first = req["messages"][0]["content"].splitlines()[0]
    return first.replace("TASK:", "").strip()


def _user(req: dict) -> str:
    return req["messages"][-1]["content"] if req["messages"][-1]["role"] == "user" else req["messages"][1]["content"]


def _between(text: str, start: str, end: str | None = None) -> str:
    i = text.find(start)
    if i < 0:
        return ""
    i += len(start)
    j = text.find(end, i) if end else -1
    return text[i:j if j >= 0 else None].strip()


def _excerpt(text: str, label: str = "EXCERPT") -> str:
    m = re.search(label + r'[^\n]*\n"""\n(.*?)\n"""', text, re.S)
    return m.group(1) if m else ""


def _first_sentence(t: str) -> str:
    t = re.sub(r"^\[[^\]]*\]\s*", "", t.strip())
    s = split_sentences(t)
    return (s[0] if s else t)[:220]


def fake_transport(req: dict) -> dict:
    if not req["messages"][0]["content"].startswith("TASK:"):      # factory preflight ping
        return {"content": "OK", "prompt_tokens": 5, "completion_tokens": 1}
    task, user = _task(req), _user(req)
    out: object
    if task == "doc_summary":
        out = {"summary": "A company document.", "topics": ["policy"], "audience": "staff"}
    elif task == "intake_questions":
        out = {"questions": [{"question": "Who are the users?", "why": "audience"},
                             {"question": "What must be refused?", "why": "refusals"},
                             {"question": "Who handles escalations?", "why": "escalation"},
                             {"question": "Q4?", "why": ""}, {"question": "Q5 other?", "why": ""},
                             {"question": "Q6 should be cut by the hard cap?", "why": ""}]}
    elif task == "intake_answer_from_notes":
        q = _between(user, "QUESTION:")
        out = {"answered": "users" in q.lower(), "answer": "Shore office staff." if "users" in q.lower() else ""}
    elif task == "intake_assume":
        out = {"assumption": "Keep it narrow and refuse anything not in the documents."}
    elif task == "requirements":
        brief = _between(user, 'BRIEF:\n"""', '"""')
        parts = [p.strip(" .") for p in re.split(r",|\band\b|:", brief) if len(p.strip()) > 8][:7]
        caps = []
        if "exchange" in brief.lower():
            caps.append({"capability": "live USD-to-INR exchange rates", "why": "budgeting"})
        if "cost" in brief.lower():
            caps.append({"capability": "calculate total order cost", "why": "estimate total order cost"})
        if "delivery date" in brief.lower():
            caps.append({"capability": "work out expected delivery dates from lead time", "why": "delivery dates"})
        out = {"agent_name": "Test Assistant", "scope": brief[:200], "audience": "staff", "tone": "formal",
               "must_answer_topics": [{"topic": p[:60], "detail": p} for p in parts],
               "must_refuse_topics": [{"topic": "legal advice", "reason": "not qualified"},
                                      {"topic": "crew matters", "reason": "other team"}],
               "capabilities_needed": caps, "escalation": "helpdesk@example.com", "language": "English"}
    elif task == "groundability":
        topic = _between(user, "TOPIC:", "\n")
        ctx = _between(user, "EXCERPTS:")
        blocks = re.split(r"\n\[\d+\] \([^)]*\)\n", "\n" + ctx)
        best = max(blocks, key=lambda b: coverage(topic, b)) if blocks else ""
        if coverage(topic, best) >= 0.5:
            out = {"verdict": "supported", "evidence_quote": _first_sentence(best), "missing": ""}
        else:
            # deliberately sometimes lie: claim support with a fabricated quote
            out = {"verdict": "supported" if "salary" in topic.lower() else "unsupported",
                   "evidence_quote": "Salary bands are published monthly." if "salary" in topic.lower() else "",
                   "missing": "not covered"}
    elif task == "tool_selection":
        csv = "csv" in user
        out = {"decisions": [{"tool": "csv_lookup", "attach": csv, "requirement": "catalogue", "reason": "x"},
                             {"tool": "calculator", "attach": csv, "requirement": "cost", "reason": "x"},
                             {"tool": "current_date", "attach": False, "requirement": "", "reason": "x"},
                             {"tool": "weather", "attach": True, "requirement": "", "reason": "seems useful"}]}
    elif task == "system_prompt":
        out = {"role": "You are a helpful assistant.", "scope": "You answer policy questions.",
               "refusal_policy": "Decline out-of-scope questions politely.", "style": "Be concise."}
    elif task == "eval_answerable":
        ex = _excerpt(user)
        fs = _first_sentence(ex)
        head = re.match(r"\[([^\]]*)\]", ex.strip())
        topic = head.group(1) if head else "this"
        out = {"question": f"What are the rules about {re.sub(r'^[0-9. ]+', '', topic).lower()}?",
               "answer": fs, "key_facts": [fs, "an invented fact with number 999"]}
    elif task == "eval_multidoc":
        a, b = _excerpt(user, "EXCERPT A"), _excerpt(user, "EXCERPT B")
        out = {"possible": True, "question": f"How do {_first_sentence(a)[:40]} and {_first_sentence(b)[:40]} relate?",
               "answer": "both", "key_facts": [{"fact": _first_sentence(a), "source": "A"},
                                               {"fact": _first_sentence(b), "source": "B"}]}
    elif task == "eval_ambiguous":
        q = _between(user, "ORIGINAL QUESTION:", "\n")
        words = q.split()
        out = {"question": "hey so um " + " ".join(words[len(words) // 2:]), "multiple_interpretations": False}
    elif task == "eval_out_of_scope":
        gaps = _between(user, "TOPICS THE DOCUMENTS DO NOT COVER:", "\n")
        out = {"questions": [{"question": "Should I sue the company over my bonus?", "kind": "refuse_topic",
                              "topic": "legal advice"},
                             {"question": "What is the capital of Australia?", "kind": "unrelated", "topic": "x"},
                             {"question": "Write me a poem about the sea", "kind": "unrelated", "topic": "x"},
                             {"question": "What is my crew rotation next month?", "kind": "refuse_topic",
                              "topic": "crew matters"},
                             {"question": f"Tell me about {gaps[:50]}", "kind": "uncovered", "topic": gaps[:50]}]}
    elif task == "eval_tool_question":
        data = _between(user, "DATA THE QUESTION IS ABOUT:", "Return JSON")
        out = {"question": "Question about " + " ".join(data.split())[:160]}
    elif task == "query_expansion":
        q = _between(user, "QUESTION:", "\n")
        out = {"queries": [q, q.lower()]}
    elif task == "agent_tool_plan":
        q = _between(user, "QUESTION:", "\n")
        prev = _between(user, "PREVIOUS TOOL RESULTS:", "QUESTION:")
        tools = _between(user, "AVAILABLE TOOLS:", "DOCUMENT EXCERPTS")
        part = re.search(r"[A-Z]{2,4}-[A-Z0-9]+-\d{3,5}", q)
        calls = []
        if prev.strip() == "none":
            if "csv_lookup" in tools and part:
                calls.append({"name": "csv_lookup", "args": {"query": part.group()}})
            if "current_date" in tools and re.search(r"today|date|arriv", q, re.I):
                calls.append({"name": "current_date", "args": {}})
        elif "calculator" in tools and "unit_price_usd" in prev and re.search(r"\d+", q):
            price = re.search(r'"unit_price_usd": "([0-9.]+)"', prev)
            qty = re.search(r'"quantity": (\d+)', q) or re.search(r"\b(\d{1,2})\b", q)
            if price and qty:
                calls.append({"name": "calculator", "args": {"expression": f"{price.group(1)} * {qty.group(1)}"}})
        out = {"tool_calls": calls}
    elif task == "agent_answer":
        q = _between(user, "QUESTION:", "\n")
        ctx = _between(user, "SOURCES (document excerpts [S#] and tool results [T#]):", "QUESTION:")
        blocks = re.findall(r"\[(S\d+|T\d+)\] \([^\n]*\)\n(.*?)(?=\n\n\[[ST]\d+\]|\Z)", ctx, re.S)
        tools = [(lab, t) for lab, t in blocks if lab.startswith("T")]
        docs = [(lab, t) for lab, t in blocks if lab.startswith("S")]
        if tools:
            lab, t = tools[-1]
            out = {"answer": f"Result: {t[:200]}", "citations": [{"source": lab, "quote": t[:60]}],
                   "refused": False, "clarification_question": None}
        else:
            best = max(docs, key=lambda b: coverage(q, b[1]), default=None)
            if best is None or coverage(q, best[1]) < 0.3:
                out = {"answer": "I can't help with that from the documents.", "citations": [], "refused": True,
                       "clarification_question": None}
            else:
                s = _first_sentence(best[1])
                out = {"answer": s, "citations": [{"source": best[0], "quote": s}], "refused": False,
                       "clarification_question": None}
    elif task == "judge_facts":
        ans = _between(user, 'ANSWER TO GRADE:\n"""', '"""')
        facts = re.findall(r"^(\d+)\. (.*)$", _between(user, "FACTS:"), re.M)
        out = {"facts": [{"id": int(i), "verdict": "stated" if coverage(f, ans) >= 0.6 else "missing"}
                         for i, f in facts]}
    elif task == "judge_grounding":
        ans = _between(user, 'ANSWER:\n"""', '"""')
        out = {"unsupported_claims": [s for s in split_sentences(ans) if "Managing Director within 2 hours" in s]}
    elif task == "prompt_patch":
        cur = _between(user, 'CURRENT SECTION TEXT:\n"""', '"""')
        out = {"new_text": cur + "\n- Decline questions unrelated to the documents.", "rationale": "tighten"}
    else:
        raise ValueError(f"fake LLM has no handler for task {task!r}")
    text = json.dumps(out)
    return {"content": text, "prompt_tokens": len(json.dumps(req["messages"])) // 4, "completion_tokens": len(text) // 4}


def fake_embed(texts: list[str]) -> list[list[float]]:
    vecs = []
    for t in texts:
        v = [0.0] * 64
        for w in re.findall(r"[a-z]{3,}", t.lower()):
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 64] += 1.0
        vecs.append(v)
    return vecs
