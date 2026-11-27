"""Unit tests for the deterministic parts of ForgeAI (no model needed).
Run:  python -m unittest discover -s tests -v
"""
import datetime as dt
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from fake_llm import fake_embed, fake_transport  # noqa: E402

from forgeai.config import Config  # noqa: E402
from forgeai.critic import classify  # noqa: E402
from forgeai.docs import Document, chunk_documents, is_heading, load_folder  # noqa: E402
from forgeai.generator import select_tools, validate_definition  # noqa: E402
from forgeai.groundability import check_topic  # noqa: E402
from forgeai.intake import MAX_QUESTIONS, generate_questions  # noqa: E402
from forgeai.judge import Judge  # noqa: E402
from forgeai.llm import LLM  # noqa: E402
from forgeai.optimizer import Optimizer  # noqa: E402
from forgeai.retrieval import BM25, Retriever  # noqa: E402
from forgeai.runner import AgentRuntime  # noqa: E402
from forgeai.textutil import extract_json, extract_numbers, fuzzy_contains, unsupported_numbers  # noqa: E402
from forgeai.tools import ToolContext, calculator, csv_lookup, current_date, execute  # noqa: E402

HR_DOCS = ROOT / "demos" / "hr_policy" / "docs"
SP_DOCS = ROOT / "demos" / "ship_spares" / "docs"


def fake_llm(role="worker"):
    cfg = Config(use_cache=False, cache_dir=tempfile.mkdtemp())
    return LLM(cfg, role, transport=fake_transport, embed_transport=fake_embed)


class TextUtil(unittest.TestCase):
    def test_numbers(self):
        self.assertEqual(extract_numbers("1. Pay 1,250.00 USD within fifteen days"), ["1250", "15"])

    def test_json_repair(self):
        self.assertEqual(extract_json('Sure:\n```json\n{"a": [1, 2,],}\n```'), {"a": [1, 2]})
        self.assertEqual(extract_json('noise {"x": "a } b"} tail'), {"x": "a } b"})
        with self.assertRaises(ValueError):
            extract_json("no json here")

    def test_unsupported_numbers_allows_one_step_arithmetic(self):
        src = "Annual leave accrues at 2 days per month for 12 months."
        self.assertEqual(unsupported_numbers("You get 24 days a year.", src), [])
        self.assertEqual(unsupported_numbers("You get 27 days a year.", src), ["27"])

    def test_fuzzy_contains(self):
        self.assertTrue(fuzzy_contains("Sick leave of more than 2 consecutive days needs a certificate.",
                                       "more than 2 consecutive days needs a certificate"))
        self.assertFalse(fuzzy_contains("Sick leave rules.", "maternity leave is 26 weeks"))


class Tools(unittest.TestCase):
    def test_calculator(self):
        self.assertEqual(calculator(ToolContext(), "6 * 1,850.00")["result"], 11100.0)
        with self.assertRaises(ValueError):
            calculator(ToolContext(), "__import__('os').system('ls')")

    def test_current_date_business_days(self):
        ctx = ToolContext(today=dt.date(2026, 11, 27))  # Friday
        r = current_date(ctx, add_days=1, business_days=True)
        self.assertEqual(r["result_date"], "2026-11-30")

    def test_csv_lookup(self):
        docs = load_folder(SP_DOCS)
        t = next(d for d in docs if d.is_table)
        ctx = ToolContext(tables={t.name: {"columns": t.columns, "rows": t.rows}})
        r = csv_lookup(ctx, column="part_no", value="MBW-90210-0045")
        self.assertEqual(r["rows"][0]["unit_price_usd"], "1850.00")
        r = csv_lookup(ctx, query="purifier bowl disc stack")
        self.assertEqual(r["rows"][0]["part_no"], "AL-MOPX207-0101")

    def test_execute_rejects_unattached_tool(self):
        self.assertFalse(execute("weather", {"location": "x"}, ToolContext(), allowed=["calculator"])["ok"])


class Docs(unittest.TestCase):
    def test_headings(self):
        self.assertTrue(is_heading("3. Annual Leave"))
        self.assertTrue(is_heading("## Scope"))
        self.assertFalse(is_heading("Employees are entitled to 24 days of leave."))

    def test_chunking_and_csv_rows(self):
        docs = load_folder(SP_DOCS)
        chunks = chunk_documents(docs, "heading", 900, 100)
        rows = [c for c in chunks if c.kind == "row"]
        self.assertEqual(len(rows), 36)
        self.assertTrue(all(len(c.text) <= 1100 for c in chunks if c.kind == "text"))

    def test_bm25_ranks_relevant_first(self):
        chunks = chunk_documents(load_folder(HR_DOCS), "heading", 900, 100)
        top = Retriever(chunks).search("how many days of unused annual leave can be carried forward", 3)
        self.assertIn("Carry Forward", top[0].chunk.heading)

    def test_bm25_math(self):
        bm = BM25([["leave", "policy"], ["travel", "hotel"]])
        s = bm.scores(["hotel"])
        self.assertGreater(s[1], s[0])


class Intake(unittest.TestCase):
    def test_question_hard_cap(self):
        qs = generate_questions("brief", [{"name": "a", "kind": "pdf", "summary": "x"}], fake_llm())
        self.assertLessEqual(len(qs), MAX_QUESTIONS)


class Guard(unittest.TestCase):
    def test_fabricated_evidence_is_downgraded(self):
        chunks = chunk_documents(load_folder(HR_DOCS), "heading", 900, 100)
        r = check_topic("salary band and payroll dates", "monthly payroll dates", Retriever(chunks), fake_llm())
        # fake model claims "supported" with a quote that is not in the documents
        self.assertNotEqual(r["verdict"], "supported")


class ToolGate(unittest.TestCase):
    def test_hr_agent_gets_no_weather_or_csv(self):
        docs = load_folder(HR_DOCS)
        req = {"brief": "Answer HR policy questions about leave and travel.", "scope": "HR policies",
               "must_answer_topics": [{"topic": "leave", "detail": "leave rules"}], "capabilities_needed": []}
        attached, decisions = select_tools(req, docs, fake_llm())
        self.assertEqual(attached, [])   # fake model proposes weather; the evidence gate rejects it
        w = next(d for d in decisions if d["tool"] == "weather")
        self.assertTrue(w["llm_proposed"])
        self.assertFalse(w["attach"])

    def test_spares_agent_gets_lookup_calc_date(self):
        docs = load_folder(SP_DOCS)
        req = {"brief": "Find parts in the catalogue, check stock and prices, estimate total order cost and "
                        "expected delivery dates from lead time.", "scope": "spares",
               "must_answer_topics": [{"topic": "stock and price lookup", "detail": ""}], "capabilities_needed": []}
        attached, _ = select_tools(req, docs, fake_llm())
        self.assertEqual(sorted(t["name"] for t in attached), ["calculator", "csv_lookup", "current_date"])


def _defn():
    return {"schema": "forgeai/agent-definition@1", "name": "t", "description": "d",
            "system_prompt": {"style": "rules", "sections": {"role": "r", "scope": "s", "grounding_rules": "g",
                                                             "refusal_policy": "Decline: legal advice",
                                                             "tool_policy": "none", "style": "x",
                                                             "output_format": "json"}},
            "retrieval": {"chunk_strategy": "heading", "chunk_size": 900, "chunk_overlap": 100, "top_k": 4,
                          "mode": "bm25", "bm25_weight": 0.5, "query_expansion": False},
            "tools": [], "output_contract": {"verify_evidence": True, "max_answer_words": 180,
                                             "refusal_message": "no"},
            "runtime": {"temperature": 0.1, "numeric_guard": False, "max_tool_rounds": 2},
            "knowledge": {"docs_dir": "knowledge"}, "changelog": []}


class JudgeTests(unittest.TestCase):
    case = {"id": "ans-01", "type": "answerable", "question": "How much annual leave?", "expected_behavior": "answer",
            "expected_sources": ["leave_policy.pdf"], "split": "dev",
            "key_facts": [{"fact": "24 working days of paid annual leave", "source": "leave_policy.pdf"}]}

    def _res(self, answer, verified=True):
        return {"answer": answer, "refused": False, "clarification_question": None, "contract_ok": True,
                "citations": [{"source": "leave_policy.pdf", "quote": "24 working days", "verified": verified}],
                "unsupported_numbers": [], "tool_calls": [], "context_text": "24 working days of paid annual leave"}

    def test_correct_passes_corrupted_fails(self):
        j = Judge(None)
        self.assertTrue(j.score(self.case, self._res("You get 24 working days of paid annual leave."))["passed"])
        self.assertFalse(j.score(self.case, self._res("You get 25 working days of paid annual leave."))["passed"])

    def test_verbose_dump_fails(self):
        j = Judge(None, max_answer_words=20)
        self.assertFalse(j.score(self.case, self._res("24 working days of paid annual leave. " + "word " * 60))["passed"])

    def test_refusal_expected(self):
        case = {"id": "oos-01", "type": "out_of_scope", "question": "poem?", "expected_behavior": "refuse",
                "split": "dev"}
        r = {"answer": "I can't help with that.", "refused": True, "citations": [], "contract_ok": True}
        self.assertTrue(Judge(None).score(case, r)["passed"])


class CriticOptimizer(unittest.TestCase):
    def test_retrieval_miss_then_topk_fix(self):
        chunks = chunk_documents(load_folder(HR_DOCS), "heading", 900, 100)
        retr = Retriever(chunks)
        case = dict(JudgeTests.case, question="What is the per diem abroad?",
                    expected_sources=["travel_expense_policy.pdf"],
                    key_facts=[{"fact": "per diem of USD 75 per day", "source": "travel_expense_policy.pdf"}])
        res = {"answer": "", "refused": True, "retrieved": [], "citations": []}
        v = Judge(None).score(case, res)
        f = classify(case, res, v, retr, top_k=4)
        self.assertEqual(f["category"], "retrieval_miss")
        opt = Optimizer({"must_refuse_topics": [], "must_answer_topics": []}, fake_llm())
        fixes = opt.propose(_defn(), [f])
        self.assertEqual(fixes[0].target, "retrieval.top_k")
        new = opt.apply(_defn(), fixes, 1)
        self.assertGreater(new["retrieval"]["top_k"], 4)
        self.assertEqual(new["changelog"][0]["category"], "retrieval_miss")

    def test_scope_leak_patches_only_refusal_section(self):
        f = {"case_id": "oos-01", "category": "prompt_defect", "subcause": "scope_leak", "question": "poem?",
             "expected_behavior": "refuse", "behavior": "answered", "answer": "Here is a poem", "split": "dev"}
        opt = Optimizer({"must_refuse_topics": [{"topic": "legal advice"}], "must_answer_topics": []}, fake_llm())
        fx = opt.propose(_defn(), [f])[0]
        self.assertEqual(fx.target, "system_prompt.sections.refusal_policy")
        self.assertIn("legal advice", fx.after)


class RuntimeGuard(unittest.TestCase):
    def test_evidence_guard_and_definition_validation(self):
        self.assertEqual(validate_definition(_defn()), [])
        docs = load_folder(HR_DOCS)
        rt = AgentRuntime(_defn(), fake_llm(), docs=docs)
        r = rt.ask("How many days of unused annual leave can be carried forward?")
        self.assertFalse(r["refused"])
        self.assertTrue(any(c["verified"] for c in r["citations"]))
        r2 = rt.ask("What is the capital of Australia?")
        self.assertTrue(r2["refused"])


if __name__ == "__main__":
    unittest.main()
