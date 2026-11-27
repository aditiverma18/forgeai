"""End-to-end plumbing test: runs the whole factory on both demo folders with the
fake model, then regression mode and the factory-vs-human comparison, and checks
that every required artifact is produced. (Quality is NOT tested here — the fake
model is deliberately bad; real runs use a real local model.)"""
import datetime as dt
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from fake_llm import fake_embed, fake_transport  # noqa: E402

from forgeai.config import Config  # noqa: E402
from forgeai.factory import Factory  # noqa: E402
from forgeai.regression import compare, regress  # noqa: E402
from forgeai.runner import AgentRuntime, load_definition  # noqa: E402
from forgeai.llm import LLM  # noqa: E402

REQUIRED = ["00_inputs/brief.txt", "00_inputs/docs_manifest.json", "01_requirements/requirements.json",
            "01_requirements/requirements.md", "01_requirements/intake_transcript.json",
            "01_requirements/groundability.json", "02_agent/agent_definition.v0.json", "03_evals/evalset.json",
            "03_evals/generation_log.json", "03_evals/judge_calibration.json", "04_iterations/iter_0/results.json",
            "agent_definition.json", "scorecard.json", "iteration_log.json", "report.md", "run_meta.json",
            "prompts_used/eval_answerable.md", "knowledge"]

KW = dict(transport=fake_transport, embed_transport=fake_embed)
TODAY = dt.date(2026, 11, 27)


def cfg(tmp):
    return Config(cache_dir=str(Path(tmp) / "cache"), use_cache=True, budget_tokens=5_000_000)


class Pipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        quiet = lambda m: None  # noqa: E731
        for name in ("hr_policy", "ship_spares"):
            demo = ROOT / "demos" / name
            Factory(cfg(cls.tmp), Path(cls.tmp) / name, progress=quiet, **KW).build(
                (demo / "brief.txt").read_text(), demo / "docs", mode="notes",
                notes=(demo / "requester_notes.md").read_text(), run_tournament=(name == "hr_policy"), today=TODAY)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_artifacts_exist(self):
        for name in ("hr_policy", "ship_spares"):
            for rel in REQUIRED:
                self.assertTrue((Path(self.tmp) / name / rel).exists(), f"{name}: missing {rel}")
        self.assertTrue((Path(self.tmp) / "hr_policy" / "02_agent" / "tournament.json").exists())

    def test_requirements_and_guard(self):
        req = json.loads((Path(self.tmp) / "hr_policy" / "01_requirements" / "requirements.json").read_text(encoding="utf-8"))
        self.assertLessEqual(len(req["clarifications"]), 5)
        g = req["groundability"]
        self.assertTrue(any("salary" in u.lower() or "payroll" in u.lower() for u in g["unsupported"] + g["partial"]),
                        g)
        sp = json.loads((Path(self.tmp) / "ship_spares" / "01_requirements" / "groundability.json").read_text(encoding="utf-8"))
        self.assertTrue(any("exchange" in u.lower() for u in sp["unsupported"]), sp)

    def test_tools_attached_correctly(self):
        hr = load_definition(Path(self.tmp) / "hr_policy" / "agent_definition.json")
        sp = load_definition(Path(self.tmp) / "ship_spares" / "agent_definition.json")
        self.assertNotIn("weather", [t["name"] for t in hr["tools"]])
        self.assertEqual([t["name"] for t in hr["tools"]], [])
        self.assertIn("csv_lookup", [t["name"] for t in sp["tools"]])
        self.assertNotIn("weather", [t["name"] for t in sp["tools"]])

    def test_evalset(self):
        for name in ("hr_policy", "ship_spares"):
            ev = json.loads((Path(self.tmp) / name / "03_evals" / "evalset.json").read_text())
            cases = ev["cases"]
            self.assertGreaterEqual(len(cases), 20, name)
            types = {c["type"] for c in cases}
            for t in ("answerable", "out_of_scope", "unsupported", "ambiguous", "multi_doc"):
                self.assertIn(t, types, f"{name} lacks {t}")
            for c in cases:
                if c["type"] == "answerable":
                    self.assertTrue(c["expected_sources"] and c["key_facts"])
                    self.assertNotIn("999", json.dumps(c["key_facts"]))   # invented fact was filtered out
            self.assertTrue({"dev", "holdout"} <= {c["split"] for c in cases})
        sp = json.loads((Path(self.tmp) / "ship_spares" / "03_evals" / "evalset.json").read_text())
        self.assertTrue(any(c["type"] == "tool" for c in sp["cases"]))

    def test_loop_logged(self):
        for name in ("hr_policy", "ship_spares"):
            log = json.loads((Path(self.tmp) / name / "iteration_log.json").read_text())
            self.assertGreaterEqual(len(log), 1)
            self.assertLessEqual(len(log), 4)  # baseline + max 3
            for it in log[1:]:
                for ch in it["changes"]:
                    for k in ("category", "target", "before", "after", "rationale", "addressed_failures"):
                        self.assertIn(k, ch)
            report = (Path(self.tmp) / name / "report.md").read_text(encoding="utf-8")
            for section in ("Bottom line", "How much to trust", "What still fails", "Per-iteration scorecard",
                            "Change log", "Groundability guard"):
                self.assertIn(section, report)

    def test_runner_loads_final_definition(self):
        path = Path(self.tmp) / "ship_spares" / "agent_definition.json"
        rt = AgentRuntime(load_definition(path), LLM(cfg(self.tmp), **KW))
        r = rt.ask("What is the unit price of MBW-90210-0045?")
        self.assertTrue(r["tool_calls"])
        self.assertIn("1850", json.dumps(r["tool_calls"]))

    def test_regression_and_compare(self):
        out = Path(self.tmp) / "hr_v2"
        res = regress(Path(self.tmp) / "hr_policy", ROOT / "demos" / "hr_policy" / "docs_v2", out, cfg(self.tmp),
                      progress=lambda m: None, **KW)
        self.assertEqual(res["doc_diff"]["changed"], ["leave_policy.pdf"])
        self.assertTrue((out / "regression_report.md").exists())
        comp = compare(str(Path(self.tmp) / "hr_policy" / "agent_definition.json"),
                       str(ROOT / "baselines" / "hr_policy_human.json"),
                       str(Path(self.tmp) / "hr_policy" / "03_evals" / "evalset.json"),
                       Path(self.tmp) / "cmp", cfg(self.tmp), **KW)
        self.assertIn("human", comp)


if __name__ == "__main__":
    unittest.main()
