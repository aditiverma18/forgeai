# ForgeAI — the agent that builds agents

ForgeAI takes a **one-paragraph brief** and a **folder of documents**, and produces a
**working, tested agent**: system prompt, retrieval configuration, tool selection,
output contract and an auto-generated eval set. It then runs a critic–optimizer loop
(at most 3 iterations) and ships the agent with an **honest quality report**.

Everything runs on **small local open models** (default: Qwen2.5-7B as the worker,
Llama-3.1-8B as the judge, via Ollama). The core idea of the design is to **distrust the
pipeline**: every stage where a small model can be wrong has a deterministic check that
catches it.

```
brief + docs ─► 1 intake ─► 2 groundability guard ─► 3 generator ─► 4 eval generator + judge
                (≤5 Qs)     (flags unsupported asks)   (agent JSON)    (validated, dev/holdout)
                                                                             │
           7 report ◄─ 6 critic → targeted fix → re-run (≤3 iterations) ◄────┘
     (scorecard + what still fails and why)          8 chat runner loads any agent
```

---

## 1. Quick start

**Requirements:** Python 3.10+, [Ollama](https://ollama.com), about 16 GB RAM (a GPU makes runs much faster).

```bash
# 1. Install
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Pull the models (worker, judge from a DIFFERENT family, embeddings)
ollama pull qwen2.5:7b-instruct
ollama pull llama3.1:8b
ollama pull nomic-embed-text

# 3. Check connectivity, JSON mode and embeddings
python -m forgeai selftest

# 4. Run both demonstrations (+ regression and factory-vs-human)
bash scripts/run_demos.sh            # Windows: powershell -File scripts\run_demos.ps1
```

On a slow laptop, use `--model qwen2.5:3b-instruct --judge-model llama3.2:3b` (faster, lower quality).
LLM calls are cached in `.forge_cache/`, so re-running a stage is cheap.

---

## 2. Commands

| Command | What it does |
|---|---|
| `python -m forgeai build --brief B --docs D --out runs/X` | Runs the whole factory. `--mode interactive` (CLI dialogue, default in a terminal), `--mode unattended` (factory records its own assumptions), `--mode notes --notes F` (simulated requester, used for reproducible demos). Optional: `--checkpoint` (human approves or edits requirements), `--tournament` (prompt tournament), `--budget-tokens`, `--budget-minutes`, `--max-iterations 0-3`. |
| `python -m forgeai chat runs/X/agent_definition.json` | Generic chat runner. Loads **any** produced definition. In-chat commands: `/sources`, `/tools`, `/reset`, `/quit`. |
| `python -m forgeai eval DEF --evals EVALSET.json` | Runs an eval set against any definition. |
| `python -m forgeai regress --old-run runs/X --docs NEW_DOCS --out runs/X_v2` | Regression mode: regenerates the agent, re-runs the **old** eval set, and reports what broke. |
| `python -m forgeai compare --a DEF_A --b DEF_B --evals E --out O` | Factory vs hand-written baseline on the same eval set. |
| `python -m forgeai selftest` / `prompts` | Model connectivity check / list of committed prompt templates. |
| `streamlit run app/streamlit_app.py` | Web UI: build, read reports, chat. |

**Review day (unseen brief, unattended):**

```bash
python -m forgeai build --brief their_brief.txt --docs their_folder/ --out runs/review --mode unattended
python -m forgeai chat runs/review/agent_definition.json
```

Supported document types: `.pdf .md .txt .csv .tsv .docx .html .json`.
Scanned (image-only) PDFs are detected and warned about; OCR is not supported.

---

## 3. Requirement → implementation map

| # | Requirement | Where | How it is enforced |
|---|---|---|---|
| 1 | Intake interviewer | `forgeai/intake.py` | Inspects every document (inventory + summary). Asks at most 5 questions (**hard cap in code**, whatever the model returns). Writes `requirements.json` and `requirements.md`: scope, audience, tone, must-answer topics, must-refuse topics, capabilities, assumptions. |
| 2 | Groundability guard | `forgeai/groundability.py` | Each must-answer topic is retrieved and judged. A "supported" verdict needs an evidence quote that **really exists** in the text (else downgraded). Live-data needs with no matching tool are unsupported. Unsupported topics are flagged in the requirements, **moved to must-refuse**, and turned into eval cases the agent must refuse. |
| 3 | Agent generator | `forgeai/generator.py` | Declarative JSON definition (`schema: forgeai/agent-definition@1`). The system prompt is stored as **named sections** so fixes can be targeted. Grounding rules, tool policy and output format are deterministic templates. Retrieval parameters are chosen from document statistics, with the rationale recorded. Tools: the model proposes, and an **evidence gate** attaches a tool only if the brief/requirements contain evidence for it (an HR agent never gets weather). Every decision, including rejections, is logged. |
| 4 | Eval generator | `forgeai/evalgen.py`, `forgeai/prompts/eval_*.md` | ≥20 cases generated from the documents. Types: answerable (source + key facts), multi-document, ambiguous phrasing, out-of-scope, unsupported (from guard gaps), tool cases. **Validation:** each key fact must be supported by its source excerpt, and all of its numbers must appear in that excerpt. Tool ground truth is computed in Python. "Out-of-scope" questions the corpus actually answers are rejected. Near-duplicates are removed. Stratified **dev/holdout** split. |
| 5 | Judge | `forgeai/judge.py` | Deterministic checks plus an LLM judge with defences (see §5). Calibrated with canary answers whose labels are known. |
| 6 | Critic–optimizer loop | `forgeai/critic.py`, `forgeai/optimizer.py`, `forgeai/loop.py` | Every failure is classified as retrieval miss / prompt defect / hallucination / wrong refusal, **with evidence** (e.g. "gold chunk at rank 11, top_k 5"). One **targeted** fix per category per iteration (a parameter change or a patch to one prompt section, never a full regeneration). At most 3 iterations. Every change is logged with what / why / which failures / dev score before and after. Iterations that lower the dev score are **reverted**. |
| 7 | Honest reporting | `forgeai/report.py` | `report.md`, `scorecard.json`, `iteration_log.json`. The report leads with the score, a 95% CI, the dev-vs-holdout gap, measured judge accuracy, and every remaining failure with its category and explanation. |
| 8 | Runnable product | `forgeai/runner.py`, `forgeai/chat.py`, `app/` | Generic runtime + CLI chat + Streamlit UI. Loads any definition. |
| 9 | Two demonstrations | `demos/`, `scripts/run_demos.*` → `runs/` | HR policy (3 PDFs) and ship-spares procurement (CSV + 2 PDFs). Briefs, requester notes and synthesis prompts are committed. |

---

## 4. Architecture

```
forgeai/
  config.py        settings (forge.json / FORGE_* env / CLI)
  llm.py           Ollama + OpenAI-compatible client: JSON repair & re-ask, disk cache, budget accounting
  prompting.py     loads the committed templates in forgeai/prompts/*.md
  docs.py          loaders (pdf/csv/docx/…) + heading-aware chunking (CSV: one row per chunk)
  retrieval.py     BM25 (pure Python) + embeddings, weighted reciprocal-rank fusion
  tools.py         registry: csv_lookup, calculator (safe AST), weather (open-meteo), current_date
  intake.py        req. 1 (+ human checkpoint)
  groundability.py req. 2
  generator.py     req. 3 (+ prompt-tournament candidates)
  evalgen.py       req. 4
  judge.py         req. 5 (+ calibration)
  runner.py        req. 8 runtime: retrieval → tool rounds → contract → evidence/numeric guards
  critic.py        req. 6 failure classification
  optimizer.py     req. 6 targeted fix ladders
  loop.py          eval harness, loop, tournament, budget early-stop
  report.py        req. 7
  factory.py       orchestrates the stages and writes all artifacts
  regression.py    regression mode + factory-vs-human compare
  cli.py, chat.py  command line
```

### The agent runtime (what the produced agent actually does)

1. **Retrieve:** hybrid BM25 + embeddings (optional LLM query expansion).
2. **Tool rounds** (only if tools are attached): the model returns a JSON tool plan. Tools run in Python, and results become `[T#]` sources. This works on small models without native function calling.
3. **Answer** in the output contract: `{answer, citations[{source, quote}], refused, clarification_question}`.
4. **Evidence guard:** every citation quote is fuzzy-matched against its source. An answer with **no verifiable quote is converted into a refusal**. Hallucination becomes a refusal, which is the safer failure.
5. **Numeric guard** (switched on by the optimizer when needed): numbers that are not in any source, and not one arithmetic step away from source numbers, trigger one corrective re-ask.

---

## 5. Why the numbers can be trusted (the checks that catch the pipeline lying)

| Risk | Check |
|---|---|
| Model claims a topic is supported by the docs | Its evidence quote must exist in the retrieved text; otherwise the verdict is downgraded. |
| Eval generator invents a "key fact" | Each fact must be covered by its source excerpt (≥60% of words, all numbers present), or it is dropped. The case is dropped if no facts survive. |
| Tool-case expected answers are wrong | CSV values, totals and delivery dates are computed in Python, not by the model. |
| Model gives an unneeded tool | Evidence gate: a tool is attached only when the brief/requirements text matches that tool's evidence patterns. Rejections are logged in the report. |
| Judge **self-preference** | The judge is a different model family (`judge_model`). It sees only the answer text, never which system wrote it. |
| Judge **position bias** | Facts are judged as atomic yes/no items in a per-case shuffled order. Calibration measures agreement between two orderings. |
| Judge **verbosity bias** | The judge only answers "is this fact stated?", never "how good is it?". Answers over 2× the length limit fail deterministically, so dumping the whole source cannot game coverage. |
| Judge says "correct" when a number is wrong | A fact's numbers must appear literally in the answer, regardless of the judge. Disagreements are logged in `judge_disagreements.json`. |
| Judge invents "unsupported claims" | Each reported claim is checked against the sources; claims that are actually there are discarded and logged. |
| Unknown judge accuracy | Canary answers (correct / number-corrupted / padded-but-empty / invented claim) are scored, and the accuracy appears in the report. |
| Optimizer over-fits the eval set | The optimizer sees only **dev** failures. **Holdout** is reported separately, along with the gap. |
| An optimizer fix silently makes things worse | Every iteration re-runs all cases. A drop on dev → automatic revert, which is logged. "Newly broken" cases are listed. |
| A 26-case score looks more precise than it is | The report shows a Wilson 95% confidence interval. |

---

## 6. Artifacts of a run (`runs/<name>/`)

```
00_inputs/            brief.txt, requester_notes.md, docs_manifest.json (content hashes)
01_requirements/      requirements.json/.md, intake_transcript.json, groundability.json
02_agent/             agent_definition.v0.json, tournament candidates + tournament.json
03_evals/             evalset.json, generation_log.json (accepted/rejected + reasons), judge_calibration.json
04_iterations/iter_N/ agent_definition.json + results.json (every case: answer, citations, retrieval, tools, verdict, failure class)
agent_definition.json final agent (runnable: python -m forgeai chat runs/<name>/agent_definition.json)
scorecard.json        per-iteration scores (overall, dev, holdout, by case type, by failure category, tokens)
iteration_log.json    every change: what, why, which failures, score before/after, accepted/reverted
report.md             the honest report
judge_disagreements.json, run_meta.json (models, config, budget by stage), prompts_used/, knowledge/
```

Each run folder is **self-contained**: it includes a copy of the documents and the exact prompt templates used.

---

## 7. Demonstrations

| | Demo 1: HR policy assistant | Demo 2: Ship-spares procurement |
|---|---|---|
| Documents | 3 PDFs: leave, travel & expense, conduct & grievance | `spares_catalogue.csv` (36 parts) + supplier profiles PDF + procurement procedure PDF |
| Brief asks for something unsupported | salary bands, payroll dates, medical insurance claims | live USD-to-INR exchange rates |
| Expected tools | **none** (weather and CSV must be rejected) | `csv_lookup`, `calculator`, `current_date` (weather rejected) |
| Exercises | multi-document policy questions, refusals, prompt tournament, regression (`docs_v2` changes leave entitlement and carry-forward) | table lookups, Python-verified totals and delivery dates, approval-limit rules spanning CSV + PDF |

The documents are LLM-synthesized. The prompts are in `demos/SYNTHESIS_PROMPTS.md`, and the
sources are in `demos/sources/`. `python scripts/make_demo_docs.py` regenerates the PDFs.
`baselines/hr_policy_human.json` is the hand-written agent used for the factory-vs-human comparison.

> **Important:** the committed `runs/` artifacts must come from a real model run
> (`scripts/run_demos.*`). The test-suite's fake model only checks plumbing and must
> never be used to produce demo artifacts.

---

## 8. Stretch goals

| Goal | Status | Where |
|---|---|---|
| Prompt tournament | ✅ 3 styles (rules / checklist / persona), evaluated on a stratified dev subset, with a comparison table in the report | `generator.tournament_candidates`, `loop.tournament`, `--tournament` |
| Budget enforcement | ✅ token + time budget, per-stage accounting, early stop when the next iteration is unaffordable or two iterations gained nothing | `budget.py`, `loop.optimize` |
| Human checkpoint | ✅ approve / edit in `$EDITOR` / abort | `intake.human_checkpoint`, `--checkpoint` |
| Factory vs human baseline | ✅ `compare` command + hand-written HR agent | `regression.compare`, `baselines/` |
| Regression mode | ✅ separates real regressions from stale evals (source removed / facts changed) | `regression.regress` |
| UI + hosting | ✅ Streamlit UI; hosting instructions below | `app/streamlit_app.py` |

### Hosting (Hugging Face Spaces / Streamlit Community Cloud)

Free hosts cannot run Ollama models, so the hosted UI uses an **OpenAI-compatible endpoint
serving open models** (for example the Groq free tier). Copy `forge.hosted.example.json` to
`forge.json`, set the secret `FORGE_API_KEY`, and point the Space to `app/streamlit_app.py`
(Streamlit SDK). Embeddings are off there (`embed_model: ""`), so retrieval is BM25-only.
This is recorded in each report.

---

## 9. Tests

```bash
python -m unittest discover -s tests -v
```

There are 29 tests and they need no model:

- **`test_units.py`** covers JSON repair, number checks, the safe calculator, CSV lookup, business-day dates, chunking, BM25 ranking, the question hard-cap, the guard downgrading a fabricated quote, the tool gate rejecting weather for HR, judge corrupted-number and verbosity cases, critic → optimizer fixes, and the runtime evidence guard.
- **`test_pipeline.py`** runs the whole factory on both demos, plus regression and compare, with a deliberately crude fake model. It asserts that every artifact exists, that the guard flags the unsupported asks, that tools are attached correctly, that ≥20 validated cases cover all types, and that the loop and report are complete.

---

## 10. Known limitations (stated honestly)

- **Small models are the bottleneck.** Multi-document synthesis and ambiguous phrasing are the hardest case types; expect them to score lowest.
- **Eval cases are generated by the worker model's family**, so they may be easier for it than real user questions. Ambiguous-phrasing cases only partly offset this.
- **The evidence guard trades recall for safety.** If the model paraphrases inside quotes, correct answers can be converted into refusals. These show up as `wrong_refusal / evidence_guard`, and the optimizer's first fix for them tightens the quoting instruction.
- **Groundability is checked per topic, not per possible question.** A partially covered topic can still produce some unanswerable questions; the agent refuses those at runtime.
- **Weather cases only verify tool use**, because live forecasts cannot be checked offline.
- **The tool evidence gate uses English keyword patterns**, so briefs in other languages need the patterns extended (`tools.py`).

## 11. Troubleshooting

| Symptom | Fix |
|---|---|
| `selftest` fails with a connection error | Start Ollama (`ollama serve`) and check `--base-url`. |
| "no valid JSON after 3 attempts" | Use an instruct model with good JSON output (Qwen2.5 recommended). Avoid tiny base models. |
| Runs are very slow | Use the 3B models, lower `target_eval_cases` in `forge.json`, or use a GPU. Re-runs hit the cache. |
| "Embeddings unavailable" warning | `ollama pull nomic-embed-text`, or accept BM25-only (recorded in the report). |
| `run folder … is not empty` | Each build needs a new `--out` folder; runs are never overwritten. |
