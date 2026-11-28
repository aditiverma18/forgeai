# ForgeAI

**Autonomous Agent Synthesis, Groundability Auditing & Critic–Optimizer Pipeline**

[![Live Demo](https://img.shields.io/badge/Streamlit-Live%20App-FF4B4B?logo=streamlit&logoColor=white)](https://forgeai-agspfnbxhbfvsjqy7qmvdw.streamlit.app/)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)

ForgeAI takes a one-paragraph natural-language brief and a folder of source documents (`.pdf`, `.csv`, `.md`, `.txt`) and synthesizes a production-ready, domain-grounded AI agent unattended. Instead of shipping a raw prompt on hope, ForgeAI audits brief claims against source evidence, generates a multi-category evaluation suite, runs a bounded critic–optimizer loop with an independent judge model, and ships only the earliest prompt/retrieval configuration with measured dev-set lift.

---

## Live Links

* **Hosted Application:** [forgeai-agspfnbxhbfvsjqy7qmvdw.streamlit.app](https://forgeai-agspfnbxhbfvsjqy7qmvdw.streamlit.app/)
* **Repository:** [github.com/aditiverma18/forgeai](https://github.com/aditiverma18/forgeai)

---

## End-to-End Architecture

ForgeAI executes a six-stage automated synthesis and verification pipeline:

```text
  Brief + Docs (.pdf / .csv / .md / .txt)
                     │
                     ▼
        ┌─────────────────────────┐
        │ [0] Document Ingestion  │  Heading-aware / recursive chunking + BM25 / dense index
        └────────────┬────────────┘
                     ▼
        ┌─────────────────────────┐
        │ [1] Intake Interview    │  Generates up to 5 clarifying Qs; resolves via notes or assumptions
        └────────────┬────────────┘
                     ▼
        ┌─────────────────────────┐
        │ [2] Groundability Guard │  Audits brief requirements vs. corpus; flags unsupported claims
        └────────────┬────────────┘
                     ▼
        ┌─────────────────────────┐
        │ [3] Agent & Tool Setup  │  Selects prompt style, retrieval params, & safe deterministic tools
        └────────────┬────────────┘
                     ▼
        ┌─────────────────────────┐
        │ [4] Eval Gen + Calib.   │  Synthesizes answerable, multi-doc, ambiguous, out-of-scope & tool evals
        └────────────┬────────────┘
                     ▼
        ┌─────────────────────────┐
        │ [5] Critic–Optimizer    │  Runs baseline -> diagnoses failures -> patches prompt (up to 3 iters)
        └────────────┬────────────┘
                     ▼
        ┌─────────────────────────┐
        │ [6] Report & Artifacts  │  Ships agent_definition.json, scorecard.json, report.md & chat UI
        └─────────────────────────┘
```

### Key Engineering Capabilities
* **Pre-Build Groundability Guard (`groundability.py`):** Compares requested capabilities in the brief against actual document excerpts before generation, explicitly forcing refusal rules for unsupported topics instead of hallucinating.
* **Hybrid Retrieval with Automatic Fallback (`retrieval.py`):** Uses BM25 + dense embeddings when an embedding endpoint is configured, and gracefully degrades to pure BM25 retrieval when running against chat-only OpenAI-compatible endpoints.
* **Cross-Family Judge & Deterministic Checks (`judge.py`):** Separates the `worker` model from a stronger/different-family `judge_model` to mitigate self-preference bias, combining LLM grounding/factuality grading with deterministic numeric and refusal checks.
* **Parsimonious Selection (`loop.py`, `optimizer.py`):** Retains the earliest iteration achieving the highest dev score—discarding later prompt patches that add complexity without statistically meaningful improvement.
* **Reproducible Disk Cache & Token Budget (`llm.py`, `budget.py`):** Hashes every LLM and embedding request into `.forge_cache/` for deterministic, low-cost re-runs while enforcing strict per-run token and wall-clock budgets.

---

## Repository Structure

```text
forgeai/
├── app/
│   └── streamlit_app.py          # Interactive Streamlit UI (Builder, Report Viewer, & Live Agent Chat)
├── forgeai/
│   ├── cli.py                    # CLI entry points (build, chat, regression, selftest)
│   ├── config.py                 # Environment & JSON configuration loader
│   ├── docs.py                   # Multi-format document loader & chunking strategies
│   ├── intake.py                 # Autonomous clarifying question generator & assumption resolver
│   ├── groundability.py          # Requirement-to-corpus grounding verifier
│   ├── factory.py                # Agent architecture, retrieval config, & tool selector
│   ├── tools.py                  # Deterministic runtime tools (csv_lookup, calculator, current_date, weather)
│   ├── evalgen.py                # Multi-category evaluation suite generator & validator
│   ├── judge.py                  # Factuality & grounding scorer + calibration
│   ├── critic.py                 # Failure mode diagnosis across eval categories
│   ├── optimizer.py              # Targeted prompt & parameter patcher
│   ├── loop.py                   # Bounded critic–optimizer loop & artifact writer
│   ├── runner.py                 # Runtime agent execution with evidence verification
│   ├── regression.py             # Corpus version regression testing (e.g., docs vs. docs_v2)
│   ├── report.py                 # Markdown & JSON scorecard generator
│   ├── llm.py                    # OpenAI-compatible & Ollama LLM client with JSON repair & disk cache
│   ├── budget.py                 # Token & wall-clock budget tracker
│   └── prompts/                  # Modular Markdown prompt templates for every pipeline stage
├── demos/
│   ├── hr_policy/                # HR Leave, Travel Expense & Code of Conduct demo (with docs_v2)
│   └── ship_spares/              # Maritime Procurement & Spares Catalogue demo (PDF + CSV)
├── scripts/
│   ├── run_demos.ps1             # PowerShell demo runner
│   └── run_demos.sh              # Bash demo runner
├── tests/
│   ├── fake_llm.py               # Deterministic mock transport for offline CI testing
│   ├── test_units.py             # Unit tests for chunking, JSON extraction, retrieval & tools
│   └── test_pipeline.py          # End-to-end synthesis & artifact verification tests
├── forge.example.json            # Local Ollama / OpenAI-compatible configuration template
├── forge.hosted.example.json     # Hosted OpenAI-compatible endpoint configuration template
└── requirements.txt              # Runtime dependencies
```

---

## Quickstart (Local Setup)

### 1. Clone & Install
```bash
git clone [https://github.com/aditiverma18/forgeai.git](https://github.com/aditiverma18/forgeai.git)
cd forgeai
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Configure Model Backend
ForgeAI works with **Ollama** locally or any **OpenAI-compatible API** (Groq, Google Gemini OpenAI endpoint, OpenRouter, vLLM, LM Studio).

```bash
export FORGE_BACKEND="openai"
export FORGE_BASE_URL="[https://api.groq.com/openai/v1](https://api.groq.com/openai/v1)"
export FORGE_API_KEY="your_api_key_here"
export FORGE_MODEL="meta-llama/llama-4-scout-17b-16e-instruct"
export FORGE_JUDGE_MODEL="openai/gpt-oss-120b"
```

### 3. Launch the Streamlit App
```bash
streamlit run app/streamlit_app.py
```

### 4. Run via CLI
```bash
# Verify model connectivity & JSON mode
python -m forgeai selftest

# Build an agent from the built-in HR Policy demo
python -m forgeai build --brief demos/hr_policy/brief.txt --docs demos/hr_policy/docs --notes demos/hr_policy/requester_notes.md --run-name hr_policy_demo

# Chat interactively with the synthesized agent
python -m forgeai chat --run runs/hr_policy_demo

# Run corpus regression testing against updated policy documents (docs_v2)
python -m forgeai regression --run runs/hr_policy_demo --docs demos/hr_policy/docs_v2
```

---

## Running Automated Tests

All 29 unit and end-to-end pipeline tests run offline using `tests/fake_llm.py`:

```bash
pip install pytest
python -m pytest
```
