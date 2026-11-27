#!/usr/bin/env bash
# Runs both required demonstrations end to end, plus the stretch-goal runs.
# Prereqs: Ollama running with the models pulled (see README), pip install -r requirements.txt
set -euo pipefail
cd "$(dirname "$0")/.."

python -m forgeai selftest

# Demo 1 — HR policy assistant (3 PDFs). Prompt tournament enabled.
python -m forgeai build --brief demos/hr_policy/brief.txt --docs demos/hr_policy/docs \
  --out runs/hr_policy --mode notes --notes demos/hr_policy/requester_notes.md --tournament

# Demo 2 — ship-spares procurement assistant (CSV catalogue + 2 PDFs).
python -m forgeai build --brief demos/ship_spares/brief.txt --docs demos/ship_spares/docs \
  --out runs/ship_spares --mode notes --notes demos/ship_spares/requester_notes.md

# Stretch: regression mode (leave policy revised in docs_v2).
python -m forgeai regress --old-run runs/hr_policy --docs demos/hr_policy/docs_v2 --out runs/hr_policy_v2

# Stretch: factory vs hand-written baseline on the same eval set.
python -m forgeai compare --a runs/hr_policy/agent_definition.json --b baselines/hr_policy_human.json \
  --evals runs/hr_policy/03_evals/evalset.json --out runs/hr_factory_vs_human

echo "All runs finished. Commit the runs/ folder."
