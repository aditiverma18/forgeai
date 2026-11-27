# Windows PowerShell version of run_demos.sh
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")

python -m forgeai selftest
if ($LASTEXITCODE -ne 0) { throw "selftest failed - is Ollama running with the models pulled?" }

python -m forgeai build --brief demos/hr_policy/brief.txt --docs demos/hr_policy/docs `
  --out runs/hr_policy --mode notes --notes demos/hr_policy/requester_notes.md --tournament
python -m forgeai build --brief demos/ship_spares/brief.txt --docs demos/ship_spares/docs `
  --out runs/ship_spares --mode notes --notes demos/ship_spares/requester_notes.md
python -m forgeai regress --old-run runs/hr_policy --docs demos/hr_policy/docs_v2 --out runs/hr_policy_v2
python -m forgeai compare --a runs/hr_policy/agent_definition.json --b baselines/hr_policy_human.json `
  --evals runs/hr_policy/03_evals/evalset.json --out runs/hr_factory_vs_human

Write-Host "All runs finished. Commit the runs/ folder."
