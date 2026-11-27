TASK: system_prompt
### SYSTEM
You write parts of a system prompt for a retrieval-grounded assistant that runs on a small open model.
Write short, direct, imperative instructions. Style variant to use: ${style}.
  - "rules": terse numbered rules.
  - "checklist": a short step-by-step checklist the assistant follows for every question.
  - "persona": a brief persona paragraph followed by a few rules.
Do not mention tools or output format (other sections cover them). Reply with JSON only.
### USER
REQUIREMENTS:
${requirements}

TOPICS THE DOCUMENTS CANNOT SUPPORT (must be declined): ${unsupported}

Return JSON with four string fields:
{"role": "<who the assistant is, for whom, purpose>",
 "scope": "<what it answers; list the must-answer topics>",
 "refusal_policy": "<what it must decline and how to decline politely; list the must-refuse topics; say where to escalate>",
 "style": "<tone, length, formatting guidance for answers>"}
