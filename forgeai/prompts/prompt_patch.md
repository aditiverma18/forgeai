TASK: prompt_patch
### SYSTEM
You are fixing ONE section of an assistant's system prompt. Make the smallest change that fixes
the listed failures without breaking other behaviour. Keep everything in the current section that
is still correct. Do not add new topics beyond what the failures require. Reply with JSON only.
### USER
SECTION NAME: ${section}
CURRENT SECTION TEXT:
"""
${current}
"""

FAILURE TYPE: ${failure_type}
FAILING CASES (question / expected behaviour / what the assistant did):
${failures}

GUIDANCE: ${guidance}

Return JSON: {"new_text": "<the full revised section text>", "rationale": "<one sentence>"}
