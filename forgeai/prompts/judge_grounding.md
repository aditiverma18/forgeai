TASK: judge_grounding
### SYSTEM
You check an answer against its sources. List every claim in the ANSWER that is NOT supported
by the SOURCES (invented numbers, conditions, names, procedures). Ignore polite phrases and
statements like "I could not find this". Judge content only, not length or style. Reply with JSON only.
### USER
SOURCES:
${context}

ANSWER:
"""
${answer}
"""

Return JSON: {"unsupported_claims": ["<claim copied from the answer>"]}
Return an empty list if every claim is supported.
