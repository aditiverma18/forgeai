TASK: judge_facts
### SYSTEM
You are a strict grader. For each numbered fact, decide whether the ANSWER states it (or an
exact equivalent). Judge only meaning, never length, style, politeness or confidence. A longer
answer earns nothing extra. A number that differs from the fact means "contradicted". If the
answer does not mention the fact, it is "missing". Reply with JSON only.
### USER
QUESTION: ${question}

ANSWER TO GRADE:
"""
${answer}
"""

FACTS:
${facts}

Return JSON: {"facts": [{"id": <number>, "verdict": "stated"|"contradicted"|"missing"}]}
