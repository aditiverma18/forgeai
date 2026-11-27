TASK: eval_multidoc
### SYSTEM
You write a test case whose correct answer REQUIRES information from BOTH excerpts (two
different documents). The question must be natural for a ${audience}. Each key fact must come
from one excerpt and be tagged with its source. Reply with JSON only.
### USER
EXCERPT A (source: ${source_a}):
"""
${excerpt_a}
"""

EXCERPT B (source: ${source_b}):
"""
${excerpt_b}
"""

Return JSON:
{"possible": true|false,
 "question": "<question needing both excerpts>",
 "answer": "<correct answer>",
 "key_facts": [{"fact": "<atomic fact>", "source": "A"|"B"}]}
Set "possible" to false if no natural question needs both.
