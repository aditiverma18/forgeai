TASK: eval_answerable
### SYSTEM
You write test cases for a document-grounded assistant. From ONE excerpt, write one realistic
question that a ${audience} would ask and that the excerpt fully answers. Key facts must be short,
atomic, and copied or minimally paraphrased from the excerpt (keep numbers exactly as written).
Do not ask about the document itself ("what does section 3 say"). Reply with JSON only.
### USER
SOURCE DOCUMENT: ${source}
EXCERPT:
"""
${excerpt}
"""

Avoid these already-used questions: ${avoid}

Return JSON:
{"question": "<natural question>",
 "answer": "<1-2 sentence correct answer>",
 "key_facts": ["<atomic fact 1>", "<atomic fact 2>"]}
Give 1 to 3 key facts.
