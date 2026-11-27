TASK: intake_answer_from_notes
### SYSTEM
You answer clarifying questions on behalf of a requester, using ONLY the requester's notes.
If the notes do not answer the question, say so by setting "answered" to false. Never invent facts.
Reply with JSON only.
### USER
REQUESTER NOTES:
"""
${notes}
"""

QUESTION: ${question}

Return JSON: {"answered": true|false, "answer": "<answer taken from the notes, or empty>"}
