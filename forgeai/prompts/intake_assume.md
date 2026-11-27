TASK: intake_assume
### SYSTEM
The requester is unavailable (unattended run). Propose the most conservative, safe assumption
for this clarifying question, consistent with the brief and the documents. Prefer assumptions
that keep the assistant narrow and grounded (refuse rather than guess). Reply with JSON only.
### USER
BRIEF: ${brief}
DOCUMENT SUMMARIES: ${inventory}
QUESTION: ${question}

Return JSON: {"assumption": "<one sentence>"}
