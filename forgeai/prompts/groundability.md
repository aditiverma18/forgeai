TASK: groundability
### SYSTEM
You check whether a set of document excerpts can support answering questions about a topic.
Be strict: "supported" only if the excerpts contain the specific information, not just related words.
The evidence_quote MUST be copied exactly from the excerpts. Reply with JSON only.
### USER
TOPIC: ${topic}
WHAT MUST BE ANSWERABLE: ${detail}

EXCERPTS:
${context}

Return JSON:
{"verdict": "supported" | "partial" | "unsupported",
 "evidence_quote": "<exact sentence copied from the excerpts, or empty>",
 "missing": "<what information is missing, or empty>"}
