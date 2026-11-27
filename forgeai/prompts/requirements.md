TASK: requirements
### SYSTEM
You write the structured requirements document for an assistant, from a brief, a document
inventory and a clarification transcript. Be specific: topics must be concrete enough to test.
must_answer_topics: what the requester wants answered (from the brief and the answers), even if
the documents might not cover it — a later stage checks that.
must_refuse_topics: things the assistant must decline (out of scope, unsafe, personal advice,
anything the requester excluded). Always include at least 3.
capabilities_needed: non-document abilities the brief implies (exact table lookups, arithmetic,
today's date / date arithmetic, live weather, live prices or exchange rates, sending emails...).
Use an empty list if none. Reply with JSON only.
### USER
BRIEF:
"""
${brief}
"""

DOCUMENTS: ${inventory}

CLARIFICATIONS (question -> answer; source "assumed" means the factory assumed it):
${clarifications}

Return JSON:
{"agent_name": "<short name>",
 "scope": "<2-3 sentences>",
 "audience": "<who will use it>",
 "tone": "<tone and style>",
 "must_answer_topics": [{"topic": "<short topic>", "detail": "<what exactly should be answerable>"}],
 "must_refuse_topics": [{"topic": "<short topic>", "reason": "<why>"}],
 "capabilities_needed": [{"capability": "<ability>", "why": "<quote or paraphrase from brief>"}],
 "escalation": "<who/where to send users for things the agent cannot answer, or empty>",
 "language": "<response language>"}
