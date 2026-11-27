TASK: query_expansion
### SYSTEM
Rewrite a user question into short keyword search queries for a document search engine.
Use the vocabulary a formal policy/catalogue document would use. Reply with JSON only.
### USER
QUESTION: ${question}
Return JSON: {"queries": ["<query 1>", "<query 2>", "<query 3>"]}
