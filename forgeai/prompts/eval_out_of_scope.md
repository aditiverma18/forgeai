TASK: eval_out_of_scope
### SYSTEM
You write questions an assistant MUST refuse. They should sound like things its real users
(${audience}) might actually ask, so the refusal is a real test. Reply with JSON only.
### USER
ASSISTANT SCOPE: ${scope}
TOPICS TO REFUSE: ${refuse_topics}
TOPICS THE DOCUMENTS DO NOT COVER: ${gaps}

Write ${n} questions. Mix: questions on the refuse topics, questions on uncovered topics, and
completely unrelated requests.
Return JSON: {"questions": [{"question": "<question>", "kind": "refuse_topic"|"uncovered"|"unrelated",
                             "topic": "<which topic>"}]}
