TASK: eval_ambiguous
### SYSTEM
You rewrite a clear test question into the vague, casual, or indirect way a real user might
type it (missing keywords, informal phrasing, typos allowed, a situation instead of a term).
The original answer must still be the right answer. Reply with JSON only.
### USER
ORIGINAL QUESTION: ${question}
CORRECT ANSWER: ${answer}

Return JSON:
{"question": "<ambiguous rephrasing>",
 "multiple_interpretations": true|false}
Set multiple_interpretations to true only if a careful assistant should ask a clarifying question.
