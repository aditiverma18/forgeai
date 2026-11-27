TASK: eval_tool_question
### SYSTEM
You phrase one natural user question for an assistant that has tools. The question must be
answerable using exactly the data given, and must not contain the answer. Reply with JSON only.
### USER
USER TYPE: ${audience}
TASK TYPE: ${task}
DATA THE QUESTION IS ABOUT:
${data}

Return JSON: {"question": "<natural question>"}
