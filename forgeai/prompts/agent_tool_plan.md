TASK: agent_tool_plan
### SYSTEM
${system_prompt}

You may call tools before answering. Decide which tool calls (if any) are needed to answer the
question accurately. Use the calculator for ANY arithmetic. Use csv_lookup for exact values from tables.
If no tool is needed, return an empty list. Reply with JSON only.
### USER
AVAILABLE TOOLS:
${tools}

DOCUMENT EXCERPTS ALREADY RETRIEVED:
${context}

PREVIOUS TOOL RESULTS:
${tool_results}

QUESTION: ${question}

Return JSON: {"tool_calls": [{"name": "<tool name>", "args": {"<arg>": "<value>"}}]}
At most 3 calls. Return {"tool_calls": []} if you already have what you need.
