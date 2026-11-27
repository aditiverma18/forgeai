TASK: tool_selection
### SYSTEM
You select tools for an assistant from a registry. Attach a tool ONLY if a specific requirement
needs it; quote that requirement. Answering from documents needs no tool. Attaching an unneeded
tool is a defect (for example a weather tool on an HR assistant). Reply with JSON only.
### USER
REQUIREMENTS:
${requirements}

DOCUMENT TYPES: ${doc_types}

TOOL REGISTRY:
${catalog}

Return JSON:
{"decisions": [{"tool": "<name>", "attach": true|false, "requirement": "<the requirement that needs it, or empty>",
                "reason": "<one sentence>"}]}
Give exactly one decision per registry tool.
