# Action-to-Tool Naming Migration Design

## Goal

Align Way Agent with common agent terminology by replacing the Action concept with Tool across the model protocol, runtime code, persisted metadata, logs, GUI status text, skills, documentation, and tests.

## Naming Rules

- New model calls use `<tool name="tool_name">...</tool>`.
- Runtime types and APIs use `ToolResult`, `ToolExecutor`, `extract_tools`, tool records, and `get_last_tool_records`.
- New assistant conversation metadata is stored under `tools`.
- Runtime messages, logs, prompts, and GUI progress text use `Tool`, never `Action`.
- Skill text and project documentation describe concrete operations as tools.

## Compatibility Boundary

Backward compatibility exists only at input boundaries:

- The model response parser accepts legacy `<action>` tags and normalizes them into tool calls.
- Conversation loading accepts legacy assistant `actions` metadata and normalizes it into `tools` in Agent history.
- Existing public Python imports or methods that are likely to be used externally may retain deprecated aliases for one compatibility cycle. These aliases must delegate to Tool implementations and must not appear in prompts, logs, GUI text, or new persisted data.

New output must never produce `<action>` tags or `actions` metadata. Core execution code must operate only on Tool terminology after normalization.

## Runtime Flow

1. The system prompt publishes the dynamic Tool catalog and `<tool>` call format.
2. InnerLoop streams a model reply while hiding internal think and tool blocks from the GUI.
3. The parser normalizes new `<tool>` and legacy `<action>` tags into tool call records.
4. `ToolExecutor` executes each tool and returns `ToolResult`.
5. Tool results are written back into the InnerLoop context for autonomous follow-up reasoning.
6. The final assistant reply is saved separately from its `tools` metadata.
7. OuterLoop includes prior assistant replies and tool results in future reasoning context without displaying metadata in GUI bubbles.

## Logging And Errors

- Every execution log entry uses Tool terminology and includes timestamp, tool name, success or failure status, request body, and result.
- Unknown tools and execution exceptions return Tool errors to InnerLoop so the model can recover.
- Legacy inputs behave identically after normalization and do not produce legacy output fields.

## Testing

Tests must verify:

- New `<tool>` calls execute and remain hidden from final replies.
- Legacy `<action>` calls are accepted at the parser boundary.
- Dynamic prompts contain only Tool instructions and the new tag format.
- New conversations persist `tools`; old `actions` records still load correctly.
- Historical tool results are injected into OuterLoop context.
- GUI progress messages and hidden metadata use Tool terminology.
- Execution logs use Tool terminology for successful and failed calls.
- The complete test suite and Python compilation pass.

## Out Of Scope

- Replacing the current XML-like model call protocol with provider-native function calling.
- Changing the available tool implementations or their behavior.
- Rewriting existing conversation files on disk in bulk.
