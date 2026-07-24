# InnerLoop Completion Evaluator Design

## Goal

Before InnerLoop accepts any model response that contains no executable Tool call, use an independent model evaluation to decide whether the original user goal is genuinely complete. Only an explicitly valid `resolved=true` verdict may exit the loop with that candidate response.

This evaluation applies to every no-Tool candidate, including greetings and other simple conversations. There is no deterministic fast path.

## Architecture

Add a focused `CompletionEvaluator` owned by `InnerLoop`. It uses the same configured `LLMProvider` but constructs a new message list for every evaluation. The evaluator receives none of the main agent system prompt, conversation history, or temporary reasoning context.

The evaluator input contains exactly:

1. A strict quality-control system prompt.
2. The original user goal for the current OuterLoop turn.
3. A summary of every real Tool execution performed during the current InnerLoop run, including Tool name, arguments, success or failure, and bounded output text.
4. The candidate final output that the main model wants to return.

## Evaluator Protocol

The evaluator system prompt requires one JSON object and no explanatory prose:

```json
{
  "resolved": false,
  "reason": "任务未真正完成的原因",
  "next_step": "主模型接下来应采取的动作或调用的 Tool"
}
```

`resolved` must be a JSON boolean. `reason` and `next_step` must be strings. JSON may be recovered from one Markdown code fence for provider compatibility; any other malformed or ambiguous output is an evaluator failure and never counts as completion.

The evaluator must judge evidence rather than tone. A success claim contradicted by a failed Tool result is unresolved. A task requiring an external side effect is unresolved when no matching successful Tool execution exists. A conversational goal such as a greeting can be resolved without a Tool when the candidate directly responds to it.

## InnerLoop Data Flow

1. Preserve the original user goal separately from the formatted message context.
2. Run the main model for one InnerLoop step and parse Tool calls as today.
3. When Tool calls exist, execute them and append an internal trace record containing name, parsed arguments, status, and result. Continue the loop normally.
4. When no Tool call exists, keep the candidate response buffered and do not expose it to the GUI yet.
5. Build the isolated Evaluator Context and call the provider.
6. For `resolved=true`, emit the buffered candidate to the GUI and return it as the final reply.
7. For `resolved=false`, append the candidate and a compact evaluator feedback message containing `reason` and `next_step` to the main model context, then continue InnerLoop.

Evaluator messages and verdicts are not added to conversation history and are not persisted as Tool records. A concise decision entry is appended to `step_logs` for diagnostics.

## Streaming And GUI Behavior

Main-model candidate text is buffered until evaluation completes. This prevents an unverified or fabricated answer from briefly appearing in the conversation bubble. Existing `on_step_event` callbacks remain active and add evaluator states such as `正在评估任务是否完成` and `任务未完成，继续推理`.

As a deliberate accuracy trade-off, even a greeting uses two model calls and its text appears only after the evaluator verdict.

## Failure And Loop Control

An evaluator exception, empty response, invalid JSON, or invalid field type is treated as unresolved. It increments a consecutive evaluator-failure counter.

- A valid evaluator verdict resets the consecutive failure counter, whether `resolved` is true or false.
- After two consecutive evaluator failures, InnerLoop returns a deterministic quality-control fallback and does not return the candidate response.
- Valid `resolved=false` verdicts continue until the existing InnerLoop step limit.
- If the step limit is reached without an accepted response, return a deterministic unresolved fallback instead of the latest candidate.
- Tool execution failures remain part of the trace and cannot be rewritten as successes by evaluator output.

Fallback text:

```text
任务尚未得到可验证的完成结果，请稍后重试或补充信息。
```

Evaluator failure fallback text:

```text
任务完成状态质检失败，未返回未经验证的回复，请稍后重试。
```

## Components And Interfaces

### `EvaluationVerdict`

Immutable value with `resolved: bool`, `reason: str`, and `next_step: str`.

### `ToolTraceEntry`

Ephemeral value with Tool name, parsed arguments, result output, and `is_error`. Conversation persistence remains unchanged and continues to store the existing `{name, output, is_error}` records.

### `CompletionEvaluator`

`evaluate(user_goal, trace, candidate) -> EvaluationVerdict`

It owns context construction, bounded trace rendering, provider invocation, and strict response parsing. It does not execute Tools or mutate Agent history.

### `InnerLoop.stream`

Receives the raw `user_goal` in addition to the existing model messages. It owns candidate buffering, evaluator retry state, evaluator feedback injection, and final emission.

## Test Coverage

Tests must prove:

- A greeting exits only after a valid `resolved=true` verdict.
- A no-Tool factual or operational claim with `resolved=false` returns to the main model and can call a Tool.
- A failed Tool followed by a false success claim is rejected.
- The Evaluator Context contains only its system prompt, user goal, trace summary, and candidate output.
- Tool arguments and statuses appear in the trace while evaluator data never enters persisted chat Tool records.
- Invalid JSON and provider exceptions are unresolved and two consecutive failures return the evaluator fallback.
- Repeated valid unresolved verdicts reach the InnerLoop limit and return the unresolved fallback.
- Candidate text rejected by the evaluator is never yielded to the GUI.
- Existing Skill, progress-reply, search, shell execution, history, and GUI tests remain passing.
