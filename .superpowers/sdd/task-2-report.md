# Task 2 Report: CompletionEvaluator in InnerLoop

Date: 2026-07-24

## Scope and implementation

- Updated `src/agent.py`.
  - `Agent` owns an injectable `CompletionEvaluator` and passes the raw
    `user_input` to `InnerLoop.stream` as `user_goal`.
  - `InnerLoop` accepts an optional evaluator, derives a goal from the latest
    user message for direct callers, and buffers every provider candidate.
  - Existing Skill, process-reply, and empty-response gates run before the
    evaluator. A resolved evaluator verdict is required before the cleaned
    candidate is yielded once and used as the final reply.
  - An unresolved verdict keeps the candidate hidden and adds evaluator
    feedback to the next main-model context.
  - Tool execution appends ephemeral `ToolTraceEntry` values with parsed
    arguments for evaluator evidence. Persisted Tool records remain unchanged.
- Updated `tests/test_agent_behavior.py`.
  - The shared `FakeProvider` auto-approves evaluator calls so existing tests
    continue to script only main-model responses.
  - Replaced the immediate-first-chunk expectation with a buffered-release
    integration test.
  - Added greeting approval and unresolved-candidate-then-Tool integration
    tests.
  - Adjusted stream-cleaning and step-event expectations to the buffered,
    independently-evaluated contract.

## TDD evidence

RED command:

```bash
PYTHONPATH=tests python3 -m unittest \
  tests.test_agent_behavior.AgentBehaviorTest.test_stream_chat_buffers_candidate_until_evaluator_approval \
  tests.test_agent_behavior.AgentBehaviorTest.test_greeting_exits_only_after_evaluator_approval \
  tests.test_agent_behavior.AgentBehaviorTest.test_unresolved_candidate_is_hidden_then_main_model_calls_tool
```

Result before production changes: `FAILED (failures=3)`.

- The first yielded chunk was `Hel`, not buffered `Hello`.
- The greeting made zero evaluator calls.
- The unsupported `35°C` candidate was displayed instead of the Tool-backed
  reply.

GREEN command (same focused tests): `Ran 3 tests ... OK`.

Full required behavior suite:

```bash
PYTHONPATH=tests python3 -m unittest tests.test_agent_behavior
```

Result: `Ran 51 tests ... OK`.

## Commit

- Implementation commit: `3d259f2 feat: gate inner loop completion with evaluator`

## Self-check

- Existing Tool wording and process/Skill hard gates from HEAD are retained.
- Candidate text is not emitted before evaluator approval and is emitted as one
  cleaned response after approval.
- Evaluator trace includes Tool name, parsed arguments, output, and error state.
- The implementation deliberately does not add Task 3's consecutive evaluator
  failure fallback.
- `git diff --check` passed before the implementation commit.

## Concerns

- The behavior test command prints an existing `debugpy` frozen-module warning
  from `Agent.stream_chat`; it does not fail the suite and is outside Task 2
  scope.
