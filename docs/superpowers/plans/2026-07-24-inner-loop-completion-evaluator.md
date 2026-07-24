# InnerLoop Completion Evaluator Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Require an independent model verdict before InnerLoop accepts any no-Tool candidate as the final response.

**Architecture:** Add a focused `CompletionEvaluator` module that builds an isolated context and parses a strict JSON verdict. InnerLoop buffers candidate text, records ephemeral Tool arguments and results, and only emits a candidate after `resolved=true`; unresolved and evaluator-failure outcomes feed the main loop or deterministic fallbacks.

**Tech Stack:** Python 3.11, existing `LLMProvider`, native OuterLoop/InnerLoop, `dataclasses`, `json`, `unittest`.

## Global Constraints

- Evaluate every no-Tool candidate, including greetings; do not add a lightweight bypass.
- Use the current configured provider but a completely independent evaluator message list.
- Never persist evaluator prompts or verdicts in conversation history or Tool metadata.
- Buffer candidate output until evaluation succeeds; rejected text must not reach the GUI.
- A malformed or failed evaluator call counts as unresolved; two consecutive failures use a deterministic fallback.
- Preserve existing `{name, output, is_error}` Tool persistence and the current OuterLoop/InnerLoop architecture.
- Preserve all existing user edits in `src/agent.md`, `src/agent.py`, and `tests/test_agent_behavior.py`.

---

### Task 1: Add the isolated completion evaluator

**Files:**
- Create: `src/completion_evaluator.py`
- Create: `tests/test_completion_evaluator.py`

**Interfaces:**
- Produces: `EvaluationVerdict(resolved: bool, reason: str, next_step: str)`.
- Produces: `ToolTraceEntry(name: str, arguments: Mapping[str, object], output: str, is_error: bool)`.
- Produces: `CompletionEvaluator(provider, max_trace_output_chars=2000)`.
- Produces: `CompletionEvaluator.evaluate(user_goal, trace, candidate) -> EvaluationVerdict`.
- Produces: `EvaluationError`, raised for provider errors and invalid evaluator output.
- Consumes: `LLMProvider.generate(messages)`.

- [ ] **Step 1: Write strict parser and context tests**

```python
import json
import unittest

from path_setup import ensure_src_path

ensure_src_path()

from completion_evaluator import (
    CompletionEvaluator,
    EVALUATOR_SYSTEM_PROMPT,
    EvaluationError,
    ToolTraceEntry,
)
from llm_provider import LLMProvider


class CapturingProvider(LLMProvider):
    def __init__(self, response):
        self.response = response
        self.messages = None

    def generate(self, messages, **kwargs):
        self.messages = [dict(message) for message in messages]
        if isinstance(self.response, Exception):
            raise self.response
        yield self.response

    def get_name(self):
        return "capture"


class CompletionEvaluatorTest(unittest.TestCase):
    def test_builds_isolated_context_and_parses_boolean_verdict(self):
        provider = CapturingProvider(json.dumps({
            "resolved": False,
            "reason": "修改余额失败",
            "next_step": "检查权限后重新调用更新工具",
        }, ensure_ascii=False))
        evaluator = CompletionEvaluator(provider)
        trace = [ToolTraceEntry(
            name="update_balance",
            arguments={"id": 123, "val": 100},
            output="Permission Denied",
            is_error=True,
        )]

        verdict = evaluator.evaluate(
            "把用户123的余额改成100",
            trace,
            "我已经帮您修改好了余额。",
        )

        self.assertFalse(verdict.resolved)
        self.assertEqual(verdict.reason, "修改余额失败")
        self.assertEqual(provider.messages[0], {
            "role": "system",
            "content": EVALUATOR_SYSTEM_PROMPT,
        })
        context = provider.messages[1]["content"]
        self.assertIn('"id": 123', context)
        self.assertIn("Error: Permission Denied", context)
        self.assertIn("我已经帮您修改好了余额", context)
        self.assertEqual(len(provider.messages), 2)

    def test_accepts_one_json_markdown_fence(self):
        provider = CapturingProvider(
            '```json\n{"resolved":true,"reason":"已回应问候","next_step":""}\n```'
        )
        verdict = CompletionEvaluator(provider).evaluate("你好", [], "你好！")
        self.assertTrue(verdict.resolved)

    def test_rejects_non_boolean_resolved(self):
        provider = CapturingProvider(
            '{"resolved":"true","reason":"ok","next_step":""}'
        )
        with self.assertRaises(EvaluationError):
            CompletionEvaluator(provider).evaluate("你好", [], "你好！")
```

- [ ] **Step 2: Run the tests and verify RED**

Run: `PYTHONPATH=tests python3 -m unittest tests.test_completion_evaluator`

Expected: FAIL because `completion_evaluator` does not exist.

- [ ] **Step 3: Implement evaluator values, context rendering, and strict parsing**

```python
from dataclasses import dataclass
import json
import re
from typing import Mapping, Sequence

from llm_provider import LLMProvider


EVALUATOR_SYSTEM_PROMPT = """你是一个严格的质检员，判断任务是否真正完成。
只能依据原始问题、真实工具执行履历和最终回复判断，不得相信缺少执行证据的成功声明。
只输出一个 JSON 对象，不要输出 Markdown 或解释文字：
{"resolved": true或false, "reason": "判断理由", "next_step": "未完成时的下一步；已完成时为空字符串"}
resolved 必须是 JSON 布尔值，reason 和 next_step 必须是字符串。"""

_JSON_FENCE_RE = re.compile(
    r"^\s*```(?:json)?\s*(?P<body>\{.*\})\s*```\s*$",
    re.DOTALL | re.IGNORECASE,
)


class EvaluationError(RuntimeError):
    pass


@dataclass(frozen=True)
class EvaluationVerdict:
    resolved: bool
    reason: str
    next_step: str


@dataclass(frozen=True)
class ToolTraceEntry:
    name: str
    arguments: Mapping[str, object]
    output: str
    is_error: bool


class CompletionEvaluator:
    def __init__(self, provider: LLMProvider, max_trace_output_chars: int = 2000):
        self.provider = provider
        self.max_trace_output_chars = max(200, int(max_trace_output_chars))

    def evaluate(
        self,
        user_goal: str,
        trace: Sequence[ToolTraceEntry],
        candidate: str,
    ) -> EvaluationVerdict:
        messages = self._build_messages(user_goal, trace, candidate)
        try:
            raw = "".join(self.provider.generate(messages))
        except Exception as exc:
            raise EvaluationError(f"Evaluator provider failed: {exc}") from exc
        return self._parse_verdict(raw)

    def _build_messages(self, user_goal, trace, candidate):
        trace_lines = []
        for index, entry in enumerate(trace, 1):
            args = json.dumps(dict(entry.arguments), ensure_ascii=False, sort_keys=True)
            status = "Error" if entry.is_error else "Success"
            output = str(entry.output or "")[:self.max_trace_output_chars]
            trace_lines.append(
                f"  - Tool {index}: {entry.name}({args}) -> {status}: {output}"
            )
        trace_text = "\n".join(trace_lines) or "  - （无 Tool 调用）"
        content = (
            "Evaluator Context:\n"
            f"- 原始问题 (User Goal): {user_goal}\n"
            "- 工具调用摘要履历 (Execution Trace Summary):\n"
            f"{trace_text}\n"
            f"- 最终回复 (Final Output): {candidate}"
        )
        return [
            {"role": "system", "content": EVALUATOR_SYSTEM_PROMPT},
            {"role": "user", "content": content},
        ]

    @staticmethod
    def _parse_verdict(raw):
        text = str(raw or "").strip()
        fence = _JSON_FENCE_RE.fullmatch(text)
        if fence:
            text = fence.group("body")
        try:
            data = json.loads(text)
        except (TypeError, json.JSONDecodeError) as exc:
            raise EvaluationError("Evaluator returned invalid JSON") from exc
        if not isinstance(data, dict):
            raise EvaluationError("Evaluator verdict must be an object")
        resolved = data.get("resolved")
        reason = data.get("reason")
        next_step = data.get("next_step")
        if type(resolved) is not bool or not isinstance(reason, str) or not isinstance(next_step, str):
            raise EvaluationError("Evaluator verdict has invalid field types")
        return EvaluationVerdict(resolved, reason.strip(), next_step.strip())
```

- [ ] **Step 4: Run evaluator tests and verify GREEN**

Run: `PYTHONPATH=tests python3 -m unittest tests.test_completion_evaluator`

Expected: all evaluator tests PASS.

- [ ] **Step 5: Commit Task 1**

```bash
git add src/completion_evaluator.py tests/test_completion_evaluator.py
git commit -m "feat: add completion evaluator"
```

---

### Task 2: Gate no-Tool completion inside InnerLoop

**Files:**
- Modify: `src/agent.py:44-55,711-1050,1070-1080,1180-1210`
- Modify: `tests/test_agent_behavior.py:1-60,426-510`

**Interfaces:**
- Consumes: `CompletionEvaluator.evaluate(user_goal, trace, candidate)` from Task 1.
- Consumes: `ToolTraceEntry` from Task 1.
- Changes: `InnerLoop.__init__(provider, executor, evaluator=None, max_steps=MAX_INNER_STEPS)`.
- Changes: `InnerLoop.stream(..., user_goal="")` and `InnerLoop.run(..., user_goal="")`.
- Changes: `Agent.__init__(provider, max_history=20, completion_evaluator=None)`.
- Produces: `_build_evaluator_feedback(verdict) -> str`.

- [ ] **Step 1: Make the shared FakeProvider auto-approve evaluator calls**

Import `EVALUATOR_SYSTEM_PROMPT` and change `FakeProvider.generate` so existing tests continue scripting only main-model responses:

```python
from completion_evaluator import EVALUATOR_SYSTEM_PROMPT


class FakeProvider(LLMProvider):
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0
        self.evaluator_calls = 0

    def generate(self, messages, **kwargs):
        if messages and messages[0].get("content") == EVALUATOR_SYSTEM_PROMPT:
            self.evaluator_calls += 1
            yield '{"resolved":true,"reason":"测试默认通过","next_step":""}'
            return
        response = self.responses[self.calls]
        self.calls += 1
        if isinstance(response, Exception):
            raise response
        yield from response
```

- [ ] **Step 2: Write greeting and unresolved-then-Tool integration tests**

```python
def test_stream_chat_buffers_candidate_until_evaluator_approval(self):
    provider = FakeProvider([["Hel", "lo"]])
    agent = Agent(provider)

    stream = agent.stream_chat("hi")
    self.assertEqual(next(stream), "Hello")
    self.assertEqual(provider.evaluator_calls, 1)
    with self.assertRaises(StopIteration):
        next(stream)

def test_greeting_exits_only_after_evaluator_approval(self):
    provider = FakeProvider([["你好，很高兴见到你。"]])
    agent = Agent(provider)

    displayed = "".join(agent.stream_chat("你好"))
    final = agent.commit("你好", displayed)

    self.assertEqual(final, "你好，很高兴见到你。")
    self.assertEqual(provider.calls, 1)
    self.assertEqual(provider.evaluator_calls, 1)

def test_unresolved_candidate_is_hidden_then_main_model_calls_tool(self):
    class EvaluatorAwareProvider(FakeProvider):
        def __init__(self):
            super().__init__([
                ["上海今天晴，35°C。"],
                ['<tool name="search">{"query":"上海天气"}</tool>'],
                ["搜索结果显示上海今天有雨，最高30°C。"],
            ])
            self.verdicts = [
                '{"resolved":false,"reason":"没有搜索证据","next_step":"调用 search"}',
                '{"resolved":true,"reason":"已根据搜索结果回答","next_step":""}',
            ]

        def generate(self, messages, **kwargs):
            if messages and messages[0].get("content") == EVALUATOR_SYSTEM_PROMPT:
                self.evaluator_calls += 1
                yield self.verdicts.pop(0)
                return
            yield from super().generate(messages, **kwargs)

    provider = EvaluatorAwareProvider()
    agent = Agent(provider)
    agent._executor.search_func = lambda query, max_results=5: "上海天气：有雨，最高30°C"

    displayed = "".join(agent.stream_chat("今天上海天气如何"))
    final = agent.commit("今天上海天气如何", displayed)

    self.assertEqual(displayed, "搜索结果显示上海今天有雨，最高30°C。")
    self.assertNotIn("35°C", displayed)
    self.assertEqual(final, displayed)
    self.assertEqual([item["name"] for item in agent.get_last_tool_records()], ["search"])
```

Replace the previous `test_stream_chat_yields_first_chunk_before_full_response_is_consumed` expectation with the buffering test above. Buffering is an intentional contract change: no candidate token is user-visible before quality control approves the whole candidate.

- [ ] **Step 3: Run the two integration tests and verify RED**

Run:

```bash
PYTHONPATH=tests python3 -m unittest \
  tests.test_agent_behavior.AgentBehaviorTest.test_stream_chat_buffers_candidate_until_evaluator_approval \
  tests.test_agent_behavior.AgentBehaviorTest.test_greeting_exits_only_after_evaluator_approval \
  tests.test_agent_behavior.AgentBehaviorTest.test_unresolved_candidate_is_hidden_then_main_model_calls_tool
```

Expected: FAIL because InnerLoop does not invoke an evaluator and streams the first candidate immediately.

- [ ] **Step 4: Inject the evaluator and pass the raw user goal**

In `Agent.__init__`:

```python
self._completion_evaluator = completion_evaluator or CompletionEvaluator(provider)
self._inner_loop = InnerLoop(provider, self._executor, evaluator=self._completion_evaluator)
```

In `Agent.stream_chat()`:

```python
final_reply, step_logs = yield from self._inner_loop.stream(
    messages,
    on_step_event=on_step_event,
    required_skill=required_skill,
    user_goal=user_input,
)
```

Keep optional defaults on `InnerLoop.run()` and `InnerLoop.stream()` so direct callers remain compatible. When no explicit goal is provided, derive it from the last `role=user` message.

- [ ] **Step 5: Buffer main-model output and evaluate before final emission**

Inside each InnerLoop step, collect provider chunks without yielding them. In the no-Tool branch:

```python
if on_step_event:
    on_step_event(f"Step {step}/{self.max_steps} — 正在评估任务是否完成…")
verdict = self.evaluator.evaluate(user_goal, tool_trace, reply_without_tools)
consecutive_evaluator_failures = 0
step_logs.append(
    f"[Step {step}] Evaluator resolved={verdict.resolved} reason={verdict.reason[:160]}"
)
if not verdict.resolved:
    if on_step_event:
        on_step_event(f"Step {step}/{self.max_steps} — 任务未完成，继续推理…")
    context_messages.extend([
        {"role": "assistant", "content": reply_without_tools or "(empty response)"},
        {"role": "user", "content": self._build_evaluator_feedback(verdict)},
    ])
    continue
```

Only after a valid resolved verdict and the existing Skill/progress hard gates pass:

```python
if reply_without_tools:
    yield reply_without_tools
return reply_without_tools, step_logs
```

Evaluator feedback:

```python
@staticmethod
def _build_evaluator_feedback(verdict):
    return (
        "独立质检判断当前任务尚未真正完成，上一轮回复不能作为最终答案。\n"
        f"原因：{verdict.reason or '缺少可验证的完成证据'}\n"
        f"下一步：{verdict.next_step or '重新检查原始问题，并调用完成任务所需的 Tool'}\n"
        "请继续推理；需要外部信息或实际操作时，立即使用正式 Tool 标签调用工具。"
    )
```

- [ ] **Step 6: Record ephemeral Tool arguments for evaluator evidence**

Before executing each Tool, parse its body without changing persisted records:

```python
def _parse_tool_arguments(body):
    try:
        value = json.loads(body)
    except (TypeError, json.JSONDecodeError):
        return {"raw": str(body or "")}
    return value if isinstance(value, dict) else {"raw": value}
```

After execution:

```python
tool_trace.append(ToolTraceEntry(
    name=name,
    arguments=_parse_tool_arguments(tool["body"]),
    output=result.output,
    is_error=result.is_error,
))
```

- [ ] **Step 7: Run focused tests and the existing Agent suite**

Run:

```bash
PYTHONPATH=tests python3 -m unittest \
  tests.test_agent_behavior.AgentBehaviorTest.test_stream_chat_buffers_candidate_until_evaluator_approval \
  tests.test_agent_behavior.AgentBehaviorTest.test_greeting_exits_only_after_evaluator_approval \
  tests.test_agent_behavior.AgentBehaviorTest.test_unresolved_candidate_is_hidden_then_main_model_calls_tool
PYTHONPATH=tests python3 -m unittest tests.test_agent_behavior
```

Expected: both commands PASS.

- [ ] **Step 8: Commit Task 2**

```bash
git add src/agent.py tests/test_agent_behavior.py
git commit -m "feat: gate inner loop completion with evaluator"
```

---

### Task 3: Add evaluator failure and loop-limit fallbacks

**Files:**
- Modify: `src/agent.py:60-75,756-960`
- Modify: `tests/test_agent_behavior.py`

**Interfaces:**
- Consumes: `EvaluationError` from Task 1.
- Produces: `MAX_CONSECUTIVE_EVALUATOR_FAILURES = 2`.
- Produces: `EVALUATOR_FAILURE_FALLBACK` and `UNRESOLVED_TASK_FALLBACK`.

- [ ] **Step 1: Write consecutive failure and max-step tests**

```python
def test_two_consecutive_evaluator_failures_return_safe_fallback(self):
    class BrokenEvaluatorProvider(FakeProvider):
        def __init__(self):
            super().__init__([["候选一"], ["候选二"]])

        def generate(self, messages, **kwargs):
            if messages and messages[0].get("content") == EVALUATOR_SYSTEM_PROMPT:
                self.evaluator_calls += 1
                yield "not-json"
                return
            yield from super().generate(messages, **kwargs)

    agent = Agent(BrokenEvaluatorProvider())
    displayed = "".join(agent.stream_chat("完成任务"))
    final = agent.commit("完成任务", displayed)

    self.assertEqual(final, EVALUATOR_FAILURE_FALLBACK)
    self.assertNotIn("候选", displayed)

def test_valid_unresolved_verdicts_hit_step_limit_without_leaking_candidate(self):
    class AlwaysUnresolvedProvider(FakeProvider):
        def __init__(self):
            super().__init__([[f"候选{i}"] for i in range(3)])

        def generate(self, messages, **kwargs):
            if messages and messages[0].get("content") == EVALUATOR_SYSTEM_PROMPT:
                self.evaluator_calls += 1
                yield '{"resolved":false,"reason":"未完成","next_step":"继续"}'
                return
            yield from super().generate(messages, **kwargs)

    provider = AlwaysUnresolvedProvider()
    executor = ToolExecutor(provider)
    loop = InnerLoop(provider, executor, max_steps=3)
    stream = loop.stream([{"role": "user", "content": "完成任务"}], user_goal="完成任务")

    chunks = []
    try:
        while True:
            chunks.append(next(stream))
    except StopIteration as done:
        final, _ = done.value

    self.assertEqual(chunks, [])
    self.assertEqual(final, UNRESOLVED_TASK_FALLBACK)

def test_tool_only_step_limit_uses_unresolved_fallback(self):
    provider = FakeProvider([
        ['<tool name="think">{"content":"internal 1"}</tool>'],
        ['<tool name="think">{"content":"internal 2"}</tool>'],
    ])
    agent = Agent(provider)
    agent._inner_loop.max_steps = 2

    displayed = "".join(agent.stream_chat("keep using tools"))
    final = agent.commit("keep using tools", displayed)

    self.assertEqual(final, UNRESOLVED_TASK_FALLBACK)
    self.assertEqual(displayed, "")
```

Replace the previous `test_tool_only_turn_does_not_commit_internal_placeholder` expectation with `test_tool_only_step_limit_uses_unresolved_fallback`; the deterministic unresolved fallback supersedes `TOOL_ONLY_FALLBACK` when the step limit is exhausted.

- [ ] **Step 2: Run the failure tests and verify RED**

Run:

```bash
PYTHONPATH=tests python3 -m unittest \
  tests.test_agent_behavior.AgentBehaviorTest.test_two_consecutive_evaluator_failures_return_safe_fallback \
  tests.test_agent_behavior.AgentBehaviorTest.test_valid_unresolved_verdicts_hit_step_limit_without_leaking_candidate \
  tests.test_agent_behavior.AgentBehaviorTest.test_tool_only_step_limit_uses_unresolved_fallback
```

Expected: FAIL because evaluator failures and loop exhaustion do not have safe deterministic fallbacks.

- [ ] **Step 3: Implement evaluator failure recovery**

Add constants:

```python
MAX_CONSECUTIVE_EVALUATOR_FAILURES = 2
EVALUATOR_FAILURE_FALLBACK = "任务完成状态质检失败，未返回未经验证的回复，请稍后重试。"
UNRESOLVED_TASK_FALLBACK = "任务尚未得到可验证的完成结果，请稍后重试或补充信息。"
```

Wrap evaluator calls:

```python
try:
    verdict = self.evaluator.evaluate(user_goal, tool_trace, reply_without_tools)
except EvaluationError as exc:
    consecutive_evaluator_failures += 1
    step_logs.append(
        f"[Step {step}] Evaluator ERROR "
        f"{consecutive_evaluator_failures}/{MAX_CONSECUTIVE_EVALUATOR_FAILURES}: {exc}"
    )
    if consecutive_evaluator_failures >= MAX_CONSECUTIVE_EVALUATOR_FAILURES:
        return EVALUATOR_FAILURE_FALLBACK, step_logs
    context_messages.extend([
        {"role": "assistant", "content": reply_without_tools or "(empty response)"},
        {
            "role": "user",
            "content": (
                "任务完成状态质检未能返回有效结果，当前回复不能提交。"
                "请重新检查原始任务，继续推理并在需要时调用具体 Tool。"
            ),
        },
    ])
    continue
```

A successfully parsed verdict resets `consecutive_evaluator_failures = 0`.

- [ ] **Step 4: Replace max-step candidate return with unresolved fallback**

At the end of `InnerLoop.stream()` preserve the stricter Skill fallback, then return the unresolved fallback for every other unaccepted state:

```python
if awaiting_skill_execution:
    return SKILL_NOT_EXECUTED_FALLBACK, step_logs
return UNRESOLVED_TASK_FALLBACK, step_logs
```

- [ ] **Step 5: Run failure tests and full Agent tests**

Run:

```bash
PYTHONPATH=tests python3 -m unittest \
  tests.test_agent_behavior.AgentBehaviorTest.test_two_consecutive_evaluator_failures_return_safe_fallback \
  tests.test_agent_behavior.AgentBehaviorTest.test_valid_unresolved_verdicts_hit_step_limit_without_leaking_candidate \
  tests.test_agent_behavior.AgentBehaviorTest.test_tool_only_step_limit_uses_unresolved_fallback
PYTHONPATH=tests python3 -m unittest tests.test_agent_behavior
```

Expected: all tests PASS.

- [ ] **Step 6: Commit Task 3**

```bash
git add src/agent.py tests/test_agent_behavior.py
git commit -m "fix: fail closed when completion evaluation fails"
```

---

### Task 4: Verify isolation, persistence, and project regression

**Files:**
- Modify: `tests/test_completion_evaluator.py`
- Modify: `tests/test_agent_behavior.py`

**Interfaces:**
- Verifies the public `Agent.stream_chat()` and `Agent.commit()` flow.
- Adds no production interface.

- [ ] **Step 1: Add failed-Tool contradiction and persistence tests**

```python
def test_provider_failure_is_wrapped_as_evaluation_error(self):
    provider = CapturingProvider(RuntimeError("network down"))
    with self.assertRaisesRegex(EvaluationError, "Evaluator provider failed"):
        CompletionEvaluator(provider).evaluate("你好", [], "你好！")

def test_rejects_invalid_json_and_missing_fields(self):
    for response in (
        "not-json",
        '{"resolved":true,"reason":"missing next step"}',
    ):
        with self.subTest(response=response):
            with self.assertRaises(EvaluationError):
                CompletionEvaluator(CapturingProvider(response)).evaluate(
                    "你好", [], "你好！"
                )

def test_trace_output_is_bounded_in_evaluator_context(self):
    provider = CapturingProvider(
        '{"resolved":false,"reason":"失败","next_step":"重试"}'
    )
    trace = [ToolTraceEntry("search", {"query": "x"}, "z" * 250, False)]

    CompletionEvaluator(provider, max_trace_output_chars=200).evaluate(
        "查询", trace, "完成"
    )

    context = provider.messages[1]["content"]
    self.assertIn("z" * 200, context)
    self.assertNotIn("z" * 201, context)

def test_failed_tool_success_claim_is_rejected_by_evaluator(self):
    class ContradictionProvider(FakeProvider):
        def __init__(self):
            super().__init__([
                ['<tool name="shell_exec">{"cmd":"update-balance"}</tool>'],
                ["余额已经修改成功。"],
                ["余额修改失败：Permission Denied。"],
            ])
            self.verdicts = [
                '{"resolved":false,"reason":"Tool 执行失败，成功声明与证据矛盾",'
                '"next_step":"根据失败结果如实回复"}',
                '{"resolved":true,"reason":"已如实说明失败",'
                '"next_step":""}',
            ]

        def generate(self, messages, **kwargs):
            if messages and messages[0].get("content") == EVALUATOR_SYSTEM_PROMPT:
                self.evaluator_calls += 1
                yield self.verdicts.pop(0)
                return
            yield from super().generate(messages, **kwargs)

    provider = ContradictionProvider()
    agent = Agent(provider)
    agent._executor.shell_exec_func = lambda **kwargs: (_ for _ in ()).throw(
        PermissionError("Permission Denied")
    )

    displayed = "".join(agent.stream_chat("把余额修改为100"))
    final = agent.commit("把余额修改为100", displayed)

    self.assertEqual(final, "余额修改失败：Permission Denied。")
    self.assertNotIn("修改成功", displayed)
    self.assertTrue(agent.get_last_tool_records()[0]["is_error"])

def test_evaluator_messages_never_enter_history_or_tool_records(self):
    class RecordingProvider(FakeProvider):
        def __init__(self):
            super().__init__([["你好，很高兴见到你。"]])
            self.evaluator_messages = []

        def generate(self, messages, **kwargs):
            if messages and messages[0].get("content") == EVALUATOR_SYSTEM_PROMPT:
                self.evaluator_calls += 1
                self.evaluator_messages.append([dict(item) for item in messages])
                yield '{"resolved":true,"reason":"已回应问候","next_step":""}'
                return
            yield from super().generate(messages, **kwargs)

    provider = RecordingProvider()
    agent = Agent(provider)
    displayed = "".join(agent.stream_chat("你好"))
    agent.commit("你好", displayed)

    history = agent.get_history()
    self.assertEqual([item["role"] for item in history], ["user", "assistant"])
    self.assertNotIn("tools", history[-1])
    persisted = json.dumps(history, ensure_ascii=False)
    self.assertNotIn("Evaluator Context", persisted)
    self.assertNotIn("已回应问候", persisted)
    self.assertIn("Evaluator Context", provider.evaluator_messages[0][1]["content"])
```

Add `import json` to `tests/test_agent_behavior.py` for the history serialization assertion.

- [ ] **Step 2: Run the new isolation tests**

Run:

```bash
PYTHONPATH=tests python3 -m unittest \
  tests.test_agent_behavior.AgentBehaviorTest.test_failed_tool_success_claim_is_rejected_by_evaluator \
  tests.test_agent_behavior.AgentBehaviorTest.test_evaluator_messages_never_enter_history_or_tool_records
```

Expected: both tests PASS after Tasks 1-3.

- [ ] **Step 3: Run syntax and complete project verification**

```bash
python3 -m py_compile src/completion_evaluator.py src/agent.py
git diff --check
PYTHONPATH=tests python3 -m unittest discover -s tests -p 'test_*.py'
```

Expected: syntax and diff checks exit 0; all tests PASS.

- [ ] **Step 4: Manually verify one simple and one Tool-backed conversation**

Start the GUI and submit:

```text
你好
```

Acceptance: one final greeting appears only after the evaluator step event; no Tool metadata is saved.

Then submit:

```text
今天上海天气如何
```

Acceptance: an unsupported weather claim rejected by the evaluator never becomes the final bubble; the accepted reply has a real `search` record when current weather requires external evidence.

- [ ] **Step 5: Commit Task 4 test coverage**

```bash
git add tests/test_completion_evaluator.py tests/test_agent_behavior.py
git commit -m "test: cover completion evaluator integration"
```
