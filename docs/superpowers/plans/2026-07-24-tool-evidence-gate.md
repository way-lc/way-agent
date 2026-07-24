# Tool Evidence Gate Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Prevent Way Agent from answering current/external-data requests without real Tool evidence and make malformed textual Tool calls recover within the same user turn.

**Architecture:** Add a deterministic requirement resolver before InnerLoop and a per-turn requirement tracker inside InnerLoop. Requirements are derived from user intent, not from claims in the model response. InnerLoop may finish only when all required evidence has been observed from successful real Tool executions; malformed strings such as `[调用 search] {...}` are rejected and corrected, never executed directly.

**Tech Stack:** Python 3.11, existing native OuterLoop/InnerLoop, existing `ToolExecutor`, `unittest`.

## Global Constraints

- Keep the native OuterLoop/InnerLoop architecture; do not add LangGraph.
- Preserve the existing `<tool name="...">...</tool>` and `<tool_code>...</tool_code>` protocols and legacy `<action>` input compatibility.
- Do not execute pseudo Tool text such as `[调用 search] {...}`; use it only as a signal to request protocol correction.
- Tool evidence remains hidden from the GUI and persists in the assistant message `tools` metadata.
- Current user message timestamps remain the source for resolving relative dates.
- A failed Tool call does not satisfy an evidence requirement.
- After bounded recovery attempts, return an explicit unverified/failure response instead of model-generated factual claims.

---

## Root Cause Confirmed From Conversation `c0641ee4-64e2-4434-91ff-59614341abc9`

1. The Shanghai weather reply at `2026-07-24T11:53:55+08:00` has no `tools` metadata and no matching `agent.log` entry. The model invented weather details.
2. The A-share reply at `2026-07-24T11:55:00+08:00` also has no Tool evidence. The model invented index values and market breadth.
3. The final reply emitted two strings in the unsupported form `[调用 search] {...}`. `extract_tools()` only recognizes `<tool>`, `<tool_code>`, and legacy `<action>`, so InnerLoop treated the pseudo calls as ordinary final text.
4. `_PROGRESS_TOOL_RULES` matches only three exact phrases. It does not match `马上帮你查`, and phrase matching cannot prevent a model from directly fabricating a polished factual answer.
5. `InnerLoop.stream()` currently exits on any no-Tool response unless one of the narrow special states is active.

---

### Task 1: Add deterministic Tool requirements and evidence tracking

**Files:**
- Create: `src/tool_requirements.py`
- Create: `tests/test_tool_requirements.py`

**Interfaces:**
- Produces: `ToolRequirement(key, tool_name, query_terms, reason)`.
- Produces: `ToolEvidence(tool_name, arguments, is_error)`.
- Produces: `ToolRequirementResolver.resolve(user_input, recent_messages) -> list[ToolRequirement]`.
- Produces: `RequirementTracker(requirements)`, `.observe(evidence)`, `.missing()`, `.is_complete`, and `.has_exhausted(max_attempts)`.
- Consumes later: `Agent.stream_chat()` resolves requirements; `InnerLoop.stream()` owns the tracker for one turn.

- [ ] **Step 1: Write resolver tests for the reproduced external-data requests**

```python
class ToolRequirementResolverTest(unittest.TestCase):
    def test_weather_requires_search(self):
        requirements = ToolRequirementResolver().resolve(
            "今天上海天气如何",
            recent_messages=[],
        )
        self.assertEqual([item.key for item in requirements], ["weather"])
        self.assertEqual(requirements[0].tool_name, "search")

    def test_weather_and_stock_require_independent_search_evidence(self):
        requirements = ToolRequirementResolver().resolve(
            "查一下真实的天气和A股数据",
            recent_messages=[],
        )
        self.assertEqual(
            [item.key for item in requirements],
            ["weather", "stock_market"],
        )

    def test_general_stock_explanation_does_not_force_realtime_search(self):
        requirements = ToolRequirementResolver().resolve(
            "解释一下A股是什么",
            recent_messages=[],
        )
        self.assertEqual(requirements, [])
```

- [ ] **Step 2: Run the resolver tests and verify RED**

Run: `PYTHONPATH=tests python3 -m unittest test_tool_requirements`

Expected: FAIL because `tool_requirements` does not exist.

- [ ] **Step 3: Implement requirement and evidence types**

```python
from dataclasses import dataclass
from typing import Mapping, Sequence


@dataclass(frozen=True)
class ToolRequirement:
    key: str
    tool_name: str
    query_terms: tuple[str, ...]
    reason: str

    def targets(self, evidence: "ToolEvidence") -> bool:
        if evidence.tool_name != self.tool_name:
            return False
        query = str(evidence.arguments.get("query", "")).lower()
        return not self.query_terms or any(term.lower() in query for term in self.query_terms)

    def matches(self, evidence: "ToolEvidence") -> bool:
        return not evidence.is_error and self.targets(evidence)


@dataclass(frozen=True)
class ToolEvidence:
    tool_name: str
    arguments: Mapping[str, object]
    is_error: bool


class RequirementTracker:
    def __init__(self, requirements: Sequence[ToolRequirement]):
        self._requirements = list(requirements)
        self._satisfied: set[str] = set()
        self._attempts: dict[str, int] = {}

    def observe(self, evidence: ToolEvidence) -> None:
        for requirement in self._requirements:
            if requirement.targets(evidence):
                self._attempts[requirement.key] = self._attempts.get(requirement.key, 0) + 1
            if requirement.matches(evidence):
                self._satisfied.add(requirement.key)

    def missing(self) -> list[ToolRequirement]:
        return [item for item in self._requirements if item.key not in self._satisfied]

    @property
    def is_complete(self) -> bool:
        return not self.missing()

    def has_exhausted(self, max_attempts: int) -> bool:
        return any(
            self._attempts.get(item.key, 0) >= max_attempts
            for item in self.missing()
        )
```

- [ ] **Step 4: Implement high-confidence request classification**

Use explicit domain rules rather than a generic “contains 今天” rule:

```python
_RULES = (
    ToolRequirement(
        key="weather",
        tool_name="search",
        query_terms=("天气", "气温", "降雨"),
        reason="天气属于外部动态信息，必须搜索确认",
    ),
    ToolRequirement(
        key="stock_market",
        tool_name="search",
        query_terms=("a股", "上证", "深证", "创业板", "股市"),
        reason="证券市场数据必须搜索确认",
    ),
    ToolRequirement(
        key="local_execution",
        tool_name="shell_exec",
        query_terms=(),
        reason="本地命令和进程操作必须由 shell_exec 实际执行",
    ),
)


class ToolRequirementResolver:
    def resolve(self, user_input, recent_messages):
        text = str(user_input or "").lower()
        requirements = []
        asks_for_lookup = any(word in text for word in ("查", "真实", "今天", "今日", "实时", "最新", "如何"))
        if asks_for_lookup and any(word in text for word in ("天气", "气温", "降雨")):
            requirements.append(_RULES[0])
        if asks_for_lookup and any(word in text for word in ("a股", "上证", "深证", "创业板", "股市")):
            requirements.append(_RULES[1])
        execution_verb = any(word in text for word in ("执行", "运行", "启动", "关闭", "终止", "停止"))
        execution_target = any(word in text for word in ("命令", "进程", "服务", "脚本", "服务器"))
        informational = any(word in text for word in ("如何", "怎么", "为什么", "是什么"))
        if execution_verb and execution_target and not informational:
            requirements.append(_RULES[2])
        return requirements
```

Keep the initial rule set deliberately narrow. Add news, prices, exchange rates, sports scores, and additional local-machine intents only with dedicated tests in later changes.

- [ ] **Step 5: Test evidence matching and independent completion**

```python
def test_two_topics_require_two_matching_successful_calls(self):
    tracker = RequirementTracker(ToolRequirementResolver().resolve(
        "查一下真实的天气和A股数据", []
    ))
    tracker.observe(ToolEvidence("search", {"query": "上海天气 2026年7月24日"}, False))
    self.assertEqual([item.key for item in tracker.missing()], ["stock_market"])

    tracker.observe(ToolEvidence("search", {"query": "A股 2026年7月24日"}, False))
    self.assertTrue(tracker.is_complete)


def test_failed_search_does_not_satisfy_requirement(self):
    tracker = RequirementTracker(ToolRequirementResolver().resolve("今天上海天气如何", []))
    tracker.observe(ToolEvidence("search", {"query": "上海天气"}, True))
    self.assertFalse(tracker.is_complete)
```

- [ ] **Step 6: Run tests and commit Task 1**

Run: `PYTHONPATH=tests python3 -m unittest test_tool_requirements`

Expected: all requirement tests PASS.

```bash
git add src/tool_requirements.py tests/test_tool_requirements.py
git commit -m "Add deterministic tool evidence requirements"
```

---

### Task 2: Enforce requirements throughout InnerLoop

**Files:**
- Modify: `src/agent.py:735-925`
- Modify: `tests/test_agent_behavior.py:347-500`

**Interfaces:**
- Consumes: `ToolRequirement`, `ToolEvidence`, `ToolRequirementResolver`, and `RequirementTracker` from Task 1.
- Changes: `InnerLoop.stream(..., requirements: Optional[list[ToolRequirement]] = None)`.
- Changes: `Agent.stream_chat()` resolves requirements before entering InnerLoop.
- Produces: `_build_requirement_feedback(missing) -> str`.

- [ ] **Step 1: Write a failing regression test for direct weather fabrication**

```python
def test_realtime_weather_claim_cannot_finish_without_search_evidence(self):
    provider = FakeProvider([
        ["今天上海多云，29°C到35°C。"],
        ['<tool name="search">{"query":"上海天气 2026年7月24日"}</tool>'],
        ["搜索结果显示上海今天多云，最高35°C。"],
    ])
    agent = Agent(provider)
    agent._executor.search_func = lambda query, max_results=5: "上海天气：多云，29°C到35°C"

    displayed = "".join(agent.stream_chat(
        "今天上海天气如何",
        user_timestamp="2026-07-24T11:53:51+08:00",
    ))
    final = agent.commit("今天上海天气如何", displayed)

    self.assertEqual(provider.calls, 3)
    self.assertEqual([item["name"] for item in agent.get_last_tool_records()], ["search"])
    self.assertEqual(final, "搜索结果显示上海今天多云，最高35°C。")
```

- [ ] **Step 2: Run the single test and verify RED**

Run: `PYTHONPATH=tests python3 -m unittest test_agent_behavior.AgentBehaviorTest.test_realtime_weather_claim_cannot_finish_without_search_evidence`

Expected: FAIL because the first fabricated text currently exits InnerLoop.

- [ ] **Step 3: Resolve requirements before the model call**

In `Agent.__init__`:

```python
self._requirement_resolver = ToolRequirementResolver()
```

In `Agent.stream_chat()`:

```python
requirements = self._requirement_resolver.resolve(user_input, self._history)
final_reply, step_logs = yield from self._inner_loop.stream(
    messages,
    on_step_event=on_step_event,
    required_skill=required_skill,
    requirements=requirements,
)
```

- [ ] **Step 4: Gate visible output and no-Tool completion while requirements are missing**

At the start of `InnerLoop.stream()`:

```python
tracker = RequirementTracker(requirements or [])
requirement_retries = 0
```

For each model step:

```python
defer_visible_output = awaiting_skill_execution or not tracker.is_complete
```

Before the existing plain-text exit:

```python
if not tools and not tracker.is_complete:
    if requirement_retries < MAX_REQUIREMENT_RETRIES and step < self.max_steps:
        requirement_retries += 1
        context_messages.extend([
            {"role": "assistant", "content": reply_without_tools or "(empty response)"},
            {"role": "user", "content": self._build_requirement_feedback(tracker.missing())},
        ])
        continue
    return VERIFICATION_REQUIRED_FALLBACK, step_logs
```

Use constants:

```python
MAX_REQUIREMENT_RETRIES = 3
VERIFICATION_REQUIRED_FALLBACK = (
    "未能取得完成本次请求所需的 Tool 核验结果，因此不能确认相关信息。"
)
```

- [ ] **Step 5: Observe successful Tool evidence without changing persisted Tool metadata**

After each `ToolExecutor.execute()` call, parse the body only for ephemeral requirement matching:

```python
def _parse_tool_arguments(body: str) -> dict:
    try:
        parsed = json.loads(body)
    except (TypeError, json.JSONDecodeError):
        return {"raw": body}
    return parsed if isinstance(parsed, dict) else {"raw": body}


tracker.observe(ToolEvidence(
    tool_name=name,
    arguments=_parse_tool_arguments(tool["body"]),
    is_error=result.is_error,
))

if tracker.has_exhausted(MAX_REQUIREMENT_RETRIES):
    return VERIFICATION_REQUIRED_FALLBACK, step_logs
```

Do not add arguments to conversation JSON in this change. Existing `tools` records remain `{name, output, is_error}`.

- [ ] **Step 6: Add missing-evidence feedback with exact Tool protocol**

```python
@staticmethod
def _build_requirement_feedback(missing):
    lines = [
        "上一轮没有完成必要的信息核验，不能作为最终答案。",
        "请使用下面的正式 Tool 格式执行缺失的核验；不要输出 [调用 Tool] 文字：",
    ]
    for item in missing:
        lines.append(f"- `{item.tool_name}`: {item.reason}")
    examples = {
        "search": '<tool name="search">\n{"query":"明确的搜索关键词"}\n</tool>',
        "shell_exec": '<tool name="shell_exec">\n{"cmd":"明确的命令", "background":false}\n</tool>',
    }
    for tool_name in dict.fromkeys(item.tool_name for item in missing):
        lines.append(examples[tool_name])
    return "\n".join(lines)
```

- [ ] **Step 7: Run focused and full Agent tests**

Run:

```bash
PYTHONPATH=tests python3 -m unittest test_agent_behavior.AgentBehaviorTest.test_realtime_weather_claim_cannot_finish_without_search_evidence
PYTHONPATH=tests python3 -m unittest test_agent_behavior
```

Expected: both commands PASS.

- [ ] **Step 8: Commit Task 2**

```bash
git add src/agent.py tests/test_agent_behavior.py
git commit -m "Enforce tool evidence before realtime answers"
```

---

### Task 3: Recover malformed pseudo Tool calls and require all requested topics

**Files:**
- Modify: `src/agent.py:75-255`
- Modify: `src/agent.py:735-925`
- Modify: `tests/test_agent_behavior.py:160-500`

**Interfaces:**
- Produces: `detect_pseudo_tool_calls(text) -> list[str]` for diagnostics only.
- Consumes: `RequirementTracker.missing()` from Task 1.
- Does not change: `extract_tools()` remains the only execution boundary.

- [ ] **Step 1: Write the exact combined-request regression test**

```python
def test_pseudo_search_calls_are_corrected_and_both_queries_execute(self):
    provider = FakeProvider([
        [
            "好的，马上帮你查。\n"
            '[调用 search] {"query":"上海天气 2026年7月24日"}\n'
            '[调用 search] {"query":"A股 2026年7月24日"}'
        ],
        [
            '<tool name="search">{"query":"上海天气 2026年7月24日"}</tool>'
            '<tool name="search">{"query":"A股 2026年7月24日"}</tool>'
        ],
        ["已核验：上海天气……；A股表现……"],
    ])
    agent = Agent(provider)
    queries = []
    agent._executor.search_func = lambda query, max_results=5: queries.append(query) or f"结果：{query}"

    displayed = "".join(agent.stream_chat("查一下真实的天气和A股数据"))
    final = agent.commit("查一下真实的天气和A股数据", displayed)

    self.assertEqual(len(queries), 2)
    self.assertTrue(any("天气" in query for query in queries))
    self.assertTrue(any("A股" in query for query in queries))
    self.assertNotIn("[调用 search]", displayed)
    self.assertEqual(final, "已核验：上海天气……；A股表现……")
```

- [ ] **Step 2: Run the test and verify RED**

Run: `PYTHONPATH=tests python3 -m unittest test_agent_behavior.AgentBehaviorTest.test_pseudo_search_calls_are_corrected_and_both_queries_execute`

Expected: FAIL because pseudo calls currently become visible final text.

- [ ] **Step 3: Add pseudo-call detection without execution compatibility**

```python
_PSEUDO_TOOL_CALL_RE = re.compile(r"\[调用\s+(?P<name>[A-Za-z_]\w*)\]\s*(?P<body>\{[^\n]*\})")


def detect_pseudo_tool_calls(text: str) -> list[str]:
    return [match.group("name") for match in _PSEUDO_TOOL_CALL_RE.finditer(text or "")]
```

Do not add `_PSEUDO_TOOL_CALL_RE` to `extract_tools()`. Treating arbitrary display text as executable Tool input would weaken the execution boundary.

- [ ] **Step 4: Feed a targeted protocol correction into InnerLoop**

When `tools` is empty and pseudo calls are detected:

```python
pseudo_names = detect_pseudo_tool_calls(raw_reply)
if pseudo_names and not tracker.is_complete:
    step_logs.append(
        f"[Step {step}] 检测到未执行的伪 Tool 调用: {', '.join(pseudo_names)}"
    )
    context_messages.extend([
        {"role": "assistant", "content": reply_without_tools or "(pseudo tool call)"},
        {"role": "user", "content": self._build_requirement_feedback(tracker.missing())},
    ])
    continue
```

The preflight requirement causes `defer_visible_output=True`, so the malformed calls never appear in the GUI bubble or committed conversation.

- [ ] **Step 5: Verify one matching search does not satisfy two domains**

```python
def test_weather_search_alone_does_not_satisfy_stock_requirement(self):
    provider = FakeProvider([
        ['<tool name="search">{"query":"上海天气 2026年7月24日"}</tool>'],
        ["上海多云，A股上涨。"],
        ['<tool name="search">{"query":"A股 2026年7月24日"}</tool>'],
        ["已核验：上海多云；A股收盘数据如下……"],
    ])
    agent = Agent(provider)
    queries = []
    agent._executor.search_func = lambda query, max_results=5: queries.append(query) or query

    displayed = "".join(agent.stream_chat("查一下真实的天气和A股数据"))
    final = agent.commit("查一下真实的天气和A股数据", displayed)

    self.assertEqual(len(queries), 2)
    self.assertEqual(final, "已核验：上海多云；A股收盘数据如下……")
    self.assertNotIn("上海多云，A股上涨。", final)
```

Run: `PYTHONPATH=tests python3 -m unittest test_agent_behavior`

Expected: all Agent behavior tests PASS.

- [ ] **Step 6: Commit Task 3**

```bash
git add src/agent.py tests/test_agent_behavior.py
git commit -m "Recover malformed tool calls within inner loop"
```

---

### Task 4: Add false-positive and failure-path coverage

**Files:**
- Modify: `tests/test_tool_requirements.py`
- Modify: `tests/test_agent_behavior.py`
- Modify: `src/agent.py:92-96,780-875`

**Interfaces:**
- Replaces the standalone assistant-text `_PROGRESS_TOOL_RULES` forcing behavior with requirement-aware progress handling.
- Verifies the contracts introduced by Tasks 1-3; produces no new public interface.

- [ ] **Step 1: Add false-positive tests**

```python
def test_static_explanation_does_not_require_search():
    self.assertEqual(
        ToolRequirementResolver().resolve("A股是什么", []),
        [],
    )

def test_date_only_question_uses_message_timestamp_without_search():
    agent = Agent(FakeProvider([["今天是2026年7月24日。"]]))
    displayed = "".join(agent.stream_chat(
        "今天是几号",
        user_timestamp="2026-07-24T12:00:00+08:00",
    ))
    self.assertEqual(displayed, "今天是2026年7月24日。")

def test_quoted_progress_phrase_does_not_force_tool_for_writing_request():
    agent = Agent(FakeProvider([["文案：正在查询，请稍候。"]]))
    displayed = "".join(agent.stream_chat("写一句包含‘正在查询’的提示文案"))
    self.assertEqual(displayed, "文案：正在查询，请稍候。")
```

- [ ] **Step 2: Make progress-phrase handling requirement-aware**

The current `_PROGRESS_TOOL_RULES` can force a Tool merely because generated prose contains `正在查询`. Remove its ability to create a Tool obligation by itself. A process-only response is rejected only when the turn started with requirements or still has missing requirements:

```python
had_requirements = bool(requirements)
progress_tool = self._detect_progress_tool(reply_without_tools)
if progress_tool and had_requirements:
    if tracker.is_complete:
        context_messages.extend([
            {"role": "assistant", "content": reply_without_tools},
            {
                "role": "user",
                "content": "必要 Tool 已执行，请根据已有结果直接给出完整最终答案。",
            },
        ])
        continue
```

Execution requests such as `执行命令` are protected by the `local_execution` requirement from Task 1, not by matching arbitrary assistant prose.

- [ ] **Step 3: Add failed-search exhaustion coverage**

```python
def test_failed_searches_cannot_end_with_invented_weather(self):
    provider = FakeProvider([
        ['<tool name="search">{"query":"上海天气 2026年7月24日"}</tool>'],
        ['<tool name="search">{"query":"上海实时天气"}</tool>'],
        ['<tool name="search">{"query":"上海今日气温"}</tool>'],
    ])
    agent = Agent(provider)
    agent._executor.search_func = lambda query, max_results=5: "未解析到百度搜索结果。"

    displayed = "".join(agent.stream_chat("今天上海天气如何"))
    final = agent.commit("今天上海天气如何", displayed)

    self.assertEqual(final, VERIFICATION_REQUIRED_FALLBACK)
    self.assertNotIn("35°C", final)
    self.assertTrue(all(record["is_error"] for record in agent.get_last_tool_records()))
```

- [ ] **Step 4: Add legacy and ordinary-text compatibility checks**

Keep the existing `test_extract_tools_accepts_new_and_legacy_tags` and `test_tool_code_shell_exec_format_is_executed_as_tool` tests. Add this boundary test:

```python
def test_ordinary_bracketed_call_wording_is_not_executable(self):
    agent = Agent(FakeProvider([["文档示例：[调用说明] 这里只是文字。"]]))
    displayed = "".join(agent.stream_chat("润色这段工具文档"))
    final = agent.commit("润色这段工具文档", displayed)

    self.assertEqual(final, "文档示例：[调用说明] 这里只是文字。")
    self.assertEqual(agent.get_last_tool_records(), [])
```

- [ ] **Step 5: Run the complete test suite**

Run: `PYTHONPATH=tests python3 -m unittest discover -s tests -p 'test_*.py'`

Expected: all tests PASS with no new errors or failures.

- [ ] **Step 6: Commit Task 4**

```bash
git add src/agent.py tests/test_agent_behavior.py tests/test_tool_requirements.py
git commit -m "Test tool evidence gate failure paths"
```

---

### Task 5: Verify the reproduced conversation behavior end to end

**Files:**
- Test: `tests/test_agent_behavior.py`

**Interfaces:**
- Exercises the public `Agent.stream_chat()` and `Agent.commit()` flow used by the GUI.

- [ ] **Step 1: Run the exact three-turn reproduction test**

The test must cover:

1. `今天上海天气如何` cannot commit a weather answer without a successful weather search.
2. `今天A股表现如何` cannot commit market numbers without a successful A-share search.
3. `查一下真实的天气和A股数据` executes two real search calls even when the first model response uses `[调用 search]` pseudo syntax.

Run:

```bash
PYTHONPATH=tests python3 -m unittest \
  test_agent_behavior.AgentBehaviorTest.test_realtime_weather_claim_cannot_finish_without_search_evidence \
  test_agent_behavior.AgentBehaviorTest.test_realtime_stock_claim_cannot_finish_without_search_evidence \
  test_agent_behavior.AgentBehaviorTest.test_pseudo_search_calls_are_corrected_and_both_queries_execute
```

Expected: three tests PASS; committed assistant messages contain `tools` metadata and no pseudo-call text.

- [ ] **Step 2: Run syntax, diff, and full-suite verification**

```bash
python3 -m py_compile src/agent.py src/tool_requirements.py
git diff --check
PYTHONPATH=tests python3 -m unittest discover -s tests -p 'test_*.py'
```

Expected: all commands exit 0.

- [ ] **Step 3: Manually verify through the GUI**

Restart the GUI, create a new conversation, and submit:

```text
今天上海天气如何，同时看下今天A股表现
```

Acceptance criteria:

- The assistant bubble shows dynamic InnerLoop progress instead of fabricated numbers.
- The final answer is emitted only after two successful `search` records exist.
- Conversation JSON contains two `tools` entries, one with a weather query and one with an A-share query.
- `logs/agent.log` contains both `Tool executed: search` entries.
- No `[调用 search]` text appears in the final bubble or saved assistant content.

- [ ] **Step 4: Stop and write a follow-up defect plan if manual verification fails**

Do not patch production code ad hoc during verification. Capture the failing conversation JSON, matching `agent.log` lines, and the unmet acceptance criterion in a separate defect plan before making further changes.
