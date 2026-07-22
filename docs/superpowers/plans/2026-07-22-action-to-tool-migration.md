# Action-to-Tool Migration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Rename Way Agent's model operation concept from Action to Tool throughout the active runtime while preserving read compatibility for legacy model tags and conversation records.

**Architecture:** New model output uses `<tool>` tags and is normalized into tool call records consumed by `ToolExecutor`. Legacy `<action>` tags and `actions` metadata are accepted only at parser/history input boundaries; all runtime state, new persistence, prompts, logs, GUI messages, comments, and documentation use Tool terminology.

**Tech Stack:** Python 3.11, PyQt6, `unittest`, JSON conversation files, Markdown prompts and skills.

## Global Constraints

- New model calls use `<tool name="tool_name">...</tool>`.
- New assistant conversation metadata uses `tools`, never `actions`.
- Legacy `<action>` and `actions` inputs remain readable without bulk rewriting existing files.
- Comments, docstrings, logs, GUI text, prompts, skills, and documentation use Tool terminology except explicit legacy-compatibility explanations.
- Existing tool behavior and the XML-like protocol architecture remain unchanged.

---

### Task 1: Tool Protocol Parser And Executor

**Files:**
- Modify: `src/agent.py`
- Test: `tests/test_agent_behavior.py`

**Interfaces:**
- Produces: `extract_tools(text: str) -> List[Dict[str, str]]`
- Produces: `ToolResult(tool_name: str, output: str, is_error: bool = False)`
- Produces: `ToolExecutor.execute(name: str, body: str) -> ToolResult`
- Compatibility input: `<action name="...">...</action>` is parsed but never advertised.

- [ ] **Step 1: Write failing parser, prompt, log, and stream-filter tests**

Update imports and fixtures to assert the new API and protocol:

```python
from agent import ToolExecutor, Agent, AgentGenerationError, extract_tools

def test_extract_tools_accepts_new_and_legacy_tags(self):
    calls = extract_tools(
        '<tool name="search">{"query":"new"}</tool>'
        '<action name="search">{"query":"legacy"}</action>'
    )
    self.assertEqual([call["name"] for call in calls], ["search", "search"])

def test_system_prompt_advertises_only_tool_protocol(self):
    prompt = Agent(FakeProvider([["ok"]]))._build_system_prompt()
    self.assertIn("# Tool 使用说明", prompt)
    self.assertIn('<tool name="tool_name">', prompt)
    self.assertNotIn("# Action 使用说明", prompt)
    self.assertNotIn('<action name="action_name">', prompt)
```

Change execution fixtures from `<action>` to `<tool>`, and assert GUI chunks hide `<tool>` content. Change log assertions to `[Tool:search status=OK]` and `Tool executed: search`.

- [ ] **Step 2: Run focused tests and verify RED**

Run:

```bash
python3 -m unittest discover -s tests -p 'test_agent_behavior.py' -v
```

Expected: failures because `ToolExecutor`, `extract_tools`, `<tool>` filtering, and Tool prompt/log text do not exist yet.

- [ ] **Step 3: Implement the Tool protocol and executor names**

In `src/agent.py`, add a new `_TOOL_RE`, retain `_LEGACY_ACTION_RE` only for compatibility, and normalize both in `extract_tools`:

```python
_TOOL_RE = re.compile(
    r"<tool\s+name=['\"](?P<name>\w+)['\"]>\s*(?P<body>.*?)\s*</tool>",
    re.DOTALL | re.IGNORECASE,
)
_LEGACY_ACTION_RE = re.compile(
    r"<action\s+name=['\"](?P<name>\w+)['\"]>\s*(?P<body>.*?)\s*</action>",
    re.DOTALL | re.IGNORECASE,
)

def extract_tools(text: str) -> List[Dict[str, str]]:
    calls = [
        {"name": name, "body": body}
        for pattern in (_TOOL_RE, _LEGACY_ACTION_RE)
        for name, body in pattern.findall(text)
    ]
    # Preserve existing <tool_code> compatibility parsing here.
    return calls
```

Update `StreamDisplayFilter` to hide `<tool>`, legacy `<action>`, `<tool_code>`, and `<think>` blocks. Rename `ActionResult`/`ActionExecutor` and all active locals, constants, comments, docstrings, context markers, errors, prompts, and log messages to Tool terminology. The catalog must emit:

```text
# Tool 使用说明
<tool name="tool_name">
{ "param": "value" }
</tool>
```

- [ ] **Step 4: Run focused tests and verify GREEN**

Run the same focused test command. Expected: all `test_agent_behavior.py` tests pass.

- [ ] **Step 5: Commit the protocol and executor migration**

```bash
git add src/agent.py tests/test_agent_behavior.py
git commit -m "refactor: rename action runtime to tool"
```

---

### Task 2: InnerLoop, OuterLoop, And History Normalization

**Files:**
- Modify: `src/agent.py`
- Test: `tests/test_agent_behavior.py`

**Interfaces:**
- Produces: `InnerLoop.get_last_tool_records() -> List[Dict[str, object]]`
- Produces: `Agent.get_last_tool_records() -> List[Dict[str, object]]`
- Produces: assistant history records with optional `tools` metadata.
- Consumes legacy assistant records from either `tools` or `actions`, with `tools` taking precedence.

- [ ] **Step 1: Write failing runtime and legacy-history tests**

```python
def test_new_assistant_history_uses_tools_metadata(self):
    agent = Agent(FakeProvider([
        ['<tool name="search">{"query":"上海天气"}</tool>'],
        ["上海今天晴。"],
    ]))
    displayed = "".join(agent.stream_chat("上海天气"))
    agent.commit("上海天气", displayed)
    assistant = agent.get_history()[-1]
    self.assertIn("tools", assistant)
    self.assertNotIn("actions", assistant)

def test_legacy_actions_are_normalized_to_tools_when_history_loads(self):
    agent = Agent(FakeProvider([["ok"]]))
    agent.set_history([{
        "role": "assistant",
        "content": "历史回复",
        "actions": [{"name": "search", "output": "legacy", "is_error": False}],
    }])
    history = agent.get_history()
    self.assertEqual(history[0]["tools"][0]["output"], "legacy")
    self.assertNotIn("actions", history[0])
```

Also assert historical context markers and progress callbacks contain `Tool`, and no active result feedback contains `Action`.

- [ ] **Step 2: Run focused tests and verify RED**

Run:

```bash
python3 -m unittest discover -s tests -p 'test_agent_behavior.py' -v
```

Expected: failures because runtime state and persisted Agent history still use action record names.

- [ ] **Step 3: Rename active loop state and normalize legacy records**

Rename `_last_action_records`, `_pending_action_records`, `_build_action_feedback`, `_normalize_action_records`, and `_format_assistant_context` parameters to Tool equivalents. Load history with an explicit boundary fallback:

```python
raw_tools = message.get("tools")
if raw_tools is None:
    raw_tools = message.get("actions")  # Legacy conversation compatibility.
tools = self._normalize_tool_records(raw_tools)
if message["role"] == "assistant" and tools:
    history_message["tools"] = tools
```

Use `(tool step)` as the internal placeholder, store new assistant metadata under `tools`, and expose `get_last_tool_records`. Rename all user-visible InnerLoop events, feedback instructions, step logs, comments, and docstrings to Tool.

- [ ] **Step 4: Run focused tests and verify GREEN**

Run the same focused test command. Expected: all Agent behavior tests pass, including legacy record loading.

- [ ] **Step 5: Commit loop and history migration**

```bash
git add src/agent.py tests/test_agent_behavior.py
git commit -m "refactor: migrate agent history to tools"
```

---

### Task 3: Conversation Persistence And GUI Integration

**Files:**
- Modify: `src/chat_manager.py`
- Modify: `src/gui_main.py`
- Test: `tests/test_chat_manager.py`
- Test: `tests/test_gui_layout.py`

**Interfaces:**
- Produces: `ChatManager.add_message(..., tools: Optional[List[dict]] = None, ...)`
- Consumes: `Agent.get_last_tool_records()` from Task 2.

- [ ] **Step 1: Write failing persistence and GUI tests**

```python
def test_saves_assistant_tool_records_as_hidden_metadata(self):
    tools = [{"name": "search", "output": "搜索结果", "is_error": False}]
    manager.add_message("assistant", "最终回复", model="fake", tools=tools)
    message = manager.get_messages()[-1]
    self.assertEqual(message["tools"], tools)
    self.assertNotIn("actions", message)
```

In GUI tests, patch `get_last_tool_records`, assert `add_message(..., tools=tools)`, and change dynamic bubble expectations to `正在执行 Tool: search`.

- [ ] **Step 2: Run GUI and persistence tests and verify RED**

Run:

```bash
python3 -m unittest discover -s tests -p 'test_chat_manager.py' -v
python3 -m unittest discover -s tests -p 'test_gui_layout.py' -v
```

Expected: failures because `ChatManager` and `ChatWindow` still expose `actions`.

- [ ] **Step 3: Implement Tool persistence and GUI calls**

Change `ChatManager.add_message` to accept and store `tools`:

```python
if role == "assistant" and tools:
    entry["tools"] = [dict(tool) for tool in tools]
```

Change `_on_finished` in `src/gui_main.py` to call:

```python
self.chat_manager.add_message(
    "assistant",
    final_reply,
    model=self.agent.provider_name,
    tools=self.agent.get_last_tool_records(),
    timestamp=assistant_timestamp,
)
```

Keep GUI bubbles rendering only `content`; tool metadata remains hidden.

- [ ] **Step 4: Run GUI and persistence tests and verify GREEN**

Run both commands from Step 2. Expected: all tests pass.

- [ ] **Step 5: Commit persistence and GUI migration**

```bash
git add src/chat_manager.py src/gui_main.py tests/test_chat_manager.py tests/test_gui_layout.py
git commit -m "refactor: persist and display tool activity"
```

---

### Task 4: Skills, Documentation, Comments, And Final Verification

**Files:**
- Modify: `src/skill_registry.py`
- Modify: `src/skills/file_server.md`
- Modify: `src/shell_exec_tool.py`
- Modify: `README.md`
- Test: `tests/test_skill_registry.py`
- Review: all tracked source and test files.

**Interfaces:**
- Consumes: the `<tool>` model protocol and Tool catalog from Task 1.
- Produces: project text containing Action terminology only in explicit legacy-compatibility code/tests/design documentation.

- [ ] **Step 1: Write failing Skill terminology assertions**

Update Skill registry tests to assert:

```python
catalog = registry.catalog_prompt()
self.assertIn("调用具体 Tool", catalog)
self.assertNotIn("具体 Action", catalog)
details = registry.load_details("file_server")
self.assertIn("Tool 执行成功后", details)
self.assertNotIn("Action 执行成功后", details)
```

- [ ] **Step 2: Run Skill tests and verify RED**

Run:

```bash
python3 -m unittest discover -s tests -p 'test_skill_registry.py' -v
```

Expected: failures on the old Skill and Action wording.

- [ ] **Step 3: Update remaining comments and documentation**

Change `src/skill_registry.py`, `src/skills/file_server.md`, `src/shell_exec_tool.py`, and `README.md` to Tool terminology. Scan active runtime and tests:

```bash
rg -n '\bAction\b|\baction\b|actions|ActionExecutor|ActionResult|action_' src tests README.md
```

Every remaining match must be one of:

- `_LEGACY_ACTION_RE` or a nearby legacy-compatibility comment.
- A test fixture/assertion proving old `<action>` or `actions` input compatibility.
- Historical design documentation describing the migration.

- [ ] **Step 4: Run full verification**

Run:

```bash
python3 -m py_compile src/agent.py src/chat_manager.py src/gui_main.py src/skill_registry.py src/shell_exec_tool.py
python3 -m unittest discover -s tests -v
git diff --check
```

Expected: compilation succeeds, all tests pass, and `git diff --check` prints nothing.

- [ ] **Step 5: Commit final terminology cleanup**

```bash
git add src/skill_registry.py src/skills/file_server.md src/shell_exec_tool.py README.md tests/test_skill_registry.py
git commit -m "docs: align agent terminology with tools"
```
