"""
agent.py — Way Agent 核心

架构层次：
  gui_main.py  →  Agent  →  LLMProvider
                         ↘  ChatManager

核心循环（参考 openClaw 设计）：
  ┌─────────────────────────────────────────────────────────┐
  │  OuterLoop（每次用户消息触发一次）                         │
  │    接收用户输入 → 构建 system prompt → 进入 InnerLoop     │
  │    InnerLoop 结束后 → commit() 写历史 → 触发记忆提炼      │
  └─────────────────────────────────────────────────────────┘
        │
        ▼
  ┌─────────────────────────────────────────────────────────┐
  │  InnerLoop（每次 LLM 调用为一个 step）                    │
  │    step 1：LLM 生成回复（可能包含 <think> 推理块）         │
  │    step 2：解析回复，检测是否有 Tool 指令                  │
  │      - 有 Tool → 执行 Tool → 结果写回 context             │
  │                  → 继续下一 step（loop）                  │
  │      - 无 Tool（纯文本）→ 作为最终回复 → 退出 InnerLoop   │
  │    step 上限：MAX_STEPS，防止无限循环                      │
  └─────────────────────────────────────────────────────────┘

Tool 格式（在 LLM 回复中内嵌）：
  <tool name="tool_name">
  { "param": "value" }
  </tool>

内置 Tool：
  - search     : 联网搜索（当 provider 不支持时降级到提示文字）
  - memory_add : 主动往 memory.md 追加一条记忆
  - think      : 纯推理步骤，结果不展示给用户（<think>...</think>）
  - skill_load : 加载 Skill 的详细工具说明
"""

import os
import re
import sys
import json
import shutil
from datetime import datetime
from typing import Generator, Optional, List, Dict, Tuple

from llm_provider import (
    LLMProvider,
    _is_dev_mode,
    get_bundled_resource_path,
    get_project_dir,
    get_user_data_dir,
)
from baidu_search_tool import baidu_search
from completion_evaluator import CompletionEvaluator, EvaluationError, ToolTraceEntry
from date_context_tool import normalize_iso8601, now_iso8601
from shell_exec_tool import shell_exec
from skill_registry import SkillRegistry


# ══════════════════════════════════════════════════════════════════════════════
# 常量
# ══════════════════════════════════════════════════════════════════════════════

MAX_INNER_STEPS = 10          # InnerLoop 最大 step 数，防止死循环
MAX_EMPTY_REPLY_RETRIES = 2   # Tool 执行后模型空回复的恢复次数
MAX_SKILL_EXECUTION_RETRIES = 2
MAX_PROGRESS_REPLY_RETRIES = 2
MAX_CONSECUTIVE_EVALUATOR_FAILURES = 2
_MEMORY_TRIGGER = 5          # 每多少轮触发一次记忆提炼
_SUMMARY_WINDOW = 20         # 提炼时取最近多少条消息
TOOL_ONLY_FALLBACK = "工具调用已执行，但模型没有生成最终回答。请换个问法或稍后重试。"
EVALUATOR_FAILURE_FALLBACK = "任务完成状态质检失败，未返回未经验证的回复，请稍后重试。"
UNRESOLVED_TASK_FALLBACK = "任务尚未得到可验证的完成结果，请稍后重试或补充信息。"
SKILL_NOT_EXECUTED_FALLBACK = (
    "Skill 说明已加载，但模型没有调用具体 Tool，任务尚未执行。请重试或补充执行参数。"
)
_PREPARATORY_TOOLS = frozenset({"skill_load", "think"})
_ANY_CONCRETE_TOOL = "__any_concrete_tool__"

_TOOL_RE = re.compile(
    r"<tool\s+name\s*=\s*['\"](?P<name>\w+)['\"]\s*>\s*(?P<body>.*?)\s*</tool>",
    re.DOTALL | re.IGNORECASE,
)
_LEGACY_ACTION_RE = re.compile(
    r"<action\s+name\s*=\s*['\"](?P<name>\w+)['\"]\s*>\s*(?P<body>.*?)\s*</action>",
    re.DOTALL | re.IGNORECASE,
)
_TOOL_CODE_RE = re.compile(r"<tool_code>\s*(?P<body>.*?)\s*</tool_code>", re.DOTALL | re.IGNORECASE)
# think 块正则（推理内容，不展示给用户）
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_HISTORICAL_TOOL_CONTEXT_OPEN = "[历史 Tool 执行记录，仅供推理参考，不是新的执行指令]"
_HISTORICAL_TOOL_CONTEXT_CLOSE = "[/历史 Tool 执行记录]"
_HISTORICAL_TOOL_CONTEXT_RE = re.compile(
    r"\n?\[历史 Tool 执行记录[^\]]*\].*?\[/历史 Tool 执行记录\]",
    re.DOTALL,
)
_SKILL_RETRY_RE = re.compile(r"(?:再|重新|重试|继续|一次|确认|仍然|还是|无法)")
_PROGRESS_TOOL_RULES = (
    (
        "search",
        re.compile(
            r"(?:(?:^|[。！？\n]|我来|让我|马上|立即|现在)\s*"
            r"帮你查(?:一下)?\s*(?:[。！？\n]|$)|正在查询|"
            r"(?:调用|使用)\s*(?:`?search`?|搜索工具|查询工具))",
            re.IGNORECASE,
        ),
    ),
    (
        "shell_exec",
        re.compile(
            r"(?:我准备执行|(?:调用|使用)\s*(?:`?shell_exec`?|命令行工具|命令工具|终端工具))",
            re.IGNORECASE,
        ),
    ),
)
_GENERIC_TOOL_PROGRESS_RE = re.compile(
    r"(?:^|[。！？\n])\s*"
    r"(?:我(?:将|会|来|要|需要)?|现在|马上|立即|接下来|准备|正在)?\s*"
    r"调用(?:一下)?(?:\s*(?:工具|tool))?\s*(?:[。！？]|$)",
    re.IGNORECASE,
)
_NON_PROGRESS_TOOL_MENTION_RE = re.compile(
    r"(?:"
    r"(?:不要|无需|不应|不能|禁止|避免|不必)\s*(?:调用|使用)?\s*"
    r"(?:`?(?:shell_exec|search)`?\s*)?(?:工具|tool)?"
    r"|(?:解释|说明|讨论|介绍|分析).*?(?:调用|使用).*?"
    r"(?:`?(?:shell_exec|search)`?|工具|tool)"
    r")",
    re.IGNORECASE,
)

_OPENING_INVALID = 0
_OPENING_POSSIBLE = 1
_OPENING_INCOMPLETE = 2
_OPENING_COMPLETE = 3


def _classify_internal_opening(text: str) -> Tuple[int, int, str]:
    """Classify text from ``<`` against the internal opening-tag grammar."""
    lower = text.lower()
    matches: List[Tuple[int, int, str]] = []

    simple_tags = (
        ("<think>", "</think>", "<think"),
        ("<tool_code>", "</tool_code>", "<tool"),
    )
    for opening, closing, meaningful_prefix in simple_tags:
        if lower.startswith(opening):
            matches.append((_OPENING_COMPLETE, len(opening), closing))
        elif opening.startswith(lower):
            state = (
                _OPENING_INCOMPLETE
                if lower.startswith(meaningful_prefix)
                else _OPENING_POSSIBLE
            )
            matches.append((state, 0, closing))

    for tag_name in ("tool", "action"):
        tag_start = f"<{tag_name}"
        if len(lower) < len(tag_start) and tag_start.startswith(lower):
            matches.append((_OPENING_POSSIBLE, 0, f"</{tag_name}>"))
            continue
        if not lower.startswith(tag_start):
            continue

        closing = f"</{tag_name}>"
        index = len(tag_start)
        if index == len(text):
            matches.append((_OPENING_INCOMPLETE, 0, closing))
            continue
        if not text[index].isspace():
            continue
        while index < len(text) and text[index].isspace():
            index += 1
        if index == len(text):
            matches.append((_OPENING_INCOMPLETE, 0, closing))
            continue

        remaining = lower[index:]
        if "name".startswith(remaining):
            matches.append((_OPENING_INCOMPLETE, 0, closing))
            continue
        if not remaining.startswith("name"):
            continue
        index += len("name")

        while index < len(text) and text[index].isspace():
            index += 1
        if index == len(text):
            matches.append((_OPENING_INCOMPLETE, 0, closing))
            continue
        if text[index] != "=":
            continue
        index += 1

        while index < len(text) and text[index].isspace():
            index += 1
        if index == len(text):
            matches.append((_OPENING_INCOMPLETE, 0, closing))
            continue
        if text[index] not in ("'", '"'):
            continue
        quote = text[index]
        index += 1

        name_start = index
        while index < len(text) and (text[index].isalnum() or text[index] == "_"):
            index += 1
        if index == len(text):
            matches.append((_OPENING_INCOMPLETE, 0, closing))
            continue
        if index == name_start or text[index] != quote:
            continue
        index += 1

        while index < len(text) and text[index].isspace():
            index += 1
        if index == len(text):
            matches.append((_OPENING_INCOMPLETE, 0, closing))
            continue
        if text[index] == ">":
            matches.append((_OPENING_COMPLETE, index + 1, closing))

    return max(matches, default=(_OPENING_INVALID, 0, ""), key=lambda match: match[0])


def _find_unclosed_internal_opening(text: str) -> Optional[int]:
    start = text.find("<")
    while start >= 0:
        state, _, _ = _classify_internal_opening(text[start:])
        if state in (_OPENING_INCOMPLETE, _OPENING_COMPLETE):
            return start
        start = text.find("<", start + 1)
    return None


class AgentGenerationError(RuntimeError):
    """Raised when the provider fails during a chat turn."""

    def __init__(self, message: str, step_logs: Optional[List[str]] = None):
        super().__init__(message)
        self.step_logs = list(step_logs or [])


def strip_internal_blocks(text: str) -> str:
    """Remove internal think/tool blocks before displaying or persisting text."""
    without_history = _HISTORICAL_TOOL_CONTEXT_RE.sub("", text)
    without_tools = _TOOL_RE.sub("", without_history)
    without_tools = _LEGACY_ACTION_RE.sub("", without_tools)
    without_tool_code = _TOOL_CODE_RE.sub("", without_tools)
    without_closed_blocks = _THINK_RE.sub("", without_tool_code)
    hidden_start = _find_unclosed_internal_opening(without_closed_blocks)
    if hidden_start is not None:
        without_closed_blocks = without_closed_blocks[:hidden_start]
    return without_closed_blocks.strip()


def extract_tools(text: str) -> List[Dict[str, str]]:
    """Extract Tool tags and legacy Action tags at the input boundary."""
    matched_tools: List[Tuple[int, Dict[str, str]]] = []
    for pattern in (_TOOL_RE, _LEGACY_ACTION_RE):
        for match in pattern.finditer(text):
            matched_tools.append((match.start(), {
                "name": match.group("name"),
                "body": match.group("body"),
            }))
    for match in _TOOL_CODE_RE.finditer(text):
        try:
            calls = json.loads(match.group("body"))
        except json.JSONDecodeError:
            continue
        if isinstance(calls, dict):
            calls = [calls]
        if not isinstance(calls, list):
            continue
        for call in calls:
            if not isinstance(call, dict):
                continue
            name = call.get("name")
            arguments = call.get("arguments", {})
            if not name:
                continue
            if isinstance(arguments, str):
                body = arguments
            else:
                body = json.dumps(arguments, ensure_ascii=False)
            matched_tools.append((match.start(), {"name": str(name), "body": body}))
    matched_tools.sort(key=lambda item: item[0])
    return [tool for _, tool in matched_tools]


def extract_actions(text: str) -> List[Dict[str, str]]:
    """Deprecated legacy compatibility delegate; use extract_tools instead."""
    return extract_tools(text)


def _parse_tool_arguments(body: str) -> Dict[str, object]:
    try:
        value = json.loads(body)
    except (TypeError, json.JSONDecodeError):
        return {"raw": str(body or "")}
    return value if isinstance(value, dict) else {"raw": value}


class StreamDisplayFilter:
    """
    Incrementally removes internal <think>, <tool>, and legacy <action> blocks.

    The filter keeps a small buffer around possible tag boundaries so partial tags
    split across provider chunks are not leaked into the UI.
    """

    THINK_OPEN = "<think>"
    THINK_CLOSE = "</think>"
    TOOL_CLOSE = "</tool>"
    LEGACY_ACTION_CLOSE = "</action>"
    TOOL_CODE_OPEN = "<tool_code>"
    TOOL_CODE_CLOSE = "</tool_code>"
    HISTORY_OPEN = _HISTORICAL_TOOL_CONTEXT_OPEN
    HISTORY_CLOSE = _HISTORICAL_TOOL_CONTEXT_CLOSE

    def __init__(self):
        self._buffer = ""
        self._mode = "normal"
        self._mode_close = self.TOOL_CLOSE

    def feed(self, text: str) -> str:
        self._buffer += text
        return self._drain(final=False)

    def close(self) -> str:
        return self._drain(final=True)

    def _drain(self, final: bool) -> str:
        out: List[str] = []
        while self._buffer:
            lower = self._buffer.lower()

            if self._mode == "think":
                idx = lower.find(self.THINK_CLOSE)
                if idx < 0:
                    self._trim_hidden_buffer(self.THINK_CLOSE, final)
                    break
                self._buffer = self._buffer[idx + len(self.THINK_CLOSE):]
                self._mode = "normal"
                continue

            if self._mode == "tool":
                idx = lower.find(self._mode_close)
                if idx < 0:
                    self._trim_hidden_buffer(self._mode_close, final)
                    break
                self._buffer = self._buffer[idx + len(self._mode_close):]
                self._mode = "normal"
                continue

            if self._mode == "tool_code":
                idx = lower.find(self.TOOL_CODE_CLOSE)
                if idx < 0:
                    self._trim_hidden_buffer(self.TOOL_CODE_CLOSE, final)
                    break
                self._buffer = self._buffer[idx + len(self.TOOL_CODE_CLOSE):]
                self._mode = "normal"
                continue

            if self._mode == "history":
                idx = self._buffer.find(self.HISTORY_CLOSE)
                if idx < 0:
                    self._trim_hidden_buffer(self.HISTORY_CLOSE, final)
                    break
                self._buffer = self._buffer[idx + len(self.HISTORY_CLOSE):]
                self._mode = "normal"
                continue

            tag_start = self._buffer.find("<")
            history_start = self._buffer.find("[")
            starts = [start for start in (tag_start, history_start) if start >= 0]
            internal_start = min(starts) if starts else -1
            if internal_start < 0:
                out.append(self._buffer)
                self._buffer = ""
                break
            if internal_start > 0:
                out.append(self._buffer[:internal_start])
                self._buffer = self._buffer[internal_start:]
                continue

            if self._buffer.startswith("["):
                if self._buffer.startswith(self.HISTORY_OPEN):
                    self._buffer = self._buffer[len(self.HISTORY_OPEN):]
                    self._mode = "history"
                    continue
                if self.HISTORY_OPEN.startswith(self._buffer):
                    if final:
                        self._buffer = ""
                    break
                out.append(self._buffer[0])
                self._buffer = self._buffer[1:]
                continue

            opening_state, opening_end, closing = _classify_internal_opening(self._buffer)
            if opening_state == _OPENING_COMPLETE:
                self._buffer = self._buffer[opening_end:]
                if closing == self.THINK_CLOSE:
                    self._mode = "think"
                elif closing == self.TOOL_CODE_CLOSE:
                    self._mode = "tool_code"
                else:
                    self._mode = "tool"
                    self._mode_close = closing
                continue

            if final and opening_state == _OPENING_INCOMPLETE:
                self._buffer = ""
                break

            if opening_state in (_OPENING_POSSIBLE, _OPENING_INCOMPLETE) and not final:
                break

            out.append(self._buffer[0])
            self._buffer = self._buffer[1:]

        return "".join(out)

    def _trim_hidden_buffer(self, close_tag: str, final: bool) -> None:
        if final:
            self._buffer = ""
            return
        keep = len(close_tag) - 1
        self._buffer = self._buffer[-keep:] if len(self._buffer) > keep else self._buffer

# ══════════════════════════════════════════════════════════════════════════════
# md 文件路径管理
# ══════════════════════════════════════════════════════════════════════════════

def _get_agent_files_dir() -> str:
    """
    返回 agent.md / soul.md / memory.md 的读取基目录：
    - 开发模式：项目根目录（与 agent.py 同级）
    - 生产模式（打包）：~/Library/Application Support/WayAgent/
      首次启动时从 app bundle 内的 Resources/ 复制模板到用户目录

    注意：memory.md 是可写的运行时文件，必须在用户可写目录；
          agent.md / soul.md 也允许用户修改，同样放用户目录。
    """
    if _is_dev_mode():
        return get_project_dir()

    user_dir = get_user_data_dir()
    os.makedirs(user_dir, exist_ok=True)

    # 生产模式：确保三个文件都存在于用户目录
    for fname in ("agent.md", "soul.md", "memory.md"):
        dst = os.path.join(user_dir, fname)
        if not os.path.exists(dst):
            # PyInstaller 打包后，datas 放在 sys._MEIPASS 同级的 Resources/
            # 实际路径是 Contents/Resources/<fname>
            bundle_src = get_bundled_resource_path(fname)
            if os.path.exists(bundle_src):
                shutil.copy2(bundle_src, dst)

    return user_dir


def _get_logs_dir() -> str:
    """Return the writable logs directory for Tool failures."""
    if _is_dev_mode():
        return os.path.join(os.path.dirname(get_project_dir()), "logs")
    return os.path.join(get_user_data_dir(), "logs")


def _read_md(filename: str) -> str:
    """读取指定 md 文件，不存在时返回空字符串。"""
    path = os.path.join(_get_agent_files_dir(), filename)
    if not os.path.exists(path):
        return ""
    with open(path, "r", encoding="utf-8") as f:
        return f.read().strip()


def _write_md(filename: str, content: str) -> None:
    """写入指定 md 文件（只写用户目录，不影响 bundle 内的模板）。"""
    dirpath = _get_agent_files_dir()
    os.makedirs(dirpath, exist_ok=True)
    with open(os.path.join(dirpath, filename), "w", encoding="utf-8") as f:
        f.write(content)


# ══════════════════════════════════════════════════════════════════════════════
# Tool 执行器
# ══════════════════════════════════════════════════════════════════════════════

class ToolResult:
    """Tool 执行结果，注入回 context 供下一 step 使用。"""
    def __init__(self, tool_name: str, output: str, is_error: bool = False):
        self.tool_name = tool_name
        self.output = output
        self.is_error = is_error

    def to_context_str(self) -> str:
        status = "ERROR" if self.is_error else "OK"
        return (
            f"[Tool:{self.tool_name} status={status}]\n"
            f"{self.output}\n"
            f"[/Tool:{self.tool_name}]"
        )


class ActionResult(ToolResult):
    """Deprecated compatibility wrapper; use ToolResult."""

    def __init__(self, action_name: str, output: str, is_error: bool = False):
        super().__init__(action_name, output, is_error=is_error)

    @property
    def action_name(self) -> str:
        return self.tool_name

    @action_name.setter
    def action_name(self, value: str) -> None:
        self.tool_name = value


class ToolExecutor:
    """
    内置 Tool 执行器。
    每个 tool 方法签名：def _exec_<name>(self, params: dict) -> ToolResult
    """

    TOOL_SPECS = (
        {
            "name": "search",
            "description": "联网搜索，查询天气、新闻、股票等信息，存在未知信息时应优先使用该工具。",
            "params": '{"query": "搜索关键词", "max_results": 5}',
        },
        {
            "name": "shell_exec",
            "description": "执行本地命令，支持 JSON 参数或纯命令行文本；默认前台返回输出，仅长时间服务显式设置 background=true。",
            "params": '{"cmd": "命令行文本", "cwd": "/目录", "background": false, "timeout": 30}',
        },
        {
            "name": "skill_load",
            "description": "加载 Skill 的详细工具说明。加载后按照说明继续调用具体 Tool。",
            "params": '{"skill": "skill_name"}',
        },
        {
            "name": "memory_add",
            "description": "主动记忆信息。",
            "params": '{"item": "要记住的内容"}',
        },
        {
            "name": "think",
            "description": "内部推理步骤，不展示给用户。",
            "params": '{"content": "推理内容"}',
        }
    )

    def __init__(
        self,
        provider: LLMProvider,
        search_func=baidu_search,
        shell_exec_func=shell_exec,
        skill_registry: Optional[SkillRegistry] = None,
        logs_dir: Optional[str] = None,
    ):
        self.provider = provider
        self.search_func = search_func
        self.shell_exec_func = shell_exec_func
        self.skill_registry = skill_registry or SkillRegistry()
        self.logs_dir = logs_dir or _get_logs_dir()

    def catalog_prompt(self) -> str:
        """Return the dynamic Tool catalog injected into the system prompt."""
        lines = [
            "# Tool 使用说明",
            "当你需要执行某个操作时，在回复中嵌入如下格式的 Tool 标签：",
            "",
            "```",
            "<tool name=\"tool_name\">",
            '{ "param": "value" }',
            "</tool>",
            "```",
            "",
            "# 推理执行可用 Tools 列表：",
        ]
        for spec in self.TOOL_SPECS:
            lines.append(
                f"- `{spec['name']}`: {spec['description']} 参数: `{spec['params']}`"
            )
        lines.append("")
        lines.append("任务完全完成后的回复无需使用 Tool。")
        return "\n".join(lines)

    def execute(self, name: str, body: str) -> ToolResult:
        """解析 body JSON 并调用对应 tool。"""
        try:
            params = json.loads(body) if body.strip() else {}
        except json.JSONDecodeError:
            params = {"raw": body}

        handler = getattr(self, f"_exec_{name}", None)
        if handler is None:
            result = ToolResult(name, f"未知 Tool: {name}", is_error=True)
            self._log_tool_result(name, body, result)
            return result
        try:
            result = handler(params)
            self._log_tool_result(name, body, result)
            return result
        except Exception as e:
            output = f"Tool 执行出错: {e}"
            result = ToolResult(name, output, is_error=True)
            self._log_tool_result(name, body, result)
            return result

    def _log_tool_result(self, name: str, body: str, result: ToolResult) -> None:
        try:
            os.makedirs(self.logs_dir, exist_ok=True)
            path = os.path.join(self.logs_dir, "agent.log")
            timestamp = datetime.now().isoformat(timespec="seconds")
            status = "FAILURE" if result.is_error else "SUCCESS"
            with open(path, "a", encoding="utf-8") as f:
                f.write(
                    f"[{timestamp}] Tool executed: {name} status={status}\n"
                    f"body: {body}\n"
                    f"result:\n{result.to_context_str()}\n\n"
                )
        except Exception:
            pass

    # ── 内置 Tools ────────────────────────────────────────────────────────────

    def _exec_search(self, params: dict) -> ToolResult:
        """通过百度 HTTP 搜索页模拟联网搜索。"""
        query = params.get("query", "").strip()
        max_results = int(params.get("max_results", 5) or 5)
        if not query:
            return ToolResult("search", "缺少 query 参数", is_error=True)
        output = self.search_func(query, max_results=max_results)
        is_error = output.lstrip().startswith((
            "百度搜索失败：",
            "未解析到百度搜索结果。",
        ))
        return ToolResult("search", output, is_error=is_error)

    def _exec_shell_exec(self, params: dict) -> ToolResult:
        """执行本地命令行工具。"""
        cmd = params.get("cmd") if "cmd" in params else params.get("command")
        if cmd is None:
            cmd = params.get("raw")
        if not cmd:
            return ToolResult("shell_exec", "缺少 cmd 参数", is_error=True)
        template_values = params.get("template_values") or params.get("values") or {}
        if not isinstance(template_values, dict):
            template_values = {}
        for key, value in params.items():
            if key not in (
                "cmd", "command", "raw", "cwd", "background", "timeout",
                "startup_timeout", "wait_for_port", "max_output_chars",
                "success_template", "template_values", "values",
            ):
                template_values.setdefault(key, value)
        output = self.shell_exec_func(
            cmd=cmd,
            cwd=params.get("cwd"),
            raw=params.get("raw"),
            background=self._as_bool(params.get("background", False)),
            timeout=params.get("timeout", 30),
            startup_timeout=params.get("startup_timeout", 2),
            wait_for_port=params.get("wait_for_port"),
            max_output_chars=params.get("max_output_chars", 20_000),
            logs_dir=self.logs_dir,
            success_template=params.get("success_template"),
            template_values=template_values,
        )
        return ToolResult("shell_exec", output)

    @staticmethod
    def _as_bool(value) -> bool:
        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized in ("false", "0", "no", "off", ""):
                return False
            if normalized in ("true", "1", "yes", "on"):
                return True
        return bool(value)

    def _exec_memory_add(self, params: dict) -> ToolResult:
        """主动往 memory.md 追加一条记忆。"""
        item = params.get("item", "").strip()
        if not item:
            return ToolResult("memory_add", "缺少 item 参数", is_error=True)
        existing = _read_md("memory.md")
        timestamp = datetime.now().strftime("%Y-%m-%d")
        new_line = f"- [{timestamp}] {item}"
        updated = existing + "\n" + new_line if existing else new_line
        _write_md("memory.md", updated)
        return ToolResult("memory_add", f"已记忆：{item}")

    def _exec_think(self, params: dict) -> ToolResult:
        """纯推理步骤，结果不展示给用户，但注入 context 供后续步骤参考。"""
        thought = params.get("content", "")
        return ToolResult("think", f"[推理]\n{thought}")

    def _exec_skill_load(self, params: dict) -> ToolResult:
        """加载某个 Skill 的详细工具说明，供后续 step 使用。"""
        skill_name = (params.get("skill") or params.get("name") or "").strip()
        if not skill_name:
            return ToolResult("skill_load", "缺少 skill 参数", is_error=True)
        details = self.skill_registry.load_details(skill_name)
        return ToolResult("skill_load", details)


class ActionExecutor(ToolExecutor):
    """Deprecated compatibility wrapper; use ToolExecutor."""

    ACTION_SPECS = ToolExecutor.TOOL_SPECS

    def execute(self, name: str, body: str) -> ActionResult:
        result = super().execute(name, body)
        return ActionResult(
            action_name=result.tool_name,
            output=result.output,
            is_error=result.is_error,
        )


# ══════════════════════════════════════════════════════════════════════════════
# InnerLoop：单次用户输入的多步骤处理
# ══════════════════════════════════════════════════════════════════════════════

class InnerLoop:
    """
    原生 InnerLoop，处理单次用户输入的多步推理与 Tool 执行。

    流程：
      1. 调用 LLM 生成回复并解析 Tool
      2. 无 Tool：清洗内部块后先经完成质检，质检通过才作为最终回复退出
      3. 有 Tool：逐个执行，把结果写回 context 后继续下一 step
    """

    def __init__(
        self,
        provider: LLMProvider,
        executor: ToolExecutor,
        max_steps: int = MAX_INNER_STEPS,
        evaluator: Optional[CompletionEvaluator] = None,
    ):
        self.provider = provider
        self.executor = executor
        self.evaluator = evaluator or CompletionEvaluator(provider)
        self.max_steps = max_steps
        self.backend_name = "native"
        self._last_tool_records: List[Dict[str, object]] = []

    def run(
        self,
        messages: List[Dict[str, str]],
        on_chunk: callable = None,
        on_step_event: callable = None,
        user_goal: str = "",
    ) -> Tuple[str, List[str]]:
        """
        执行 InnerLoop。

        参数：
            messages      : 完整的 messages 列表（含 system + history + user）
            on_chunk      : 流式 chunk 回调 fn(chunk: str)，供 GUI 实时展示
            on_step_event : step 事件回调 fn(event: str)，用于状态栏提示

        返回：
            (final_reply, step_logs)
            - final_reply: 去掉 think 块和 tool 块后的最终纯文本回复
            - step_logs  : 每步的调试日志（开发模式显示）
        """
        stream = self.stream(
            messages,
            on_step_event=on_step_event,
            user_goal=user_goal,
        )
        try:
            while True:
                chunk = next(stream)
                if on_chunk:
                    on_chunk(chunk)
        except StopIteration as done:
            return done.value

    def stream(
        self,
        messages: List[Dict[str, str]],
        on_step_event: callable = None,
        required_skill: Optional[str] = None,
        user_goal: str = "",
    ) -> Generator[str, None, Tuple[str, List[str]]]:
        """
        Streaming InnerLoop powered by the native outer/inner loop.

        Buffers each candidate until quality control approves it, then yields the
        completed user-visible reply and returns (final_reply, step_logs).
        """
        context_messages = list(messages)
        user_goal = user_goal or self._derive_user_goal(context_messages)
        step_logs: List[str] = []
        tool_trace: List[ToolTraceEntry] = []
        empty_reply_retries = 0
        awaiting_skill_execution = bool(required_skill)
        skill_execution_retries = 0
        pending_progress_tool: Optional[str] = None
        progress_reply_retries = 0
        consecutive_evaluator_failures = 0
        self._last_tool_records = []

        for step in range(1, self.max_steps + 1):
            if on_step_event:
                on_step_event(f"Step {step}/{self.max_steps} — 正在推理…")

            raw_chunks: List[str] = []
            try:
                for chunk in self.provider.generate(context_messages):
                    raw_chunks.append(chunk)
            except Exception as e:
                step_logs.append(f"[Step {step}] LLM 错误: {e}")
                raise AgentGenerationError(f"生成出错：{e}", step_logs) from e

            raw_reply = "".join(raw_chunks)
            step_logs.append(f"[Step {step}] raw_reply({len(raw_reply)}chars)")
            tools = extract_tools(raw_reply)
            reply_without_tools = strip_internal_blocks(raw_reply)

            if not tools:
                if on_step_event:
                    on_step_event(f"Step {step}/{self.max_steps} — 正在评估任务是否完成…")
                try:
                    verdict = self.evaluator.evaluate(
                        user_goal,
                        tool_trace,
                        reply_without_tools,
                    )
                except EvaluationError as exc:
                    consecutive_evaluator_failures += 1
                    step_logs.append(
                        f"[Step {step}] Evaluator ERROR "
                        f"{consecutive_evaluator_failures}/"
                        f"{MAX_CONSECUTIVE_EVALUATOR_FAILURES}: {exc}"
                    )
                    if consecutive_evaluator_failures >= MAX_CONSECUTIVE_EVALUATOR_FAILURES:
                        if awaiting_skill_execution:
                            return SKILL_NOT_EXECUTED_FALLBACK, step_logs
                        return EVALUATOR_FAILURE_FALLBACK, step_logs
                    context_messages.extend([
                        {
                            "role": "assistant",
                            "content": reply_without_tools or "(empty response)",
                        },
                        {
                            "role": "user",
                            "content": (
                                "任务完成状态质检未能返回有效结果，当前回复不能提交。"
                                "请重新检查原始任务，继续推理并在需要时调用具体 Tool。"
                            ),
                        },
                    ])
                    continue
                consecutive_evaluator_failures = 0
                step_logs.append(
                    f"[Step {step}] Evaluator resolved={verdict.resolved} "
                    f"reason={verdict.reason[:160]}"
                )
                if not verdict.resolved:
                    if on_step_event:
                        on_step_event(f"Step {step}/{self.max_steps} — 任务未完成，继续推理…")
                    context_messages.extend([
                        {
                            "role": "assistant",
                            "content": reply_without_tools or "(empty response)",
                        },
                        {
                            "role": "user",
                            "content": self._build_evaluator_feedback(verdict),
                        },
                    ])
                    continue

                if awaiting_skill_execution:
                    can_retry_skill_execution = (
                        skill_execution_retries < MAX_SKILL_EXECUTION_RETRIES
                        and step < self.max_steps
                    )
                    if can_retry_skill_execution:
                        skill_execution_retries += 1
                        step_logs.append(
                            f"[Step {step}] Skill 加载后未执行具体 Tool，"
                            f"触发恢复推理 {skill_execution_retries}/"
                            f"{MAX_SKILL_EXECUTION_RETRIES}"
                        )
                        context_messages.extend([
                            {
                                "role": "assistant",
                                "content": reply_without_tools or "(empty response)",
                            },
                            {
                                "role": "user",
                                "content": self._build_skill_execution_feedback(required_skill),
                            },
                        ])
                        continue
                    step_logs.append(
                        f"[Step {step}] Skill 加载后始终未执行具体 Tool，强制退出"
                    )
                    return SKILL_NOT_EXECUTED_FALLBACK, step_logs

                progress_tool = self._detect_progress_tool(reply_without_tools)
                if progress_tool:
                    tool_already_succeeded = self._has_successful_tool(progress_tool)
                    if tool_already_succeeded:
                        can_retry_final_reply = (
                            progress_reply_retries < MAX_PROGRESS_REPLY_RETRIES
                            and step < self.max_steps
                        )
                        if can_retry_final_reply:
                            progress_reply_retries += 1
                            step_logs.append(
                                f"[Step {step}] Tool:{progress_tool} 已成功但模型仍返回"
                                "过程性回复，要求生成最终答案"
                            )
                            context_messages.extend([
                                {"role": "assistant", "content": reply_without_tools},
                                {
                                    "role": "user",
                                    "content": self._build_progress_reply_feedback(
                                        progress_tool,
                                        tool_already_succeeded=True,
                                    ),
                                },
                            ])
                            continue
                        return TOOL_ONLY_FALLBACK, step_logs
                    pending_progress_tool = progress_tool

                if pending_progress_tool:
                    can_retry_progress = (
                        progress_reply_retries < MAX_PROGRESS_REPLY_RETRIES
                        and step < self.max_steps
                    )
                    if can_retry_progress:
                        progress_reply_retries += 1
                        step_logs.append(
                            f"[Step {step}] 检测到过程性回复，要求调用 "
                            f"Tool:{pending_progress_tool} "
                            f"{progress_reply_retries}/{MAX_PROGRESS_REPLY_RETRIES}"
                        )
                        context_messages.extend([
                            {
                                "role": "assistant",
                                "content": reply_without_tools or "(empty response)",
                            },
                            {
                                "role": "user",
                                "content": self._build_progress_reply_feedback(
                                    pending_progress_tool
                                ),
                            },
                        ])
                        continue
                    return TOOL_ONLY_FALLBACK, step_logs

                can_retry_empty_reply = (
                    not reply_without_tools
                    and bool(self._last_tool_records)
                    and empty_reply_retries < MAX_EMPTY_REPLY_RETRIES
                    and step < self.max_steps
                )
                if can_retry_empty_reply:
                    empty_reply_retries += 1
                    step_logs.append(
                        f"[Step {step}] Tool 后模型返回空内容，"
                        f"触发恢复推理 {empty_reply_retries}/{MAX_EMPTY_REPLY_RETRIES}"
                    )
                    context_messages.extend([
                        {"role": "assistant", "content": "(empty response)"},
                        {"role": "user", "content": self._build_empty_reply_feedback()},
                    ])
                    continue
                step_logs.append(f"[Step {step}] 无 Tool，InnerLoop 退出")
                if reply_without_tools:
                    yield reply_without_tools
                return reply_without_tools, step_logs

            if on_step_event:
                tool_names = ", ".join(tool["name"] for tool in tools)
                on_step_event(f"Step {step}/{self.max_steps} — 正在执行 Tool: {tool_names}")

            tool_context_parts: List[str] = []
            for tool in tools:
                name = tool["name"]
                arguments = _parse_tool_arguments(tool["body"])
                result = self.executor.execute(name, tool["body"])
                tool_context_parts.append(result.to_context_str())
                tool_trace.append(ToolTraceEntry(
                    name=name,
                    arguments=arguments,
                    output=result.output,
                    is_error=result.is_error,
                ))
                self._last_tool_records.append({
                    "name": name,
                    "arguments": arguments,
                    "output": result.output,
                    "is_error": result.is_error,
                })
                step_logs.append(
                    f"[Step {step}] Tool:{name} status={'ERROR' if result.is_error else 'OK'} → {result.output[:120]}"
                )
                if on_step_event:
                    on_step_event(f"Step {step}/{self.max_steps} — Tool {name} 执行完成")

                if name == "skill_load" and not result.is_error:
                    awaiting_skill_execution = True
                    skill_execution_retries = 0
                elif name not in _PREPARATORY_TOOLS and not result.is_error:
                    awaiting_skill_execution = False
                    skill_execution_retries = 0
                completed_pending_progress = (
                    name == pending_progress_tool
                    or (
                        pending_progress_tool == _ANY_CONCRETE_TOOL
                        and name not in _PREPARATORY_TOOLS
                    )
                )
                if completed_pending_progress and not result.is_error:
                    pending_progress_tool = None
                    progress_reply_retries = 0

            context_messages.append({
                "role": "assistant",
                "content": reply_without_tools or "(tool step)",
            })
            context_messages.append({
                "role": "user",
                "content": self._build_tool_feedback(tool_context_parts),
            })

        step_logs.append(f"[Step {self.max_steps}] 达到最大步数，强制退出")
        if awaiting_skill_execution:
            return SKILL_NOT_EXECUTED_FALLBACK, step_logs
        return UNRESOLVED_TASK_FALLBACK, step_logs

    def get_last_tool_records(self) -> List[Dict[str, object]]:
        """Return a copy of all Tool results produced in the latest run."""
        return [dict(record) for record in self._last_tool_records]

    def get_last_action_records(self) -> List[Dict[str, object]]:
        """Deprecated legacy compatibility delegate; use get_last_tool_records."""
        return self.get_last_tool_records()

    @staticmethod
    def _derive_user_goal(messages: List[Dict[str, str]]) -> str:
        for message in reversed(messages):
            if message.get("role") == "user":
                return str(message.get("content", ""))
        return ""

    @staticmethod
    def _build_tool_feedback(tool_context_parts: List[str]) -> str:
        return (
            "\n\n".join(tool_context_parts)
            + "\n\n请根据以上 Tool 结果自主判断下一步：\n"
              "- 如果任务已完成，给出最终回复；\n"
              "- 如果 Tool 失败，分析原因并尝试修正参数或换一种 Tool；\n"
              "- 如果还缺信息，继续调用合适的 Tool；\n"
              "- 不要重复已经失败且参数相同的 Tool。"
        )

    @staticmethod
    def _build_empty_reply_feedback() -> str:
        return (
            "上一轮没有生成可见回复。请继续完成最初的用户任务，不要返回空内容：\n"
            "- 已知信息直接回答；\n"
            "- 如果 Tool 失败，使用明显不同的参数重试，避免重复相同调用；\n"
            "- 如果仍无法获取部分信息，说明限制并回答其他已知部分。"
        )

    @staticmethod
    def _build_evaluator_feedback(verdict) -> str:
        return (
            "独立质检判断当前任务尚未真正完成，上一轮回复不能作为最终答案。\n"
            f"原因：{verdict.reason or '缺少可验证的完成证据'}\n"
            f"下一步：{verdict.next_step or '重新检查原始问题，并调用完成任务所需的 Tool'}\n"
            "请继续推理；需要外部信息或实际操作时，立即使用正式 Tool 标签调用工具。"
        )

    @staticmethod
    def _build_skill_execution_feedback(required_skill: Optional[str] = None) -> str:
        skill_hint = f"当前请求匹配 Skill `{required_skill}`。" if required_skill else ""
        return (
            f"{skill_hint}尚未执行任务所需的具体 Tool。上一轮回复只能作为草稿，"
            "不能声称操作已完成，也不能编造 PID、地址或执行结果。\n"
            "如果尚未加载 Skill，先调用 skill_load；然后重新检查 Skill 说明和最初的"
            "用户输入：如果参数完整，立即调用说明要求的"
            "具体 Tool；如果具体 Tool 执行失败，修正参数后重试。"
        )

    @staticmethod
    def _detect_progress_tool(reply: str) -> Optional[str]:
        if _NON_PROGRESS_TOOL_MENTION_RE.search(reply or ""):
            return None
        for tool_name, pattern in _PROGRESS_TOOL_RULES:
            if pattern.search(reply or ""):
                return tool_name
        if _GENERIC_TOOL_PROGRESS_RE.search(reply or ""):
            return _ANY_CONCRETE_TOOL
        return None

    def _has_successful_tool(self, tool_name: str) -> bool:
        if tool_name == _ANY_CONCRETE_TOOL:
            return any(
                record.get("name") not in _PREPARATORY_TOOLS
                and not record.get("is_error", False)
                for record in self._last_tool_records
            )
        return any(
            record.get("name") == tool_name and not record.get("is_error", False)
            for record in self._last_tool_records
        )

    @staticmethod
    def _build_progress_reply_feedback(
        tool_name: str,
        tool_already_succeeded: bool = False,
    ) -> str:
        if tool_name == _ANY_CONCRETE_TOOL:
            if tool_already_succeeded:
                return (
                    "具体 Tool 已经执行成功。上一轮仍只是过程性回复，"
                    "请立即根据已有 Tool 结果给出完整最终答案，不要再次声称要调用 Tool。"
                )
            return (
                "上一轮声称要调用 Tool，但没有输出可执行的正式 Tool 标签，"
                "因此任务尚未执行，不能作为最终答案。请根据最初的用户任务选择具体 Tool，"
                "立即使用 `<tool name=\"tool_name\">...</tool>` 格式调用；"
                "不要只输出“调用”或描述准备调用。"
            )
        if tool_already_succeeded:
            return (
                f"`{tool_name}` 已经执行成功。上一轮只是过程性回复，"
                "请立即根据已有 Tool 结果给出完整最终答案；不要再说正在查询、"
                "准备执行或稍后处理，也不要重复调用相同 Tool。"
            )
        return (
            "上一轮只是过程性回复，任务尚未完成，不能作为最终答案。"
            f"请立即使用规定格式调用 `{tool_name}` Tool；"
            "不要只说正在查询、准备执行或稍后处理。Tool 返回后，"
            "在同一轮对话中继续生成完整最终答案。"
        )


# ══════════════════════════════════════════════════════════════════════════════
# OuterLoop：对话级别的主循环（每次用户消息调用一次）
# ══════════════════════════════════════════════════════════════════════════════

class Agent:
    """
    Way Agent 核心类，实现 OuterLoop + InnerLoop 双循环架构。

    OuterLoop（由 GUI 驱动，每次用户消息触发）：
      1. 构建完整 system prompt（agent.md + soul.md + memory.md）
      2. 组装 messages（system + history + user）
      3. 启动 InnerLoop
      4. 收到最终回复后 commit()，可能触发记忆提炼

    InnerLoop（在 Agent 内部）：
      - 最多 MAX_INNER_STEPS 步
      - 每步调用 LLM，解析 Tool 指令并执行
      - 无 Tool 时退出，返回最终回复
    """

    def __init__(
        self,
        provider: LLMProvider,
        max_history: int = 20,
        completion_evaluator: Optional[CompletionEvaluator] = None,
    ):
        self.provider = provider
        self.max_history = max_history
        self._history: List[Dict[str, object]] = []
        self._round_count: int = 0
        self._skill_registry = SkillRegistry()
        self._executor = ToolExecutor(provider, skill_registry=self._skill_registry)
        self._completion_evaluator = completion_evaluator or CompletionEvaluator(provider)
        self._inner_loop = InnerLoop(
            provider,
            self._executor,
            evaluator=self._completion_evaluator,
        )
        # 开发模式下保留 step_logs 供调试
        self._last_step_logs: List[str] = []
        self._pending_final_reply: Optional[str] = None
        self._pending_tool_records: List[Dict[str, object]] = []
        self._last_tool_records: List[Dict[str, object]] = []
        self._pending_user_timestamp: Optional[str] = None

    # ── System Prompt 构建 ────────────────────────────────────────────────────

    def _build_system_prompt(self) -> str:
        parts = []
        agent_text = _read_md("agent.md")
        if agent_text:
            parts.append(f"# 角色设定\n{agent_text}")

        soul_text = _read_md("soul.md")
        if soul_text:
            parts.append(f"# 行为原则\n{soul_text}")

        memory_text = _read_md("memory.md")
        if memory_text:
            parts.append(f"# 长期记忆\n{memory_text}")

        parts.append(self._executor.catalog_prompt())
        parts.append(self._skill_registry.catalog_prompt())

        if not parts:
            parts.append("你是一个友好、智慧的个人助手，帮助用户完成各种任务。")

        return "\n\n---\n\n".join(parts)

    # ── 历史管理（OuterLoop 维护）────────────────────────────────────────────

    def _build_messages(
        self,
        user_input: str,
        user_timestamp: Optional[str] = None,
    ) -> List[Dict[str, str]]:
        messages = [{"role": "system", "content": self._build_system_prompt()}]
        recent = self._history[-(self.max_history * 2):]
        for history_message in recent:
            role = str(history_message["role"])
            content = str(history_message["content"])
            if role == "user":
                timestamp = normalize_iso8601(history_message.get("timestamp", ""))
                content = self._format_message_context(content, timestamp)
            else:
                tools = self._normalize_tool_records(history_message.get("tools"))
                if tools:
                    content = self._format_assistant_context(content, tools)
            messages.append({"role": role, "content": content})
        fixed_user_timestamp = normalize_iso8601(user_timestamp or "") or now_iso8601()
        messages.append({
            "role": "user",
            "content": self._format_message_context(user_input, fixed_user_timestamp),
        })
        return messages

    def set_history(self, messages: List[Dict[str, object]]) -> None:
        """切换对话时从 ChatManager 恢复历史。"""
        self._history = []
        for message in messages:
            if message.get("role") not in ("user", "assistant"):
                continue
            history_message: Dict[str, object] = {
                "role": message["role"],
                "content": message.get("content", ""),
            }
            timestamp = normalize_iso8601(message.get("timestamp", ""))
            if timestamp:
                history_message["timestamp"] = timestamp
            raw_tools = message.get("tools")
            if raw_tools is None:
                # Legacy conversation compatibility.
                raw_tools = message.get("actions")
            tools = self._normalize_tool_records(raw_tools)
            if message["role"] == "assistant" and tools:
                history_message["tools"] = tools
            self._history.append(history_message)
        self._round_count = sum(1 for m in self._history if m["role"] == "assistant")
        self._pending_final_reply = None
        self._pending_tool_records = []
        self._last_tool_records = []
        self._pending_user_timestamp = None

    def clear_history(self) -> None:
        """新建对话时重置。"""
        self._history = []
        self._round_count = 0
        self._last_step_logs = []
        self._pending_final_reply = None
        self._pending_tool_records = []
        self._last_tool_records = []
        self._pending_user_timestamp = None

    # ── 主入口：OuterLoop ─────────────────────────────────────────────────────

    def stream_chat(
        self,
        user_input: str,
        on_step_event: callable = None,
        user_timestamp: Optional[str] = None,
    ) -> Generator[str, None, None]:
        """
        OuterLoop 主入口，供 GUI AgentWorker 调用。

        流程：
          1. 构建 messages（system + history + user）
          2. 启动 InnerLoop，实时 yield 可展示 chunk
          3. InnerLoop 结束，缓存已清洗 final_reply 供 commit() 入历史

        on_step_event: 可选回调 fn(str)，用于状态栏显示当前 step 信息。
        """
        import debugpy; debugpy.breakpoint()  # TODO: remove
        fixed_user_timestamp = normalize_iso8601(user_timestamp or "") or now_iso8601()
        self._pending_user_timestamp = fixed_user_timestamp
        messages = self._build_messages(user_input, user_timestamp=fixed_user_timestamp)
        required_skill = self._resolve_required_skill(user_input)
        self._pending_tool_records = []

        try:
            final_reply, step_logs = yield from self._inner_loop.stream(
                messages,
                on_step_event=on_step_event,
                required_skill=required_skill,
                user_goal=user_input,
            )
        except AgentGenerationError as e:
            self._last_step_logs = e.step_logs
            self._pending_final_reply = None
            self._pending_tool_records = []
            self._pending_user_timestamp = None
            raise

        self._last_step_logs = step_logs
        self._pending_final_reply = final_reply
        self._pending_tool_records = self._inner_loop.get_last_tool_records()

    def commit(
        self,
        user_input: str,
        _raw_chunks_reply: str,
        user_timestamp: Optional[str] = None,
        assistant_timestamp: Optional[str] = None,
    ) -> str:
        """
        OuterLoop 结束后由 GUI 调用，将本轮写入历史并可能触发记忆提炼。
        _raw_chunks_reply: GUI 侧收到的可见 chunks 拼接，用于无 pending 时兜底。
        返回值是实际写入历史的干净 final_reply。
        """
        # 优先用 InnerLoop 处理后的干净回复
        final = getattr(self, "_pending_final_reply", None)
        if final is None:
            final = _raw_chunks_reply
        final = strip_internal_blocks(final)
        if not final.strip() or final.strip() == "(tool step)":
            final = TOOL_ONLY_FALLBACK
        tool_records = [dict(record) for record in self._pending_tool_records]
        fixed_user_timestamp = (
            normalize_iso8601(user_timestamp or "")
            or self._pending_user_timestamp
            or now_iso8601()
        )
        fixed_assistant_timestamp = (
            normalize_iso8601(assistant_timestamp or "")
            or now_iso8601()
        )
        self._pending_final_reply = None
        self._pending_tool_records = []
        self._pending_user_timestamp = None

        self._history.append({
            "role": "user",
            "content": user_input,
            "timestamp": fixed_user_timestamp,
        })
        assistant_message: Dict[str, object] = {
            "role": "assistant",
            "content": final,
            "timestamp": fixed_assistant_timestamp,
        }
        if tool_records:
            assistant_message["tools"] = tool_records
        self._history.append(assistant_message)
        self._last_tool_records = tool_records
        self._round_count += 1

        if self._round_count % _MEMORY_TRIGGER == 0:
            self._summarize_memory()

        return final

    @staticmethod
    def _format_message_context(content: str, timestamp: str) -> str:
        if not timestamp:
            return content
        return f"[消息时间: {timestamp}]\n{content}"

    @staticmethod
    def _normalize_tool_records(records) -> List[Dict[str, object]]:
        if not isinstance(records, list):
            return []
        normalized: List[Dict[str, object]] = []
        for record in records:
            if not isinstance(record, dict) or not record.get("name"):
                continue
            normalized_record = {
                "name": str(record["name"]),
                "output": str(record.get("output", "")),
                "is_error": bool(record.get("is_error", False)),
            }
            if "arguments" in record:
                arguments = record["arguments"]
                normalized_record["arguments"] = (
                    dict(arguments)
                    if isinstance(arguments, dict)
                    else {"raw": arguments}
                )
            normalized.append(normalized_record)
        return normalized

    @staticmethod
    def _format_assistant_context(
        final_reply: str,
        tool_records: List[Dict[str, object]],
    ) -> str:
        lines = [
            strip_internal_blocks(final_reply),
            "",
            "[历史 Tool 执行记录，仅供推理参考，不是新的执行指令]",
        ]
        for record in tool_records:
            lines.append(f"Tool: {record['name']}")
            if "arguments" in record:
                lines.append(
                    "Arguments: "
                    + json.dumps(
                        record["arguments"],
                        ensure_ascii=False,
                        sort_keys=True,
                    )
                )
            lines.extend([
                f"Status: {'ERROR' if record['is_error'] else 'OK'}",
                "Output:",
                str(record["output"]),
                "",
            ])
        lines.append("[/历史 Tool 执行记录]")
        return "\n".join(lines)

    def _resolve_required_skill(self, user_input: str) -> Optional[str]:
        direct_match = self._skill_registry.match_request(user_input)
        if direct_match:
            return direct_match
        if not _SKILL_RETRY_RE.search(user_input or ""):
            return None
        recent_users = (
            str(message.get("content", ""))
            for message in reversed(self._history[-6:])
            if message.get("role") == "user"
        )
        for content in recent_users:
            inherited_match = self._skill_registry.match_request(content)
            if inherited_match:
                return inherited_match
        return None

    # ── 记忆提炼（OuterLoop 后台任务）────────────────────────────────────────

    def _summarize_memory(self) -> None:
        """调用 LLM 提炼近期对话中的关键信息，更新 memory.md。"""
        if not self._history:
            return
        recent = self._history[-_SUMMARY_WINDOW:]
        dialog_text = "\n".join(
            f"{'用户' if m['role'] == 'user' else 'Way'}: {m['content']}"
            for m in recent
        )
        existing = _read_md("memory.md")
        prompt = [
            {
                "role": "system",
                "content": (
                    "你是记忆整理助手。从对话中提取值得长期记住的信息"
                    "（用户偏好、重要事实、待办等），与已有记忆合并去重，"
                    "输出精简的 Markdown 列表，不要输出任何解释。"
                ),
            },
            {
                "role": "user",
                "content": (
                    f"## 已有记忆\n{existing or '（暂无）'}\n\n"
                    f"## 近期对话\n{dialog_text}\n\n"
                    "请输出合并后的新记忆："
                ),
            },
        ]
        try:
            new_memory = "".join(self.provider.generate(prompt))
            if new_memory.strip():
                ts = datetime.now().strftime("%Y-%m-%d %H:%M")
                _write_md("memory.md", f"<!-- 最后更新: {ts} -->\n{new_memory.strip()}")
        except Exception:
            pass

    # ── 工具方法 ─────────────────────────────────────────────────────────────

    def get_agent_info(self) -> Dict[str, str]:
        return {
            "agent":  _read_md("agent.md"),
            "soul":   _read_md("soul.md"),
            "memory": _read_md("memory.md"),
        }

    def get_step_logs(self) -> List[str]:
        """返回上一次 stream_chat 的 InnerLoop step 日志（开发模式调试用）。"""
        return list(self._last_step_logs)

    def get_history(self) -> List[Dict[str, object]]:
        """Return a copy of committed user/assistant history."""
        history = []
        for message in self._history:
            copied = dict(message)
            if "tools" in copied:
                copied["tools"] = [dict(record) for record in copied["tools"]]
            history.append(copied)
        return history

    def get_last_tool_records(self) -> List[Dict[str, object]]:
        """Return Tool metadata from the latest committed assistant reply."""
        return [dict(record) for record in self._last_tool_records]

    def get_last_action_records(self) -> List[Dict[str, object]]:
        """Deprecated legacy compatibility delegate; use get_last_tool_records."""
        return self.get_last_tool_records()

    def update_memory(self, content: str) -> None:
        _write_md("memory.md", content)

    def reload_agent_files(self) -> None:
        """文件每次 _build_system_prompt() 时实时读取，此方法保留为显式刷新接口。"""
        pass

    @property
    def provider_name(self) -> str:
        return self.provider.get_name()

    @property
    def is_dev_mode(self) -> bool:
        return _is_dev_mode()
