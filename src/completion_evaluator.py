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
