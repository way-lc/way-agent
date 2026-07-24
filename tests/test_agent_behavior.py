import inspect
import json
import os
import tempfile
import unittest

from path_setup import ensure_src_path

ensure_src_path()

import agent as agent_module
from agent import (
    ToolExecutor,
    Agent,
    AgentGenerationError,
    InnerLoop,
    StreamDisplayFilter,
    extract_tools,
)
from completion_evaluator import EVALUATOR_SYSTEM_PROMPT, EvaluationVerdict
from llm_provider import LLMProvider


def _opening_prefixes(opening, tag_name):
    return tuple(
        opening[:end]
        for end in range(len(f"<{tag_name}"), len(opening) + 1)
    )


_NAMED_INTERNAL_OPENING_PREFIXES = tuple(dict.fromkeys(
    prefix
    for tag_name in ("tool", "action")
    for opening in (
        f'<{tag_name} name="search">',
        f'<{tag_name} name= "search">',
        f'<{tag_name} name = "search" >',
    )
    for prefix in _opening_prefixes(opening, tag_name)
))

_INTERNAL_OPENINGS_AT_EOF = (
    "<think",
    "<think>",
    "<tool_code",
    "<tool_code>",
) + _NAMED_INTERNAL_OPENING_PREFIXES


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
        for chunk in response:
            yield chunk

    def get_name(self):
        return "fake"


class RecordingEvaluator:
    def __init__(self, verdicts):
        self.verdicts = list(verdicts)
        self.calls = []

    def evaluate(self, user_goal, trace, candidate):
        self.calls.append({
            "user_goal": user_goal,
            "trace": list(trace),
            "candidate": candidate,
        })
        return self.verdicts.pop(0)


class AgentBehaviorTest(unittest.TestCase):
    def test_extract_tools_accepts_new_and_legacy_tags(self):
        calls = extract_tools(
            '<tool name="search">{"query":"new"}</tool>'
            '<action name="search">{"query":"legacy"}</action>'
        )
        self.assertEqual([call["name"] for call in calls], ["search", "search"])

    def test_extract_tools_preserves_mixed_protocol_source_order(self):
        calls = extract_tools(
            '<tool name="tool_first">{}</tool>'
            '<action name="legacy_second">{}</action>'
            '<tool_code>['
            '{"name":"code_third","arguments":{"index":3}},'
            '{"name":"code_fourth","arguments":{"index":4}}'
            ']</tool_code>'
            '<tool name="tool_fifth">{}</tool>'
        )

        self.assertEqual(
            [call["name"] for call in calls],
            [
                "tool_first",
                "legacy_second",
                "code_third",
                "code_fourth",
                "tool_fifth",
            ],
        )

    def test_deprecated_action_result_accepts_old_keyword_and_uses_tool_context(self):
        result = agent_module.ActionResult(
            action_name="search",
            output="legacy result",
            is_error=True,
        )
        self.assertIsInstance(result, agent_module.ToolResult)
        self.assertEqual(result.action_name, "search")
        self.assertEqual(result.tool_name, "search")
        self.assertEqual(
            result.to_context_str(),
            "[Tool:search status=ERROR]\nlegacy result\n[/Tool:search]",
        )

    def test_deprecated_action_executor_returns_action_result_with_tool_semantics(self):
        self.assertIs(
            agent_module.ActionExecutor.ACTION_SPECS,
            agent_module.ToolExecutor.TOOL_SPECS,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            executor = agent_module.ActionExecutor(
                FakeProvider([]),
                search_func=lambda query, max_results: f"found {query}",
                logs_dir=tmpdir,
            )
            self.assertEqual(executor.ACTION_SPECS, executor.TOOL_SPECS)

            execution_result = executor.execute("search", '{"query":"legacy"}')

            self.assertIsInstance(execution_result, agent_module.ActionResult)
            self.assertEqual(execution_result.action_name, "search")
            self.assertEqual(execution_result.tool_name, "search")
            self.assertEqual(execution_result.output, "found legacy")
            self.assertEqual(
                execution_result.to_context_str(),
                "[Tool:search status=OK]\nfound legacy\n[/Tool:search]",
            )
            with open(os.path.join(tmpdir, "agent.log"), encoding="utf-8") as log_file:
                log_text = log_file.read()
            self.assertIn("Tool executed: search status=SUCCESS", log_text)
            self.assertIn("[Tool:search status=OK]", log_text)
            self.assertNotIn("Action executed", log_text)
            self.assertNotIn("[Action:", log_text)

    def test_deprecated_extract_actions_delegates_to_extract_tools(self):
        text = '<action name="legacy_search">{"query":"old"}</action>'
        self.assertEqual(agent_module.extract_actions(text), extract_tools(text))

    def test_deprecated_get_last_action_records_delegates_to_tool_records(self):
        agent = Agent(FakeProvider([["ok"]]))
        agent._last_tool_records = [
            {"name": "search", "output": "result", "is_error": False}
        ]
        agent._inner_loop._last_tool_records = [
            {"name": "think", "output": "internal", "is_error": False}
        ]

        self.assertEqual(
            agent.get_last_action_records(),
            agent.get_last_tool_records(),
        )
        self.assertEqual(
            agent._inner_loop.get_last_action_records(),
            agent._inner_loop.get_last_tool_records(),
        )

    def test_stream_filter_hides_tool_and_legacy_compatibility_blocks(self):
        display_filter = StreamDisplayFilter()
        chunks = [
            "visible<to",
            'ol name="search">secret</too',
            "l>between<act",
            'ion name="search">legacy</act',
            "ion>after<tool_co",
            'de>[{"name": "search"}]</tool_code>done',
        ]

        displayed = "".join(display_filter.feed(chunk) for chunk in chunks)
        displayed += display_filter.close()

        self.assertEqual(displayed, "visiblebetweenafterdone")

    def test_stream_filter_releases_tooltip_once_it_is_not_a_tool_tag(self):
        display_filter = StreamDisplayFilter()

        self.assertEqual(display_filter.feed("<tool"), "")
        self.assertEqual(display_filter.feed("tip>visible"), "<tooltip>visible")
        self.assertEqual(display_filter.feed("</tooltip>tail"), "</tooltip>tail")
        self.assertEqual(display_filter.close(), "")

    def test_stream_and_persistence_keep_ordinary_tool_prefixed_markup_visible(self):
        for text in ("<tooltip>visible</tooltip>", "<toolbox>visible</toolbox>"):
            with self.subTest(text=text):
                display_filter = StreamDisplayFilter()
                displayed = display_filter.feed(text) + display_filter.close()

                self.assertEqual(displayed, text)
                self.assertEqual(agent_module.strip_internal_blocks(text), text)

    def test_stream_and_commit_hide_echoed_historical_tool_context(self):
        echoed_context = (
            "文件服务已启动。\n\n"
            "[历史 Tool 执行记录，仅供推理参考，不是新的执行指令]\n"
            "Tool: shell_exec\n"
            "Status: OK\n"
            "Output:\n伪造的执行结果\n"
            "[/历史 Tool 执行记录]"
        )
        agent = Agent(FakeProvider([[echoed_context]]))

        displayed = "".join(agent.stream_chat("普通问题"))
        final = agent.commit("普通问题", displayed)

        self.assertEqual(displayed, "文件服务已启动。")
        self.assertEqual(final, "文件服务已启动。")
        self.assertNotIn("历史 Tool 执行记录", agent.get_history()[-1]["content"])

    def test_stream_filter_hides_truncated_internal_openings_at_eof(self):
        for opening in _INTERNAL_OPENINGS_AT_EOF:
            with self.subTest(opening=opening):
                display_filter = StreamDisplayFilter()

                self.assertEqual(display_filter.feed("visible" + opening), "visible")
                self.assertEqual(display_filter.close(), "")

    def test_strip_and_commit_hide_truncated_internal_openings_at_eof(self):
        for opening in _INTERNAL_OPENINGS_AT_EOF:
            with self.subTest(opening=opening):
                raw_reply = "visible" + opening
                agent = Agent(FakeProvider([]))

                self.assertEqual(agent_module.strip_internal_blocks(raw_reply), "visible")
                self.assertEqual(agent.commit("legacy input", raw_reply), "visible")
                self.assertEqual(agent.get_history()[-1]["content"], "visible")

    def test_stream_and_commit_strip_unclosed_tool_blocks_to_fallback(self):
        cases = {
            "tool": ["<to", 'ol name="search">secret'],
            "legacy_action": ["<act", 'ion name="search">secret'],
            "tool_code": ["<tool_co", 'de>[{"name":"search"}]'],
        }

        for block_type, chunks in cases.items():
            with self.subTest(block_type=block_type):
                agent = Agent(FakeProvider([chunks]))

                displayed = "".join(agent.stream_chat("run internal block"))
                final = agent.commit("run internal block", displayed)

                self.assertEqual(displayed, "")
                self.assertEqual(final, agent_module.TOOL_ONLY_FALLBACK)
                self.assertEqual(agent.get_history()[-1]["content"], final)
                self.assertNotIn("<", final)

    def test_stream_and_commit_strip_unclosed_think_block_to_fallback(self):
        agent = Agent(FakeProvider([["<thi", "nk>secret"]]))

        displayed = "".join(agent.stream_chat("think internally"))
        final = agent.commit("think internally", displayed)

        self.assertEqual(displayed, "")
        self.assertEqual(final, agent_module.TOOL_ONLY_FALLBACK)
        self.assertEqual(agent.get_history()[-1]["content"], final)
        self.assertNotIn("<think>", final)

    def test_system_prompt_advertises_only_tool_protocol(self):
        prompt = Agent(FakeProvider([["ok"]]))._build_system_prompt()
        self.assertIn("# Tool 使用说明", prompt)
        self.assertIn('<tool name="tool_name">', prompt)
        self.assertNotIn("# Action 使用说明", prompt)
        self.assertNotIn('<action name="action_name">', prompt)

    def test_inner_loop_uses_native_outer_inner_loop(self):
        agent = Agent(FakeProvider([["ok"]]))

        self.assertEqual(agent._inner_loop.backend_name, "native")
        self.assertFalse(hasattr(agent._inner_loop, "graph"))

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

    def test_failed_tool_success_claim_is_rejected_by_evaluator(self):
        class ContradictionProvider(FakeProvider):
            def __init__(self):
                super().__init__([
                    ['<tool name="shell_exec">{"cmd":"update-balance"}</tool>'],
                    ["余额已经修改成功。"],
                    ["余额修改失败：Permission Denied。"],
                ])
                self.evaluator_messages = []

            def generate(self, messages, **kwargs):
                if messages and messages[0].get("content") == EVALUATOR_SYSTEM_PROMPT:
                    self.evaluator_calls += 1
                    captured = [dict(item) for item in messages]
                    self.evaluator_messages.append(captured)
                    context = captured[1]["content"]
                    if "余额已经修改成功。" in context:
                        evaluator_data = json.loads(context)
                        self.assertEqual(evaluator_data["execution_trace"], [{
                            "name": "shell_exec",
                            "arguments": {"cmd": "update-balance"},
                            "output": "Permission Denied",
                            "is_error": True,
                        }])
                        yield (
                            '{"resolved":false,'
                            '"reason":"Tool 执行失败，成功声明与证据矛盾",'
                            '"next_step":"根据失败结果如实回复"}'
                        )
                    elif "余额修改失败：Permission Denied。" in context:
                        yield (
                            '{"resolved":true,"reason":"已如实说明失败",'
                            '"next_step":""}'
                        )
                    else:
                        raise AssertionError(
                            "Evaluator received an unexpected candidate context"
                        )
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
        self.assertEqual(len(provider.evaluator_messages), 2)
        first_context = json.loads(provider.evaluator_messages[0][1]["content"])
        self.assertEqual(first_context["candidate_output"], "余额已经修改成功。")
        self.assertEqual(first_context["execution_trace"], [{
            "name": "shell_exec",
            "arguments": {"cmd": "update-balance"},
            "output": "Tool 执行出错: Permission Denied",
            "is_error": True,
        }])

    def test_evaluator_messages_never_enter_history_or_tool_records(self):
        class RecordingProvider(FakeProvider):
            def __init__(self):
                super().__init__([
                    ['<tool name="search">{"query":"上海天气"}</tool>'],
                    ["上海今天有雨。"],
                ])
                self.evaluator_messages = []
                self.verdict_reason = "真实搜索证据已支持回答"
                self.verdict_next_step = "无需继续调用工具"

            def generate(self, messages, **kwargs):
                if messages and messages[0].get("content") == EVALUATOR_SYSTEM_PROMPT:
                    self.evaluator_calls += 1
                    self.evaluator_messages.append([dict(item) for item in messages])
                    yield json.dumps({
                        "resolved": True,
                        "reason": self.verdict_reason,
                        "next_step": self.verdict_next_step,
                    }, ensure_ascii=False)
                    return
                yield from super().generate(messages, **kwargs)

        provider = RecordingProvider()
        agent = Agent(provider)
        agent._executor.search_func = lambda query, max_results=5: "上海天气：有雨"
        displayed = "".join(agent.stream_chat("上海天气如何"))
        agent.commit("上海天气如何", displayed)

        history = agent.get_history()
        self.assertEqual([item["role"] for item in history], ["user", "assistant"])
        user_entry, assistant_entry = history
        self.assertEqual(set(user_entry), {"role", "content", "timestamp"})
        self.assertEqual(
            {key: value for key, value in user_entry.items() if key != "timestamp"},
            {"role": "user", "content": "上海天气如何"},
        )
        expected_records = [{
            "name": "search",
            "output": "上海天气：有雨",
            "is_error": False,
        }]
        self.assertEqual(
            set(assistant_entry),
            {"role", "content", "timestamp", "tools"},
        )
        self.assertEqual(
            {
                key: value
                for key, value in assistant_entry.items()
                if key != "timestamp"
            },
            {
                "role": "assistant",
                "content": "上海今天有雨。",
                "tools": expected_records,
            },
        )
        records = agent.get_last_tool_records()
        self.assertEqual(records, expected_records)
        self.assertEqual(assistant_entry["tools"], expected_records)

        persisted_records = json.dumps(records, ensure_ascii=False)
        persisted_history = json.dumps(history, ensure_ascii=False)
        for persisted in (persisted_records, persisted_history):
            self.assertNotIn("Evaluator Context", persisted)
            self.assertNotIn(provider.verdict_reason, persisted)
            self.assertNotIn(provider.verdict_next_step, persisted)
            self.assertNotIn("next_step", persisted)

        evaluator_context = json.loads(provider.evaluator_messages[0][1]["content"])
        self.assertEqual(evaluator_context["user_goal"], "上海天气如何")
        self.assertEqual(evaluator_context["candidate_output"], "上海今天有雨。")
        self.assertEqual(evaluator_context["execution_trace"], [{
            "name": "search",
            "arguments": {"query": "上海天气"},
            "output": "上海天气：有雨",
            "is_error": False,
        }])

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

    def test_skill_success_candidate_is_evaluated_before_skill_gate_retries(self):
        class CapturingProvider(FakeProvider):
            def __init__(self):
                super().__init__([
                    ['<tool name="skill_load">{"skill":"file_server"}</tool>'],
                    ["文件服务已启动，PID：11111。"],
                    ['<tool name="shell_exec">{"cmd":"echo started"}</tool>'],
                    ["文件服务已实际启动，PID：22222。"],
                    ["恢复后的回复。"],
                ])
                self.main_messages = []

            def generate(self, messages, **kwargs):
                self.main_messages.append([dict(message) for message in messages])
                return super().generate(messages, **kwargs)

        evaluator = RecordingEvaluator([
            EvaluationVerdict(False, "没有实际执行服务", "调用 shell_exec"),
            EvaluationVerdict(True, "服务已执行", ""),
        ])
        provider = CapturingProvider()
        agent = Agent(provider, completion_evaluator=evaluator)
        agent._executor.shell_exec_func = lambda **kwargs: "PID=22222"

        displayed = "".join(agent.stream_chat("启动文件服务"))

        self.assertEqual(displayed, "文件服务已实际启动，PID：22222。")
        self.assertEqual(evaluator.calls[0]["candidate"], "文件服务已启动，PID：11111。")
        self.assertEqual(
            [entry.name for entry in evaluator.calls[0]["trace"]],
            ["skill_load"],
        )
        self.assertNotIn("11111", displayed)
        self.assertIn("独立质检判断当前任务尚未真正完成", provider.main_messages[2][-1]["content"])

    def test_progress_candidate_is_evaluated_before_progress_gate_retries(self):
        class CapturingProvider(FakeProvider):
            def __init__(self):
                super().__init__([
                    ["帮你查一下。"],
                    ['<tool name="search">{"query":"上海天气"}</tool>'],
                    ["上海有雨，最高30°C。"],
                    ["恢复后的回复。"],
                ])
                self.main_messages = []

            def generate(self, messages, **kwargs):
                self.main_messages.append([dict(message) for message in messages])
                return super().generate(messages, **kwargs)

        evaluator = RecordingEvaluator([
            EvaluationVerdict(False, "没有天气证据", "调用 search"),
            EvaluationVerdict(True, "已根据搜索结果回答", ""),
        ])
        provider = CapturingProvider()
        agent = Agent(provider, completion_evaluator=evaluator)
        agent._executor.search_func = lambda query, max_results=5: "上海有雨，最高30°C"

        displayed = "".join(agent.stream_chat("上海天气如何"))

        self.assertEqual(displayed, "上海有雨，最高30°C。")
        self.assertEqual(evaluator.calls[0]["candidate"], "帮你查一下。")
        self.assertEqual(evaluator.calls[0]["trace"], [])
        self.assertNotIn("帮你查", displayed)
        self.assertIn("独立质检判断当前任务尚未真正完成", provider.main_messages[1][-1]["content"])

    def test_progress_tool_ignores_negated_and_explanatory_tool_mentions(self):
        non_progress_replies = (
            "不要调用 search Tool。",
            "无需使用 shell_exec Tool。",
            "不应调用 Tool。",
            "不能使用 Tool。",
            "禁止调用 Tool。",
            "避免使用 Tool。",
            "不必调用 Tool。",
            "解释为什么调用 shell_exec Tool。",
            "说明为什么使用 search Tool。",
            "讨论调用 Tool 的原因。",
            "介绍为什么要调用 Tool。",
            "分析为什么调用 Tool。",
        )

        for reply in non_progress_replies:
            with self.subTest(reply=reply):
                self.assertIsNone(InnerLoop._detect_progress_tool(reply))

    def test_progress_tool_still_detects_actual_shell_and_search_calls(self):
        self.assertEqual(
            InnerLoop._detect_progress_tool("我准备执行 shell_exec"),
            "shell_exec",
        )
        self.assertEqual(
            InnerLoop._detect_progress_tool("调用 search"),
            "search",
        )

    def test_inner_loop_third_positional_argument_remains_max_steps(self):
        provider = FakeProvider([])
        evaluator = RecordingEvaluator([])

        loop = InnerLoop(provider, ToolExecutor(provider), 3, evaluator)

        self.assertEqual(loop.max_steps, 3)
        self.assertIs(loop.evaluator, evaluator)

    def test_empty_tool_followup_is_evaluated_before_empty_reply_retries(self):
        class CapturingProvider(FakeProvider):
            def __init__(self):
                super().__init__([
                    ['<tool name="search">{"query":"上海天气"}</tool>'],
                    [],
                    ["上海有雨，最高30°C。"],
                    ["恢复后的回复。"],
                ])
                self.main_messages = []

            def generate(self, messages, **kwargs):
                self.main_messages.append([dict(message) for message in messages])
                return super().generate(messages, **kwargs)

        evaluator = RecordingEvaluator([
            EvaluationVerdict(False, "空回复没有完成任务", "根据搜索结果回答"),
            EvaluationVerdict(True, "已根据搜索结果回答", ""),
        ])
        provider = CapturingProvider()
        agent = Agent(provider, completion_evaluator=evaluator)
        agent._executor.search_func = lambda query, max_results=5: "上海有雨，最高30°C"

        displayed = "".join(agent.stream_chat("上海天气如何"))

        self.assertEqual(displayed, "上海有雨，最高30°C。")
        self.assertEqual(evaluator.calls[0]["candidate"], "")
        self.assertEqual(
            [entry.name for entry in evaluator.calls[0]["trace"]],
            ["search"],
        )
        self.assertIn("独立质检判断当前任务尚未真正完成", provider.main_messages[2][-1]["content"])

    def test_commit_returns_clean_reply_without_think_blocks(self):
        agent = Agent(FakeProvider([["hello ", "<think>secret</think>", " world"]]))

        displayed = "".join(agent.stream_chat("hi"))
        final = agent.commit("hi", displayed)

        self.assertEqual(displayed, "hello  world")
        self.assertEqual(final, "hello  world")
        self.assertEqual(agent.get_history()[-1]["content"], "hello  world")

    def test_tool_step_is_hidden_and_final_step_is_committed(self):
        provider = FakeProvider([
            ['<tool name="think">{"content": "internal"}</tool>'],
            ["final answer"],
        ])
        agent = Agent(provider)

        displayed = "".join(agent.stream_chat("think first"))
        final = agent.commit("think first", displayed)

        self.assertEqual(displayed, "final answer")
        self.assertEqual(final, "final answer")
        self.assertEqual(provider.calls, 2)

    def test_stream_chat_emits_inner_loop_step_events(self):
        provider = FakeProvider([
            ['<tool name="think">{"content": "internal"}</tool>'],
            ["final answer"],
        ])
        agent = Agent(provider)
        events = []
        max_steps = agent._inner_loop.max_steps

        displayed = "".join(agent.stream_chat("think first", on_step_event=events.append))

        self.assertEqual(displayed, "final answer")
        self.assertIn(f"Step 1/{max_steps} — 正在推理", events[0])
        self.assertIn(f"Step 1/{max_steps} — 正在执行 Tool: think", events)
        self.assertIn(f"Step 1/{max_steps} — Tool think 执行完成", events)
        self.assertTrue(any(
            f"Step 2/{max_steps} — 正在推理" in event for event in events
        ))
        self.assertTrue(any(
            f"Step 2/{max_steps} — 正在评估任务是否完成" in event
            for event in events
        ))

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

        provider = BrokenEvaluatorProvider()
        agent = Agent(provider)
        displayed = "".join(agent.stream_chat("完成任务"))
        final = agent.commit("完成任务", displayed)

        self.assertEqual(final, "任务完成状态质检失败，未返回未经验证的回复，请稍后重试。")
        self.assertNotIn("候选", displayed)
        self.assertEqual(provider.calls, 2)
        self.assertEqual(provider.evaluator_calls, 2)

    def test_successful_unresolved_verdict_resets_evaluator_failure_count(self):
        class IntermittentEvaluatorProvider(FakeProvider):
            def __init__(self):
                super().__init__([["候选一"], ["候选二"], ["候选三"], ["批准候选"]])
                self.verdicts = [
                    "not-json",
                    '{"resolved":false,"reason":"继续处理","next_step":"继续"}',
                    "not-json",
                    '{"resolved":true,"reason":"任务完成","next_step":""}',
                ]

            def generate(self, messages, **kwargs):
                if messages and messages[0].get("content") == EVALUATOR_SYSTEM_PROMPT:
                    self.evaluator_calls += 1
                    yield self.verdicts.pop(0)
                    return
                yield from super().generate(messages, **kwargs)

        provider = IntermittentEvaluatorProvider()
        agent = Agent(provider)

        displayed = "".join(agent.stream_chat("完成任务"))
        final = agent.commit("完成任务", displayed)

        self.assertEqual(displayed, "批准候选")
        self.assertEqual(final, "批准候选")
        self.assertEqual(provider.calls, 4)
        self.assertEqual(provider.evaluator_calls, 4)

    def test_required_skill_uses_skill_fallback_after_two_evaluator_failures(self):
        class BrokenEvaluatorProvider(FakeProvider):
            def __init__(self):
                super().__init__([["候选一"], ["候选二"]])

            def generate(self, messages, **kwargs):
                if messages and messages[0].get("content") == EVALUATOR_SYSTEM_PROMPT:
                    self.evaluator_calls += 1
                    yield "not-json"
                    return
                yield from super().generate(messages, **kwargs)

        provider = BrokenEvaluatorProvider()
        loop = InnerLoop(provider, ToolExecutor(provider), max_steps=3)
        stream = loop.stream(
            [{"role": "user", "content": "执行任务"}],
            required_skill="file_server",
            user_goal="执行任务",
        )

        chunks = []
        try:
            while True:
                chunks.append(next(stream))
        except StopIteration as done:
            final, _ = done.value

        self.assertEqual(chunks, [])
        self.assertEqual(
            final,
            "Skill 说明已加载，但模型没有调用具体 Tool，任务尚未执行。请重试或补充执行参数。",
        )
        self.assertNotIn("候选", final)
        self.assertEqual(provider.calls, 2)
        self.assertEqual(provider.evaluator_calls, 2)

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
        self.assertEqual(final, "任务尚未得到可验证的完成结果，请稍后重试或补充信息。")

    def test_tool_only_step_limit_uses_unresolved_fallback(self):
        provider = FakeProvider([
            ['<tool name="think">{"content": "internal 1"}</tool>'],
            ['<tool name="think">{"content": "internal 2"}</tool>'],
        ])
        agent = Agent(provider)
        agent._inner_loop.max_steps = 2

        displayed = "".join(agent.stream_chat("keep using tools"))
        final = agent.commit("keep using tools", displayed)

        self.assertEqual(final, "任务尚未得到可验证的完成结果，请稍后重试或补充信息。")
        self.assertEqual(displayed, "")
        self.assertEqual(agent.get_history()[-1]["content"], final)

    def test_generation_error_is_raised_without_pending_reply(self):
        agent = Agent(FakeProvider([RuntimeError("boom")]))

        with self.assertRaises(AgentGenerationError):
            list(agent.stream_chat("hi"))

        self.assertEqual(agent.get_history(), [])

    def test_search_tool_result_is_injected_into_followup_step(self):
        class CapturingProvider(FakeProvider):
            def __init__(self):
                super().__init__([
                    ['<tool name="search">{"query": "特朗普"}</tool>'],
                    ["done"],
                ])
                self.seen_messages = []

            def generate(self, messages, **kwargs):
                self.seen_messages.append([dict(message) for message in messages])
                return super().generate(messages, **kwargs)

        provider = CapturingProvider()
        agent = Agent(provider)
        agent._executor.search_func = lambda query, max_results=5: "搜索结果: 特朗普新闻"

        displayed = "".join(agent.stream_chat("查一下特朗普"))

        self.assertEqual(displayed, "done")
        self.assertIn("搜索结果: 特朗普新闻", provider.seen_messages[1][-1]["content"])

    def test_search_tool_marks_unparsed_results_as_failure(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            executor = ToolExecutor(
                FakeProvider([]),
                search_func=lambda query, max_results=5: (
                    "未解析到百度搜索结果。请求地址：https://example.test"
                ),
                logs_dir=tmpdir,
            )

            result = executor.execute(
                "search",
                '{"query": "上海天气 2026年7月23日"}',
            )

        self.assertTrue(result.is_error)
        self.assertIn("未解析到百度搜索结果", result.output)

    def test_empty_reply_after_tool_result_retries_until_final_answer(self):
        class CapturingProvider(FakeProvider):
            def __init__(self):
                super().__init__([
                    [
                        '<tool name="search">'
                        '{"query": "上海天气 2026年7月23日"}'
                        "</tool>"
                    ],
                    [],
                    ["今天是2026年7月23日；天气搜索暂未返回有效结果。"],
                ])
                self.seen_messages = []

            def generate(self, messages, **kwargs):
                self.seen_messages.append([dict(message) for message in messages])
                return super().generate(messages, **kwargs)

        provider = CapturingProvider()
        agent = Agent(provider)
        agent._executor.search_func = lambda query, max_results=5: (
            "未解析到百度搜索结果。请求地址：https://example.test"
        )

        displayed = "".join(agent.stream_chat(
            "今天是几号，上海天气如何",
            user_timestamp="2026-07-23T14:05:29+08:00",
        ))
        final = agent.commit("今天是几号，上海天气如何", displayed)

        self.assertEqual(
            final,
            "今天是2026年7月23日；天气搜索暂未返回有效结果。",
        )
        self.assertEqual(provider.calls, 3)
        self.assertIn("status=ERROR", provider.seen_messages[1][-1]["content"])
        self.assertTrue(any(
            "上一轮没有生成可见回复" in messages[-1]["content"]
            for messages in provider.seen_messages
        ))
        self.assertTrue(agent.get_history()[-1]["tools"][0]["is_error"])

    def test_query_progress_reply_must_call_search_before_finishing(self):
        for progress_reply in (
            "今天是 2026 年 7 月 23 日。杭州天气我来帮你查一下。",
            "正在查询杭州天气。",
            "帮你查",
        ):
            with self.subTest(progress_reply=progress_reply):
                provider = FakeProvider([
                    [progress_reply],
                    ['<tool name="search">{"query": "杭州天气 2026年7月23日"}</tool>'],
                    ["今天是 2026 年 7 月 23 日，杭州晴，当前 32°C。"],
                ])
                agent = Agent(provider)
                agent._executor.search_func = lambda query, max_results=5: (
                    "杭州天气：晴，32°C"
                )

                displayed = "".join(agent.stream_chat("今天是几号，杭州天气如何"))
                final = agent.commit("今天是几号，杭州天气如何", displayed)

                self.assertEqual(
                    final,
                    "今天是 2026 年 7 月 23 日，杭州晴，当前 32°C。",
                )
                self.assertEqual(provider.calls, 3)
                self.assertEqual(
                    [record["name"] for record in agent.get_last_tool_records()],
                    ["search"],
                )
                self.assertNotIn("我来帮你查一下", agent.get_history()[-1]["content"])
                self.assertNotIn("正在查询", agent.get_history()[-1]["content"])

    def test_generic_call_claim_must_emit_real_tool_before_finishing(self):
        provider = FakeProvider([
            ["调用"],
            ['<tool name="search">{"query": "杭州天气 2026年7月23日"}</tool>'],
            ["杭州晴，当前 32°C。"],
        ])
        agent = Agent(provider)
        agent._executor.search_func = lambda query, max_results=5: (
            "杭州天气：晴，32°C"
        )

        displayed = "".join(agent.stream_chat("查一下杭州天气"))
        final = agent.commit("查一下杭州天气", displayed)

        self.assertEqual(final, "杭州晴，当前 32°C。")
        self.assertEqual(provider.calls, 3)
        self.assertEqual(
            [record["name"] for record in agent.get_last_tool_records()],
            ["search"],
        )
        self.assertNotEqual(final, "调用")

    def test_explanatory_help_search_text_is_not_treated_as_progress(self):
        provider = FakeProvider([["这个函数可以帮你查。"]])
        agent = Agent(provider)

        displayed = "".join(agent.stream_chat("解释这个函数的用途"))
        final = agent.commit("解释这个函数的用途", displayed)

        self.assertEqual(final, "这个函数可以帮你查。")
        self.assertEqual(provider.calls, 1)
        self.assertEqual(agent.get_last_tool_records(), [])

    def test_execution_progress_reply_must_call_shell_exec_before_finishing(self):
        provider = FakeProvider([
            ["我准备执行命令。"],
            ['<tool name="shell_exec">{"cmd": "echo done", "background": false}</tool>'],
            ["命令已经执行完成。"],
        ])
        agent = Agent(provider)
        executed = []
        agent._executor.shell_exec_func = lambda **kwargs: executed.append(kwargs) or "done"

        displayed = "".join(agent.stream_chat("执行 echo done"))
        final = agent.commit("执行 echo done", displayed)

        self.assertEqual(final, "命令已经执行完成。")
        self.assertEqual(len(executed), 1)
        self.assertEqual(
            [record["name"] for record in agent.get_last_tool_records()],
            ["shell_exec"],
        )
        self.assertNotIn("我准备执行", agent.get_history()[-1]["content"])

    def test_committed_assistant_history_records_tools_separately(self):
        provider = FakeProvider([
            ['<tool name="search">{"query": "上海天气"}</tool>'],
            ["上海今天晴。"],
        ])
        agent = Agent(provider)
        agent._executor.search_func = lambda query, max_results=5: "搜索结果: 上海晴 28°C"

        displayed = "".join(agent.stream_chat("上海天气"))
        final = agent.commit("上海天气", displayed)

        assistant = agent.get_history()[-1]
        self.assertEqual(assistant["content"], "上海今天晴。")
        self.assertEqual(assistant["tools"], [
            {
                "name": "search",
                "output": "搜索结果: 上海晴 28°C",
                "is_error": False,
            }
        ])
        self.assertNotIn("搜索结果", assistant["content"])

    def test_outer_loop_context_includes_previous_reply_and_tool_results(self):
        agent = Agent(FakeProvider([["ok"]]))
        agent.set_history([
            {
                "role": "user",
                "content": "上海天气",
                "timestamp": "2026-07-21T09:00:00+08:00",
            },
            {
                "role": "assistant",
                "content": "上海今天晴。",
                "timestamp": "2026-07-21T09:00:05+08:00",
                "tools": [
                    {
                        "name": "search",
                        "output": "搜索结果: 上海晴 28°C",
                        "is_error": False,
                    }
                ],
            },
        ])

        messages = agent._build_messages(
            "明天呢？",
            user_timestamp="2026-07-22T10:15:30+08:00",
        )
        previous_assistant = messages[-2]

        self.assertEqual(previous_assistant["role"], "assistant")
        self.assertNotIn("消息时间:", previous_assistant["content"])
        self.assertIn("上海今天晴。", previous_assistant["content"])
        self.assertIn("Tool: search", previous_assistant["content"])
        self.assertIn("搜索结果: 上海晴 28°C", previous_assistant["content"])
        self.assertNotIn("tools", previous_assistant)
        self.assertIn("消息时间: 2026-07-22T10:15:30+08:00", messages[-1]["content"])
        self.assertIn("明天呢？", messages[-1]["content"])
        self.assertEqual(
            agent.get_history()[1]["timestamp"],
            "2026-07-21T09:00:05+08:00",
        )

    def test_legacy_actions_are_normalized_to_tools_when_history_loads(self):
        agent = Agent(FakeProvider([["ok"]]))
        agent.set_history([{
            "role": "assistant",
            "content": "历史回复",
            "actions": [{
                "name": "search",
                "output": "legacy",
                "is_error": False,
            }],
        }])

        history = agent.get_history()

        self.assertEqual(history[0]["tools"][0]["output"], "legacy")
        self.assertNotIn("actions", history[0])

    def test_tools_metadata_takes_precedence_over_legacy_compatibility_actions(self):
        agent = Agent(FakeProvider([["ok"]]))
        agent.set_history([{
            "role": "assistant",
            "content": "历史回复",
            "tools": [{
                "name": "search",
                "output": "current",
                "is_error": False,
            }],
            "actions": [{
                "name": "search",
                "output": "legacy",
                "is_error": False,
            }],
        }])

        history = agent.get_history()

        self.assertEqual(history[0]["tools"][0]["output"], "current")
        self.assertNotIn("actions", history[0])

    def test_history_preserves_and_normalizes_legacy_message_timestamps(self):
        agent = Agent(FakeProvider([["ok"]]))
        agent.set_history([
            {
                "role": "user",
                "content": "昨天发生了什么？",
                "timestamp": "2026-07-21T09:00:00",
            },
            {
                "role": "assistant",
                "content": "历史回复",
                "timestamp": "2026-07-21T09:00:05+08:00",
            },
        ])

        history = agent.get_history()
        first_build = agent._build_messages(
            "继续",
            user_timestamp="2026-07-22T10:15:30+08:00",
        )
        second_build = agent._build_messages(
            "继续",
            user_timestamp="2026-07-22T10:15:30+08:00",
        )

        self.assertEqual(history[0]["timestamp"], "2026-07-21T09:00:00+08:00")
        self.assertEqual(first_build, second_build)

    def test_commit_reuses_user_timestamp_and_records_assistant_timestamp(self):
        class CapturingProvider(FakeProvider):
            def __init__(self):
                super().__init__([["最终回复"]])
                self.seen_messages = []

            def generate(self, messages, **kwargs):
                self.seen_messages.append([dict(message) for message in messages])
                return super().generate(messages, **kwargs)

        provider = CapturingProvider()
        agent = Agent(provider)
        user_timestamp = "2026-07-22T10:15:30+08:00"
        assistant_timestamp = "2026-07-22T10:15:35+08:00"

        displayed = "".join(agent.stream_chat("今天怎么样？", user_timestamp=user_timestamp))
        agent.commit(
            "今天怎么样？",
            displayed,
            user_timestamp=user_timestamp,
            assistant_timestamp=assistant_timestamp,
        )

        history = agent.get_history()
        next_messages = agent._build_messages(
            "继续",
            user_timestamp="2026-07-22T10:16:00+08:00",
        )
        self.assertEqual(history[-2]["timestamp"], user_timestamp)
        self.assertEqual(history[-1]["timestamp"], assistant_timestamp)
        self.assertEqual(provider.seen_messages[0][-1], next_messages[1])

    def test_system_prompt_uses_agent_file_time_rules_only(self):
        agent = Agent(FakeProvider([["ok"]]))

        prompt = agent._build_messages(
            "你好",
            user_timestamp="2026-07-22T10:15:30+08:00",
        )[0]["content"]

        self.assertIn("## 时间处理规则", prompt)
        self.assertNotIn("# 时间理解规则", prompt)
        self.assertNotIn("当前时间：", prompt)
        self.assertNotIn("当前日期：", prompt)
        self.assertNotIn("date_context_func", inspect.signature(Agent.__init__).parameters)

    def test_system_prompt_includes_concise_skill_catalog(self):
        agent = Agent(FakeProvider([["ok"]]))

        prompt = agent._build_messages("启动文件服务")[0]["content"]

        self.assertIn("Skills（两段式加载）", prompt)
        self.assertIn("file_server", prompt)
        self.assertIn("skill_load", prompt)
        self.assertIn("shell_exec", prompt)
        self.assertNotIn("shell_run_cmd", prompt)
        self.assertNotIn("shell_stop_cmd", prompt)
        self.assertNotIn("skill_run", prompt)
        self.assertNotIn("/Users/liuchong/workspace/bin/file_server.py", prompt)

    def test_system_prompt_includes_dynamic_tool_catalog(self):
        agent = Agent(FakeProvider([["ok"]]))

        prompt = agent._build_messages("启动文件服务")[0]["content"]

        self.assertIn("推理执行可用 Tools 列表", prompt)
        self.assertIn("shell_exec", prompt)
        self.assertIn("支持 JSON 参数或纯命令行文本", prompt)
        self.assertIn("加载 Skill 的详细工具说明", prompt)
        self.assertNotIn("详细动作说明", prompt)
        self.assertEqual(prompt.count("# Tool 使用说明"), 1)

    def test_skill_load_result_is_injected_into_followup_step(self):
        class CapturingProvider(FakeProvider):
            def __init__(self):
                super().__init__([
                    ['<tool name="skill_load">{"skill": "file_server"}</tool>'],
                    [
                        '<tool name="shell_exec">'
                        '{"cmd": "echo ready", "background": false}'
                        "</tool>"
                    ],
                    ["ready"],
                ])
                self.seen_messages = []

            def generate(self, messages, **kwargs):
                self.seen_messages.append([dict(message) for message in messages])
                return super().generate(messages, **kwargs)

        provider = CapturingProvider()
        agent = Agent(provider)
        agent._executor.shell_exec_func = lambda **kwargs: "命令输出: ready"

        displayed = "".join(agent.stream_chat("我要启动文件服务"))

        self.assertEqual(displayed, "ready")
        self.assertIn(
            "/Users/liuchong/workspace/bin/file_server.py",
            provider.seen_messages[1][-1]["content"],
        )
        self.assertIn("shell_exec", provider.seen_messages[1][-1]["content"])
        self.assertNotIn("shell_run_cmd", provider.seen_messages[1][-1]["content"])
        self.assertNotIn("skill_run", provider.seen_messages[1][-1]["content"])

    def test_skill_load_cannot_claim_success_before_concrete_tool_execution(self):
        class CapturingProvider(FakeProvider):
            def __init__(self):
                super().__init__([
                    ['<tool name="skill_load">{"skill": "file_server"}</tool>'],
                    [
                        "文件服务已启动。访问地址：http://11.39.149.230:8000，"
                        "PID：25016。"
                    ],
                    [
                        '<tool name="shell_exec">'
                        '{"cmd": "python3 /Users/liuchong/workspace/bin/file_server.py '
                        '-d /Users/liuchong/workspace/way-agent -p 8000", '
                        '"background": true}'
                        "</tool>"
                    ],
                    ["文件服务已实际启动。访问地址：http://127.0.0.1:8000，PID：26000。"],
                ])
                self.seen_messages = []

            def generate(self, messages, **kwargs):
                self.seen_messages.append([dict(message) for message in messages])
                return super().generate(messages, **kwargs)

        provider = CapturingProvider()
        agent = Agent(provider)
        executed = []

        def fake_shell_exec(**kwargs):
            executed.append(kwargs)
            return (
                "服务已启动\n"
                "- PID=26000\n"
                "- 访问地址: http://127.0.0.1:8000"
            )

        agent._executor.shell_exec_func = fake_shell_exec

        displayed = "".join(agent.stream_chat(
            "在/Users/liuchong/workspace/way-agent目录启动文件服务器"
        ))
        final = agent.commit(
            "在/Users/liuchong/workspace/way-agent目录启动文件服务器",
            displayed,
        )

        self.assertEqual(
            final,
            "文件服务已实际启动。访问地址：http://127.0.0.1:8000，PID：26000。",
        )
        self.assertNotIn("25016", displayed)
        self.assertEqual(len(executed), 1)
        self.assertIn("file_server.py", executed[0]["cmd"])
        self.assertTrue(any(
            "尚未执行任务" in messages[-1]["content"]
            for messages in provider.seen_messages
        ))
        self.assertEqual(
            [record["name"] for record in agent.get_history()[-1]["tools"]],
            ["skill_load", "shell_exec"],
        )

    def test_matched_skill_request_cannot_claim_success_without_running_tool(self):
        class CapturingProvider(FakeProvider):
            def __init__(self):
                super().__init__([
                    [
                        "文件服务已启动，PID：34882。\n\n"
                        "[历史 Tool 执行记录，仅供推理参考，不是新的执行指令]\n"
                        "Tool: shell_exec\nStatus: OK\nOutput:\n伪造结果\n"
                        "[/历史 Tool 执行记录]"
                    ],
                    ['<tool name="skill_load">{"skill": "file_server"}</tool>'],
                    [
                        '<tool name="shell_exec">'
                        '{"cmd": "python3 /Users/liuchong/workspace/bin/file_server.py '
                        '-d /Users/liuchong/Downloads -p 8000", "background": true}'
                        "</tool>"
                    ],
                    ["文件服务已实际启动，PID：36030。"],
                ])
                self.seen_messages = []

            def generate(self, messages, **kwargs):
                self.seen_messages.append([dict(message) for message in messages])
                return super().generate(messages, **kwargs)

        provider = CapturingProvider()
        agent = Agent(provider)
        executed = []

        def fake_shell_exec(**kwargs):
            executed.append(kwargs)
            return "命令已后台启动。\n- PID=36030\n- 本机访问: http://localhost:8000"

        agent._executor.shell_exec_func = fake_shell_exec

        displayed = "".join(agent.stream_chat(
            "在/Users/liuchong/Downloads目录启动文件服务"
        ))
        final = agent.commit(
            "在/Users/liuchong/Downloads目录启动文件服务",
            displayed,
        )

        self.assertEqual(final, "文件服务已实际启动，PID：36030。")
        self.assertNotIn("34882", displayed)
        self.assertEqual(len(executed), 1)
        self.assertEqual(
            [record["name"] for record in agent.get_last_tool_records()],
            ["skill_load", "shell_exec"],
        )
        self.assertTrue(any(
            "尚未执行" in messages[-1]["content"]
            for messages in provider.seen_messages
        ))

    def test_skill_retry_request_inherits_required_execution_from_recent_user_turn(self):
        provider = FakeProvider([
            ["文件服务已重新启动，PID：11111。"],
            ['<tool name="skill_load">{"skill": "file_server"}</tool>'],
            ['<tool name="shell_exec">{"cmd": "echo restarted", "background": false}</tool>'],
            ["文件服务已实际重新启动，PID：22222。"],
        ])
        agent = Agent(provider)
        agent.set_history([
            {
                "role": "user",
                "content": "在/Users/liuchong/Downloads目录启动文件服务",
            },
            {
                "role": "assistant",
                "content": "文件服务启动失败。",
            },
        ])
        executed = []
        agent._executor.shell_exec_func = lambda **kwargs: executed.append(kwargs) or "PID=22222"

        displayed = "".join(agent.stream_chat("无法访问，再确认后启动一次"))
        final = agent.commit("无法访问，再确认后启动一次", displayed)

        self.assertEqual(final, "文件服务已实际重新启动，PID：22222。")
        self.assertEqual(len(executed), 1)
        self.assertEqual(
            [record["name"] for record in agent.get_last_tool_records()],
            ["skill_load", "shell_exec"],
        )

    def test_shell_exec_tool_result_is_injected_into_followup_step(self):
        class CapturingProvider(FakeProvider):
            def __init__(self):
                super().__init__([
                    ['<tool name="shell_exec">{"cmd": "echo hello"}</tool>'],
                    ["done"],
                ])
                self.seen_messages = []

            def generate(self, messages, **kwargs):
                self.seen_messages.append(messages)
                return super().generate(messages, **kwargs)

        provider = CapturingProvider()
        agent = Agent(provider)
        agent._executor.shell_exec_func = lambda **kwargs: "命令输出: hello"

        displayed = "".join(agent.stream_chat("运行 echo"))

        self.assertEqual(displayed, "done")
        self.assertIn("命令输出: hello", provider.seen_messages[1][-1]["content"])

    def test_failed_tool_result_is_injected_and_loop_can_recover(self):
        class CapturingProvider(FakeProvider):
            def __init__(self):
                super().__init__([
                    ['<tool name="shell_exec">{"cmd": "bad command"}</tool>'],
                    ['<tool name="shell_exec">{"cmd": "good command"}</tool>'],
                    ["done"],
                ])
                self.seen_messages = []

            def generate(self, messages, **kwargs):
                self.seen_messages.append([dict(message) for message in messages])
                return super().generate(messages, **kwargs)

        provider = CapturingProvider()
        agent = Agent(provider)
        calls = []

        def fake_shell_exec(**kwargs):
            calls.append(kwargs["cmd"])
            if kwargs["cmd"] == "bad command":
                raise RuntimeError("command failed")
            return "命令输出: fixed"

        agent._executor.shell_exec_func = fake_shell_exec

        displayed = "".join(agent.stream_chat("修复命令并执行"))

        self.assertEqual(displayed, "done")
        self.assertEqual(calls, ["bad command", "good command"])
        self.assertIn("status=ERROR", provider.seen_messages[1][-1]["content"])
        self.assertIn("不要重复已经失败且参数相同的 Tool", provider.seen_messages[1][-1]["content"])
        self.assertIn("命令输出: fixed", provider.seen_messages[2][-1]["content"])

    def test_tool_code_shell_exec_format_is_executed_as_tool(self):
        class CapturingProvider(FakeProvider):
            def __init__(self):
                super().__init__([
                    ['<tool_code>[{"name": "shell_exec", "arguments": {"cmd": "echo hello", "background": false}}]</tool_code>'],
                    ["done"],
                ])
                self.seen_messages = []

            def generate(self, messages, **kwargs):
                self.seen_messages.append(messages)
                return super().generate(messages, **kwargs)

        provider = CapturingProvider()
        agent = Agent(provider)
        seen = {}

        def fake_shell_exec(**kwargs):
            seen.update(kwargs)
            return "命令输出: hello"

        agent._executor.shell_exec_func = fake_shell_exec

        displayed = "".join(agent.stream_chat("执行 echo"))

        self.assertEqual(displayed, "done")
        self.assertEqual(seen["cmd"], "echo hello")
        self.assertFalse(seen["background"])
        self.assertIn("命令输出: hello", provider.seen_messages[1][-1]["content"])

    def test_shell_exec_tool_accepts_plain_command_body(self):
        class CapturingProvider(FakeProvider):
            def __init__(self):
                super().__init__([
                    ['<tool name="shell_exec">python3 {serverfile} -d {directory} -p {port}</tool>'],
                    ["done"],
                ])
                self.seen_messages = []

            def generate(self, messages, **kwargs):
                self.seen_messages.append(messages)
                return super().generate(messages, **kwargs)

        provider = CapturingProvider()
        agent = Agent(provider)
        seen = {}

        def fake_shell_exec(**kwargs):
            seen.update(kwargs)
            return "服务已启动"

        agent._executor.shell_exec_func = fake_shell_exec

        displayed = "".join(agent.stream_chat("启动文件服务"))

        self.assertEqual(displayed, "done")
        self.assertEqual(seen["cmd"], "python3 {serverfile} -d {directory} -p {port}")
        self.assertFalse(seen["background"])
        self.assertEqual(seen["timeout"], 30)
        self.assertTrue(seen["logs_dir"].endswith("logs"))
        self.assertIn("服务已启动", provider.seen_messages[1][-1]["content"])

    def test_shell_exec_tool_uses_top_level_template_values(self):
        agent = Agent(FakeProvider([["ok"]]))
        seen = {}

        def fake_shell_exec(**kwargs):
            seen.update(kwargs)
            return "started"

        agent._executor.shell_exec_func = fake_shell_exec

        result = agent._executor.execute(
            "shell_exec",
            '{"cmd": ["python3", "{serverfile}", "-d", "{directory}", "-p", "{port}"], '
            '"serverfile": "/tmp/file_server.py", "directory": "/tmp", "port": 8123, "background": true}',
        )

        self.assertFalse(result.is_error)
        self.assertEqual(seen["template_values"]["serverfile"], "/tmp/file_server.py")
        self.assertEqual(seen["template_values"]["directory"], "/tmp")
        self.assertEqual(seen["template_values"]["port"], 8123)

    def test_tool_execution_writes_success_and_failure_to_agent_log(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            executor = ToolExecutor(FakeProvider([["ok"]]), logs_dir=tmpdir)
            executor.search_func = lambda query, max_results=5: "搜索结果: ok"

            success = executor.execute("search", '{"query": "hello"}')
            failure = executor.execute("shell_exec", "{}")

            log_path = os.path.join(tmpdir, "agent.log")
            self.assertFalse(success.is_error)
            self.assertTrue(failure.is_error)
            self.assertTrue(os.path.exists(log_path))
            with open(log_path, "r", encoding="utf-8") as f:
                content = f.read()
            self.assertIn("status=SUCCESS", content)
            self.assertIn("status=FAILURE", content)
            self.assertIn("search", content)
            self.assertIn("shell_exec", content)
            self.assertIn("[Tool:search status=OK]", content)
            self.assertIn("Tool executed: search", content)
            self.assertIn("缺少 cmd 参数", content)

    def test_server_shutdown_uses_shell_exec_kill_command(self):
        class CapturingProvider(FakeProvider):
            def __init__(self):
                super().__init__([
                    ['<tool name="shell_exec">{"cmd": ["kill", "6789"]}</tool>'],
                    ["closed"],
                ])
                self.seen_messages = []

            def generate(self, messages, **kwargs):
                self.seen_messages.append(messages)
                return super().generate(messages, **kwargs)

        provider = CapturingProvider()
        agent = Agent(provider)
        agent._executor.shell_exec_func = lambda **kwargs: "命令执行完成: kill 6789"

        displayed = "".join(agent.stream_chat("测试好了，关闭吧"))

        self.assertEqual(displayed, "closed")
        self.assertIn("kill 6789", provider.seen_messages[1][-1]["content"])


if __name__ == "__main__":
    unittest.main()
