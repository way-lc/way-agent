import os
import inspect
import tempfile
import unittest

from path_setup import ensure_src_path

ensure_src_path()

from agent import ActionExecutor, Agent, AgentGenerationError
from llm_provider import LLMProvider


class FakeProvider(LLMProvider):
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0

    def generate(self, messages, **kwargs):
        response = self.responses[self.calls]
        self.calls += 1
        if isinstance(response, Exception):
            raise response
        for chunk in response:
            yield chunk

    def get_name(self):
        return "fake"


class AgentBehaviorTest(unittest.TestCase):
    def test_inner_loop_uses_native_outer_inner_loop(self):
        agent = Agent(FakeProvider([["ok"]]))

        self.assertEqual(agent._inner_loop.backend_name, "native")
        self.assertFalse(hasattr(agent._inner_loop, "graph"))

    def test_stream_chat_yields_first_chunk_before_full_response_is_consumed(self):
        agent = Agent(FakeProvider([["Hel", "lo"]]))

        stream = agent.stream_chat("hi")

        self.assertEqual(next(stream), "Hel")
        self.assertEqual(next(stream), "lo")
        with self.assertRaises(StopIteration):
            next(stream)

    def test_commit_returns_clean_reply_without_think_blocks(self):
        agent = Agent(FakeProvider([["hello ", "<think>secret</think>", " world"]]))

        displayed = "".join(agent.stream_chat("hi"))
        final = agent.commit("hi", displayed)

        self.assertEqual(displayed, "hello  world")
        self.assertEqual(final, "hello  world")
        self.assertEqual(agent.get_history()[-1]["content"], "hello  world")

    def test_action_step_is_hidden_and_final_step_is_committed(self):
        provider = FakeProvider([
            ['<action name="think">{"content": "internal"}</action>'],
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
            ['<action name="think">{"content": "internal"}</action>'],
            ["final answer"],
        ])
        agent = Agent(provider)
        events = []
        max_steps = agent._inner_loop.max_steps

        displayed = "".join(agent.stream_chat("think first", on_step_event=events.append))

        self.assertEqual(displayed, "final answer")
        self.assertIn(f"Step 1/{max_steps} — 正在推理", events[0])
        self.assertIn(f"Step 1/{max_steps} — 正在执行 Action: think", events)
        self.assertIn(f"Step 1/{max_steps} — Action think 执行完成", events)
        self.assertIn(f"Step 2/{max_steps} — 正在推理", events[-1])

    def test_action_only_turn_does_not_commit_internal_placeholder(self):
        provider = FakeProvider([
            ['<action name="think">{"content": "internal 1"}</action>'],
            ['<action name="think">{"content": "internal 2"}</action>'],
        ])
        agent = Agent(provider)
        agent._inner_loop.max_steps = 2

        displayed = "".join(agent.stream_chat("keep using tools"))
        final = agent.commit("keep using tools", displayed)

        self.assertNotEqual(final, "(action step)")
        self.assertNotEqual(final, "")
        self.assertIn("工具调用", final)
        self.assertEqual(agent.get_history()[-1]["content"], final)

    def test_generation_error_is_raised_without_pending_reply(self):
        agent = Agent(FakeProvider([RuntimeError("boom")]))

        with self.assertRaises(AgentGenerationError):
            list(agent.stream_chat("hi"))

        self.assertEqual(agent.get_history(), [])

    def test_search_action_result_is_injected_into_followup_step(self):
        class CapturingProvider(FakeProvider):
            def __init__(self):
                super().__init__([
                    ['<action name="search">{"query": "特朗普"}</action>'],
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

    def test_committed_assistant_history_records_actions_separately(self):
        provider = FakeProvider([
            ['<action name="search">{"query": "上海天气"}</action>'],
            ["上海今天晴。"],
        ])
        agent = Agent(provider)
        agent._executor.search_func = lambda query, max_results=5: "搜索结果: 上海晴 28°C"

        displayed = "".join(agent.stream_chat("上海天气"))
        final = agent.commit("上海天气", displayed)

        assistant = agent.get_history()[-1]
        self.assertEqual(assistant["content"], "上海今天晴。")
        self.assertEqual(assistant["actions"], [
            {
                "name": "search",
                "output": "搜索结果: 上海晴 28°C",
                "is_error": False,
            }
        ])
        self.assertNotIn("搜索结果", assistant["content"])

    def test_outer_loop_context_includes_previous_reply_and_action_results(self):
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
                "actions": [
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
        self.assertIn("Action: search", previous_assistant["content"])
        self.assertIn("搜索结果: 上海晴 28°C", previous_assistant["content"])
        self.assertNotIn("actions", previous_assistant)
        self.assertIn("消息时间: 2026-07-22T10:15:30+08:00", messages[-1]["content"])
        self.assertIn("明天呢？", messages[-1]["content"])
        self.assertEqual(
            agent.get_history()[1]["timestamp"],
            "2026-07-21T09:00:05+08:00",
        )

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

    def test_system_prompt_includes_dynamic_action_catalog(self):
        agent = Agent(FakeProvider([["ok"]]))

        prompt = agent._build_messages("启动文件服务")[0]["content"]

        self.assertIn("推理执行可用 Actions 列表", prompt)
        self.assertIn("shell_exec", prompt)
        self.assertIn("支持 JSON 参数或纯命令行文本", prompt)
        self.assertEqual(prompt.count("# Action 使用说明"), 1)

    def test_skill_load_result_is_injected_into_followup_step(self):
        class CapturingProvider(FakeProvider):
            def __init__(self):
                super().__init__([
                    ['<action name="skill_load">{"skill": "file_server"}</action>'],
                    ["ready"],
                ])
                self.seen_messages = []

            def generate(self, messages, **kwargs):
                self.seen_messages.append([dict(message) for message in messages])
                return super().generate(messages, **kwargs)

        provider = CapturingProvider()
        agent = Agent(provider)

        displayed = "".join(agent.stream_chat("我要启动文件服务"))

        self.assertEqual(displayed, "ready")
        self.assertIn(
            "/Users/liuchong/workspace/bin/file_server.py",
            provider.seen_messages[1][-1]["content"],
        )
        self.assertIn("shell_exec", provider.seen_messages[1][-1]["content"])
        self.assertNotIn("shell_run_cmd", provider.seen_messages[1][-1]["content"])
        self.assertNotIn("skill_run", provider.seen_messages[1][-1]["content"])

    def test_shell_exec_action_result_is_injected_into_followup_step(self):
        class CapturingProvider(FakeProvider):
            def __init__(self):
                super().__init__([
                    ['<action name="shell_exec">{"cmd": "echo hello"}</action>'],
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

    def test_failed_action_result_is_injected_and_loop_can_recover(self):
        class CapturingProvider(FakeProvider):
            def __init__(self):
                super().__init__([
                    ['<action name="shell_exec">{"cmd": "bad command"}</action>'],
                    ['<action name="shell_exec">{"cmd": "good command"}</action>'],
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
        self.assertIn("不要重复已经失败且参数相同的 Action", provider.seen_messages[1][-1]["content"])
        self.assertIn("命令输出: fixed", provider.seen_messages[2][-1]["content"])

    def test_tool_code_shell_exec_format_is_executed_as_action(self):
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

    def test_shell_exec_action_accepts_plain_command_body(self):
        class CapturingProvider(FakeProvider):
            def __init__(self):
                super().__init__([
                    ['<action name="shell_exec">python3 {serverfile} -d {directory} -p {port}</action>'],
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
        self.assertIn("服务已启动", provider.seen_messages[1][-1]["content"])

    def test_shell_exec_action_uses_top_level_template_values(self):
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

    def test_action_execution_writes_success_and_failure_to_agent_log(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            executor = ActionExecutor(FakeProvider([["ok"]]), logs_dir=tmpdir)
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
            self.assertIn("[Action:search status=OK]", content)
            self.assertIn("缺少 cmd 参数", content)

    def test_server_shutdown_uses_shell_exec_kill_command(self):
        class CapturingProvider(FakeProvider):
            def __init__(self):
                super().__init__([
                    ['<action name="shell_exec">{"cmd": ["kill", "6789"]}</action>'],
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
