import unittest

from path_setup import ensure_src_path

ensure_src_path()

from agent import Agent, AgentGenerationError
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
                self.seen_messages.append(messages)
                return super().generate(messages, **kwargs)

        provider = CapturingProvider()
        agent = Agent(provider)
        agent._executor.search_func = lambda query, max_results=5: "搜索结果: 特朗普新闻"

        displayed = "".join(agent.stream_chat("查一下特朗普"))

        self.assertEqual(displayed, "done")
        self.assertIn("搜索结果: 特朗普新闻", provider.seen_messages[1][-1]["content"])

    def test_system_prompt_includes_date_context(self):
        agent = Agent(
            FakeProvider([["ok"]]),
            date_context_func=lambda: "# 当前日期上下文\n今天：2026-06-29（星期一）",
        )

        messages = agent._build_messages("上海今天的天气")

        self.assertIn("今天：2026-06-29（星期一）", messages[0]["content"])


if __name__ == "__main__":
    unittest.main()
