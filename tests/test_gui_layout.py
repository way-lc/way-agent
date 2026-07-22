import os
import json
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from path_setup import ensure_src_path

ensure_src_path()

from PyQt6.QtWidgets import QApplication

from gui_main import AgentWorker, ChatWindow, MessageBubble
from llm_provider import LLMProvider


class FakeProvider(LLMProvider):
    def generate(self, messages, **kwargs):
        yield "ok"

    def get_name(self):
        return "fake"


class GuiLayoutTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_assistant_bubble_width_is_limited_to_two_thirds_of_chat_viewport(self):
        window = ChatWindow()
        window.chat_area.resize(900, 600)

        expected = int(window.chat_area.viewport().width() * (2 / 3))
        self.assertEqual(window._bubble_max_width("assistant"), expected)

    def test_message_bubbles_do_not_wrap_lines_under_two_hundred_chars(self):
        text = "a" * 199

        for role in ("user", "assistant"):
            bubble = MessageBubble(role, text)

            self.assertFalse(bubble._label.wordWrap())
            self.assertEqual(bubble._label.text(), text)

    def test_message_bubbles_wrap_lines_over_two_hundred_chars(self):
        text = "a" * 201
        expected = ("a" * 200) + "\n" + "a"

        for role in ("user", "assistant"):
            bubble = MessageBubble(role, text)

            self.assertEqual(bubble._label.text(), expected)
            self.assertEqual(bubble.get_content(), text)

    def test_chinese_message_bubbles_wrap_to_visible_bubble_width(self):
        text = (
            "这次搜索结果里没有找到马云的近期杭州动态。\n\n"
            "近一年来马云在公开场合露面极少，搜索引擎对这波没有收录到他相关的杭州行踪。"
            "如果你有观察到某些线索，告诉我更具体的活动或时间，我可以帮你再仔细挖一挖。"
        )
        bubble = MessageBubble("assistant", text)

        bubble.set_max_width(360)

        self.assertGreater(bubble._label.text().count("\n"), text.count("\n"))
        self.assertEqual(bubble.get_content(), text)

    def test_input_box_keeps_three_line_minimum_height_when_text_changes(self):
        window = ChatWindow()
        window.input_edit.setPlainText("hello")
        window._resize_input()

        self.assertEqual(window.input_edit.height(), window.input_min_height)
        self.assertGreaterEqual(window.input_min_height, 90)

    def test_input_box_height_is_stable_for_one_to_three_lines(self):
        window = ChatWindow()

        for text in ("one", "one\ntwo", "one\ntwo\nthree"):
            window.input_edit.setPlainText(text)
            window._resize_input()
            self.assertEqual(window.input_edit.height(), window.input_min_height)

    def test_input_box_stays_fixed_at_three_line_height_for_long_text(self):
        window = ChatWindow()

        window.input_edit.setPlainText("one\ntwo\nthree\nfour\nfive\nsix")
        window._resize_input()
        self.assertEqual(window.input_edit.height(), window.input_min_height)

        window.input_edit.clear()
        window._resize_input()
        self.assertEqual(window.input_edit.height(), window.input_min_height)

    def test_step_events_update_assistant_bubble_until_final_reply(self):
        window = ChatWindow()
        window.assistant_bubble = window._add_bubble("assistant", "")
        window._assistant_showing_step_event = False
        window._assistant_finalized = False

        window._on_step_event("Step 1/10 — 正在推理…")
        self.assertIn("Step 1/10", window.assistant_bubble.get_content())

        window._on_step_event("Step 1/10 — 正在执行 Action: search")
        self.assertIn("Action: search", window.assistant_bubble.get_content())
        self.assertNotIn("正在推理", window.assistant_bubble.get_content())

        window._on_chunk("最终回复")
        self.assertEqual(window.assistant_bubble.get_content(), "最终回复")
        self.assertFalse(window._assistant_showing_step_event)

        window._assistant_finalized = True
        window._on_step_event("Step 2/10 — 不应覆盖")
        self.assertEqual(window.assistant_bubble.get_content(), "最终回复")

    def test_finished_reply_persists_actions_without_showing_them_in_bubble(self):
        with patch("gui_main.ProviderFactory.create", return_value=FakeProvider()):
            window = ChatWindow()
        window._last_user_input = "查天气"
        window._last_user_timestamp = "2026-07-22T10:15:30+08:00"
        window.assistant_bubble = window._add_bubble("assistant", "处理中")
        actions = [{"name": "search", "output": "隐藏的搜索结果", "is_error": False}]

        with patch("gui_main.now_iso8601", return_value="2026-07-22T10:15:35+08:00"), \
             patch.object(window.agent, "commit", return_value="最终回复") as commit, \
             patch.object(window.agent, "get_last_action_records", return_value=actions), \
             patch.object(window.chat_manager, "add_message") as add_message, \
             patch.object(window, "_load_conversations"):
            window._on_finished("最终回复")

        commit.assert_called_once_with(
            "查天气",
            "最终回复",
            user_timestamp="2026-07-22T10:15:30+08:00",
            assistant_timestamp="2026-07-22T10:15:35+08:00",
        )
        user_call = add_message.call_args_list[0]
        assistant_call = add_message.call_args_list[1]
        self.assertEqual(user_call.kwargs["timestamp"], "2026-07-22T10:15:30+08:00")
        self.assertEqual(assistant_call.args[:2], ("assistant", "最终回复"))
        self.assertEqual(assistant_call.kwargs["actions"], actions)
        self.assertEqual(
            assistant_call.kwargs["timestamp"],
            "2026-07-22T10:15:35+08:00",
        )
        self.assertEqual(window.assistant_bubble.get_content(), "最终回复")
        self.assertNotIn("隐藏的搜索结果", window.assistant_bubble.get_content())

    def test_agent_worker_passes_fixed_user_timestamp_to_agent(self):
        class CapturingAgent:
            def __init__(self):
                self.seen = None

            def stream_chat(self, user_input, on_step_event=None, user_timestamp=None):
                self.seen = (user_input, user_timestamp)
                yield "ok"

        agent = CapturingAgent()
        worker = AgentWorker(
            agent,
            "今天怎么样？",
            "2026-07-22T10:15:30+08:00",
        )

        worker.run()

        self.assertEqual(
            agent.seen,
            ("今天怎么样？", "2026-07-22T10:15:30+08:00"),
        )

    def test_initial_selected_conversation_is_synced_to_agent_history(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            conversation = {
                "id": "conv-1",
                "title": "历史对话",
                "created_at": "2026-07-02T10:00:00",
                "updated_at": "2026-07-02T10:00:00",
                "messages": [
                    {"role": "user", "content": "上一轮问题"},
                    {
                        "role": "assistant",
                        "content": "上一轮回答",
                        "timestamp": "2026-07-21T09:00:05+08:00",
                        "actions": [
                            {"name": "search", "output": "隐藏的搜索结果", "is_error": False}
                        ],
                    },
                ],
            }
            with open(os.path.join(tmpdir, "conv-1.json"), "w", encoding="utf-8") as f:
                json.dump(conversation, f, ensure_ascii=False)

            config = {
                "current_provider": "fake",
                "providers": {"fake": {}},
                "app": {"conversation_dir": tmpdir, "max_history": 20},
            }
            with patch("gui_main.load_config", return_value=config), \
                 patch("gui_main.ProviderFactory.create", return_value=FakeProvider()):
                window = ChatWindow()

        history = window.agent.get_history()
        self.assertEqual(history[0]["content"], "上一轮问题")
        self.assertEqual(history[1]["content"], "上一轮回答")
        self.assertEqual(history[1]["timestamp"], "2026-07-21T09:00:05+08:00")
        self.assertEqual(history[1]["actions"][0]["name"], "search")

        bubbles = [
            window.chat_layout.itemAt(i).widget()
            for i in range(window.chat_layout.count())
            if isinstance(window.chat_layout.itemAt(i).widget(), MessageBubble)
        ]
        self.assertEqual(bubbles[-1].get_content(), "上一轮回答")
        self.assertNotIn("隐藏的搜索结果", bubbles[-1].get_content())


if __name__ == "__main__":
    unittest.main()
