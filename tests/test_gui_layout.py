import os
import json
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from path_setup import ensure_src_path

ensure_src_path()

from PyQt6.QtWidgets import QApplication

from gui_main import ChatWindow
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

    def test_input_box_grows_after_three_lines_and_resets_when_cleared(self):
        window = ChatWindow()

        window.input_edit.setPlainText("one\ntwo\nthree\nfour")
        window._resize_input()
        self.assertGreater(window.input_edit.height(), window.input_min_height)

        window.input_edit.clear()
        window._resize_input()
        self.assertEqual(window.input_edit.height(), window.input_min_height)

    def test_initial_selected_conversation_is_synced_to_agent_history(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            conversation = {
                "id": "conv-1",
                "title": "历史对话",
                "created_at": "2026-07-02T10:00:00",
                "updated_at": "2026-07-02T10:00:00",
                "messages": [
                    {"role": "user", "content": "上一轮问题"},
                    {"role": "assistant", "content": "上一轮回答"},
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


if __name__ == "__main__":
    unittest.main()
