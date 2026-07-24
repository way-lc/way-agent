from datetime import datetime, timedelta
import json
import os
import tempfile
import unittest

from path_setup import ensure_src_path

ensure_src_path()

from chat_manager import ChatManager


class ChatManagerTest(unittest.TestCase):
    def test_new_conversation_and_messages_use_timezone_aware_timestamps(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = ChatManager(conversation_dir=tmpdir)
            conversation_id = manager.create_conversation()
            manager.add_message("user", "你好")

            conversation = manager.conversations[conversation_id]
            created_at = datetime.fromisoformat(conversation["created_at"])
            message_time = datetime.fromisoformat(conversation["messages"][0]["timestamp"])

            self.assertEqual(created_at.utcoffset(), timedelta(hours=8))
            self.assertEqual(message_time.utcoffset(), timedelta(hours=8))

    def test_add_message_preserves_supplied_timestamp(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = ChatManager(conversation_dir=tmpdir)
            manager.create_conversation()

            manager.add_message(
                "user",
                "你好",
                timestamp="2026-07-22T10:15:30+08:00",
            )

            self.assertEqual(
                manager.get_messages()[0]["timestamp"],
                "2026-07-22T10:15:30+08:00",
            )

    def test_load_records_invalid_json_errors(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with open(os.path.join(tmpdir, "broken.json"), "w", encoding="utf-8") as f:
                f.write("{broken")

            manager = ChatManager(conversation_dir=tmpdir)

            self.assertEqual(manager.conversations, {})
            self.assertEqual(len(manager.load_errors), 1)
            self.assertIn("broken", manager.load_errors[0])

    def test_saves_and_loads_unicode_messages_with_utf8(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = ChatManager(conversation_dir=tmpdir)
            manager.create_conversation()
            manager.add_message("user", "你好，Way")

            loaded = ChatManager(conversation_dir=tmpdir)

            self.assertEqual(loaded.get_conversation_list()[0]["messages"][0]["content"], "你好，Way")

    def test_saves_assistant_tool_records_as_hidden_metadata(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = ChatManager(conversation_dir=tmpdir)
            manager.create_conversation()
            tools = [{
                "name": "search",
                "arguments": {"query": "上海天气", "max_results": 5},
                "output": "搜索结果",
                "is_error": False,
            }]

            manager.add_message("assistant", "最终回复", model="fake", tools=tools)

            loaded = ChatManager(conversation_dir=tmpdir)
            message = loaded.get_conversation_list()[0]["messages"][0]
            self.assertEqual(message["content"], "最终回复")
            self.assertEqual(message["tools"], tools)
            self.assertNotIn("actions", message)

    def test_legacy_actions_keyword_is_normalized_to_tools_metadata(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = ChatManager(conversation_dir=tmpdir)
            manager.create_conversation()
            legacy_actions = [
                {"name": "search", "output": "legacy", "is_error": False}
            ]

            manager.add_message(
                "assistant",
                "legacy caller",
                model="fake",
                actions=legacy_actions,
            )

            loaded = ChatManager(conversation_dir=tmpdir)
            message = loaded.get_conversation_list()[0]["messages"][0]
            self.assertEqual(message["tools"], legacy_actions)
            self.assertNotIn("actions", message)

    def test_tools_keyword_takes_precedence_over_legacy_actions_keyword(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = ChatManager(conversation_dir=tmpdir)
            manager.create_conversation()
            tools = [{"name": "search", "output": "new", "is_error": False}]
            legacy_actions = [
                {"name": "search", "output": "legacy", "is_error": False}
            ]

            manager.add_message(
                "assistant",
                "new caller",
                tools=tools,
                actions=legacy_actions,
            )

            message = manager.get_messages()[0]
            self.assertEqual(message["tools"], tools)
            self.assertNotIn("actions", message)


if __name__ == "__main__":
    unittest.main()
