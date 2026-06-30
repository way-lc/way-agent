import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from path_setup import ensure_src_path

ensure_src_path()

from PyQt6.QtWidgets import QApplication

from gui_main import ChatWindow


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


if __name__ == "__main__":
    unittest.main()
