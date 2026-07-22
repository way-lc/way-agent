"""
gui_main.py — Way Agent 图形界面

职责：UI 渲染、用户输入、对话列表管理。
不直接操作 LLMProvider，所有 AI 逻辑通过 Agent 处理。

调用层次：
  ChatWindow  →  AgentWorker (QThread)  →  Agent  →  LLMProvider
  ChatWindow  →  ChatManager（持久化）
"""

import sys
import os
import unicodedata
from typing import List, Optional

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QListWidget, QListWidgetItem, QPushButton, QTextEdit,
    QLineEdit, QScrollArea, QLabel, QDialog, QComboBox,
    QSpinBox, QDoubleSpinBox, QGroupBox, QFormLayout,
    QMenuBar, QMenu, QStatusBar, QSplitter, QMessageBox,
    QSizePolicy, QTabWidget,
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QTimer
from PyQt6.QtGui import QAction, QTextCursor

from chat_manager import ChatManager
from date_context_tool import now_iso8601
from llm_provider import ProviderFactory, load_config, save_config
from agent import Agent

# ── 后台工作线程：运行 Agent 流式对话 ────────────────────────────────────────

class AgentWorker(QThread):
    """后台线程驱动 Agent 流式对话，通过信号推送到 GUI 线程。"""

    chunk_received = pyqtSignal(str)
    step_event     = pyqtSignal(str)
    finished       = pyqtSignal(str)
    error          = pyqtSignal(str)

    def __init__(self, agent: Agent, user_input: str, user_timestamp: str):
        super().__init__()
        self.agent = agent
        self.user_input = user_input
        self.user_timestamp = user_timestamp
        self._running = True

    def run(self):
        full = ""
        try:
            for chunk in self.agent.stream_chat(
                self.user_input,
                on_step_event=lambda event: self.step_event.emit(event),
                user_timestamp=self.user_timestamp,
            ):
                if not self._running:
                    break
                full += chunk
                self.chunk_received.emit(chunk)
            if self._running:
                self.finished.emit(full)
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception as e:
            self.error.emit(str(e))

    def stop(self):
        self._running = False


# ── 消息气泡 ──────────────────────────────────────────────────────────────────

class MessageBubble(QWidget):
    """自适应高度的消息气泡，用 QLabel(wordWrap) 展示内容。"""

    WRAP_WIDTH = 200

    def __init__(self, role: str, content: str = "", parent=None):
        super().__init__(parent)
        self.role = role
        self._content = content
        self._label: QLabel = None
        self._bubble: QWidget = None
        self._init_ui()
        if content:
            self._label.setText(self._wrap_display_text(content))

    def _init_ui(self):
        if self.role == "user":
            bg, fg = "#253247", "#f2f6ff"
            border = "#344966"
            is_right = True
        elif self.role == "system_info":
            bg, fg = "#2d2a1a", "#d4b483"
            border = "#4a4225"
            is_right = False
        else:
            bg, fg = "#202124", "#e7e3d8"
            border = "#34363a"
            is_right = False

        row = QHBoxLayout(self)
        row.setContentsMargins(18, 6, 18, 6)
        row.setSpacing(10)

        self._bubble = QWidget()
        self._bubble.setStyleSheet(
            f"background-color:{bg}; border:1px solid {border}; border-radius:10px;"
        )
        self._bubble.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Preferred)
        b_layout = QVBoxLayout(self._bubble)
        b_layout.setContentsMargins(14, 10, 14, 10)
        b_layout.setSpacing(0)

        self._label = QLabel()
        self._label.setWordWrap(False)
        self._label.setTextFormat(Qt.TextFormat.PlainText)
        self._label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self._label.setStyleSheet(
            f"color:{fg}; font-size:14px; line-height:1.45; background:transparent; border:none;"
        )
        self._label.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        b_layout.addWidget(self._label)

        if is_right:
            row.addStretch(1)
            row.addWidget(self._bubble)
        else:
            row.addWidget(self._bubble)
            row.addStretch(1)

    def set_max_width(self, width: int):
        max_width = max(320, min(width, 980))
        self._bubble.setMaximumWidth(max_width)
        self._label.setMaximumWidth(max_width - 30)
        self._label.setText(self._wrap_display_text(self._content))

    def _wrap_display_text(self, text: str) -> str:
        lines = []
        for line in text.split("\n"):
            lines.extend(self._wrap_display_line(line))
        return "\n".join(lines)

    def _wrap_display_line(self, line: str) -> List[str]:
        if not line:
            return [""]

        max_pixel_width = self._active_label_width() if self._contains_wide_chars(line) else None
        chunks = []
        current = ""
        for char in line:
            should_wrap_by_chars = len(current) >= self.WRAP_WIDTH
            should_wrap_by_width = (
                max_pixel_width is not None
                and current
                and self._label.fontMetrics().horizontalAdvance(current + char) > max_pixel_width
            )
            if should_wrap_by_chars or should_wrap_by_width:
                chunks.append(current)
                current = char
            else:
                current += char

        if current:
            chunks.append(current)
        return chunks

    def _active_label_width(self) -> Optional[int]:
        width = self._label.maximumWidth()
        if width <= 0 or width >= 1000000:
            return None
        return width

    @staticmethod
    def _contains_wide_chars(text: str) -> bool:
        return any(unicodedata.east_asian_width(char) in ("W", "F") for char in text)

    def set_content(self, text: str):
        self._content = text
        self._label.setText(self._wrap_display_text(text))

    def append_text(self, chunk: str):
        self._content += chunk
        self._label.setText(self._wrap_display_text(self._content))

    def get_content(self) -> str:
        return self._content


# ── 设置对话框 ────────────────────────────────────────────────────────────────

class SettingsDialog(QDialog):
    def __init__(self, config: dict, agent: Agent, parent=None):
        super().__init__(parent)
        self.config = config.copy()
        self.agent = agent
        self.setWindowTitle("设置")
        self.setMinimumSize(560, 620)
        self._init_ui()

    def _init_ui(self):
        layout = QVBoxLayout(self)

        tabs = QTabWidget()

        # ── Tab 1：模型配置 ──────────────────────────────────────
        model_tab = QWidget()
        ml = QVBoxLayout(model_tab)

        provider_group = QGroupBox("模型选择")
        pg = QVBoxLayout(provider_group)
        self.provider_combo = QComboBox()
        self.provider_combo.blockSignals(True)
        self.provider_combo.addItems(ProviderFactory.get_supported_providers())
        self.provider_combo.setCurrentText(self.config["current_provider"])
        self.provider_combo.blockSignals(False)
        pg.addWidget(self.provider_combo)
        ml.addWidget(provider_group)

        api_group = QGroupBox("API 配置")
        ag = QFormLayout(api_group)
        self.api_key_edit = QLineEdit()
        self.api_key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.model_combo = QComboBox()
        self.base_url_edit = QLineEdit()
        ag.addRow("API Key:", self.api_key_edit)
        ag.addRow("模型:", self.model_combo)
        ag.addRow("Base URL:", self.base_url_edit)
        ml.addWidget(api_group)

        params_group = QGroupBox("生成参数")
        pg2 = QFormLayout(params_group)
        self.max_tokens_spin = QSpinBox()
        self.max_tokens_spin.setRange(256, 32768)
        self.temperature_spin = QDoubleSpinBox()
        self.temperature_spin.setRange(0.0, 2.0)
        self.temperature_spin.setSingleStep(0.1)
        pg2.addRow("最大 Token:", self.max_tokens_spin)
        pg2.addRow("温度:", self.temperature_spin)
        ml.addWidget(params_group)
        ml.addStretch()
        tabs.addTab(model_tab, "模型")

        # ── Tab 2：Agent 身份文件编辑 ────────────────────────────
        agent_tab = QWidget()
        al = QVBoxLayout(agent_tab)
        info = QLabel("修改后点击保存即时生效，下一轮对话使用新的设定。")
        info.setStyleSheet("color:#64748b; font-size:12px;")
        al.addWidget(info)

        info2 = QLabel("agent.md — 角色设定")
        info2.setStyleSheet("font-weight:bold; margin-top:6px;")
        al.addWidget(info2)
        self.agent_edit = QTextEdit()
        self.agent_edit.setMinimumHeight(100)
        al.addWidget(self.agent_edit, stretch=1)

        info3 = QLabel("soul.md — 行为原则")
        info3.setStyleSheet("font-weight:bold; margin-top:6px;")
        al.addWidget(info3)
        self.soul_edit = QTextEdit()
        self.soul_edit.setMinimumHeight(100)
        al.addWidget(self.soul_edit, stretch=1)

        info4 = QLabel("memory.md — 长期记忆")
        info4.setStyleSheet("font-weight:bold; margin-top:6px;")
        al.addWidget(info4)
        self.memory_edit = QTextEdit()
        self.memory_edit.setMinimumHeight(80)
        al.addWidget(self.memory_edit, stretch=1)

        tabs.addTab(agent_tab, "Agent 身份")
        layout.addWidget(tabs)

        btn_row = QHBoxLayout()
        save_btn = QPushButton("保存")
        save_btn.clicked.connect(self._save)
        cancel_btn = QPushButton("取消")
        cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(save_btn)
        btn_row.addWidget(cancel_btn)
        layout.addLayout(btn_row)

        # 填充初始值
        self._load_provider_fields(self.config["current_provider"])
        self._load_agent_files()
        self.provider_combo.currentTextChanged.connect(self._load_provider_fields)

    def _load_provider_fields(self, provider_name: str):
        pc = self.config["providers"].get(provider_name, {})
        _MODELS = {
            "deepseek": ["deepseek-v4-flash", "deepseek-chat", "deepseek-reasoner"],
            "openai":   ["gpt-4o-mini", "gpt-4o", "gpt-4-turbo", "gpt-3.5-turbo"],
            "anthropic":["claude-3-sonnet-20240229", "claude-3-opus-20240229", "claude-3-haiku-20240307"],
            "ollama":   ["llama3", "llama3.1", "phi3", "mistral"],
        }
        for ctrl in (self.api_key_edit, self.base_url_edit, self.model_combo,
                     self.max_tokens_spin, self.temperature_spin):
            ctrl.blockSignals(True)

        self.api_key_edit.setText(pc.get("api_key", ""))
        self.base_url_edit.setText(pc.get("base_url", ""))
        self.model_combo.clear()
        for m in _MODELS.get(provider_name, []):
            self.model_combo.addItem(m)
        cur = pc.get("model", "")
        if cur:
            self.model_combo.setCurrentText(cur)
        self.max_tokens_spin.setValue(pc.get("max_tokens", 4096))
        self.temperature_spin.setValue(pc.get("temperature", 0.7))

        for ctrl in (self.api_key_edit, self.base_url_edit, self.model_combo,
                     self.max_tokens_spin, self.temperature_spin):
            ctrl.blockSignals(False)

    def _load_agent_files(self):
        info = self.agent.get_agent_info()
        self.agent_edit.setPlainText(info.get("agent", ""))
        self.soul_edit.setPlainText(info.get("soul", ""))
        self.memory_edit.setPlainText(info.get("memory", ""))

    def _save(self):
        # 保存模型配置
        pname = self.provider_combo.currentText()
        self.config["current_provider"] = pname
        pc = self.config["providers"].setdefault(pname, {})
        pc["api_key"]     = self.api_key_edit.text()
        pc["model"]       = self.model_combo.currentText()
        pc["base_url"]    = self.base_url_edit.text()
        pc["max_tokens"]  = self.max_tokens_spin.value()
        pc["temperature"] = self.temperature_spin.value()
        save_config(self.config)

        # 保存 Agent 身份文件
        from agent import _write_md
        _write_md("agent.md",  self.agent_edit.toPlainText())
        _write_md("soul.md",   self.soul_edit.toPlainText())
        _write_md("memory.md", self.memory_edit.toPlainText())

        self.accept()


# ── 主窗口 ────────────────────────────────────────────────────────────────────

class ChatWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.config = load_config()
        self.chat_manager = ChatManager(
            conversation_dir=self.config["app"]["conversation_dir"]
        )
        self.agent: Agent = None
        self.worker: AgentWorker = None
        self.assistant_bubble: MessageBubble = None
        self._last_user_input = ""
        self._last_user_timestamp = ""
        self._assistant_showing_step_event = False
        self._assistant_finalized = False

        self._init_ui()
        self._init_agent()

    # ── Agent 初始化 ─────────────────────────────────────────────────────────

    def _init_agent(self):
        pname = self.config["current_provider"]
        pcfg  = self.config["providers"].get(pname, {})
        try:
            provider = ProviderFactory.create(pname, pcfg)
            max_hist = self.config["app"].get("max_history", 20)
            self.agent = Agent(provider, max_history=max_hist)
            self._sync_agent_history()
            self.statusBar().showMessage(f"就绪 | Way Agent · {pname}")
        except Exception as e:
            self.agent = None
            self.statusBar().showMessage(f"Agent 初始化失败: {e}")

    def _sync_agent_history(self):
        if self.agent:
            self.agent.set_history(self.chat_manager.get_messages())

    # ── UI 构建 ──────────────────────────────────────────────────────────────

    def _init_ui(self):
        self.setWindowTitle("Way Agent")
        self.resize(1400, 900)
        self.setMinimumSize(900, 600)
        # 全局暗色主题
        self.setStyleSheet(
            "QMainWindow { background:#0d0d0d; }"
            "QMenuBar { background:#111111; color:#cccccc; border-bottom:1px solid #2a2a2a; }"
            "QMenuBar::item:selected { background:#2a2a2a; }"
            "QMenu { background:#1a1a1a; color:#cccccc; border:1px solid #2a2a2a; }"
            "QMenu::item:selected { background:#2a2a2a; }"
            "QStatusBar { background:#0d0d0d; color:#666666; border-top:1px solid #2a2a2a; }"
            "QSplitter::handle { background:#2a2a2a; }"
        )

        # 菜单
        mb = QMenuBar(self)
        self.setMenuBar(mb)
        file_menu = QMenu("文件", self)
        for label, slot in [
            ("新建对话", self.new_conversation),
            ("设置",     self.open_settings),
            ("退出",     self.close),
        ]:
            act = QAction(label, self)
            act.triggered.connect(slot)
            file_menu.addAction(act)
        mb.addMenu(file_menu)

        # 主体
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        # 左侧：对话列表
        left = QWidget()
        left.setMinimumWidth(200)
        left.setStyleSheet("background:#111111;")
        ll = QVBoxLayout(left)
        ll.setContentsMargins(8, 8, 8, 8)

        hdr = QWidget()
        hl = QHBoxLayout(hdr)
        hl.setContentsMargins(0, 0, 0, 4)
        lbl = QLabel("对话")
        lbl.setStyleSheet("font-weight:bold; font-size:14px; color:#cccccc;")
        new_btn = QPushButton("+")
        new_btn.setFixedSize(28, 28)
        new_btn.setToolTip("新建对话")
        new_btn.clicked.connect(self.new_conversation)
        hl.addWidget(lbl)
        hl.addStretch()
        hl.addWidget(new_btn)
        ll.addWidget(hdr)

        self.conv_list = QListWidget()
        self.conv_list.setStyleSheet("""
            QListWidget { border:none; background:#111111; color:#cccccc; }
            QListWidget::item { padding:10px 8px; border-bottom:1px solid #2a2a2a; }
            QListWidget::item:selected { background:#2a2a2a; color:#ffffff; }
            QListWidget::item:hover { background:#1e1e1e; }
        """)
        self.conv_list.itemClicked.connect(self.select_conversation)
        self.conv_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.conv_list.customContextMenuRequested.connect(self._conv_context_menu)
        ll.addWidget(self.conv_list)
        splitter.addWidget(left)

        # 右侧：聊天区 + 输入框
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(0)

        self.chat_area = QScrollArea()
        self.chat_area.setWidgetResizable(True)
        self.chat_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.chat_area.setStyleSheet("QScrollArea { border:none; background:#141414; }")

        self.chat_widget = QWidget()
        self.chat_widget.setStyleSheet("background:#141414;")
        self.chat_layout = QVBoxLayout(self.chat_widget)
        self.chat_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.chat_layout.setSpacing(2)
        self.chat_layout.setContentsMargins(0, 12, 0, 12)
        self.chat_area.setWidget(self.chat_widget)
        rl.addWidget(self.chat_area, stretch=1)

        sep = QWidget()
        sep.setFixedHeight(1)
        sep.setStyleSheet("background:#2a2a2a;")
        rl.addWidget(sep)

        # 输入区
        inp_panel = QWidget()
        inp_panel.setStyleSheet("background:#0d0d0d;")
        il = QHBoxLayout(inp_panel)
        il.setContentsMargins(12, 10, 12, 10)
        il.setSpacing(8)

        self.input_edit = QTextEdit()
        self.input_min_height = 92
        self.input_edit.setMinimumHeight(self.input_min_height)
        self.input_edit.setFixedHeight(self.input_min_height)
        self.input_edit.setPlaceholderText("输入消息… (Enter 发送，Shift+Enter 换行)")
        self.input_edit.setStyleSheet(
            "QTextEdit { border:1px solid #333333; border-radius:8px; "
            "padding:8px 10px; font-size:14px; background:#1a1a1a; color:#e0e0e0; }"
            "QTextEdit:focus { border-color:#555555; }"
        )
        self.input_edit.installEventFilter(self)
        self.input_edit.document().contentsChanged.connect(self._resize_input)
        il.addWidget(self.input_edit, stretch=1)

        send_btn = QPushButton("发送")
        send_btn.setFixedSize(80, 40)
        send_btn.setStyleSheet(
            "QPushButton { background:#3b82f6; color:#fff; border-radius:8px; font-size:14px; }"
            "QPushButton:hover { background:#2563eb; }"
            "QPushButton:pressed { background:#1d4ed8; }"
        )
        send_btn.clicked.connect(self.send_message)
        il.addWidget(send_btn)
        rl.addWidget(inp_panel)

        splitter.addWidget(right)
        splitter.setSizes([280, 1120])
        root.addWidget(splitter)

        self.setStatusBar(QStatusBar())

        self._load_conversations()
        if not self.chat_manager.current_conversation_id and self.conv_list.count() > 0:
            self.conv_list.item(0).setSelected(True)
            self.select_conversation(self.conv_list.item(0))

    # ── 输入框高度自适应 ─────────────────────────────────────────────────────

    def _resize_input(self):
        if self.input_edit.height() != self.input_min_height:
            self.input_edit.setFixedHeight(self.input_min_height)

    # ── 对话列表 ─────────────────────────────────────────────────────────────

    def _load_conversations(self):
        self.conv_list.clear()
        for conv in self.chat_manager.get_conversation_list():
            item = QListWidgetItem(conv["title"])
            item.setData(Qt.ItemDataRole.UserRole, conv["id"])
            if conv["id"] == self.chat_manager.current_conversation_id:
                item.setSelected(True)
            self.conv_list.addItem(item)

    def new_conversation(self):
        self.chat_manager.create_conversation()
        if self.agent:
            self.agent.clear_history()
        self._load_conversations()
        self._clear_chat()
        self.statusBar().showMessage("新对话已创建")

    def select_conversation(self, item: QListWidgetItem):
        conv_id = item.data(Qt.ItemDataRole.UserRole)
        if self.chat_manager.select_conversation(conv_id):
            # 把历史消息同步给 Agent
            self._sync_agent_history()
            self._load_messages()
            self.statusBar().showMessage(f"对话: {item.text()}")

    def _conv_context_menu(self, pos):
        item = self.conv_list.itemAt(pos)
        if not item:
            return
        menu = QMenu()
        del_act = menu.addAction("删除")
        if menu.exec(self.conv_list.mapToGlobal(pos)) == del_act:
            self._delete_conversation(item.data(Qt.ItemDataRole.UserRole))

    def _delete_conversation(self, conv_id: str):
        if QMessageBox.question(
            self, "确认删除", "确定要删除这个对话吗？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        ) == QMessageBox.StandardButton.Yes:
            self.chat_manager.delete_conversation(conv_id)
            if self.agent:
                self.agent.clear_history()
            self._load_conversations()
            self._clear_chat()
            self.statusBar().showMessage("对话已删除")

    # ── 消息渲染 ─────────────────────────────────────────────────────────────

    def _load_messages(self):
        self._clear_chat()
        for msg in self.chat_manager.get_messages():
            self._add_bubble(msg["role"], msg["content"])
        self._update_bubble_widths()
        self._scroll_bottom_soon()

    def _clear_chat(self):
        while self.chat_layout.count():
            child = self.chat_layout.takeAt(0)
            if child.widget():
                child.widget().deleteLater()

    def _add_bubble(self, role: str, content: str) -> MessageBubble:
        bubble = MessageBubble(role, content)
        self.chat_layout.addWidget(bubble)
        bubble.set_max_width(self._bubble_max_width(role))
        return bubble

    def _bubble_max_width(self, role: str = "assistant") -> int:
        viewport_width = self.chat_area.viewport().width() if self.chat_area else self.width()
        ratio = (2 / 3) if role == "assistant" else 0.64
        return int(viewport_width * ratio)

    def _update_bubble_widths(self):
        for i in range(self.chat_layout.count()):
            item = self.chat_layout.itemAt(i)
            widget = item.widget() if item else None
            if isinstance(widget, MessageBubble):
                widget.set_max_width(self._bubble_max_width(widget.role))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_bubble_widths()

    def _scroll_bottom(self):
        self.chat_widget.adjustSize()
        self.chat_widget.updateGeometry()
        sb = self.chat_area.verticalScrollBar()
        sb.setValue(sb.maximum())

    def _scroll_bottom_soon(self):
        for delay in (0, 30, 100):
            QTimer.singleShot(delay, self._scroll_bottom)

    # ── Enter 键发送 ─────────────────────────────────────────────────────────

    def eventFilter(self, obj, event):
        if obj == self.input_edit and event.type() == event.Type.KeyPress:
            if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                if not (event.modifiers() & Qt.KeyboardModifier.ShiftModifier):
                    self.send_message()
                    return True
        return super().eventFilter(obj, event)

    # ── 发送消息 ─────────────────────────────────────────────────────────────

    def send_message(self):
        text = self.input_edit.toPlainText().strip()
        if not text:
            return
        if not self.agent:
            QMessageBox.warning(self, "错误", "Agent 未初始化，请先在设置中配置 API Key")
            return

        self._last_user_input = text
        self._last_user_timestamp = now_iso8601()
        self.input_edit.clear()

        self._add_bubble("user", text)
        self.assistant_bubble = self._add_bubble("assistant", "")
        self._assistant_showing_step_event = False
        self._assistant_finalized = False
        self._scroll_bottom_soon()

        self.statusBar().showMessage("Way 正在思考…")

        self.worker = AgentWorker(self.agent, text, self._last_user_timestamp)
        self.worker.chunk_received.connect(self._on_chunk)
        self.worker.step_event.connect(self._on_step_event)
        self.worker.finished.connect(self._on_finished)
        self.worker.error.connect(self._on_error)
        self.worker.start()

    def _on_chunk(self, chunk: str):
        if self._assistant_finalized:
            return
        if self.assistant_bubble:
            if self._assistant_showing_step_event:
                self.assistant_bubble.set_content("")
                self._assistant_showing_step_event = False
            self.assistant_bubble.append_text(chunk)
            self._scroll_bottom_soon()

    def _on_step_event(self, event: str):
        """InnerLoop 中间状态更新：状态栏和当前 assistant 气泡同步展示。"""
        # self.statusBar().showMessage(f"Way · {event}")
        if self.assistant_bubble and not self._assistant_finalized:
            self.assistant_bubble.set_content(f"{event}")
            self._assistant_showing_step_event = True
            self._scroll_bottom_soon()

    def _on_finished(self, full_reply: str):
        """OuterLoop 完成：commit 当前轮，持久化历史。"""
        self._assistant_finalized = True
        self._assistant_showing_step_event = False
        assistant_timestamp = now_iso8601()
        final_reply = self.agent.commit(
            self._last_user_input,
            full_reply,
            user_timestamp=self._last_user_timestamp,
            assistant_timestamp=assistant_timestamp,
        )
        if self.assistant_bubble:
            self.assistant_bubble.set_content(final_reply)
            self._scroll_bottom_soon()
        self.chat_manager.add_message(
            "user",
            self._last_user_input,
            timestamp=self._last_user_timestamp,
        )
        self.chat_manager.add_message(
            "assistant",
            final_reply,
            model=self.agent.provider_name,
            actions=self.agent.get_last_action_records(),
            timestamp=assistant_timestamp,
        )

        self.statusBar().showMessage(f"已就绪 | Way Agent · {self.agent.provider_name}")
        self._load_conversations()

    def _on_error(self, msg: str):
        self._assistant_finalized = True
        self._assistant_showing_step_event = False
        if self.assistant_bubble:
            self.assistant_bubble.set_content(f"⚠️ 出错了：{msg}")
            self._scroll_bottom_soon()
        self.statusBar().showMessage(f"错误 | {self.agent.provider_name if self.agent else ''}")

    # ── 设置 ─────────────────────────────────────────────────────────────────

    def open_settings(self):
        dlg = SettingsDialog(self.config, self.agent, self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self.config = load_config()
            self._init_agent()
            self._load_conversations()


# ── 入口 ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    window = ChatWindow()
    window.show()
    sys.exit(app.exec())
