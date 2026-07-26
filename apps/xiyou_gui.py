"""
西游团队 — PySide6 桌面 GUI（聊天框风格）.

启动方式:
    python -m apps.xiyou_gui

依赖:
    pip install pyside6 python-dotenv openai
"""

import asyncio
import os
import sys
from pathlib import Path

_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

try:
    from dotenv import load_dotenv
    load_dotenv(_project_root / ".env")
except ImportError:
    pass

from PySide6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLineEdit, QPushButton, QLabel, QApplication,
    QMessageBox, QScrollArea, QFrame, QSizePolicy, QSpacerItem,
    QTextEdit, QComboBox, QDialog, QListWidget, QListWidgetItem,
    QDialogButtonBox,
)
from PySide6.QtCore import Qt, Signal, QObject, QTimer, QMargins
from PySide6.QtGui import QFont, QTextCursor

from xiYouAgents.model.deepseek import DeepSeekModelProvider
from xiYouAgents.tool.registry import ToolRegistry
from apps.xiyou_team import XiYouTeam, XiYouTeamConfig
from apps.xiyou_team_p2p import P2PXiYouTeam, P2PXiYouTeamConfig
from apps.interaction_log import new_session_marker, log_display


# ======================================================================
# 角色定义
# ======================================================================

ROLE_COLORS = {
    "wukong":     "#E67E22",
    "bajie":      "#E74C3C",
    "tangseng":   "#F1C40F",
    "shaheshang": "#3498DB",
    "system":     "#7F8C8D",
    "user":       "#2ECC71",
}

ROLE_NAMES = {
    "wukong":     "悟空",
    "bajie":      "八戒",
    "tangseng":   "唐僧",
    "shaheshang": "沙僧",
    "system":     "系统",
    "user":       "我",
}

ROLE_AVATARS = {
    "wukong":     "悟",
    "bajie":      "八",
    "tangseng":   "唐",
    "shaheshang": "沙",
    "system":     "系",
    "user":       "我",
}

ROLE_BG = {
    "wukong":     "#E67E22",
    "bajie":      "#C0392B",
    "tangseng":   "#D4AC0D",
    "shaheshang": "#2471A3",
    "system":     "#5D6D7E",
    "user":       "#27AE60",
}


# ======================================================================
# 头像组件
# ======================================================================

class AvatarLabel(QLabel):
    """圆形头像 — 彩色背景 + 角色单字."""

    def __init__(self, role: str, size: int = 40):
        super().__init__()
        self.setFixedSize(size, size)
        self.setAlignment(Qt.AlignCenter)
        self.setText(ROLE_AVATARS.get(role, "?"))
        self.setFont(QFont("Microsoft YaHei", size // 2, QFont.Bold))
        bg = ROLE_BG.get(role, "#555")
        self.setStyleSheet(
            f"QLabel {{"
            f"  background-color: {bg};"
            f"  color: white;"
            f"  border-radius: {size // 2}px;"
            f"  font-weight: bold;"
            f"}}"
        )


# ======================================================================
# 聊天气泡
# ======================================================================

class ChatBubble(QFrame):
    """聊天消息 — 头像 + 角色名 + 内容气泡 (QTextEdit 支持增量)."""

    def __init__(self, role: str, initial_text: str = "", parent=None):
        super().__init__(parent)
        self._role = role
        self._last_height = 0
        color = ROLE_COLORS.get(role, "#999")

        self.setStyleSheet("ChatBubble { background: transparent; border: none; }")

        layout = QHBoxLayout(self)
        layout.setContentsMargins(8, 2, 8, 2)
        layout.setSpacing(10)

        avatar = AvatarLabel(role)
        layout.addWidget(avatar, alignment=Qt.AlignTop)

        right = QVBoxLayout()
        right.setSpacing(2)

        name_label = QLabel(ROLE_NAMES.get(role, role))
        name_label.setFont(QFont("Microsoft YaHei", 9, QFont.Bold))
        name_label.setStyleSheet(f"color: {color}; background: transparent; border: none;")
        right.addWidget(name_label)

        self._text = QTextEdit()
        self._text.setReadOnly(True)
        self._text.setFont(QFont("Microsoft YaHei", 10))
        self._text.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._text.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._text.setStyleSheet(
            f"QTextEdit {{"
            f"  background-color: #2C3E50;"
            f"  color: #ECF0F1;"
            f"  border-left: 3px solid {color};"
            f"  border-radius: 4px;"
            f"  padding: 6px 10px;"
            f"}}"
        )
        self._text.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        if initial_text:
            self._text.setPlainText(initial_text)
        self._auto_height()
        right.addWidget(self._text)

        layout.addLayout(right, stretch=1)

    def append_text(self, text: str) -> None:
        """增量追加文本（流式输出）."""
        self._text.moveCursor(QTextCursor.End)
        self._text.insertPlainText(text)
        self._auto_height()

    def get_content(self) -> str:
        return self._text.toPlainText()

    def _auto_height(self) -> None:
        """自适应高度 — 防 resize 死循环."""
        doc = self._text.document()
        doc.setDocumentMargin(2)
        w = self._text.viewport().width()
        if w > 10:
            doc.setTextWidth(w)
        h = int(doc.size().height()) + 8
        h = min(max(h, 20), 600)
        if abs(h - self._last_height) > 5:
            self._last_height = h
            self._text.setFixedHeight(h)


# ======================================================================
# 系统分隔线
# ======================================================================

class PhaseSeparator(QFrame):
    """阶段分隔 — 居中灰色文字."""

    def __init__(self, text: str):
        super().__init__()
        self.setStyleSheet("background: transparent; border: none;")

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 6, 0, 6)

        line = QLabel("─" * 30)
        line.setStyleSheet("color: #5D6D7E; background: transparent;")
        line.setAlignment(Qt.AlignCenter)
        layout.addWidget(line, stretch=1)

        label = QLabel(f"  {text}  ")
        label.setFont(QFont("Microsoft YaHei", 9, QFont.Bold))
        label.setStyleSheet("color: #BDC3C7; background: transparent;")
        layout.addWidget(label, alignment=Qt.AlignCenter)

        line2 = QLabel("─" * 30)
        line2.setStyleSheet("color: #5D6D7E; background: transparent;")
        layout.addWidget(line2, stretch=1)


# ======================================================================
# 聊天面板
# ======================================================================

class ChatPanel(QScrollArea):
    """可滚动聊天面板，支持逐 token 增量追加."""

    def __init__(self):
        super().__init__()
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setStyleSheet(
            "QScrollArea { background-color: #1A252F; border: none; }"
        )

        container = QWidget()
        container.setStyleSheet("background-color: #1A252F;")
        self._layout = QVBoxLayout(container)
        self._layout.setSpacing(4)
        self._layout.addStretch()
        self.setWidget(container)

        self._pending_bubble: ChatBubble | None = None
        self._pending_role: str = ""

    def append_token(self, role: str, text: str) -> None:
        """逐 token 追加: 同角色追加到当前气泡, 换角色新建."""
        if role == self._pending_role and self._pending_bubble is not None:
            self._pending_bubble.append_text(text)
        else:
            self._flush_bubble()
            self._pending_role = role
            self._layout.takeAt(self._layout.count() - 1)
            bubble = ChatBubble(role, text)
            self._layout.addWidget(bubble)
            self._layout.addStretch()
            self._pending_bubble = bubble
        QTimer.singleShot(20, self._scroll_bottom)

    def add_separator(self, text: str) -> None:
        self._flush_bubble()
        self._layout.takeAt(self._layout.count() - 1)
        self._layout.addWidget(PhaseSeparator(text))
        self._layout.addStretch()
        QTimer.singleShot(30, self._scroll_bottom)

    def _flush_bubble(self) -> None:
        self._pending_bubble = None
        self._pending_role = ""

    def clear(self) -> None:
        self._flush_bubble()
        while self._layout.count() > 1:
            item = self._layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        if self._layout.count() == 0:
            self._layout.addStretch()

    def _scroll_bottom(self) -> None:
        bar = self.verticalScrollBar()
        bar.setValue(bar.maximum())


# ======================================================================
# Worker — asyncio ↔ Qt 桥接
# ======================================================================

class TeamWorker(QObject):
    append_msg = Signal(str, str)   # role, content
    separator = Signal(str)          # phase text
    finished = Signal(str)
    error_occurred = Signal(str)

    def __init__(self, loop: asyncio.AbstractEventLoop):
        super().__init__()
        self._loop = loop
        self._team = None
        self._running = False

    def set_team(self, team: XiYouTeam) -> None:
        self._team = team

    def start(self, task: str, history: str = "",
              resume_session: str = "") -> None:
        if self._running:
            return
        self._running = True
        self._loop.call_soon_threadsafe(
            lambda: self._loop.create_task(
                self._run(task, history, resume_session)
            )
        )

    async def _run(self, task: str, history: str = "",
                   resume_session: str = "") -> None:
        try:
            from apps.interaction_log import log as ilog
            ilog.info(f"[用户] {task}")
            async for evt in self._team.stream(
                task, history=history, resume_session=resume_session,
            ):
                agent = evt["agent"]
                content = evt["content"]
                event = evt.get("event", "step")

                if event == "round_start" and agent == "system":
                    self.separator.emit(content)
                elif event == "step" and agent == "system":
                    self.separator.emit(content)
                elif content.strip():
                    self.append_msg.emit(agent, content)

            self._running = False
            self.finished.emit("完成")
        except Exception as exc:
            self._running = False
            self.error_occurred.emit(str(exc))


# ======================================================================
# Session 列表对话框
# ======================================================================

class SessionListDialog(QDialog):
    """历史会话列表对话框."""

    def __init__(self, sessions: list, parent=None):
        super().__init__(parent)
        self.setWindowTitle("历史会话")
        self.resize(500, 350)
        self.setMinimumSize(400, 250)
        self.selected_id: str = ""
        self.setStyleSheet(
            "QDialog { background-color: #1A252F; color: #ECF0F1; }"
            "QLabel { color: #BDC3C7; }"
        )

        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        title = QLabel("选择一个历史会话继续对话:")
        title.setFont(QFont("Microsoft YaHei", 11))
        layout.addWidget(title)

        self.list_widget = QListWidget()
        self.list_widget.setStyleSheet(
            "QListWidget {"
            "  background-color: #2C3E50; border: 1px solid #4A6984;"
            "  border-radius: 6px; color: #ECF0F1; font-size: 12px;"
            "}"
            "QListWidget::item { padding: 10px 12px; border-bottom: 1px solid #34495E; }"
            "QListWidget::item:hover { background-color: #34495E; }"
            "QListWidget::item:selected { background-color: #E67E22; }"
        )
        for s in sessions:
            label = f"{s.updated_at[:10]}  |  {s.task[:60]}{'...' if len(s.task) > 60 else ''}"
            item = QListWidgetItem(label)
            item.setData(Qt.UserRole, s.id)
            item.setToolTip(
                f"任务: {s.task}\n"
                f"轮数: {s.turn_count}\n"
                f"最后发言: {s.last_speaker}\n"
                f"更新时间: {s.updated_at}"
            )
            self.list_widget.addItem(item)

        self.list_widget.itemDoubleClicked.connect(self._on_accept)
        layout.addWidget(self.list_widget, stretch=1)

        # 底部按钮
        btn_layout = QHBoxLayout()
        btn_layout.addStretch()

        delete_btn = QPushButton("删除选中")
        delete_btn.setFixedSize(80, 32)
        delete_btn.clicked.connect(self._on_delete)
        delete_btn.setStyleSheet(
            "QPushButton { background-color: #C0392B; color: white;"
            "  border-radius: 4px; font-size: 12px; }"
            "QPushButton:hover { background-color: #E74C3C; }"
        )
        btn_layout.addWidget(delete_btn)

        cancel_btn = QPushButton("取消")
        cancel_btn.setFixedSize(60, 32)
        cancel_btn.clicked.connect(self.reject)
        cancel_btn.setStyleSheet(
            "QPushButton { background-color: #34495E; color: #BDC3C7;"
            "  border-radius: 4px; font-size: 12px; }"
            "QPushButton:hover { color: white; }"
        )
        btn_layout.addWidget(cancel_btn)

        open_btn = QPushButton("打开")
        open_btn.setFixedSize(60, 32)
        open_btn.clicked.connect(self._on_accept)
        open_btn.setStyleSheet(
            "QPushButton { background-color: #E67E22; color: white;"
            "  border-radius: 4px; font-size: 12px; font-weight: bold; }"
            "QPushButton:hover { background-color: #F39C12; }"
        )
        btn_layout.addWidget(open_btn)

        layout.addLayout(btn_layout)

    def _on_accept(self) -> None:
        item = self.list_widget.currentItem()
        if item:
            self.selected_id = item.data(Qt.UserRole)
            self.accept()

    def _on_delete(self) -> None:
        item = self.list_widget.currentItem()
        if item is None:
            return
        sid = item.data(Qt.UserRole)
        reply = QMessageBox.question(
            self, "确认删除",
            f"确定要删除该会话吗？\n此操作不可撤销。",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        )
        if reply == QMessageBox.Yes:
            from apps.session_manager import SessionManager
            SessionManager().delete(sid)
            row = self.list_widget.currentRow()
            self.list_widget.takeItem(row)


# ======================================================================
# 主窗口
# ======================================================================

class XiYouWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("西游团队 · 多智能体协作")
        self.resize(900, 700)
        self.setMinimumSize(600, 400)

        self._team: XiYouTeam | P2PXiYouTeam | None = None
        self._mode = "p2p"
        self._conversation_history = ""
        self._session_id = ""
        try:
            self._loop = asyncio.get_event_loop()
        except RuntimeError:
            self._loop = asyncio.new_event_loop()
            asyncio.set_event_loop(self._loop)
        self._worker = TeamWorker(self._loop)

        if not os.getenv("DEEPSEEK_API_KEY"):
            QMessageBox.warning(
                self, "配置缺失",
                "未检测到 DEEPSEEK_API_KEY。\n请在 .env 文件中配置。"
            )

        self._init_ui()
        self._connect_signals()

    # ==================================================================
    # UI
    # ==================================================================

    def _init_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setSpacing(0)
        root.setContentsMargins(0, 0, 0, 0)

        # ── 顶部标题栏 ──
        header = QWidget()
        header.setStyleSheet(
            "background-color: #1A1A2E; border-bottom: 2px solid #E67E22;"
        )
        header.setFixedHeight(44)
        hl = QHBoxLayout(header)
        hl.setContentsMargins(14, 0, 14, 0)
        title = QLabel("西游团队 · 多智能体协作")
        title.setFont(QFont("Microsoft YaHei", 13, QFont.Bold))
        title.setStyleSheet("color: #ECF0F1; border: none;")
        hl.addWidget(title)
        hl.addStretch()
        version = QLabel("v0.1")
        version.setStyleSheet("color: #7F8C8D; border: none;")
        hl.addWidget(version)
        root.addWidget(header)

        # ── 聊天面板 ──
        self.chat = ChatPanel()
        root.addWidget(self.chat, stretch=1)

        # ── 底部输入栏 ──
        bar = QWidget()
        bar.setStyleSheet("background-color: #1A1A2E;")
        bar.setFixedHeight(52)
        bl = QHBoxLayout(bar)
        bl.setContentsMargins(10, 6, 10, 6)
        bl.setSpacing(8)

        self.task_input = QLineEdit()
        self.task_input.setPlaceholderText("输入任务，例如: 为电商系统设计用户认证方案")
        self.task_input.returnPressed.connect(self._on_start)
        self.task_input.setStyleSheet(
            "QLineEdit {"
            "  background-color: #2C3E50; border: 1px solid #4A6984;"
            "  border-radius: 6px; padding: 8px 14px; color: #ECF0F1;"
            "  font-size: 13px;"
            "}"
            "QLineEdit:focus { border-color: #E67E22; }"
        )
        bl.addWidget(self.task_input, stretch=1)

        self.mode_selector = QComboBox()
        self.mode_selector.addItems(["P2P 模式", "中心化模式"])
        self.mode_selector.setCurrentIndex(0)  # 默认 P2P
        self.mode_selector.setFixedWidth(110)
        self.mode_selector.currentIndexChanged.connect(self._on_mode_changed)
        self.mode_selector.setStyleSheet(
            "QComboBox {"
            "  background-color: #2C3E50; border: 1px solid #4A6984;"
            "  border-radius: 6px; padding: 6px 10px; color: #ECF0F1;"
            "  font-size: 12px;"
            "}"
            "QComboBox:hover { border-color: #E67E22; }"
            "QComboBox::drop-down { border: none; }"
        )
        bl.addWidget(self.mode_selector)

        self.history_btn = QPushButton("历史")
        self.history_btn.setFixedSize(50, 36)
        self.history_btn.setToolTip("查看历史会话")
        self.history_btn.clicked.connect(self._on_show_history)
        self.history_btn.setStyleSheet(
            "QPushButton {"
            "  background-color: #34495E; color: #BDC3C7;"
            "  font-weight: bold; font-size: 12px;"
            "  border-radius: 6px;"
            "}"
            "QPushButton:hover { background-color: #4A6984; color: white; }"
        )
        bl.addWidget(self.history_btn)

        self.new_session_btn = QPushButton("＋")
        self.new_session_btn.setFixedSize(30, 36)
        self.new_session_btn.setToolTip("开启新会话 (清除历史)")
        self.new_session_btn.clicked.connect(self._on_new_session)
        self.new_session_btn.setStyleSheet(
            "QPushButton {"
            "  background-color: #34495E; color: #BDC3C7;"
            "  font-weight: bold; font-size: 16px;"
            "  border-radius: 6px;"
            "}"
            "QPushButton:hover { background-color: #4A6984; color: white; }"
        )
        bl.addWidget(self.new_session_btn)

        self.start_btn = QPushButton("发送")
        self.start_btn.setFixedSize(60, 36)
        self.start_btn.clicked.connect(self._on_start)
        self.start_btn.setStyleSheet(
            "QPushButton {"
            "  background-color: #E67E22; color: white;"
            "  font-weight: bold; font-size: 13px;"
            "  border-radius: 6px;"
            "}"
            "QPushButton:hover { background-color: #F39C12; }"
            "QPushButton:disabled { background-color: #5D6D7E; }"
        )
        bl.addWidget(self.start_btn)

        root.addWidget(bar)

        # ── 底部状态 ──
        self.status_label = QLabel("就绪")
        self.status_label.setFixedHeight(22)
        self.status_label.setFont(QFont("Microsoft YaHei", 8))
        self.status_label.setStyleSheet(
            "color: #7F8C8D; padding: 2px 14px; background-color: #1A252F; border: none;"
        )
        root.addWidget(self.status_label)

    # ==================================================================
    # 信号
    # ==================================================================

    def _connect_signals(self) -> None:
        w = self._worker
        w.append_msg.connect(self._on_msg)
        w.separator.connect(self._on_separator)
        w.finished.connect(self._on_finished)
        w.error_occurred.connect(self._on_error)

    # ==================================================================
    # 业务逻辑
    # ==================================================================

    def _on_start(self) -> None:
        task = self.task_input.text().strip()
        if not task:
            return

        if self._team is None:
            self._team = self._create_team()
            self._conversation_history = ""

        self._worker.set_team(self._team)

        self.start_btn.setEnabled(False)
        self.task_input.setEnabled(False)
        self.status_label.setText("执行中...")

        # 追加用户消息到对话（不清空历史）
        self.chat.add_separator("── 用户发言 ──")
        self.chat.append_token("user", task)
        log_display("user", task)
        self._conversation_history += f"\n\n【用户】{task}"

        resume = getattr(self, '_session_id', '') or ''
        self._worker.start(task, self._conversation_history, resume_session=resume)

    def _on_new_session(self) -> None:
        """清除历史，开启新会话."""
        self._cleanup_team()
        self._conversation_history = ""
        self._session_id = ""
        self._team = None
        self.chat.clear()
        self.status_label.setText("新会话已开启")
        new_session_marker()

    def _on_show_history(self) -> None:
        """弹出历史会话列表对话框."""
        from apps.session_manager import SessionManager
        sm = SessionManager()
        sessions = sm.list_sessions()

        if not sessions:
            QMessageBox.information(self, "历史会话", "暂无历史会话。")
            return

        dlg = SessionListDialog(sessions, self)
        if dlg.exec() == QDialog.Accepted and dlg.selected_id:
            self._load_session(dlg.selected_id)

    def _load_session(self, session_id: str) -> None:
        """加载历史 session 并恢复上下文."""
        from apps.session_manager import SessionManager
        sm = SessionManager()
        session = sm.load(session_id)
        if session is None:
            QMessageBox.warning(self, "加载失败", f"无法加载会话: {session_id}")
            return

        # 清理旧状态
        self._cleanup_team()

        # 创建新 team
        self._team = self._create_team()

        # 恢复对话历史到聊天面板
        self.chat.clear()
        self._conversation_history = session.conversation
        self._session_id = session.id

        # 渲染历史消息 — 根据【角色名】标记追踪当前说话人
        # 反向映射: 中文显示名 → 内部角色 key
        _REVERSE_ROLE: dict[str, str] = {v: k for k, v in ROLE_NAMES.items()}
        current_role = "system"

        for line in session.conversation.split("\n"):
            stripped = line.strip()
            if not stripped:
                continue

            # 1) 【角色名】标记行 — 切换当前角色，支持同行内容
            if stripped.startswith("【") and "】" in stripped:
                # 取角色名: 【悟空】→ 悟空
                end = stripped.index("】")
                display_name = stripped[1:end]
                current_role = _REVERSE_ROLE.get(display_name, display_name)
                # 同一行】后面可能还有内容
                tail = stripped[end + 1:].strip()
                if tail and current_role in ROLE_NAMES:
                    self.chat.append_token(current_role, tail)
                continue

            # 2) 阶段分隔线
            if stripped.startswith("──") and stripped.endswith("──"):
                self.chat.add_separator(stripped.strip("──"))
                continue

            # 3) 普通内容行 — 使用当前追踪的角色
            if current_role in ROLE_NAMES:
                self.chat.append_token(current_role, stripped)
            else:
                self.chat.append_token("system", stripped)

        self.status_label.setText(f"已恢复会话: {session.task[:30]}...")
        new_session_marker()
        log_display("system", f"已恢复会话: {session.id} | {session.task[:50]}")

    def _on_mode_changed(self, index: int) -> None:
        self._cleanup_team()
        self._mode = "p2p" if index == 0 else "center"
        self._team = None

    def _create_team(self):
        pro = DeepSeekModelProvider(model_id="deepseek-v4-pro")
        flash = DeepSeekModelProvider(model_id="deepseek-v4-flash")

        if self._mode == "p2p":
            config = P2PXiYouTeamConfig(
                wukong_model=pro, bajie_model=pro,
                tangseng_model=pro, shaheshang_model=flash,
                tools=ToolRegistry(), debate_rounds=2,
            )
            return P2PXiYouTeam(config)
        else:
            config = XiYouTeamConfig(
                wukong_model=pro, bajie_model=pro,
                tangseng_model=pro, shaheshang_model=flash,
                tools=ToolRegistry(), debate_rounds=2,
            )
            return XiYouTeam(config)

    # ==================================================================
    # UI 更新
    # ==================================================================

    def _on_msg(self, role: str, content: str) -> None:
        self.chat.append_token(role, content)
        if not hasattr(self, '_last_log_role') or self._last_log_role != role:
            # 角色切换: 先落盘上一个角色的内容, 再开始新缓冲
            self._flush_log_buffer()
            self._last_log_role = role
            self._log_buffer = content
        else:
            self._log_buffer += content

    def _on_separator(self, text: str) -> None:
        self.chat.add_separator(text)
        self._flush_log_buffer()
        log_display("system", text)

    def _flush_log_buffer(self) -> None:
        if hasattr(self, '_log_buffer') and self._log_buffer and \
           hasattr(self, '_last_log_role') and self._last_log_role:
            log_display(self._last_log_role, self._log_buffer)
            self._last_log_role = ""
            self._log_buffer = ""

    def _on_finished(self, msg: str) -> None:
        self._flush_log_buffer()
        self.start_btn.setEnabled(True)
        self.task_input.setEnabled(True)
        self.status_label.setText(msg)

    def _on_error(self, error: str) -> None:
        self.start_btn.setEnabled(True)
        self.task_input.setEnabled(True)
        self.status_label.setText(f"错误: {error}")
        self.chat.add_separator(f"错误: {error}")
        QMessageBox.critical(self, "执行错误", error)

    # ==================================================================
    # 资源清理
    # ==================================================================

    def _cleanup_team(self) -> None:
        """关闭团队，释放 MemoryManager 和 SQLite 连接."""
        if self._team is not None:
            try:
                # close() is async, schedule on event loop
                coro = self._team.close()
                future = asyncio.run_coroutine_threadsafe(coro, self._loop)
                future.result(timeout=3.0)
            except Exception:
                pass

    def closeEvent(self, event) -> None:
        """窗口关闭时清理资源."""
        self._cleanup_team()
        self._loop.call_soon_threadsafe(self._loop.stop)
        super().closeEvent(event)


# ======================================================================
# 入口
# ======================================================================

def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")

    # ── asyncio ↔ Qt 桥接 ──
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    def _pump_async():
        loop.call_soon(lambda: loop.stop())
        loop.run_forever()

    timer = QTimer()
    timer.timeout.connect(_pump_async)
    timer.start(10)

    # ── 全局暗色主题 ──
    app.setStyleSheet("""
        QMainWindow { background-color: #1A252F; }
        QScrollBar:vertical {
            background: #1A252F; width: 8px;
        }
        QScrollBar::handle:vertical {
            background: #34495E; border-radius: 4px; min-height: 30px;
        }
        QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
            height: 0px;
        }
    """)

    window = XiYouWindow()
    window.show()
    exit_code = app.exec()

    loop.stop()
    loop.close()
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
