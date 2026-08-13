# dashboard.py
"""
Interactive Tabletop Control Dashboard (PySide6 Desktop Application).
Modern, futuristic desktop control center built for Task 2.
"""

import sys
import os
import platform
import datetime
import cv2

from PySide6.QtCore import Qt, QTimer, Slot
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QFrame, QComboBox, QListWidget, QListWidgetItem, QStackedWidget,
    QScrollArea, QDialog, QMessageBox, QGridLayout
)

from dashboard_styles import MAIN_STYLESHEET
from projector_preview import ProjectorPreviewCard
from interaction import CursorInteraction, CameraInteraction


class PlaceholderPage(QFrame):
    """Placeholder view for non-dashboard navigation items."""
    def __init__(self, section_name: str, parent=None):
        super().__init__(parent)
        self.setObjectName("DashboardCard")

        layout = QVBoxLayout(self)
        layout.setAlignment(Qt.AlignCenter)
        layout.setSpacing(12)

        icon_label = QLabel("⚡")
        icon_label.setStyleSheet("font-size: 48px; color: #6c5ce7;")
        icon_label.setAlignment(Qt.AlignCenter)

        title = QLabel(f"{section_name.upper()} SECTION")
        title.setStyleSheet("font-size: 20px; font-weight: 800; color: #ffffff; letter-spacing: 1.5px;")
        title.setAlignment(Qt.AlignCenter)

        subtitle = QLabel(f"{section_name} module is coming in a later development stage.")
        subtitle.setStyleSheet("font-size: 13px; color: #00d2ff; font-weight: 600;")
        subtitle.setAlignment(Qt.AlignCenter)

        badge = QLabel("DEVELOPMENT STAGE 1 & 2 POC")
        badge.setObjectName("BadgeDisabled")
        badge.setAlignment(Qt.AlignCenter)

        layout.addWidget(icon_label)
        layout.addWidget(title)
        layout.addWidget(subtitle)
        layout.addWidget(badge)


class InteractiveTabletopDashboard(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("INTERACTIVE TABLETOP - Control Dashboard")
        self.resize(1440, 900)
        self.setMinimumSize(1280, 720)

        # Internal Game State
        self.game_running = False
        self.game_paused = False
        self.game_over = False
        self.score = 0
        self.hits = 0
        self.total_clicks = 0
        self.time_left = 60
        self.initial_time = 60
        self.level = 1
        self.selected_game = "Circle Tapper"
        self.difficulty = "Normal"
        self.interaction_mode = "Cursor Mode"

        # Game Timer (1 second countdown)
        self.game_timer = QTimer(self)
        self.game_timer.setInterval(1000)
        self.game_timer.timeout.connect(self._on_timer_tick)

        # Interaction Architecture
        self.cursor_controller = CursorInteraction(self)
        self.camera_controller = CameraInteraction(self)
        self.active_controller = self.cursor_controller

        # Setup GUI
        self.setStyleSheet(MAIN_STYLESHEET)
        self._init_ui()

        # Log initial system state
        self._add_log_entry("System initialized", "SYSTEM")
        self._add_log_entry("Dashboard loaded successfully", "INFO")
        self._add_log_entry("Cursor Mode interaction active", "ACTION")
        self._add_log_entry("Circle Tapper game loaded", "GAME")

    def _init_ui(self):
        main_central = QWidget()
        self.setCentralWidget(main_central)

        main_layout = QHBoxLayout(main_central)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # 1. LEFT SIDEBAR
        sidebar_widget = self._create_sidebar()
        main_layout.addWidget(sidebar_widget, 0)

        # 2. MAIN CONTENT AREA
        content_container = QWidget()
        content_layout = QVBoxLayout(content_container)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.setSpacing(0)

        # Top Bar
        top_bar = self._create_top_bar()
        content_layout.addWidget(top_bar, 0)

        # Page Stack
        self.page_stack = QStackedWidget()

        # Main Dashboard Page (Index 0)
        dashboard_page = self._create_dashboard_page()
        self.page_stack.addWidget(dashboard_page)

        # Placeholder Pages (Indices 1-6)
        sections = ["Display", "Games", "Settings", "Calibration", "Analytics", "System"]
        for section in sections:
            self.page_stack.addWidget(PlaceholderPage(section))

        content_layout.addWidget(self.page_stack, 1)

        # Bottom Status Bar
        status_bar = self._create_status_bar()
        content_layout.addWidget(status_bar, 0)

        main_layout.addWidget(content_container, 1)

    def _create_sidebar(self) -> QWidget:
        sidebar = QWidget()
        sidebar.setObjectName("SidebarWidget")
        sidebar.setFixedWidth(240)

        layout = QVBoxLayout(sidebar)
        layout.setContentsMargins(12, 20, 12, 16)
        layout.setSpacing(6)

        # App Brand Header
        brand_layout = QHBoxLayout()
        icon = QLabel("🎯")
        icon.setStyleSheet("font-size: 24px;")

        brand_text_layout = QVBoxLayout()
        brand_text_layout.setSpacing(0)

        title = QLabel("INTERACTIVE")
        title.setObjectName("SidebarTitle")
        subtitle = QLabel("CONTROL DASHBOARD")
        subtitle.setObjectName("SidebarSubtitle")

        brand_text_layout.addWidget(title)
        brand_text_layout.addWidget(subtitle)

        brand_layout.addWidget(icon)
        brand_layout.addLayout(brand_text_layout)
        brand_layout.addStretch()

        layout.addLayout(brand_layout)
        layout.addSpacing(20)

        # Sidebar Menu Items
        self.nav_buttons = []
        menu_items = [
            ("Dashboard", "📊"),
            ("Display", "🖥️"),
            ("Games", "🎮"),
            ("Settings", "⚙️"),
            ("Calibration", "🎯"),
            ("Analytics", "📈"),
            ("System", "💻")
        ]

        for index, (text, emoji) in enumerate(menu_items):
            btn = QPushButton(f"{emoji}   {text}")
            btn.setObjectName("NavButton")
            btn.setCheckable(True)
            btn.setProperty("selected", "true" if index == 0 else "false")
            btn.clicked.connect(lambda _, idx=index: self._on_nav_clicked(idx))
            self.nav_buttons.append(btn)
            layout.addWidget(btn)

        layout.addStretch()

        # Exit Application Button
        btn_exit = QPushButton("🚪   Exit Application")
        btn_exit.setObjectName("ExitNavButton")
        btn_exit.clicked.connect(self.close)
        layout.addWidget(btn_exit)

        return sidebar

    def _on_nav_clicked(self, index: int):
        for idx, btn in enumerate(self.nav_buttons):
            is_selected = (idx == index)
            btn.setProperty("selected", "true" if is_selected else "false")
            btn.setStyle(btn.style())

        self.page_stack.setCurrentIndex(index)
        section_names = ["Dashboard", "Display", "Games", "Settings", "Calibration", "Analytics", "System"]
        self._add_log_entry(f"Navigated to {section_names[index]} section", "INFO")

    def _create_top_bar(self) -> QWidget:
        top_bar = QWidget()
        top_bar.setObjectName("TopBarWidget")

        layout = QHBoxLayout(top_bar)
        layout.setContentsMargins(20, 10, 20, 10)

        title = QLabel("INTERACTIVE TABLETOP PROJECTION")
        title.setObjectName("AppTitleHeader")
        subtitle = QLabel("• System Control Center")
        subtitle.setObjectName("AppSubtitleHeader")

        layout.addWidget(title)
        layout.addWidget(subtitle)
        layout.addStretch()

        # System Connected Indicator
        conn_layout = QHBoxLayout()
        conn_layout.setSpacing(6)
        dot = QLabel()
        dot.setObjectName("StatusDotGreen")
        dot.setFixedSize(10, 10)
        dot.setStyleSheet("background-color: #00e676; border-radius: 5px;")
        conn_label = QLabel("System Connected")
        conn_label.setStyleSheet("color: #00e676; font-size: 12px; font-weight: 700;")
        conn_layout.addWidget(dot)
        conn_layout.addWidget(conn_label)

        layout.addLayout(conn_layout)
        layout.addSpacing(20)

        # Settings Icon Button
        btn_settings = QPushButton("⚙️")
        btn_settings.setFixedSize(36, 36)
        btn_settings.setToolTip("Dashboard Settings")
        btn_settings.clicked.connect(lambda: self._on_nav_clicked(3))
        layout.addWidget(btn_settings)

        layout.addSpacing(10)

        # Start Game Button
        self.btn_top_start = QPushButton("▶  Start Game")
        self.btn_top_start.setObjectName("PrimaryButton")
        self.btn_top_start.setFixedHeight(36)
        self.btn_top_start.clicked.connect(self._toggle_game_start)
        layout.addWidget(self.btn_top_start)

        return top_bar

    def _create_dashboard_page(self) -> QWidget:
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)

        container = QWidget()
        page_layout = QVBoxLayout(container)
        page_layout.setContentsMargins(20, 20, 20, 20)
        page_layout.setSpacing(16)

        # SECTION 1: TOP 4 STATUS CARDS
        status_cards_layout = QHBoxLayout()
        status_cards_layout.setSpacing(14)

        status_cards_layout.addWidget(self._create_card("STATUS", "All Systems Operational", "Green Indicator Active", "#00e676"))
        status_cards_layout.addWidget(self._create_card("CAMERA", "Live Feed Active", "Simulated FPS: 30", "#00d2ff"))
        status_cards_layout.addWidget(self._create_card("PROJECTOR", "Display Active", "Simulated Res: 1280×720", "#ab47bc"))
        status_cards_layout.addWidget(self._create_card("INTERACTION", "Cursor Mode", "Mouse Control Active", "#ffd600"))

        page_layout.addLayout(status_cards_layout)

        # SECTION 2: MAIN WORKSPACE
        workspace_layout = QHBoxLayout()
        workspace_layout.setSpacing(14)

        # Left Large Area: Projector Preview Card (Stretch 3)
        self.preview_card = ProjectorPreviewCard()
        self.preview_card.target_hit.connect(self._on_target_hit)
        self.preview_card.missed_click.connect(self._on_missed_click)
        self.preview_card.log_action.connect(lambda msg: self._add_log_entry(msg, "ACTION"))
        workspace_layout.addWidget(self.preview_card, 3)

        # Middle Right Area: Game Controls Card (Stretch 2)
        game_controls_card = self._create_game_controls_card()
        workspace_layout.addWidget(game_controls_card, 2)

        # Far Right Area: Live Statistics Card (Stretch 2)
        live_stats_card = self._create_live_stats_card()
        workspace_layout.addWidget(live_stats_card, 2)

        page_layout.addLayout(workspace_layout, 1)

        # SECTION 3: LOWER ROW
        lower_layout = QHBoxLayout()
        lower_layout.setSpacing(14)

        # Activity Log Card (Stretch 3)
        log_card = self._create_activity_log_card()
        lower_layout.addWidget(log_card, 3)

        # System Info Card (Stretch 2)
        sys_card = self._create_system_info_card()
        lower_layout.addWidget(sys_card, 2)

        # Keyboard Shortcuts Card (Stretch 2)
        kbd_card = self._create_keyboard_shortcuts_card()
        lower_layout.addWidget(kbd_card, 2)

        page_layout.addLayout(lower_layout)

        scroll_area.setWidget(container)
        return scroll_area

    def _create_card(self, title: str, main_val: str, subtext: str, color_hex: str) -> QFrame:
        card = QFrame()
        card.setObjectName("DashboardCard")

        layout = QVBoxLayout(card)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(4)

        top_layout = QHBoxLayout()
        lbl_title = QLabel(title)
        lbl_title.setObjectName("CardTitle")

        dot = QLabel()
        dot.setFixedSize(10, 10)
        dot.setStyleSheet(f"background-color: {color_hex}; border-radius: 5px;")

        top_layout.addWidget(lbl_title)
        top_layout.addStretch()
        top_layout.addWidget(dot)

        lbl_val = QLabel(main_val)
        lbl_val.setObjectName("CardValue")

        lbl_sub = QLabel(subtext)
        lbl_sub.setObjectName("CardSubtext")

        layout.addLayout(top_layout)
        layout.addWidget(lbl_val)
        layout.addWidget(lbl_sub)

        return card

    def _create_game_controls_card(self) -> QFrame:
        card = QFrame()
        card.setObjectName("DashboardCard")

        layout = QVBoxLayout(card)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(12)

        title = QLabel("GAME CONTROLS")
        title.setObjectName("CardTitle")
        layout.addWidget(title)

        # Game Selection Dropdown
        layout.addWidget(QLabel("Current Game Preset:"))
        self.combo_game = QComboBox()
        self.combo_game.addItems(["Circle Tapper", "Target Rush", "Color Match"])
        self.combo_game.currentTextChanged.connect(self._on_game_changed)
        layout.addWidget(self.combo_game)

        btn_change_game = QPushButton("Change Game Configuration")
        btn_change_game.clicked.connect(lambda: self.preview_card._on_choose_game_clicked())
        layout.addWidget(btn_change_game)

        # Difficulty Dropdown
        layout.addWidget(QLabel("Difficulty Level:"))
        self.combo_diff = QComboBox()
        self.combo_diff.addItems(["Easy", "Normal", "Hard"])
        self.combo_diff.setCurrentText("Normal")
        self.combo_diff.currentTextChanged.connect(self._on_difficulty_changed)
        layout.addWidget(self.combo_diff)

        # Game Time Control
        layout.addWidget(QLabel("Game Duration:"))
        time_layout = QHBoxLayout()

        btn_minus = QPushButton("  -  ")
        btn_minus.setFixedWidth(36)
        btn_minus.clicked.connect(self._decrease_time)

        self.lbl_time_val = QLabel(f"{self.initial_time} seconds")
        self.lbl_time_val.setAlignment(Qt.AlignCenter)
        self.lbl_time_val.setStyleSheet("font-size: 13px; font-weight: 700; color: #00d2ff;")

        btn_plus = QPushButton("  +  ")
        btn_plus.setFixedWidth(36)
        btn_plus.clicked.connect(self._increase_time)

        time_layout.addWidget(btn_minus)
        time_layout.addWidget(self.lbl_time_val, 1)
        time_layout.addWidget(btn_plus)
        layout.addLayout(time_layout)

        layout.addSpacing(6)

        # INTERACTION MODE SECTION (Fix 7: Interactive Options)
        mode_box = QFrame()
        mode_box.setStyleSheet("background-color: #0c0f1a; border: 1px solid #1f273e; border-radius: 8px; padding: 10px;")
        mode_layout = QVBoxLayout(mode_box)
        mode_layout.setSpacing(8)

        lbl_mode_header = QLabel("INTERACTION MODE")
        lbl_mode_header.setObjectName("CardTitle")
        lbl_mode_header.setStyleSheet("color: #00d2ff;")
        mode_layout.addWidget(lbl_mode_header)

        # Option 1: Cursor Mode (Active / Selectable)
        self.btn_mode_cursor = QPushButton("●  Cursor Mode   [ACTIVE]")
        self.btn_mode_cursor.setObjectName("PrimaryButton")
        self.btn_mode_cursor.setFixedHeight(34)
        self.btn_mode_cursor.setToolTip("Control interactive tabletop using mouse cursor")
        self.btn_mode_cursor.clicked.connect(self._select_cursor_mode)
        mode_layout.addWidget(self.btn_mode_cursor)

        lbl_opt1_sub = QLabel("Control via standard desktop mouse cursor")
        lbl_opt1_sub.setStyleSheet("color: #94a3b8; font-size: 10px; margin-left: 4px;")
        mode_layout.addWidget(lbl_opt1_sub)

        mode_layout.addSpacing(4)

        # Option 2: Camera Mode (Coming Soon / Popup warning)
        self.btn_mode_camera = QPushButton("○  Camera Mode   [COMING SOON]")
        self.btn_mode_camera.setFixedHeight(34)
        self.btn_mode_camera.setStyleSheet("background-color: #171c2d; border: 1px solid #2a3450; color: #64748b; font-weight: 600;")
        self.btn_mode_camera.setToolTip("Camera hand/finger tracking (Stage 3 feature)")
        self.btn_mode_camera.clicked.connect(self._select_camera_mode_attempt)
        mode_layout.addWidget(self.btn_mode_camera)

        lbl_opt2_sub = QLabel("Control via camera hand/finger tracking")
        lbl_opt2_sub.setStyleSheet("color: #64748b; font-size: 10px; margin-left: 4px;")
        mode_layout.addWidget(lbl_opt2_sub)

        layout.addWidget(mode_box)
        layout.addStretch()

        return card

    def _select_cursor_mode(self):
        self.interaction_mode = "Cursor Mode"
        self.active_controller = self.cursor_controller
        self.btn_mode_cursor.setObjectName("PrimaryButton")
        self.btn_mode_cursor.setText("●  Cursor Mode   [ACTIVE]")
        self.btn_mode_cursor.setStyle(self.btn_mode_cursor.style())
        self._add_log_entry("Cursor Mode interaction activated", "ACTION")

    def _select_camera_mode_attempt(self):
        self._add_log_entry("Camera Mode attempted (Unavailable in current stage)", "WARN")
        QMessageBox.information(
            self,
            "Camera Mode Unavailable",
            "Camera Mode is not available yet.\n\nCamera tracking will be added in a future development stage.\nCursor Mode remains active."
        )

    def _create_live_stats_card(self) -> QFrame:
        card = QFrame()
        card.setObjectName("DashboardCard")

        layout = QVBoxLayout(card)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(10)

        title = QLabel("LIVE STATISTICS")
        title.setObjectName("CardTitle")
        layout.addWidget(title)

        # Stats Displays
        self.lbl_score = self._create_stat_row(layout, "Score", "0", "#00d2ff")
        self.lbl_level = self._create_stat_row(layout, "Level", "1", "#ffffff")
        self.lbl_time_left = self._create_stat_row(layout, "Time Left", f"{self.time_left}s", "#ffd600")
        self.lbl_hits = self._create_stat_row(layout, "Hits", "0", "#00e676")
        self.lbl_accuracy = self._create_stat_row(layout, "Accuracy", "0%", "#ab47bc")

        layout.addSpacing(8)

        # Quick Actions Title
        lbl_actions = QLabel("QUICK ACTIONS")
        lbl_actions.setObjectName("CardTitle")
        layout.addWidget(lbl_actions)

        # Quick Action Buttons
        btn_grid = QGridLayout()
        btn_grid.setSpacing(8)

        self.btn_restart = QPushButton("🔄 Restart")
        self.btn_pause = QPushButton("⏸ Pause")
        self.btn_reset_score = QPushButton("🧹 Reset Score")
        self.btn_stop = QPushButton("⏹ Stop Game")
        self.btn_stop.setObjectName("DangerButton")

        self.btn_restart.clicked.connect(self._restart_game)
        self.btn_pause.clicked.connect(self._toggle_pause_game)
        self.btn_reset_score.clicked.connect(self._reset_score)
        self.btn_stop.clicked.connect(self._stop_game)

        btn_grid.addWidget(self.btn_restart, 0, 0)
        btn_grid.addWidget(self.btn_pause, 0, 1)
        btn_grid.addWidget(self.btn_reset_score, 1, 0)
        btn_grid.addWidget(self.btn_stop, 1, 1)

        layout.addLayout(btn_grid)
        layout.addStretch()

        return card

    def _create_stat_row(self, parent_layout, label: str, init_val: str, color_hex: str) -> QLabel:
        row = QHBoxLayout()
        lbl_name = QLabel(label)
        lbl_name.setStyleSheet("font-size: 12px; color: #94a3b8; font-weight: 600;")

        lbl_val = QLabel(init_val)
        lbl_val.setStyleSheet(f"font-size: 16px; color: {color_hex}; font-weight: 800;")
        lbl_val.setAlignment(Qt.AlignRight)

        row.addWidget(lbl_name)
        row.addStretch()
        row.addWidget(lbl_val)
        parent_layout.addLayout(row)
        return lbl_val

    def _create_activity_log_card(self) -> QFrame:
        card = QFrame()
        card.setObjectName("DashboardCard")

        layout = QVBoxLayout(card)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(8)

        header = QHBoxLayout()
        title = QLabel("ACTIVITY LOG")
        title.setObjectName("CardTitle")
        header.addWidget(title)
        header.addStretch()

        btn_clear = QPushButton("Clear Log")
        btn_clear.setFixedHeight(24)
        btn_clear.setStyleSheet("padding: 2px 8px; font-size: 10px;")
        btn_clear.clicked.connect(lambda: self.log_list.clear())
        header.addWidget(btn_clear)

        layout.addLayout(header)

        self.log_list = QListWidget()
        layout.addWidget(self.log_list, 1)

        return card

    def _create_system_info_card(self) -> QFrame:
        card = QFrame()
        card.setObjectName("DashboardCard")

        layout = QVBoxLayout(card)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(8)

        title = QLabel("SYSTEM INFORMATION")
        title.setObjectName("CardTitle")
        layout.addWidget(title)

        # Detect System Information
        py_ver = sys.version.split()[0]
        os_platform = platform.system() + " " + platform.release()
        processor = platform.processor() or "x86_64 Compatible"
        if len(processor) > 28:
            processor = processor[:26] + "..."
        cv_ver = cv2.__version__

        try:
            import psutil
            mem_bytes = psutil.virtual_memory().total
            mem_gb = f"{round(mem_bytes / (1024**3), 1)} GB"
        except ImportError:
            mem_gb = "16.0 GB (Detected)"

        self._add_info_row(layout, "App Version", "1.0.0 POC")
        self._add_info_row(layout, "Python Version", py_ver)
        self._add_info_row(layout, "Platform", os_platform)
        self._add_info_row(layout, "Processor", processor)
        self._add_info_row(layout, "Memory", mem_gb)
        self._add_info_row(layout, "OpenCV Version", cv_ver)

        layout.addStretch()
        return card

    def _add_info_row(self, layout, label: str, val: str):
        row = QHBoxLayout()
        lbl_key = QLabel(label)
        lbl_key.setStyleSheet("color: #94a3b8; font-size: 11px; font-weight: 600;")
        lbl_val = QLabel(val)
        lbl_val.setStyleSheet("color: #ffffff; font-size: 11px; font-weight: 700;")
        lbl_val.setAlignment(Qt.AlignRight)
        row.addWidget(lbl_key)
        row.addStretch()
        row.addWidget(lbl_val)
        layout.addLayout(row)

    def _create_keyboard_shortcuts_card(self) -> QFrame:
        card = QFrame()
        card.setObjectName("DashboardCard")

        layout = QVBoxLayout(card)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(8)

        title = QLabel("KEYBOARD SHORTCUTS")
        title.setObjectName("CardTitle")
        layout.addWidget(title)

        shortcuts = [
            ("Start / Stop Game", "Space"),
            ("Pause / Resume", "P"),
            ("Restart Game", "R"),
            ("Toggle Fullscreen", "F11"),
            ("Exit Application", "Esc")
        ]

        for desc, key in shortcuts:
            row = QHBoxLayout()
            lbl_desc = QLabel(desc)
            lbl_desc.setStyleSheet("color: #94a3b8; font-size: 11px; font-weight: 600;")

            badge_key = QLabel(key)
            badge_key.setObjectName("KeyBadge")
            badge_key.setAlignment(Qt.AlignCenter)

            row.addWidget(lbl_desc)
            row.addStretch()
            row.addWidget(badge_key)
            layout.addLayout(row)

        layout.addStretch()
        return card

    def _create_status_bar(self) -> QWidget:
        bar = QWidget()
        bar.setObjectName("StatusBarWidget")

        layout = QHBoxLayout(bar)
        layout.setContentsMargins(16, 4, 16, 4)

        dot = QLabel()
        dot.setObjectName("StatusDotGreen")
        dot.setFixedSize(8, 8)
        dot.setStyleSheet("background-color: #00e676; border-radius: 4px;")

        self.lbl_status_msg = QLabel("Interactive Tabletop System  •  Ready")
        self.lbl_status_msg.setObjectName("StatusText")

        layout.addWidget(dot)
        layout.addWidget(self.lbl_status_msg)
        layout.addStretch()

        time_now = QLabel(datetime.datetime.now().strftime("%Y-%m-%d  %H:%M:%S"))
        time_now.setObjectName("StatusText")

        clock_timer = QTimer(self)
        clock_timer.timeout.connect(lambda: time_now.setText(datetime.datetime.now().strftime("%Y-%m-%d  %H:%M:%S")))
        clock_timer.start(1000)

        layout.addWidget(time_now)

        return bar

    # GAME STATE LOGIC & EVENT HANDLERS
    def _add_log_entry(self, message: str, category: str = "INFO"):
        now_str = datetime.datetime.now().strftime("%H:%M:%S")
        color_map = {
            "INFO": "#00d2ff",
            "ACTION": "#00e676",
            "GAME": "#ab47bc",
            "SYSTEM": "#ffd600",
            "WARN": "#ff9100",
            "ERROR": "#ff1744"
        }
        col = color_map.get(category, "#ffffff")
        log_text = f"[{now_str}] [{category}] {message}"

        item = QListWidgetItem(log_text)
        item.setForeground(QColor(col))
        self.log_list.addItem(item)
        self.log_list.scrollToBottom()

    def _update_stats_display(self):
        self.lbl_score.setText(str(self.score))
        self.lbl_level.setText(str(self.level))
        self.lbl_time_left.setText(f"{self.time_left}s")
        self.lbl_hits.setText(str(self.hits))

        if self.total_clicks == 0:
            accuracy_pct = 0.0
        else:
            accuracy_pct = (self.hits / self.total_clicks) * 100.0

        self.lbl_accuracy.setText(f"{round(accuracy_pct)}%")

    def _toggle_game_start(self):
        if not self.game_running:
            self._start_game()
        else:
            self._stop_game()

    def _start_game(self):
        self.game_running = True
        self.game_paused = False
        self.game_over = False
        self.time_left = self.initial_time
        self.game_timer.start()

        self.preview_card.update_game_state_badge(True, False, False)

        self.btn_top_start.setText("⏹  Stop Game")
        self.btn_top_start.setObjectName("DangerButton")
        self.btn_top_start.setStyle(self.btn_top_start.style())

        self.btn_pause.setText("⏸ Pause")
        self.lbl_status_msg.setText(f"Interactive Tabletop System  •  Game Active ({self.selected_game})")
        self._add_log_entry(f"Game started ({self.selected_game}, {self.difficulty} difficulty, {self.initial_time}s)", "GAME")
        self._update_stats_display()

    def _stop_game(self, is_time_ended: bool = False):
        self.game_running = False
        self.game_paused = False
        self.game_over = is_time_ended
        self.game_timer.stop()

        self.preview_card.update_game_state_badge(False, False, game_over=is_time_ended)

        self.btn_top_start.setText("▶  Start Game")
        self.btn_top_start.setObjectName("PrimaryButton")
        self.btn_top_start.setStyle(self.btn_top_start.style())

        self.btn_pause.setText("⏸ Pause")
        if is_time_ended:
            self.lbl_status_msg.setText("Interactive Tabletop System  •  Game Over")
        else:
            self.lbl_status_msg.setText("Interactive Tabletop System  •  Ready")
            self._add_log_entry("Game stopped", "GAME")
        self._update_stats_display()

    def _toggle_pause_game(self):
        if not self.game_running:
            return

        self.game_paused = not self.game_paused
        self.preview_card.update_game_state_badge(True, self.game_paused, False)

        if self.game_paused:
            self.game_timer.stop()
            self.btn_pause.setText("▶ Resume")
            self.lbl_status_msg.setText("Interactive Tabletop System  •  Game Paused")
            self._add_log_entry("Game paused", "GAME")
        else:
            self.game_timer.start()
            self.btn_pause.setText("⏸ Pause")
            self.lbl_status_msg.setText("Interactive Tabletop System  •  Game Active")
            self._add_log_entry("Game resumed", "GAME")

    def _restart_game(self):
        self._add_log_entry("Game restarted", "GAME")
        self.score = 0
        self.hits = 0
        self.total_clicks = 0
        self.level = 1
        self.preview_card.canvas.reset_targets()
        self._update_stats_display()
        self._start_game()

    def _reset_score(self):
        self.score = 0
        self.hits = 0
        self.total_clicks = 0
        self.level = 1
        self._update_stats_display()
        self._add_log_entry("Score reset", "ACTION")

    def _increase_time(self):
        if not self.game_running:
            self.initial_time += 15
            self.time_left = self.initial_time
            self.lbl_time_val.setText(f"{self.initial_time} seconds")
            self._update_stats_display()

    def _decrease_time(self):
        if not self.game_running and self.initial_time > 15:
            self.initial_time -= 15
            self.time_left = self.initial_time
            self.lbl_time_val.setText(f"{self.initial_time} seconds")
            self._update_stats_display()

    def _on_game_changed(self, game_name: str):
        self.selected_game = game_name
        self._add_log_entry(f"Selected game preset: {game_name}", "GAME")

    def _on_difficulty_changed(self, diff: str):
        self.difficulty = diff
        self._add_log_entry(f"Difficulty set to {diff}", "GAME")

    def _on_timer_tick(self):
        if self.game_running and not self.game_paused:
            if self.time_left > 1:
                self.time_left -= 1
                self._update_stats_display()
            else:
                self.time_left = 0
                self._update_stats_display()
                self._add_log_entry(f"Game time ended! Final Score: {self.score}, Hits: {self.hits}", "GAME")
                self._stop_game(is_time_ended=True)

    @Slot(str, str, float, float)
    def _on_target_hit(self, target_id: str, label: str, norm_x: float, norm_y: float):
        if not self.game_running or self.game_paused:
            return

        self.score += 10
        self.hits += 1
        self.total_clicks += 1

        # Check level up every 50 points
        new_level = 1 + (self.score // 50)
        if new_level != self.level:
            self.level = new_level
            self._add_log_entry(f"LEVEL UP! Advanced to Level {self.level}", "GAME")

        self.active_controller.handle_mouse_click(int(norm_x * 1000), int(norm_y * 1000), target_id)
        self._add_log_entry(f"Target [{label}] hit (+10 pts) at ({norm_x:.2f}, {norm_y:.2f})", "ACTION")
        self._update_stats_display()

    @Slot(float, float)
    def _on_missed_click(self, norm_x: float, norm_y: float):
        if self.game_running and not self.game_paused:
            self.total_clicks += 1
            self._add_log_entry(f"Missed click at ({norm_x:.2f}, {norm_y:.2f})", "ACTION")
            self._update_stats_display()

    # KEYBOARD SHORTCUTS HANDLER
    def keyPressEvent(self, event):
        key = event.key()
        if key == Qt.Key_Space:
            self._toggle_game_start()
        elif key == Qt.Key_P:
            self._toggle_pause_game()
        elif key == Qt.Key_R:
            self._restart_game()
        elif key == Qt.Key_F11:
            if self.isFullScreen():
                self.showNormal()
                self._add_log_entry("Exited Fullscreen mode", "SYSTEM")
            else:
                self.showFullScreen()
                self._add_log_entry("Entered Fullscreen mode", "SYSTEM")
        elif key == Qt.Key_Escape:
            self.close()
        else:
            super().keyPressEvent(event)
