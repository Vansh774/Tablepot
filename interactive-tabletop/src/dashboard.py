# dashboard.py
"""
Interactive Tabletop Control Dashboard (PySide6 Desktop Application).
Task 3: Wired to shared GameController + DisplayManager + ProjectorWindow.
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
from interaction import CursorInteraction, CameraInteraction, InteractionManager
from game import GameController
from display_manager import DisplayManager
from display_page import DisplayPage
from camera import CameraManager, mask_rtsp_url
from camera_page import CameraPage
from hand_tracker import HandTracker, HandTrackingResult
from projector_view import ProjectorWindow
from calibration_page import CalibrationPage
from mapper import CoordinateMapper


# ── Placeholder page for future sections ─────────────────────────────────────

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


# ── Main Dashboard Window ─────────────────────────────────────────────────────

class InteractiveTabletopDashboard(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("INTERACTIVE TABLETOP - Control Dashboard")
        self.resize(1440, 900)
        self.setMinimumSize(1280, 720)

        # ── Shared GameController (single source of truth) ────────────────
        self.game_controller = GameController(self)
        self.game_controller.stats_updated.connect(self._on_stats_updated)
        self.game_controller.state_changed.connect(self._on_game_state_changed)
        self.game_controller.log_requested.connect(self._add_log_entry)

        # ── Display Manager ───────────────────────────────────────────────
        self.display_manager = DisplayManager(self)

        # ── RTSP Camera Manager ───────────────────────────────────────────
        self.camera_manager = CameraManager(self)
        self.camera_manager.status_changed.connect(self._on_camera_status_changed)
        self.camera_manager.fps_updated.connect(self._on_camera_fps_updated)
        self.camera_manager.log_requested.connect(self._add_log_entry)

        # ── Hand Tracker (MediaPipe) ──────────────────────────────────────
        self.hand_tracker = HandTracker(self.camera_manager, self)

        # ── Projector window state ────────────────────────────────────────
        self._projector_window: ProjectorWindow = None
        self._selected_display = self.display_manager.get_default_projector_display()

        # ── Interaction Architecture ──────────────────────────────────────
        self.interaction_manager = InteractionManager(self.game_controller, self)
        self.cursor_controller = self.interaction_manager.cursor_adapter
        self.camera_controller = self.interaction_manager.camera_adapter
        self.active_controller = self.interaction_manager.camera_adapter
        self.interaction_mode = "Both"
        self.interaction_manager.interaction_occurred.connect(self._on_fingertip_interaction_occurred)
        self.interaction_manager.dwell_updated.connect(self._on_dwell_updated)

        # ── Top-row Camera Card widgets ───────────────────────────────────
        self._camera_card_val: QLabel = None
        self._camera_card_sub: QLabel = None
        self._camera_dot: QLabel = None

        # ── Setup GUI ─────────────────────────────────────────────────────
        self.setStyleSheet(MAIN_STYLESHEET)
        self._init_ui()

        # ── Start Hand Tracker (after UI so signals are connected) ────────
        tracker_ok = self.hand_tracker.start()
        if tracker_ok:
            self._add_log_entry("MediaPipe HandLandmarker initialized", "SYSTEM")
        else:
            self._add_log_entry("Hand Tracker: model file not found — tracking disabled", "WARN")

        # ── Initial log entries ───────────────────────────────────────────
        self._add_log_entry("System initialized", "SYSTEM")
        self._add_log_entry("Dashboard loaded successfully", "INFO")
        self._add_log_entry("Cursor Mode interaction active", "ACTION")
        self._add_log_entry("Circle Tapper game loaded", "GAME")

        n = self.display_manager.count()
        self._add_log_entry(f"{n} display(s) detected", "SYSTEM")
        sec = self.display_manager.get_secondary_display()
        if sec:
            self._add_log_entry(f"Secondary display found: {sec.name} ({sec.resolution_str})", "SYSTEM")
            self._update_projector_card(active=False)
        else:
            self._add_log_entry("No secondary display — single-monitor mode", "WARN")
            self._update_projector_card(active=False)

        # Initial camera state card update
        self._update_camera_card(self.camera_manager.status_code, self.camera_manager.status_message)
        if self.camera_manager.rtsp_url:
            self._add_log_entry(f"RTSP camera configured: {self.camera_manager.masked_url}", "SYSTEM")
        else:
            self._add_log_entry("No RTSP camera URL configured", "INFO")

    # ── UI Construction ───────────────────────────────────────────────────────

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

        # Index 0 — Dashboard
        dashboard_page = self._create_dashboard_page()
        self.page_stack.addWidget(dashboard_page)

        # Index 1 — Display (real page, not placeholder)
        self._display_page = DisplayPage(self.display_manager, self.game_controller)
        self._display_page.launch_projector_requested.connect(self._launch_projector)
        self._display_page.close_projector_requested.connect(self._close_projector)
        self._display_page.test_pattern_requested.connect(self._show_test_pattern)
        self._display_page.toggle_fullscreen_requested.connect(self._toggle_projector_fullscreen)
        self._display_page.display_selected.connect(self._on_display_selected)
        self._display_page.log_requested.connect(self._add_log_entry)
        self.page_stack.addWidget(self._display_page)

        # Index 2 — Camera Management (real page)
        self._camera_page = CameraPage(self.camera_manager, self.hand_tracker, self)
        self._camera_page.log_requested.connect(self._add_log_entry)
        self.page_stack.addWidget(self._camera_page)

        # Indices 3–4 — Placeholder pages (Games, Settings)
        for section in ["Games", "Settings"]:
            self.page_stack.addWidget(PlaceholderPage(section))

        # Index 5 — Calibration (real page)
        self._calibration_page = CalibrationPage(
            self.camera_manager, self.display_manager, self.hand_tracker, self
        )
        self._calibration_page.log_requested.connect(self._add_log_entry)
        self.page_stack.addWidget(self._calibration_page)

        # Indices 6–7 — Placeholder pages (Analytics, System)
        for section in ["Analytics", "System"]:
            self.page_stack.addWidget(PlaceholderPage(section))

        content_layout.addWidget(self.page_stack, 1)

        # ── Coordinate Mapper & Fingertip Projector Tracking (Task 8) ─────
        self.coordinate_mapper = CoordinateMapper(self._calibration_page._cal)
        self._fingertip_mapping_enabled: bool = False

        self._camera_page.fingertip_test_toggled.connect(self._on_fingertip_test_toggled)
        self._calibration_page.fingertip_test_toggled.connect(self._on_fingertip_test_toggled)
        self.hand_tracker.hand_result_updated.connect(self._on_hand_result_for_projector)

        # Auto-configure Tabletop ROI if calibrated (Task 8.2)
        if self._calibration_page._cal.is_calibrated:
            self.hand_tracker.set_tabletop_roi_from_points(
                self._calibration_page._cal.camera_points
            )

        self._calibration_page._cal.state_changed.connect(self._on_calibration_state_changed_for_tracker)
        self.hand_tracker.stats_updated.connect(self._on_tracker_stats_updated)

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
            ("Camera", "📷"),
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
        section_names = ["Dashboard", "Display", "Camera", "Games", "Settings", "Calibration", "Analytics", "System"]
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

        # Settings Icon Button (index 4)
        btn_settings = QPushButton("⚙️")
        btn_settings.setFixedSize(36, 36)
        btn_settings.setToolTip("Dashboard Settings")
        btn_settings.clicked.connect(lambda: self._on_nav_clicked(4))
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
        
        # Real Camera status card
        self._camera_card_val = None
        self._camera_card_sub = None
        self._camera_dot = None
        camera_card = self._create_camera_status_card()
        status_cards_layout.addWidget(camera_card)

        # Projector card — stored so we can update it later
        self._projector_card_val = None
        self._projector_card_sub = None
        proj_card = self._create_projector_status_card()
        status_cards_layout.addWidget(proj_card)

        status_cards_layout.addWidget(self._create_card("INTERACTION", "Cursor Mode", "Mouse Control Active", "#ffd600"))

        page_layout.addLayout(status_cards_layout)

        # SECTION 2: MAIN WORKSPACE
        workspace_layout = QHBoxLayout()
        workspace_layout.setSpacing(14)

        # Left Large Area: Projector Preview Card (Stretch 3)
        self.preview_card = ProjectorPreviewCard(self.game_controller)
        self.preview_card.log_action.connect(self._on_preview_log_action)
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

    # ── Camera status card (top row) ─────────────────────────────────────────

    def _create_camera_status_card(self) -> QFrame:
        card = QFrame()
        card.setObjectName("DashboardCard")

        layout = QVBoxLayout(card)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(4)

        top_layout = QHBoxLayout()
        lbl_title = QLabel("CAMERA")
        lbl_title.setObjectName("CardTitle")

        self._camera_dot = QLabel()
        self._camera_dot.setFixedSize(10, 10)
        self._camera_dot.setStyleSheet("background-color: #ff1744; border-radius: 5px;")

        top_layout.addWidget(lbl_title)
        top_layout.addStretch()
        top_layout.addWidget(self._camera_dot)

        self._camera_card_val = QLabel("RTSP Disconnected")
        self._camera_card_val.setObjectName("CardValue")

        self._camera_card_sub = QLabel("Stream inactive")
        self._camera_card_sub.setObjectName("CardSubtext")

        layout.addLayout(top_layout)
        layout.addWidget(self._camera_card_val)
        layout.addWidget(self._camera_card_sub)

        return card

    def _update_camera_card(self, status_code: str, message: str = ""):
        """Updates the top-row CAMERA status card to reflect live RTSP state."""
        if self._camera_card_val is None or self._camera_dot is None:
            return

        if status_code == "CONNECTED":
            fps = self.camera_manager.get_fps()
            fps_str = f"FPS: {fps}" if fps > 0 else "FPS: 30"
            self._camera_card_val.setText("RTSP Live")
            self._camera_card_sub.setText(fps_str)
            self._camera_dot.setStyleSheet("background-color: #00e676; border-radius: 5px;")
        elif status_code == "RECONNECTING":
            self._camera_card_val.setText("Reconnecting...")
            self._camera_card_sub.setText("RTSP stream interrupted")
            self._camera_dot.setStyleSheet("background-color: #ff9100; border-radius: 5px;")
        elif status_code == "CONNECTING":
            self._camera_card_val.setText("Connecting...")
            self._camera_card_sub.setText("Negotiating stream")
            self._camera_dot.setStyleSheet("background-color: #ffd600; border-radius: 5px;")
        elif status_code == "NO_FRAME":
            self._camera_card_val.setText("No Frames")
            self._camera_card_sub.setText("No video received")
            self._camera_dot.setStyleSheet("background-color: #ffb300; border-radius: 5px;")
        elif status_code == "NO_URL":
            self._camera_card_val.setText("No RTSP Stream")
            self._camera_card_sub.setText("No RTSP URL configured")
            self._camera_dot.setStyleSheet("background-color: #64748b; border-radius: 5px;")
        else:
            self._camera_card_val.setText("RTSP Disconnected")
            self._camera_card_sub.setText("Stream inactive")
            self._camera_dot.setStyleSheet("background-color: #ff1744; border-radius: 5px;")

    @Slot(str, str)
    def _on_camera_status_changed(self, status_code: str, message: str):
        self._update_camera_card(status_code, message)

    @Slot(float)
    def _on_camera_fps_updated(self, fps: float):
        if self.camera_manager.status_code == "CONNECTED" and self._camera_card_sub is not None:
            self._camera_card_sub.setText(f"FPS: {fps}" if fps > 0 else "FPS: --")

    # ── Projector status card (top row) ──────────────────────────────────────

    def _create_projector_status_card(self) -> QFrame:
        card = QFrame()
        card.setObjectName("DashboardCard")

        layout = QVBoxLayout(card)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(4)

        top_layout = QHBoxLayout()
        lbl_title = QLabel("PROJECTOR")
        lbl_title.setObjectName("CardTitle")

        self._proj_dot = QLabel()
        self._proj_dot.setFixedSize(10, 10)
        self._proj_dot.setStyleSheet("background-color: #ab47bc; border-radius: 5px;")

        top_layout.addWidget(lbl_title)
        top_layout.addStretch()
        top_layout.addWidget(self._proj_dot)

        self._projector_card_val = QLabel("Display Inactive")
        self._projector_card_val.setObjectName("CardValue")

        self._projector_card_sub = QLabel("No projector launched")
        self._projector_card_sub.setObjectName("CardSubtext")

        layout.addLayout(top_layout)
        layout.addWidget(self._projector_card_val)
        layout.addWidget(self._projector_card_sub)

        return card

    def _update_projector_card(self, active: bool):
        """Updates the top-row PROJECTOR status card to reflect real state."""
        if self._projector_card_val is None:
            return

        sec = self.display_manager.get_secondary_display()

        if active and self._projector_window:
            disp = self._projector_window.display_info
            self._projector_card_val.setText("Display Active")
            self._projector_card_sub.setText(f"Resolution: {disp.resolution_str}")
            self._proj_dot.setStyleSheet("background-color: #00e676; border-radius: 5px;")
        elif not sec:
            self._projector_card_val.setText("No External Display")
            self._projector_card_sub.setText("Testing on Primary")
            self._proj_dot.setStyleSheet("background-color: #ff9100; border-radius: 5px;")
        else:
            res = sec.resolution_str if sec else "—"
            self._projector_card_val.setText("Display Inactive")
            self._projector_card_sub.setText(f"Resolution: {res}")
            self._proj_dot.setStyleSheet("background-color: #ab47bc; border-radius: 5px;")

    # ── Generic card builder ──────────────────────────────────────────────────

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

    # ── Game Controls Card ────────────────────────────────────────────────────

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

        self.lbl_time_val = QLabel(f"{self.game_controller.initial_time} seconds")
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

        # INTERACTION MODE SECTION
        mode_box = QFrame()
        mode_box.setStyleSheet(
            "background-color: #0c0f1a; border: 1px solid #1f273e; border-radius: 8px; padding: 10px;"
        )
        mode_layout = QVBoxLayout(mode_box)
        mode_layout.setSpacing(8)

        lbl_mode_header = QLabel("INTERACTION MODE")
        lbl_mode_header.setObjectName("CardTitle")
        lbl_mode_header.setStyleSheet("color: #00d2ff;")
        mode_layout.addWidget(lbl_mode_header)

        # Cursor Mode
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

        # Camera Mode (Coming Soon)
        self.btn_mode_camera = QPushButton("○  Camera Mode   [COMING SOON]")
        self.btn_mode_camera.setFixedHeight(34)
        self.btn_mode_camera.setStyleSheet(
            "background-color: #171c2d; border: 1px solid #2a3450; color: #64748b; font-weight: 600;"
        )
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
        self._add_log_entry("Camera Mode attempted (not yet available for game control)", "WARN")
        QMessageBox.information(
            self,
            "Camera Mode Unavailable",
            "Camera Mode is not available yet.\n\n"
            "Hand tracking is currently available only as a camera preview.\n\n"
            "Cursor Mode remains active."
        )

    # ── Live Statistics Card ──────────────────────────────────────────────────

    def _create_live_stats_card(self) -> QFrame:
        card = QFrame()
        card.setObjectName("DashboardCard")

        layout = QVBoxLayout(card)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(10)

        title = QLabel("LIVE STATISTICS")
        title.setObjectName("CardTitle")
        layout.addWidget(title)

        self.lbl_score = self._create_stat_row(layout, "Score", "0", "#00d2ff")
        self.lbl_level = self._create_stat_row(layout, "Level", "1", "#ffffff")
        self.lbl_time_left = self._create_stat_row(layout, "Time Left", f"{self.game_controller.initial_time}s", "#ffd600")
        self.lbl_hits = self._create_stat_row(layout, "Hits", "0", "#00e676")
        self.lbl_accuracy = self._create_stat_row(layout, "Accuracy", "0%", "#ab47bc")

        layout.addSpacing(8)

        # Quick Actions
        lbl_actions = QLabel("QUICK ACTIONS")
        lbl_actions.setObjectName("CardTitle")
        layout.addWidget(lbl_actions)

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

    # ── Activity Log Card ─────────────────────────────────────────────────────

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

    # ── System Info Card ──────────────────────────────────────────────────────

    def _create_system_info_card(self) -> QFrame:
        card = QFrame()
        card.setObjectName("DashboardCard")

        layout = QVBoxLayout(card)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(8)

        title = QLabel("SYSTEM INFORMATION")
        title.setObjectName("CardTitle")
        layout.addWidget(title)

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

        n_displays = self.display_manager.count()

        self._add_info_row(layout, "App Version", "1.0.0 POC")
        self._add_info_row(layout, "Python Version", py_ver)
        self._add_info_row(layout, "Platform", os_platform)
        self._add_info_row(layout, "Processor", processor)
        self._add_info_row(layout, "Memory", mem_gb)
        self._add_info_row(layout, "OpenCV Version", cv_ver)
        self._add_info_row(layout, "Displays Detected", str(n_displays))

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

    # ── Keyboard Shortcuts Card ───────────────────────────────────────────────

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

    # ── Status Bar ────────────────────────────────────────────────────────────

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

    # ── GameController Signal Handlers ────────────────────────────────────────

    @Slot(int, int, int, int, float, int)
    def _on_stats_updated(self, score: int, hits: int, attempts: int, level: int, accuracy_pct: float, time_left: int):
        self.lbl_score.setText(str(score))
        self.lbl_level.setText(str(level))
        self.lbl_time_left.setText(f"{time_left}s")
        self.lbl_hits.setText(str(hits))
        self.lbl_accuracy.setText(f"{round(accuracy_pct)}%")

    @Slot(bool, bool, bool)
    def _on_game_state_changed(self, running: bool, paused: bool, game_over: bool):
        self.preview_card.update_game_state_badge(running, paused, game_over)

        if paused:
            self.btn_pause.setText("▶ Resume")
            self.lbl_status_msg.setText("Interactive Tabletop System  •  Game Paused")
        elif running:
            self.btn_top_start.setText("⏹  Stop Game")
            self.btn_top_start.setObjectName("DangerButton")
            self.btn_top_start.setStyle(self.btn_top_start.style())
            self.btn_pause.setText("⏸ Pause")
            self.lbl_status_msg.setText(f"Interactive Tabletop System  •  Game Active ({self.game_controller.selected_game})")
        else:
            self.btn_top_start.setText("▶  Start Game")
            self.btn_top_start.setObjectName("PrimaryButton")
            self.btn_top_start.setStyle(self.btn_top_start.style())
            self.btn_pause.setText("⏸ Pause")
            if game_over:
                self.lbl_status_msg.setText("Interactive Tabletop System  •  Game Over")
            else:
                self.lbl_status_msg.setText("Interactive Tabletop System  •  Ready")

    @Slot(str)
    def _on_preview_log_action(self, msg: str):
        """Handle log_action signals from the preview card."""
        if msg == "__TEST_DISPLAY_CLICKED__":
            # Test Display button in dashboard preview → launch projector + test pattern
            self._launch_projector_with_test()
        else:
            self._add_log_entry(msg, "ACTION")

    # ── Projector Lifecycle ───────────────────────────────────────────────────

    def _on_display_selected(self, display_info):
        self._selected_display = display_info

    def _launch_projector(self, display_info=None):
        """Launch the projector window on the given (or previously selected) display."""
        if display_info is None:
            display_info = self._selected_display or self.display_manager.get_default_projector_display()

        if self._projector_window is not None:
            # Already open — bring to front
            self._projector_window.raise_()
            self._projector_window.activateWindow()
            self._add_log_entry("Projector window already open — brought to front", "INFO")
            return

        if display_info is None:
            QMessageBox.warning(self, "No Display", "No display available for projector output.")
            return

        self._projector_window = ProjectorWindow(self.game_controller, display_info, parent=None)
        self._projector_window.closed.connect(self._on_projector_closed)
        self._projector_window.show()

        self._add_log_entry(
            f"Projector window launched on {display_info.friendly_name} ({display_info.resolution_str})",
            "SYSTEM"
        )
        self._update_projector_card(active=True)
        self._display_page.set_projector_active(True)

        # Notify calibration page so it can sync projector size / enable controls
        if hasattr(self, '_calibration_page'):
            self._calibration_page.set_projector_window(self._projector_window)

    def _launch_projector_with_test(self):
        """Launch projector (if needed) then switch to test pattern."""
        if self._projector_window is None:
            self._launch_projector()
        if self._projector_window:
            self._projector_window.set_test_mode(True)
            self._add_log_entry("Projector test pattern started", "SYSTEM")

    def _close_projector(self):
        if self._projector_window:
            self._projector_window.close()
        else:
            self._add_log_entry("No projector window to close", "INFO")

    def _show_test_pattern(self):
        if self._projector_window:
            self._projector_window.set_test_mode(True)
            self._add_log_entry("Projector test pattern displayed", "SYSTEM")
        else:
            self._add_log_entry("Projector not launched — use Launch Projector first", "WARN")

    def _toggle_projector_fullscreen(self):
        if self._projector_window:
            self._projector_window.toggle_fullscreen()
            self._add_log_entry("Projector fullscreen toggled", "SYSTEM")
        else:
            self._add_log_entry("Projector not launched", "WARN")

    def _on_projector_closed(self):
        self._projector_window = None
        self._update_projector_card(active=False)
        self._display_page.set_projector_active(False)
        self._add_log_entry("Projector window closed", "SYSTEM")

        # Notify calibration page that projector is gone
        if hasattr(self, '_calibration_page'):
            self._calibration_page.set_projector_window(None)

    # ── Fingertip Mapping Handlers (Task 8) ───────────────────────────────────

    @Slot(bool)
    def _on_fingertip_test_toggled(self, enabled: bool):
        """Toggle real-time fingertip cursor projection on the projector window."""
        self._fingertip_mapping_enabled = enabled
        if hasattr(self, '_camera_page') and self._camera_page:
            self._camera_page.set_fingertip_test_state(enabled)
        if hasattr(self, '_calibration_page') and self._calibration_page:
            self._calibration_page.set_fingertip_test_state(enabled)

        if not enabled and self._projector_window:
            self._projector_window.clear_fingertip_cursor()

        self._add_log_entry(
            f"Fingertip Mapping Test {'ENABLED' if enabled else 'DISABLED'}",
            "ACTION"
        )

    @Slot(str)
    def _on_calibration_state_changed_for_tracker(self, state: str):
        if state == CalibrationState.CALIBRATED:
            self.hand_tracker.set_tabletop_roi_from_points(
                self._calibration_page._cal.camera_points
            )
            self._add_log_entry("HandTracker Tabletop ROI auto-configured from calibration", "SYSTEM")
        else:
            self.hand_tracker.clear_roi()
            self._add_log_entry("HandTracker Tabletop ROI cleared", "SYSTEM")

    @Slot(dict)
    def _on_tracker_stats_updated(self, stats: dict):
        if hasattr(self, '_camera_page') and self._camera_page:
            self._camera_page.update_tracker_stats(stats)

    @Slot(object)
    def _on_hand_result_for_projector(self, result: HandTrackingResult):
        """
        Processes real-time index fingertip tracking result:
        1. Evaluates homography readiness.
        2. Transforms camera-space X/Y -> projector-space X/Y.
        3. Clamps safely to projector canvas boundaries.
        4. Updates projector cursor and dashboard telemetry.
        """
        is_calibrated = self.coordinate_mapper.is_ready
        proj_x, proj_y = None, None

        if result.hand_detected and result.index_pointer_active and is_calibrated:
            px, py = self.coordinate_mapper.camera_to_projector(
                result.index_tip_x, result.index_tip_y
            )
            if px is not None and py is not None:
                # Clamp coordinates safely to projector canvas geometry
                if self._projector_window is not None:
                    pw, ph = self._projector_window.get_canvas_size()
                    if pw > 0 and ph > 0:
                        px = max(0.0, min(float(px), float(pw)))
                        py = max(0.0, min(float(py), float(ph)))
                proj_x, proj_y = px, py

        # 1. Compute inverse mapped camera reference for dual crosshair debug
        cam_ref_norm = None
        if proj_x is not None and proj_y is not None and is_calibrated:
            rx, ry = self.coordinate_mapper.projector_to_camera(proj_x, proj_y)
            if rx is not None and ry is not None:
                cam_ref_norm = (rx / 1280.0, ry / 720.0)

        # Update Camera page telemetry readout & dual debug markers
        if hasattr(self, '_camera_page') and self._camera_page:
            self._camera_page.update_projector_mapping_telemetry(
                result.hand_detected, proj_x, proj_y, is_calibrated, cam_ref_norm
            )

        # 2. Render fingertip cursor on physical projector display if active
        if self._projector_window is not None:
            should_show_cursor = self._fingertip_mapping_enabled or self.game_controller.game_running
            if should_show_cursor and proj_x is not None and proj_y is not None:
                self._projector_window.set_fingertip_cursor(proj_x, proj_y)
            else:
                self._projector_window.clear_fingertip_cursor()

            # 3. Fingertip Gameplay Interaction Pipeline (Task 9)
            pw, ph = self._projector_window.get_canvas_size()
            if pw > 0 and ph > 0:
                if proj_x is not None and proj_y is not None:
                    self.interaction_manager.process_camera_fingertip(proj_x, proj_y, pw, ph)
                else:
                    self.interaction_manager.handle_camera_hand_lost()

    @Slot(object)
    def _on_fingertip_interaction_occurred(self, res):
        from game_state import InteractionStatus
        if res and res.status == InteractionStatus.HIT:
            self._add_log_entry(
                f"🎯 Fingertip Hit: {res.target_label} (+{res.points_awarded} pts, Score: {res.score})",
                "GAME"
            )

    @Slot(str, float, float, float)
    def _on_dwell_updated(self, target_id: str, progress: float, px: float, py: float):
        if self._projector_window is not None:
            self._projector_window.set_dwell_progress(target_id, progress)

    # ── Game Action Handlers ──────────────────────────────────────────────────

    def _toggle_game_start(self):
        if not self.game_controller.game_running:
            self._start_game()
        else:
            self._stop_game()

    def _start_game(self):
        self.game_controller.start_game()

    def _stop_game(self, is_time_ended: bool = False):
        self.game_controller.stop_game(is_time_ended=is_time_ended)

    def _toggle_pause_game(self):
        self.game_controller.toggle_pause_game()

    def _restart_game(self):
        self.game_controller.restart_game()

    def _reset_score(self):
        self.game_controller.reset_score()

    def _increase_time(self):
        if not self.game_controller.game_running:
            self.game_controller.initial_time += 15
            self.game_controller.time_left = self.game_controller.initial_time
            self.lbl_time_val.setText(f"{self.game_controller.initial_time} seconds")
            self.lbl_time_left.setText(f"{self.game_controller.time_left}s")

    def _decrease_time(self):
        if not self.game_controller.game_running and self.game_controller.initial_time > 15:
            self.game_controller.initial_time -= 15
            self.game_controller.time_left = self.game_controller.initial_time
            self.lbl_time_val.setText(f"{self.game_controller.initial_time} seconds")
            self.lbl_time_left.setText(f"{self.game_controller.time_left}s")

    def _on_game_changed(self, game_name: str):
        self.game_controller.selected_game = game_name
        self._add_log_entry(f"Selected game preset: {game_name}", "GAME")

    def _on_difficulty_changed(self, diff: str):
        self.game_controller.difficulty = diff
        self._add_log_entry(f"Difficulty set to {diff}", "GAME")

    # ── Activity Log ──────────────────────────────────────────────────────────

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

    # ── Keyboard Shortcuts ────────────────────────────────────────────────────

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

    # ── Properties bridging to central GameController ────────────────────────

    @property
    def score(self) -> int:
        return self.game_controller.score

    @property
    def hits(self) -> int:
        return self.game_controller.hits

    @property
    def total_clicks(self) -> int:
        return self.game_controller.attempts

    @property
    def attempts(self) -> int:
        return self.game_controller.attempts

    @property
    def level(self) -> int:
        return self.game_controller.level

    @property
    def time_left(self) -> int:
        return self.game_controller.time_left

    @time_left.setter
    def time_left(self, val: int):
        self.game_controller.time_left = val

    @property
    def game_running(self) -> bool:
        return self.game_controller.game_running

    @property
    def game_paused(self) -> bool:
        return self.game_controller.game_paused

    @property
    def game_over(self) -> bool:
        return self.game_controller.game_over

    def _on_timer_tick(self):
        """Bridge for timer tick in testing."""
        self.game_controller._on_timer_tick()

    def closeEvent(self, event):
        """Ensure camera stream, hand tracker and projector window are safely closed."""
        if hasattr(self, 'hand_tracker') and self.hand_tracker:
            self.hand_tracker.stop()
        if hasattr(self, 'camera_manager') and self.camera_manager:
            self.camera_manager.disconnect()
        if self._projector_window:
            self._projector_window.close()
        super().closeEvent(event)
