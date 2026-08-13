# display_page.py
"""
Display Management Page for Interactive Tabletop Dashboard.
Shows detected displays, projector selection, and projector control buttons.
"""

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFrame, QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QComboBox, QScrollArea, QSizePolicy, QSpacerItem
)

from display_manager import DisplayManager, DisplayInfo
from game import GameController


# ── Display Info Card ────────────────────────────────────────────────────────

class DisplayCard(QFrame):
    """Card widget showing information about a single detected display."""

    def __init__(self, display_info: DisplayInfo, parent=None):
        super().__init__(parent)
        self.setObjectName("DashboardCard")
        self.setMinimumHeight(110)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.setSpacing(6)

        # Header: display number + role badge
        header_row = QHBoxLayout()

        index_label = QLabel(f"Display {display_info.index + 1}")
        index_label.setStyleSheet(
            "font-size: 13px; font-weight: 800; color: #ffffff; letter-spacing: 0.5px;"
        )

        role_color = "#00e676" if display_info.is_primary else "#ab47bc"
        role_badge = QLabel(display_info.role_str)
        role_badge.setStyleSheet(
            f"background-color: {role_color}22; border: 1px solid {role_color}; "
            f"border-radius: 4px; color: {role_color}; font-size: 10px; "
            "font-weight: 700; padding: 2px 8px; letter-spacing: 0.3px;"
        )

        connected_dot = QLabel("●  Connected")
        connected_dot.setStyleSheet("color: #00e676; font-size: 10px; font-weight: 700;")

        header_row.addWidget(index_label)
        header_row.addSpacing(8)
        header_row.addWidget(role_badge)
        header_row.addStretch()
        header_row.addWidget(connected_dot)
        layout.addLayout(header_row)

        # Friendly display name
        name_label = QLabel(display_info.friendly_name)
        name_label.setStyleSheet("font-size: 11px; color: #00d2ff; font-weight: 600;")
        layout.addWidget(name_label)

        # Info grid
        info_row = QHBoxLayout()
        info_row.setSpacing(24)

        def _info_col(key: str, val: str) -> QVBoxLayout:
            col = QVBoxLayout()
            col.setSpacing(1)
            k = QLabel(key)
            k.setStyleSheet("font-size: 9px; color: #64748b; font-weight: 700; letter-spacing: 0.5px;")
            v = QLabel(val)
            v.setStyleSheet("font-size: 12px; color: #e2e8f0; font-weight: 700;")
            col.addWidget(k)
            col.addWidget(v)
            return col

        info_row.addLayout(_info_col("RESOLUTION", display_info.resolution_str))
        info_row.addLayout(_info_col("POSITION", display_info.position_str))
        info_row.addLayout(_info_col("SCREEN NAME", display_info.name or "—"))
        info_row.addStretch()
        layout.addLayout(info_row)


# ── Display Page ─────────────────────────────────────────────────────────────

class DisplayPage(QFrame):
    """
    Full Display Management page shown when user clicks 'Display' in sidebar.
    Emits signals for projector lifecycle that are handled by the dashboard.
    """

    # Signals emitted to dashboard
    launch_projector_requested = Signal(object)   # DisplayInfo
    close_projector_requested = Signal()
    test_pattern_requested = Signal()
    toggle_fullscreen_requested = Signal()
    display_selected = Signal(object)             # DisplayInfo
    log_requested = Signal(str, str)              # message, category

    def __init__(self, display_manager: DisplayManager, game_controller: GameController, parent=None):
        super().__init__(parent)
        self.display_manager = display_manager
        self.game_controller = game_controller
        self._projector_active = False
        self._selected_display: DisplayInfo = None

        self._build_ui()
        self._populate_displays()

    # ── UI Construction ──────────────────────────────────────────────────────

    def _build_ui(self):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet("QScrollArea { border: none; background: transparent; }")

        container = QWidget()
        self._content_layout = QVBoxLayout(container)
        self._content_layout.setContentsMargins(24, 24, 24, 24)
        self._content_layout.setSpacing(20)

        # ── Section Title ────────────────────────────────────────────────────
        title_row = QHBoxLayout()
        icon = QLabel("🖥️")
        icon.setStyleSheet("font-size: 28px;")
        t = QLabel("DISPLAY MANAGEMENT")
        t.setStyleSheet(
            "font-size: 20px; font-weight: 800; color: #ffffff; letter-spacing: 2px;"
        )
        sub = QLabel("Manage monitors, projector output and display settings")
        sub.setStyleSheet("font-size: 12px; color: #64748b; font-weight: 600;")

        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        title_col.addWidget(t)
        title_col.addWidget(sub)

        refresh_btn = QPushButton("↻  Refresh")
        refresh_btn.setFixedHeight(32)
        refresh_btn.setStyleSheet(
            "QPushButton { background: #1a2035; border: 1px solid #2a3450; border-radius: 6px; "
            "color: #00d2ff; font-size: 11px; font-weight: 700; padding: 0 14px; } "
            "QPushButton:hover { background: #212840; border-color: #00d2ff; }"
        )
        refresh_btn.clicked.connect(self._refresh_displays)

        title_row.addWidget(icon)
        title_row.addSpacing(10)
        title_row.addLayout(title_col)
        title_row.addStretch()
        title_row.addWidget(refresh_btn)
        self._content_layout.addLayout(title_row)

        # ── Available Displays ───────────────────────────────────────────────
        disp_header = QLabel("AVAILABLE DISPLAYS")
        disp_header.setStyleSheet(
            "font-size: 11px; font-weight: 800; color: #64748b; letter-spacing: 1.5px;"
        )
        self._content_layout.addWidget(disp_header)

        self._display_cards_layout = QVBoxLayout()
        self._display_cards_layout.setSpacing(10)
        self._content_layout.addLayout(self._display_cards_layout)

        # ── Warning label (shown when only primary display is available) ─────
        self._warn_label = QLabel(
            "⚠  No secondary display detected. Projector will use the primary display for testing."
        )
        self._warn_label.setStyleSheet(
            "background: #ff910022; border: 1px solid #ff9100; border-radius: 6px; "
            "color: #ff9100; font-size: 11px; font-weight: 700; padding: 8px 12px;"
        )
        self._warn_label.setWordWrap(True)
        self._warn_label.hide()
        self._content_layout.addWidget(self._warn_label)

        # ── Projector Output Section ─────────────────────────────────────────
        proj_section = self._build_projector_section()
        self._content_layout.addWidget(proj_section)

        self._content_layout.addStretch()

        scroll.setWidget(container)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)

    def _build_projector_section(self) -> QFrame:
        card = QFrame()
        card.setObjectName("DashboardCard")

        layout = QVBoxLayout(card)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(14)

        # Section title row
        title_row = QHBoxLayout()
        sec_title = QLabel("PROJECTOR OUTPUT")
        sec_title.setStyleSheet(
            "font-size: 13px; font-weight: 800; color: #ffffff; letter-spacing: 1px;"
        )

        self._proj_status_badge = QLabel("● INACTIVE")
        self._proj_status_badge.setStyleSheet(
            "background: #ff174422; border: 1px solid #ff1744; border-radius: 4px; "
            "color: #ff1744; font-size: 10px; font-weight: 700; padding: 2px 10px;"
        )

        title_row.addWidget(sec_title)
        title_row.addStretch()
        title_row.addWidget(self._proj_status_badge)
        layout.addLayout(title_row)

        # Display selector dropdown
        layout.addWidget(QLabel("Select Target Display:"))

        self._display_combo = QComboBox()
        self._display_combo.setMinimumHeight(32)
        self._display_combo.currentIndexChanged.connect(self._on_combo_display_changed)
        layout.addWidget(self._display_combo)

        # Button grid
        btn_row1 = QHBoxLayout()
        btn_row1.setSpacing(10)

        self._btn_launch = QPushButton("🚀  Launch Projector")
        self._btn_launch.setObjectName("PrimaryButton")
        self._btn_launch.setMinimumHeight(36)
        self._btn_launch.clicked.connect(self._on_launch_clicked)

        self._btn_close = QPushButton("✕  Close Projector")
        self._btn_close.setObjectName("DangerButton")
        self._btn_close.setMinimumHeight(36)
        self._btn_close.setEnabled(False)
        self._btn_close.clicked.connect(self._on_close_clicked)

        btn_row1.addWidget(self._btn_launch, 1)
        btn_row1.addWidget(self._btn_close, 1)
        layout.addLayout(btn_row1)

        btn_row2 = QHBoxLayout()
        btn_row2.setSpacing(10)

        self._btn_test = QPushButton("⬡  Test Pattern")
        self._btn_test.setMinimumHeight(36)
        self._btn_test.setEnabled(False)
        self._btn_test.clicked.connect(self._on_test_clicked)

        self._btn_fs = QPushButton("⛶  Fullscreen")
        self._btn_fs.setMinimumHeight(36)
        self._btn_fs.setEnabled(False)
        self._btn_fs.clicked.connect(self._on_fullscreen_clicked)

        btn_row2.addWidget(self._btn_test, 1)
        btn_row2.addWidget(self._btn_fs, 1)
        layout.addLayout(btn_row2)

        return card

    # ── Display population ───────────────────────────────────────────────────

    def _populate_displays(self):
        # Clear existing cards
        while self._display_cards_layout.count():
            item = self._display_cards_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        displays = self.display_manager.get_displays()

        for d in displays:
            card = DisplayCard(d)
            self._display_cards_layout.addWidget(card)

        # Populate combo
        self._display_combo.blockSignals(True)
        self._display_combo.clear()
        for d in displays:
            self._display_combo.addItem(d.get_display_label(), userData=d)
        self._display_combo.blockSignals(False)

        # Auto-select secondary if available
        secondary = self.display_manager.get_secondary_display()
        if secondary:
            for i in range(self._display_combo.count()):
                if self._display_combo.itemData(i) is secondary:
                    self._display_combo.setCurrentIndex(i)
                    break
            self._warn_label.hide()
            self._selected_display = secondary
        else:
            # Only primary — select it and show warning
            self._display_combo.setCurrentIndex(0)
            self._selected_display = self.display_manager.get_primary_display()
            self._warn_label.show()

        if self._selected_display:
            self.display_selected.emit(self._selected_display)

    def _refresh_displays(self):
        self.display_manager.refresh_displays()
        self._populate_displays()
        self.log_requested.emit("Display list refreshed", "SYSTEM")

    def _on_combo_display_changed(self, index: int):
        d = self._display_combo.itemData(index)
        if d:
            self._selected_display = d
            self.display_selected.emit(d)

    # ── Projector button handlers ────────────────────────────────────────────

    def _on_launch_clicked(self):
        if not self._selected_display:
            return
        self.launch_projector_requested.emit(self._selected_display)
        self.log_requested.emit(
            f"Projector launch requested on {self._selected_display.friendly_name}", "SYSTEM"
        )

    def _on_close_clicked(self):
        self.close_projector_requested.emit()
        self.log_requested.emit("Projector close requested", "SYSTEM")

    def _on_test_clicked(self):
        self.test_pattern_requested.emit()
        self.log_requested.emit("Projector test pattern requested", "SYSTEM")

    def _on_fullscreen_clicked(self):
        self.toggle_fullscreen_requested.emit()
        self.log_requested.emit("Projector fullscreen toggle requested", "SYSTEM")

    # ── Public state update ──────────────────────────────────────────────────

    def set_projector_active(self, active: bool):
        """Update UI to reflect projector window open/closed state."""
        self._projector_active = active

        if active:
            self._proj_status_badge.setText("● ACTIVE")
            self._proj_status_badge.setStyleSheet(
                "background: #00e67622; border: 1px solid #00e676; border-radius: 4px; "
                "color: #00e676; font-size: 10px; font-weight: 700; padding: 2px 10px;"
            )
            self._btn_launch.setEnabled(False)
            self._btn_close.setEnabled(True)
            self._btn_test.setEnabled(True)
            self._btn_fs.setEnabled(True)
        else:
            self._proj_status_badge.setText("● INACTIVE")
            self._proj_status_badge.setStyleSheet(
                "background: #ff174422; border: 1px solid #ff1744; border-radius: 4px; "
                "color: #ff1744; font-size: 10px; font-weight: 700; padding: 2px 10px;"
            )
            self._btn_launch.setEnabled(True)
            self._btn_close.setEnabled(False)
            self._btn_test.setEnabled(False)
            self._btn_fs.setEnabled(False)

    def get_selected_display(self) -> DisplayInfo:
        return self._selected_display
