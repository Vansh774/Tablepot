# projector_preview.py
"""
Projector Preview Widget for Interactive Tabletop Dashboard.
Simulates tabletop surface, interactive glowing targets, target spawning/disappearance,
mouse tracking, layout editing, and test pattern mode.
"""

import random
import math
from PySide6.QtCore import Qt, QPoint, QRectF, Signal
from PySide6.QtGui import QPainter, QColor, QPen, QBrush, QRadialGradient, QFont
from PySide6.QtWidgets import (
    QWidget, QFrame, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QDialog, QRadioButton, QButtonGroup
)


COLOR_PRESETS = [
    ("RED", "#ff1744"),
    ("BLUE", "#00d2ff"),
    ("GREEN", "#00e676"),
    ("YELLOW", "#ffd600"),
    ("PURPLE", "#ab47bc"),
    ("CYAN", "#00e5ff"),
    ("ORANGE", "#ff9100"),
]


class TargetItem:
    def __init__(self, target_id: str, label: str, color_hex: str, x: float, y: float, radius: float = 24.0):
        self.target_id = target_id
        self.label = label
        self.color_hex = color_hex
        self.x = x  # normalized (0.0 to 1.0)
        self.y = y  # normalized (0.0 to 1.0)
        self.radius = radius
        self.active = True
        self.visible = True
        self.is_hovered = False

    def get_color(self) -> QColor:
        return QColor(self.color_hex)


class ProjectorCanvasWidget(QWidget):
    target_hit = Signal(str, str, float, float) # target_id, label, norm_x, norm_y
    missed_click = Signal(float, float)          # norm_x, norm_y
    layout_changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setMinimumSize(460, 320)

        self._game_running = False
        self._game_paused = False
        self._game_over = False
        self._edit_mode = False
        self._test_mode = False
        self._hover_pos = QPoint(-100, -100)
        self._dragged_target = None
        self._target_counter = 8

        self.targets = []
        self.reset_targets()

    def reset_targets(self):
        """Resets targets to initial 7 distinct targets."""
        self.targets = [
            TargetItem("t1", "RED", "#ff1744", 0.22, 0.28),
            TargetItem("t2", "BLUE", "#00d2ff", 0.50, 0.22),
            TargetItem("t3", "GREEN", "#00e676", 0.78, 0.28),
            TargetItem("t4", "YELLOW", "#ffd600", 0.32, 0.65),
            TargetItem("t5", "PURPLE", "#ab47bc", 0.68, 0.65),
            TargetItem("t6", "CYAN", "#00e5ff", 0.50, 0.45),
            TargetItem("t7", "ORANGE", "#ff9100", 0.50, 0.82),
        ]
        self._target_counter = 8
        self.update()

    def set_game_state(self, running: bool, paused: bool, game_over: bool = False):
        self._game_running = running
        self._game_paused = paused
        self._game_over = game_over
        self.update()

    def set_edit_mode(self, enabled: bool):
        self._edit_mode = enabled
        self._test_mode = False
        self.update()

    def toggle_test_mode(self):
        self._test_mode = not self._test_mode
        self._edit_mode = False
        self.update()

    def spawn_replacement_target(self):
        """Spawns a new target at a non-overlapping valid position."""
        label, color_hex = random.choice(COLOR_PRESETS)
        t_id = f"t{self._target_counter}"
        self._target_counter += 1

        # Find non-overlapping position
        for _ in range(50):
            nx = round(random.uniform(0.12, 0.88), 2)
            ny = round(random.uniform(0.18, 0.82), 2)

            overlap = False
            for existing in self.targets:
                if not existing.active:
                    continue
                dist = math.hypot(nx - existing.x, ny - existing.y)
                if dist < 0.16:
                    overlap = True
                    break

            if not overlap:
                break

        new_target = TargetItem(t_id, label, color_hex, nx, ny)
        self.targets.append(new_target)

    def mouseMoveEvent(self, event):
        self._hover_pos = event.position().toPoint()

        if self._dragged_target and self._edit_mode:
            w = max(1, self.width())
            h = max(1, self.height())
            self._dragged_target.x = max(0.08, min(0.92, self._hover_pos.x() / w))
            self._dragged_target.y = max(0.08, min(0.92, self._hover_pos.y() / h))
            self.layout_changed.emit()
            self.update()
            return

        # Check target hover states
        w = self.width()
        h = self.height()
        for t in self.targets:
            if not t.active:
                t.is_hovered = False
                continue
            tx = t.x * w
            ty = t.y * h
            dist_sq = (self._hover_pos.x() - tx) ** 2 + (self._hover_pos.y() - ty) ** 2
            t.is_hovered = (dist_sq <= (t.radius * 1.2) ** 2)

        self.update()

    def mousePressEvent(self, event):
        if event.button() != Qt.LeftButton:
            return

        pos = event.position().toPoint()
        w = max(1, self.width())
        h = max(1, self.height())
        norm_x = pos.x() / w
        norm_y = pos.y() / h

        # If in edit mode, allow target dragging regardless of game state
        if self._edit_mode:
            for t in self.targets:
                if not t.active:
                    continue
                tx = t.x * w
                ty = t.y * h
                dist_sq = (pos.x() - tx) ** 2 + (pos.y() - ty) ** 2
                if dist_sq <= t.radius ** 2:
                    self._dragged_target = t
                    break
            return

        # Target interaction ONLY active when game is running and NOT paused
        if not self._game_running or self._game_paused:
            return

        hit_target = None
        for t in self.targets:
            if not t.active:
                continue
            tx = t.x * w
            ty = t.y * h
            dist_sq = (pos.x() - tx) ** 2 + (pos.y() - ty) ** 2
            if dist_sq <= t.radius ** 2:
                hit_target = t
                break

        if hit_target:
            # 1. Deactivate & remove hit target
            hit_target.active = False
            self.targets.remove(hit_target)

            # 2. Spawn replacement target
            self.spawn_replacement_target()

            # 3. Emit target hit signal
            self.target_hit.emit(hit_target.target_id, hit_target.label, norm_x, norm_y)
        else:
            # Clicked outside any active target
            self.missed_click.emit(norm_x, norm_y)

        self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._dragged_target = None

    def leaveEvent(self, event):
        self._hover_pos = QPoint(-100, -100)
        for t in self.targets:
            t.is_hovered = False
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        w = self.width()
        h = self.height()

        # Dark Tabletop Surface Background
        painter.fillRect(0, 0, w, h, QColor("#0a0c16"))

        # Table Grid Lines (Futuristic layout)
        grid_pen = QPen(QColor("#151a2d"), 1, Qt.DashLine)
        painter.setPen(grid_pen)
        grid_size = 40
        for x in range(0, w, grid_size):
            painter.drawLine(x, 0, x, h)
        for y in range(0, h, grid_size):
            painter.drawLine(0, y, w, y)

        # Table boundary glow box
        border_color = QColor("#00e676") if (self._game_running and not self._game_paused) else QColor("#00d2ff")
        border_pen = QPen(border_color, 1.5)
        painter.setPen(border_pen)
        painter.drawRoundedRect(4, 4, w - 8, h - 8, 8, 8)

        # TEST MODE DISPLAY
        if self._test_mode:
            painter.fillRect(10, 10, w - 20, h - 20, QColor(10, 12, 22, 230))
            pattern_pen = QPen(QColor("#00d2ff"), 1)
            painter.setPen(pattern_pen)
            painter.drawLine(0, 0, w, h)
            painter.drawLine(0, h, w, 0)
            painter.drawEllipse(QPoint(int(w / 2), int(h / 2)), int(min(w, h) * 0.35), int(min(w, h) * 0.35))
            
            bar_w = (w - 40) / 7
            colors = ["#ff1744", "#00d2ff", "#00e676", "#ffd600", "#ab47bc", "#00e5ff", "#ff9100"]
            for i, c in enumerate(colors):
                painter.fillRect(int(20 + i * bar_w), h - 40, int(bar_w - 2), 20, QColor(c))

            painter.setPen(QColor("#ffffff"))
            font = QFont("Segoe UI", 12, QFont.Bold)
            painter.setFont(font)
            painter.drawText(QRectF(0, 30, w, 40), Qt.AlignCenter, "PROJECTOR ALIGNMENT TEST PATTERN")
            return

        # EDIT MODE BANNER
        if self._edit_mode:
            banner_rect = QRectF(10, 10, w - 20, 26)
            painter.fillRect(banner_rect, QColor(108, 92, 231, 200))
            painter.setPen(QColor("#ffffff"))
            font = QFont("Segoe UI", 10, QFont.Bold)
            painter.setFont(font)
            painter.drawText(banner_rect, Qt.AlignCenter, "LAYOUT EDIT MODE: Click and drag targets to reposition")

        # RENDER ACTIVE TARGETS
        for t in self.targets:
            if not t.active:
                continue

            tx = int(t.x * w)
            ty = int(t.y * h)
            r = t.radius
            base_col = t.get_color()

            # Outer Radial Glow
            glow_rad = r * (1.6 if t.is_hovered else 1.3)
            radial = QRadialGradient(QPoint(tx, ty), glow_rad)
            alpha = 160 if t.is_hovered else 80
            radial.setColorAt(0.0, QColor(base_col.red(), base_col.green(), base_col.blue(), alpha))
            radial.setColorAt(1.0, QColor(base_col.red(), base_col.green(), base_col.blue(), 0))

            painter.setBrush(QBrush(radial))
            painter.setPen(Qt.NoPen)
            painter.drawEllipse(QPoint(tx, ty), int(glow_rad), int(glow_rad))

            # Target Circle Body
            body_brush = QBrush(base_col) if not t.is_hovered else QBrush(base_col.lighter(130))
            painter.setBrush(body_brush)
            painter.setPen(QPen(QColor("#ffffff"), 2 if t.is_hovered else 1))
            painter.drawEllipse(QPoint(tx, ty), int(r), int(r))

            # Inner Target Ring
            painter.setPen(QPen(QColor("#ffffff"), 1.5))
            painter.drawEllipse(QPoint(tx, ty), int(r * 0.4), int(r * 0.4))

            # Target Label Text
            painter.setPen(QColor("#ffffff"))
            font = QFont("Segoe UI", 8, QFont.Bold)
            painter.setFont(font)
            painter.drawText(QRectF(tx - r - 4, ty + r + 2, (r + 4) * 2, 16), Qt.AlignCenter, t.label)

        # CURSOR HOVER CROSSHAIR INDICATOR
        if 0 <= self._hover_pos.x() <= w and 0 <= self._hover_pos.y() <= h:
            cx = self._hover_pos.x()
            cy = self._hover_pos.y()
            c_pen = QPen(QColor("#00d2ff"), 1.5, Qt.SolidLine)
            painter.setPen(c_pen)
            painter.setBrush(Qt.NoBrush)
            painter.drawEllipse(QPoint(cx, cy), 10, 10)
            painter.drawLine(cx - 15, cy, cx - 5, cy)
            painter.drawLine(cx + 5, cy, cx + 15, cy)
            painter.drawLine(cx, cy - 15, cx, cy - 5)
            painter.drawLine(cx, cy + 5, cx, cy + 15)

        # OVERLAYS (Paused / Game Over / Idle)
        if self._game_paused:
            overlay_rect = QRectF(w * 0.25, h * 0.35, w * 0.5, 60)
            painter.fillRect(overlay_rect, QColor(13, 16, 26, 220))
            painter.setPen(QPen(QColor("#ffd600"), 1.5))
            painter.drawRoundedRect(overlay_rect, 8, 8)
            painter.setPen(QColor("#ffd600"))
            font = QFont("Segoe UI", 14, QFont.Bold)
            painter.setFont(font)
            painter.drawText(overlay_rect, Qt.AlignCenter, "⏸ GAME PAUSED")
        elif self._game_over:
            overlay_rect = QRectF(w * 0.20, h * 0.30, w * 0.6, 90)
            painter.fillRect(overlay_rect, QColor(13, 16, 26, 235))
            painter.setPen(QPen(QColor("#ff1744"), 1.5))
            painter.drawRoundedRect(overlay_rect, 8, 8)
            painter.setPen(QColor("#ff1744"))
            font = QFont("Segoe UI", 16, QFont.Bold)
            painter.setFont(font)
            painter.drawText(QRectF(overlay_rect.x(), overlay_rect.y() + 10, overlay_rect.width(), 35), Qt.AlignCenter, "🎮 GAME OVER!")
            painter.setPen(QColor("#ffffff"))
            font_sub = QFont("Segoe UI", 11)
            painter.setFont(font_sub)
            painter.drawText(QRectF(overlay_rect.x(), overlay_rect.y() + 48, overlay_rect.width(), 30), Qt.AlignCenter, "Click START GAME or RESTART to play again")


class ProjectorPreviewCard(QFrame):
    """Container Card for Projector Preview & Bottom Control Buttons."""
    target_hit = Signal(str, str, float, float)
    missed_click = Signal(float, float)
    log_action = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("DashboardCard")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(10)

        # Header Row
        header_layout = QHBoxLayout()
        title_label = QLabel("PROJECTOR PREVIEW")
        title_label.setObjectName("CardTitle")

        self.status_badge = QLabel("IDLE")
        self.status_badge.setObjectName("BadgeDisabled")

        header_layout.addWidget(title_label)
        header_layout.addStretch()
        header_layout.addWidget(self.status_badge)
        layout.addLayout(header_layout)

        # Canvas Widget
        self.canvas = ProjectorCanvasWidget()
        self.canvas.target_hit.connect(self.target_hit.emit)
        self.canvas.missed_click.connect(self.missed_click.emit)
        layout.addWidget(self.canvas, 1)

        # Bottom Button Row
        btn_layout = QHBoxLayout()
        btn_layout.setSpacing(8)

        self.btn_edit = QPushButton("Edit Layout")
        self.btn_game = QPushButton("Choose Game")
        self.btn_test = QPushButton("Test Display")

        self.btn_edit.clicked.connect(self._on_edit_layout_clicked)
        self.btn_game.clicked.connect(self._on_choose_game_clicked)
        self.btn_test.clicked.connect(self._on_test_display_clicked)

        btn_layout.addWidget(self.btn_edit)
        btn_layout.addWidget(self.btn_game)
        btn_layout.addWidget(self.btn_test)

        layout.addLayout(btn_layout)

    def update_game_state_badge(self, running: bool, paused: bool, game_over: bool = False):
        self.canvas.set_game_state(running, paused, game_over)
        if paused:
            self.status_badge.setText("PAUSED")
            self.status_badge.setObjectName("BadgeDisabled")
        elif running:
            self.status_badge.setText("LIVE GAME")
            self.status_badge.setObjectName("BadgeActive")
        elif game_over:
            self.status_badge.setText("GAME OVER")
            self.status_badge.setObjectName("BadgeDisabled")
        else:
            self.status_badge.setText("IDLE")
            self.status_badge.setObjectName("BadgeDisabled")
        self.status_badge.setStyle(self.status_badge.style())

    def _on_edit_layout_clicked(self):
        is_editing = not self.canvas._edit_mode
        self.canvas.set_edit_mode(is_editing)
        self.btn_edit.setObjectName("PrimaryButton" if is_editing else "")
        self.btn_edit.setStyle(self.btn_edit.style())
        action_msg = "Layout edit mode enabled" if is_editing else "Layout edit mode saved"
        self.log_action.emit(action_msg)

    def _on_test_display_clicked(self):
        self.canvas.toggle_test_mode()
        is_test = self.canvas._test_mode
        self.btn_test.setObjectName("AccentButton" if is_test else "")
        self.btn_test.setStyle(self.btn_test.style())
        action_msg = "Projector test pattern displayed" if is_test else "Projector test pattern disabled"
        self.log_action.emit(action_msg)

    def _on_choose_game_clicked(self):
        dialog = QDialog(self)
        dialog.setWindowTitle("Choose Game Preset")
        dialog.setFixedSize(340, 230)
        dialog.setStyleSheet("""
            QDialog { background-color: #131726; color: #ffffff; border: 1px solid #6c5ce7; border-radius: 8px; }
            QLabel { color: #ffffff; font-weight: bold; font-size: 13px; }
            QRadioButton { color: #e2e8f0; font-size: 12px; spacing: 8px; }
        """)

        d_layout = QVBoxLayout(dialog)
        d_layout.addWidget(QLabel("Select Active Tabletop Game:"))

        rb1 = QRadioButton("Circle Tapper (Default Interactive Preset)")
        rb2 = QRadioButton("Target Rush (Fast Precision Mode)")
        rb3 = QRadioButton("Color Match (Color Sequence Mode)")
        rb1.setChecked(True)

        group = QButtonGroup(dialog)
        group.addButton(rb1, 1)
        group.addButton(rb2, 2)
        group.addButton(rb3, 3)

        d_layout.addWidget(rb1)
        d_layout.addWidget(rb2)
        d_layout.addWidget(rb3)

        btn_ok = QPushButton("Apply Selected Game")
        btn_ok.setObjectName("PrimaryButton")
        btn_ok.clicked.connect(dialog.accept)
        d_layout.addWidget(btn_ok)

        if dialog.exec():
            selected_name = group.checkedButton().text().split("(")[0].strip()
            self.log_action.emit(f"Game changed to {selected_name}")
