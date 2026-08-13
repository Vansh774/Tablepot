# projector_view.py
"""
Dedicated Projector Output Window for Interactive Tabletop System.
Renders standalone fullscreen game surface on external monitor/projector display.
"""

import math
from PySide6.QtCore import Qt, QPoint, QRectF, Signal
from PySide6.QtGui import QPainter, QColor, QPen, QBrush, QRadialGradient, QFont, QScreen
from PySide6.QtWidgets import QMainWindow, QWidget, QVBoxLayout, QPushButton, QLabel

from game import GameController
from display_manager import DisplayInfo


class ProjectorCanvas(QWidget):
    def __init__(self, game_controller: GameController, parent=None):
        super().__init__(parent)
        self.controller = game_controller
        self.setMouseTracking(True)
        self._hover_pos = QPoint(-100, -100)
        self.test_mode = False
        self.display_info = None

        self.controller.targets_updated.connect(self.update)
        self.controller.state_changed.connect(lambda r, p, g: self.update())

        # Start Game button for test pattern mode
        self.btn_start = QPushButton("▶  START GAME", self)
        self.btn_start.setStyleSheet("""
            QPushButton {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #6c5ce7, stop:1 #8a2be2);
                border: 2px solid #00d2ff;
                border-radius: 8px;
                color: #ffffff;
                font-size: 16px;
                font-weight: 800;
                padding: 12px 24px;
            }
            QPushButton:hover {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #7d5fff, stop:1 #9c88ff);
                border-color: #00e676;
            }
        """)
        self.btn_start.clicked.connect(self._on_start_clicked)
        self.btn_start.hide()

    def _on_start_clicked(self):
        self.test_mode = False
        self.btn_start.hide()
        if not self.controller.game_running:
            self.controller.start_game()
        self.update()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        # Position START GAME button in center during test mode
        w = self.width()
        h = self.height()
        self.btn_start.setGeometry(int(w / 2 - 100), int(h / 2 + 60), 200, 50)

    def mouseMoveEvent(self, event):
        self._hover_pos = event.position().toPoint()
        w = max(1, self.width())
        h = max(1, self.height())
        for t in self.controller.targets:
            if not t.active:
                t.is_hovered = False
                continue
            tx = t.x * w
            ty = t.y * h
            dist_sq = (self._hover_pos.x() - tx) ** 2 + (self._hover_pos.y() - ty) ** 2
            t.is_hovered = (dist_sq <= (t.radius * 1.3) ** 2)
        self.update()

    def mousePressEvent(self, event):
        if event.button() != Qt.LeftButton:
            return

        if self.test_mode:
            return

        if not self.controller.game_running or self.controller.game_paused:
            return

        pos = event.position().toPoint()
        w = max(1, self.width())
        h = max(1, self.height())
        norm_x = pos.x() / w
        norm_y = pos.y() / h

        hit_target = None
        for t in self.controller.targets:
            if not t.active:
                continue
            tx = t.x * w
            ty = t.y * h
            dist_sq = (pos.x() - tx) ** 2 + (pos.y() - ty) ** 2
            if dist_sq <= (t.radius * 1.2) ** 2:
                hit_target = t
                break

        if hit_target:
            self.controller.handle_target_hit(hit_target.target_id, hit_target.label, norm_x, norm_y)
        else:
            self.controller.handle_missed_click(norm_x, norm_y)

        self.update()

    def leaveEvent(self, event):
        self._hover_pos = QPoint(-100, -100)
        for t in self.controller.targets:
            t.is_hovered = False
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        w = self.width()
        h = self.height()

        # Dark Tabletop Surface Background
        painter.fillRect(0, 0, w, h, QColor("#080910"))

        # Grid lines
        grid_pen = QPen(QColor("#14192b"), 1, Qt.DashLine)
        painter.setPen(grid_pen)
        grid_size = 50
        for x in range(0, w, grid_size):
            painter.drawLine(x, 0, x, h)
        for y in range(0, h, grid_size):
            painter.drawLine(0, y, w, y)

        # Outer border glow
        border_col = QColor("#00e676") if (self.controller.game_running and not self.controller.game_paused) else QColor("#00d2ff")
        border_pen = QPen(border_col, 2)
        painter.setPen(border_pen)
        painter.drawRoundedRect(6, 6, w - 12, h - 12, 10, 10)

        # TEST MODE SCREEN
        if self.test_mode:
            self.btn_start.show()

            # Pattern lines
            pattern_pen = QPen(QColor("#00d2ff"), 1.5, Qt.DotLine)
            painter.setPen(pattern_pen)
            painter.drawLine(0, 0, w, h)
            painter.drawLine(0, h, w, 0)
            painter.drawEllipse(QPoint(int(w / 2), int(h / 2)), int(min(w, h) * 0.38), int(min(w, h) * 0.38))

            # 4 Corner Alignment Circles
            corner_r = 18
            corners = [(40, 40), (w - 40, 40), (40, h - 40), (w - 40, h - 40)]
            for cx, cy in corners:
                painter.setBrush(QBrush(QColor("#ff1744")))
                painter.setPen(QPen(QColor("#ffffff"), 2))
                painter.drawEllipse(QPoint(cx, cy), corner_r, corner_r)
                painter.setBrush(QBrush(QColor("#ffffff")))
                painter.drawEllipse(QPoint(cx, cy), 4, 4)

            # Header text
            painter.setPen(QColor("#ffffff"))
            font_title = QFont("Segoe UI", 22, QFont.Bold)
            painter.setFont(font_title)
            painter.drawText(QRectF(0, h * 0.22, w, 40), Qt.AlignCenter, "INTERACTIVE TABLETOP PROJECTOR TEST")

            res_text = f"Resolution: {w} × {h}"
            if self.display_info:
                res_text += f"   |   Display: {self.display_info.name}"

            painter.setPen(QColor("#00d2ff"))
            font_sub = QFont("Segoe UI", 13, QFont.Bold)
            painter.setFont(font_sub)
            painter.drawText(QRectF(0, h * 0.22 + 45, w, 30), Qt.AlignCenter, res_text)
            return

        self.btn_start.hide()

        # RENDER ACTIVE TARGETS
        for t in self.controller.targets:
            if not t.active:
                continue

            tx = int(t.x * w)
            ty = int(t.y * h)
            r = t.radius * 1.25  # Slightly larger for projected display
            base_col = QColor(t.color_hex)

            # Outer Radial Glow
            glow_rad = r * (1.7 if t.is_hovered else 1.35)
            radial = QRadialGradient(QPoint(tx, ty), glow_rad)
            alpha = 180 if t.is_hovered else 90
            radial.setColorAt(0.0, QColor(base_col.red(), base_col.green(), base_col.blue(), alpha))
            radial.setColorAt(1.0, QColor(base_col.red(), base_col.green(), base_col.blue(), 0))

            painter.setBrush(QBrush(radial))
            painter.setPen(Qt.NoPen)
            painter.drawEllipse(QPoint(tx, ty), int(glow_rad), int(glow_rad))

            # Target Body
            body_brush = QBrush(base_col) if not t.is_hovered else QBrush(base_col.lighter(130))
            painter.setBrush(body_brush)
            painter.setPen(QPen(QColor("#ffffff"), 2.5 if t.is_hovered else 1.5))
            painter.drawEllipse(QPoint(tx, ty), int(r), int(r))

            # Inner Ring
            painter.setPen(QPen(QColor("#ffffff"), 2))
            painter.drawEllipse(QPoint(tx, ty), int(r * 0.4), int(r * 0.4))

            # Target Label Text
            painter.setPen(QColor("#ffffff"))
            font_lbl = QFont("Segoe UI", 9, QFont.Bold)
            painter.setFont(font_lbl)
            painter.drawText(QRectF(tx - r - 6, ty + r + 4, (r + 6) * 2, 20), Qt.AlignCenter, t.label)

        # CURSOR HOVER CROSSHAIR
        if 0 <= self._hover_pos.x() <= w and 0 <= self._hover_pos.y() <= h:
            cx = self._hover_pos.x()
            cy = self._hover_pos.y()
            c_pen = QPen(QColor("#00d2ff"), 2, Qt.SolidLine)
            painter.setPen(c_pen)
            painter.setBrush(Qt.NoBrush)
            painter.drawEllipse(QPoint(cx, cy), 12, 12)
            painter.drawLine(cx - 18, cy, cx - 6, cy)
            painter.drawLine(cx + 6, cy, cx + 18, cy)
            painter.drawLine(cx, cy - 18, cx, cy - 6)
            painter.drawLine(cx, cy + 6, cx, cy + 18)

        # GAME OVER / PAUSE OVERLAYS
        if self.controller.game_paused:
            overlay_rect = QRectF(w * 0.30, h * 0.40, w * 0.40, 70)
            painter.fillRect(overlay_rect, QColor(13, 16, 26, 230))
            painter.setPen(QPen(QColor("#ffd600"), 2))
            painter.drawRoundedRect(overlay_rect, 10, 10)
            painter.setPen(QColor("#ffd600"))
            font = QFont("Segoe UI", 18, QFont.Bold)
            painter.setFont(font)
            painter.drawText(overlay_rect, Qt.AlignCenter, "⏸ GAME PAUSED")
        elif self.controller.game_over:
            overlay_rect = QRectF(w * 0.25, h * 0.35, w * 0.50, 100)
            painter.fillRect(overlay_rect, QColor(13, 16, 26, 240))
            painter.setPen(QPen(QColor("#ff1744"), 2))
            painter.drawRoundedRect(overlay_rect, 10, 10)
            painter.setPen(QColor("#ff1744"))
            font = QFont("Segoe UI", 20, QFont.Bold)
            painter.setFont(font)
            painter.drawText(QRectF(overlay_rect.x(), overlay_rect.y() + 15, overlay_rect.width(), 40), Qt.AlignCenter, "🎮 GAME OVER!")
            painter.setPen(QColor("#ffffff"))
            font_sub = QFont("Segoe UI", 12)
            painter.setFont(font_sub)
            painter.drawText(QRectF(overlay_rect.x(), overlay_rect.y() + 55, overlay_rect.width(), 30), Qt.AlignCenter, f"Final Score: {self.controller.score}   |   Hits: {self.controller.hits}")


class ProjectorWindow(QMainWindow):
    closed = Signal()

    def __init__(self, game_controller: GameController, display_info: DisplayInfo, parent=None):
        super().__init__(parent)
        self.controller = game_controller
        self.display_info = display_info

        self.setWindowTitle(f"Projector Output - {display_info.name}")
        self.canvas = ProjectorCanvas(game_controller, self)
        self.canvas.display_info = display_info
        self.setCentralWidget(self.canvas)

        # Configure geometry on target monitor
        self.move_to_display(display_info)

    def move_to_display(self, display_info: DisplayInfo):
        self.display_info = display_info
        self.canvas.display_info = display_info

        # Position window on target screen geometry
        geom = display_info.screen.geometry()
        self.setGeometry(geom)

        # Set screen handle
        if hasattr(self, "windowHandle") and self.windowHandle():
            self.windowHandle().setScreen(display_info.screen)

    def set_test_mode(self, enabled: bool):
        self.canvas.test_mode = enabled
        self.canvas.update()

    def closeEvent(self, event):
        self.closed.emit()
        super().closeEvent(event)
