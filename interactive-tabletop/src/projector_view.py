# projector_view.py
"""
Dedicated Projector Output Window for Interactive Tabletop System.
Renders a standalone fullscreen game surface on the external monitor/projector display.
Uses the shared GameController as the single source of truth for all game state.
"""

import math
from PySide6.QtCore import Qt, QPoint, QRectF, Signal, Slot
from PySide6.QtGui import QPainter, QColor, QPen, QBrush, QRadialGradient, QFont
from PySide6.QtWidgets import QMainWindow, QWidget, QVBoxLayout, QPushButton, QLabel

from game import GameController
from game_state import LOGICAL_WIDTH, LOGICAL_HEIGHT
from display_manager import DisplayInfo


# ── Projector Canvas ──────────────────────────────────────────────────────────

class ProjectorCanvas(QWidget):
    """
    Full-window canvas that renders the Circle Tapper game on the projector.
    Reads all game state from the shared GameController.
    Handles mouse interaction directly on the projector window.
    """

    def __init__(self, game_controller: GameController, parent=None):
        super().__init__(parent)
        self.controller = game_controller
        self.setMouseTracking(True)
        self._hover_pos = QPoint(-100, -100)
        self._test_mode = False
        self.display_info: DisplayInfo = None

        # START GAME button — visible during test pattern mode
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

        # Repaint whenever game state changes
        self.controller.targets_updated.connect(self._safe_update)
        self.controller.state_changed.connect(self._safe_update)
        self.controller.stats_updated.connect(self._safe_update)

    @Slot()
    def _safe_update(self, *args):
        try:
            self.update()
        except RuntimeError:
            pass

    def cleanup(self):
        try:
            self.controller.targets_updated.disconnect(self._safe_update)
        except Exception:
            pass
        try:
            self.controller.state_changed.disconnect(self._safe_update)
        except Exception:
            pass
        try:
            self.controller.stats_updated.disconnect(self._safe_update)
        except Exception:
            pass

    @property
    def test_mode(self) -> bool:
        return self._test_mode

    @test_mode.setter
    def test_mode(self, enabled: bool):
        self._test_mode = enabled
        if hasattr(self, 'btn_start'):
            if self._test_mode:
                self.btn_start.show()
            else:
                self.btn_start.hide()
        self.update()

    @property
    def targets(self):
        return self.controller.targets

    def _on_start_clicked(self):
        self.test_mode = False
        if not self.controller.game_running:
            self.controller.start_game()
            self.controller.log_requested.emit("Projector game started", "GAME")
        self.update()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        w = self.width()
        h = self.height()
        self.btn_start.setGeometry(int(w / 2 - 110), int(h / 2 + 60), 220, 52)

    # ── Mouse interaction ─────────────────────────────────────────────────────

    def mouseMoveEvent(self, event):
        self._hover_pos = event.position().toPoint()
        w = max(1, self.width())
        h = max(1, self.height())
        lx = (self._hover_pos.x() / w) * LOGICAL_WIDTH
        ly = (self._hover_pos.y() / h) * LOGICAL_HEIGHT
        self.controller.check_hover(lx, ly)
        self.update()

    def mousePressEvent(self, event):
        if event.button() != Qt.LeftButton:
            return
        if self.test_mode:
            return

        pos = event.position().toPoint()
        w = max(1, self.width())
        h = max(1, self.height())
        lx = (pos.x() / w) * LOGICAL_WIDTH
        ly = (pos.y() / h) * LOGICAL_HEIGHT

        # Game interaction — delegated entirely to GameController
        self.controller.process_interaction(lx, ly)
        self.update()

    def leaveEvent(self, event):
        self._hover_pos = QPoint(-100, -100)
        self.controller.check_hover(-999, -999)
        self.update()

    # ── Painting ──────────────────────────────────────────────────────────────

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        w = self.width()
        h = self.height()

        # ── Background ──
        painter.fillRect(0, 0, w, h, QColor("#080910"))

        # ── Grid ──
        grid_pen = QPen(QColor("#14192b"), 1, Qt.DashLine)
        painter.setPen(grid_pen)
        grid_size = 60
        for x in range(0, w, grid_size):
            painter.drawLine(x, 0, x, h)
        for y in range(0, h, grid_size):
            painter.drawLine(0, y, w, y)

        # ── Outer border glow ──
        running = self.controller.game_running
        paused = self.controller.game_paused
        border_col = QColor("#00e676") if (running and not paused) else QColor("#00d2ff")
        painter.setPen(QPen(border_col, 2))
        painter.drawRoundedRect(6, 6, w - 12, h - 12, 10, 10)

        # ── TEST PATTERN ──────────────────────────────────────────────────────
        if self._test_mode:
            self._paint_test_pattern(painter, w, h)
            return

        # ── TARGETS ──────────────────────────────────────────────────────────
        scale_x = w / LOGICAL_WIDTH
        scale_y = h / LOGICAL_HEIGHT
        scale_r = (scale_x + scale_y) / 2.0

        for t in self.controller.targets:
            if not t.active:
                continue
            tx = int(t.x * scale_x)
            ty = int(t.y * scale_y)
            r = max(14.0, t.radius * 1.35 * scale_r)
            base_col = QColor(t.color_hex)

            # Outer glow
            glow_rad = r * (1.8 if t.is_hovered else 1.45)
            radial = QRadialGradient(QPoint(tx, ty), glow_rad)
            alpha = 200 if t.is_hovered else 100
            radial.setColorAt(0.0, QColor(base_col.red(), base_col.green(), base_col.blue(), alpha))
            radial.setColorAt(1.0, QColor(base_col.red(), base_col.green(), base_col.blue(), 0))
            painter.setBrush(QBrush(radial))
            painter.setPen(Qt.NoPen)
            painter.drawEllipse(QPoint(tx, ty), int(glow_rad), int(glow_rad))

            # Target body
            body_brush = QBrush(base_col) if not t.is_hovered else QBrush(base_col.lighter(135))
            painter.setBrush(body_brush)
            painter.setPen(QPen(QColor("#ffffff"), 2.5 if t.is_hovered else 1.5))
            painter.drawEllipse(QPoint(tx, ty), int(r), int(r))

            # Inner ring
            painter.setPen(QPen(QColor("#ffffff"), 2))
            painter.drawEllipse(QPoint(tx, ty), int(r * 0.38), int(r * 0.38))

            # Label
            painter.setPen(QColor("#ffffff"))
            font_lbl = QFont("Segoe UI", 10, QFont.Bold)
            painter.setFont(font_lbl)
            painter.drawText(QRectF(tx - r - 8, ty + r + 4, (r + 8) * 2, 22), Qt.AlignCenter, t.label)

        # ── CROSSHAIR ──────────────────────────────────────────────────────
        if 0 <= self._hover_pos.x() <= w and 0 <= self._hover_pos.y() <= h:
            cx = self._hover_pos.x()
            cy = self._hover_pos.y()
            painter.setPen(QPen(QColor("#00d2ff"), 2, Qt.SolidLine))
            painter.setBrush(Qt.NoBrush)
            painter.drawEllipse(QPoint(cx, cy), 14, 14)
            painter.drawLine(cx - 22, cy, cx - 8, cy)
            painter.drawLine(cx + 8, cy, cx + 22, cy)
            painter.drawLine(cx, cy - 22, cx, cy - 8)
            painter.drawLine(cx, cy + 8, cx, cy + 22)

        # ── OVERLAYS ───────────────────────────────────────────────────────
        if paused:
            overlay_rect = QRectF(w * 0.30, h * 0.40, w * 0.40, 72)
            painter.fillRect(overlay_rect, QColor(13, 16, 26, 230))
            painter.setPen(QPen(QColor("#ffd600"), 2))
            painter.drawRoundedRect(overlay_rect, 10, 10)
            painter.setPen(QColor("#ffd600"))
            painter.setFont(QFont("Segoe UI", 20, QFont.Bold))
            painter.drawText(overlay_rect, Qt.AlignCenter, "⏸ GAME PAUSED")
        elif self.controller.game_over:
            overlay_rect = QRectF(w * 0.25, h * 0.35, w * 0.50, 110)
            painter.fillRect(overlay_rect, QColor(13, 16, 26, 240))
            painter.setPen(QPen(QColor("#ff1744"), 2))
            painter.drawRoundedRect(overlay_rect, 10, 10)
            painter.setPen(QColor("#ff1744"))
            painter.setFont(QFont("Segoe UI", 22, QFont.Bold))
            painter.drawText(
                QRectF(overlay_rect.x(), overlay_rect.y() + 15, overlay_rect.width(), 42),
                Qt.AlignCenter, "🎮 GAME OVER!"
            )
            painter.setPen(QColor("#ffffff"))
            painter.setFont(QFont("Segoe UI", 13))
            painter.drawText(
                QRectF(overlay_rect.x(), overlay_rect.y() + 60, overlay_rect.width(), 32),
                Qt.AlignCenter,
                f"Score: {self.controller.score}   |   Hits: {self.controller.hits}"
            )

    def _paint_test_pattern(self, painter: QPainter, w: int, h: int):
        """Draws the projector test / calibration pattern."""
        # Diagonal cross lines
        painter.setPen(QPen(QColor("#00d2ff"), 1.5, Qt.DotLine))
        painter.drawLine(0, 0, w, h)
        painter.drawLine(0, h, w, 0)

        # Central circle
        painter.drawEllipse(
            QPoint(int(w / 2), int(h / 2)),
            int(min(w, h) * 0.38), int(min(w, h) * 0.38)
        )

        # 4 Corner markers
        corner_r = 22
        corners = [(50, 50), (w - 50, 50), (50, h - 50), (w - 50, h - 50)]
        for cx, cy in corners:
            painter.setBrush(QBrush(QColor("#ff1744")))
            painter.setPen(QPen(QColor("#ffffff"), 2.5))
            painter.drawEllipse(QPoint(cx, cy), corner_r, corner_r)
            painter.setBrush(QBrush(QColor("#ffffff")))
            painter.drawEllipse(QPoint(cx, cy), 5, 5)

            # Corner lines
            painter.setPen(QPen(QColor("#ffffff"), 1.5))
            line_len = 40
            if cx < w / 2:
                painter.drawLine(cx, cy, cx + line_len, cy)
            else:
                painter.drawLine(cx - line_len, cy, cx, cy)
            if cy < h / 2:
                painter.drawLine(cx, cy, cx, cy + line_len)
            else:
                painter.drawLine(cx, cy - line_len, cx, cy)

        # Color bar
        bar_w = (w - 80) / 7
        colors = ["#ff1744", "#00d2ff", "#00e676", "#ffd600", "#ab47bc", "#00e5ff", "#ff9100"]
        for i, c in enumerate(colors):
            painter.fillRect(int(40 + i * bar_w), h - 50, int(bar_w - 3), 28, QColor(c))

        # Main title
        painter.setPen(QColor("#ffffff"))
        painter.setFont(QFont("Segoe UI", 26, QFont.Bold))
        painter.drawText(QRectF(0, h * 0.18, w, 50), Qt.AlignCenter, "INTERACTIVE TABLETOP")

        painter.setPen(QColor("#00d2ff"))
        painter.setFont(QFont("Segoe UI", 16, QFont.Bold))
        painter.drawText(QRectF(0, h * 0.18 + 52, w, 36), Qt.AlignCenter, "PROJECTOR TEST")

        # Resolution & display info
        res_text = f"Resolution: {w} × {h}"
        if self.display_info:
            res_text += f"    |    Display: {self.display_info.name}  ({self.display_info.friendly_name})"

        painter.setPen(QColor("#94a3b8"))
        painter.setFont(QFont("Segoe UI", 11))
        painter.drawText(QRectF(0, h * 0.18 + 92, w, 28), Qt.AlignCenter, res_text)


# ── Projector Window ──────────────────────────────────────────────────────────

class ProjectorWindow(QMainWindow):
    """
    Standalone fullscreen window placed on the selected display.
    Contains only the ProjectorCanvas — no dashboard controls.
    """
    closed = Signal()

    def __init__(self, game_controller: GameController, display_info: DisplayInfo, parent=None):
        super().__init__(parent)
        self.controller = game_controller
        self.display_info = display_info

        self.setWindowTitle(f"Projector — {display_info.friendly_name}")
        # Remove window chrome for a clean projector surface
        self.setWindowFlags(Qt.Window | Qt.FramelessWindowHint)

        self.canvas = ProjectorCanvas(game_controller, self)
        self.canvas.display_info = display_info
        self.setCentralWidget(self.canvas)

        # Move to and fill the target display
        self._place_on_display(display_info)

    def _place_on_display(self, display_info: DisplayInfo):
        """Moves the window onto the target screen and makes it fullscreen."""
        geom = display_info.screen.geometry()
        self.setGeometry(geom)
        handle = self.windowHandle()
        if handle:
            handle.setScreen(display_info.screen)
        self.showFullScreen()

    def set_test_mode(self, enabled: bool):
        self.canvas.test_mode = enabled
        self.canvas.update()

    def toggle_fullscreen(self):
        if self.isFullScreen():
            self.showNormal()
        else:
            self.showFullScreen()

    def closeEvent(self, event):
        if hasattr(self, 'canvas') and self.canvas:
            self.canvas.cleanup()
        self.closed.emit()
        super().closeEvent(event)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape:
            self.close()
        elif event.key() == Qt.Key_F11:
            self.toggle_fullscreen()
        else:
            super().keyPressEvent(event)
