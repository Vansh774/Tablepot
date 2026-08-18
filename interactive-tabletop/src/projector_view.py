# projector_view.py
"""
Dedicated Projector Output Window for Interactive Tabletop System.
Renders a standalone fullscreen game surface on the external monitor/projector display.
Uses the shared GameController as the single source of truth for all game state.

Task 7 extension:
    Added CalibrationMode — displays the four calibration point markers.
    Added Test Mapping marker — displays a crosshair at a mapped projector coordinate.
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

    Modes (mutually exclusive; set via properties):
        Normal game mode  — default
        Test pattern mode — set test_mode = True
        Calibration mode  — set calibration_mode = True, current_point_idx = 0..3
    """

    def __init__(self, game_controller: GameController, parent=None):
        super().__init__(parent)
        self.controller = game_controller
        self.setMouseTracking(True)
        self._hover_pos = QPoint(-100, -100)
        self._test_mode = False
        self.display_info: DisplayInfo = None

        # ── Calibration mode state ─────────────────────────────────────────
        self._calibration_mode: bool = False
        self._cal_current_point: int = 0   # which dot is "active" (0-3)

        # ── Test mapping marker ────────────────────────────────────────────
        # When set, a crosshair is drawn at this projector pixel position.
        self._test_marker_x: float = -1.0
        self._test_marker_y: float = -1.0
        self._test_marker_visible: bool = False

        # Fingertip mapping cursor & Dwell progress
        self._fingertip_cursor_x: float = -1.0
        self._fingertip_cursor_y: float = -1.0
        self._fingertip_cursor_visible: bool = False
        self._dwell_target_id: Optional[str] = None
        self._dwell_progress: float = 0.0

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

    # ── Mode properties ───────────────────────────────────────────────────────

    @property
    def test_mode(self) -> bool:
        return self._test_mode

    @test_mode.setter
    def test_mode(self, enabled: bool):
        self._test_mode = enabled
        if enabled:
            self._calibration_mode = False
        if hasattr(self, 'btn_start'):
            if self._test_mode:
                self.btn_start.show()
            else:
                self.btn_start.hide()
        self.update()

    @property
    def calibration_mode(self) -> bool:
        return self._calibration_mode

    def set_calibration_mode(self, active: bool, current_point_idx: int = 0):
        """
        Enable or disable calibration pattern mode.

        Args:
            active:            True to show the 4-point calibration pattern.
            current_point_idx: Which of the 4 points is currently being captured (0-3).
                               The active dot is rendered more prominently.
        """
        self._calibration_mode = active
        self._cal_current_point = max(0, min(current_point_idx, 3))
        if active:
            self._test_mode = False
            self.btn_start.hide()
        self._test_marker_visible = False
        self.update()

    def set_test_marker(self, proj_x: float, proj_y: float):
        """
        Show a crosshair at the given projector pixel position during mapping test.
        Call with (-1, -1) to hide the marker.
        """
        if proj_x < 0 or proj_y < 0:
            self._test_marker_visible = False
        else:
            self._test_marker_x = proj_x
            self._test_marker_y = proj_y
            self._test_marker_visible = True
        self.update()

    def clear_test_marker(self):
        """Hide the test mapping marker."""
        self._test_marker_visible = False
        self.update()

    def set_fingertip_cursor(self, proj_x: float, proj_y: float):
        """
        Position and display the mapped index fingertip cursor on the projector canvas.
        Coordinates are in projector-space pixels.
        """
        if proj_x < 0 or proj_y < 0:
            self._fingertip_cursor_visible = False
        else:
            w, h = self.width(), self.height()
            if w > 0 and h > 0:
                self._fingertip_cursor_x = max(0.0, min(float(proj_x), float(w)))
                self._fingertip_cursor_y = max(0.0, min(float(proj_y), float(h)))
            else:
                self._fingertip_cursor_x = float(proj_x)
                self._fingertip_cursor_y = float(proj_y)
            self._fingertip_cursor_visible = True
        self.update()

    def clear_fingertip_cursor(self):
        """Hide the projected fingertip cursor when hand is lost or test disabled."""
        if self._fingertip_cursor_visible:
            self._fingertip_cursor_visible = False
            self._dwell_progress = 0.0
            self._dwell_target_id = None
            self.update()

    def set_dwell_progress(self, target_id: str, progress: float):
        """Updates dwell progress (0.0 .. 1.0) on the target under fingertip."""
        self._dwell_target_id = target_id if target_id else None
        self._dwell_progress = max(0.0, min(1.0, float(progress)))
        self.update()

    # ── Calibration point geometry helper ────────────────────────────────────

    def _calibration_points(self, w: int, h: int):
        """
        Compute the four calibration point positions (TL, TR, BR, BL)
        in projector pixel coordinates using the same 8% inset as CalibrationManager.
        """
        from calibration import _INSET_FRAC
        ix = w * _INSET_FRAC
        iy = h * _INSET_FRAC
        return [
            (ix,     iy    ),   # 0: TL
            (w - ix, iy    ),   # 1: TR
            (w - ix, h - iy),   # 2: BR
            (ix,     h - iy),   # 3: BL
        ]

    # ── Game canvas helpers ───────────────────────────────────────────────────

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
        if self.test_mode or self._calibration_mode:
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

        # ── CALIBRATION MODE ─────────────────────────────────────────────────
        if self._calibration_mode:
            self._paint_calibration_pattern(painter, w, h)
            if self._test_marker_visible:
                self._paint_test_marker(painter)
            if self._fingertip_cursor_visible:
                self._paint_fingertip_cursor(painter)
            return

        # ── Outer border glow ──
        running = self.controller.game_running
        paused = self.controller.game_paused
        border_col = QColor("#00e676") if (running and not paused) else QColor("#00d2ff")
        painter.setPen(QPen(border_col, 2))
        painter.drawRoundedRect(6, 6, w - 12, h - 12, 10, 10)

        # ── TEST PATTERN ──────────────────────────────────────────────────────
        if self._test_mode:
            self._paint_test_pattern(painter, w, h)
            if self._test_marker_visible:
                self._paint_test_marker(painter)
            if self._fingertip_cursor_visible:
                self._paint_fingertip_cursor(painter)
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

            # Dwell Progress Ring (Task 9.1)
            if self._dwell_target_id == t.id and self._dwell_progress > 0.0:
                prog_r = r + 8.0
                rect_prog = QRectF(tx - prog_r, ty - prog_r, prog_r * 2.0, prog_r * 2.0)
                # Background track
                painter.setBrush(Qt.NoBrush)
                painter.setPen(QPen(QColor(255, 255, 255, 45), 4))
                painter.drawEllipse(QPoint(tx, ty), int(prog_r), int(prog_r))
                # Active filling progress arc (90 deg is top, goes clockwise)
                span_angle = int(-360 * 16 * self._dwell_progress)
                painter.setPen(QPen(QColor("#00e676"), 4.5, Qt.SolidLine, Qt.RoundCap))
                painter.drawArc(rect_prog, 90 * 16, span_angle)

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

        # ── Test mapping marker (game mode, if somehow triggered) ──────────
        if self._test_marker_visible:
            self._paint_test_marker(painter)

        # ── Fingertip cursor overlay ───────────────────────────────────────
        if self._fingertip_cursor_visible:
            self._paint_fingertip_cursor(painter)

    # ── Calibration Pattern ───────────────────────────────────────────────────

    def _paint_calibration_pattern(self, painter: QPainter, w: int, h: int):
        """Draw the four-point calibration pattern on the projector."""
        # Solid black background (override grid)
        painter.fillRect(0, 0, w, h, QColor("#050608"))

        # Title bar at top center
        painter.setPen(QColor("#00d2ff"))
        painter.setFont(QFont("Segoe UI", 14, QFont.Bold))
        painter.drawText(
            QRectF(0, 18, w, 28), Qt.AlignCenter,
            "CALIBRATION MODE  —  Look at the projected dot, then click it in the camera preview"
        )

        # Thin border
        painter.setPen(QPen(QColor("#1e293b"), 2))
        painter.setBrush(Qt.NoBrush)
        painter.drawRect(4, 4, w - 8, h - 8)

        cal_pts = self._calibration_points(w, h)
        labels  = ["1\nTOP-LEFT", "2\nTOP-RIGHT", "3\nBOTTOM-RIGHT", "4\nBOTTOM-LEFT"]
        label_names = ["1", "2", "3", "4"]

        for idx, ((cx, cy), lbl) in enumerate(zip(cal_pts, labels)):
            is_active    = (idx == self._cal_current_point)
            is_captured  = (idx < self._cal_current_point)

            if is_active:
                # Bright pulsing look (just use brighter colours)
                dot_color  = QColor("#ffd600")
                ring_color = QColor(255, 214, 0, 120)
                ring_r     = 42
                dot_r      = 18
                label_color = QColor("#ffd600")
                status_text = f"▶ CAPTURE NOW"
            elif is_captured:
                dot_color  = QColor("#00e676")
                ring_color = QColor(0, 230, 118, 60)
                ring_r     = 28
                dot_r      = 12
                label_color = QColor("#00e676")
                status_text = "✓ CAPTURED"
            else:
                dot_color  = QColor("#2a3450")
                ring_color = QColor(42, 52, 80, 80)
                ring_r     = 28
                dot_r      = 12
                label_color = QColor("#475569")
                status_text = "PENDING"

            cxi = int(cx)
            cyi = int(cy)

            # Outer glow ring
            painter.setBrush(QBrush(ring_color))
            painter.setPen(Qt.NoPen)
            painter.drawEllipse(QPoint(cxi, cyi), ring_r, ring_r)

            # Main dot
            painter.setBrush(QBrush(dot_color))
            if is_active:
                painter.setPen(QPen(QColor("#ffffff"), 3))
            else:
                painter.setPen(QPen(QColor("#475569"), 1.5))
            painter.drawEllipse(QPoint(cxi, cyi), dot_r, dot_r)

            # Inner white center (crosshair reference)
            painter.setBrush(QBrush(QColor("#ffffff")))
            painter.setPen(Qt.NoPen)
            painter.drawEllipse(QPoint(cxi, cyi), 4, 4)

            # Corner direction lines
            line_len = 48 if is_active else 32
            painter.setPen(QPen(label_color, 1.5))
            # Horizontal arm away from corner
            if cx < w / 2:
                painter.drawLine(cxi + dot_r + 4, cyi, cxi + dot_r + 4 + line_len, cyi)
            else:
                painter.drawLine(cxi - dot_r - 4, cyi, cxi - dot_r - 4 - line_len, cyi)
            # Vertical arm away from corner
            if cy < h / 2:
                painter.drawLine(cxi, cyi + dot_r + 4, cxi, cyi + dot_r + 4 + line_len)
            else:
                painter.drawLine(cxi, cyi - dot_r - 4, cxi, cyi - dot_r - 4 - line_len)

            # Point number label
            font_num = QFont("Segoe UI", 16 if is_active else 11, QFont.Bold)
            painter.setFont(font_num)
            painter.setPen(label_color)
            num_rect = QRectF(cxi - 40, cyi + dot_r + 8, 80, 30)
            painter.drawText(num_rect, Qt.AlignCenter, label_names[idx])

            # Status text under number
            font_st = QFont("Segoe UI", 9)
            painter.setFont(font_st)
            painter.setPen(label_color)
            st_rect = QRectF(cxi - 70, cyi + dot_r + 40, 140, 20)
            painter.drawText(st_rect, Qt.AlignCenter, status_text)

        # Progress bar at bottom
        n_captured = self._cal_current_point
        prog_text = f"Progress: {n_captured} / 4 points captured"
        painter.setPen(QColor("#94a3b8"))
        painter.setFont(QFont("Segoe UI", 11))
        painter.drawText(QRectF(0, h - 36, w, 28), Qt.AlignCenter, prog_text)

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

    def _paint_test_marker(self, painter: QPainter):
        """Draw a green crosshair at the mapped projector test position."""
        mx = int(self._test_marker_x)
        my = int(self._test_marker_y)
        r  = 22

        # Outer glow
        painter.setBrush(QBrush(QColor(0, 230, 118, 60)))
        painter.setPen(Qt.NoPen)
        painter.drawEllipse(QPoint(mx, my), r + 10, r + 10)

        # Circle
        painter.setBrush(Qt.NoBrush)
        painter.setPen(QPen(QColor("#00e676"), 3))
        painter.drawEllipse(QPoint(mx, my), r, r)

        # Crosshair lines
        arm = 40
        painter.setPen(QPen(QColor("#00e676"), 2))
        painter.drawLine(mx - arm, my, mx - r - 2, my)
        painter.drawLine(mx + r + 2, my, mx + arm, my)
        painter.drawLine(mx, my - arm, mx, my - r - 2)
        painter.drawLine(mx, my + r + 2, mx, my + arm)

        # Inner dot
        painter.setBrush(QBrush(QColor("#00e676")))
        painter.setPen(Qt.NoPen)
        painter.drawEllipse(QPoint(mx, my), 5, 5)

        # Label
        painter.setPen(QColor("#00e676"))
        painter.setFont(QFont("Segoe UI", 10, QFont.Bold))
        painter.drawText(
            QRectF(mx - 60, my + r + 6, 120, 22),
            Qt.AlignCenter,
            f"TEST  ({mx}, {my})"
        )

    def _paint_fingertip_cursor(self, painter: QPainter):
        """
        Renders a high-visibility, crisp projected fingertip cursor on the projector surface.
        Visual style:
          - Outer magenta glow ring
          - Precision magenta ring with crosshairs (───●───)
          - Solid bright center focal point
          - Clean coordinate text badge
        """
        fx = int(self._fingertip_cursor_x)
        fy = int(self._fingertip_cursor_y)
        r = 16

        # 1. Outer glow ring
        painter.setBrush(QBrush(QColor(255, 0, 220, 45)))
        painter.setPen(Qt.NoPen)
        painter.drawEllipse(QPoint(fx, fy), r + 12, r + 12)

        # 2. Main precision ring
        painter.setBrush(Qt.NoBrush)
        painter.setPen(QPen(QColor("#ff00dc"), 2.5))
        painter.drawEllipse(QPoint(fx, fy), r, r)

        # 3. Precision crosshair arms (───●───)
        arm = 32
        painter.setPen(QPen(QColor("#00d2ff"), 2))
        painter.drawLine(fx - arm, fy, fx - r - 2, fy)
        painter.drawLine(fx + r + 2, fy, fx + arm, fy)
        painter.drawLine(fx, fy - arm, fx, fy - r - 2)
        painter.drawLine(fx, fy + r + 2, fx, fy + arm)

        # 4. Center bright dot
        painter.setBrush(QBrush(QColor("#ffffff")))
        painter.setPen(QPen(QColor("#ff00dc"), 1))
        painter.drawEllipse(QPoint(fx, fy), 4, 4)

        # 5. Crisp label badge below cursor
        painter.setPen(QColor("#00d2ff"))
        painter.setFont(QFont("Segoe UI", 9, QFont.Bold))
        painter.drawText(
            QRectF(fx - 65, fy + r + 5, 130, 18),
            Qt.AlignCenter,
            f"FINGER ({fx}, {fy})"
        )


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

    def set_calibration_mode(self, active: bool, current_point_idx: int = 0):
        """Delegate to canvas."""
        self.canvas.set_calibration_mode(active, current_point_idx)

    def set_test_marker(self, proj_x: float, proj_y: float):
        """Show (or hide) the green mapping test marker on the projector."""
        self.canvas.set_test_marker(proj_x, proj_y)

    def clear_test_marker(self):
        self.canvas.clear_test_marker()

    def set_fingertip_cursor(self, proj_x: float, proj_y: float):
        """Position and display the mapped index fingertip cursor on the projector."""
        if hasattr(self, 'canvas') and self.canvas:
            self.canvas.set_fingertip_cursor(proj_x, proj_y)

    def clear_fingertip_cursor(self):
        """Hide the projected fingertip cursor."""
        if hasattr(self, 'canvas') and self.canvas:
            self.canvas.clear_fingertip_cursor()

    def set_dwell_progress(self, target_id: str, progress: float):
        """Updates dwell progress on the canvas."""
        if hasattr(self, 'canvas') and self.canvas:
            self.canvas.set_dwell_progress(target_id, progress)

    def get_canvas_size(self):
        """Return the actual (width, height) of the canvas widget."""
        return self.canvas.width(), self.canvas.height()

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
