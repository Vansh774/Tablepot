# calibration_page.py
"""
Calibration Page for Interactive Tabletop Dashboard.

Provides the complete four-point camera-to-projector homography calibration UI:

  Left panel  — Live camera preview with click-to-capture interaction.
  Right panel — Status, progress, per-point coordinates, error metrics, and action buttons.

Calibration flow:
  1. User clicks [Start Calibration].
  2. Projector displays the 4-dot calibration pattern (via ProjectorWindow).
  3. For each point (TL → TR → BR → BL):
       a. Instructions tell user to look at the active projected dot.
       b. User clicks the dot's centre in the camera preview on the dashboard.
       c. Widget coordinates → letterbox-corrected → original 1280×720 camera coords.
       d. Camera point is recorded; projector point is known from geometry.
  4. Homography is computed via cv2.findHomography.
  5. Reprojection error is displayed.
  6. User can [Save Calibration], [Recalibrate], or [Test Mapping].

Test Mapping mode:
  - Mouse is moved over camera preview.
  - Each position is mapped through H → projector coords.
  - A green crosshair marker is drawn on the projector at the mapped position.
  - Numeric readout shows camera (x,y) → projector (x,y) in real time.

IMPORTANT:
  - DO NOT connect mapping to GameController.
  - DO NOT trigger any score, hit, or game-state changes.
  - Hand tracking is not used here; mouse only.
"""

from __future__ import annotations

from typing import Optional, List, Tuple

import cv2
import numpy as np

from PySide6.QtCore import Qt, Signal, Slot, QPoint, QPointF, QRectF, QTimer
from PySide6.QtGui import (
    QPainter, QColor, QPen, QBrush, QFont, QImage, QPixmap, QCursor
)
from PySide6.QtWidgets import (
    QFrame, QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QScrollArea, QMessageBox, QGridLayout, QSizePolicy
)

from camera import CameraManager
from calibration import CalibrationManager, CalibrationState, POINT_LABELS
from display_manager import DisplayManager
from hand_tracker import HandTracker, HandTrackingResult, HAND_CONNECTIONS


# ── CalibrationPreviewWidget ──────────────────────────────────────────────────

class CalibrationPreviewWidget(QWidget):
    """
    Camera preview widget tailored for the Calibration page.

    Behaviours:
      - Renders live camera frames with letterbox/pillarbox aspect-ratio correction.
      - In CAPTURE mode: left-click → emits camera_point_clicked(cam_x, cam_y).
        Rejects clicks in letterbox/padding areas.
      - Draws captured calibration point markers (numbered dots).
      - In TEST MAPPING mode: mouse move → emits camera_hover(cam_x, cam_y).
        Left-click has no effect.
      - All emitted coordinates are in original camera frame pixels (0..W, 0..H).
    """

    # Camera-space pixel coordinates of a valid click
    camera_point_clicked = Signal(float, float)
    # Camera-space pixel coordinates of mouse hover (test mapping mode)
    camera_hover         = Signal(float, float)
    # Emitted when user clicks outside the image area
    outside_click        = Signal()

    def __init__(self, camera_manager: CameraManager, parent=None):
        super().__init__(parent)
        self.camera_manager = camera_manager
        self.setMinimumSize(560, 315)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setCursor(QCursor(Qt.CrossCursor))

        self._pixmap: Optional[QPixmap] = None
        self._status_code = camera_manager.status_code
        self._cam_w: int  = 1280
        self._cam_h: int  = 720

        # Capture mode vs. test mapping mode
        self._capture_mode: bool = False
        self._test_mode:    bool = False

        # Current active point index (for visual highlight in capture mode)
        self._active_point_idx: int = 0

        # Captured camera points (None = not yet captured)
        self._captured_points: List[Optional[Tuple[float, float]]] = [None, None, None, None]

        # Last hover position in camera space (for test mode display)
        self._hover_cam: Optional[Tuple[float, float]] = None

        # Hand tracking overlay data (set via set_hand_tracker)
        self._hand_result: Optional[HandTrackingResult] = None

        # Connect to camera
        camera_manager.frame_received.connect(self._on_frame_received)
        camera_manager.status_changed.connect(self._on_status_changed)
        camera_manager.resolution_updated.connect(self._on_resolution_updated)
        self.setMouseTracking(True)

    def set_hand_tracker(self, tracker: HandTracker):
        """Attach a HandTracker so the preview draws the hand overlay."""
        tracker.hand_result_updated.connect(self._on_hand_result)

    @Slot(object)
    def _on_hand_result(self, result: HandTrackingResult):
        self._hand_result = result
        self.update()

    # ── Mode control ──────────────────────────────────────────────────────────

    def set_capture_mode(self, active: bool, point_idx: int = 0):
        """Enable click-to-capture mode for the given point index."""
        self._capture_mode = active
        self._test_mode    = False
        self._active_point_idx = point_idx
        self.update()

    def set_test_mode(self, active: bool):
        """Enable test mapping mode (mouse move → hover signal)."""
        self._test_mode    = active
        self._capture_mode = False
        self.update()

    def set_active_point(self, idx: int):
        self._active_point_idx = idx
        self.update()

    def update_captured_points(self, points: List[Optional[Tuple[float, float]]]):
        self._captured_points = list(points)
        self.update()

    def reset_points(self):
        self._captured_points = [None, None, None, None]
        self._hover_cam = None
        self._capture_mode = False
        self._test_mode    = False
        self.update()

    # ── Camera feed slots ─────────────────────────────────────────────────────

    @Slot(np.ndarray)
    def _on_frame_received(self, frame: np.ndarray):
        try:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb.shape
            self._cam_w = w
            self._cam_h = h
            q_img = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
            self._pixmap = QPixmap.fromImage(q_img)
            self.update()
        except Exception:
            pass

    @Slot(str, str)
    def _on_status_changed(self, code: str, _msg: str):
        self._status_code = code
        if code != "CONNECTED":
            self._pixmap = None
        self.update()

    @Slot(int, int)
    def _on_resolution_updated(self, w: int, h: int):
        if w > 0 and h > 0:
            self._cam_w = w
            self._cam_h = h

    # ── Coordinate helpers ────────────────────────────────────────────────────

    def _image_rect(self) -> Optional[Tuple[int, int, int, int]]:
        """Return the (x, y, w, h) of the displayed image inside the widget."""
        if self._pixmap is None or self._pixmap.isNull():
            return None
        pix_w = self._pixmap.width()
        pix_h = self._pixmap.height()
        ww = self.width()
        wh = self.height()
        scale    = min(ww / pix_w, wh / pix_h)
        img_w    = int(pix_w * scale)
        img_h    = int(pix_h * scale)
        img_x    = int((ww - img_w) / 2)
        img_y    = int((wh - img_h) / 2)
        return img_x, img_y, img_w, img_h

    def _widget_to_camera(self, wx: float, wy: float) -> Optional[Tuple[float, float]]:
        """
        Map widget pixel (wx, wy) to original camera-space pixel.
        Returns None if the click is in the letterbox / padding area.
        """
        rect = self._image_rect()
        if rect is None:
            return None
        img_x, img_y, img_w, img_h = rect

        # Check inside image area
        if not (img_x <= wx < img_x + img_w and img_y <= wy < img_y + img_h):
            return None

        cam_x = (wx - img_x) / img_w * self._cam_w
        cam_y = (wy - img_y) / img_h * self._cam_h
        cam_x = max(0.0, min(cam_x, float(self._cam_w)))
        cam_y = max(0.0, min(cam_y, float(self._cam_h)))
        return cam_x, cam_y

    def _camera_to_widget(self, cam_x: float, cam_y: float) -> Optional[QPointF]:
        """Map a camera-space point back to widget pixel."""
        rect = self._image_rect()
        if rect is None:
            return None
        img_x, img_y, img_w, img_h = rect
        wx = img_x + (cam_x / self._cam_w) * img_w
        wy = img_y + (cam_y / self._cam_h) * img_h
        return QPointF(wx, wy)

    # ── Mouse events ──────────────────────────────────────────────────────────

    def mousePressEvent(self, event):
        if event.button() != Qt.LeftButton:
            return
        if not self._capture_mode:
            return  # Clicks ignored unless in capture mode

        pos = event.position()
        result = self._widget_to_camera(pos.x(), pos.y())
        if result is None:
            self.outside_click.emit()
        else:
            cam_x, cam_y = result
            self.camera_point_clicked.emit(cam_x, cam_y)

    def mouseMoveEvent(self, event):
        if not self._test_mode:
            return
        pos = event.position()
        result = self._widget_to_camera(pos.x(), pos.y())
        if result:
            self._hover_cam = result
            self.camera_hover.emit(result[0], result[1])
            self.update()

    def leaveEvent(self, event):
        self._hover_cam = None
        self.update()

    # ── Paint ─────────────────────────────────────────────────────────────────

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setRenderHint(QPainter.SmoothPixmapTransform)

        ww = self.width()
        wh = self.height()

        # Background
        painter.fillRect(0, 0, ww, wh, QColor("#080a12"))

        # ── Live video frame ──
        if self._status_code == "CONNECTED" and self._pixmap and not self._pixmap.isNull():
            rect = self._image_rect()
            if rect:
                img_x, img_y, img_w, img_h = rect
                painter.drawPixmap(img_x, img_y, img_w, img_h, self._pixmap)

                # Border
                painter.setPen(QPen(QColor("#00d2ff"), 2))
                painter.setBrush(Qt.NoBrush)
                painter.drawRect(img_x, img_y, img_w, img_h)

                # Draw hand landmark overlay (camera-space visual feedback)
                self._draw_hand_overlay(painter, img_x, img_y, img_w, img_h)

                # Draw calibration point markers
                self._draw_cal_markers(painter)

                # Draw test-mode hover crosshair
                if self._test_mode and self._hover_cam:
                    wp = self._camera_to_widget(self._hover_cam[0], self._hover_cam[1])
                    if wp:
                        self._draw_hover_crosshair(painter, wp)

                # Mode overlay indicator
                if self._capture_mode:
                    mode_rect = QRectF(img_x + 6, img_y + 6, 210, 22)
                    painter.fillRect(mode_rect, QColor(0, 210, 255, 50))
                    painter.setPen(QColor("#00d2ff"))
                    painter.setFont(QFont("Segoe UI", 8, QFont.Bold))
                    label = POINT_LABELS[self._active_point_idx] if self._active_point_idx < 4 else ""
                    painter.drawText(mode_rect, Qt.AlignVCenter | Qt.AlignLeft,
                                     f"  ● CLICK: Point {self._active_point_idx + 1} — {label}")
                elif self._test_mode:
                    mode_rect = QRectF(img_x + 6, img_y + 6, 200, 22)
                    painter.fillRect(mode_rect, QColor(0, 230, 118, 50))
                    painter.setPen(QColor("#00e676"))
                    painter.setFont(QFont("Segoe UI", 8, QFont.Bold))
                    painter.drawText(mode_rect, Qt.AlignVCenter | Qt.AlignLeft,
                                     "  ● TEST MODE — Move mouse")
            return

        # ── Disconnected placeholder ──
        painter.setPen(QColor("#64748b"))
        painter.setFont(QFont("Segoe UI", 12, QFont.Bold))
        painter.drawText(
            QRectF(0, 0, ww, wh), Qt.AlignCenter,
            "Camera not connected\n\nConnect the camera to begin calibration."
        )

    def _draw_cal_markers(self, painter: QPainter):
        """Draw numbered dots for each captured calibration point."""
        colours = ["#ffd600", "#00d2ff", "#ff9100", "#ab47bc"]
        for idx, pt in enumerate(self._captured_points):
            if pt is None:
                continue
            wp = self._camera_to_widget(pt[0], pt[1])
            if wp is None:
                continue

            cx = int(wp.x())
            cy = int(wp.y())
            col = QColor(colours[idx % len(colours)])

            # Outer ring
            painter.setPen(QPen(col, 2))
            painter.setBrush(Qt.NoBrush)
            painter.drawEllipse(QPoint(cx, cy), 14, 14)

            # Inner filled dot
            painter.setBrush(QBrush(col))
            painter.setPen(Qt.NoPen)
            painter.drawEllipse(QPoint(cx, cy), 7, 7)

            # Number label
            painter.setPen(QColor("#ffffff"))
            painter.setFont(QFont("Segoe UI", 8, QFont.Bold))
            painter.drawText(QRectF(cx - 18, cy - 28, 36, 18), Qt.AlignCenter, str(idx + 1))

    def _draw_hover_crosshair(self, painter: QPainter, wp: QPointF):
        """Draw the test-mode hover crosshair in camera preview."""
        cx = int(wp.x())
        cy = int(wp.y())
        arm = 20
        painter.setPen(QPen(QColor("#00e676"), 2))
        painter.setBrush(Qt.NoBrush)
        painter.drawEllipse(QPoint(cx, cy), 10, 10)
        painter.drawLine(cx - arm, cy, cx - 4, cy)
        painter.drawLine(cx + 4,  cy, cx + arm, cy)
        painter.drawLine(cx, cy - arm, cx, cy - 4)
        painter.drawLine(cx, cy + 4,  cx, cy + arm)

    def _draw_hand_overlay(
        self,
        painter: QPainter,
        frame_x: int,
        frame_y: int,
        frame_w: int,
        frame_h: int,
    ):
        """
        Draw hand landmarks and index fingertip onto the displayed frame region.
        Coordinates are in camera-space normalized [0..1] and scaled to widget pixels.
        """
        result = self._hand_result
        if result is None or not result.hand_detected or not result.landmarks_norm:
            return

        def to_widget(nx: float, ny: float) -> QPointF:
            """Map normalized camera coord to widget pixel coord inside the frame rect."""
            return QPointF(
                frame_x + nx * frame_w,
                frame_y + ny * frame_h,
            )

        # ── 1. Draw hand skeleton connections ──
        painter.setPen(QPen(QColor("#00d2ff"), 1, Qt.SolidLine))
        painter.setBrush(Qt.NoBrush)
        lms = result.landmarks_norm
        for conn in HAND_CONNECTIONS:
            start_idx = conn.start
            end_idx = conn.end
            if start_idx < len(lms) and end_idx < len(lms):
                p1 = to_widget(lms[start_idx][0], lms[start_idx][1])
                p2 = to_widget(lms[end_idx][0], lms[end_idx][1])
                painter.drawLine(p1, p2)

        # ── 2. Draw all landmarks as small cyan circles ──
        painter.setBrush(QBrush(QColor("#00d2ff")))
        painter.setPen(QPen(QColor("#0d101a"), 1))
        INDEX_TIP_IDX = 8
        for i, (nx, ny) in enumerate(lms):
            if i == INDEX_TIP_IDX:
                continue  # drawn separately
            p = to_widget(nx, ny)
            painter.drawEllipse(p, 4, 4)

        # ── 3. Draw index fingertip as large magenta circle ──
        if result.index_tip_detected:
            tip_nx = result.index_tip_x_norm
            tip_ny = result.index_tip_y_norm
            tip_p = to_widget(tip_nx, tip_ny)

            # Outer glow ring
            painter.setPen(QPen(QColor(255, 0, 220, 100), 3))
            painter.setBrush(Qt.NoBrush)
            painter.drawEllipse(tip_p, 14, 14)

            # Filled inner circle
            painter.setBrush(QBrush(QColor("#ff00dc")))
            painter.setPen(QPen(QColor("#ffffff"), 1))
            painter.drawEllipse(tip_p, 8, 8)

            # Label above the fingertip
            label_x = tip_p.x() - 24
            label_y = tip_p.y() - 22
            painter.setPen(QColor("#ff00dc"))
            painter.setFont(QFont("Segoe UI", 8, QFont.Bold))
            painter.drawText(QRectF(label_x, label_y, 60, 16), Qt.AlignCenter, "INDEX TIP")


# ── CalibrationPage ───────────────────────────────────────────────────────────

class CalibrationPage(QFrame):
    """
    Complete Calibration tab for the Interactive Tabletop Dashboard.

    Wiring:
        dashboard creates:  CalibrationPage(camera_manager, display_manager, hand_tracker)
        dashboard calls:    page.set_projector_window(win)  whenever win opens/closes
    """

    log_requested = Signal(str, str)
    fingertip_test_toggled = Signal(bool)

    def __init__(
        self,
        camera_manager: CameraManager,
        display_manager: DisplayManager,
        hand_tracker: Optional[HandTracker] = None,
        parent=None,
    ):
        super().__init__(parent)
        self._camera_manager  = camera_manager
        self._display_manager = display_manager
        self._hand_tracker    = hand_tracker
        self._projector_window = None   # Set via set_projector_window()

        # CalibrationManager — manages all homography logic
        # NOTE: Do NOT pass self as parent yet since we build the CalibrationManager
        # before the UI widgets exist. We create it without calling load() here.
        self._cal = CalibrationManager(self)
        self._cal.state_changed.connect(self._on_cal_state_changed)
        self._cal.progress_changed.connect(self._on_cal_progress_changed)
        self._cal.calibrated.connect(self._on_calibrated)
        self._cal.error_message.connect(self._on_cal_error)
        self._cal.log_requested.connect(self.log_requested.emit)

        # Connect camera signals
        self._camera_manager.status_changed.connect(self._on_cam_status_for_badge)
        self._camera_manager.resolution_updated.connect(self._on_cam_resolution)
        w, h = self._camera_manager.get_resolution()
        if w > 0 and h > 0:
            self._cal.set_camera_resolution(w, h)

        # Build UI first (creates all labels/buttons the status refresh needs)
        self._build_ui()

        # NOW load saved calibration — with all slots connected and UI widgets ready.
        # This fires state_changed → _on_cal_state_changed → _refresh_status_ui
        # so the badge, tables, and buttons are all updated in the correct order.
        self._cal.load()          # silently does nothing if file absent
        self._refresh_status_ui() # explicit sync regardless of signal delivery

    # ── Projector Window wiring ───────────────────────────────────────────────

    def set_projector_window(self, win):
        """
        Called by dashboard whenever the projector window opens or closes.
        Pass None when the projector is closed.
        """
        self._projector_window = win
        self._refresh_status_ui()

        if win is not None:
            # Update calibration manager projector size
            pw, ph = win.get_canvas_size()
            if pw > 0 and ph > 0:
                self._cal.set_projector_size(pw, ph)

    def showEvent(self, event):
        """Called automatically by Qt whenever the Calibration page becomes visible."""
        super().showEvent(event)
        self._refresh_status_ui()

    # ── UI Construction ───────────────────────────────────────────────────────

    def _build_ui(self):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet("QScrollArea { border: none; background: transparent; }")

        container = QWidget()
        main_layout = QVBoxLayout(container)
        main_layout.setContentsMargins(20, 20, 20, 20)
        main_layout.setSpacing(16)

        # ── Page Header ──
        main_layout.addLayout(self._build_header())

        # ── Split: left preview / right controls ──
        split = QHBoxLayout()
        split.setSpacing(16)

        # Left — camera preview (stretch 3)
        left = self._build_preview_panel()
        split.addWidget(left, 3)

        # Right — controls (stretch 2)
        right = self._build_controls_panel()
        split.addWidget(right, 2)

        main_layout.addLayout(split, 1)

        scroll.setWidget(container)
        outer.addWidget(scroll)

    def _build_header(self) -> QHBoxLayout:
        row = QHBoxLayout()
        icon = QLabel("🎯")
        icon.setStyleSheet("font-size: 28px;")

        col = QVBoxLayout()
        col.setSpacing(2)
        title = QLabel("CAMERA — PROJECTOR CALIBRATION")
        title.setStyleSheet("font-size: 20px; font-weight: 800; color: #ffffff; letter-spacing: 2px;")
        sub = QLabel("Four-point homography calibration using OpenCV · Mouse-click based · Coordinate mapping")
        sub.setStyleSheet("font-size: 12px; color: #64748b; font-weight: 600;")
        col.addWidget(title)
        col.addWidget(sub)

        row.addWidget(icon)
        row.addSpacing(10)
        row.addLayout(col)
        row.addStretch()

        self._lbl_state_badge = QLabel("○ NOT CALIBRATED")
        self._lbl_state_badge.setStyleSheet(
            "background: #64748b22; border: 1px solid #64748b; border-radius: 4px; "
            "color: #64748b; font-size: 11px; font-weight: 800; padding: 4px 14px;"
        )
        row.addWidget(self._lbl_state_badge)
        return row

    def _build_preview_panel(self) -> QFrame:
        card = QFrame()
        card.setObjectName("DashboardCard")

        layout = QVBoxLayout(card)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(10)

        # Header
        hdr = QHBoxLayout()
        title = QLabel("CAMERA PREVIEW  —  Click the projected marker in this view")
        title.setObjectName("CardTitle")
        hdr.addWidget(title)
        hdr.addStretch()
        self._lbl_cam_badge = QLabel("● CAMERA DISCONNECTED")
        self._lbl_cam_badge.setStyleSheet(
            "background: #ff174422; border: 1px solid #ff1744; border-radius: 4px; "
            "color: #ff1744; font-size: 10px; font-weight: 800; padding: 3px 10px;"
        )
        hdr.addWidget(self._lbl_cam_badge)
        layout.addLayout(hdr)

        # Preview widget
        self._preview = CalibrationPreviewWidget(self._camera_manager, self)
        if self._hand_tracker is not None:
            self._preview.set_hand_tracker(self._hand_tracker)
        self._preview.camera_point_clicked.connect(self._on_camera_point_clicked)
        self._preview.camera_hover.connect(self._on_camera_hover)
        self._preview.outside_click.connect(self._on_outside_click)
        layout.addWidget(self._preview, 1)

        # Test mapping readout
        self._test_readout = QLabel("")
        self._test_readout.setStyleSheet(
            "font-size: 11px; color: #00e676; font-family: 'Consolas', monospace; "
            "font-weight: 700; padding: 4px 0;"
        )
        self._test_readout.setAlignment(Qt.AlignCenter)
        self._test_readout.hide()
        layout.addWidget(self._test_readout)

        # Click instruction bar
        self._lbl_instruction = QLabel("Click [Start Calibration] to begin.")
        self._lbl_instruction.setStyleSheet(
            "font-size: 12px; color: #94a3b8; font-weight: 600; padding: 4px 0;"
        )
        self._lbl_instruction.setAlignment(Qt.AlignCenter)
        layout.addWidget(self._lbl_instruction)

        # Initialize camera badge based on current camera status
        self._on_cam_status_for_badge(self._camera_manager.status_code, "")

        return card

    def _build_controls_panel(self) -> QFrame:
        card = QFrame()
        card.setObjectName("DashboardCard")

        layout = QVBoxLayout(card)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(14)

        # ── Status section ──
        lbl_status_hdr = QLabel("CALIBRATION STATUS")
        lbl_status_hdr.setObjectName("CardTitle")
        layout.addWidget(lbl_status_hdr)

        grid = QGridLayout()
        grid.setSpacing(8)
        grid.setColumnStretch(1, 1)

        def row(label, row_idx) -> QLabel:
            k = QLabel(label)
            k.setStyleSheet("font-size: 11px; color: #64748b; font-weight: 700;")
            v = QLabel("—")
            v.setStyleSheet("font-size: 12px; color: #ffffff; font-weight: 800; "
                            "font-family: 'Consolas', monospace;")
            grid.addWidget(k, row_idx, 0)
            grid.addWidget(v, row_idx, 1)
            return v

        self._val_state    = row("State:",      0)
        self._val_proj     = row("Projector:",  1)
        self._val_camera   = row("Camera:",     2)
        self._val_progress = row("Progress:",   3)

        layout.addLayout(grid)

        # ── Points section ──
        sep1 = QFrame()
        sep1.setFrameShape(QFrame.HLine)
        sep1.setStyleSheet("color: #1e293b;")
        layout.addWidget(sep1)

        lbl_pts = QLabel("CAPTURED POINTS  (camera-space pixels)")
        lbl_pts.setObjectName("CardTitle")
        layout.addWidget(lbl_pts)

        pts_grid = QGridLayout()
        pts_grid.setSpacing(6)
        pts_grid.setColumnStretch(1, 1)
        pts_grid.setColumnStretch(2, 1)
        pts_grid.setColumnStretch(3, 1)

        # Header row
        for col_idx, text in enumerate(["Point", "Camera (x, y)", "Projector (x, y)", "Error (px)"]):
            lbl = QLabel(text)
            lbl.setStyleSheet("font-size: 10px; color: #64748b; font-weight: 700;")
            pts_grid.addWidget(lbl, 0, col_idx)

        colours = ["#ffd600", "#00d2ff", "#ff9100", "#ab47bc"]
        point_names = ["1  TL", "2  TR", "3  BR", "4  BL"]
        self._pt_cam_labels:  List[QLabel] = []
        self._pt_proj_labels: List[QLabel] = []
        self._pt_err_labels:  List[QLabel] = []

        for i in range(4):
            name_lbl = QLabel(point_names[i])
            name_lbl.setStyleSheet(f"font-size: 11px; color: {colours[i]}; font-weight: 800;")

            cam_lbl = QLabel("—")
            cam_lbl.setStyleSheet("font-size: 11px; color: #94a3b8; font-family: 'Consolas', monospace;")

            proj_lbl = QLabel("—")
            proj_lbl.setStyleSheet("font-size: 11px; color: #94a3b8; font-family: 'Consolas', monospace;")

            err_lbl = QLabel("—")
            err_lbl.setStyleSheet("font-size: 11px; color: #94a3b8; font-family: 'Consolas', monospace;")

            pts_grid.addWidget(name_lbl,  i + 1, 0)
            pts_grid.addWidget(cam_lbl,   i + 1, 1)
            pts_grid.addWidget(proj_lbl,  i + 1, 2)
            pts_grid.addWidget(err_lbl,   i + 1, 3)

            self._pt_cam_labels.append(cam_lbl)
            self._pt_proj_labels.append(proj_lbl)
            self._pt_err_labels.append(err_lbl)

        layout.addLayout(pts_grid)

        # ── Error summary ──
        sep2 = QFrame()
        sep2.setFrameShape(QFrame.HLine)
        sep2.setStyleSheet("color: #1e293b;")
        layout.addWidget(sep2)

        err_row = QHBoxLayout()
        lbl_avg_k = QLabel("Average Error:")
        lbl_avg_k.setStyleSheet("font-size: 12px; color: #64748b; font-weight: 700;")
        self._lbl_avg_err = QLabel("—")
        self._lbl_avg_err.setStyleSheet(
            "font-size: 16px; color: #ffd600; font-weight: 800; font-family: 'Consolas', monospace;"
        )
        err_row.addWidget(lbl_avg_k)
        err_row.addStretch()
        err_row.addWidget(self._lbl_avg_err)
        layout.addLayout(err_row)

        layout.addStretch()

        # ── Buttons ──
        sep3 = QFrame()
        sep3.setFrameShape(QFrame.HLine)
        sep3.setStyleSheet("color: #1e293b;")
        layout.addWidget(sep3)

        lbl_actions = QLabel("ACTIONS")
        lbl_actions.setObjectName("CardTitle")
        layout.addWidget(lbl_actions)

        btn_layout = QVBoxLayout()
        btn_layout.setSpacing(8)

        self._btn_start = QPushButton("▶  Start Calibration")
        self._btn_start.setObjectName("PrimaryButton")
        self._btn_start.setMinimumHeight(36)
        self._btn_start.clicked.connect(self._on_start_clicked)
        btn_layout.addWidget(self._btn_start)

        self._btn_reset = QPushButton("↺  Reset Calibration")
        self._btn_reset.setMinimumHeight(36)
        self._btn_reset.clicked.connect(self._on_reset_clicked)
        btn_layout.addWidget(self._btn_reset)

        self._btn_save = QPushButton("💾  Save Calibration")
        self._btn_save.setObjectName("AccentButton")
        self._btn_save.setMinimumHeight(36)
        self._btn_save.setEnabled(False)
        self._btn_save.clicked.connect(self._on_save_clicked)
        btn_layout.addWidget(self._btn_save)

        self._btn_test = QPushButton("🔎  Test Mouse Mapping")
        self._btn_test.setMinimumHeight(36)
        self._btn_test.setEnabled(False)
        self._btn_test.setCheckable(True)
        self._btn_test.clicked.connect(self._on_test_mapping_clicked)
        btn_layout.addWidget(self._btn_test)

        self._btn_fingertip_test = QPushButton("🎯  Fingertip Mapping Test")
        self._btn_fingertip_test.setMinimumHeight(36)
        self._btn_fingertip_test.setEnabled(False)
        self._btn_fingertip_test.setCheckable(True)
        self._btn_fingertip_test.setStyleSheet("""
            QPushButton:checked {
                background: #00e67628;
                border: 1px solid #00e676;
                color: #00e676;
                font-weight: 800;
            }
        """)
        self._btn_fingertip_test.clicked.connect(self._on_fingertip_test_clicked)
        btn_layout.addWidget(self._btn_fingertip_test)

        layout.addLayout(btn_layout)

        return card

    # ── Projector / Camera Status Helpers ─────────────────────────────────────

    @Slot(str, str)
    def _on_cam_status_for_badge(self, code: str, _msg: str):
        if hasattr(self, '_lbl_cam_badge') and self._lbl_cam_badge is not None:
            if code == "CONNECTED":
                self._lbl_cam_badge.setText("● CAMERA CONNECTED")
                self._lbl_cam_badge.setStyleSheet(
                    "background: #00e67622; border: 1px solid #00e676; border-radius: 4px; "
                    "color: #00e676; font-size: 10px; font-weight: 800; padding: 3px 10px;"
                )
            else:
                self._lbl_cam_badge.setText("● CAMERA DISCONNECTED")
                self._lbl_cam_badge.setStyleSheet(
                    "background: #ff174422; border: 1px solid #ff1744; border-radius: 4px; "
                    "color: #ff1744; font-size: 10px; font-weight: 800; padding: 3px 10px;"
                )
        if hasattr(self, '_val_camera') and self._val_camera is not None:
            self._refresh_status_ui()

    @Slot(int, int)
    def _on_cam_resolution(self, w: int, h: int):
        if w > 0 and h > 0:
            self._cal.set_camera_resolution(w, h)

    def _projector_ok(self) -> bool:
        return self._projector_window is not None

    def _camera_ok(self) -> bool:
        return self._camera_manager.status_code == "CONNECTED" or self._camera_manager.is_connected()

    # ── CalibrationManager Signal Handlers ────────────────────────────────────

    @Slot(str)
    def _on_cal_state_changed(self, state: str):
        self._refresh_status_ui()

    @Slot(int)
    def _on_cal_progress_changed(self, count: int):
        self._val_progress.setText(f"{count} / 4")
        # Update preview mode
        if self._cal.state == CalibrationState.CALIBRATING:
            self._preview.set_capture_mode(count < 4, count)
            self._preview.update_captured_points(self._cal.camera_points)
            if count < 4:
                lbl = POINT_LABELS[count]
                self._lbl_instruction.setText(
                    f"Point {count + 1}/4 — Look at the projector dot  ●  "
                    f"and click its centre in this camera preview."
                )
                # Update projector to highlight next dot
                if self._projector_window:
                    self._projector_window.set_calibration_mode(True, count)
            else:
                self._preview.set_capture_mode(False)
                self._lbl_instruction.setText("Processing calibration…")

        # Update point table
        cam_pts  = self._cal.camera_points
        proj_pts = self._cal.projector_points
        for i in range(4):
            cp = cam_pts[i]
            pp = proj_pts[i]
            self._pt_cam_labels[i].setText(
                f"({cp[0]:.0f}, {cp[1]:.0f})" if cp else "—"
            )
            self._pt_proj_labels[i].setText(
                f"({pp[0]:.0f}, {pp[1]:.0f})" if pp else "—"
            )

    @Slot(object)
    def _on_calibrated(self, H):
        """Called after successful homography computation."""
        errors = self._cal.per_point_errors
        avg    = self._cal.avg_error

        for i, err in enumerate(errors):
            self._pt_err_labels[i].setText(f"{err:.2f}")
            color = "#00e676" if err < 5.0 else ("#ffd600" if err < 15.0 else "#ff1744")
            self._pt_err_labels[i].setStyleSheet(
                f"font-size: 11px; color: {color}; font-family: 'Consolas', monospace; font-weight: 800;"
            )

        self._lbl_avg_err.setText(f"{avg:.2f} px")
        avg_col = "#00e676" if avg < 5.0 else ("#ffd600" if avg < 15.0 else "#ff1744")
        self._lbl_avg_err.setStyleSheet(
            f"font-size: 16px; color: {avg_col}; font-weight: 800; font-family: 'Consolas', monospace;"
        )

        self._lbl_instruction.setText(
            f"✓ CALIBRATION COMPLETE  —  Average error: {avg:.2f} px\n"
            "Save the calibration or run Test Mapping to validate."
        )
        self._preview.set_capture_mode(False)

        # Exit calibration mode on projector (return to normal display)
        if self._projector_window:
            self._projector_window.set_calibration_mode(False)

    @Slot(str)
    def _on_cal_error(self, msg: str):
        QMessageBox.warning(self, "Calibration Error", msg)
        self._lbl_instruction.setText(f"⚠  {msg}")
        # Reset back to start if in calibrating state
        if self._cal.state == CalibrationState.CALIBRATING:
            self._preview.set_capture_mode(False)
            if self._projector_window:
                self._projector_window.set_calibration_mode(False)

    # ── Preview Click Handler ─────────────────────────────────────────────────

    @Slot(float, float)
    def _on_camera_point_clicked(self, cam_x: float, cam_y: float):
        """
        The user clicked inside the camera preview.
        Record the camera-space coordinate for the current calibration point.
        """
        if self._cal.state != CalibrationState.CALIBRATING:
            return

        idx   = self._cal.current_point_idx
        label = POINT_LABELS[idx] if idx < 4 else "?"
        self.log_requested.emit(
            f"Calibration click: point {idx+1} ({label}) camera=({cam_x:.0f}, {cam_y:.0f})",
            "ACTION"
        )
        self._cal.add_camera_point(cam_x, cam_y)

    @Slot()
    def _on_outside_click(self):
        self._lbl_instruction.setText(
            "⚠  Click inside the camera image — the coloured dot shown in the camera view."
        )

    # ── Test Mapping Hover ────────────────────────────────────────────────────

    @Slot(float, float)
    def _on_camera_hover(self, cam_x: float, cam_y: float):
        """
        Mouse is moving over camera preview in test mode.
        Map to projector coords and update the projector marker.
        """
        if not self._btn_test.isChecked():
            return
        if not self._cal.is_calibrated:
            return

        proj_x, proj_y = self._cal.camera_to_projector(cam_x, cam_y)
        if proj_x is None:
            return

        # Update projector marker
        if self._projector_window:
            self._projector_window.set_test_marker(proj_x, proj_y)

        # Update readout
        self._test_readout.setText(
            f"Camera:  ({cam_x:.1f},  {cam_y:.1f})   →   "
            f"Projector:  ({proj_x:.1f},  {proj_y:.1f})"
        )

    # ── Button Handlers ───────────────────────────────────────────────────────

    def _on_start_clicked(self):
        # Require projector
        if not self._projector_ok():
            reply = QMessageBox.question(
                self,
                "Projector Required",
                "The projector window is not open.\n\n"
                "Go to the Display page and launch the projector first, "
                "then return here to calibrate.\n\n"
                "Do you want to continue anyway (single-monitor test)?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if reply == QMessageBox.No:
                return

        # Require camera
        if not self._camera_ok():
            QMessageBox.warning(
                self,
                "Camera Required",
                "The camera is not connected.\n\n"
                "Connect the RTSP camera first, then start calibration."
            )
            return

        # Exit any previous test mode
        self._exit_test_mode()

        # Sync projector size
        if self._projector_window:
            pw, ph = self._projector_window.get_canvas_size()
            if pw > 0 and ph > 0:
                self._cal.set_projector_size(pw, ph)

        ok = self._cal.start_calibration()
        if not ok:
            return

        # Show calibration pattern on projector
        if self._projector_window:
            self._projector_window.set_calibration_mode(True, 0)

        # Update preview
        self._preview.reset_points()
        self._preview.set_capture_mode(True, 0)
        self._lbl_instruction.setText(
            "Point 1/4  —  Look at the projector: find the YELLOW dot.\n"
            "Click the centre of that dot in the camera preview here."
        )

    def _on_reset_clicked(self):
        reply = QMessageBox.question(
            self,
            "Reset Calibration",
            "Reset the calibration?\n\nThis will clear the current homography.",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return

        self._exit_test_mode()
        self._cal.reset()
        self._cal.delete_saved()

        # Clear UI
        self._preview.reset_points()
        self._lbl_instruction.setText("Calibration reset. Click [Start Calibration] to begin.")
        for i in range(4):
            self._pt_cam_labels[i].setText("—")
            self._pt_proj_labels[i].setText("—")
            self._pt_err_labels[i].setText("—")
            self._pt_err_labels[i].setStyleSheet(
                "font-size: 11px; color: #94a3b8; font-family: 'Consolas', monospace;"
            )
        self._lbl_avg_err.setText("—")

        if self._projector_window:
            self._projector_window.set_calibration_mode(False)

    def _on_save_clicked(self):
        ok = self._cal.save()
        if ok:
            QMessageBox.information(
                self,
                "Calibration Saved",
                "Calibration saved to  config/calibration.json\n\n"
                f"Average error: {self._cal.avg_error:.2f} px"
            )
        else:
            QMessageBox.warning(
                self,
                "Save Failed",
                "Could not save calibration.\nCheck log for details."
            )

    def _on_test_mapping_clicked(self, checked: bool):
        if checked:
            if not self._cal.is_calibrated:
                self._btn_test.setChecked(False)
                QMessageBox.information(
                    self,
                    "Not Calibrated",
                    "Run a successful calibration first, then use Test Mapping."
                )
                return
            self._enter_test_mode()
        else:
            self._exit_test_mode()

    def _enter_test_mode(self):
        self._preview.set_test_mode(True)
        self._test_readout.show()
        self._test_readout.setText("Move the mouse over the camera preview...")
        self._lbl_instruction.setText(
            "TEST MAPPING MODE  —  Move mouse over camera preview.\n"
            "The green crosshair shows the corresponding projector position."
        )
        self._btn_test.setText("⏹  Exit Test Mapping")

    def _exit_test_mode(self):
        self._preview.set_test_mode(False)
        self._test_readout.hide()
        self._btn_test.setChecked(False)
        self._btn_test.setText("🔎  Test Mouse Mapping")
        if self._projector_window:
            self._projector_window.clear_test_marker()

    def _on_fingertip_test_clicked(self):
        checked = self._btn_fingertip_test.isChecked()
        if checked and not self._cal.is_calibrated:
            self._btn_fingertip_test.setChecked(False)
            QMessageBox.information(
                self,
                "Not Calibrated",
                "Run a successful calibration first, then use Fingertip Mapping Test."
            )
            return
        self._btn_fingertip_test.setText("⏹  Stop Fingertip Test" if checked else "🎯  Fingertip Mapping Test")
        self.fingertip_test_toggled.emit(checked)

    def set_fingertip_test_state(self, enabled: bool):
        self._btn_fingertip_test.blockSignals(True)
        self._btn_fingertip_test.setChecked(enabled)
        self._btn_fingertip_test.setText("⏹  Stop Fingertip Test" if enabled else "🎯  Fingertip Mapping Test")
        self._btn_fingertip_test.blockSignals(False)

    # ── UI Refresh ────────────────────────────────────────────────────────────

    def _refresh_status_ui(self):
        """Sync all status labels and button enable states to current reality."""
        state = self._cal.state
        proj_ok = self._projector_ok()
        cam_ok  = self._camera_ok()

        # State badge
        if state == CalibrationState.CALIBRATED:
            self._lbl_state_badge.setText("● CALIBRATED")
            self._lbl_state_badge.setStyleSheet(
                "background: #00e67622; border: 1px solid #00e676; border-radius: 4px; "
                "color: #00e676; font-size: 11px; font-weight: 800; padding: 4px 14px;"
            )
        elif state == CalibrationState.CALIBRATING:
            self._lbl_state_badge.setText("⏳ CALIBRATING")
            self._lbl_state_badge.setStyleSheet(
                "background: #ffd60022; border: 1px solid #ffd600; border-radius: 4px; "
                "color: #ffd600; font-size: 11px; font-weight: 800; padding: 4px 14px;"
            )
        else:
            self._lbl_state_badge.setText("○ NOT CALIBRATED")
            self._lbl_state_badge.setStyleSheet(
                "background: #64748b22; border: 1px solid #64748b; border-radius: 4px; "
                "color: #64748b; font-size: 11px; font-weight: 800; padding: 4px 14px;"
            )

        # Status grid values
        self._val_state.setText({
            CalibrationState.NOT_CALIBRATED: "Not Calibrated",
            CalibrationState.CALIBRATING:    "Calibrating…",
            CalibrationState.CALIBRATED:     "Calibrated ✓",
        }.get(state, state))

        self._val_proj.setText("CONNECTED" if proj_ok else "NOT AVAILABLE")
        self._val_proj.setStyleSheet(
            f"font-size: 12px; color: {'#00e676' if proj_ok else '#ff9100'}; "
            "font-weight: 800; font-family: 'Consolas', monospace;"
        )

        self._val_camera.setText("CONNECTED" if cam_ok else "DISCONNECTED")
        self._val_camera.setStyleSheet(
            f"font-size: 12px; color: {'#00e676' if cam_ok else '#ff1744'}; "
            "font-weight: 800; font-family: 'Consolas', monospace;"
        )

        # Progress
        if state == CalibrationState.CALIBRATED:
            self._val_progress.setText("4 / 4  ✓")
        elif state == CalibrationState.CALIBRATING:
            self._val_progress.setText(f"{self._cal.captured_count} / 4")
        else:
            self._val_progress.setText("0 / 4")

        # Load saved calibration data into table (startup or after load)
        if state == CalibrationState.CALIBRATED:
            cam_pts  = self._cal.camera_points
            proj_pts = self._cal.projector_points
            errors   = self._cal.per_point_errors
            for i in range(4):
                cp = cam_pts[i]
                pp = proj_pts[i]
                self._pt_cam_labels[i].setText(
                    f"({cp[0]:.0f}, {cp[1]:.0f})" if cp else "—"
                )
                self._pt_proj_labels[i].setText(
                    f"({pp[0]:.0f}, {pp[1]:.0f})" if pp else "—"
                )
                if i < len(errors):
                    err = errors[i]
                    color = "#00e676" if err < 5.0 else ("#ffd600" if err < 15.0 else "#ff1744")
                    self._pt_err_labels[i].setText(f"{err:.2f}")
                    self._pt_err_labels[i].setStyleSheet(
                        f"font-size: 11px; color: {color}; font-family: 'Consolas', monospace; font-weight: 800;"
                    )

            avg = self._cal.avg_error
            self._lbl_avg_err.setText(f"{avg:.2f} px")
            avg_col = "#00e676" if avg < 5.0 else ("#ffd600" if avg < 15.0 else "#ff1744")
            self._lbl_avg_err.setStyleSheet(
                f"font-size: 16px; color: {avg_col}; font-weight: 800; font-family: 'Consolas', monospace;"
            )

            if self._lbl_instruction.text() == "Click [Start Calibration] to begin." or \
               self._lbl_instruction.text() == "":
                self._lbl_instruction.setText(
                    "Calibration loaded from file. "
                    "Use [Test Mapping] to validate, or [Start Calibration] to recalibrate."
                )

        # Button enable states
        calibrated = (state == CalibrationState.CALIBRATED)
        self._btn_save.setEnabled(calibrated)
        self._btn_test.setEnabled(calibrated)
        self._btn_fingertip_test.setEnabled(calibrated)

        if state == CalibrationState.CALIBRATING:
            self._btn_start.setEnabled(False)
            self._btn_start.setText("⏳  Calibrating…")
        else:
            self._btn_start.setEnabled(True)
            self._btn_start.setText("▶  Start Calibration" if not calibrated else "↺  Recalibrate")
