# camera_page.py
"""
Camera Management and Live RTSP Preview Page for Interactive Tabletop Dashboard.
Provides RTSP URL configuration, credential masking, connect/disconnect/reconnect controls,
live video feed rendering with aspect ratio preservation, connection diagnostics,
and real-time MediaPipe hand landmark overlay with index fingertip tracking.
"""

from typing import Optional, List, Tuple
import cv2
import numpy as np

from PySide6.QtCore import Qt, Signal, Slot, QPoint, QRectF, QPointF, QSize
from PySide6.QtGui import QPainter, QColor, QPen, QBrush, QFont, QImage, QPixmap
from PySide6.QtWidgets import (
    QFrame, QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QLineEdit, QScrollArea, QMessageBox, QGridLayout, QSizePolicy
)

from camera import CameraManager, mask_rtsp_url
from hand_tracker import HandTracker, HandTrackingResult, HAND_CONNECTIONS


# ── Live RTSP Camera Feed Widget ─────────────────────────────────────────────

class CameraPreviewWidget(QWidget):
    """
    High-performance QWidget for rendering live RTSP camera frames.
    Preserves 16:9 aspect ratio (letterboxing/pillarboxing) and renders futuristic
    overlay indicators (Connection status, Resolution, FPS).
    Also draws MediaPipe hand landmark overlay when a HandTracker is attached.
    """

    def __init__(self, camera_manager: CameraManager, parent=None):
        super().__init__(parent)
        self.camera_manager = camera_manager
        self.setMinimumSize(640, 360)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._pixmap: Optional[QPixmap] = None
        self._status_code = camera_manager.status_code
        self._status_message = camera_manager.status_message
        self._fps = camera_manager.get_fps()
        self._resolution = camera_manager.get_resolution()

        # Hand tracking overlay data (set via set_hand_tracker)
        self._hand_result: Optional[HandTrackingResult] = None
        self._ref_cam_norm: Optional[Tuple[float, float]] = None

        # Connect to CameraManager signals
        self.camera_manager.frame_received.connect(self._on_frame_received)
        self.camera_manager.status_changed.connect(self._on_status_changed)
        self.camera_manager.fps_updated.connect(self._on_fps_updated)
        self.camera_manager.resolution_updated.connect(self._on_resolution_updated)

    def sizeHint(self) -> QSize:
        return QSize(960, 540)

    def hasHeightForWidth(self) -> bool:
        return True

    def heightForWidth(self, width: int) -> int:
        return int(width * 9 / 16)

    def set_mapped_projector_reference(self, norm_x: Optional[float], norm_y: Optional[float]):
        """Sets the inverse-mapped projector coordinate to render Marker B reference diamond."""
        if norm_x is not None and norm_y is not None:
            self._ref_cam_norm = (norm_x, norm_y)
        else:
            self._ref_cam_norm = None
        self.update()

    def set_hand_tracker(self, tracker: HandTracker):
        """Attach a HandTracker so the preview draws the hand overlay."""
        tracker.hand_result_updated.connect(self._on_hand_result)

    @Slot(object)
    def _on_hand_result(self, result: HandTrackingResult):
        self._hand_result = result
        self.update()

    @Slot(np.ndarray)
    def _on_frame_received(self, frame: np.ndarray):
        try:
            # OpenCV BGR -> RGB QImage
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb_frame.shape
            bytes_per_line = ch * w
            q_img = QImage(rgb_frame.data, w, h, bytes_per_line, QImage.Format_RGB888)
            self._pixmap = QPixmap.fromImage(q_img)
            self.update()
        except Exception:
            pass

    @Slot(str, str)
    def _on_status_changed(self, code: str, msg: str):
        self._status_code = code
        self._status_message = msg
        if code != "CONNECTED":
            self._pixmap = None
        self.update()

    @Slot(float)
    def _on_fps_updated(self, fps: float):
        self._fps = fps
        self.update()

    @Slot(int, int)
    def _on_resolution_updated(self, w: int, h: int):
        self._resolution = (w, h)
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setRenderHint(QPainter.SmoothPixmapTransform)

        w = self.width()
        h = self.height()

        # ── 1. Background Fill ──
        painter.fillRect(0, 0, w, h, QColor("#080a12"))

        # ── 2. Live Video Frame (if available) ──
        if self._status_code == "CONNECTED" and self._pixmap is not None and not self._pixmap.isNull():
            pix_w = self._pixmap.width()
            pix_h = self._pixmap.height()

            # Preserve aspect ratio (letterbox / pillarbox)
            scale = min(w / pix_w, h / pix_h)
            target_w = int(pix_w * scale)
            target_h = int(pix_h * scale)
            target_x = int((w - target_w) / 2)
            target_y = int((h - target_h) / 2)

            painter.drawPixmap(target_x, target_y, target_w, target_h, self._pixmap)

            # ── Hand landmark overlay ──────────────────────────────────────
            self._draw_hand_overlay(painter, target_x, target_y, target_w, target_h)

            # Border glow for active stream
            painter.setPen(QPen(QColor("#00d2ff"), 2))
            painter.setBrush(Qt.NoBrush)
            painter.drawRect(target_x, target_y, target_w, target_h)

            # Live HUD overlay at bottom left of frame
            hud_rect = QRectF(target_x + 12, target_y + target_h - 40, 260, 28)
            painter.fillRect(hud_rect, QColor(13, 16, 26, 200))
            painter.setPen(QPen(QColor("#00d2ff"), 1))
            painter.drawRoundedRect(hud_rect, 4, 4)

            # Green recording/streaming dot
            painter.setBrush(QBrush(QColor("#00e676")))
            painter.setPen(Qt.NoPen)
            painter.drawEllipse(QPoint(int(hud_rect.x() + 14), int(hud_rect.y() + 14)), 4, 4)

            painter.setPen(QColor("#ffffff"))
            painter.setFont(QFont("Segoe UI", 9, QFont.Bold))
            res_str = f"{self._resolution[0]}×{self._resolution[1]}" if self._resolution[0] > 0 else "1080p"
            fps_str = f"{self._fps} FPS" if self._fps > 0 else "-- FPS"
            painter.drawText(
                QRectF(hud_rect.x() + 26, hud_rect.y(), hud_rect.width() - 30, hud_rect.height()),
                Qt.AlignVCenter,
                f"RTSP LIVE  •  {res_str}  •  {fps_str}"
            )
            return

        # ── 3. Disconnected / Placeholder State ──
        # Subtle grid background
        grid_pen = QPen(QColor("#131929"), 1, Qt.DashLine)
        painter.setPen(grid_pen)
        grid_size = 40
        for x in range(0, w, grid_size):
            painter.drawLine(x, 0, x, h)
        for y in range(0, h, grid_size):
            painter.drawLine(0, y, w, y)

        # Outer border
        painter.setPen(QPen(QColor("#1e293b"), 1))
        painter.drawRoundedRect(4, 4, w - 8, h - 8, 8, 8)

        # Center Status Icon & Text
        center_y = int(h / 2)

        if self._status_code == "CONNECTING":
            icon_char = "⏳"
            status_text = "CONNECTING TO RTSP STREAM..."
            subtext = "Negotiating RTSP network connection..."
            status_color = QColor("#ffd600")
        elif self._status_code == "RECONNECTING":
            icon_char = "🔄"
            status_text = "CAMERA RECONNECTING"
            subtext = "RTSP stream interrupted — attempting automatic reconnect..."
            status_color = QColor("#ff9100")
        elif self._status_code == "NO_FRAME":
            icon_char = "⚠️"
            status_text = "RTSP CONNECTED — NO FRAMES"
            subtext = "Stream initialized but no video packets received."
            status_color = QColor("#ffb300")
        elif self._status_code == "NO_URL":
            icon_char = "📷"
            status_text = "NO RTSP STREAM CONFIGURED"
            subtext = "Configure an RTSP camera URL to start the camera."
            status_color = QColor("#64748b")
        else:
            icon_char = "📷"
            status_text = "RTSP STREAM DISCONNECTED"
            subtext = "Click 'Connect' to start live video stream."
            status_color = QColor("#ff1744")

        # Icon
        painter.setPen(QColor("#6c5ce7"))
        painter.setFont(QFont("Segoe UI Emoji", 26))
        painter.drawText(QRectF(0, center_y - 65, w, 40), Qt.AlignCenter, icon_char)

        # Title
        painter.setPen(status_color)
        painter.setFont(QFont("Segoe UI", 12, QFont.Bold))
        painter.drawText(QRectF(0, center_y - 20, w, 24), Qt.AlignCenter, status_text)

        # Subtitle
        painter.setPen(QColor("#94a3b8"))
        painter.setFont(QFont("Segoe UI", 10))
        painter.drawText(QRectF(0, center_y + 8, w, 22), Qt.AlignCenter, subtext)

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

        # ── 1. Draw Hand Skeleton ──────────────────────────────────────────
        is_active = getattr(result, 'index_pointer_active', False)
        skeleton_alpha = 180 if is_active else 100
        painter.setPen(QPen(QColor(0, 210, 255, skeleton_alpha), 1))
        painter.setBrush(Qt.NoBrush)
        lms = result.landmarks_norm
        for conn in HAND_CONNECTIONS:
            start_idx = conn.start
            end_idx = conn.end
            if start_idx < len(lms) and end_idx < len(lms):
                p1 = to_widget(lms[start_idx][0], lms[start_idx][1])
                p2 = to_widget(lms[end_idx][0], lms[end_idx][1])
                painter.drawLine(p1, p2)

        # ── 2. Draw all other landmarks as subtle dots ─────────────────────
        other_dot_color = QColor(0, 210, 255, 120 if is_active else 80)
        painter.setBrush(QBrush(other_dot_color))
        painter.setPen(QPen(QColor("#0d101a"), 1))
        INDEX_TIP_IDX = 8
        for i, (nx, ny) in enumerate(lms):
            if i == INDEX_TIP_IDX:
                continue  # drawn separately as prominent pointer
            p = to_widget(nx, ny)
            painter.drawEllipse(p, 3, 3)

        # ── 3. Draw Index Fingertip Pointer ────────────────────────────────
        tip_nx = result.index_tip_x_norm
        tip_ny = result.index_tip_y_norm
        tip_p = to_widget(tip_nx, tip_ny)
        t_x, t_y = tip_p.x(), tip_p.y()

        if is_active:
            # Active Index Pointer: Bright Green / Cyan Glow Target Reticle
            painter.setPen(QPen(QColor(0, 230, 118, 160), 2))
            painter.setBrush(Qt.NoBrush)
            painter.drawEllipse(tip_p, 16, 16)
            painter.drawLine(t_x - 20, t_y, t_x - 6, t_y)
            painter.drawLine(t_x + 6, t_y, t_x + 20, t_y)
            painter.drawLine(t_x, t_y - 20, t_x, t_y - 6)
            painter.drawLine(t_x, t_y + 6, t_x, t_y + 20)

            # Filled inner pointer dot
            painter.setBrush(QBrush(QColor("#00e676")))
            painter.setPen(QPen(QColor("#ffffff"), 1))
            painter.drawEllipse(tip_p, 6, 6)

            # Label above the fingertip
            label_x = tip_p.x() - 50
            label_y = tip_p.y() - 24
            painter.setPen(QColor("#00e676"))
            painter.setFont(QFont("Segoe UI", 8, QFont.Bold))
            painter.drawText(QRectF(label_x, label_y, 100, 16), Qt.AlignCenter, f"INDEX POINTER")
        else:
            # Inactive Index Pointer: Subdued Yellow / Amber Ring
            painter.setPen(QPen(QColor(255, 214, 0, 120), 1, Qt.DashLine))
            painter.setBrush(Qt.NoBrush)
            painter.drawEllipse(tip_p, 10, 10)

            painter.setBrush(QBrush(QColor("#ffd600")))
            painter.setPen(QPen(QColor("#0d101a"), 1))
            painter.drawEllipse(tip_p, 4, 4)

            label_x = tip_p.x() - 50
            label_y = tip_p.y() - 20
            painter.setPen(QColor("#ffd600"))
            painter.setFont(QFont("Segoe UI", 7, QFont.Bold))
            painter.drawText(QRectF(label_x, label_y, 100, 14), Qt.AlignCenter, "INDEX INACTIVE")

        # ── 4. Draw Rejected Outlier or Candidate Marker if present ────────
        is_outlier = getattr(result, 'is_outlier', False)
        is_candidate = getattr(result, 'is_candidate', False)
        raw_nx = getattr(result, 'raw_tip_x_norm', 0.0)
        raw_ny = getattr(result, 'raw_tip_y_norm', 0.0)

        if is_outlier and raw_nx > 0 and raw_ny > 0:
            raw_p = to_widget(raw_nx, raw_ny)
            rx, ry = raw_p.x(), raw_p.y()
            if is_candidate:
                # Candidate: Dashed amber ring
                painter.setPen(QPen(QColor("#f59e0b"), 1, Qt.DashLine))
                painter.setBrush(Qt.NoBrush)
                painter.drawEllipse(raw_p, 14, 14)
                painter.setPen(QColor("#f59e0b"))
                painter.setFont(QFont("Segoe UI", 7, QFont.Bold))
                cand_cnt = getattr(result, 'candidate_count', 1)
                painter.drawText(QRectF(rx - 55, ry - 20, 110, 14), Qt.AlignCenter, f"CANDIDATE ({cand_cnt}/2)")
            else:
                # Rejected Outlier: Red X and warning badge
                painter.setPen(QPen(QColor("#ef4444"), 2))
                painter.setBrush(Qt.NoBrush)
                painter.drawEllipse(raw_p, 12, 12)
                painter.drawLine(rx - 8, ry - 8, rx + 8, ry + 8)
                painter.drawLine(rx - 8, ry + 8, rx + 8, ry - 8)
                painter.setPen(QColor("#ef4444"))
                painter.setFont(QFont("Segoe UI", 7, QFont.Bold))
                painter.drawText(QRectF(rx - 55, ry - 22, 110, 14), Qt.AlignCenter, "REJECTED OUTLIER")

        # ── 5. Draw Marker B: Mapped Projector Reference (Green Diamond) ──
        if hasattr(self, '_ref_cam_norm') and self._ref_cam_norm is not None and is_active:
            rx_norm, ry_norm = self._ref_cam_norm
            ref_p = to_widget(rx_norm, ry_norm)
            rf_x, rf_y = ref_p.x(), ref_p.y()

            # Green Diamond indicator
            painter.setPen(QPen(QColor("#00e676"), 2))
            painter.setBrush(Qt.NoBrush)
            diamond = [
                QPointF(rf_x, rf_y - 9),
                QPointF(rf_x + 9, rf_y),
                QPointF(rf_x, rf_y + 9),
                QPointF(rf_x - 9, rf_y),
            ]
            painter.drawPolygon(diamond)
            painter.drawLine(rf_x - 14, rf_y, rf_x + 14, rf_y)
            painter.drawLine(rf_x, rf_y - 14, rf_x, rf_y + 14)

            # Reference badge below
            painter.setPen(QColor("#00e676"))
            painter.setFont(QFont("Segoe UI", 7, QFont.Bold))
            painter.drawText(QRectF(rf_x - 45, rf_y + 12, 90, 14), Qt.AlignCenter, "PROJ REF")


# ── Full Camera Management Page ──────────────────────────────────────────────

class CameraPage(QFrame):
    """
    Dedicated Camera Management view for Interactive Tabletop Dashboard.
    Provides complete RTSP stream controls, URL configuration, password masking,
    live stream preview, and diagnostic telemetry.
    """

    log_requested = Signal(str, str)
    fingertip_test_toggled = Signal(bool)

    def __init__(self, camera_manager: CameraManager, hand_tracker: Optional[HandTracker] = None, parent=None):
        super().__init__(parent)
        self.camera_manager = camera_manager
        self._hand_tracker = hand_tracker
        self.camera_manager.status_changed.connect(self._on_camera_status_changed)
        self.camera_manager.fps_updated.connect(self._on_fps_updated)
        self.camera_manager.resolution_updated.connect(self._on_resolution_updated)
        self.camera_manager.log_requested.connect(self.log_requested.emit)

        self._build_ui()
        self._update_all_telemetry()

        # Connect hand tracker if provided
        if self._hand_tracker is not None:
            self._hand_tracker.hand_result_updated.connect(self._on_hand_result_updated)

    def _build_ui(self):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet("QScrollArea { border: none; background: transparent; }")

        container = QWidget()
        self._content_layout = QVBoxLayout(container)
        self._content_layout.setContentsMargins(20, 20, 20, 20)
        self._content_layout.setSpacing(14)

        # ── 1. Page Header ──
        header_layout = QHBoxLayout()
        icon = QLabel("📷")
        icon.setStyleSheet("font-size: 26px;")

        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        t = QLabel("CAMERA MANAGEMENT")
        t.setStyleSheet("font-size: 18px; font-weight: 800; color: #ffffff; letter-spacing: 2px;")
        sub = QLabel("RTSP IP network camera configuration, live stream monitoring, and connection telemetry")
        sub.setStyleSheet("font-size: 11px; color: #64748b; font-weight: 600;")
        title_col.addWidget(t)
        title_col.addWidget(sub)

        header_layout.addWidget(icon)
        header_layout.addSpacing(10)
        header_layout.addLayout(title_col)
        header_layout.addStretch()

        self._status_badge = QLabel("● DISCONNECTED")
        self._status_badge.setObjectName("BadgeDisabled")
        self._status_badge.setStyleSheet(
            "background: #ff174422; border: 1px solid #ff1744; border-radius: 4px; "
            "color: #ff1744; font-size: 11px; font-weight: 800; padding: 4px 12px;"
        )
        header_layout.addWidget(self._status_badge)

        self._content_layout.addLayout(header_layout)

        # ── 2. Top Controls & Configuration Card (Compact Header Bar) ──
        config_card = self._build_config_card()
        self._content_layout.addWidget(config_card)

        # ── 3. Hero 16:9 Live RTSP Camera Preview Card (Main Viewport) ──
        preview_card = self._build_preview_card()
        self._content_layout.addWidget(preview_card, 1)

        # ── 4. Bottom Row: Side-by-Side Hand Tracking + Connection Diagnostics ──
        bottom_row = QHBoxLayout()
        bottom_row.setSpacing(14)

        hand_card = self._build_hand_tracking_card()
        bottom_row.addWidget(hand_card, 1)

        test_card = self._build_test_card()
        bottom_row.addWidget(test_card, 1)

        self._content_layout.addLayout(bottom_row)

        scroll.setWidget(container)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)

    def _build_config_card(self) -> QFrame:
        card = QFrame()
        card.setObjectName("DashboardCard")

        layout = QVBoxLayout(card)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.setSpacing(8)

        # Header Row: Title & Security notice
        top_row = QHBoxLayout()
        lbl_title = QLabel("RTSP STREAM CONFIGURATION")
        lbl_title.setObjectName("CardTitle")
        top_row.addWidget(lbl_title)
        top_row.addStretch()

        sec_notice = QLabel("🔒 Passwords are masked and never exposed in logs")
        sec_notice.setStyleSheet("font-size: 11px; color: #00d2ff; font-weight: 600;")
        top_row.addWidget(sec_notice)
        layout.addLayout(top_row)

        # Single-Line Controls Row: URL input + Action buttons
        controls_row = QHBoxLayout()
        controls_row.setSpacing(8)

        self.txt_rtsp_url = QLineEdit()
        self.txt_rtsp_url.setPlaceholderText("rtsp://username:password@192.168.1.100:554/stream")
        self.txt_rtsp_url.setText(self.camera_manager.rtsp_url)
        self.txt_rtsp_url.setMinimumHeight(34)
        self.txt_rtsp_url.setStyleSheet("""
            QLineEdit {
                background-color: #0d101a;
                border: 1px solid #28334e;
                border-radius: 6px;
                color: #ffffff;
                font-family: 'Consolas', monospace;
                font-size: 12px;
                padding: 4px 10px;
            }
            QLineEdit:focus {
                border-color: #00d2ff;
            }
        """)
        self.txt_rtsp_url.textChanged.connect(self._on_url_text_changed)
        controls_row.addWidget(self.txt_rtsp_url, 3)

        self.btn_save = QPushButton("💾 Save")
        self.btn_save.setObjectName("AccentButton")
        self.btn_save.setMinimumHeight(34)
        self.btn_save.clicked.connect(self._on_save_clicked)
        controls_row.addWidget(self.btn_save)

        self.btn_connect = QPushButton("▶ Connect")
        self.btn_connect.setObjectName("PrimaryButton")
        self.btn_connect.setMinimumHeight(34)
        self.btn_connect.clicked.connect(self._on_connect_clicked)
        controls_row.addWidget(self.btn_connect)

        self.btn_disconnect = QPushButton("⏹ Disconnect")
        self.btn_disconnect.setObjectName("DangerButton")
        self.btn_disconnect.setMinimumHeight(34)
        self.btn_disconnect.setEnabled(False)
        self.btn_disconnect.clicked.connect(self._on_disconnect_clicked)
        controls_row.addWidget(self.btn_disconnect)

        self.btn_reconnect = QPushButton("🔄 Reconnect")
        self.btn_reconnect.setMinimumHeight(34)
        self.btn_reconnect.clicked.connect(self._on_reconnect_clicked)
        controls_row.addWidget(self.btn_reconnect)

        layout.addLayout(controls_row)

        # Masked URL display label
        self.lbl_masked_url = QLabel(f"Active Stream: {self.camera_manager.masked_url or 'None configured'}")
        self.lbl_masked_url.setStyleSheet("font-size: 11px; color: #64748b; font-family: 'Consolas', monospace;")
        layout.addWidget(self.lbl_masked_url)

        return card

    def _build_preview_card(self) -> QFrame:
        card = QFrame()
        card.setObjectName("DashboardCard")
        card.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        layout = QVBoxLayout(card)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)

        # Header with Telemetry Badges
        header = QHBoxLayout()
        lbl_preview_title = QLabel("LIVE RTSP CAMERA  •  CAMERA VIEW (16:9)")
        lbl_preview_title.setObjectName("CardTitle")
        header.addWidget(lbl_preview_title)
        header.addStretch()

        self.lbl_telemetry_res = QLabel("Resolution: --")
        self.lbl_telemetry_res.setStyleSheet(
            "background: #171c2d; border: 1px solid #28334e; border-radius: 4px; "
            "color: #00d2ff; font-size: 11px; font-weight: 700; padding: 3px 10px;"
        )

        self.lbl_telemetry_fps = QLabel("FPS: --")
        self.lbl_telemetry_fps.setStyleSheet(
            "background: #171c2d; border: 1px solid #28334e; border-radius: 4px; "
            "color: #00e676; font-size: 11px; font-weight: 700; padding: 3px 10px;"
        )

        header.addWidget(self.lbl_telemetry_res)
        header.addSpacing(8)
        header.addWidget(self.lbl_telemetry_fps)
        layout.addLayout(header)

        # Live Preview Canvas Widget
        self.preview_widget = CameraPreviewWidget(self.camera_manager, self)
        # Attach hand tracker overlay if available
        if self._hand_tracker is not None:
            self.preview_widget.set_hand_tracker(self._hand_tracker)
        layout.addWidget(self.preview_widget, 1)

        return card

    def _build_hand_tracking_card(self) -> QFrame:
        """Builds the Hand Tracking status card below the camera preview."""
        card = QFrame()
        card.setObjectName("DashboardCard")

        layout = QVBoxLayout(card)
        layout.setContentsMargins(18, 14, 18, 14)
        layout.setSpacing(10)

        # Card header row
        header_row = QHBoxLayout()
        lbl_title = QLabel("HAND TRACKING")
        lbl_title.setObjectName("CardTitle")
        header_row.addWidget(lbl_title)
        header_row.addStretch()

        self.lbl_hand_status_badge = QLabel("○ HAND NOT DETECTED")
        self.lbl_hand_status_badge.setStyleSheet(
            "background: #64748b22; border: 1px solid #64748b; border-radius: 4px; "
            "color: #64748b; font-size: 11px; font-weight: 800; padding: 4px 12px;"
        )
        header_row.addWidget(self.lbl_hand_status_badge)
        layout.addLayout(header_row)

        # Hand tracking label note
        note = QLabel("MediaPipe HandLandmarker — Camera-space coordinates only (no projector mapping)")
        note.setStyleSheet("font-size: 11px; color: #475569; font-weight: 600;")
        layout.addWidget(note)

        # Coordinate display row
        coord_row = QHBoxLayout()
        coord_row.setSpacing(20)

        # 1. Index fingertip camera-space coordinates
        tip_col = QVBoxLayout()
        tip_col.setSpacing(4)
        tip_header = QLabel("INDEX TIP (CAMERA)")
        tip_header.setStyleSheet("font-size: 10px; color: #ff00dc; font-weight: 800; letter-spacing: 1px;")
        tip_col.addWidget(tip_header)

        tip_coords_row = QHBoxLayout()
        tip_coords_row.setSpacing(14)

        x_col = QVBoxLayout()
        x_col.setSpacing(1)
        x_lbl = QLabel("X")
        x_lbl.setStyleSheet("font-size: 10px; color: #64748b; font-weight: 700;")
        self.lbl_tip_x = QLabel("--")
        self.lbl_tip_x.setStyleSheet(
            "font-size: 18px; color: #ff00dc; font-weight: 800; font-family: 'Consolas', monospace;"
        )
        x_col.addWidget(x_lbl)
        x_col.addWidget(self.lbl_tip_x)

        y_col = QVBoxLayout()
        y_col.setSpacing(1)
        y_lbl = QLabel("Y")
        y_lbl.setStyleSheet("font-size: 10px; color: #64748b; font-weight: 700;")
        self.lbl_tip_y = QLabel("--")
        self.lbl_tip_y.setStyleSheet(
            "font-size: 18px; color: #ff00dc; font-weight: 800; font-family: 'Consolas', monospace;"
        )
        y_col.addWidget(y_lbl)
        y_col.addWidget(self.lbl_tip_y)

        tip_coords_row.addLayout(x_col)
        tip_coords_row.addLayout(y_col)
        tip_col.addLayout(tip_coords_row)
        coord_row.addLayout(tip_col)

        # 2. Projector-space mapped coordinates (Task 8)
        proj_col = QVBoxLayout()
        proj_col.setSpacing(4)
        proj_header = QLabel("MAPPED PROJECTOR")
        proj_header.setStyleSheet("font-size: 10px; color: #00d2ff; font-weight: 800; letter-spacing: 1px;")
        proj_col.addWidget(proj_header)

        proj_coords_row = QHBoxLayout()
        proj_coords_row.setSpacing(14)

        px_col = QVBoxLayout()
        px_col.setSpacing(1)
        px_lbl = QLabel("X")
        px_lbl.setStyleSheet("font-size: 10px; color: #64748b; font-weight: 700;")
        self.lbl_proj_x = QLabel("--")
        self.lbl_proj_x.setStyleSheet(
            "font-size: 18px; color: #00d2ff; font-weight: 800; font-family: 'Consolas', monospace;"
        )
        px_col.addWidget(px_lbl)
        px_col.addWidget(self.lbl_proj_x)

        py_col = QVBoxLayout()
        py_col.setSpacing(1)
        py_lbl = QLabel("Y")
        py_lbl.setStyleSheet("font-size: 10px; color: #64748b; font-weight: 700;")
        self.lbl_proj_y = QLabel("--")
        self.lbl_proj_y.setStyleSheet(
            "font-size: 18px; color: #00d2ff; font-weight: 800; font-family: 'Consolas', monospace;"
        )
        py_col.addWidget(py_lbl)
        py_col.addWidget(self.lbl_proj_y)

        proj_coords_row.addLayout(px_col)
        proj_coords_row.addLayout(py_col)
        proj_col.addLayout(proj_coords_row)
        coord_row.addLayout(proj_col)

        # 3. Hand tracking & mapping status info column
        info_col = QVBoxLayout()
        info_col.setSpacing(4)
        info_header = QLabel("STATUS")
        info_header.setStyleSheet("font-size: 10px; color: #64748b; font-weight: 800; letter-spacing: 1px;")
        self.lbl_hand_info = QLabel("Waiting for hand...")
        self.lbl_hand_info.setStyleSheet(
            "font-size: 12px; color: #94a3b8; font-weight: 600; font-family: 'Consolas', monospace;"
        )
        self.lbl_mapping_status = QLabel("● Homography Ready")
        self.lbl_mapping_status.setStyleSheet("font-size: 11px; color: #00e676; font-weight: 700;")
        info_col.addWidget(info_header)
        info_col.addWidget(self.lbl_hand_info)
        info_col.addWidget(self.lbl_mapping_status)
        coord_row.addLayout(info_col)

        # 4. Input Preprocessing Mode Toggle [ ORIGINAL | ENHANCED ]
        mode_box = QVBoxLayout()
        mode_box.setSpacing(4)
        mode_hdr = QLabel("DETECTION IMAGE")
        mode_hdr.setStyleSheet("font-size: 10px; color: #64748b; font-weight: 800; letter-spacing: 1px;")
        mode_btns = QHBoxLayout()
        mode_btns.setSpacing(4)

        self.btn_mode_orig = QPushButton("📷 Original")
        self.btn_mode_orig.setCheckable(True)
        self.btn_mode_orig.setFixedHeight(34)
        self.btn_mode_orig.setStyleSheet("""
            QPushButton {
                background: #1e293b; border: 1px solid #334155; border-radius: 5px;
                color: #94a3b8; font-size: 11px; font-weight: 700; padding: 4px 10px;
            }
            QPushButton:hover { background: #334155; color: #ffffff; }
            QPushButton:checked { background: #00d2ff22; border-color: #00d2ff; color: #00d2ff; }
        """)

        self.btn_mode_enh = QPushButton("✨ Enhanced")
        self.btn_mode_enh.setCheckable(True)
        self.btn_mode_enh.setChecked(True)
        self.btn_mode_enh.setFixedHeight(34)
        self.btn_mode_enh.setStyleSheet("""
            QPushButton {
                background: #1e293b; border: 1px solid #334155; border-radius: 5px;
                color: #94a3b8; font-size: 11px; font-weight: 700; padding: 4px 10px;
            }
            QPushButton:hover { background: #334155; color: #ffffff; }
            QPushButton:checked { background: #00e67622; border-color: #00e676; color: #00e676; }
        """)

        self.btn_mode_orig.clicked.connect(lambda: self._set_hand_prep_mode("ORIGINAL"))
        self.btn_mode_enh.clicked.connect(lambda: self._set_hand_prep_mode("ENHANCED"))
        mode_btns.addWidget(self.btn_mode_orig)
        mode_btns.addWidget(self.btn_mode_enh)
        mode_box.addWidget(mode_hdr)
        mode_box.addLayout(mode_btns)
        coord_row.addLayout(mode_box)

        coord_row.addStretch()

        # 5. Fingertip Mapping Test toggle button
        btn_box = QVBoxLayout()
        btn_box.setSpacing(4)
        btn_box.addStretch()
        self.btn_fingertip_test = QPushButton("🎯  Fingertip Mapping Test")
        self.btn_fingertip_test.setCheckable(True)
        self.btn_fingertip_test.setMinimumHeight(38)
        self.btn_fingertip_test.setStyleSheet("""
            QPushButton {
                background: #00d2ff18;
                border: 1px solid #00d2ff;
                border-radius: 6px;
                color: #00d2ff;
                font-size: 12px;
                font-weight: 800;
                padding: 6px 16px;
            }
            QPushButton:hover {
                background: #00d2ff33;
            }
            QPushButton:checked {
                background: #00e67628;
                border-color: #00e676;
                color: #00e676;
            }
        """)
        self.btn_fingertip_test.clicked.connect(self._on_fingertip_test_clicked)
        btn_box.addWidget(self.btn_fingertip_test)
        coord_row.addLayout(btn_box)

        layout.addLayout(coord_row)

        # ── Developer Signal Stabilization & Posture Diagnostics (Tasks 9.4 & 9.5) ──
        diag_box = QFrame()
        diag_box.setStyleSheet("""
            QFrame {
                background: #0b0f19;
                border: 1px solid #1e293b;
                border-radius: 6px;
            }
        """)
        diag_layout = QHBoxLayout(diag_box)
        diag_layout.setContentsMargins(12, 6, 12, 6)
        diag_layout.setSpacing(14)

        # 1. Pointer Status
        col_ptr = QVBoxLayout()
        col_ptr.setSpacing(1)
        lbl_p_title = QLabel("POINTER")
        lbl_p_title.setStyleSheet("font-size: 9px; color: #64748b; font-weight: 800; letter-spacing: 0.5px;")
        self.lbl_diag_pointer = QLabel("INACTIVE")
        self.lbl_diag_pointer.setStyleSheet("font-size: 11px; color: #ffd600; font-weight: 800; font-family: 'Consolas', monospace;")
        col_ptr.addWidget(lbl_p_title)
        col_ptr.addWidget(self.lbl_diag_pointer)
        diag_layout.addLayout(col_ptr)

        # 2. Index Extension & Angles
        col_iext = QVBoxLayout()
        col_iext.setSpacing(1)
        lbl_ie_title = QLabel("INDEX EXT")
        lbl_ie_title.setStyleSheet("font-size: 9px; color: #64748b; font-weight: 800; letter-spacing: 0.5px;")
        self.lbl_diag_index_ext = QLabel("NO (--)")
        self.lbl_diag_index_ext.setStyleSheet("font-size: 11px; color: #38bdf8; font-weight: 700; font-family: 'Consolas', monospace;")
        col_iext.addWidget(lbl_ie_title)
        col_iext.addWidget(self.lbl_diag_index_ext)
        diag_layout.addLayout(col_iext)

        # 3. Other Fingers Status
        col_fingers = QVBoxLayout()
        col_fingers.setSpacing(1)
        lbl_f_title = QLabel("OTHER FINGERS")
        lbl_f_title.setStyleSheet("font-size: 9px; color: #64748b; font-weight: 800; letter-spacing: 0.5px;")
        self.lbl_diag_other_fingers = QLabel("M:-- R:-- P:-- T:--")
        self.lbl_diag_other_fingers.setStyleSheet("font-size: 10px; color: #94a3b8; font-weight: 700; font-family: 'Consolas', monospace;")
        col_fingers.addWidget(lbl_f_title)
        col_fingers.addWidget(self.lbl_diag_other_fingers)
        diag_layout.addLayout(col_fingers)

        # 4. Raw Tip
        col_raw = QVBoxLayout()
        col_raw.setSpacing(1)
        lbl_r_title = QLabel("RAW TIP")
        lbl_r_title.setStyleSheet("font-size: 9px; color: #64748b; font-weight: 800; letter-spacing: 0.5px;")
        self.lbl_diag_raw_tip = QLabel("X: --  Y: --")
        self.lbl_diag_raw_tip.setStyleSheet("font-size: 11px; color: #f472b6; font-weight: 700; font-family: 'Consolas', monospace;")
        col_raw.addWidget(lbl_r_title)
        col_raw.addWidget(self.lbl_diag_raw_tip)
        diag_layout.addLayout(col_raw)

        # 5. Stable Tip
        col_stable = QVBoxLayout()
        col_stable.setSpacing(1)
        lbl_s_title = QLabel("STABLE TIP")
        lbl_s_title.setStyleSheet("font-size: 9px; color: #64748b; font-weight: 800; letter-spacing: 0.5px;")
        self.lbl_diag_stable_tip = QLabel("X: --  Y: --")
        self.lbl_diag_stable_tip.setStyleSheet("font-size: 11px; color: #ff00dc; font-weight: 700; font-family: 'Consolas', monospace;")
        col_stable.addWidget(lbl_s_title)
        col_stable.addWidget(self.lbl_diag_stable_tip)
        diag_layout.addLayout(col_stable)

        # 6. Filter Mode
        col_mode = QVBoxLayout()
        col_mode.setSpacing(1)
        lbl_m_title = QLabel("FILTER")
        lbl_m_title.setStyleSheet("font-size: 9px; color: #64748b; font-weight: 800; letter-spacing: 0.5px;")
        self.lbl_diag_filter_mode = QLabel("STATIONARY")
        self.lbl_diag_filter_mode.setStyleSheet("font-size: 11px; color: #00e676; font-weight: 800; font-family: 'Consolas', monospace;")
        col_mode.addWidget(lbl_m_title)
        col_mode.addWidget(self.lbl_diag_filter_mode)
        diag_layout.addLayout(col_mode)

        # 7. Quality Score (Task 9.7)
        col_qual = QVBoxLayout()
        col_qual.setSpacing(1)
        lbl_q_title = QLabel("QUALITY")
        lbl_q_title.setStyleSheet("font-size: 9px; color: #64748b; font-weight: 800; letter-spacing: 0.5px;")
        self.lbl_diag_quality = QLabel("1.00")
        self.lbl_diag_quality.setStyleSheet("font-size: 11px; color: #00e676; font-weight: 800; font-family: 'Consolas', monospace;")
        col_qual.addWidget(lbl_q_title)
        col_qual.addWidget(self.lbl_diag_quality)
        diag_layout.addLayout(col_qual)

        # 8. Outlier Gate & Delta (Task 9.7)
        col_outlier = QVBoxLayout()
        col_outlier.setSpacing(1)
        lbl_o_title = QLabel("OUTLIER")
        lbl_o_title.setStyleSheet("font-size: 9px; color: #64748b; font-weight: 800; letter-spacing: 0.5px;")
        self.lbl_diag_outlier = QLabel("NO (0px)")
        self.lbl_diag_outlier.setStyleSheet("font-size: 11px; color: #94a3b8; font-weight: 700; font-family: 'Consolas', monospace;")
        col_outlier.addWidget(lbl_o_title)
        col_outlier.addWidget(self.lbl_diag_outlier)
        diag_layout.addLayout(col_outlier)

        # 9. Velocity (Task 9.7)
        col_vel = QVBoxLayout()
        col_vel.setSpacing(1)
        lbl_v_title = QLabel("VELOCITY")
        lbl_v_title.setStyleSheet("font-size: 9px; color: #64748b; font-weight: 800; letter-spacing: 0.5px;")
        self.lbl_diag_velocity = QLabel("0.0 px/f")
        self.lbl_diag_velocity.setStyleSheet("font-size: 11px; color: #38bdf8; font-weight: 700; font-family: 'Consolas', monospace;")
        col_vel.addWidget(lbl_v_title)
        col_vel.addWidget(self.lbl_diag_velocity)
        diag_layout.addLayout(col_vel)

        layout.addWidget(diag_box)

        # Disabled hint when hand tracker not started
        if self._hand_tracker is None:
            disabled_note = QLabel("⚠  Hand Tracker not initialized — model file may be missing.")
            disabled_note.setStyleSheet("font-size: 11px; color: #ff9100; font-weight: 600;")
            layout.addWidget(disabled_note)

        return card

    def _build_test_card(self) -> QFrame:
        card = QFrame()
        card.setObjectName("DashboardCard")

        layout = QVBoxLayout(card)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(10)

        lbl_test_title = QLabel("RTSP CONNECTION TEST")
        lbl_test_title.setObjectName("CardTitle")
        layout.addWidget(lbl_test_title)

        grid = QGridLayout()
        grid.setSpacing(12)

        def _diag_item(label: str, init_val: str, color_hex: str) -> QLabel:
            col = QVBoxLayout()
            col.setSpacing(2)
            k = QLabel(label)
            k.setStyleSheet("font-size: 10px; color: #64748b; font-weight: 700; letter-spacing: 0.5px;")
            v = QLabel(init_val)
            v.setStyleSheet(f"font-size: 13px; color: {color_hex}; font-weight: 800; font-family: 'Consolas', monospace;")
            col.addWidget(k)
            col.addWidget(v)
            return col, v

        c1, self.diag_status = _diag_item("STATUS", "Not Tested", "#94a3b8")
        c2, self.diag_last_frame = _diag_item("LAST SUCCESSFUL FRAME", "--", "#00d2ff")
        c3, self.diag_frame_size = _diag_item("FRAME SIZE", "--", "#ffffff")
        c4, self.diag_fps = _diag_item("FPS", "--", "#00e676")
        c5, self.diag_reconnects = _diag_item("RECONNECT ATTEMPTS", "0", "#ffd600")

        grid.addLayout(c1, 0, 0)
        grid.addLayout(c2, 0, 1)
        grid.addLayout(c3, 0, 2)
        grid.addLayout(c4, 0, 3)
        grid.addLayout(c5, 0, 4)

        layout.addLayout(grid)
        return card

    # ── Button Handlers ───────────────────────────────────────────────────────

    def _on_url_text_changed(self, text: str):
        masked = mask_rtsp_url(text)
        self.lbl_masked_url.setText(f"Masked URL: {masked or 'None configured'}")

    def _on_save_clicked(self):
        url = self.txt_rtsp_url.text().strip()
        saved = self.camera_manager.save_config(url)
        if saved:
            masked = mask_rtsp_url(url)
            self.lbl_masked_url.setText(f"Masked URL: {masked or 'None configured'}")
            QMessageBox.information(self, "Configuration Saved", f"RTSP Camera URL saved successfully:\n\n{masked}")
        else:
            QMessageBox.warning(self, "Save Failed", "Could not save camera configuration to disk.")

    def _on_connect_clicked(self):
        url = self.txt_rtsp_url.text().strip()
        if not url:
            QMessageBox.warning(
                self,
                "No RTSP Stream Configured",
                "Configure an RTSP camera URL to start the camera."
            )
            return

        self.btn_connect.setEnabled(False)
        self.camera_manager.connect(url)

    def _on_disconnect_clicked(self):
        self.camera_manager.disconnect()

    def _on_reconnect_clicked(self):
        url = self.txt_rtsp_url.text().strip()
        if not url:
            QMessageBox.warning(
                self,
                "No RTSP Stream Configured",
                "Configure an RTSP camera URL to start the camera."
            )
            return
        self.camera_manager.reconnect()

    # ── Telemetry Updates ─────────────────────────────────────────────────────

    @Slot(str, str)
    def _on_camera_status_changed(self, status_code: str, message: str):
        if status_code == "CONNECTED":
            self._status_badge.setText("● CONNECTED")
            self._status_badge.setStyleSheet(
                "background: #00e67622; border: 1px solid #00e676; border-radius: 4px; "
                "color: #00e676; font-size: 11px; font-weight: 800; padding: 4px 12px;"
            )
            self.btn_connect.setEnabled(False)
            self.btn_disconnect.setEnabled(True)
            self.diag_status.setText("Connected")
            self.diag_status.setStyleSheet("color: #00e676; font-size: 13px; font-weight: 800; font-family: 'Consolas', monospace;")
        elif status_code == "RECONNECTING":
            self._status_badge.setText("● RECONNECTING")
            self._status_badge.setStyleSheet(
                "background: #ff910022; border: 1px solid #ff9100; border-radius: 4px; "
                "color: #ff9100; font-size: 11px; font-weight: 800; padding: 4px 12px;"
            )
            self.btn_connect.setEnabled(False)
            self.btn_disconnect.setEnabled(True)
            self.diag_status.setText("Reconnecting")
            self.diag_status.setStyleSheet("color: #ff9100; font-size: 13px; font-weight: 800; font-family: 'Consolas', monospace;")
        elif status_code == "CONNECTING":
            self._status_badge.setText("⏳ CONNECTING")
            self._status_badge.setStyleSheet(
                "background: #ffd60022; border: 1px solid #ffd600; border-radius: 4px; "
                "color: #ffd600; font-size: 11px; font-weight: 800; padding: 4px 12px;"
            )
            self.btn_connect.setEnabled(False)
            self.btn_disconnect.setEnabled(True)
            self.diag_status.setText("Connecting")
            self.diag_status.setStyleSheet("color: #ffd600; font-size: 13px; font-weight: 800; font-family: 'Consolas', monospace;")
        elif status_code == "NO_FRAME":
            self._status_badge.setText("⚠️ NO FRAME")
            self._status_badge.setStyleSheet(
                "background: #ffb30022; border: 1px solid #ffb300; border-radius: 4px; "
                "color: #ffb300; font-size: 11px; font-weight: 800; padding: 4px 12px;"
            )
            self.btn_connect.setEnabled(True)
            self.btn_disconnect.setEnabled(False)
            self.diag_status.setText("No Video Frames")
            self.diag_status.setStyleSheet("color: #ffb300; font-size: 13px; font-weight: 800; font-family: 'Consolas', monospace;")
        elif status_code == "NO_URL":
            self._status_badge.setText("○ NO URL")
            self._status_badge.setStyleSheet(
                "background: #64748b22; border: 1px solid #64748b; border-radius: 4px; "
                "color: #64748b; font-size: 11px; font-weight: 800; padding: 4px 12px;"
            )
            self.btn_connect.setEnabled(True)
            self.btn_disconnect.setEnabled(False)
            self.diag_status.setText("No URL Configured")
            self.diag_status.setStyleSheet("color: #64748b; font-size: 13px; font-weight: 800; font-family: 'Consolas', monospace;")
        else:
            self._status_badge.setText("● DISCONNECTED")
            self._status_badge.setStyleSheet(
                "background: #ff174422; border: 1px solid #ff1744; border-radius: 4px; "
                "color: #ff1744; font-size: 11px; font-weight: 800; padding: 4px 12px;"
            )
            self.btn_connect.setEnabled(True)
            self.btn_disconnect.setEnabled(False)
            self.diag_status.setText("Disconnected / Failed")
            self.diag_status.setStyleSheet("color: #ff1744; font-size: 13px; font-weight: 800; font-family: 'Consolas', monospace;")

        self._update_all_telemetry()

    @Slot(float)
    def _on_fps_updated(self, fps: float):
        if fps > 0:
            self.lbl_telemetry_fps.setText(f"FPS: {fps}")
            self.diag_fps.setText(str(fps))
        else:
            self.lbl_telemetry_fps.setText("FPS: --")
            self.diag_fps.setText("--")

        self.diag_last_frame.setText(self.camera_manager.get_last_frame_timestamp())
        self.diag_reconnects.setText(str(self.camera_manager.get_reconnect_attempts()))

    @Slot(int, int)
    def _on_resolution_updated(self, w: int, h: int):
        if w > 0 and h > 0:
            res_str = f"{w} × {h}"
            self.lbl_telemetry_res.setText(f"Resolution: {res_str}")
            self.diag_frame_size.setText(res_str)
        else:
            self.lbl_telemetry_res.setText("Resolution: --")
            self.diag_frame_size.setText("--")

    def _update_all_telemetry(self):
        w, h = self.camera_manager.get_resolution()
        fps = self.camera_manager.get_fps()
        self._on_resolution_updated(w, h)
        self._on_fps_updated(fps)

    # ── Hand Tracking Updates ─────────────────────────────────────────────────

    @Slot(object)
    def _on_hand_result_updated(self, result: HandTrackingResult):
        """Updates the Hand Tracking card with the latest detection result."""
        is_ptr_active = getattr(result, 'index_pointer_active', False)

        if result.hand_detected and result.index_tip_detected:
            if getattr(result, 'tracking_state', '') == "GRACE":
                self.lbl_hand_status_badge.setText(f"● TRACKING (GRACE #{result.miss_count})")
                self.lbl_hand_status_badge.setStyleSheet(
                    "background: #ffd60022; border: 1px solid #ffd600; border-radius: 4px; "
                    "color: #ffd600; font-size: 11px; font-weight: 800; padding: 4px 12px;"
                )
                self.lbl_hand_info.setText(
                    f"Grace hold | Latency: {result.processing_ms:.1f}ms | Miss #{result.miss_count}"
                )
            elif is_ptr_active:
                self.lbl_hand_status_badge.setText("● INDEX POINTER ACTIVE")
                self.lbl_hand_status_badge.setStyleSheet(
                    "background: #00e67622; border: 1px solid #00e676; border-radius: 4px; "
                    "color: #00e676; font-size: 11px; font-weight: 800; padding: 4px 12px;"
                )
                self.lbl_hand_info.setText(
                    f"Active Pointer | MP: {result.processing_ms:.1f}ms | ({result.index_tip_x_norm:.3f}, {result.index_tip_y_norm:.3f})"
                )
            else:
                self.lbl_hand_status_badge.setText("● HAND VISIBLE (INDEX INACTIVE)")
                self.lbl_hand_status_badge.setStyleSheet(
                    "background: #ffd60022; border: 1px solid #ffd600; border-radius: 4px; "
                    "color: #ffd600; font-size: 11px; font-weight: 800; padding: 4px 12px;"
                )
                self.lbl_hand_info.setText(
                    f"Index Curled | MP: {result.processing_ms:.1f}ms | ({result.index_tip_x_norm:.3f}, {result.index_tip_y_norm:.3f})"
                )

            self.lbl_tip_x.setText(str(result.index_tip_x) if is_ptr_active else "--")
            self.lbl_tip_y.setText(str(result.index_tip_y) if is_ptr_active else "--")

            # Update Developer Diagnostics (Tasks 9.4 & 9.5)
            if hasattr(self, 'lbl_diag_pointer'):
                if is_ptr_active:
                    self.lbl_diag_pointer.setText("INDEX ACTIVE")
                    self.lbl_diag_pointer.setStyleSheet("font-size: 11px; color: #00e676; font-weight: 800; font-family: 'Consolas', monospace;")
                else:
                    self.lbl_diag_pointer.setText("INDEX INACTIVE")
                    self.lbl_diag_pointer.setStyleSheet("font-size: 11px; color: #ffd600; font-weight: 800; font-family: 'Consolas', monospace;")

                iext_str = "YES" if getattr(result, 'index_extended', False) else "NO"
                pip_deg = getattr(result, 'index_pip_angle_deg', 0.0)
                dip_deg = getattr(result, 'index_dip_angle_deg', 0.0)
                self.lbl_diag_index_ext.setText(f"{iext_str} ({pip_deg:.0f}°/{dip_deg:.0f}°)")

                m_str = "EXT" if getattr(result, 'middle_extended', False) else "CRL"
                r_str = "EXT" if getattr(result, 'ring_extended', False) else "CRL"
                p_str = "EXT" if getattr(result, 'pinky_extended', False) else "CRL"
                t_str = "EXT" if getattr(result, 'thumb_extended', False) else "CRL"
                self.lbl_diag_other_fingers.setText(f"M:{m_str} R:{r_str} P:{p_str} T:{t_str}")

                self.lbl_diag_raw_tip.setText(f"X: {result.raw_tip_x:4d}  Y: {result.raw_tip_y:4d}")
                self.lbl_diag_stable_tip.setText(f"X: {result.index_tip_x:4d}  Y: {result.index_tip_y:4d}")
                self.lbl_diag_filter_mode.setText(result.filter_mode)
                if result.filter_mode == "STATIONARY":
                    self.lbl_diag_filter_mode.setStyleSheet("font-size: 11px; color: #00e676; font-weight: 800; font-family: 'Consolas', monospace;")
                elif result.filter_mode == "OUTLIER_HOLD":
                    self.lbl_diag_filter_mode.setStyleSheet("font-size: 11px; color: #ef4444; font-weight: 800; font-family: 'Consolas', monospace;")
                else:
                    self.lbl_diag_filter_mode.setStyleSheet("font-size: 11px; color: #38bdf8; font-weight: 800; font-family: 'Consolas', monospace;")

                # Quality score display
                qual = getattr(result, 'quality', 1.0)
                self.lbl_diag_quality.setText(f"{qual:.2f}")
                if qual >= 0.70:
                    self.lbl_diag_quality.setStyleSheet("font-size: 11px; color: #00e676; font-weight: 800; font-family: 'Consolas', monospace;")
                elif qual >= 0.40:
                    self.lbl_diag_quality.setStyleSheet("font-size: 11px; color: #ffd600; font-weight: 800; font-family: 'Consolas', monospace;")
                else:
                    self.lbl_diag_quality.setStyleSheet("font-size: 11px; color: #ef4444; font-weight: 800; font-family: 'Consolas', monospace;")

                # Outlier & Candidate display
                is_out = getattr(result, 'is_outlier', False)
                is_cand = getattr(result, 'is_candidate', False)
                cand_cnt = getattr(result, 'candidate_count', 0)
                delta_px = getattr(result, 'delta_px', 0.0)
                if is_cand:
                    self.lbl_diag_outlier.setText(f"CAND ({cand_cnt}/2)")
                    self.lbl_diag_outlier.setStyleSheet("font-size: 11px; color: #f59e0b; font-weight: 800; font-family: 'Consolas', monospace;")
                elif is_out:
                    self.lbl_diag_outlier.setText(f"REJECT ({delta_px:.0f}px)")
                    self.lbl_diag_outlier.setStyleSheet("font-size: 11px; color: #ef4444; font-weight: 800; font-family: 'Consolas', monospace;")
                else:
                    self.lbl_diag_outlier.setText(f"NO ({delta_px:.0f}px)")
                    self.lbl_diag_outlier.setStyleSheet("font-size: 11px; color: #94a3b8; font-weight: 700; font-family: 'Consolas', monospace;")

                vel_px = getattr(result, 'velocity_px', 0.0)
                self.lbl_diag_velocity.setText(f"{vel_px:.1f} px/f")

        elif result.hand_detected:
            self.lbl_hand_status_badge.setText("● HAND DETECTED")
            self.lbl_hand_status_badge.setStyleSheet(
                "background: #ffd60022; border: 1px solid #ffd600; border-radius: 4px; "
                "color: #ffd600; font-size: 11px; font-weight: 800; padding: 4px 12px;"
            )
            self.lbl_tip_x.setText("--")
            self.lbl_tip_y.setText("--")
            self.lbl_hand_info.setText("Hand visible — no fingertip")
            if hasattr(self, 'lbl_diag_pointer'):
                self.lbl_diag_pointer.setText("INACTIVE")
                self.lbl_diag_pointer.setStyleSheet("font-size: 11px; color: #ffd600; font-weight: 800; font-family: 'Consolas', monospace;")
                self.lbl_diag_index_ext.setText("NO (--)")
                self.lbl_diag_other_fingers.setText("M:-- R:-- P:-- T:--")
                self.lbl_diag_raw_tip.setText("X: --  Y: --")
                self.lbl_diag_stable_tip.setText("X: --  Y: --")
                self.lbl_diag_filter_mode.setText("DETECTING")
                self.lbl_diag_filter_mode.setStyleSheet("font-size: 11px; color: #ffd600; font-weight: 800; font-family: 'Consolas', monospace;")
                self.lbl_diag_quality.setText("--")
                self.lbl_diag_outlier.setText("NO")
                self.lbl_diag_velocity.setText("0.0 px/f")
        else:
            self.lbl_hand_status_badge.setText("○ HAND NOT DETECTED")
            self.lbl_hand_status_badge.setStyleSheet(
                "background: #64748b22; border: 1px solid #64748b; border-radius: 4px; "
                "color: #64748b; font-size: 11px; font-weight: 800; padding: 4px 12px;"
            )
            self.lbl_tip_x.setText("--")
            self.lbl_tip_y.setText("--")
            self.lbl_hand_info.setText("No hand in camera view")
            if hasattr(self, 'lbl_diag_pointer'):
                self.lbl_diag_pointer.setText("NO HAND")
                self.lbl_diag_pointer.setStyleSheet("font-size: 11px; color: #64748b; font-weight: 800; font-family: 'Consolas', monospace;")
                self.lbl_diag_index_ext.setText("NO (--)")
                self.lbl_diag_other_fingers.setText("M:-- R:-- P:-- T:--")
                self.lbl_diag_raw_tip.setText("X: --  Y: --")
                self.lbl_diag_stable_tip.setText("X: --  Y: --")
                self.lbl_diag_filter_mode.setText("LOST")
                self.lbl_diag_filter_mode.setStyleSheet("font-size: 11px; color: #64748b; font-weight: 800; font-family: 'Consolas', monospace;")
                self.lbl_diag_quality.setText("--")
                self.lbl_diag_outlier.setText("NO")
                self.lbl_diag_velocity.setText("0.0 px/f")

    def _on_fingertip_test_clicked(self):
        enabled = self.btn_fingertip_test.isChecked()
        self.btn_fingertip_test.setText("⏹  Stop Mapping Test" if enabled else "🎯  Fingertip Mapping Test")
        self.fingertip_test_toggled.emit(enabled)

    def set_fingertip_test_state(self, enabled: bool):
        """Synchronize the button state with the dashboard state."""
        self.btn_fingertip_test.blockSignals(True)
        self.btn_fingertip_test.setChecked(enabled)
        self.btn_fingertip_test.setText("⏹  Stop Mapping Test" if enabled else "🎯  Fingertip Mapping Test")
        self.btn_fingertip_test.blockSignals(False)

    def update_projector_mapping_telemetry(
        self,
        hand_detected: bool,
        proj_x: Optional[float],
        proj_y: Optional[float],
        is_calibrated: bool,
        cam_ref_norm: Optional[Tuple[float, float]] = None,
    ):
        """Called by dashboard when a new hand tracking frame has been mapped to projector space."""
        if hasattr(self, 'preview_widget') and self.preview_widget:
            if cam_ref_norm is not None:
                self.preview_widget.set_mapped_projector_reference(cam_ref_norm[0], cam_ref_norm[1])
            else:
                self.preview_widget.set_mapped_projector_reference(None, None)

        if not is_calibrated:
            self.lbl_mapping_status.setText("⚠ CALIBRATION REQUIRED")
            self.lbl_mapping_status.setStyleSheet("font-size: 11px; color: #ff9100; font-weight: 700;")
            self.lbl_proj_x.setText("--")
            self.lbl_proj_y.setText("--")
            return

        self.lbl_mapping_status.setText("● Homography Ready")
        self.lbl_mapping_status.setStyleSheet("font-size: 11px; color: #00e676; font-weight: 700;")

        if hand_detected and proj_x is not None and proj_y is not None:
            self.lbl_proj_x.setText(f"{proj_x:.0f}")
            self.lbl_proj_y.setText(f"{proj_y:.0f}")
        else:
            self.lbl_proj_x.setText("--")
            self.lbl_proj_y.setText("--")

    def _set_hand_prep_mode(self, mode: str):
        """Switches hand detection image mode between ORIGINAL and ENHANCED."""
        if mode == "ORIGINAL":
            self.btn_mode_orig.setChecked(True)
            self.btn_mode_enh.setChecked(False)
        else:
            self.btn_mode_orig.setChecked(False)
            self.btn_mode_enh.setChecked(True)
        if self._hand_tracker is not None:
            self._hand_tracker.set_preprocessing_mode(mode)
        self.log_requested.emit(f"Hand detection image input switched to: {mode}", "SYSTEM")

    def update_tracker_stats(self, stats: dict):
        """Called periodically by dashboard with aggregated diagnostic performance metrics."""
        det_rate = stats.get("detection_rate_pct", 0.0)
        avg_inf = stats.get("avg_inference_ms", 0.0)
        avg_prep = stats.get("avg_preprocess_ms", 0.0)
        mode = stats.get("preprocessing_mode", "ENHANCED")
        q = stats.get("current_quality", "LOST")
        roi_active = stats.get("roi_active", False)
        bbox = stats.get("hand_bbox", (0, 0, 0, 0))

        roi_tag = "Tabletop ROI" if roi_active else "Full Frame"
        if q == "GOOD":
            q_col = "#00e676"
        elif q == "WEAK":
            q_col = "#ffd600"
        else:
            q_col = "#94a3b8"

        mode_badge = "✨ Enhanced" if mode == "ENHANCED" else "📷 Original"
        self.lbl_mapping_status.setText(
            f"● Homography Ready  |  Quality: {q}  |  {roi_tag}  |  Det: {det_rate:.0f}%  (Prep: {avg_prep:.1f}ms, Infer: {avg_inf:.1f}ms)  [{mode_badge}]"
        )
