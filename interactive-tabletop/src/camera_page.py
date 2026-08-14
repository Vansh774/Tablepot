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

from PySide6.QtCore import Qt, Signal, Slot, QPoint, QRectF, QPointF
from PySide6.QtGui import QPainter, QColor, QPen, QBrush, QFont, QImage, QPixmap
from PySide6.QtWidgets import (
    QFrame, QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QLineEdit, QScrollArea, QMessageBox, QGridLayout
)

from camera import CameraManager, mask_rtsp_url
from hand_tracker import HandTracker, HandTrackingResult, HAND_CONNECTIONS


# ── Live RTSP Camera Feed Widget ─────────────────────────────────────────────

class CameraPreviewWidget(QWidget):
    """
    High-performance QWidget for rendering live RTSP camera frames.
    Preserves aspect ratio (letterboxing/pillarboxing) and renders futuristic
    overlay indicators (Connection status, Resolution, FPS).
    Also draws MediaPipe hand landmark overlay when a HandTracker is attached.
    """

    def __init__(self, camera_manager: CameraManager, parent=None):
        super().__init__(parent)
        self.camera_manager = camera_manager
        self.setMinimumSize(480, 270)
        self._pixmap: Optional[QPixmap] = None
        self._status_code = camera_manager.status_code
        self._status_message = camera_manager.status_message
        self._fps = camera_manager.get_fps()
        self._resolution = camera_manager.get_resolution()

        # Hand tracking overlay data (set via set_hand_tracker)
        self._hand_result: Optional[HandTrackingResult] = None

        # Connect to CameraManager signals
        self.camera_manager.frame_received.connect(self._on_frame_received)
        self.camera_manager.status_changed.connect(self._on_status_changed)
        self.camera_manager.fps_updated.connect(self._on_fps_updated)
        self.camera_manager.resolution_updated.connect(self._on_resolution_updated)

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


# ── Full Camera Management Page ──────────────────────────────────────────────

class CameraPage(QFrame):
    """
    Dedicated Camera Management view for Interactive Tabletop Dashboard.
    Provides complete RTSP stream controls, URL configuration, password masking,
    live stream preview, and diagnostic telemetry.
    """

    log_requested = Signal(str, str)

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
        self._content_layout.setContentsMargins(24, 24, 24, 24)
        self._content_layout.setSpacing(18)

        # ── 1. Page Header ──
        header_layout = QHBoxLayout()
        icon = QLabel("📷")
        icon.setStyleSheet("font-size: 28px;")

        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        t = QLabel("CAMERA MANAGEMENT")
        t.setStyleSheet("font-size: 20px; font-weight: 800; color: #ffffff; letter-spacing: 2px;")
        sub = QLabel("RTSP IP network camera configuration, live stream monitoring, and connection telemetry")
        sub.setStyleSheet("font-size: 12px; color: #64748b; font-weight: 600;")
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

        # ── 2. Top Controls & Configuration Card ──
        config_card = self._build_config_card()
        self._content_layout.addWidget(config_card)

        # ── 3. Live RTSP Camera Preview Card ──
        preview_card = self._build_preview_card()
        self._content_layout.addWidget(preview_card, 1)

        # ── 4. Hand Tracking Status Card ──
        hand_card = self._build_hand_tracking_card()
        self._content_layout.addWidget(hand_card)

        # ── 5. Diagnostics & Test Section ──
        test_card = self._build_test_card()
        self._content_layout.addWidget(test_card)

        scroll.setWidget(container)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)

    def _build_config_card(self) -> QFrame:
        card = QFrame()
        card.setObjectName("DashboardCard")

        layout = QVBoxLayout(card)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(12)

        # Card Title
        lbl_title = QLabel("RTSP STREAM CONFIGURATION")
        lbl_title.setObjectName("CardTitle")
        layout.addWidget(lbl_title)

        # URL Input & Controls Row
        url_header_row = QHBoxLayout()
        url_label = QLabel("RTSP Stream URL:")
        url_label.setStyleSheet("font-size: 12px; font-weight: 700; color: #94a3b8;")
        url_header_row.addWidget(url_label)
        url_header_row.addStretch()

        # Security notice
        sec_notice = QLabel("🔒 Passwords are fully masked and never exposed in logs")
        sec_notice.setStyleSheet("font-size: 11px; color: #00d2ff; font-weight: 600;")
        url_header_row.addWidget(sec_notice)
        layout.addLayout(url_header_row)

        input_row = QHBoxLayout()
        self.txt_rtsp_url = QLineEdit()
        self.txt_rtsp_url.setPlaceholderText("rtsp://username:password@192.168.1.100:554/stream")
        self.txt_rtsp_url.setText(self.camera_manager.rtsp_url)
        self.txt_rtsp_url.setMinimumHeight(38)
        self.txt_rtsp_url.setStyleSheet("""
            QLineEdit {
                background-color: #0d101a;
                border: 1px solid #28334e;
                border-radius: 6px;
                color: #ffffff;
                font-family: 'Consolas', monospace;
                font-size: 13px;
                padding: 6px 12px;
            }
            QLineEdit:focus {
                border-color: #00d2ff;
            }
        """)
        self.txt_rtsp_url.textChanged.connect(self._on_url_text_changed)
        input_row.addWidget(self.txt_rtsp_url, 1)

        self.btn_save = QPushButton("💾  Save Configuration")
        self.btn_save.setObjectName("AccentButton")
        self.btn_save.setMinimumHeight(38)
        self.btn_save.clicked.connect(self._on_save_clicked)
        input_row.addWidget(self.btn_save)

        layout.addLayout(input_row)

        # Masked URL display label
        self.lbl_masked_url = QLabel(f"Masked URL: {self.camera_manager.masked_url or 'None configured'}")
        self.lbl_masked_url.setStyleSheet("font-size: 11px; color: #64748b; font-family: 'Consolas', monospace;")
        layout.addWidget(self.lbl_masked_url)

        # Action Buttons Row
        btn_row = QHBoxLayout()
        btn_row.setSpacing(10)

        self.btn_connect = QPushButton("▶  Connect")
        self.btn_connect.setObjectName("PrimaryButton")
        self.btn_connect.setMinimumHeight(36)
        self.btn_connect.clicked.connect(self._on_connect_clicked)

        self.btn_disconnect = QPushButton("⏹  Disconnect")
        self.btn_disconnect.setObjectName("DangerButton")
        self.btn_disconnect.setMinimumHeight(36)
        self.btn_disconnect.setEnabled(False)
        self.btn_disconnect.clicked.connect(self._on_disconnect_clicked)

        self.btn_reconnect = QPushButton("🔄  Reconnect")
        self.btn_reconnect.setMinimumHeight(36)
        self.btn_reconnect.clicked.connect(self._on_reconnect_clicked)

        btn_row.addWidget(self.btn_connect, 1)
        btn_row.addWidget(self.btn_disconnect, 1)
        btn_row.addWidget(self.btn_reconnect, 1)
        layout.addLayout(btn_row)

        return card

    def _build_preview_card(self) -> QFrame:
        card = QFrame()
        card.setObjectName("DashboardCard")

        layout = QVBoxLayout(card)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(12)

        # Header with Telemetry Badges
        header = QHBoxLayout()
        lbl_preview_title = QLabel("LIVE RTSP CAMERA  •  CAMERA VIEW")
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
        coord_row.setSpacing(24)

        # Index fingertip coordinates
        tip_col = QVBoxLayout()
        tip_col.setSpacing(4)
        tip_header = QLabel("INDEX FINGERTIP")
        tip_header.setStyleSheet("font-size: 10px; color: #ff00dc; font-weight: 800; letter-spacing: 1px;")
        tip_col.addWidget(tip_header)

        tip_coords_row = QHBoxLayout()
        tip_coords_row.setSpacing(16)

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
        coord_row.addStretch()

        # Hand tracking info column
        info_col = QVBoxLayout()
        info_col.setSpacing(4)
        info_header = QLabel("DETECTION INFO")
        info_header.setStyleSheet("font-size: 10px; color: #64748b; font-weight: 800; letter-spacing: 1px;")
        self.lbl_hand_info = QLabel("Waiting for hand...")
        self.lbl_hand_info.setStyleSheet(
            "font-size: 12px; color: #94a3b8; font-weight: 600; font-family: 'Consolas', monospace;"
        )
        info_col.addWidget(info_header)
        info_col.addWidget(self.lbl_hand_info)
        coord_row.addLayout(info_col)

        layout.addLayout(coord_row)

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
        if result.hand_detected and result.index_tip_detected:
            self.lbl_hand_status_badge.setText("● HAND DETECTED")
            self.lbl_hand_status_badge.setStyleSheet(
                "background: #ff00dc22; border: 1px solid #ff00dc; border-radius: 4px; "
                "color: #ff00dc; font-size: 11px; font-weight: 800; padding: 4px 12px;"
            )
            self.lbl_tip_x.setText(str(result.index_tip_x))
            self.lbl_tip_y.setText(str(result.index_tip_y))
            self.lbl_hand_info.setText(
                f"Frame: {result.frame_width}×{result.frame_height}  "
                f"Norm: ({result.index_tip_x_norm:.3f}, {result.index_tip_y_norm:.3f})"
            )
        elif result.hand_detected:
            self.lbl_hand_status_badge.setText("● HAND DETECTED")
            self.lbl_hand_status_badge.setStyleSheet(
                "background: #ffd60022; border: 1px solid #ffd600; border-radius: 4px; "
                "color: #ffd600; font-size: 11px; font-weight: 800; padding: 4px 12px;"
            )
            self.lbl_tip_x.setText("--")
            self.lbl_tip_y.setText("--")
            self.lbl_hand_info.setText("Hand visible — no fingertip")
        else:
            self.lbl_hand_status_badge.setText("○ HAND NOT DETECTED")
            self.lbl_hand_status_badge.setStyleSheet(
                "background: #64748b22; border: 1px solid #64748b; border-radius: 4px; "
                "color: #64748b; font-size: 11px; font-weight: 800; padding: 4px 12px;"
            )
            self.lbl_tip_x.setText("--")
            self.lbl_tip_y.setText("--")
            self.lbl_hand_info.setText("No hand in camera view")
