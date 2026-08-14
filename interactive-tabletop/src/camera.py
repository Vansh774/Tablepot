# camera.py
"""
RTSP IP Camera Manager for Interactive Tabletop System.
Provides secure RTSP stream handling, asynchronous background capture via QThread,
dynamic FPS and resolution telemetry, automatic reconnection with backoff,
credential masking, and safe local JSON configuration.
"""

import os
import re
import json
import time
from typing import Tuple, Optional
from collections import deque
import cv2
import numpy as np

from PySide6.QtCore import QObject, QThread, Signal, Slot, QMutex, QMutexLocker


# ── Credential Masking ───────────────────────────────────────────────────────

def mask_rtsp_url(url: str) -> str:
    """
    Masks credentials in an RTSP URL so passwords and usernames are never
    exposed in UI, logs, terminal, or error messages.

    Example:
        rtsp://admin:secret123@192.168.1.100:554/stream
        -> rtsp://admin:********@192.168.1.100:554/stream
    """
    if not url:
        return ""

    url_str = str(url).strip()
    if not url_str:
        return ""

    prefix_match = re.match(r'^(rtsp[s]?://)', url_str, flags=re.IGNORECASE)
    if not prefix_match:
        return url_str

    prefix = prefix_match.group(1)
    rest = url_str[len(prefix):]

    # Find the last '@' which separates credentials from host/path
    at_idx = rest.rfind('@')
    if at_idx == -1:
        return url_str

    creds = rest[:at_idx]
    host_path = rest[at_idx:]  # includes '@'

    colon_idx = creds.find(':')
    if colon_idx != -1:
        user = creds[:colon_idx]
        return f"{prefix}{user}:********{host_path}"
    else:
        return f"{prefix}********{host_path}"


# ── Configuration Management ────────────────────────────────────────────────

def get_default_config_path() -> str:
    """Returns the absolute path to config/camera.json relative to the repository."""
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base_dir, "config", "camera.json")


class CameraConfig:
    """Handles loading and saving of the local RTSP camera configuration."""

    @staticmethod
    def load(config_path: str = None) -> str:
        """Loads the RTSP URL from local config file. Returns empty string if not found."""
        path = config_path or get_default_config_path()
        if not os.path.isfile(path):
            return ""

        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
                return str(data.get("rtsp_url", "")).strip()
        except Exception:
            return ""

    @staticmethod
    def save(rtsp_url: str, config_path: str = None) -> bool:
        """Saves the RTSP URL to local config file without printing credentials."""
        path = config_path or get_default_config_path()
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                json.dump({"rtsp_url": str(rtsp_url).strip()}, f, indent=4)
            return True
        except Exception:
            return False


# ── Asynchronous Camera Capture Thread ──────────────────────────────────────

class CameraCaptureThread(QThread):
    """
    Dedicated QThread that executes non-blocking RTSP stream capture using OpenCV.
    Calculates actual received frame rate, detects resolution, handles reconnection
    with exponential/fixed backoff, and communicates frames safely to PySide6 UI.
    """

    frame_received = Signal(np.ndarray)
    status_changed = Signal(str, str)          # status_code, message
    fps_updated = Signal(float)
    resolution_updated = Signal(int, int)      # width, height
    error_occurred = Signal(str)               # masked error description
    log_requested = Signal(str, str)           # message, category

    def __init__(self, rtsp_url: str, parent=None):
        super().__init__(parent)
        self.rtsp_url = str(rtsp_url).strip()
        self._running = False
        self._mutex = QMutex()
        self._latest_frame: Optional[np.ndarray] = None
        self._is_connected = False
        self._reconnecting = False
        self._resolution = (0, 0)
        self._actual_fps = 0.0
        self._reconnect_attempts = 0
        self._max_fps_samples = 30
        self._frame_timestamps = deque(maxlen=self._max_fps_samples)
        self._reconnect_delay = 2.5            # Seconds between reconnection attempts

    def set_url(self, rtsp_url: str):
        with QMutexLocker(self._mutex):
            self.rtsp_url = str(rtsp_url).strip()

    def get_latest_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        with QMutexLocker(self._mutex):
            if self._latest_frame is not None:
                return True, self._latest_frame.copy()
            return False, None

    def is_stream_connected(self) -> bool:
        with QMutexLocker(self._mutex):
            return self._is_connected

    def get_resolution(self) -> Tuple[int, int]:
        with QMutexLocker(self._mutex):
            return self._resolution

    def get_fps(self) -> float:
        with QMutexLocker(self._mutex):
            return self._actual_fps

    def get_reconnect_attempts(self) -> int:
        with QMutexLocker(self._mutex):
            return self._reconnect_attempts

    def stop(self):
        """Cleanly stops the capture worker thread and terminates the stream."""
        self._running = False
        self.wait(2500)

    def run(self):
        self._running = True
        masked_url = mask_rtsp_url(self.rtsp_url)

        if not self.rtsp_url:
            self.status_changed.emit("NO_URL", "No RTSP Stream Configured")
            self.log_requested.emit("RTSP connection aborted — no URL configured", "WARN")
            self._running = False
            return

        self.status_changed.emit("CONNECTING", "Connecting to RTSP Stream...")
        self.log_requested.emit(f"RTSP connection attempt started: {masked_url}", "SYSTEM")

        cap: Optional[cv2.VideoCapture] = None
        consecutive_failures = 0
        was_connected_before = False

        while self._running:
            # 1. Establish connection if not currently open
            if cap is None or not cap.isOpened():
                with QMutexLocker(self._mutex):
                    current_url = self.rtsp_url

                if not current_url:
                    self.status_changed.emit("NO_URL", "No RTSP Stream Configured")
                    break

                # Configure FFmpeg backend to force RTSP over TCP for reliable streaming
                os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"

                try:
                    cap = cv2.VideoCapture(current_url, cv2.CAP_FFMPEG)
                except Exception as e:
                    cap = None

                # Query backend safely (OpenCV 5.0.0 assertion guard)
                backend_name = "FFMPEG"
                is_opened = False
                if cap is not None:
                    try:
                        is_opened = cap.isOpened()
                        if is_opened:
                            backend_name = cap.getBackendName()
                    except Exception:
                        pass

                if cap is None or not is_opened:
                    if was_connected_before:
                        with QMutexLocker(self._mutex):
                            self._is_connected = False
                            self._reconnecting = True
                            self._reconnect_attempts += 1
                        self.status_changed.emit("RECONNECTING", f"Reconnecting (attempt {self._reconnect_attempts})...")
                        self.log_requested.emit(f"RTSP reconnect attempt {self._reconnect_attempts} to {masked_url}", "WARN")
                    else:
                        with QMutexLocker(self._mutex):
                            self._is_connected = False
                            self._reconnecting = False
                        self.status_changed.emit("DISCONNECTED", "RTSP Stream Connection Failed")
                        self.error_occurred.emit(f"Failed to connect to RTSP stream: {masked_url}")
                        self.log_requested.emit(
                            f"RTSP connection failed: {masked_url} | Backend: {backend_name} | Opened: False",
                            "ERROR"
                        )
                        break

                    # Sleep with early abort check before reconnecting
                    sleep_steps = int(self._reconnect_delay * 10)
                    for _ in range(sleep_steps):
                        if not self._running:
                            break
                        time.sleep(0.1)
                    continue

                # 2. Allow startup window to receive first valid frame (I-frame / keyframe)
                test_frame = None
                ret = False
                startup_attempts = 15  # Up to ~3.0s window for initial RTSP stream buffering
                for attempt in range(startup_attempts):
                    if not self._running:
                        break
                    try:
                        ret, test_frame = cap.read()
                    except Exception:
                        ret = False
                        test_frame = None

                    if ret and test_frame is not None and test_frame.size > 0:
                        break
                    time.sleep(0.2)

                if not ret or test_frame is None or test_frame.size == 0:
                    cap.release()
                    cap = None
                    if was_connected_before:
                        with QMutexLocker(self._mutex):
                            self._is_connected = False
                            self._reconnecting = True
                            self._reconnect_attempts += 1
                        self.status_changed.emit("RECONNECTING", f"Reconnecting (attempt {self._reconnect_attempts})...")
                        self.log_requested.emit(f"RTSP reconnect attempt {self._reconnect_attempts} (no frames) to {masked_url}", "WARN")
                    else:
                        with QMutexLocker(self._mutex):
                            self._is_connected = False
                            self._reconnecting = False
                        self.status_changed.emit("NO_FRAME", "RTSP Connected — No Video Frames Received")
                        self.error_occurred.emit(f"No frames received from RTSP stream: {masked_url}")
                        self.log_requested.emit(
                            f"RTSP connection opened but no frames received: {masked_url} | Backend: {backend_name} | Opened: True | First frame: False",
                            "ERROR"
                        )
                        break

                    sleep_steps = int(self._reconnect_delay * 10)
                    for _ in range(sleep_steps):
                        if not self._running:
                            break
                        time.sleep(0.1)
                    continue

                # Successfully connected and validated first frame!
                h, w = test_frame.shape[:2]
                with QMutexLocker(self._mutex):
                    self._is_connected = True
                    self._reconnecting = False
                    self._resolution = (w, h)
                    self._latest_frame = test_frame
                    self._frame_timestamps.clear()
                    self._frame_timestamps.append(time.time())

                consecutive_failures = 0
                self.status_changed.emit("CONNECTED", "RTSP Stream Connected")
                self.resolution_updated.emit(w, h)
                self.frame_received.emit(test_frame)

                if was_connected_before:
                    self.log_requested.emit(
                        f"RTSP camera reconnected | Backend: {backend_name} | Resolution: {w}x{h}",
                        "SYSTEM"
                    )
                else:
                    self.log_requested.emit(
                        f"RTSP stream connected | Backend: {backend_name} | Opened: True | First frame: True | Resolution: {w}x{h}",
                        "SYSTEM"
                    )

                was_connected_before = True

            # 3. Reading active stream frames
            try:
                ret, frame = cap.read()
            except Exception:
                ret = False
                frame = None

            now = time.time()

            if ret and frame is not None and frame.size > 0:
                consecutive_failures = 0
                h, w = frame.shape[:2]

                with QMutexLocker(self._mutex):
                    self._latest_frame = frame
                    if self._resolution != (w, h):
                        self._resolution = (w, h)
                        self.resolution_updated.emit(w, h)

                    # Calculate actual received FPS based on recent frame arrivals
                    self._frame_timestamps.append(now)
                    if len(self._frame_timestamps) >= 2:
                        duration = self._frame_timestamps[-1] - self._frame_timestamps[0]
                        if duration > 0:
                            fps = (len(self._frame_timestamps) - 1) / duration
                            self._actual_fps = round(fps, 1)
                        else:
                            self._actual_fps = 0.0
                    else:
                        self._actual_fps = 0.0

                self.frame_received.emit(frame)
                self.fps_updated.emit(self._actual_fps)

                # Yield slightly to balance thread execution
                time.sleep(0.005)
            else:
                consecutive_failures += 1
                if consecutive_failures >= 8:
                    # Stream lost — trigger reconnection
                    with QMutexLocker(self._mutex):
                        self._is_connected = False
                        self._reconnecting = True
                        self._actual_fps = 0.0
                    if cap is not None:
                        try:
                            cap.release()
                        except Exception:
                            pass
                        cap = None
                    self.fps_updated.emit(0.0)
                    self.status_changed.emit("RECONNECTING", "RTSP Stream Lost — Reconnecting...")
                    self.log_requested.emit("RTSP stream interrupted — attempting reconnect", "WARN")

                    sleep_steps = int(self._reconnect_delay * 10)
                    for _ in range(sleep_steps):
                        if not self._running:
                            break
                        time.sleep(0.1)
                else:
                    time.sleep(0.02)

        # 4. Clean stream release on shutdown or disconnect
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
            cap = None

        with QMutexLocker(self._mutex):
            self._is_connected = False
            self._reconnecting = False
            self._actual_fps = 0.0

        self.fps_updated.emit(0.0)


# ── High-Level Camera Manager ────────────────────────────────────────────────

class CameraManager(QObject):
    """
    Primary Camera Manager for the Interactive Tabletop system.
    Manages RTSP configuration, connection lifecycle, background capture thread,
    frame telemetry, and safe Qt signal routing.
    """

    frame_received = Signal(np.ndarray)
    status_changed = Signal(str, str)          # status_code ("CONNECTED", "DISCONNECTED", "RECONNECTING", "NO_URL"), message
    fps_updated = Signal(float)
    resolution_updated = Signal(int, int)
    error_occurred = Signal(str)
    log_requested = Signal(str, str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._rtsp_url = CameraConfig.load()
        self._worker_thread: Optional[CameraCaptureThread] = None
        self._status_code = "NO_URL" if not self._rtsp_url else "DISCONNECTED"
        self._status_message = "No RTSP Stream Configured" if not self._rtsp_url else "RTSP Stream Disconnected"
        self._resolution = (0, 0)
        self._fps = 0.0
        self._last_frame_timestamp: Optional[str] = None
        self._latest_frame: Optional[np.ndarray] = None

    @property
    def rtsp_url(self) -> str:
        return self._rtsp_url

    @rtsp_url.setter
    def rtsp_url(self, url: str):
        self._rtsp_url = str(url).strip()

    @property
    def masked_url(self) -> str:
        return mask_rtsp_url(self._rtsp_url)

    @property
    def status_code(self) -> str:
        return self._status_code

    @property
    def status_message(self) -> str:
        return self._status_message

    def is_connected(self) -> bool:
        if self._worker_thread is not None:
            return self._worker_thread.is_stream_connected()
        return False

    def is_reconnecting(self) -> bool:
        return self._status_code == "RECONNECTING"

    def get_resolution(self) -> Tuple[int, int]:
        if self._worker_thread is not None:
            return self._worker_thread.get_resolution()
        return self._resolution

    def get_fps(self) -> float:
        if self._worker_thread is not None:
            return self._worker_thread.get_fps()
        return self._fps

    def get_masked_url(self) -> str:
        return self.masked_url

    def get_last_frame_timestamp(self) -> str:
        return self._last_frame_timestamp or "--"

    def get_reconnect_attempts(self) -> int:
        if self._worker_thread is not None:
            return self._worker_thread.get_reconnect_attempts()
        return 0

    def load_config(self, config_path: str = None) -> str:
        """Reloads URL from configuration file."""
        self._rtsp_url = CameraConfig.load(config_path)
        if not self._rtsp_url:
            self._update_status("NO_URL", "No RTSP Stream Configured")
        return self._rtsp_url

    def save_config(self, rtsp_url: str, config_path: str = None) -> bool:
        """Saves new RTSP URL locally and updates current instance."""
        cleaned = str(rtsp_url).strip()
        saved = CameraConfig.save(cleaned, config_path)
        if saved:
            self._rtsp_url = cleaned
            if not self._rtsp_url:
                self._update_status("NO_URL", "No RTSP Stream Configured")
            self.log_requested.emit(f"RTSP camera configuration saved: {self.masked_url}", "SYSTEM")
        return saved

    def connect(self, rtsp_url: str = None) -> bool:
        """
        Connects to the RTSP camera stream asynchronously in a background worker thread.
        Validates URL presence and reports connection status.
        """
        if rtsp_url is not None:
            self._rtsp_url = str(rtsp_url).strip()

        if not self._rtsp_url:
            self._update_status("NO_URL", "No RTSP Stream Configured")
            self.error_occurred.emit("Configure an RTSP camera URL to start the camera.")
            self.log_requested.emit("Configure an RTSP camera URL to start the camera.", "WARN")
            return False

        # Clean up existing thread if active
        self.disconnect()

        self._update_status("CONNECTING", "Connecting to RTSP Stream...")

        self._worker_thread = CameraCaptureThread(self._rtsp_url, self)
        self._worker_thread.frame_received.connect(self._on_frame_received)
        self._worker_thread.status_changed.connect(self._on_status_changed)
        self._worker_thread.fps_updated.connect(self._on_fps_updated)
        self._worker_thread.resolution_updated.connect(self._on_resolution_updated)
        self._worker_thread.error_occurred.connect(self.error_occurred.emit)
        self._worker_thread.log_requested.connect(self.log_requested.emit)
        self._worker_thread.start()
        return True

    def disconnect(self):
        """Stops the active RTSP stream worker cleanly and releases resources."""
        if self._worker_thread is not None:
            self._worker_thread.stop()
            self._worker_thread = None

        self._latest_frame = None
        self._fps = 0.0
        self._resolution = (0, 0)
        self._update_status("DISCONNECTED", "RTSP Stream Disconnected")
        self.fps_updated.emit(0.0)
        self.log_requested.emit("RTSP camera stream disconnected", "SYSTEM")

    def reconnect(self):
        """Triggers a clean reconnect to the configured RTSP stream."""
        if not self._rtsp_url:
            self.log_requested.emit("Cannot reconnect — no RTSP URL configured", "WARN")
            return
        self.log_requested.emit("Manual RTSP reconnect requested", "SYSTEM")
        self.connect(self._rtsp_url)

    def read_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Returns the latest captured frame, if available."""
        if self._worker_thread is not None:
            return self._worker_thread.get_latest_frame()
        if self._latest_frame is not None:
            return True, self._latest_frame.copy()
        return False, None

    # ── Internal Slots ────────────────────────────────────────────────────────

    @Slot(np.ndarray)
    def _on_frame_received(self, frame: np.ndarray):
        self._latest_frame = frame
        self._last_frame_timestamp = time.strftime("%H:%M:%S")
        self.frame_received.emit(frame)

    @Slot(str, str)
    def _on_status_changed(self, status_code: str, message: str):
        self._update_status(status_code, message)

    @Slot(float)
    def _on_fps_updated(self, fps: float):
        self._fps = fps
        self.fps_updated.emit(fps)

    @Slot(int, int)
    def _on_resolution_updated(self, w: int, h: int):
        self._resolution = (w, h)
        self.resolution_updated.emit(w, h)

    def _update_status(self, code: str, msg: str):
        self._status_code = code
        self._status_message = msg
        self.status_changed.emit(code, msg)
