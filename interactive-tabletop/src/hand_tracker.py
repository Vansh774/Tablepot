# hand_tracker.py
# coding: utf-8
"""
MediaPipe Hand Landmark Tracker for Interactive Tabletop System.

Architecture (Task 6 improved):
    CameraManager.frame_received  (Qt signal, UI-thread)
          |
          v
    HandTracker._on_frame_received()  -- stores frame ONLY, never runs MediaPipe
          |
          v
    HandTrackingWorkerThread  (dedicated QThread)
          latest-frame strategy: new frame REPLACES pending frame
          runs MediaPipe HandLandmarker in RunningMode.VIDEO
          |
          v
    HandTrackingResult emitted via hand_result_updated signal

Coordinate system: camera-space pixels only.
    x_pixel = norm_x * frame_width
    y_pixel = norm_y * frame_height
    (0,0) = top-left of camera frame.
    No perspective correction, homography, or projector mapping.

ROI support: optional crop+upscale region for far-hand detection.
Landmarks are always transformed back to full camera-space before emitting.
"""

import os
import time
import threading
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np

from PySide6.QtCore import QObject, QThread, Signal, Slot

import mediapipe as mp
from mediapipe.tasks.python.vision.hand_landmarker import HandLandmark, HandLandmarksConnections


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

INDEX_FINGER_TIP = HandLandmark.INDEX_FINGER_TIP.value   # == 8
HAND_CONNECTIONS = HandLandmarksConnections.HAND_CONNECTIONS

# Smoothing alpha: 0.65 is more responsive than the previous 0.5
SMOOTHING_ALPHA = 0.65

_DEFAULT_MODEL_RELPATH = os.path.join('models', 'hand_landmarker.task')

# Confidence thresholds (slightly lowered for better far-hand detection)
_DETECTION_CONFIDENCE = 0.45
_PRESENCE_CONFIDENCE  = 0.45
_TRACKING_CONFIDENCE  = 0.50

# Default ROI upscale factor when an ROI is set
_DEFAULT_ROI_SCALE = 1.5


# ---------------------------------------------------------------------------
# Result Data Model
# ---------------------------------------------------------------------------

@dataclass
class HandTrackingResult:
    """Clean result for one processed frame. No MediaPipe types exposed."""
    hand_detected: bool = False
    index_tip_detected: bool = False
    index_tip_x: int = 0
    index_tip_y: int = 0
    index_tip_x_norm: float = 0.0
    index_tip_y_norm: float = 0.0
    frame_width: int = 0
    frame_height: int = 0
    landmarks_norm: List[Tuple[float, float]] = field(default_factory=list)
    processing_ms: float = 0.0


# ---------------------------------------------------------------------------
# Background Worker Thread
# ---------------------------------------------------------------------------

class HandTrackingWorkerThread(QThread):
    """Dedicated QThread running MediaPipe HandLandmarker.

    Latest-frame strategy: each new frame REPLACES the pending frame.
    The worker processes only the most recent frame -- no backlog builds up.
    """

    result_ready = Signal(object)   # HandTrackingResult

    def __init__(self, model_path: str, parent=None):
        super().__init__(parent)
        self._model_path = model_path
        self._running = False
        self._pending_frame: Optional[np.ndarray] = None
        self._pending_ts_ms: int = 0
        self._frame_lock = threading.Lock()
        self._frame_event = threading.Event()
        self._roi: Optional[Tuple[int, int, int, int]] = None
        self._roi_scale: float = _DEFAULT_ROI_SCALE
        self._roi_lock = threading.Lock()
        self._smooth_x: Optional[float] = None
        self._smooth_y: Optional[float] = None
        self._last_detected = False

    def set_roi(self, roi, scale=_DEFAULT_ROI_SCALE):
        with self._roi_lock:
            self._roi = roi
            self._roi_scale = max(1.0, scale)

    def submit_frame(self, frame: np.ndarray):
        now_ms = int(time.monotonic() * 1000)
        with self._frame_lock:
            self._pending_frame = frame
            self._pending_ts_ms = now_ms
        self._frame_event.set()

    def stop(self):
        self._running = False
        self._frame_event.set()
        self.wait(3000)

    def run(self):
        self._running = True
        BaseOptions           = mp.tasks.BaseOptions
        HandLandmarker        = mp.tasks.vision.HandLandmarker
        HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
        RunningMode           = mp.tasks.vision.RunningMode
        try:
            options = HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=self._model_path),
                running_mode=RunningMode.VIDEO,
                num_hands=1,
                min_hand_detection_confidence=_DETECTION_CONFIDENCE,
                min_hand_presence_confidence=_PRESENCE_CONFIDENCE,
                min_tracking_confidence=_TRACKING_CONFIDENCE,
            )
            landmarker = HandLandmarker.create_from_options(options)
            print('[HandTracker] Worker: HandLandmarker (VIDEO mode) ready')
        except Exception as exc:
            print(f'[HandTracker] Worker FATAL: {exc}')
            self._running = False
            return

        while self._running:
            self._frame_event.wait()
            self._frame_event.clear()
            if not self._running:
                break
            with self._frame_lock:
                frame = self._pending_frame
                ts_ms = self._pending_ts_ms
                self._pending_frame = None
            if frame is None:
                continue
            with self._roi_lock:
                roi   = self._roi
                scale = self._roi_scale
            full_h, full_w = frame.shape[:2]
            if roi is not None:
                x1, y1, x2, y2 = roi
                x1 = max(0, min(x1, full_w - 1))
                y1 = max(0, min(y1, full_h - 1))
                x2 = max(x1 + 1, min(x2, full_w))
                y2 = max(y1 + 1, min(y2, full_h))
                roi_w = x2 - x1
                roi_h = y2 - y1
                pf = frame[y1:y2, x1:x2]
                if scale > 1.01:
                    pf = cv2.resize(pf, (int(roi_w * scale), int(roi_h * scale)), interpolation=cv2.INTER_LINEAR)
                roi_origin = (x1, y1)
                roi_crop_w = roi_w
                roi_crop_h = roi_h
            else:
                pf = frame
                roi_origin = (0, 0)
                roi_crop_w = full_w
                roi_crop_h = full_h
            t0 = time.perf_counter()
            result = self._infer(landmarker, pf, ts_ms, full_w, full_h, roi_origin, roi_crop_w, roi_crop_h)
            result.processing_ms = (time.perf_counter() - t0) * 1000
            if result.hand_detected and not self._last_detected:
                print('[HandTracker] Hand detected')
            elif not result.hand_detected and self._last_detected:
                print('[HandTracker] Hand lost')
            self._last_detected = result.hand_detected
            self.result_ready.emit(result)

        try:
            landmarker.close()
        except Exception:
            pass
        print('[HandTracker] Worker: stopped')

    def _infer(self, landmarker, bgr_frame, ts_ms, full_w, full_h, roi_origin, roi_crop_w, roi_crop_h):
        result = HandTrackingResult()
        result.frame_width  = full_w
        result.frame_height = full_h
        try:
            rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            detection = landmarker.detect_for_video(mp_image, ts_ms)
            if not detection.hand_landmarks:
                self._smooth_x = None
                self._smooth_y = None
                return result
            landmarks = detection.hand_landmarks[0]
            result.hand_detected = True
            ox, oy = roi_origin
            def to_cam_norm(nx, ny):
                cx = (ox + nx * roi_crop_w) / full_w
                cy = (oy + ny * roi_crop_h) / full_h
                return max(0.0, min(1.0, cx)), max(0.0, min(1.0, cy))
            result.landmarks_norm = [to_cam_norm(lm.x, lm.y) for lm in landmarks]
            tip = landmarks[INDEX_FINGER_TIP]
            tcx, tcy = to_cam_norm(tip.x, tip.y)
            if self._smooth_x is None:
                self._smooth_x, self._smooth_y = tcx, tcy
            else:
                a = SMOOTHING_ALPHA
                self._smooth_x = a * tcx + (1.0 - a) * self._smooth_x
                self._smooth_y = a * tcy + (1.0 - a) * self._smooth_y
            result.index_tip_detected = True
            result.index_tip_x_norm   = self._smooth_x
            result.index_tip_y_norm   = self._smooth_y
            result.index_tip_x        = int(self._smooth_x * full_w)
            result.index_tip_y        = int(self._smooth_y * full_h)
        except Exception as exc:
            print(f'[HandTracker] Inference error: {exc}')
            self._smooth_x = None
            self._smooth_y = None
        return result


# ---------------------------------------------------------------------------
# Public HandTracker QObject
# ---------------------------------------------------------------------------

class HandTracker(QObject):
    """Public API for hand tracking. Manages HandTrackingWorkerThread.

    The UI thread is NEVER blocked by MediaPipe.
    All inference runs in the dedicated background worker thread.

    Usage:
        tracker = HandTracker(camera_manager)
        tracker.hand_result_updated.connect(my_slot)
        tracker.start()
        ...
        tracker.stop()
    """

    hand_result_updated = Signal(object)   # HandTrackingResult

    def __init__(self, camera_manager, parent=None):
        super().__init__(parent)
        self._camera_manager = camera_manager
        self._worker: Optional[HandTrackingWorkerThread] = None
        self._running = False
        self._last_result = HandTrackingResult()
        self._model_path: Optional[str] = None
        self._result_count = 0
        self._latency_log_interval = 150

    def start(self, model_path: str = None) -> bool:
        if self._running:
            return True
        if model_path:
            self._model_path = model_path
        else:
            root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            self._model_path = os.path.join(root, _DEFAULT_MODEL_RELPATH)
        if not os.path.isfile(self._model_path):
            print(f'[HandTracker] ERROR: Model not found: {self._model_path}')
            return False
        size_mb = os.path.getsize(self._model_path) / 1024 / 1024
        name = os.path.basename(self._model_path)
        print(f'[HandTracker] Model: {name} ({size_mb:.1f} MB)')
        print(f'[HandTracker] Config: detection={_DETECTION_CONFIDENCE} presence={_PRESENCE_CONFIDENCE} tracking={_TRACKING_CONFIDENCE} alpha={SMOOTHING_ALPHA}')
        self._worker = HandTrackingWorkerThread(self._model_path, self)
        self._worker.result_ready.connect(self._on_worker_result)
        self._worker.start()
        self._camera_manager.frame_received.connect(self._on_frame_received)
        self._running = True
        print('[HandTracker] MediaPipe HandLandmarker initialized (background thread, VIDEO mode)')
        return True

    def stop(self):
        if not self._running:
            return
        try:
            self._camera_manager.frame_received.disconnect(self._on_frame_received)
        except RuntimeError:
            pass
        if self._worker is not None:
            self._worker.stop()
            self._worker = None
        self._running = False
        print('[HandTracker] MediaPipe HandLandmarker stopped')

    def is_running(self) -> bool:
        return self._running

    def get_last_result(self) -> HandTrackingResult:
        return self._last_result

    def set_roi(self, roi, scale=_DEFAULT_ROI_SCALE):
        if self._worker is not None:
            self._worker.set_roi(roi, scale)

    def clear_roi(self):
        self.set_roi(None)

    @Slot(np.ndarray)
    def _on_frame_received(self, frame: np.ndarray):
        if self._running and self._worker is not None:
            self._worker.submit_frame(frame)

    @Slot(object)
    def _on_worker_result(self, result: HandTrackingResult):
        self._last_result = result
        self._result_count += 1
        if self._result_count % self._latency_log_interval == 0:
            ms = result.processing_ms
            hd = result.hand_detected
            print(f'[HandTracker] Periodic -- MediaPipe: {ms:.1f}ms hand={hd}')
        self.hand_result_updated.emit(result)
