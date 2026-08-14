# hand_tracker.py
"""
MediaPipe Hand Landmark Tracker for Interactive Tabletop System.

Wraps MediaPipe Tasks API HandLandmarker in a PySide6-compatible QObject.
Processes raw BGR camera frames, detects up to 1 hand, extracts the index
fingertip (landmark 8 = INDEX_FINGER_TIP), applies light exponential smoothing,
and emits a clean HandTrackingResult signal for downstream consumption.

Coordinate system:
    Camera-space pixels only.
    x_pixel = norm_x * frame_width
    y_pixel = norm_y * frame_height
    (0,0) = top-left corner of camera frame.
    No perspective correction, homography, or projector mapping.

Downstream consumers receive HandTrackingResult only — no MediaPipe internals exposed.
"""

import os
import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np

from PySide6.QtCore import QObject, Signal, Slot

import mediapipe as mp
from mediapipe.tasks.python.vision.hand_landmarker import HandLandmark, HandLandmarksConnections


# ── Constants ────────────────────────────────────────────────────────────────

# INDEX_FINGER_TIP = landmark index 8 in the 21-point hand model
INDEX_FINGER_TIP = HandLandmark.INDEX_FINGER_TIP.value  # == 8

# Hand connections for drawing the skeleton
HAND_CONNECTIONS = HandLandmarksConnections.HAND_CONNECTIONS  # frozenset of Connection pairs

# Smoothing factor for index fingertip coordinates (0 < alpha <= 1)
# Higher = more responsive, lower = smoother. 0.5 is a good balance.
SMOOTHING_ALPHA = 0.5

# Default model file path relative to project root
_DEFAULT_MODEL_RELPATH = os.path.join("models", "hand_landmarker.task")


# ── Result Data Model ─────────────────────────────────────────────────────────

@dataclass
class HandTrackingResult:
    """
    Clean result object carrying all hand tracking data for one processed frame.
    Downstream systems consume this — no MediaPipe types are exposed externally.
    """
    hand_detected: bool = False
    index_tip_detected: bool = False
    index_tip_x: int = 0               # camera-space pixel x
    index_tip_y: int = 0               # camera-space pixel y
    index_tip_x_norm: float = 0.0      # MediaPipe normalized [0..1]
    index_tip_y_norm: float = 0.0      # MediaPipe normalized [0..1]
    frame_width: int = 0
    frame_height: int = 0
    # All 21 normalized landmarks as (x_norm, y_norm) tuples, or [] if not detected
    landmarks_norm: List[Tuple[float, float]] = field(default_factory=list)


# ── Hand Tracker ──────────────────────────────────────────────────────────────

class HandTracker(QObject):
    """
    PySide6 QObject that wraps MediaPipe HandLandmarker (Tasks API).

    Usage:
        tracker = HandTracker(camera_manager)
        tracker.hand_result_updated.connect(my_slot)
        tracker.start()         # Initialize MediaPipe
        # Frames are fed automatically via camera_manager.frame_received signal
        tracker.stop()          # Release MediaPipe

    The tracker is connected to CameraManager.frame_received — every camera
    frame is automatically processed without a separate capture loop.
    """

    # Emitted every processed frame (even when no hand detected)
    hand_result_updated = Signal(object)   # HandTrackingResult

    def __init__(self, camera_manager, parent=None):
        super().__init__(parent)
        self._camera_manager = camera_manager
        self._landmarker: Optional[object] = None          # mp HandLandmarker instance
        self._running = False
        self._last_detected = False                        # for "detected/lost" log throttling
        self._last_result = HandTrackingResult()           # last emitted result
        self._smooth_x: Optional[float] = None            # smoothed index tip x_norm
        self._smooth_y: Optional[float] = None            # smoothed index tip y_norm
        self._model_path: Optional[str] = None

    # ── Public API ───────────────────────────────────────────────────────────

    def start(self, model_path: str = None) -> bool:
        """
        Initialize the MediaPipe HandLandmarker and begin processing frames.
        Returns True on success, False if model file not found or init fails.
        """
        if self._running:
            return True

        # Resolve model path
        if model_path:
            self._model_path = model_path
        else:
            # Resolve relative to project root (parent of src/)
            project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            self._model_path = os.path.join(project_root, _DEFAULT_MODEL_RELPATH)

        if not os.path.isfile(self._model_path):
            print(f"[HandTracker] ERROR: Model file not found: {self._model_path}")
            print("[HandTracker] Download from: https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task")
            return False

        try:
            BaseOptions = mp.tasks.BaseOptions
            HandLandmarker = mp.tasks.vision.HandLandmarker
            HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
            RunningMode = mp.tasks.vision.RunningMode

            options = HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=self._model_path),
                running_mode=RunningMode.IMAGE,
                num_hands=1,
                min_hand_detection_confidence=0.5,
                min_hand_presence_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            self._landmarker = HandLandmarker.create_from_options(options)
            self._running = True

            # Connect to camera frame signal
            self._camera_manager.frame_received.connect(self._on_frame_received)

            print("[HandTracker] MediaPipe HandLandmarker initialized")
            return True

        except Exception as exc:
            print(f"[HandTracker] ERROR during initialization: {exc}")
            self._landmarker = None
            self._running = False
            return False

    def stop(self):
        """Release the MediaPipe HandLandmarker and disconnect from camera."""
        if not self._running:
            return

        # Disconnect from camera
        try:
            self._camera_manager.frame_received.disconnect(self._on_frame_received)
        except RuntimeError:
            pass  # Already disconnected

        # Close MediaPipe
        if self._landmarker is not None:
            try:
                self._landmarker.close()
            except Exception:
                pass
            self._landmarker = None

        self._running = False
        self._smooth_x = None
        self._smooth_y = None
        print("[HandTracker] MediaPipe HandLandmarker stopped")

    def is_running(self) -> bool:
        return self._running

    def get_last_result(self) -> HandTrackingResult:
        return self._last_result

    # ── Frame Processing ─────────────────────────────────────────────────────

    @Slot(np.ndarray)
    def _on_frame_received(self, frame: np.ndarray):
        """Slot connected to CameraManager.frame_received. Processes each BGR frame."""
        if not self._running or self._landmarker is None:
            return

        result = self._process_frame(frame)
        self._last_result = result

        # Log state changes only (not every frame)
        if result.hand_detected and not self._last_detected:
            print("[HandTracker] Hand detected")
        elif not result.hand_detected and self._last_detected:
            print("[HandTracker] Hand lost")
        self._last_detected = result.hand_detected

        self.hand_result_updated.emit(result)

    def _process_frame(self, bgr_frame: np.ndarray) -> HandTrackingResult:
        """
        Run MediaPipe inference on one BGR frame.
        Returns a HandTrackingResult with camera-space coordinates.
        """
        result = HandTrackingResult()
        h, w = bgr_frame.shape[:2]
        result.frame_width = w
        result.frame_height = h

        try:
            # MediaPipe expects RGB; OpenCV gives BGR
            rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)

            # Wrap in MediaPipe Image
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

            # Run inference
            detection = self._landmarker.detect(mp_image)

            if not detection.hand_landmarks or len(detection.hand_landmarks) == 0:
                # No hand detected — reset smoothing
                self._smooth_x = None
                self._smooth_y = None
                return result

            # Use first detected hand only
            landmarks = detection.hand_landmarks[0]
            result.hand_detected = True
            result.landmarks_norm = [(lm.x, lm.y) for lm in landmarks]

            # Extract INDEX_FINGER_TIP (landmark 8)
            tip = landmarks[INDEX_FINGER_TIP]
            x_norm = tip.x
            y_norm = tip.y

            # Apply light exponential smoothing on normalized coords
            if self._smooth_x is None:
                # First detection — no smoothing yet
                self._smooth_x = x_norm
                self._smooth_y = y_norm
            else:
                self._smooth_x = SMOOTHING_ALPHA * x_norm + (1.0 - SMOOTHING_ALPHA) * self._smooth_x
                self._smooth_y = SMOOTHING_ALPHA * y_norm + (1.0 - SMOOTHING_ALPHA) * self._smooth_y

            # Convert smoothed normalized coords to pixel coords
            result.index_tip_detected = True
            result.index_tip_x_norm = self._smooth_x
            result.index_tip_y_norm = self._smooth_y
            result.index_tip_x = int(self._smooth_x * w)
            result.index_tip_y = int(self._smooth_y * h)

        except Exception as exc:
            # Do not crash the UI thread — silently emit empty result
            print(f"[HandTracker] Frame processing error: {exc}")
            result.hand_detected = False
            self._smooth_x = None
            self._smooth_y = None

        return result
