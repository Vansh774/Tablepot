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
import math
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

# Named landmarks
WRIST = HandLandmark.WRIST.value                        # 0
THUMB_CMC = HandLandmark.THUMB_CMC.value                # 1
THUMB_MCP = HandLandmark.THUMB_MCP.value                # 2
THUMB_IP = HandLandmark.THUMB_IP.value                  # 3
THUMB_TIP = HandLandmark.THUMB_TIP.value                # 4

INDEX_FINGER_MCP = HandLandmark.INDEX_FINGER_MCP.value  # 5
INDEX_FINGER_PIP = HandLandmark.INDEX_FINGER_PIP.value  # 6
INDEX_FINGER_DIP = HandLandmark.INDEX_FINGER_DIP.value  # 7
INDEX_FINGER_TIP = HandLandmark.INDEX_FINGER_TIP.value  # 8

MIDDLE_FINGER_MCP = HandLandmark.MIDDLE_FINGER_MCP.value # 9
MIDDLE_FINGER_PIP = HandLandmark.MIDDLE_FINGER_PIP.value # 10
MIDDLE_FINGER_DIP = HandLandmark.MIDDLE_FINGER_DIP.value # 11
MIDDLE_FINGER_TIP = HandLandmark.MIDDLE_FINGER_TIP.value # 12

RING_FINGER_MCP = HandLandmark.RING_FINGER_MCP.value    # 13
RING_FINGER_PIP = HandLandmark.RING_FINGER_PIP.value    # 14
RING_FINGER_DIP = HandLandmark.RING_FINGER_DIP.value    # 15
RING_FINGER_TIP = HandLandmark.RING_FINGER_TIP.value    # 16

PINKY_MCP = HandLandmark.PINKY_MCP.value                # 17
PINKY_PIP = HandLandmark.PINKY_PIP.value                # 18
PINKY_DIP = HandLandmark.PINKY_DIP.value                # 19
PINKY_TIP = HandLandmark.PINKY_TIP.value                # 20

HAND_CONNECTIONS = HandLandmarksConnections.HAND_CONNECTIONS

# Index Extension & Pointer Mode Parameters (Task 9.5 & 9.7):
INDEX_EXTENSION_PIP_MIN_DEG = 135.0  # Minimum interior angle at PIP joint (degrees) for extended finger
INDEX_EXTENSION_DIP_MIN_DEG = 130.0  # Minimum interior angle at DIP joint (degrees) for extended finger
INDEX_EXTENSION_DIST_RATIO_MIN = 1.20 # Ratio of dist(MCP, TIP) to dist(MCP, PIP)
INDEX_ACTIVATION_FRAMES = 3          # 3-frame activation hysteresis (~200ms at 15 FPS)
INDEX_DEACTIVATION_FRAMES = 3        # 3-frame deactivation hysteresis (~200ms)

# Fingertip Jitter Stabilization & Outlier Rejection Parameters (Tasks 9.4 & 9.7):
# Stage 1: Median filter buffer window (rejects isolated landmark detector spikes)
MEDIAN_FILTER_WINDOW = 3

# Camera-space stationary deadzone (in camera pixels at 1280x720)
# If landmark variation is within this radius, stabilized position is locked.
STATIONARY_DEADZONE_PX = 3.0

# Stationary speed threshold for stationary state detection (camera px/frame)
STATIONARY_SPEED_THRESHOLD_PX = 3.5

# Velocity-Adaptive Outlier Gate Parameters (Task 9.7):
MIN_OUTLIER_GATE_PX = 60.0           # Minimum jump rejection threshold when stationary (~4.6% camera width)
BASE_OUTLIER_GATE_PX = 60.0          # Base gate radius
VELOCITY_GATE_MULTIPLIER = 3.5       # Dynamic expansion multiplier per px/frame of velocity
CANDIDATE_CONFIRM_FRAMES = 2         # Consecutive frames required to confirm genuine large jump
CANDIDATE_MATCH_RADIUS_PX = 30.0     # Maximum distance to match consecutive candidate frames

# Smoothing alphas:
# - Stationary/slow motion: alpha=0.25 yields steady convergence and zero micro-jitter
# - Fast motion: alpha=0.85 delivers near-instant response with minimal lag
SMOOTHING_ALPHA_STATIONARY = 0.25
SMOOTHING_ALPHA_SLOW = 0.35
SMOOTHING_ALPHA_FAST = 0.85
SMOOTHING_ALPHA = 0.65  # backward-compatibility alias

# Speed ramp span (in camera pixels/frame) for continuous alpha transition
SPEED_RAMP_SPAN_PX = 25.0

# Grace extrapolation velocity threshold (in camera pixels/frame)
# Hands moving below this velocity freeze in place during grace rather than drifting.
GRACE_EXTRAPOLATION_MIN_VELOCITY_PX = 2.5

# Transient detection miss grace period (in milliseconds)
# Covers 1-2 missed frames during fast motion blur or bubble occlusion.
HAND_LOSS_GRACE_MS = 100

_DEFAULT_MODEL_RELPATH = os.path.join('models', 'hand_landmarker.task')

# Confidence thresholds tuned for high tracking stability and fast recovery
_DETECTION_CONFIDENCE = 0.45
_PRESENCE_CONFIDENCE  = 0.40
_TRACKING_CONFIDENCE  = 0.40

# Default ROI upscale factor when an ROI is set
_DEFAULT_ROI_SCALE = 1.5

# Tone curve LUT for highlight suppression & skin midtone enhancement
_HIGHLIGHT_LUT = np.zeros(256, dtype=np.uint8)
for _i in range(256):
    _n = _i / 255.0
    if _n > 0.72:
        _val = 0.72 + (_n - 0.72) * 0.60  # compress blown-out projector highlights
    else:
        _val = np.power(_n, 0.90)          # boost subtle skin midtones
    _HIGHLIGHT_LUT[_i] = np.clip(_val * 255.0, 0, 255).astype(np.uint8)

_SHARP_KERNEL = np.array([[0, -0.22, 0], [-0.22, 1.88, -0.22], [0, -0.22, 0]], dtype=np.float32)


# ---------------------------------------------------------------------------
# Geometry Helpers (Rotation-Invariant Joint Angles & Quality Scoring)
# ---------------------------------------------------------------------------

def compute_joint_angle_deg(
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    p3: Tuple[float, float]
) -> float:
    """Compute interior angle at joint p2 between (p1 - p2) and (p3 - p2) in degrees."""
    v1 = (p1[0] - p2[0], p1[1] - p2[1])
    v2 = (p3[0] - p2[0], p3[1] - p2[1])
    len1 = (v1[0] * v1[0] + v1[1] * v1[1]) ** 0.5
    len2 = (v2[0] * v2[0] + v2[1] * v2[1]) ** 0.5
    if len1 < 1e-7 or len2 < 1e-7:
        return 180.0
    dot = v1[0] * v2[0] + v1[1] * v2[1]
    cos_val = max(-1.0, min(1.0, dot / (len1 * len2)))
    return math.degrees(math.acos(cos_val))


def is_finger_extended_posture(
    landmarks_norm: List[Tuple[float, float]],
    mcp_idx: int,
    pip_idx: int,
    dip_idx: int,
    tip_idx: int,
    wrist_idx: int = WRIST,
    pip_min_deg: float = INDEX_EXTENSION_PIP_MIN_DEG,
    dip_min_deg: float = INDEX_EXTENSION_DIP_MIN_DEG,
    dist_ratio_min: float = INDEX_EXTENSION_DIST_RATIO_MIN
) -> Tuple[bool, float, float]:
    """Check if a finger is extended using rotation-invariant joint angles and bone proportions."""
    if len(landmarks_norm) <= max(mcp_idx, pip_idx, dip_idx, tip_idx):
        return False, 0.0, 0.0

    mcp = landmarks_norm[mcp_idx]
    pip = landmarks_norm[pip_idx]
    dip = landmarks_norm[dip_idx]
    tip = landmarks_norm[tip_idx]

    pip_angle = compute_joint_angle_deg(mcp, pip, dip)
    dip_angle = compute_joint_angle_deg(pip, dip, tip)

    dist_mcp_tip = ((mcp[0] - tip[0])**2 + (mcp[1] - tip[1])**2) ** 0.5
    dist_mcp_pip = ((mcp[0] - pip[0])**2 + (mcp[1] - pip[1])**2) ** 0.5
    dist_ratio = (dist_mcp_tip / dist_mcp_pip) if dist_mcp_pip > 1e-6 else 0.0

    # Wrist check with partial-hand fallback
    wrist_ok = True
    if len(landmarks_norm) > wrist_idx and wrist_idx >= 0:
        wrist = landmarks_norm[wrist_idx]
        dist_wrist_tip = ((wrist[0] - tip[0])**2 + (wrist[1] - tip[1])**2) ** 0.5
        dist_wrist_pip = ((wrist[0] - pip[0])**2 + (wrist[1] - pip[1])**2) ** 0.5
        wrist_ok = (dist_wrist_tip > dist_wrist_pip * 0.90)

    is_extended = (
        pip_angle >= pip_min_deg and
        dip_angle >= dip_min_deg and
        dist_ratio >= dist_ratio_min and
        wrist_ok
    )
    return is_extended, pip_angle, dip_angle


def compute_index_quality(
    lms_norm: List[Tuple[float, float]],
    pip_deg: float,
    dip_deg: float,
    bw_px: int,
    bh_px: int,
    delta_px: float = 0.0
) -> float:
    """Computes a normalized quality score (0.0 to 1.0) for index landmark detection."""
    if len(lms_norm) <= max(INDEX_FINGER_MCP, INDEX_FINGER_PIP, INDEX_FINGER_DIP, INDEX_FINGER_TIP):
        return 0.0

    # 1. Joint Angle Quality (0.0 to 0.4)
    pip_score = max(0.0, min(1.0, (pip_deg - 90.0) / 60.0))
    dip_score = max(0.0, min(1.0, (dip_deg - 85.0) / 60.0))
    angle_quality = 0.20 * pip_score + 0.20 * dip_score

    # 2. Bone Proportion Plausibility (0.0 to 0.3)
    mcp = lms_norm[INDEX_FINGER_MCP]
    pip = lms_norm[INDEX_FINGER_PIP]
    dip = lms_norm[INDEX_FINGER_DIP]
    tip = lms_norm[INDEX_FINGER_TIP]

    d_mcp_pip = ((mcp[0] - pip[0])**2 + (mcp[1] - pip[1])**2)**0.5
    d_pip_dip = ((pip[0] - dip[0])**2 + (pip[1] - dip[1])**2)**0.5
    d_dip_tip = ((dip[0] - tip[0])**2 + (dip[1] - tip[1])**2)**0.5

    bone_quality = 0.0
    if d_mcp_pip > 1e-6 and d_pip_dip > 1e-6 and d_dip_tip > 1e-6:
        ratio1 = d_mcp_pip / d_pip_dip
        ratio2 = d_pip_dip / d_dip_tip
        if 0.7 <= ratio1 <= 2.6 and 0.6 <= ratio2 <= 2.4:
            bone_quality = 0.30
        elif 0.4 <= ratio1 <= 3.5 and 0.4 <= ratio2 <= 3.2:
            bone_quality = 0.15

    # 3. Bounding Box & Scale Plausibility (0.0 to 0.2)
    bbox_quality = 0.0
    if bw_px >= 35 and bh_px >= 35:
        bbox_quality = 0.20
    elif bw_px >= 20 and bh_px >= 20:
        bbox_quality = 0.10

    # 4. Movement Continuity (0.0 to 0.1)
    move_quality = 0.10 if delta_px < 40.0 else (0.05 if delta_px < 80.0 else 0.0)

    total_quality = angle_quality + bone_quality + bbox_quality + move_quality
    return round(max(0.0, min(1.0, total_quality)), 2)


# ---------------------------------------------------------------------------
# Result Data Model
# ---------------------------------------------------------------------------

@dataclass
class HandTrackingResult:
    """Clean result for one processed frame. No MediaPipe types exposed."""
    hand_detected: bool = False
    index_tip_detected: bool = False
    index_pointer_active: bool = False    # True ONLY when index is actively extended & controlling pointer
    pointer_state: str = "NO_HAND"        # "NO_HAND", "INDEX_INACTIVE", "INDEX_ACTIVE", "INDEX_CANDIDATE", "INDEX_GRACE"
    index_extended: bool = False
    middle_extended: bool = False
    ring_extended: bool = False
    pinky_extended: bool = False
    thumb_extended: bool = False
    index_pip_angle_deg: float = 0.0
    index_dip_angle_deg: float = 0.0
    quality: float = 0.0                  # Quality score 0.0 to 1.0 (Task 9.7)
    is_outlier: bool = False              # True when raw measurement was rejected by outlier gate
    is_candidate: bool = False            # True when a large jump is under confirmation
    candidate_count: int = 0              # Consecutive candidate confirmation frames
    velocity_px: float = 0.0              # Estimated fingertip velocity (camera px/frame)
    delta_px: float = 0.0                 # Raw displacement from previous stable point (camera px)
    index_tip_x: int = 0
    index_tip_y: int = 0
    index_tip_x_norm: float = 0.0
    index_tip_y_norm: float = 0.0
    raw_tip_x: int = 0
    raw_tip_y: int = 0
    raw_tip_x_norm: float = 0.0
    raw_tip_y_norm: float = 0.0
    raw_delta_x: float = 0.0
    raw_delta_y: float = 0.0
    stable_delta_x: float = 0.0
    stable_delta_y: float = 0.0
    filter_mode: str = "STATIONARY"       # "STATIONARY" or "MOVING"
    filter_alpha: float = SMOOTHING_ALPHA_STATIONARY
    frame_width: int = 0
    frame_height: int = 0
    landmarks_norm: List[Tuple[float, float]] = field(default_factory=list)
    processing_ms: float = 0.0
    preprocessing_ms: float = 0.0
    preprocessing_mode: str = "ENHANCED"  # "ORIGINAL" or "ENHANCED"
    tracking_state: str = "LOST"          # "ACTIVE", "GRACE", "LOST"
    is_grace_frame: bool = False
    miss_count: int = 0
    landmark_quality: str = "LOST"        # "GOOD", "WEAK", "LOST"
    hand_bbox: Tuple[int, int, int, int] = (0, 0, 0, 0) # (x, y, w, h) in camera px
    hand_bbox_w: int = 0
    hand_bbox_h: int = 0
    roi_origin: Tuple[int, int] = (0, 0)
    roi_size: Tuple[int, int] = (0, 0)
    roi_tip_norm: Tuple[float, float] = (0.0, 0.0)
    roi_tip_px: Tuple[int, int] = (0, 0)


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
        self._last_video_ts_ms: int = 0
        self._frame_lock = threading.Lock()
        self._frame_event = threading.Event()
        self._roi: Optional[Tuple[int, int, int, int]] = None
        self._roi_scale: float = _DEFAULT_ROI_SCALE
        self._roi_lock = threading.Lock()
        self._preprocessing_mode: str = "ENHANCED"  # "ORIGINAL" or "ENHANCED"
        self._smooth_x: Optional[float] = None
        self._smooth_y: Optional[float] = None
        self._anchor_norm: Optional[Tuple[float, float]] = None
        self._is_locked: bool = True
        self._raw_history: List[Tuple[float, float]] = []  # Ring buffer for Stage 1 median filter
        self._prev_raw_norm: Optional[Tuple[float, float]] = None
        self._prev_smooth_norm: Optional[Tuple[float, float]] = None
        self._filter_mode: str = "STATIONARY"
        self._filter_alpha: float = SMOOTHING_ALPHA_STATIONARY
        self._stationary_counter: int = 0
        self._last_valid_ts_ms: int = 0
        self._last_valid_tip_norm: Optional[Tuple[float, float]] = None
        self._last_valid_lms_norm: Optional[List[Tuple[float, float]]] = None
        self._last_valid_bbox: Tuple[int, int, int, int] = (0, 0, 0, 0)
        self._velocity_x: float = 0.0
        self._velocity_y: float = 0.0
        self._miss_count: int = 0
        self._last_detected = False
        # Index Pointer Mode Hysteresis (Task 9.5)
        self._index_active_counter: int = 0
        self._index_inactive_counter: int = 0
        self._index_pointer_active: bool = False
        # Velocity-Adaptive Outlier Gate & Jump Confirmation (Task 9.7)
        self._candidate_norm: Optional[Tuple[float, float]] = None
        self._candidate_count: int = 0

    def set_roi(self, roi: Optional[Tuple[int, int, int, int]], scale: float = _DEFAULT_ROI_SCALE):
        with self._roi_lock:
            self._roi = roi
            self._roi_scale = max(1.0, scale)

    def get_roi(self) -> Optional[Tuple[int, int, int, int]]:
        with self._roi_lock:
            return self._roi

    def set_preprocessing_mode(self, mode: str):
        self._preprocessing_mode = "ENHANCED" if mode.upper() == "ENHANCED" else "ORIGINAL"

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

            # Ensure strictly monotonically increasing timestamp for MediaPipe VIDEO mode
            if ts_ms <= self._last_video_ts_ms:
                ts_ms = self._last_video_ts_ms + 1
            self._last_video_ts_ms = ts_ms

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

            # ── Preprocessing Pipeline (Original vs Enhanced) ──
            t_prep0 = time.perf_counter()
            if self._preprocessing_mode == "ENHANCED" and pf is not None:
                try:
                    # 1. Convert to RGB
                    rgb = cv2.cvtColor(pf, cv2.COLOR_BGR2RGB)
                    # 2. Tone curve LUT for highlight suppression & skin midtone boost
                    rgb_comp = cv2.LUT(rgb, _HIGHLIGHT_LUT)
                    # 3. Fast 3x3 sharpening filter for palm/finger boundaries
                    rgb_ready = cv2.filter2D(rgb_comp, -1, _SHARP_KERNEL)
                except Exception:
                    rgb_ready = cv2.cvtColor(pf, cv2.COLOR_BGR2RGB)
            else:
                rgb_ready = cv2.cvtColor(pf, cv2.COLOR_BGR2RGB)
            prep_ms = (time.perf_counter() - t_prep0) * 1000.0

            t0 = time.perf_counter()
            result = self._infer(landmarker, rgb_ready, ts_ms, full_w, full_h, roi_origin, roi_crop_w, roi_crop_h)
            result.processing_ms = (time.perf_counter() - t0) * 1000.0
            result.preprocessing_ms = prep_ms
            result.preprocessing_mode = self._preprocessing_mode

            if result.hand_detected and not self._last_detected:
                print(f'[HandTracker] Hand detected ({result.tracking_state}, {result.landmark_quality}) [{result.preprocessing_mode}]')
            elif not result.hand_detected and self._last_detected:
                print('[HandTracker] Hand lost')
            self._last_detected = result.hand_detected
            self.result_ready.emit(result)

        try:
            landmarker.close()
        except Exception:
            pass
        print('[HandTracker] Worker: stopped')

    def _infer(self, landmarker, rgb_frame, ts_ms, full_w, full_h, roi_origin, roi_crop_w, roi_crop_h):
        result = HandTrackingResult()
        result.frame_width  = full_w
        result.frame_height = full_h
        try:
            if hasattr(landmarker, 'detect_for_video') and rgb_frame is not None:
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                detection = landmarker.detect_for_video(mp_image, ts_ms)
            else:
                detection = landmarker

            if detection and hasattr(detection, 'hand_landmarks') and detection.hand_landmarks:
                # ── 1. ACTIVE VALID DETECTION ─────────────────────────────────
                landmarks = detection.hand_landmarks[0]
                self._miss_count = 0
                self._last_valid_ts_ms = ts_ms

                ox, oy = roi_origin
                def to_cam_norm(nx, ny):
                    cx = (ox + nx * roi_crop_w) / full_w
                    cy = (oy + ny * roi_crop_h) / full_h
                    return max(0.0, min(1.0, cx)), max(0.0, min(1.0, cy))

                lms_norm = [to_cam_norm(lm.x, lm.y) for lm in landmarks]
                result.landmarks_norm = lms_norm

                # Compute bounding box in full camera pixels
                all_cx = [lm[0] * full_w for lm in lms_norm]
                all_cy = [lm[1] * full_h for lm in lms_norm]
                bx_min, bx_max = min(all_cx), max(all_cx)
                by_min, by_max = min(all_cy), max(all_cy)
                bw = int(bx_max - bx_min)
                bh = int(by_max - by_min)
                result.hand_bbox = (int(bx_min), int(by_min), bw, bh)
                result.hand_bbox_w = bw
                result.hand_bbox_h = bh
                self._last_valid_bbox = result.hand_bbox

                tip = landmarks[INDEX_FINGER_TIP]
                tcx, tcy = to_cam_norm(tip.x, tip.y)

                result.roi_origin = roi_origin
                result.roi_size = (roi_crop_w, roi_crop_h)
                result.roi_tip_norm = (float(tip.x), float(tip.y))
                result.roi_tip_px = (int(tip.x * roi_crop_w), int(tip.y * roi_crop_h))

                # Raw coordinates and deltas (camera space)
                raw_px = int(tcx * full_w)
                raw_py = int(tcy * full_h)
                result.raw_tip_x_norm = tcx
                result.raw_tip_y_norm = tcy
                result.raw_tip_x = raw_px
                result.raw_tip_y = raw_py

                if self._prev_raw_norm is not None:
                    raw_dx = (tcx - self._prev_raw_norm[0]) * full_w
                    raw_dy = (tcy - self._prev_raw_norm[1]) * full_h
                    raw_speed_px = (raw_dx * raw_dx + raw_dy * raw_dy) ** 0.5
                else:
                    raw_dx = 0.0
                    raw_dy = 0.0
                    raw_speed_px = 0.0
                result.raw_delta_x = raw_dx
                result.raw_delta_y = raw_dy
                self._prev_raw_norm = (tcx, tcy)

                # Anatomical sanity check on index finger joints
                mcp = to_cam_norm(landmarks[INDEX_FINGER_MCP].x, landmarks[INDEX_FINGER_MCP].y)
                pip = to_cam_norm(landmarks[INDEX_FINGER_PIP].x, landmarks[INDEX_FINGER_PIP].y)
                dip = to_cam_norm(landmarks[INDEX_FINGER_DIP].x, landmarks[INDEX_FINGER_DIP].y)
                d_mcp_pip = ((mcp[0]-pip[0])**2 + (mcp[1]-pip[1])**2)**0.5
                d_pip_dip = ((pip[0]-dip[0])**2 + (pip[1]-dip[1])**2)**0.5
                d_dip_tip = ((dip[0]-tcx)**2 + (dip[1]-tcy)**2)**0.5

                if d_mcp_pip > 0 and d_pip_dip > 0 and d_dip_tip > 0 and bw >= 35 and bh >= 35:
                    result.landmark_quality = "GOOD"
                elif bw >= 20 and bh >= 20:
                    result.landmark_quality = "WEAK"
                else:
                    result.landmark_quality = "WEAK"

                # ── Posture & Finger Extension Classification (Task 9.5 & 9.7) ──
                idx_ext, idx_pip_deg, idx_dip_deg = is_finger_extended_posture(
                    lms_norm, INDEX_FINGER_MCP, INDEX_FINGER_PIP, INDEX_FINGER_DIP, INDEX_FINGER_TIP, WRIST,
                    pip_min_deg=INDEX_EXTENSION_PIP_MIN_DEG, dip_min_deg=INDEX_EXTENSION_DIP_MIN_DEG,
                    dist_ratio_min=INDEX_EXTENSION_DIST_RATIO_MIN
                )
                mid_ext, _, _ = is_finger_extended_posture(
                    lms_norm, MIDDLE_FINGER_MCP, MIDDLE_FINGER_PIP, MIDDLE_FINGER_DIP, MIDDLE_FINGER_TIP, WRIST,
                    pip_min_deg=130.0, dip_min_deg=125.0, dist_ratio_min=1.15
                )
                rng_ext, _, _ = is_finger_extended_posture(
                    lms_norm, RING_FINGER_MCP, RING_FINGER_PIP, RING_FINGER_DIP, RING_FINGER_TIP, WRIST,
                    pip_min_deg=130.0, dip_min_deg=125.0, dist_ratio_min=1.15
                )
                pnk_ext, _, _ = is_finger_extended_posture(
                    lms_norm, PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP, WRIST,
                    pip_min_deg=125.0, dip_min_deg=120.0, dist_ratio_min=1.15
                )

                # Thumb extension check
                thumb_ip_deg = compute_joint_angle_deg(lms_norm[THUMB_MCP], lms_norm[THUMB_IP], lms_norm[THUMB_TIP])
                d_w_ttip = ((lms_norm[WRIST][0]-lms_norm[THUMB_TIP][0])**2 + (lms_norm[WRIST][1]-lms_norm[THUMB_TIP][1])**2)**0.5
                d_w_tmcp = ((lms_norm[WRIST][0]-lms_norm[THUMB_MCP][0])**2 + (lms_norm[WRIST][1]-lms_norm[THUMB_MCP][1])**2)**0.5
                thb_ext = (thumb_ip_deg >= 135.0 and d_w_ttip > d_w_tmcp * 1.1)

                result.index_extended = idx_ext
                result.middle_extended = mid_ext
                result.ring_extended = rng_ext
                result.pinky_extended = pnk_ext
                result.thumb_extended = thb_ext
                result.index_pip_angle_deg = idx_pip_deg
                result.index_dip_angle_deg = idx_dip_deg

                # Temporal Hysteresis for Index Pointer State
                if idx_ext:
                    self._index_active_counter += 1
                    self._index_inactive_counter = 0
                    if self._index_active_counter >= INDEX_ACTIVATION_FRAMES:
                        self._index_pointer_active = True
                else:
                    self._index_inactive_counter += 1
                    self._index_active_counter = 0
                    if self._index_inactive_counter >= INDEX_DEACTIVATION_FRAMES:
                        self._index_pointer_active = False

                result.index_pointer_active = self._index_pointer_active

                # ── Jump Distance & Outlier Gate Evaluation (Task 9.7) ────────
                if self._smooth_x is not None and self._smooth_y is not None:
                    pred_x = self._smooth_x + self._velocity_x
                    pred_y = self._smooth_y + self._velocity_y
                    res_dx_px = (tcx - pred_x) * full_w
                    res_dy_px = (tcy - pred_y) * full_h
                    residual_dist_px = (res_dx_px * res_dx_px + res_dy_px * res_dy_px) ** 0.5

                    jump_dx_px = (tcx - self._smooth_x) * full_w
                    jump_dy_px = (tcy - self._smooth_y) * full_h
                    jump_dist_px = (jump_dx_px * jump_dx_px + jump_dy_px * jump_dy_px) ** 0.5
                else:
                    residual_dist_px = 0.0
                    jump_dist_px = 0.0

                current_vel_px = ((self._velocity_x * full_w)**2 + (self._velocity_y * full_h)**2) ** 0.5
                gate_radius_px = max(MIN_OUTLIER_GATE_PX, BASE_OUTLIER_GATE_PX + VELOCITY_GATE_MULTIPLIER * current_vel_px)

                # Compute Normalized Index Quality Score (0.0 - 1.0)
                quality_val = compute_index_quality(lms_norm, idx_pip_deg, idx_dip_deg, bw, bh, jump_dist_px)
                result.quality = quality_val
                result.velocity_px = round(current_vel_px, 1)
                result.delta_px = round(jump_dist_px, 1)

                is_outlier = False
                is_candidate = False

                if self._smooth_x is not None and residual_dist_px > gate_radius_px and jump_dist_px > MIN_OUTLIER_GATE_PX:
                    # Large jump detected (e.g. over bright projected bubble or genuine target hop)
                    if self._candidate_norm is not None:
                        cand_diff_px = ((tcx - self._candidate_norm[0])**2 * full_w**2 + (tcy - self._candidate_norm[1])**2 * full_h**2) ** 0.5
                        # Allow matching either nearby stationary landing OR continuous directional motion
                        cand_step_dx = (tcx - self._candidate_norm[0]) * full_w
                        cand_step_dy = (tcy - self._candidate_norm[1]) * full_h
                        prev_jump_dx = (self._candidate_norm[0] - self._smooth_x) * full_w
                        prev_jump_dy = (self._candidate_norm[1] - self._smooth_y) * full_h
                        is_same_direction = (cand_step_dx * prev_jump_dx + cand_step_dy * prev_jump_dy) > 0

                        if cand_diff_px <= CANDIDATE_MATCH_RADIUS_PX or (is_same_direction and cand_diff_px <= 1.2 * jump_dist_px):
                            self._candidate_count += 1
                            if self._candidate_count >= CANDIDATE_CONFIRM_FRAMES:
                                # Confirmed genuine large real movement! Accept candidate
                                self._smooth_x = tcx
                                self._smooth_y = tcy
                                self._anchor_norm = (tcx, tcy)
                                self._raw_history = [(tcx, tcy)]
                                self._velocity_x = (tcx - self._candidate_norm[0])
                                self._velocity_y = (tcy - self._candidate_norm[1])
                                self._candidate_norm = None
                                self._candidate_count = 0
                                is_outlier = False
                                is_candidate = False
                            else:
                                self._candidate_norm = (tcx, tcy)
                                is_candidate = True
                                is_outlier = True
                        else:
                            # New candidate location
                            self._candidate_norm = (tcx, tcy)
                            self._candidate_count = 1
                            is_candidate = True
                            is_outlier = True
                    else:
                        self._candidate_norm = (tcx, tcy)
                        self._candidate_count = 1
                        is_candidate = True
                        is_outlier = True
                else:
                    # Inside dynamic outlier gate
                    self._candidate_norm = None
                    self._candidate_count = 0
                    is_outlier = False
                    is_candidate = False

                result.is_outlier = is_outlier
                result.is_candidate = is_candidate
                result.candidate_count = self._candidate_count

                if is_candidate:
                    result.pointer_state = "INDEX_CANDIDATE"
                elif self._index_pointer_active:
                    result.pointer_state = "INDEX_ACTIVE"
                else:
                    result.pointer_state = "INDEX_INACTIVE"

                if is_outlier:
                    # ── REJECT OUTLIER: Hold last stable position, zero noise ─
                    result.index_tip_detected = True
                    result.hand_detected      = True
                    result.index_tip_x_norm   = self._smooth_x
                    result.index_tip_y_norm   = self._smooth_y
                    result.index_tip_x        = int(self._smooth_x * full_w)
                    result.index_tip_y        = int(self._smooth_y * full_h)
                    result.stable_delta_x     = 0.0
                    result.stable_delta_y     = 0.0
                    result.filter_mode        = "OUTLIER_HOLD"
                    result.filter_alpha       = 0.0
                    result.tracking_state     = "ACTIVE"
                    result.is_grace_frame     = False
                    result.miss_count         = 0
                    self._last_valid_ts_ms    = ts_ms
                else:
                    # ── STAGE 1: Small Median Filter (Reject isolated spikes) ────
                    self._raw_history.append((tcx, tcy))
                    if len(self._raw_history) > MEDIAN_FILTER_WINDOW:
                        self._raw_history.pop(0)

                    if len(self._raw_history) >= 3:
                        xs = sorted([pt[0] for pt in self._raw_history])
                        ys = sorted([pt[1] for pt in self._raw_history])
                        stage1_x = xs[1]
                        stage1_y = ys[1]
                    else:
                        stage1_x = tcx
                        stage1_y = tcy

                    # ── STAGE 2: Camera-Space Deadzone & Adaptive Smoothing ──────
                    if self._smooth_x is None or self._smooth_y is None:
                        self._smooth_x = stage1_x
                        self._smooth_y = stage1_y
                        self._anchor_norm = (stage1_x, stage1_y)
                        self._prev_smooth_norm = (stage1_x, stage1_y)
                        self._velocity_x = 0.0
                        self._velocity_y = 0.0
                        self._stationary_counter = 5
                        self._filter_mode = "STATIONARY"
                        self._filter_alpha = SMOOTHING_ALPHA_STATIONARY
                        stable_dx_px, stable_dy_px = 0.0, 0.0
                    else:
                        anc_x, anc_y = self._anchor_norm if self._anchor_norm else (self._smooth_x, self._smooth_y)
                        anc_dist_px = ((stage1_x - anc_x)**2 * full_w**2 + (stage1_y - anc_y)**2 * full_h**2) ** 0.5
                        dist_to_smooth_px = ((stage1_x - self._smooth_x)**2 * full_w**2 + (stage1_y - self._smooth_y)**2 * full_h**2) ** 0.5

                        # Stationary state detection over consecutive frames
                        if dist_to_smooth_px <= STATIONARY_SPEED_THRESHOLD_PX:
                            self._stationary_counter = min(20, self._stationary_counter + 1)
                        else:
                            self._stationary_counter = max(0, self._stationary_counter - 2)

                        is_stationary = self._stationary_counter >= 2

                        if is_stationary and anc_dist_px <= STATIONARY_DEADZONE_PX:
                            # ── Inside Deadzone: Perfect anchor lock ─────────────
                            new_sx = anc_x
                            new_sy = anc_y
                            self._velocity_x = 0.0
                            self._velocity_y = 0.0
                            self._filter_mode = "STATIONARY"
                            self._filter_alpha = SMOOTHING_ALPHA_STATIONARY
                            stable_dx_px, stable_dy_px = 0.0, 0.0
                        else:
                            # ── Moving / Converging: Adaptive low-pass filter ────
                            excess_dist_px = max(0.0, dist_to_smooth_px - 1.0)
                            t_val = max(0.0, min(1.0, excess_dist_px / SPEED_RAMP_SPAN_PX))

                            base_alpha = SMOOTHING_ALPHA_STATIONARY if is_stationary else SMOOTHING_ALPHA_SLOW
                            alpha = (1.0 - t_val) * base_alpha + t_val * SMOOTHING_ALPHA_FAST

                            # Velocity prediction assist for fast movement (low latency)
                            vel_assist = 0.8 * t_val
                            pred_x = self._smooth_x + self._velocity_x * vel_assist
                            pred_y = self._smooth_y + self._velocity_y * vel_assist

                            new_sx = alpha * stage1_x + (1.0 - alpha) * pred_x
                            new_sy = alpha * stage1_y + (1.0 - alpha) * pred_y

                            vel_mag_px = ((new_sx - self._smooth_x)**2 * full_w**2 + (new_sy - self._smooth_y)**2 * full_h**2) ** 0.5

                            # Set anchor when movement settles or when moving significantly
                            if dist_to_smooth_px <= STATIONARY_DEADZONE_PX and vel_mag_px < 0.8:
                                # Settled near target: snap anchor directly to stage1_x, stage1_y
                                new_sx = stage1_x
                                new_sy = stage1_y
                                self._anchor_norm = (stage1_x, stage1_y)
                                self._filter_mode = "STATIONARY"
                                self._filter_alpha = SMOOTHING_ALPHA_STATIONARY
                            else:
                                if vel_mag_px > 0.4 or dist_to_smooth_px > STATIONARY_DEADZONE_PX:
                                    self._anchor_norm = (new_sx, new_sy)
                                self._filter_mode = "STATIONARY" if (is_stationary and dist_to_smooth_px < 4.0) else "MOVING"
                                self._filter_alpha = alpha

                            self._velocity_x = new_sx - self._smooth_x
                            self._velocity_y = new_sy - self._smooth_y

                            stable_dx_px = (new_sx - self._smooth_x) * full_w
                            stable_dy_px = (new_sy - self._smooth_y) * full_h

                            self._smooth_x = new_sx
                            self._smooth_y = new_sy

                    result.stable_delta_x = stable_dx_px
                    result.stable_delta_y = stable_dy_px
                    result.filter_mode = self._filter_mode
                    result.filter_alpha = self._filter_alpha

                    self._last_valid_tip_norm = (self._smooth_x, self._smooth_y)
                    self._last_valid_lms_norm = result.landmarks_norm

                    result.hand_detected = True
                    result.index_tip_detected = True
                    result.index_tip_x_norm   = self._smooth_x
                    result.index_tip_y_norm   = self._smooth_y
                    result.index_tip_x        = int(self._smooth_x * full_w)
                    result.index_tip_y        = int(self._smooth_y * full_h)
                    result.tracking_state     = "ACTIVE"
                    result.is_grace_frame     = False
                    result.miss_count         = 0
                    self._last_valid_ts_ms    = ts_ms

            else:
                # ── 2. TRANSIENT DETECTION MISS / GRACE PERIOD ────────────────
                dt_ms = ts_ms - self._last_valid_ts_ms
                if self._last_valid_tip_norm is not None and dt_ms <= HAND_LOSS_GRACE_MS:
                    self._miss_count += 1
                    prev_x, prev_y = self._last_valid_tip_norm

                    vel_cam_px = (self._velocity_x**2 * full_w**2 + self._velocity_y**2 * full_h**2) ** 0.5

                    # Only extrapolate if genuine fast movement is occurring
                    if vel_cam_px >= GRACE_EXTRAPOLATION_MIN_VELOCITY_PX:
                        pred_x = max(0.0, min(1.0, prev_x + self._velocity_x * 0.5))
                        pred_y = max(0.0, min(1.0, prev_y + self._velocity_y * 0.5))
                        self._velocity_x *= 0.5
                        self._velocity_y *= 0.5
                        filter_mode = "MOVING"
                    else:
                        # Stationary or slow: hold last stable position, do NOT amplify noise
                        pred_x = prev_x
                        pred_y = prev_y
                        self._velocity_x = 0.0
                        self._velocity_y = 0.0
                        filter_mode = "STATIONARY"

                    self._smooth_x = pred_x
                    self._smooth_y = pred_y
                    self._last_valid_tip_norm = (pred_x, pred_y)

                    result.hand_detected      = True
                    result.index_tip_detected = True
                    result.index_pointer_active = self._index_pointer_active
                    result.pointer_state      = "INDEX_ACTIVE" if self._index_pointer_active else "INDEX_INACTIVE"
                    result.index_extended     = self._index_pointer_active
                    result.index_tip_x_norm   = pred_x
                    result.index_tip_y_norm   = pred_y
                    result.index_tip_x        = int(pred_x * full_w)
                    result.index_tip_y        = int(pred_y * full_h)
                    result.raw_tip_x          = int(prev_x * full_w)
                    result.raw_tip_y          = int(prev_y * full_h)
                    result.raw_tip_x_norm     = prev_x
                    result.raw_tip_y_norm     = prev_y
                    result.raw_delta_x        = 0.0
                    result.raw_delta_y        = 0.0
                    result.stable_delta_x     = 0.0
                    result.stable_delta_y     = 0.0
                    result.filter_mode        = filter_mode
                    result.filter_alpha       = 0.0
                    result.hand_bbox          = self._last_valid_bbox
                    result.hand_bbox_w        = self._last_valid_bbox[2]
                    result.hand_bbox_h        = self._last_valid_bbox[3]

                    # Shift skeleton landmarks if available
                    if self._last_valid_lms_norm:
                        shift_x = pred_x - prev_x
                        shift_y = pred_y - prev_y
                        result.landmarks_norm = [
                            (max(0.0, min(1.0, lx + shift_x)), max(0.0, min(1.0, ly + shift_y)))
                            for lx, ly in self._last_valid_lms_norm
                        ]
                        self._last_valid_lms_norm = result.landmarks_norm

                    result.tracking_state     = "GRACE"
                    result.pointer_state      = "INDEX_GRACE" if self._index_pointer_active else "INDEX_INACTIVE"
                    result.landmark_quality   = "WEAK"
                    result.quality            = 0.50
                    result.is_grace_frame     = True
                    result.miss_count         = self._miss_count
                    result.is_outlier         = False
                    result.is_candidate       = False
                    result.candidate_count    = 0

                else:
                    # Genuine hand loss -- reset all tracking states
                    self._smooth_x = None
                    self._smooth_y = None
                    self._anchor_norm = None
                    self._is_locked = True
                    self._raw_history.clear()
                    self._prev_raw_norm = None
                    self._prev_smooth_norm = None
                    self._last_valid_tip_norm = None
                    self._last_valid_lms_norm = None
                    self._last_valid_bbox = (0, 0, 0, 0)
                    self._velocity_x = 0.0
                    self._velocity_y = 0.0
                    self._miss_count = 0
                    self._stationary_counter = 0
                    self._filter_mode = "STATIONARY"
                    self._filter_alpha = SMOOTHING_ALPHA_STATIONARY
                    self._index_active_counter = 0
                    self._index_inactive_counter = 0
                    self._index_pointer_active = False
                    self._candidate_norm = None
                    self._candidate_count = 0

                    result.hand_detected      = False
                    result.index_tip_detected = False
                    result.pointer_state      = "NO_HAND"
                    result.quality            = 0.0
                    result.is_outlier         = False
                    result.is_candidate       = False
                    result.candidate_count    = 0
                    result.index_pointer_active = False
                    result.pointer_state      = "NO_HAND"
                    result.tracking_state     = "LOST"
                    result.landmark_quality   = "LOST"
                    result.is_grace_frame     = False
                    result.miss_count         = 0

        except Exception as exc:
            print(f'[HandTracker] Inference error: {exc}')
            self._smooth_x = None
            self._smooth_y = None
            self._anchor_norm = None
            self._is_locked = True
            self._raw_history.clear()
            self._prev_raw_norm = None
            self._prev_smooth_norm = None
            self._last_valid_tip_norm = None
            self._last_valid_lms_norm = None
            self._index_active_counter = 0
            self._index_inactive_counter = 0
            self._index_pointer_active = False
            result.hand_detected = False
            result.index_tip_detected = False
            result.index_pointer_active = False
            result.pointer_state = "NO_HAND"
            result.tracking_state = "LOST"
            result.landmark_quality = "LOST"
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
    stats_updated       = Signal(dict)     # Diagnostic performance statistics

    def __init__(self, camera_manager, parent=None):
        super().__init__(parent)
        self._camera_manager = camera_manager
        self._worker: Optional[HandTrackingWorkerThread] = None
        self._running = False
        self._last_result = HandTrackingResult()
        self._model_path: Optional[str] = None
        self._current_roi: Optional[Tuple[int, int, int, int]] = None
        self._current_roi_scale: float = _DEFAULT_ROI_SCALE
        self._preprocessing_mode: str = "ENHANCED"

        # Rolling statistics counters
        self._stats_window_start = time.monotonic()
        self._frames_received_win = 0
        self._frames_processed_win = 0
        self._hands_detected_win = 0
        self._inference_times_win: List[float] = []
        self._preprocess_times_win: List[float] = []
        self._tracking_loss_win = 0
        self._last_detected_state = False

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
        print(f'[HandTracker] Config: detection={_DETECTION_CONFIDENCE} presence={_PRESENCE_CONFIDENCE} tracking={_TRACKING_CONFIDENCE} alpha={SMOOTHING_ALPHA_SLOW}..{SMOOTHING_ALPHA_FAST} grace={HAND_LOSS_GRACE_MS}ms mode={self._preprocessing_mode}')
        self._worker = HandTrackingWorkerThread(self._model_path, self)
        if self._current_roi is not None:
            self._worker.set_roi(self._current_roi, self._current_roi_scale)
        self._worker.set_preprocessing_mode(self._preprocessing_mode)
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

    def set_roi(self, roi: Optional[Tuple[int, int, int, int]], scale: float = _DEFAULT_ROI_SCALE):
        self._current_roi = roi
        self._current_roi_scale = scale
        if self._worker is not None:
            self._worker.set_roi(roi, scale)

    def get_active_roi(self) -> Optional[Tuple[int, int, int, int]]:
        return self._current_roi

    def clear_roi(self):
        self.set_roi(None)

    def set_preprocessing_mode(self, mode: str):
        """Switches hand detection image input between 'ORIGINAL' and 'ENHANCED'."""
        self._preprocessing_mode = "ENHANCED" if mode.upper() == "ENHANCED" else "ORIGINAL"
        if self._worker is not None:
            self._worker.set_preprocessing_mode(self._preprocessing_mode)
        print(f'[HandTracker] Preprocessing mode set to: {self._preprocessing_mode}')

    def get_preprocessing_mode(self) -> str:
        return self._preprocessing_mode

    def set_tabletop_roi_from_points(
        self,
        camera_points: List[Optional[Tuple[float, float]]],
        margin_fraction: float = 0.20,
        scale: float = 1.35,
        frame_w: int = 1280,
        frame_h: int = 720,
    ) -> Optional[Tuple[int, int, int, int]]:
        """
        Derives an interaction tabletop ROI with safe margins around calibrated camera points.
        Crops and scales the region for significantly improved far/small hand detection.
        """
        valid_pts = [p for p in camera_points if p is not None]
        if len(valid_pts) < 4:
            self.clear_roi()
            return None

        xs = [p[0] for p in valid_pts]
        ys = [p[1] for p in valid_pts]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        w = max_x - min_x
        h = max_y - min_y

        margin_x = w * margin_fraction
        margin_y = h * margin_fraction

        x1 = int(max(0, min_x - margin_x))
        y1 = int(max(0, min_y - margin_y))
        x2 = int(min(frame_w, max_x + margin_x))
        y2 = int(min(frame_h, max_y + margin_y))

        roi = (x1, y1, x2, y2)
        self.set_roi(roi, scale)
        print(f'[HandTracker] Tabletop Interaction ROI set: {roi} (scale={scale}x)')
        return roi

    @Slot(np.ndarray)
    def _on_frame_received(self, frame: np.ndarray):
        self._frames_received_win += 1
        if self._running and self._worker is not None:
            self._worker.submit_frame(frame)

    @Slot(object)
    def _on_worker_result(self, result: HandTrackingResult):
        self._last_result = result
        self._frames_processed_win += 1
        if result.hand_detected:
            self._hands_detected_win += 1
        if result.processing_ms > 0:
            self._inference_times_win.append(result.processing_ms)
        if result.preprocessing_ms > 0:
            self._preprocess_times_win.append(result.preprocessing_ms)

        # Track state transitions for tracking loss diagnostics
        if not result.hand_detected and self._last_detected_state:
            self._tracking_loss_win += 1
        self._last_detected_state = result.hand_detected

        # Periodic statistics calculation (every 1.5s)
        now = time.monotonic()
        elapsed = now - self._stats_window_start
        if elapsed >= 1.5:
            cam_fps = self._camera_manager.get_fps()
            tracker_fps = self._frames_processed_win / elapsed if elapsed > 0 else 0.0
            det_rate = (
                (self._hands_detected_win / self._frames_processed_win * 100.0)
                if self._frames_processed_win > 0
                else 0.0
            )
            avg_inf = (
                sum(self._inference_times_win) / len(self._inference_times_win)
                if self._inference_times_win
                else 0.0
            )
            avg_prep = (
                sum(self._preprocess_times_win) / len(self._preprocess_times_win)
                if self._preprocess_times_win
                else 0.0
            )

            stats = {
                "frames_received": self._frames_received_win,
                "frames_processed": self._frames_processed_win,
                "hands_detected": self._hands_detected_win,
                "detection_rate_pct": round(det_rate, 1),
                "avg_inference_ms": round(avg_inf, 1),
                "avg_preprocess_ms": round(avg_prep, 1),
                "tracker_fps": round(tracker_fps, 1),
                "camera_fps": round(cam_fps, 1),
                "tracking_losses": self._tracking_loss_win,
                "current_quality": result.landmark_quality,
                "hand_bbox": result.hand_bbox,
                "roi_active": self.get_active_roi() is not None,
                "preprocessing_mode": self._preprocessing_mode,
            }
            self.stats_updated.emit(stats)

            # Reset rolling window
            self._stats_window_start = now
            self._frames_received_win = 0
            self._frames_processed_win = 0
            self._hands_detected_win = 0
            self._inference_times_win = []
            self._preprocess_times_win = []
            self._tracking_loss_win = 0

        self.hand_result_updated.emit(result)

