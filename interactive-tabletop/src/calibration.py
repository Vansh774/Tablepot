# calibration.py
"""
Camera-to-Projector Calibration Manager for Interactive Tabletop System.

Implements a four-point homography calibration:

    Camera pixel coordinate  →  H (3×3)  →  Projector pixel coordinate

Calibration state machine:
    NOT_CALIBRATED  →  CALIBRATING  →  CALIBRATED
                                        ↓ reset()
                                    NOT_CALIBRATED

Usage:
    mgr = CalibrationManager()
    mgr.set_projector_size(1920, 1080)
    mgr.start_calibration()
    mgr.add_camera_point(x, y)   # × 4
    mgr.compute()
    mgr.save()

Coordinate mapping:
    mgr.camera_to_projector(cam_x, cam_y)  →  (proj_x, proj_y)

IMPORTANT: No RTSP URL, username, or password is ever stored in calibration.json.
"""

from __future__ import annotations

import json
import math
import os
from datetime import datetime
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PySide6.QtCore import QObject, Signal


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Default inset fraction from each edge of the projector display.
# 0.08 = 8 % inset so calibration dots are clearly visible on screen edges.
_INSET_FRAC = 0.08

# Point order: TL, TR, BR, BL
POINT_LABELS = ["TOP-LEFT", "TOP-RIGHT", "BOTTOM-RIGHT", "BOTTOM-LEFT"]

# Config file location (relative to project root)
_CONFIG_RELPATH = os.path.join("config", "calibration.json")

# Minimum area (in camera pixels²) that the four camera points must span
_MIN_QUAD_AREA_PX2 = 5000.0

# Minimum pairwise distance between any two camera points
_MIN_POINT_DISTANCE_PX = 20.0

# Collinearity check: cross-product magnitude threshold (normalised)
_MIN_CROSS_NORM = 0.01


# ---------------------------------------------------------------------------
# Calibration State
# ---------------------------------------------------------------------------

class CalibrationState:
    NOT_CALIBRATED = "NOT_CALIBRATED"
    CALIBRATING    = "CALIBRATING"
    CALIBRATED     = "CALIBRATED"


# ---------------------------------------------------------------------------
# CalibrationManager
# ---------------------------------------------------------------------------

class CalibrationManager(QObject):
    """
    Central manager for camera-to-projector homography calibration.

    Signals:
        state_changed(str)       — emitted whenever calibration state changes.
        progress_changed(int)    — number of camera points captured so far (0-4).
        calibrated(np.ndarray)   — emitted with the 3×3 H matrix after compute().
        error_message(str)       — user-visible error string.
        log_requested(str, str)  — (message, category) for the activity log.
    """

    state_changed   = Signal(str)
    progress_changed = Signal(int)
    calibrated       = Signal(object)   # np.ndarray 3×3
    error_message    = Signal(str)
    log_requested    = Signal(str, str)

    def __init__(self, parent=None):
        super().__init__(parent)

        # Projector geometry (must be set before starting calibration)
        self._proj_w: int = 0
        self._proj_h: int = 0

        # Camera resolution (updated from CameraManager)
        self._cam_w: int = 1280
        self._cam_h: int = 720

        # State
        self._state: str = CalibrationState.NOT_CALIBRATED
        self._current_point_idx: int = 0

        # Captured points (camera-space pixels)
        self._camera_points: List[Optional[Tuple[float, float]]] = [None, None, None, None]

        # Known projector points (computed from projector geometry + inset)
        self._projector_points: List[Optional[Tuple[float, float]]] = [None, None, None, None]

        # Calibration result
        self._homography: Optional[np.ndarray] = None         # 3x3 float64
        self._per_point_errors: List[float] = []              # px per point
        self._avg_error: float = 0.0

        # NOTE: Do NOT call load() here.
        # CalibrationPage calls self._cal.load() explicitly AFTER _build_ui()
        # so that all Qt signals and UI widgets are ready to receive the state update.

    # ── Public Properties ─────────────────────────────────────────────────────

    @property
    def state(self) -> str:
        return self._state

    @property
    def is_calibrated(self) -> bool:
        return self._state == CalibrationState.CALIBRATED and self._homography is not None

    @property
    def current_point_idx(self) -> int:
        return self._current_point_idx

    @property
    def captured_count(self) -> int:
        return sum(1 for p in self._camera_points if p is not None)

    @property
    def camera_points(self) -> List[Optional[Tuple[float, float]]]:
        return list(self._camera_points)

    @property
    def projector_points(self) -> List[Optional[Tuple[float, float]]]:
        return list(self._projector_points)

    @property
    def homography(self) -> Optional[np.ndarray]:
        return self._homography

    @property
    def per_point_errors(self) -> List[float]:
        return list(self._per_point_errors)

    @property
    def avg_error(self) -> float:
        return self._avg_error

    @property
    def projector_size(self) -> Tuple[int, int]:
        return self._proj_w, self._proj_h

    @property
    def projector_resolution(self) -> Tuple[int, int]:
        return self._proj_w, self._proj_h

    @property
    def camera_resolution(self) -> Tuple[int, int]:
        return self._cam_w, self._cam_h

    # ── Projector / Camera Size ───────────────────────────────────────────────

    def set_projector_size(self, width: int, height: int):
        """Must be called before start_calibration()."""
        self._proj_w = width
        self._proj_h = height
        self.log_requested.emit(
            f"Calibration: projector size set to {width}×{height}", "SYSTEM"
        )

    def set_camera_resolution(self, width: int, height: int):
        self._cam_w = width
        self._cam_h = height

    # ── Calibration Lifecycle ─────────────────────────────────────────────────

    def start_calibration(self) -> bool:
        """
        Begin a new calibration sequence.
        Returns False if projector size has not been set.
        """
        if self._proj_w == 0 or self._proj_h == 0:
            self.error_message.emit(
                "Projector size unknown. Launch the projector window first."
            )
            return False

        self._camera_points   = [None, None, None, None]
        self._projector_points = self._compute_projector_points()
        self._homography       = None
        self._per_point_errors = []
        self._avg_error        = 0.0
        self._current_point_idx = 0

        self._set_state(CalibrationState.CALIBRATING)
        self.progress_changed.emit(0)
        self.log_requested.emit("Calibration started — capture 4 points", "SYSTEM")
        return True

    def add_camera_point(self, x: float, y: float) -> bool:
        """
        Record the camera-space coordinate for the current calibration point.
        Returns True if accepted, False if rejected (wrong state, out of range).
        """
        if self._state != CalibrationState.CALIBRATING:
            return False
        if self._current_point_idx >= 4:
            return False

        # Clamp to camera frame bounds
        x = max(0.0, min(float(x), float(self._cam_w)))
        y = max(0.0, min(float(y), float(self._cam_h)))

        idx = self._current_point_idx
        self._camera_points[idx] = (x, y)
        label = POINT_LABELS[idx]
        self.log_requested.emit(
            f"Calibration point {idx+1}/4 ({label}): camera ({x:.0f}, {y:.0f})", "ACTION"
        )

        self._current_point_idx += 1
        self.progress_changed.emit(self._current_point_idx)

        if self._current_point_idx == 4:
            return self.compute()

        return True

    def compute(self) -> bool:
        """
        Compute the homography from the four captured correspondences.
        Returns True if successful.
        """
        # Validate points
        valid, msg = self._validate_camera_points()
        if not valid:
            self.error_message.emit(msg)
            self.log_requested.emit(f"Calibration failed: {msg}", "ERROR")
            return False

        cam_pts  = np.array([[p[0], p[1]] for p in self._camera_points],  dtype=np.float64)
        proj_pts = np.array([[p[0], p[1]] for p in self._projector_points], dtype=np.float64)

        H, mask = cv2.findHomography(cam_pts, proj_pts, cv2.RANSAC, 5.0)

        if H is None:
            msg = "Homography computation failed. Points may be degenerate."
            self.error_message.emit(msg)
            self.log_requested.emit(f"Calibration: {msg}", "ERROR")
            return False

        self._homography = H
        self._per_point_errors = self._compute_reprojection_errors(cam_pts, proj_pts, H)
        self._avg_error = float(np.mean(self._per_point_errors))

        self._set_state(CalibrationState.CALIBRATED)
        self.calibrated.emit(H)
        self.log_requested.emit(
            f"Calibration COMPLETE — avg error: {self._avg_error:.2f} px", "SYSTEM"
        )
        return True

    def reset(self):
        """Clear all calibration data and return to NOT_CALIBRATED."""
        self._camera_points    = [None, None, None, None]
        self._projector_points = [None, None, None, None]
        self._homography       = None
        self._per_point_errors = []
        self._avg_error        = 0.0
        self._current_point_idx = 0
        self._set_state(CalibrationState.NOT_CALIBRATED)
        self.progress_changed.emit(0)
        self.log_requested.emit("Calibration reset — status: NOT CALIBRATED", "SYSTEM")

    # ── Coordinate Mapping ────────────────────────────────────────────────────

    def camera_to_projector(
        self, cam_x: float, cam_y: float
    ) -> Tuple[Optional[float], Optional[float]]:
        """
        Map a camera-space pixel to a projector-space pixel using the homography.

        Returns (proj_x, proj_y) or (None, None) if not calibrated.
        """
        if not self.is_calibrated or self._homography is None:
            return None, None

        src = np.array([[[float(cam_x), float(cam_y)]]], dtype=np.float64)
        dst = cv2.perspectiveTransform(src, self._homography)
        proj_x = float(dst[0, 0, 0])
        proj_y = float(dst[0, 0, 1])
        return proj_x, proj_y

    def projector_to_camera(
        self, proj_x: float, proj_y: float
    ) -> Tuple[Optional[float], Optional[float]]:
        """
        Inverse map: projector-space pixel -> camera-space pixel using H⁻¹.

        Returns (cam_x, cam_y) or (None, None) if not calibrated.
        """
        if not self.is_calibrated or self._homography is None:
            return None, None

        try:
            inv_h = np.linalg.inv(self._homography)
            src = np.array([[[float(proj_x), float(proj_y)]]], dtype=np.float64)
            dst = cv2.perspectiveTransform(src, inv_h)
            return float(dst[0, 0, 0]), float(dst[0, 0, 1])
        except Exception:
            return None, None

    # ── Save / Load ───────────────────────────────────────────────────────────

    def save(self) -> bool:
        """
        Save calibration data to config/calibration.json.
        NEVER writes RTSP URLs or passwords.
        Returns True on success.
        """
        if not self.is_calibrated:
            self.error_message.emit("Cannot save: not yet calibrated.")
            return False

        root = self._project_root()
        path = os.path.join(root, _CONFIG_RELPATH)

        data = {
            "schema_version": 1,
            "calibration_timestamp": datetime.now().isoformat(timespec="seconds"),
            "camera_resolution": {
                "width": self._cam_w,
                "height": self._cam_h
            },
            "projector_resolution": {
                "width": self._proj_w,
                "height": self._proj_h
            },
            "camera_points": [
                [p[0], p[1]] for p in self._camera_points
            ],
            "projector_points": [
                [p[0], p[1]] for p in self._projector_points
            ],
            "homography": self._homography.tolist(),
            "per_point_errors_px": self._per_point_errors,
            "average_error_px": self._avg_error
        }

        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=4)
            self.log_requested.emit(f"Calibration saved to {path}", "SYSTEM")
            return True
        except OSError as exc:
            msg = f"Could not save calibration: {exc}"
            self.error_message.emit(msg)
            self.log_requested.emit(msg, "ERROR")
            return False

    def load(self) -> bool:
        """
        Load calibration from config/calibration.json.
        Returns True if a valid calibration was found and loaded.
        """
        root = self._project_root()
        path = os.path.join(root, _CONFIG_RELPATH)

        if not os.path.isfile(path):
            return False

        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)

            # Validate required keys
            required = [
                "camera_points", "projector_points", "homography",
                "camera_resolution", "projector_resolution"
            ]
            for k in required:
                if k not in data:
                    raise ValueError(f"Missing key: {k}")

            cam_res = data["camera_resolution"]
            if isinstance(cam_res, dict):
                self._cam_w = cam_res.get("width", 1280)
                self._cam_h = cam_res.get("height", 720)
            elif isinstance(cam_res, (list, tuple)) and len(cam_res) >= 2:
                self._cam_w, self._cam_h = int(cam_res[0]), int(cam_res[1])

            proj_res = data["projector_resolution"]
            if isinstance(proj_res, dict):
                self._proj_w = proj_res.get("width", 800)
                self._proj_h = proj_res.get("height", 600)
            elif isinstance(proj_res, (list, tuple)) and len(proj_res) >= 2:
                self._proj_w, self._proj_h = int(proj_res[0]), int(proj_res[1])

            self._camera_points    = [tuple(p) for p in data["camera_points"]]
            self._projector_points = [tuple(p) for p in data["projector_points"]]
            self._homography       = np.array(data["homography"], dtype=np.float64)
            self._per_point_errors = data.get("per_point_errors_px", [])
            self._avg_error        = data.get("average_error_px", 0.0)

            self._current_point_idx = 4
            self._set_state(CalibrationState.CALIBRATED)
            self.log_requested.emit(
                f"Calibration loaded from {path} "
                f"(avg error {self._avg_error:.2f} px, "
                f"proj {self._proj_w}×{self._proj_h})",
                "SYSTEM"
            )
            return True

        except Exception as exc:
            msg = f"Calibration file invalid or corrupt: {exc}"
            self.error_message.emit(msg)
            self.log_requested.emit(msg, "WARN")
            return False

    def delete_saved(self) -> bool:
        """Delete config/calibration.json (for reset)."""
        root = self._project_root()
        path = os.path.join(root, _CONFIG_RELPATH)
        if os.path.isfile(path):
            try:
                os.remove(path)
                self.log_requested.emit("Saved calibration file deleted", "SYSTEM")
                return True
            except OSError as exc:
                self.log_requested.emit(f"Could not delete calibration file: {exc}", "WARN")
                return False
        return True  # Already absent — success

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _set_state(self, new_state: str):
        self._state = new_state
        self.state_changed.emit(new_state)

    def _compute_projector_points(self) -> List[Tuple[float, float]]:
        """
        Compute the four projector calibration point positions using the inset fraction.
        Order: TL, TR, BR, BL
        """
        w, h = float(self._proj_w), float(self._proj_h)
        ix = w * _INSET_FRAC
        iy = h * _INSET_FRAC
        return [
            (ix,     iy    ),   # TL
            (w - ix, iy    ),   # TR
            (w - ix, h - iy),   # BR
            (ix,     h - iy),   # BL
        ]

    def _validate_camera_points(self) -> Tuple[bool, str]:
        """Validate the four camera points before computing homography."""
        pts = self._camera_points
        if any(p is None for p in pts):
            return False, "Not all four calibration points have been captured."

        pts_arr = np.array([[p[0], p[1]] for p in pts], dtype=np.float64)

        # 1. Check uniqueness (pairwise minimum distance)
        n = len(pts_arr)
        for i in range(n):
            for j in range(i + 1, n):
                d = np.linalg.norm(pts_arr[i] - pts_arr[j])
                if d < _MIN_POINT_DISTANCE_PX:
                    return (
                        False,
                        f"Points {i+1} and {j+1} are too close ({d:.1f} px). "
                        "Click distinct locations."
                    )

        # 2. Check quadrilateral area (shoelace formula)
        area = abs(self._shoelace_area(pts_arr))
        if area < _MIN_QUAD_AREA_PX2:
            return (
                False,
                f"Calibration area too small ({area:.0f} px²). "
                "Spread the points further apart."
            )

        # 3. Collinearity check — no 3 consecutive points should be collinear
        for i in range(4):
            a = pts_arr[i]
            b = pts_arr[(i + 1) % 4]
            c = pts_arr[(i + 2) % 4]
            ab = b - a
            ac = c - a
            cross = abs(ab[0] * ac[1] - ab[1] * ac[0])
            nrm   = (np.linalg.norm(ab) * np.linalg.norm(ac)) + 1e-9
            if cross / nrm < _MIN_CROSS_NORM:
                return (
                    False,
                    f"Points {i+1}, {(i+1)%4+1}, {(i+2)%4+1} appear collinear. "
                    "Calibration points are invalid."
                )

        return True, ""

    @staticmethod
    def _shoelace_area(pts: np.ndarray) -> float:
        n = len(pts)
        area = 0.0
        for i in range(n):
            j = (i + 1) % n
            area += pts[i, 0] * pts[j, 1]
            area -= pts[j, 0] * pts[i, 1]
        return area / 2.0

    @staticmethod
    def _compute_reprojection_errors(
        cam_pts: np.ndarray,
        proj_pts: np.ndarray,
        H: np.ndarray,
    ) -> List[float]:
        errors = []
        for i in range(len(cam_pts)):
            src = cam_pts[i].reshape(1, 1, 2)
            pred = cv2.perspectiveTransform(src, H).reshape(2)
            err = float(np.linalg.norm(pred - proj_pts[i]))
            errors.append(err)
        return errors

    def _load_on_init(self):
        """
        DEPRECATED: No longer called from __init__.
        CalibrationPage calls load() directly after UI is built.
        Kept as a utility for unit tests.
        """
        try:
            self.load()
        except Exception:
            pass

    @staticmethod
    def _project_root() -> str:
        """Resolve the project root (one level above src/)."""
        src_dir = os.path.dirname(os.path.abspath(__file__))
        return os.path.dirname(src_dir)
