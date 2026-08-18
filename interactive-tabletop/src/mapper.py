# mapper.py
"""
Coordinate Mapper — Camera-to-Projector API for Interactive Tabletop System.

Wraps CalibrationManager and exposes a clean, single-call mapping function:

    camera_to_projector(cam_x, cam_y) -> (proj_x, proj_y)

Future usage (Task 8+):

    from mapper import CoordinateMapper
    mapper = CoordinateMapper(calibration_manager)
    ...
    proj_x, proj_y = mapper.camera_to_projector(index_tip_x, index_tip_y)

DO NOT connect to GameController here — this module is calibration-only.
"""

from __future__ import annotations

from typing import Optional, Tuple

from calibration import CalibrationManager


class CoordinateMapper:
    """
    Thin wrapper around CalibrationManager that exposes a clean mapping API.

    Does not own the CalibrationManager — it holds a reference.
    """

    def __init__(self, calibration_manager: CalibrationManager):
        self._cal = calibration_manager

    @property
    def is_ready(self) -> bool:
        """True when a valid homography is available."""
        return self._cal.is_calibrated

    @property
    def homography(self):
        """Returns the 3x3 homography matrix or None."""
        return self._cal.homography

    def camera_to_projector(
        self, cam_x: float, cam_y: float
    ) -> Tuple[Optional[float], Optional[float]]:
        """
        Map a camera-space pixel coordinate to projector-space pixels.

        Args:
            cam_x: X in original camera frame (0 … camera_width).
            cam_y: Y in original camera frame (0 … camera_height).

        Returns:
            (proj_x, proj_y) in projector pixels, or (None, None) if not calibrated.
        """
        return self._cal.camera_to_projector(cam_x, cam_y)

    def projector_to_camera(
        self, proj_x: float, proj_y: float
    ) -> Tuple[Optional[float], Optional[float]]:
        """
        Inverse map: projector-space pixel coordinate -> camera-space pixel.

        Args:
            proj_x: X in projector display space.
            proj_y: Y in projector display space.

        Returns:
            (cam_x, cam_y) in original camera pixels, or (None, None) if not calibrated.
        """
        return self._cal.projector_to_camera(proj_x, proj_y)

    def camera_to_projector_normalised(
        self, norm_x: float, norm_y: float, cam_w: int, cam_h: int
    ) -> Tuple[Optional[float], Optional[float]]:
        """
        Convenience overload accepting normalised [0..1] camera coordinates.

        Args:
            norm_x: Normalised X (0=left, 1=right).
            norm_y: Normalised Y (0=top,  1=bottom).
            cam_w:  Original camera frame width in pixels.
            cam_h:  Original camera frame height in pixels.

        Returns:
            (proj_x, proj_y) in projector pixels, or (None, None) if not calibrated.
        """
        return self.camera_to_projector(norm_x * cam_w, norm_y * cam_h)

    def camera_to_projector_clamped(
        self,
        cam_x: float,
        cam_y: float,
        proj_w: Optional[int] = None,
        proj_h: Optional[int] = None,
    ) -> Tuple[Optional[float], Optional[float]]:
        """
        Map camera pixel coordinate to projector pixel space, with bounds clamping.

        Args:
            cam_x: X in camera space (0 .. camera_width).
            cam_y: Y in camera space (0 .. camera_height).
            proj_w: Optional projector width in pixels (defaults to calibration resolution).
            proj_h: Optional projector height in pixels (defaults to calibration resolution).

        Returns:
            (clamped_proj_x, clamped_proj_y) or (None, None) if not calibrated.
        """
        px, py = self.camera_to_projector(cam_x, cam_y)
        if px is None or py is None:
            return None, None

        if proj_w is None or proj_h is None:
            pw, ph = self._cal.projector_size
            if proj_w is None:
                proj_w = pw
            if proj_h is None:
                proj_h = ph

        if proj_w and proj_w > 0:
            px = max(0.0, min(float(px), float(proj_w)))
        if proj_h and proj_h > 0:
            py = max(0.0, min(float(py), float(proj_h)))

        return px, py
