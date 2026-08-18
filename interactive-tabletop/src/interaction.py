# interaction.py
"""
Interaction Controller Architecture for Interactive Tabletop System.
Manages input adapters (Mouse Cursor vs Real-time Camera Fingertip Tracking with Dwell-to-Hit),
converting hardware/projector coordinates into standardized logical game coordinates (1280x720)
and dispatching hover, dwell progress, and hit events to GameController.
"""

import time
from typing import Tuple, Optional, List
from PySide6.QtCore import QObject, Signal, Slot

from game_state import (
    LOGICAL_WIDTH,
    LOGICAL_HEIGHT,
    InteractionResult,
    InteractionStatus,
)

# Configurable dwell activation duration in milliseconds
DEFAULT_DWELL_TIME_MS: int = 500


class InteractionSource(QObject):
    """Abstract base class for all input adapters."""
    mode_changed = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._enabled = True
        self._controller = None

    def is_enabled(self) -> bool:
        return self._enabled

    def set_enabled(self, enabled: bool):
        self._enabled = enabled

    def set_game_controller(self, controller):
        self._controller = controller

    def get_mode_name(self) -> str:
        return "Generic Interaction"


# Alias for backward compatibility
InteractionController = InteractionSource


class CursorInteraction(InteractionSource):
    """
    Mouse Cursor Input Adapter.
    Translates widget pixel coordinates into logical game coordinates (1280x720)
    and dispatches them to GameController immediately on click.
    """

    def __init__(self, game_controller=None, parent=None):
        super().__init__(parent)
        self._controller = game_controller

    def get_mode_name(self) -> str:
        return "Cursor Mode"

    @staticmethod
    def to_logical_coords(
        widget_x: float, widget_y: float, widget_w: float, widget_h: float
    ) -> Tuple[float, float]:
        """Maps widget coordinates (w_x, w_y) to logical game coordinates (1280x720)."""
        w = max(1.0, float(widget_w))
        h = max(1.0, float(widget_h))
        lx = (widget_x / w) * LOGICAL_WIDTH
        ly = (widget_y / h) * LOGICAL_HEIGHT
        return lx, ly

    def process_mouse_press(
        self, widget_x: float, widget_y: float, widget_w: float, widget_h: float
    ) -> Optional[InteractionResult]:
        """Converts mouse click to logical coordinates and processes interaction."""
        if not self._enabled or self._controller is None:
            return None
        lx, ly = self.to_logical_coords(widget_x, widget_y, widget_w, widget_h)
        return self._controller.process_interaction(lx, ly)

    def process_mouse_move(
        self, widget_x: float, widget_y: float, widget_w: float, widget_h: float
    ):
        """Converts mouse motion to logical coordinates and updates hover highlight."""
        if not self._enabled or self._controller is None:
            return
        lx, ly = self.to_logical_coords(widget_x, widget_y, widget_w, widget_h)
        self._controller.check_hover(lx, ly)


class CameraInteraction(InteractionSource):
    """
    Camera Fingertip Tracking Interaction Adapter with Dwell-to-Hit.
    
    State Machine:
        - IDLE: No target under fingertip.
        - HOVERING: Fingertip enters target boundary (t = 0 ms).
        - DWELLING: Fingertip remains inside SAME target (0 < t < 500 ms), progress 0..100%.
        - TRIGGERED: Dwell reaches 100%, emits exactly ONE hit to GameController.
                     Subsequent frames while holding on same target do not re-trigger.
    """

    interaction_triggered = Signal(object)              # InteractionResult
    hover_changed         = Signal(float, float, bool)  # lx, ly, has_target
    dwell_updated         = Signal(str, float, float, float)  # target_id, progress (0..1), proj_x, proj_y

    def __init__(self, game_controller=None, parent=None):
        super().__init__(parent)
        self._controller = game_controller
        self._enabled = True
        self._dwell_time_ms: int = DEFAULT_DWELL_TIME_MS

        # Dwell State Machine Attributes
        self._state: str = "IDLE"   # "IDLE", "HOVERING", "DWELLING", "TRIGGERED"
        self._dwelling_target_id: Optional[str] = None
        self._dwell_start_time: float = 0.0
        self._dwell_progress: float = 0.0
        self._has_triggered_current_dwell: bool = False

    def get_mode_name(self) -> str:
        return "Camera Fingertip Mode"

    @property
    def dwell_time_ms(self) -> int:
        return self._dwell_time_ms

    @property
    def state(self) -> str:
        return self._state

    @property
    def dwelling_target_id(self) -> Optional[str]:
        return self._dwelling_target_id

    @property
    def dwell_progress(self) -> float:
        return self._dwell_progress

    def set_dwell_time_ms(self, dwell_ms: int):
        """Configures required dwell duration before hit trigger."""
        self._dwell_time_ms = max(50, int(dwell_ms))

    def _reset_dwell(self):
        """Resets the dwell state machine cleanly."""
        self._state = "IDLE"
        self._dwelling_target_id = None
        self._dwell_start_time = 0.0
        self._dwell_progress = 0.0
        self._has_triggered_current_dwell = False

    def process_fingertip_position(
        self,
        proj_x: float,
        proj_y: float,
        proj_w: float,
        proj_h: float,
    ) -> Optional[InteractionResult]:
        """
        Receives calibrated projector-space coordinates of the index fingertip,
        maps to logical game space (1280x720), manages the Dwell-to-Hit state machine,
        and dispatches exactly ONE interaction event when 500 ms continuous dwell is satisfied.
        """
        if not self._enabled or self._controller is None:
            return None

        w = max(1.0, float(proj_w))
        h = max(1.0, float(proj_h))
        lx = (proj_x / w) * LOGICAL_WIDTH
        ly = (proj_y / h) * LOGICAL_HEIGHT

        # 1. Update Hover Highlight on Game Targets
        self._controller.check_hover(lx, ly)
        has_hover = any(t.is_hovered for t in self._controller.targets) if hasattr(self._controller, 'targets') else False
        self.hover_changed.emit(lx, ly, has_hover)

        # 2. Check if game is actively running
        if not self._controller.game_running or self._controller.game_paused or self._controller.game_over:
            self._reset_dwell()
            self.dwell_updated.emit("", 0.0, proj_x, proj_y)
            return None

        # 3. Hit-Test against active game targets to locate target under fingertip
        now = time.monotonic()
        target_under_finger = None
        for t in reversed(self._controller.targets):
            if t.active and t.contains(lx, ly):
                target_under_finger = t
                break

        # ── Case A: No Target Under Fingertip ──
        if target_under_finger is None:
            self._reset_dwell()
            self.dwell_updated.emit("", 0.0, proj_x, proj_y)
            return None

        current_id = target_under_finger.id

        # ── Case B: Finger Entered a NEW Target ──
        if current_id != self._dwelling_target_id:
            self._dwelling_target_id = current_id
            self._dwell_start_time = now
            self._dwell_progress = 0.0
            self._has_triggered_current_dwell = False
            self._state = "HOVERING"
            self.dwell_updated.emit(current_id, 0.0, proj_x, proj_y)
            return None

        # ── Case C: Finger is Still Inside the SAME Target ──
        if self._has_triggered_current_dwell:
            # Long hold: Already triggered for this dwell stroke — do not repeat
            self._state = "TRIGGERED"
            self.dwell_updated.emit(current_id, 1.0, proj_x, proj_y)
            return None

        elapsed_ms = (now - self._dwell_start_time) * 1000.0
        progress = min(1.0, elapsed_ms / float(self._dwell_time_ms))
        self._dwell_progress = progress

        if elapsed_ms < self._dwell_time_ms:
            # Still dwelling (< 500 ms)
            self._state = "DWELLING"
            self.dwell_updated.emit(current_id, progress, proj_x, proj_y)
            return None
        else:
            # Dwell Complete (>= 500 ms) — Trigger Exactly ONE Hit
            self._state = "TRIGGERED"
            self._has_triggered_current_dwell = True
            self._dwell_progress = 1.0
            self.dwell_updated.emit(current_id, 1.0, proj_x, proj_y)

            # Delegate hit execution to GameController
            result = self._controller.process_interaction(lx, ly)
            if result and result.status == InteractionStatus.HIT:
                self.interaction_triggered.emit(result)
            return result

    def handle_hand_lost(self):
        """Resets dwell progress, state, and hover locks when hand leaves camera view."""
        self._reset_dwell()
        if self._controller is not None:
            self._controller.check_hover(-999.0, -999.0)
        self.hover_changed.emit(-999.0, -999.0, False)
        self.dwell_updated.emit("", 0.0, -1.0, -1.0)


class InteractionManager(QObject):
    """
    Central Coordinator for All User Interactions.
    Seamlessly routes inputs from Mouse Cursor and Camera Fingertip Tracking (Dwell-to-Hit)
    into the shared GameController.
    """

    mode_changed          = Signal(str)
    interaction_occurred  = Signal(object)                    # InteractionResult
    dwell_updated         = Signal(str, float, float, float)  # target_id, progress, proj_x, proj_y

    def __init__(self, game_controller, parent=None):
        super().__init__(parent)
        self._controller = game_controller
        self.cursor_adapter = CursorInteraction(game_controller, self)
        self.camera_adapter = CameraInteraction(game_controller, self)
        self._active_mode: str = "Both"   # "Cursor", "Camera", "Both"

        self.camera_adapter.interaction_triggered.connect(self.interaction_occurred)
        self.camera_adapter.dwell_updated.connect(self.dwell_updated)

    @property
    def active_mode(self) -> str:
        return self._active_mode

    @property
    def dwell_time_ms(self) -> int:
        return self.camera_adapter.dwell_time_ms

    def set_dwell_time_ms(self, dwell_ms: int):
        self.camera_adapter.set_dwell_time_ms(dwell_ms)

    def set_active_mode(self, mode: str):
        """Sets active interaction mode: 'Cursor', 'Camera', or 'Both'."""
        self._active_mode = mode
        if mode == "Cursor":
            self.cursor_adapter.set_enabled(True)
            self.camera_adapter.set_enabled(False)
        elif mode == "Camera":
            self.cursor_adapter.set_enabled(False)
            self.camera_adapter.set_enabled(True)
        else: # "Both"
            self.cursor_adapter.set_enabled(True)
            self.camera_adapter.set_enabled(True)
        self.mode_changed.emit(self._active_mode)

    def process_camera_fingertip(
        self,
        proj_x: float,
        proj_y: float,
        proj_w: float,
        proj_h: float,
    ) -> Optional[InteractionResult]:
        """Dispatches fingertip position to camera adapter."""
        if not self.camera_adapter.is_enabled():
            return None
        return self.camera_adapter.process_fingertip_position(proj_x, proj_y, proj_w, proj_h)

    def handle_camera_hand_lost(self):
        """Dispatches hand lost event to camera adapter."""
        if self.camera_adapter.is_enabled():
            self.camera_adapter.handle_hand_lost()
