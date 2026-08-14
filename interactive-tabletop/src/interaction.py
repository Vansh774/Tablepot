# interaction.py
"""
Interaction Controller Architecture for Interactive Tabletop POC.
Decouples input hardware (Mouse Cursor vs Future Camera Tracking) from GameController.
Converts widget-space input into standardized logical game coordinates (1280x720).
"""

from typing import Tuple, Optional
from PySide6.QtCore import QObject, Signal

from game_state import LOGICAL_WIDTH, LOGICAL_HEIGHT, InteractionResult, InteractionStatus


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
    and dispatches them to GameController.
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

    # ── Backward Compatibility Handlers ──

    def handle_mouse_move(self, x: int, y: int, target_id: str = None):
        pass

    def handle_mouse_click(self, x: int, y: int, target_id: str = None):
        pass


class CameraInteraction(InteractionSource):
    """
    Camera Tracking Interaction Adapter (Stub for future development stage).
    """

    def __init__(self, game_controller=None, parent=None):
        super().__init__(parent)
        self._controller = game_controller
        self.set_enabled(False)

    def get_mode_name(self) -> str:
        return "Camera Mode (Coming Soon)"
