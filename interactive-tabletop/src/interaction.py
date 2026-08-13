# interaction.py
"""
Interaction Controller Architecture for Interactive Tabletop POC.
Decouples interaction sources (Mouse Cursor vs Camera Tracking) to allow seamless swapping in future stages.
"""

from PySide6.QtCore import QObject, Signal


class InteractionController(QObject):
    """Abstract base interaction controller."""
    target_hit = Signal(str, int, int)      # target_id, x, y
    target_hovered = Signal(str, int, int)  # target_id, x, y
    missed_click = Signal(int, int)         # x, y
    mode_changed = Signal(str)              # mode name

    def __init__(self, parent=None):
        super().__init__(parent)
        self._enabled = True

    def is_enabled(self) -> bool:
        return self._enabled

    def set_enabled(self, enabled: bool):
        self._enabled = enabled

    def get_mode_name(self) -> str:
        return "Generic Interaction"


class CursorInteraction(InteractionController):
    """Mouse Cursor Interaction Controller (Real active mode for Task 2)."""
    def __init__(self, parent=None):
        super().__init__(parent)

    def get_mode_name(self) -> str:
        return "Cursor Mode"

    def handle_mouse_move(self, x: int, y: int, target_id: str = None):
        if not self._enabled:
            return
        if target_id:
            self.target_hovered.emit(target_id, x, y)

    def handle_mouse_click(self, x: int, y: int, target_id: str = None):
        if not self._enabled:
            return
        if target_id:
            self.target_hit.emit(target_id, x, y)
        else:
            self.missed_click.emit(x, y)


class CameraInteraction(InteractionController):
    """Camera Tracking Interaction Controller (Stub for future tasks)."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.set_enabled(False)

    def get_mode_name(self) -> str:
        return "Camera Mode (Coming Soon)"
