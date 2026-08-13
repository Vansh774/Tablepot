# display_manager.py
"""
Display Detection and Management Module for Interactive Tabletop System.
Detects available monitors, screen geometries, resolutions, and primary/secondary status.
"""

from typing import List, Optional
from PySide6.QtGui import QGuiApplication, QScreen
from PySide6.QtCore import QObject, Signal


class DisplayInfo:
    def __init__(self, index: int, screen: QScreen):
        self.index = index
        self.screen = screen
        self.name = screen.name()
        self.geometry = screen.geometry()
        self.width = self.geometry.width()
        self.height = self.geometry.height()
        self.resolution_str = f"{self.width} × {self.height}"
        self.x = self.geometry.x()
        self.y = self.geometry.y()
        self.is_primary = (screen == QGuiApplication.primaryScreen())
        self.status = "Connected"

    @property
    def friendly_name(self) -> str:
        """Human-readable display name for UI labels."""
        if self.is_primary:
            return "Laptop / Primary Display"
        return "Projector / External Display"

    @property
    def role_str(self) -> str:
        return "Primary" if self.is_primary else "Secondary"

    @property
    def position_str(self) -> str:
        return f"({self.x}, {self.y})"

    def get_display_label(self) -> str:
        return f"Display {self.index + 1}: {self.name} ({self.resolution_str}) — {self.friendly_name}"


class DisplayManager(QObject):
    displays_changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._displays: List[DisplayInfo] = []
        self.refresh_displays()

    def refresh_displays(self) -> List[DisplayInfo]:
        screens = QGuiApplication.screens()
        self._displays = [DisplayInfo(idx, s) for idx, s in enumerate(screens)]
        self.displays_changed.emit()
        return self._displays

    def get_displays(self) -> List[DisplayInfo]:
        return self._displays

    def get_primary_display(self) -> Optional[DisplayInfo]:
        for d in self._displays:
            if d.is_primary:
                return d
        return self._displays[0] if self._displays else None

    def get_secondary_display(self) -> Optional[DisplayInfo]:
        for d in self._displays:
            if not d.is_primary:
                return d
        return None

    def has_secondary_display(self) -> bool:
        return self.get_secondary_display() is not None

    def get_default_projector_display(self) -> Optional["DisplayInfo"]:
        """Returns the secondary display if available, otherwise primary."""
        sec = self.get_secondary_display()
        if sec:
            return sec
        return self.get_primary_display()

    def count(self) -> int:
        return len(self._displays)
