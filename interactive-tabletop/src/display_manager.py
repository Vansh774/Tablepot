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

    def get_display_label(self) -> str:
        role = "Primary Laptop Display" if self.is_primary else "Secondary External / Projector"
        return f"Display {self.index + 1}: {self.name} ({self.resolution_str}) - {role}"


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

    def get_default_projector_display(self) -> DisplayInfo:
        sec = self.get_secondary_display()
        if sec:
            return sec
        return self.get_primary_display()
