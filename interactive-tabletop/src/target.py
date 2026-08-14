# target.py
"""
Target Model for Interactive Tabletop Game Engine.
Represents an interactive target in standardized logical game coordinates (e.g. 1280x720).
"""

import math
from typing import Dict, Any


class Target:
    """
    Model representing an interactive circular target on the tabletop.
    Coordinates (x, y) and radius are stored in logical game units.
    """

    def __init__(
        self,
        target_id: str,
        label: str,
        color: str,
        x: float,
        y: float,
        radius: float = 28.0,
        active: bool = True,
        visible: bool = True,
    ):
        self.id = target_id
        self.label = label
        self.color = color
        self.x = float(x)
        self.y = float(y)
        self.radius = float(radius)
        self.active = active
        self.visible = visible
        self.is_hovered = False

    @property
    def target_id(self) -> str:
        """Alias for backward compatibility."""
        return self.id

    @property
    def color_hex(self) -> str:
        """Alias for backward compatibility."""
        return self.color

    def contains(self, px: float, py: float) -> bool:
        """
        Determines whether a logical coordinate (px, py) lies within this target's radius.
        """
        if not self.active or not self.visible:
            return False
        dist = math.hypot(px - self.x, py - self.y)
        return dist <= self.radius

    def copy(self) -> "Target":
        """Returns a copy of this Target."""
        t = Target(
            target_id=self.id,
            label=self.label,
            color=self.color,
            x=self.x,
            y=self.y,
            radius=self.radius,
            active=self.active,
            visible=self.visible,
        )
        t.is_hovered = self.is_hovered
        return t

    def to_dict(self) -> Dict[str, Any]:
        """Serializes target attributes to a dictionary."""
        return {
            "id": self.id,
            "label": self.label,
            "color": self.color,
            "x": self.x,
            "y": self.y,
            "radius": self.radius,
            "active": self.active,
            "visible": self.visible,
            "is_hovered": self.is_hovered,
        }

    def __repr__(self) -> str:
        return (
            f"Target(id='{self.id}', label='{self.label}', "
            f"pos=({self.x:.1f}, {self.y:.1f}), r={self.radius:.1f}, active={self.active})"
        )
