# game_state.py
"""
Central Game State & Interaction Models for Interactive Tabletop Game Engine.
Maintains state independently of input hardware and display resolutions.
"""

from enum import Enum
from typing import List, Optional, Dict, Any
from dataclasses import dataclass, field

from target import Target


LOGICAL_WIDTH: float = 1280.0
LOGICAL_HEIGHT: float = 720.0

COLOR_PRESETS = [
    ("RED", "#ff1744"),
    ("BLUE", "#00d2ff"),
    ("GREEN", "#00e676"),
    ("YELLOW", "#ffd600"),
    ("PURPLE", "#ab47bc"),
    ("CYAN", "#00e5ff"),
    ("ORANGE", "#ff9100"),
]


class InteractionStatus(str, Enum):
    HIT = "HIT"
    MISS = "MISS"
    IGNORED = "IGNORED"


@dataclass
class InteractionResult:
    """
    Result returned by GameController.process_interaction(x, y).
    Provides structured data for UI rendering, statistics, and event logging.
    """
    status: InteractionStatus
    target_id: Optional[str] = None
    target_label: Optional[str] = None
    points_awarded: int = 0
    score: int = 0
    hits: int = 0
    attempts: int = 0
    accuracy: float = 0.0
    level: int = 1
    x: float = 0.0
    y: float = 0.0
    message: str = ""

    @property
    def is_hit(self) -> bool:
        return self.status == InteractionStatus.HIT

    @property
    def is_miss(self) -> bool:
        return self.status == InteractionStatus.MISS

    @property
    def is_ignored(self) -> bool:
        return self.status == InteractionStatus.IGNORED


class GameState:
    """
    Single source of truth for the tabletop game state.
    Keeps all metrics, flags, and active targets.
    """

    def __init__(
        self,
        game_running: bool = False,
        game_paused: bool = False,
        game_over: bool = False,
        score: int = 0,
        hits: int = 0,
        attempts: int = 0,
        accuracy: float = 0.0,
        level: int = 1,
        time_left: int = 60,
        game_duration: int = 60,
        selected_game: str = "Circle Tapper",
        difficulty: str = "Normal",
        interaction_mode: str = "cursor",
    ):
        self.game_running = game_running
        self.game_paused = game_paused
        self.game_over = game_over
        self.score = score
        self.hits = hits
        self.attempts = attempts
        self.accuracy = accuracy
        self.level = level
        self.time_left = time_left
        self.game_duration = game_duration
        self.selected_game = selected_game
        self.difficulty = difficulty
        self.interaction_mode = interaction_mode
        self.active_targets: List[Target] = []

    def calculate_accuracy(self) -> float:
        """Calculates hit percentage from hits and attempts."""
        if self.attempts == 0:
            self.accuracy = 0.0
        else:
            self.accuracy = round((self.hits / self.attempts) * 100.0, 1)
        return self.accuracy

    def reset_stats(self):
        """Resets gameplay scoring metrics while preserving settings."""
        self.score = 0
        self.hits = 0
        self.attempts = 0
        self.accuracy = 0.0
        self.level = 1
        self.time_left = self.game_duration
        self.game_over = False

    def to_dict(self) -> Dict[str, Any]:
        """Returns snapshot of current state."""
        return {
            "game_running": self.game_running,
            "game_paused": self.game_paused,
            "game_over": self.game_over,
            "score": self.score,
            "hits": self.hits,
            "attempts": self.attempts,
            "accuracy": self.accuracy,
            "level": self.level,
            "time_left": self.time_left,
            "game_duration": self.game_duration,
            "selected_game": self.selected_game,
            "difficulty": self.difficulty,
            "interaction_mode": self.interaction_mode,
            "active_target_count": len(self.active_targets),
        }
