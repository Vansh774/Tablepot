# game.py
"""
Single Source of Truth Game State and Controller for Interactive Tabletop.
Synchronizes game state across Laptop Dashboard and Projector Window.
"""

import random
import math
from typing import List
from PySide6.QtCore import QObject, Signal, QTimer


COLOR_PRESETS = [
    ("RED", "#ff1744"),
    ("BLUE", "#00d2ff"),
    ("GREEN", "#00e676"),
    ("YELLOW", "#ffd600"),
    ("PURPLE", "#ab47bc"),
    ("CYAN", "#00e5ff"),
    ("ORANGE", "#ff9100"),
]


class TargetItem:
    def __init__(self, target_id: str, label: str, color_hex: str, x: float, y: float, radius: float = 24.0):
        self.target_id = target_id
        self.label = label
        self.color_hex = color_hex
        self.x = x  # normalized (0.0 to 1.0)
        self.y = y  # normalized (0.0 to 1.0)
        self.radius = radius
        self.active = True
        self.is_hovered = False

    def copy(self) -> 'TargetItem':
        t = TargetItem(self.target_id, self.label, self.color_hex, self.x, self.y, self.radius)
        t.active = self.active
        t.is_hovered = self.is_hovered
        return t


class GameController(QObject):
    state_changed = Signal(bool, bool, bool)  # running, paused, game_over
    stats_updated = Signal(int, int, int, int, float, int)  # score, hits, attempts, level, accuracy_pct, time_left
    targets_updated = Signal()
    log_requested = Signal(str, str)  # message, category

    def __init__(self, parent=None):
        super().__init__(parent)
        self.score = 0
        self.hits = 0
        self.total_clicks = 0
        self.level = 1
        self.initial_time = 60
        self.time_left = 60
        self.selected_game = "Circle Tapper"
        self.difficulty = "Normal"

        self.game_running = False
        self.game_paused = False
        self.game_over = False

        self._target_counter = 8
        self.targets: List[TargetItem] = []
        self.reset_targets()

        self.game_timer = QTimer(self)
        self.game_timer.setInterval(1000)
        self.game_timer.timeout.connect(self._on_timer_tick)

    def reset_targets(self):
        """Resets targets to initial 7 distinct targets."""
        self.targets = [
            TargetItem("t1", "RED", "#ff1744", 0.22, 0.28),
            TargetItem("t2", "BLUE", "#00d2ff", 0.50, 0.22),
            TargetItem("t3", "GREEN", "#00e676", 0.78, 0.28),
            TargetItem("t4", "YELLOW", "#ffd600", 0.32, 0.65),
            TargetItem("t5", "PURPLE", "#ab47bc", 0.68, 0.65),
            TargetItem("t6", "CYAN", "#00e5ff", 0.50, 0.45),
            TargetItem("t7", "ORANGE", "#ff9100", 0.50, 0.82),
        ]
        self._target_counter = 8
        self.targets_updated.emit()

    def spawn_replacement_target(self):
        """Spawns a new target at a non-overlapping valid position."""
        label, color_hex = random.choice(COLOR_PRESETS)
        t_id = f"t{self._target_counter}"
        self._target_counter += 1

        for _ in range(50):
            nx = round(random.uniform(0.12, 0.88), 2)
            ny = round(random.uniform(0.18, 0.82), 2)

            overlap = False
            for existing in self.targets:
                if not existing.active:
                    continue
                dist = math.hypot(nx - existing.x, ny - existing.y)
                if dist < 0.16:
                    overlap = True
                    break

            if not overlap:
                break

        new_target = TargetItem(t_id, label, color_hex, nx, ny)
        self.targets.append(new_target)
        self.targets_updated.emit()

    def start_game(self):
        self.game_running = True
        self.game_paused = False
        self.game_over = False
        self.time_left = self.initial_time
        self.game_timer.start()

        self.state_changed.emit(True, False, False)
        self._emit_stats()
        self.log_requested.emit(f"Game started ({self.selected_game}, {self.difficulty} difficulty, {self.initial_time}s)", "GAME")

    def stop_game(self, is_time_ended: bool = False):
        self.game_running = False
        self.game_paused = False
        self.game_over = is_time_ended
        self.game_timer.stop()

        self.state_changed.emit(False, False, is_time_ended)
        self._emit_stats()
        if not is_time_ended:
            self.log_requested.emit("Game stopped", "GAME")

    def toggle_pause_game(self):
        if not self.game_running:
            return

        self.game_paused = not self.game_paused
        if self.game_paused:
            self.game_timer.stop()
            self.log_requested.emit("Game paused", "GAME")
        else:
            self.game_timer.start()
            self.log_requested.emit("Game resumed", "GAME")

        self.state_changed.emit(True, self.game_paused, False)

    def restart_game(self):
        self.log_requested.emit("Game restarted", "GAME")
        self.score = 0
        self.hits = 0
        self.total_clicks = 0
        self.level = 1
        self.reset_targets()
        self.start_game()

    def reset_score(self):
        self.score = 0
        self.hits = 0
        self.total_clicks = 0
        self.level = 1
        self._emit_stats()
        self.log_requested.emit("Score reset", "ACTION")

    def handle_target_hit(self, target_id: str, label: str, norm_x: float, norm_y: float):
        if not self.game_running or self.game_paused:
            return

        # Find target in list
        hit_target = None
        for t in self.targets:
            if t.target_id == target_id and t.active:
                hit_target = t
                break

        if hit_target:
            hit_target.active = False
            self.targets.remove(hit_target)

        self.score += 10
        self.hits += 1
        self.total_clicks += 1

        new_level = 1 + (self.score // 50)
        if new_level != self.level:
            self.level = new_level
            self.log_requested.emit(f"LEVEL UP! Advanced to Level {self.level}", "GAME")

        self.spawn_replacement_target()
        self._emit_stats()
        self.log_requested.emit(f"Target [{label}] hit (+10 pts) at ({norm_x:.2f}, {norm_y:.2f})", "ACTION")

    def handle_missed_click(self, norm_x: float, norm_y: float):
        if self.game_running and not self.game_paused:
            self.total_clicks += 1
            self._emit_stats()
            self.log_requested.emit(f"Missed click at ({norm_x:.2f}, {norm_y:.2f})", "ACTION")

    def _on_timer_tick(self):
        if self.game_running and not self.game_paused:
            if self.time_left > 1:
                self.time_left -= 1
                self._emit_stats()
            else:
                self.time_left = 0
                self._emit_stats()
                self.log_requested.emit(f"Game time ended! Final Score: {self.score}, Hits: {self.hits}", "GAME")
                self.stop_game(is_time_ended=True)

    def _emit_stats(self):
        acc = 0.0 if self.total_clicks == 0 else (self.hits / self.total_clicks) * 100.0
        self.stats_updated.emit(self.score, self.hits, self.total_clicks, self.level, acc, self.time_left)
