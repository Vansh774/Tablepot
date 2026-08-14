# game.py
"""
Central Game Engine Controller for Interactive Tabletop System.
Manages GameState, difficulty parameters, timer, level progression,
and coordinate-based hit detection independent of input hardware.
"""

import random
import math
from typing import List, Tuple, Optional
from PySide6.QtCore import QObject, Signal, QTimer

from target import Target
from game_state import (
    GameState,
    InteractionResult,
    InteractionStatus,
    LOGICAL_WIDTH,
    LOGICAL_HEIGHT,
    COLOR_PRESETS,
)

# Backward compatibility alias
TargetItem = Target


class GameController(QObject):
    """
    Central Game Controller & Engine Logic.
    Decoupled from input sources (mouse, camera) and rendering widgets.
    """

    state_changed = Signal(bool, bool, bool)  # running, paused, game_over
    stats_updated = Signal(int, int, int, int, float, int)  # score, hits, attempts, level, accuracy_pct, time_left
    targets_updated = Signal()
    target_hit = Signal(object)      # InteractionResult
    target_missed = Signal(object)   # InteractionResult
    log_requested = Signal(str, str)  # message, category

    # Difficulty Configurations: (target_count, radius_px, min_dist_px)
    DIFFICULTY_PRESETS = {
        "Easy": (5, 40.0, 110.0),
        "Normal": (7, 28.0, 85.0),
        "Hard": (9, 20.0, 65.0),
    }

    def __init__(self, parent=None):
        super().__init__(parent)
        self.state = GameState()
        self._target_counter = 1

        self.game_timer = QTimer(self)
        self.game_timer.setInterval(1000)
        self.game_timer.timeout.connect(self._on_timer_tick)

        self.reset_targets()

    # ── State Accessor Properties (Backwards Compatibility & Convenience) ──

    @property
    def score(self) -> int:
        return self.state.score

    @score.setter
    def score(self, val: int):
        self.state.score = val

    @property
    def hits(self) -> int:
        return self.state.hits

    @hits.setter
    def hits(self, val: int):
        self.state.hits = val

    @property
    def total_clicks(self) -> int:
        return self.state.attempts

    @total_clicks.setter
    def total_clicks(self, val: int):
        self.state.attempts = val

    @property
    def attempts(self) -> int:
        return self.state.attempts

    @attempts.setter
    def attempts(self, val: int):
        self.state.attempts = val

    @property
    def level(self) -> int:
        return self.state.level

    @level.setter
    def level(self, val: int):
        self.state.level = val

    @property
    def initial_time(self) -> int:
        return self.state.game_duration

    @initial_time.setter
    def initial_time(self, val: int):
        self.state.game_duration = val

    @property
    def time_left(self) -> int:
        return self.state.time_left

    @time_left.setter
    def time_left(self, val: int):
        self.state.time_left = val

    @property
    def selected_game(self) -> str:
        return self.state.selected_game

    @selected_game.setter
    def selected_game(self, val: str):
        self.state.selected_game = val

    @property
    def difficulty(self) -> str:
        return self.state.difficulty

    @difficulty.setter
    def difficulty(self, val: str):
        self.change_difficulty(val)

    @property
    def game_running(self) -> bool:
        return self.state.game_running

    @property
    def game_paused(self) -> bool:
        return self.state.game_paused

    @property
    def game_over(self) -> bool:
        return self.state.game_over

    @property
    def targets(self) -> List[Target]:
        return self.state.active_targets

    @property
    def interaction_mode(self) -> str:
        return self.state.interaction_mode

    @interaction_mode.setter
    def interaction_mode(self, val: str):
        self.state.interaction_mode = val

    # ── Game Lifecycle Methods ──────────────────────────────────────────────

    def start_game(self):
        """Starts a new or unstarted game session."""
        self.state.game_running = True
        self.state.game_paused = False
        self.state.game_over = False
        self.state.time_left = self.state.game_duration
        self.game_timer.start()

        self.state_changed.emit(True, False, False)
        self._emit_stats()
        self.log_requested.emit(
            f"Game started ({self.state.selected_game}, {self.state.difficulty} difficulty, {self.state.game_duration}s)",
            "GAME"
        )

    def stop_game(self, is_time_ended: bool = False):
        """Stops the active game session."""
        self.state.game_running = False
        self.state.game_paused = False
        self.state.game_over = is_time_ended
        self.game_timer.stop()

        self.state_changed.emit(False, False, is_time_ended)
        self._emit_stats()
        if not is_time_ended:
            self.log_requested.emit("Game stopped", "GAME")

    def pause_game(self):
        """Pauses the game if currently running."""
        if self.state.game_running and not self.state.game_paused:
            self.state.game_paused = True
            self.game_timer.stop()
            self.state_changed.emit(True, True, False)
            self.log_requested.emit("Game paused", "GAME")

    def resume_game(self):
        """Resumes the game if currently paused."""
        if self.state.game_running and self.state.game_paused:
            self.state.game_paused = False
            self.game_timer.start()
            self.state_changed.emit(True, False, False)
            self.log_requested.emit("Game resumed", "GAME")

    def toggle_pause_game(self):
        """Toggles between paused and running state."""
        if not self.state.game_running:
            return
        if self.state.game_paused:
            self.resume_game()
        else:
            self.pause_game()

    def restart_game(self):
        """Restarts the game from initial state."""
        self.log_requested.emit("Game restarted", "GAME")
        self.state.reset_stats()
        self.reset_targets()
        self.start_game()

    def reset_score(self):
        """Resets score and hit counters without restarting timer."""
        self.state.score = 0
        self.state.hits = 0
        self.state.attempts = 0
        self.state.accuracy = 0.0
        self.state.level = 1
        self._emit_stats()
        self.log_requested.emit("Score reset", "ACTION")

    def change_difficulty(self, difficulty: str):
        """Updates difficulty setting and adjusts active target layout/sizes."""
        if difficulty not in self.DIFFICULTY_PRESETS:
            difficulty = "Normal"
        self.state.difficulty = difficulty
        self.reset_targets()
        self._emit_stats()

    def change_duration(self, duration: int):
        """Updates game duration setting."""
        duration = max(10, min(300, duration))
        self.state.game_duration = duration
        if not self.state.game_running:
            self.state.time_left = duration
            self._emit_stats()

    # ── Target Management & Spawning ────────────────────────────────────────

    def _get_difficulty_params(self) -> Tuple[int, float, float]:
        """Returns (target_count, radius, min_separation) for current difficulty."""
        return self.DIFFICULTY_PRESETS.get(self.state.difficulty, (7, 28.0, 85.0))

    def reset_targets(self):
        """Generates a fresh set of non-overlapping targets across the logical space."""
        target_count, radius, min_dist = self._get_difficulty_params()
        self.state.active_targets.clear()
        self._target_counter = 1

        # Base layout anchors (normalized across logical 1280x720)
        base_positions = [
            (0.20, 0.28), (0.50, 0.22), (0.80, 0.28),
            (0.32, 0.65), (0.68, 0.65), (0.50, 0.46),
            (0.50, 0.82), (0.18, 0.72), (0.82, 0.72)
        ]

        for i in range(target_count):
            label, color_hex = COLOR_PRESETS[i % len(COLOR_PRESETS)]
            t_id = f"t{self._target_counter}"
            self._target_counter += 1

            if i < len(base_positions):
                nx, ny = base_positions[i]
                lx = nx * LOGICAL_WIDTH
                ly = ny * LOGICAL_HEIGHT
            else:
                lx, ly = self._find_valid_spawn_position(radius, min_dist)

            target = Target(
                target_id=t_id,
                label=label,
                color=color_hex,
                x=lx,
                y=ly,
                radius=radius,
            )
            self.state.active_targets.append(target)

        self.targets_updated.emit()

    def _find_valid_spawn_position(self, radius: float, min_dist: float) -> Tuple[float, float]:
        """Finds a random valid (x, y) within boundaries that does not overlap existing targets."""
        margin_x = 100.0
        margin_y = 80.0
        min_x = margin_x + radius
        max_x = LOGICAL_WIDTH - margin_x - radius
        min_y = margin_y + radius
        max_y = LOGICAL_HEIGHT - margin_y - radius

        for _ in range(60):
            rx = round(random.uniform(min_x, max_x), 1)
            ry = round(random.uniform(min_y, max_y), 1)

            overlap = False
            for existing in self.state.active_targets:
                if not existing.active:
                    continue
                dist = math.hypot(rx - existing.x, ry - existing.y)
                if dist < min_dist:
                    overlap = True
                    break

            if not overlap:
                return rx, ry

        # Fallback to random position in bounds if area is tightly packed
        return round(random.uniform(min_x, max_x), 1), round(random.uniform(min_y, max_y), 1)

    def spawn_replacement_target(self):
        """Spawns a new target to replace a collected target."""
        _, radius, min_dist = self._get_difficulty_params()
        label, color_hex = random.choice(COLOR_PRESETS)
        t_id = f"t{self._target_counter}"
        self._target_counter += 1

        lx, ly = self._find_valid_spawn_position(radius, min_dist)
        new_target = Target(
            target_id=t_id,
            label=label,
            color=color_hex,
            x=lx,
            y=ly,
            radius=radius,
        )
        self.state.active_targets.append(new_target)
        self.targets_updated.emit()

    def remove_target(self, target_id: str) -> Optional[Target]:
        """Removes an active target by its ID."""
        for t in self.state.active_targets:
            if t.id == target_id:
                t.active = False
                self.state.active_targets.remove(t)
                self.targets_updated.emit()
                return t
        return None

    # ── Interaction & Hit Detection ─────────────────────────────────────────

    def process_interaction(self, x: float, y: float) -> InteractionResult:
        """
        Processes an interaction coordinate (x, y) in logical game space (1280x720).
        This is the primary input method called by Cursor or Camera adapters.
        """
        # Validate coordinates safely
        if x is None or y is None:
            return InteractionResult(
                status=InteractionStatus.IGNORED,
                message="Invalid coordinates: None",
            )
        try:
            fx, fy = float(x), float(y)
            if math.isnan(fx) or math.isinf(fx) or math.isnan(fy) or math.isinf(fy):
                return InteractionResult(
                    status=InteractionStatus.IGNORED,
                    message="Invalid non-finite coordinates",
                )
        except (ValueError, TypeError):
            return InteractionResult(
                status=InteractionStatus.IGNORED,
                message="Invalid coordinate types",
            )

        # Ignore interaction when game is not active
        if not self.state.game_running or self.state.game_paused or self.state.game_over:
            return InteractionResult(
                status=InteractionStatus.IGNORED,
                x=fx,
                y=fy,
                score=self.state.score,
                hits=self.state.hits,
                attempts=self.state.attempts,
                accuracy=self.state.accuracy,
                level=self.state.level,
                message="Game is paused or not running",
            )

        # Hit detection: search active targets in reverse order (top-most first)
        hit_target: Optional[Target] = None
        for t in reversed(self.state.active_targets):
            if t.active and t.contains(fx, fy):
                hit_target = t
                break

        if hit_target is not None:
            # 1. Deactivate and remove hit target (cannot be hit twice)
            hit_target.active = False
            hit_target.visible = False
            if hit_target in self.state.active_targets:
                self.state.active_targets.remove(hit_target)

            # 2. Update scoring and hit metrics
            self.state.score += 10
            self.state.hits += 1
            self.state.attempts += 1
            self.state.calculate_accuracy()

            # 3. Check level progression (Every 10 hits increases level)
            new_level = 1 + (self.state.hits // 10)
            if new_level != self.state.level:
                self.state.level = new_level
                self.log_requested.emit(f"LEVEL UP! Advanced to Level {self.state.level}", "GAME")

            # 4. Spawn replacement target
            self.spawn_replacement_target()

            # 5. Build result and emit notifications
            result = InteractionResult(
                status=InteractionStatus.HIT,
                target_id=hit_target.id,
                target_label=hit_target.label,
                points_awarded=10,
                score=self.state.score,
                hits=self.state.hits,
                attempts=self.state.attempts,
                accuracy=self.state.accuracy,
                level=self.state.level,
                x=fx,
                y=fy,
                message=f"Hit target [{hit_target.label}] (+10 pts)",
            )

            self._emit_stats()
            self.target_hit.emit(result)
            self.log_requested.emit(
                f"Target [{hit_target.label}] hit (+10 pts) at ({fx:.1f}, {fy:.1f})",
                "ACTION"
            )
            return result

        else:
            # Missed interaction
            self.state.attempts += 1
            self.state.calculate_accuracy()

            result = InteractionResult(
                status=InteractionStatus.MISS,
                score=self.state.score,
                hits=self.state.hits,
                attempts=self.state.attempts,
                accuracy=self.state.accuracy,
                level=self.state.level,
                x=fx,
                y=fy,
                message="Missed click",
            )

            self._emit_stats()
            self.target_missed.emit(result)
            self.log_requested.emit(f"Missed click at ({fx:.1f}, {fy:.1f})", "ACTION")
            return result

    def check_hover(self, x: float, y: float):
        """Updates hover states of active targets based on logical cursor coordinates."""
        try:
            fx, fy = float(x), float(y)
        except (ValueError, TypeError):
            return

        hover_changed = False
        for t in self.state.active_targets:
            if not t.active:
                if t.is_hovered:
                    t.is_hovered = False
                    hover_changed = True
                continue
            dist = math.hypot(fx - t.x, fy - t.y)
            was_hovered = t.is_hovered
            t.is_hovered = (dist <= t.radius * 1.25)
            if was_hovered != t.is_hovered:
                hover_changed = True

        if hover_changed:
            self.targets_updated.emit()

    # ── Internal Helpers ────────────────────────────────────────────────────

    def _on_timer_tick(self):
        """Decrements countdown timer and triggers game completion."""
        if self.state.game_running and not self.state.game_paused:
            if self.state.time_left > 1:
                self.state.time_left -= 1
                self._emit_stats()
            else:
                self.state.time_left = 0
                self._emit_stats()
                self.log_requested.emit(
                    f"Game time ended! Final Score: {self.state.score}, Hits: {self.state.hits}",
                    "GAME"
                )
                self.stop_game(is_time_ended=True)

    def _emit_stats(self):
        """Emits updated statistical data to all observing views."""
        self.stats_updated.emit(
            self.state.score,
            self.state.hits,
            self.state.attempts,
            self.state.level,
            self.state.accuracy,
            self.state.time_left,
        )
