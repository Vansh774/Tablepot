# test_game_engine.py
"""
Automated Unit Tests for Central Tabletop Game Engine Architecture (Task 4).
Validates Target, GameState, GameController, InteractionSource, Difficulty,
Level progression, Timer, and Coordinate-Based Hit Detection.
"""

import sys
import os
import unittest
import math

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from PySide6.QtWidgets import QApplication

from target import Target
from game_state import (
    GameState,
    InteractionResult,
    InteractionStatus,
    LOGICAL_WIDTH,
    LOGICAL_HEIGHT,
)
from game import GameController
from interaction import CursorInteraction, CameraInteraction


class TestTargetModel(unittest.TestCase):
    def test_target_creation_and_properties(self):
        t = Target("t1", "RED", "#ff1744", 640.0, 360.0, radius=30.0)
        self.assertEqual(t.id, "t1")
        self.assertEqual(t.label, "RED")
        self.assertEqual(t.color, "#ff1744")
        self.assertEqual(t.x, 640.0)
        self.assertEqual(t.y, 360.0)
        self.assertEqual(t.radius, 30.0)
        self.assertTrue(t.active)
        self.assertTrue(t.visible)
        self.assertFalse(t.is_hovered)

    def test_target_contains_point(self):
        t = Target("t1", "BLUE", "#00d2ff", 500.0, 300.0, radius=25.0)
        # Center is inside
        self.assertTrue(t.contains(500.0, 300.0))
        # Edge is inside
        self.assertTrue(t.contains(525.0, 300.0))
        self.assertTrue(t.contains(500.0, 325.0))
        # Point just inside
        self.assertTrue(t.contains(515.0, 315.0))
        # Point outside
        self.assertFalse(t.contains(526.0, 300.0))
        self.assertFalse(t.contains(600.0, 300.0))

    def test_inactive_target_contains_returns_false(self):
        t = Target("t1", "BLUE", "#00d2ff", 500.0, 300.0, radius=25.0, active=False)
        self.assertFalse(t.contains(500.0, 300.0))

    def test_target_copy_and_dict(self):
        t = Target("t2", "GREEN", "#00e676", 200.0, 150.0, radius=28.0)
        t.is_hovered = True
        c = t.copy()
        self.assertEqual(c.id, t.id)
        self.assertEqual(c.x, t.x)
        self.assertEqual(c.y, t.y)
        self.assertTrue(c.is_hovered)
        d = t.to_dict()
        self.assertEqual(d["id"], "t2")
        self.assertEqual(d["label"], "GREEN")


class TestGameState(unittest.TestCase):
    def test_game_state_defaults(self):
        state = GameState()
        self.assertEqual(state.score, 0)
        self.assertEqual(state.hits, 0)
        self.assertEqual(state.attempts, 0)
        self.assertEqual(state.accuracy, 0.0)
        self.assertEqual(state.level, 1)
        self.assertEqual(state.time_left, 60)
        self.assertEqual(state.game_duration, 60)
        self.assertEqual(state.selected_game, "Circle Tapper")
        self.assertEqual(state.difficulty, "Normal")
        self.assertEqual(state.interaction_mode, "cursor")
        self.assertFalse(state.game_running)
        self.assertFalse(state.game_paused)
        self.assertFalse(state.game_over)

    def test_accuracy_calculation(self):
        state = GameState()
        self.assertEqual(state.calculate_accuracy(), 0.0)

        state.attempts = 1
        state.hits = 1
        self.assertEqual(state.calculate_accuracy(), 100.0)

        state.attempts = 2
        state.hits = 1
        self.assertEqual(state.calculate_accuracy(), 50.0)

        state.attempts = 4
        state.hits = 3
        self.assertEqual(state.calculate_accuracy(), 75.0)

    def test_reset_stats(self):
        state = GameState(score=50, hits=5, attempts=6, level=2, time_left=20)
        state.reset_stats()
        self.assertEqual(state.score, 0)
        self.assertEqual(state.hits, 0)
        self.assertEqual(state.attempts, 0)
        self.assertEqual(state.accuracy, 0.0)
        self.assertEqual(state.level, 1)
        self.assertEqual(state.time_left, state.game_duration)


class TestGameController(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not QApplication.instance():
            cls.app = QApplication(sys.argv)
        else:
            cls.app = QApplication.instance()

    def setUp(self):
        self.controller = GameController()

    def test_initial_controller_state(self):
        self.assertEqual(self.controller.score, 0)
        self.assertEqual(self.controller.hits, 0)
        self.assertEqual(self.controller.attempts, 0)
        self.assertEqual(self.controller.level, 1)
        self.assertEqual(self.controller.difficulty, "Normal")
        self.assertEqual(len(self.controller.targets), 7)
        self.assertFalse(self.controller.game_running)

    def test_start_stop_pause_resume_lifecycle(self):
        self.controller.start_game()
        self.assertTrue(self.controller.game_running)
        self.assertFalse(self.controller.game_paused)

        self.controller.pause_game()
        self.assertTrue(self.controller.game_paused)

        self.controller.resume_game()
        self.assertFalse(self.controller.game_paused)

        self.controller.stop_game()
        self.assertFalse(self.controller.game_running)
        self.assertFalse(self.controller.game_paused)

    def test_process_interaction_hit(self):
        self.controller.start_game()
        target = self.controller.targets[0]
        target_id = target.id
        tx, ty = target.x, target.y

        # Process hit at target coordinates
        result = self.controller.process_interaction(tx, ty)
        self.assertEqual(result.status, InteractionStatus.HIT)
        self.assertTrue(result.is_hit)
        self.assertEqual(result.target_id, target_id)
        self.assertEqual(result.points_awarded, 10)
        self.assertEqual(self.controller.score, 10)
        self.assertEqual(self.controller.hits, 1)
        self.assertEqual(self.controller.attempts, 1)
        self.assertEqual(self.controller.state.accuracy, 100.0)

        # Original target is removed and replacement spawned (count maintained)
        self.assertEqual(len(self.controller.targets), 7)
        active_ids = [t.id for t in self.controller.targets]
        self.assertNotIn(target_id, active_ids)

        # Confirm old target cannot be hit again
        second_result = self.controller.process_interaction(tx, ty)
        # If no replacement was spawned exactly at the same point, it's a miss
        if second_result.status == InteractionStatus.HIT:
            self.assertNotEqual(second_result.target_id, target_id)

    def test_process_interaction_miss(self):
        self.controller.start_game()
        # Hit target first
        t = self.controller.targets[0]
        self.controller.process_interaction(t.x, t.y)

        # Miss at (0, 0) where no target exists
        result = self.controller.process_interaction(0.0, 0.0)
        self.assertEqual(result.status, InteractionStatus.MISS)
        self.assertTrue(result.is_miss)
        self.assertEqual(self.controller.score, 10)
        self.assertEqual(self.controller.hits, 1)
        self.assertEqual(self.controller.attempts, 2)
        self.assertEqual(self.controller.state.accuracy, 50.0)

    def test_process_interaction_ignored_when_not_running(self):
        # Game is stopped
        t = self.controller.targets[0]
        result = self.controller.process_interaction(t.x, t.y)
        self.assertEqual(result.status, InteractionStatus.IGNORED)
        self.assertTrue(result.is_ignored)
        self.assertEqual(self.controller.score, 0)
        self.assertEqual(self.controller.attempts, 0)

    def test_process_interaction_ignored_when_paused(self):
        self.controller.start_game()
        self.controller.pause_game()
        t = self.controller.targets[0]
        result = self.controller.process_interaction(t.x, t.y)
        self.assertEqual(result.status, InteractionStatus.IGNORED)
        self.assertEqual(self.controller.score, 0)
        self.assertEqual(self.controller.attempts, 0)

    def test_invalid_coordinates_handled_gracefully(self):
        self.controller.start_game()
        # Non-finite and None inputs do not crash
        res_none = self.controller.process_interaction(None, None)
        self.assertEqual(res_none.status, InteractionStatus.IGNORED)

        res_nan = self.controller.process_interaction(float("nan"), 100.0)
        self.assertEqual(res_nan.status, InteractionStatus.IGNORED)

        res_inf = self.controller.process_interaction(float("inf"), float("-inf"))
        self.assertEqual(res_inf.status, InteractionStatus.IGNORED)

    def test_level_progression(self):
        self.controller.start_game()
        self.assertEqual(self.controller.level, 1)

        # Perform 10 successful hits
        for _ in range(10):
            t = self.controller.targets[0]
            self.controller.process_interaction(t.x, t.y)

        self.assertEqual(self.controller.hits, 10)
        self.assertEqual(self.controller.level, 2)
        self.assertEqual(self.controller.score, 100)

    def test_difficulty_modes(self):
        # Easy
        self.controller.change_difficulty("Easy")
        self.assertEqual(len(self.controller.targets), 5)
        self.assertEqual(self.controller.targets[0].radius, 40.0)

        # Hard
        self.controller.change_difficulty("Hard")
        self.assertEqual(len(self.controller.targets), 9)
        self.assertEqual(self.controller.targets[0].radius, 20.0)

        # Normal
        self.controller.change_difficulty("Normal")
        self.assertEqual(len(self.controller.targets), 7)
        self.assertEqual(self.controller.targets[0].radius, 28.0)

    def test_timer_countdown_and_timeout(self):
        self.controller.start_game()
        self.controller.time_left = 2
        self.controller._on_timer_tick()
        self.assertEqual(self.controller.time_left, 1)
        self.assertTrue(self.controller.game_running)

        self.controller._on_timer_tick()
        self.assertEqual(self.controller.time_left, 0)
        self.assertFalse(self.controller.game_running)
        self.assertTrue(self.controller.game_over)

    def test_restart_game(self):
        self.controller.start_game()
        t = self.controller.targets[0]
        self.controller.process_interaction(t.x, t.y)
        self.assertEqual(self.controller.score, 10)

        self.controller.restart_game()
        self.assertEqual(self.controller.score, 0)
        self.assertEqual(self.controller.hits, 0)
        self.assertEqual(self.controller.attempts, 0)
        self.assertEqual(self.controller.level, 1)
        self.assertTrue(self.controller.game_running)


class TestCursorInteractionAdapter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not QApplication.instance():
            cls.app = QApplication(sys.argv)
        else:
            cls.app = QApplication.instance()

    def test_cursor_coordinate_transformation(self):
        controller = GameController()
        cursor = CursorInteraction(controller)

        # 640x360 widget -> center is (320, 180) -> logical is (640, 360)
        lx, ly = cursor.to_logical_coords(320, 180, 640, 360)
        self.assertAlmostEqual(lx, 640.0)
        self.assertAlmostEqual(ly, 360.0)

        # 1920x1080 widget -> bottom right (1920, 1080) -> logical (1280, 720)
        lx, ly = cursor.to_logical_coords(1920, 1080, 1920, 1080)
        self.assertAlmostEqual(lx, 1280.0)
        self.assertAlmostEqual(ly, 720.0)

    def test_cursor_interaction_dispatches_to_controller(self):
        controller = GameController()
        controller.start_game()
        cursor = CursorInteraction(controller)

        target = controller.targets[0]
        # Simulate widget of size 640x360
        widget_w, widget_h = 640.0, 360.0
        wx = (target.x / LOGICAL_WIDTH) * widget_w
        wy = (target.y / LOGICAL_HEIGHT) * widget_h

        res = cursor.process_mouse_press(wx, wy, widget_w, widget_h)
        self.assertIsNotNone(res)
        self.assertEqual(res.status, InteractionStatus.HIT)
        self.assertEqual(controller.score, 10)


if __name__ == "__main__":
    unittest.main()
