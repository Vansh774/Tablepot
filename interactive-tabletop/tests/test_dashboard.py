# test_dashboard.py
"""
Automated PySide6 Dashboard Unit & Integration Test for Task 2 Fixes.
"""

import sys
import os
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from PySide6.QtCore import Qt, QPointF, QEvent
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication
from dashboard import InteractiveTabletopDashboard


class TestInteractiveTabletopDashboard(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not QApplication.instance():
            cls.app = QApplication(sys.argv)
        else:
            cls.app = QApplication.instance()

    def test_dashboard_initial_state(self):
        w = InteractiveTabletopDashboard()
        self.assertEqual(w.score, 0)
        self.assertEqual(w.hits, 0)
        self.assertEqual(w.level, 1)
        self.assertFalse(w.game_running)
        self.assertEqual(w.interaction_mode, "Cursor Mode")

    def test_target_click_and_disappearance(self):
        w = InteractiveTabletopDashboard()
        w._start_game()

        canvas = w.preview_card.canvas
        initial_target_count = len(canvas.targets)
        self.assertEqual(initial_target_count, 7)

        target_to_click = canvas.targets[0]
        tx = (target_to_click.x / 1280.0) * canvas.width()
        ty = (target_to_click.y / 720.0) * canvas.height()

        # Simulate Mouse Press on target
        event = QMouseEvent(QEvent.MouseButtonPress, QPointF(tx, ty), QPointF(tx, ty), Qt.LeftButton, Qt.LeftButton, Qt.NoModifier)
        canvas.mousePressEvent(event)

        self.assertEqual(w.score, 10)
        self.assertEqual(w.hits, 1)
        self.assertEqual(w.total_clicks, 1)

        # Confirm target is replaced and count remains 7
        self.assertEqual(len(canvas.targets), 7)
        self.assertNotIn(target_to_click, canvas.targets)

    def test_missed_click_and_accuracy(self):
        w = InteractiveTabletopDashboard()
        w._start_game()
        canvas = w.preview_card.canvas

        target_to_click = canvas.targets[0]
        tx = (target_to_click.x / 1280.0) * canvas.width()
        ty = (target_to_click.y / 720.0) * canvas.height()

        # 1 Hit via Mouse Press
        event_hit = QMouseEvent(QEvent.MouseButtonPress, QPointF(tx, ty), QPointF(tx, ty), Qt.LeftButton, Qt.LeftButton, Qt.NoModifier)
        canvas.mousePressEvent(event_hit)

        self.assertEqual(w.hits, 1)
        self.assertEqual(w.total_clicks, 1)
        self.assertEqual(w.lbl_accuracy.text(), "100%")

        # 1 Miss via Mouse Press on empty space (0, 0)
        event_miss = QMouseEvent(QEvent.MouseButtonPress, QPointF(0, 0), QPointF(0, 0), Qt.LeftButton, Qt.LeftButton, Qt.NoModifier)
        canvas.mousePressEvent(event_miss)

        self.assertEqual(w.hits, 1)
        self.assertEqual(w.total_clicks, 2)
        self.assertEqual(w.lbl_accuracy.text(), "50%")

    def test_pause_ignores_clicks(self):
        w = InteractiveTabletopDashboard()
        w._start_game()
        w._toggle_pause_game()
        self.assertTrue(w.game_paused)

        canvas = w.preview_card.canvas
        target_to_click = canvas.targets[0]
        tx = (target_to_click.x / 1280.0) * canvas.width()
        ty = (target_to_click.y / 720.0) * canvas.height()

        event = QMouseEvent(QEvent.MouseButtonPress, QPointF(tx, ty), QPointF(tx, ty), Qt.LeftButton, Qt.LeftButton, Qt.NoModifier)
        canvas.mousePressEvent(event)

        self.assertEqual(w.score, 0)
        self.assertEqual(w.hits, 0)

    def test_restart_game(self):
        w = InteractiveTabletopDashboard()
        w._start_game()

        canvas = w.preview_card.canvas
        target_to_click = canvas.targets[0]
        tx = (target_to_click.x / 1280.0) * canvas.width()
        ty = (target_to_click.y / 720.0) * canvas.height()

        event = QMouseEvent(QEvent.MouseButtonPress, QPointF(tx, ty), QPointF(tx, ty), Qt.LeftButton, Qt.LeftButton, Qt.NoModifier)
        canvas.mousePressEvent(event)
        self.assertEqual(w.score, 10)

        w._restart_game()
        self.assertEqual(w.score, 0)
        self.assertEqual(w.hits, 0)
        self.assertEqual(w.total_clicks, 0)
        self.assertTrue(w.game_running)

    def test_timer_countdown_and_stop(self):
        w = InteractiveTabletopDashboard()
        w._start_game()
        w.time_left = 1
        w._on_timer_tick()
        self.assertFalse(w.game_running)
        self.assertTrue(w.game_over)


if __name__ == "__main__":
    unittest.main()
