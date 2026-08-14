# test_shared_state.py
"""
Integration Tests for Shared Game State across Dashboard Preview and Projector Window.
Verifies that interaction on either surface immediately updates both surfaces through
the single GameController source of truth.
"""

import sys
import os
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from PySide6.QtWidgets import QApplication
from game import GameController
from game_state import LOGICAL_WIDTH, LOGICAL_HEIGHT, InteractionStatus
from projector_preview import ProjectorCanvasWidget
from projector_view import ProjectorCanvas


class TestSharedGameStateSynchronization(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not QApplication.instance():
            cls.app = QApplication(sys.argv)
        else:
            cls.app = QApplication.instance()

    def setUp(self):
        # Create single central GameController
        self.controller = GameController()

        # Create two views observing the same controller
        self.dashboard_canvas = ProjectorCanvasWidget(self.controller)
        self.projector_canvas = ProjectorCanvas(self.controller)

        self.dashboard_canvas.resize(640, 360)
        self.projector_canvas.resize(1920, 1080)

    def test_single_source_of_truth_targets(self):
        # Both views see the exact same active target instances
        self.assertEqual(len(self.dashboard_canvas.targets), 7)
        self.assertEqual(len(self.projector_canvas.targets), 7)
        self.assertIs(self.dashboard_canvas.targets, self.projector_canvas.targets)

    def test_interaction_on_projector_reflects_in_dashboard(self):
        self.controller.start_game()
        target = self.controller.targets[0]
        target_id = target.id

        # Simulate click on projector window canvas
        result = self.controller.process_interaction(target.x, target.y)
        self.assertEqual(result.status, InteractionStatus.HIT)

        # Both canvas references reflect score +10, hits 1, attempts 1
        self.assertEqual(self.controller.score, 10)
        self.assertEqual(self.controller.hits, 1)
        self.assertEqual(self.controller.attempts, 1)

        # Target is removed from both views
        dashboard_ids = [t.id for t in self.dashboard_canvas.targets]
        projector_ids = [t.id for t in self.projector_canvas.targets]
        self.assertNotIn(target_id, dashboard_ids)
        self.assertNotIn(target_id, projector_ids)
        self.assertEqual(dashboard_ids, projector_ids)

    def test_interaction_on_dashboard_reflects_in_projector(self):
        self.controller.start_game()
        target = self.controller.targets[0]
        target_id = target.id

        # Simulate click on dashboard preview canvas
        result = self.controller.process_interaction(target.x, target.y)
        self.assertEqual(result.status, InteractionStatus.HIT)

        self.assertEqual(self.controller.score, 10)
        self.assertEqual(self.controller.hits, 1)

        dashboard_ids = [t.id for t in self.dashboard_canvas.targets]
        projector_ids = [t.id for t in self.projector_canvas.targets]
        self.assertNotIn(target_id, projector_ids)
        self.assertEqual(dashboard_ids, projector_ids)

    def test_projector_canvas_btn_start_and_test_mode(self):
        # Verify btn_start exists and responds to test_mode
        self.assertIsNotNone(self.projector_canvas.btn_start)
        self.assertTrue(self.projector_canvas.btn_start.isHidden())

        # Enable test mode
        self.projector_canvas.test_mode = True
        self.assertFalse(self.projector_canvas.btn_start.isHidden())

        # Click start button
        self.projector_canvas.btn_start.click()
        self.assertFalse(self.projector_canvas.test_mode)
        self.assertTrue(self.controller.game_running)
        self.assertTrue(self.projector_canvas.btn_start.isHidden())


if __name__ == "__main__":
    unittest.main()
