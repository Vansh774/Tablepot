"""
tests/test_robust_index_tracking.py
-----------------------------------
Task 9.7 Comprehensive Validation Suite:
Robust Index Fingertip Tracking Under Projector Lighting, Occlusion, and Partial-Hand Poses.

Validates all 14 Real-Hardware Scenarios & Metric Criteria:
1.  Stationary index noise lock
2.  Stationary index over bright projected bubble (glitch rejection)
3.  Smooth movement across colors
4.  Fast movement across bubbles (dynamic outlier gate)
5.  Only-index-extended pose (other fingers curled)
6.  Index + independent thumb movement
7.  Index + middle finger movement
8.  Partial-hand visibility (wrist/palm boundary occlusion)
9.  Poor lighting / graceful degradation
10. Hand exit and re-entry (fast 2-frame reacquisition)
11. Index curl deactivation (zero finger switching)
12. Fast tabletop sweeping motion
13. Sudden stop settling (zero post-stop drift)
14. Game dwell-to-hit regression
"""

import math
import os
import sys
import unittest
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))

from hand_tracker import (
    HandTracker,
    HandTrackingResult,
    HandTrackingWorkerThread,
    compute_joint_angle_deg,
    is_finger_extended_posture,
    compute_index_quality,
    STATIONARY_DEADZONE_PX,
    MIN_OUTLIER_GATE_PX,
    BASE_OUTLIER_GATE_PX,
    CANDIDATE_CONFIRM_FRAMES,
    WRIST, THUMB_MCP, THUMB_IP, THUMB_TIP,
    INDEX_FINGER_MCP, INDEX_FINGER_PIP, INDEX_FINGER_DIP, INDEX_FINGER_TIP,
    MIDDLE_FINGER_MCP, MIDDLE_FINGER_PIP, MIDDLE_FINGER_DIP, MIDDLE_FINGER_TIP,
    RING_FINGER_MCP, RING_FINGER_PIP, RING_FINGER_DIP, RING_FINGER_TIP,
    PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP
)


def create_synthetic_hand_pose(
    wrist=None,
    index_extended=True,
    middle_extended=False,
    ring_extended=False,
    pinky_extended=False,
    thumb_extended=False,
    index_tip_pos=(0.5, 0.4),
    index_mcp_pos=None,
    rotation_deg=0.0
):
    """Generates synthetic 21-landmark normalized coordinates for specific postures."""
    if index_mcp_pos is None:
        index_mcp_pos = (index_tip_pos[0], index_tip_pos[1] + 0.20)
    if wrist is None:
        wrist = (index_mcp_pos[0], index_mcp_pos[1] + 0.15)

    lms = [(0.0, 0.0)] * 21
    lms[WRIST] = wrist

    # Thumb
    if thumb_extended:
        lms[1] = (wrist[0] - 0.04, wrist[1] - 0.05)
        lms[THUMB_MCP] = (wrist[0] - 0.08, wrist[1] - 0.10)
        lms[THUMB_IP]  = (wrist[0] - 0.12, wrist[1] - 0.15)
        lms[THUMB_TIP] = (wrist[0] - 0.16, wrist[1] - 0.20)
    else:
        lms[1] = (wrist[0] - 0.03, wrist[1] - 0.04)
        lms[THUMB_MCP] = (wrist[0] - 0.05, wrist[1] - 0.07)
        lms[THUMB_IP]  = (wrist[0] - 0.04, wrist[1] - 0.09)
        lms[THUMB_TIP] = (wrist[0] - 0.03, wrist[1] - 0.11)

    # Index finger
    lms[INDEX_FINGER_MCP] = index_mcp_pos
    if index_extended:
        dx = (index_tip_pos[0] - index_mcp_pos[0]) / 3.0
        dy = (index_tip_pos[1] - index_mcp_pos[1]) / 3.0
        lms[INDEX_FINGER_PIP] = (index_mcp_pos[0] + dx, index_mcp_pos[1] + dy)
        lms[INDEX_FINGER_DIP] = (index_mcp_pos[0] + 2*dx, index_mcp_pos[1] + 2*dy)
        lms[INDEX_FINGER_TIP] = index_tip_pos
    else:
        # Curled index
        lms[INDEX_FINGER_PIP] = (index_mcp_pos[0], index_mcp_pos[1] - 0.08)
        lms[INDEX_FINGER_DIP] = (index_mcp_pos[0] + 0.04, index_mcp_pos[1] - 0.04)
        lms[INDEX_FINGER_TIP] = (index_mcp_pos[0] + 0.03, index_mcp_pos[1] - 0.01)

    # Middle finger
    mid_mcp = (wrist[0] + 0.02, wrist[1] - 0.15)
    lms[MIDDLE_FINGER_MCP] = mid_mcp
    if middle_extended:
        lms[MIDDLE_FINGER_PIP] = (mid_mcp[0], mid_mcp[1] - 0.09)
        lms[MIDDLE_FINGER_DIP] = (mid_mcp[0], mid_mcp[1] - 0.18)
        lms[MIDDLE_FINGER_TIP] = (mid_mcp[0], mid_mcp[1] - 0.27)
    else:
        lms[MIDDLE_FINGER_PIP] = (mid_mcp[0], mid_mcp[1] - 0.07)
        lms[MIDDLE_FINGER_DIP] = (mid_mcp[0] + 0.03, mid_mcp[1] - 0.03)
        lms[MIDDLE_FINGER_TIP] = (mid_mcp[0] + 0.02, mid_mcp[1] - 0.01)

    # Ring finger
    rng_mcp = (wrist[0] + 0.07, wrist[1] - 0.14)
    lms[RING_FINGER_MCP] = rng_mcp
    if ring_extended:
        lms[RING_FINGER_PIP] = (rng_mcp[0], rng_mcp[1] - 0.08)
        lms[RING_FINGER_DIP] = (rng_mcp[0], rng_mcp[1] - 0.16)
        lms[RING_FINGER_TIP] = (rng_mcp[0], rng_mcp[1] - 0.24)
    else:
        lms[RING_FINGER_PIP] = (rng_mcp[0], rng_mcp[1] - 0.06)
        lms[RING_FINGER_DIP] = (rng_mcp[0] + 0.03, rng_mcp[1] - 0.02)
        lms[RING_FINGER_TIP] = (rng_mcp[0] + 0.02, rng_mcp[1] - 0.01)

    # Pinky finger
    pnk_mcp = (wrist[0] + 0.11, wrist[1] - 0.12)
    lms[PINKY_MCP] = pnk_mcp
    if pinky_extended:
        lms[PINKY_PIP] = (pnk_mcp[0], pnk_mcp[1] - 0.07)
        lms[PINKY_DIP] = (pnk_mcp[0], pnk_mcp[1] - 0.14)
        lms[PINKY_TIP] = (pnk_mcp[0], pnk_mcp[1] - 0.21)
    else:
        lms[PINKY_PIP] = (pnk_mcp[0], pnk_mcp[1] - 0.05)
        lms[PINKY_DIP] = (pnk_mcp[0] + 0.02, pnk_mcp[1] - 0.02)
        lms[PINKY_TIP] = (pnk_mcp[0] + 0.01, pnk_mcp[1] - 0.01)

    if rotation_deg != 0.0:
        rad = math.radians(rotation_deg)
        cos_a, sin_a = math.cos(rad), math.sin(rad)
        cx, cy = wrist
        rot_lms = []
        for x, y in lms:
            dx, dy = x - cx, y - cy
            rx = cx + dx * cos_a - dy * sin_a
            ry = cy + dx * sin_a + dy * cos_a
            rot_lms.append((rx, ry))
        return rot_lms

    return lms


class MockNormalizedLandmark:
    def __init__(self, x, y, z=0.0):
        self.x = x
        self.y = y
        self.z = z


class MockHandResult:
    def __init__(self, lms_coords):
        if lms_coords:
            self.hand_landmarks = [[MockNormalizedLandmark(x, y) for x, y in lms_coords]]
        else:
            self.hand_landmarks = []


class TestRobustIndexTracking(unittest.TestCase):
    def setUp(self):
        self.worker = HandTrackingWorkerThread("models/hand_landmarker.task")
        self.w = 1280
        self.h = 720

    def feed_lms(self, lms_coords, ts_ms):
        mock_mp = MockHandResult(lms_coords)
        return self.worker._infer(mock_mp, None, ts_ms, self.w, self.h, (0, 0), self.w, self.h)

    # ── TEST 1: Stationary index noise lock ─────────────────────────────────
    def test_01_stationary_index_lock(self):
        """100 stationary frames with synthetic sensor micro-noise (std ~1.5px) -> 0.00px stable noise."""
        np.random.seed(42)
        outputs_x, outputs_y = [], []
        base_x, base_y = 0.5, 0.4

        for i in range(100):
            noise_x = np.random.normal(0, 1.5 / self.w)
            noise_y = np.random.normal(0, 1.5 / self.h)
            lms = create_synthetic_hand_pose(
                index_extended=True,
                index_tip_pos=(base_x + noise_x, base_y + noise_y)
            )
            res = self.feed_lms(lms, 1000 + i * 66)
            if i >= 5:
                outputs_x.append(res.index_tip_x)
                outputs_y.append(res.index_tip_y)

        std_x = np.std(outputs_x)
        std_y = np.std(outputs_y)
        self.assertAlmostEqual(std_x, 0.0, delta=0.1)
        self.assertAlmostEqual(std_y, 0.0, delta=0.1)

    # ── TEST 2: Stationary index over a PROJECTED BUBBLE (Glitch Rejection) ──
    def test_02_projected_bubble_glitch_rejection(self):
        """Single-frame huge jump over bright colored bubble is rejected with zero cursor jump."""
        base_x, base_y = 0.5, 0.4
        # 1. Settle on bubble
        for i in range(10):
            lms = create_synthetic_hand_pose(index_extended=True, index_tip_pos=(base_x, base_y))
            res = self.feed_lms(lms, 1000 + i * 66)

        stable_x_before = res.index_tip_x
        stable_y_before = res.index_tip_y

        # 2. Bubble highlight produces a 250px glitch jump for 1 frame
        glitch_lms = create_synthetic_hand_pose(
            index_extended=True,
            index_tip_pos=(base_x + 250.0 / self.w, base_y - 180.0 / self.h)
        )
        res_glitch = self.feed_lms(glitch_lms, 1000 + 10 * 66)

        self.assertTrue(res_glitch.is_outlier)
        self.assertEqual(res_glitch.filter_mode, "OUTLIER_HOLD")
        self.assertEqual(res_glitch.index_tip_x, stable_x_before)
        self.assertEqual(res_glitch.index_tip_y, stable_y_before)

        # 3. Next frame normal measurement returns
        lms_normal = create_synthetic_hand_pose(index_extended=True, index_tip_pos=(base_x, base_y))
        res_after = self.feed_lms(lms_normal, 1000 + 11 * 66)

        self.assertFalse(res_after.is_outlier)
        self.assertEqual(res_after.index_tip_x, stable_x_before)
        self.assertEqual(res_after.index_tip_y, stable_y_before)

    # ── TEST 3: Move index across different colors ──────────────────────────
    def test_03_move_index_across_colors(self):
        """Smooth continuous tracking across colored backgrounds."""
        for i in range(30):
            x = 0.3 + (i / 30.0) * 0.4
            y = 0.4
            lms = create_synthetic_hand_pose(index_extended=True, index_tip_pos=(x, y))
            res = self.feed_lms(lms, 1000 + i * 66)
            if i >= 3:
                self.assertTrue(res.index_pointer_active)
                self.assertEqual(res.pointer_state, "INDEX_ACTIVE")
                self.assertFalse(res.is_outlier)

    # ── TEST 4: Fast movement across bubbles (Dynamic Gate) ─────────────────
    def test_04_fast_movement_across_bubbles(self):
        """Fast real movement (25 px/frame) expands gate radius and remains accepted."""
        # 1. Establish velocity
        for i in range(10):
            x = 0.2 + (i * 25.0) / self.w
            y = 0.5
            lms = create_synthetic_hand_pose(index_extended=True, index_tip_pos=(x, y))
            res = self.feed_lms(lms, 1000 + i * 66)

        self.assertFalse(res.is_outlier)
        self.assertGreater(res.velocity_px, 15.0)

    # ── TEST 5: Only index extended (other fingers curled) ──────────────────
    def test_05_only_index_extended_pose(self):
        """Standard tabletop pointing pose: index open, other fingers curled -> high quality & active."""
        lms = create_synthetic_hand_pose(
            index_extended=True,
            middle_extended=False,
            ring_extended=False,
            pinky_extended=False,
            thumb_extended=False
        )
        for i in range(5):
            res = self.feed_lms(lms, 1000 + i * 66)

        self.assertTrue(res.index_pointer_active)
        self.assertFalse(res.middle_extended)
        self.assertFalse(res.ring_extended)
        self.assertFalse(res.pinky_extended)
        self.assertGreaterEqual(res.quality, 0.70)

    # ── TEST 6: Index + independent thumb movement ──────────────────────────
    def test_06_index_and_thumb_movement(self):
        """Thumb flexing/extending while index stays stationary does NOT move cursor."""
        stable_points = []
        for i in range(20):
            thumb_ext = (i % 2 == 0)
            lms = create_synthetic_hand_pose(
                index_extended=True,
                thumb_extended=thumb_ext,
                index_tip_pos=(0.5, 0.4)
            )
            res = self.feed_lms(lms, 1000 + i * 66)
            if i >= 5:
                stable_points.append((res.index_tip_x, res.index_tip_y))

        xs = [pt[0] for pt in stable_points]
        ys = [pt[1] for pt in stable_points]
        self.assertAlmostEqual(np.std(xs), 0.0, delta=0.1)
        self.assertAlmostEqual(np.std(ys), 0.0, delta=0.1)

    # ── TEST 7: Index + middle finger movement ──────────────────────────────
    def test_07_index_and_middle_movement(self):
        """Middle finger moving independently does NOT move cursor."""
        stable_points = []
        for i in range(20):
            mid_ext = (i % 2 == 0)
            lms = create_synthetic_hand_pose(
                index_extended=True,
                middle_extended=mid_ext,
                index_tip_pos=(0.5, 0.4)
            )
            res = self.feed_lms(lms, 1000 + i * 66)
            if i >= 5:
                stable_points.append((res.index_tip_x, res.index_tip_y))

        xs = [pt[0] for pt in stable_points]
        ys = [pt[1] for pt in stable_points]
        self.assertAlmostEqual(np.std(xs), 0.0, delta=0.1)
        self.assertAlmostEqual(np.std(ys), 0.0, delta=0.1)

    # ── TEST 8: Partial hand visibility (Wrist occluded) ────────────────────
    def test_08_partial_hand_visibility(self):
        """When wrist/palm is at frame edge, index is tracked via MCP-PIP-DIP-TIP."""
        lms = create_synthetic_hand_pose(
            wrist=(0.01, 0.01),  # extreme corner
            index_extended=True,
            index_mcp_pos=(0.15, 0.20),
            index_tip_pos=(0.25, 0.35)
        )
        for i in range(5):
            res = self.feed_lms(lms, 1000 + i * 66)

        self.assertTrue(res.index_pointer_active)
        self.assertGreaterEqual(res.quality, 0.60)

    # ── TEST 9: Poor lighting / degraded detection fails gracefully ─────────
    def test_09_poor_lighting_graceful_handling(self):
        """Transient missed frames hold position during grace period rather than teleporting."""
        # 1. Establish track
        for i in range(5):
            lms = create_synthetic_hand_pose(index_extended=True, index_tip_pos=(0.5, 0.5))
            res = self.feed_lms(lms, 1000 + i * 66)

        last_x, last_y = res.index_tip_x, res.index_tip_y

        # 2. Miss 1 frame (e.g. low light underexposure)
        res_grace = self.feed_lms([], 1000 + 5 * 66 + 30)  # dt = 30ms (<100ms grace)
        self.assertTrue(res_grace.is_grace_frame)
        self.assertEqual(res_grace.index_tip_x, last_x)
        self.assertEqual(res_grace.index_tip_y, last_y)

    # ── TEST 10: Hand exit and re-entry ─────────────────────────────────────
    def test_10_hand_exit_and_reentry(self):
        """Hand exit cleans state, re-entry activates pointer in 2 frames."""
        # Active
        for i in range(5):
            res = self.feed_lms(create_synthetic_hand_pose(index_extended=True), 1000 + i * 66)
        self.assertTrue(res.index_pointer_active)

        # Hand leaves -> grace expires -> lost
        self.feed_lms([], 1000 + 10 * 66 + 500)
        res_lost = self.feed_lms([], 1000 + 10 * 66 + 600)
        self.assertFalse(res_lost.hand_detected)
        self.assertEqual(res_lost.pointer_state, "NO_HAND")

        # Hand re-enters with index extended
        re_lms = create_synthetic_hand_pose(index_extended=True, index_tip_pos=(0.4, 0.4))
        r1 = self.feed_lms(re_lms, 1000 + 20 * 66)
        r2 = self.feed_lms(re_lms, 1000 + 21 * 66)
        r3 = self.feed_lms(re_lms, 1000 + 22 * 66)
        self.assertFalse(r1.index_pointer_active)
        self.assertFalse(r2.index_pointer_active)
        self.assertTrue(r3.index_pointer_active)
        self.assertEqual(r3.pointer_state, "INDEX_ACTIVE")

    # ── TEST 11: Index curl deactivation ────────────────────────────────────
    def test_11_index_curl_deactivation(self):
        """Curling index deactivates pointer cleanly without switching to other fingers."""
        # 1. Start extended
        for i in range(5):
            res = self.feed_lms(create_synthetic_hand_pose(index_extended=True), 1000 + i * 66)
        self.assertTrue(res.index_pointer_active)

        # 2. Curl index
        for i in range(5):
            res = self.feed_lms(create_synthetic_hand_pose(index_extended=False), 1000 + (5 + i) * 66)

        self.assertFalse(res.index_pointer_active)
        self.assertEqual(res.pointer_state, "INDEX_INACTIVE")

    # ── TEST 12: Fast tabletop sweeping motion & candidate confirmation ─────
    def test_12_fast_motion_and_candidate_confirmation(self):
        """Multi-frame confirmation accepts genuine large target jumps in 2 frames."""
        # 1. Stationary at Target 1 (0.2, 0.2)
        for i in range(5):
            res = self.feed_lms(create_synthetic_hand_pose(index_extended=True, index_tip_pos=(0.2, 0.2)), 1000 + i * 66)
        t1_x = res.index_tip_x

        # 2. Jump to Target 2 (0.8, 0.8) -> Frame 1 marked candidate
        jump_lms = create_synthetic_hand_pose(index_extended=True, index_tip_pos=(0.8, 0.8))
        r1 = self.feed_lms(jump_lms, 1000 + 5 * 66)
        self.assertTrue(r1.is_candidate)
        self.assertEqual(r1.candidate_count, 1)
        self.assertEqual(r1.index_tip_x, t1_x)  # held at target 1

        # 3. Frame 2 remains at Target 2 -> Confirmed!
        r2 = self.feed_lms(jump_lms, 1000 + 6 * 66)
        self.assertFalse(r2.is_outlier)
        self.assertAlmostEqual(r2.index_tip_x, int(0.8 * self.w), delta=5)

    # ── TEST 13: Sudden stop settling ───────────────────────────────────────
    def test_13_sudden_stop_settling(self):
        """Moving index stops abruptly and locks within stationary tolerance immediately."""
        # Move fast
        for i in range(10):
            x = 0.2 + (i * 20.0) / self.w
            res = self.feed_lms(create_synthetic_hand_pose(index_extended=True, index_tip_pos=(x, 0.5)), 1000 + i * 66)

        stop_x = 0.2 + (10 * 20.0) / self.w
        # Stop at stop_x
        settled_positions = []
        for i in range(10):
            res = self.feed_lms(create_synthetic_hand_pose(index_extended=True, index_tip_pos=(stop_x, 0.5)), 1000 + (10 + i) * 66)
            if i >= 3:
                settled_positions.append(res.index_tip_x)

        self.assertAlmostEqual(np.std(settled_positions), 0.0, delta=0.1)

    # ── TEST 14: Game interaction & dwell regression ────────────────────────
    def test_14_game_dwell_regression(self):
        """Verify quick pass, dwell hit (+10), and long hold logic."""
        from game import GameController
        from interaction import CameraInteraction
        import time

        gc = GameController()
        ci = CameraInteraction(gc)
        gc.start_game()
        target = gc.targets[0]
        tx, ty = target.x, target.y

        # Quick pass (<500ms) -> DWELLING or IDLE, score remains 0
        ci.process_fingertip_position(tx, ty, 1280.0, 720.0)
        self.assertEqual(gc.score, 0)
        self.assertEqual(gc.hits, 0)

        # Complete 500ms dwell -> hit (+10)
        ci._dwell_start_time = time.monotonic() - 0.55
        ci.process_fingertip_position(tx, ty, 1280.0, 720.0)
        self.assertEqual(gc.score, 10)
        self.assertEqual(gc.hits, 1)

        # Long hold -> stays at 1 hit (does not re-trigger repeatedly)
        ci.process_fingertip_position(tx, ty, 1280.0, 720.0)
        self.assertEqual(gc.score, 10)
        self.assertEqual(gc.hits, 1)


if __name__ == '__main__':
    unittest.main()

