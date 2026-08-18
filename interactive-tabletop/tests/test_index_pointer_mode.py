"""
Unit and Integration Test Suite for TASK 9.5: Index-Finger-Only Pointer Mode.

Tests all required poses (POSE A through POSE H), rotation invariance (0, 45, 90, 180 deg),
temporal hysteresis, zero-finger-switching enforcement, and dwell-to-hit gameplay integration.
"""

import unittest
import math
import numpy as np
from typing import List, Tuple

# Mock MediaPipe structures
class MockLandmark:
    def __init__(self, x: float, y: float, z: float = 0.0):
        self.x = float(x)
        self.y = float(y)
        self.z = float(z)

class MockDetection:
    def __init__(self, hand_landmarks: List[List[MockLandmark]] = None):
        self.hand_landmarks = hand_landmarks if hand_landmarks is not None else []

class MockLandmarker:
    def __init__(self, detections: List[MockDetection]):
        self.detections = detections
        self.idx = 0

    def detect_for_video(self, mp_image, ts_ms):
        if self.idx < len(self.detections):
            res = self.detections[self.idx]
            self.idx += 1
            return res
        return MockDetection([])

    def close(self):
        pass


def build_hand_landmarks(
    wrist: Tuple[float, float],
    index_state: str = "EXTENDED",  # "EXTENDED" or "CURLED"
    middle_state: str = "CURLED",   # "EXTENDED" or "CURLED"
    ring_state: str = "CURLED",     # "EXTENDED" or "CURLED"
    pinky_state: str = "CURLED",    # "EXTENDED" or "CURLED"
    thumb_state: str = "CURLED",    # "EXTENDED" or "CURLED"
    angle_rad: float = 0.0          # rotation angle of hand in radians (0 = pointing UP in camera)
) -> List[MockLandmark]:
    """
    Builds realistic 21-landmark normalized hand coordinates rotated by angle_rad.
    When pointing up (angle_rad = 0):
    - Wrist is at base.
    - Extended finger has MCP -> PIP -> DIP -> TIP extending straight along the finger vector.
    - Curled finger has PIP bent at 90 deg and DIP/TIP bent back toward MCP/palm.
    """
    wx, wy = wrist

    def rot(dx: float, dy: float) -> Tuple[float, float]:
        cos_a = math.cos(angle_rad)
        sin_a = math.sin(angle_rad)
        rx = dx * cos_a - dy * sin_a
        ry = dx * sin_a + dy * cos_a
        return wx + rx, wy + ry

    lms = [MockLandmark(*rot(0.0, 0.0))] # 0: WRIST

    # 1-4: THUMB
    if thumb_state == "EXTENDED":
        lms.append(MockLandmark(*rot(-0.04, -0.04))) # 1: CMC
        lms.append(MockLandmark(*rot(-0.08, -0.07))) # 2: MCP
        lms.append(MockLandmark(*rot(-0.11, -0.10))) # 3: IP
        lms.append(MockLandmark(*rot(-0.14, -0.13))) # 4: TIP
    else:
        lms.append(MockLandmark(*rot(-0.03, -0.03))) # 1: CMC
        lms.append(MockLandmark(*rot(-0.05, -0.05))) # 2: MCP
        lms.append(MockLandmark(*rot(-0.04, -0.07))) # 3: IP
        lms.append(MockLandmark(*rot(-0.02, -0.07))) # 4: TIP (tucked)

    # 5-8: INDEX FINGER
    base_x = -0.03
    if index_state == "EXTENDED":
        lms.append(MockLandmark(*rot(base_x, -0.10))) # 5: MCP
        lms.append(MockLandmark(*rot(base_x, -0.16))) # 6: PIP
        lms.append(MockLandmark(*rot(base_x, -0.21))) # 7: DIP
        lms.append(MockLandmark(*rot(base_x, -0.26))) # 8: TIP
    else:
        lms.append(MockLandmark(*rot(base_x, -0.09))) # 5: MCP
        lms.append(MockLandmark(*rot(base_x, -0.14))) # 6: PIP
        lms.append(MockLandmark(*rot(base_x + 0.01, -0.11))) # 7: DIP (bent)
        lms.append(MockLandmark(*rot(base_x + 0.01, -0.08))) # 8: TIP (curled into palm)

    # 9-12: MIDDLE FINGER
    base_x = 0.0
    if middle_state == "EXTENDED":
        lms.append(MockLandmark(*rot(base_x, -0.11))) # 9: MCP
        lms.append(MockLandmark(*rot(base_x, -0.18))) # 10: PIP
        lms.append(MockLandmark(*rot(base_x, -0.24))) # 11: DIP
        lms.append(MockLandmark(*rot(base_x, -0.29))) # 12: TIP
    else:
        lms.append(MockLandmark(*rot(base_x, -0.10))) # 9: MCP
        lms.append(MockLandmark(*rot(base_x, -0.15))) # 10: PIP
        lms.append(MockLandmark(*rot(base_x + 0.01, -0.12))) # 11: DIP
        lms.append(MockLandmark(*rot(base_x + 0.01, -0.09))) # 12: TIP (curled)

    # 13-16: RING FINGER
    base_x = 0.03
    if ring_state == "EXTENDED":
        lms.append(MockLandmark(*rot(base_x, -0.10))) # 13: MCP
        lms.append(MockLandmark(*rot(base_x, -0.16))) # 14: PIP
        lms.append(MockLandmark(*rot(base_x, -0.21))) # 15: DIP
        lms.append(MockLandmark(*rot(base_x, -0.26))) # 16: TIP
    else:
        lms.append(MockLandmark(*rot(base_x, -0.09))) # 13: MCP
        lms.append(MockLandmark(*rot(base_x, -0.14))) # 14: PIP
        lms.append(MockLandmark(*rot(base_x + 0.01, -0.11))) # 15: DIP
        lms.append(MockLandmark(*rot(base_x + 0.01, -0.08))) # 16: TIP (curled)

    # 17-20: PINKY
    base_x = 0.06
    if pinky_state == "EXTENDED":
        lms.append(MockLandmark(*rot(base_x, -0.08))) # 17: MCP
        lms.append(MockLandmark(*rot(base_x, -0.13))) # 18: PIP
        lms.append(MockLandmark(*rot(base_x, -0.17))) # 19: DIP
        lms.append(MockLandmark(*rot(base_x, -0.21))) # 20: TIP
    else:
        lms.append(MockLandmark(*rot(base_x, -0.08))) # 17: MCP
        lms.append(MockLandmark(*rot(base_x, -0.12))) # 18: PIP
        lms.append(MockLandmark(*rot(base_x + 0.01, -0.10))) # 19: DIP
        lms.append(MockLandmark(*rot(base_x + 0.01, -0.07))) # 20: TIP (curled)

    return lms


class TestIndexPointerMode(unittest.TestCase):

    def setUp(self):
        import sys, os
        sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))
        from hand_tracker import HandTrackingWorkerThread
        self.worker = HandTrackingWorkerThread(model_path="dummy")
        self.width = 1280
        self.height = 720

    def test_01_pose_a_index_only_extended(self):
        """POSE A: Index extended, other fingers curled -> INDEX ACTIVE."""
        dummy_rgb = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        lms = build_hand_landmarks((0.5, 0.5), index_state="EXTENDED", middle_state="CURLED",
                                   ring_state="CURLED", pinky_state="CURLED", thumb_state="CURLED")

        # Feed 4 frames to surpass hysteresis (3 frames)
        for i in range(4):
            landmarker = MockLandmarker([MockDetection([lms])])
            res = self.worker._infer(landmarker, dummy_rgb, 1000 + i * 66, self.width, self.height, (0, 0), self.width, self.height)

        self.assertTrue(res.hand_detected)
        self.assertTrue(res.index_extended)
        self.assertFalse(res.middle_extended)
        self.assertFalse(res.ring_extended)
        self.assertFalse(res.pinky_extended)
        self.assertTrue(res.index_pointer_active)
        self.assertEqual(res.pointer_state, "INDEX_ACTIVE")

    def test_02_pose_b_all_fingers_open(self):
        """POSE B: All 5 fingers open -> INDEX ACTIVE, coordinates from index only."""
        dummy_rgb = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        lms = build_hand_landmarks((0.5, 0.5), index_state="EXTENDED", middle_state="EXTENDED",
                                   ring_state="EXTENDED", pinky_state="EXTENDED", thumb_state="EXTENDED")

        for i in range(4):
            landmarker = MockLandmarker([MockDetection([lms])])
            res = self.worker._infer(landmarker, dummy_rgb, 1000 + i * 66, self.width, self.height, (0, 0), self.width, self.height)

        self.assertTrue(res.hand_detected)
        self.assertTrue(res.index_extended)
        self.assertTrue(res.middle_extended)
        self.assertTrue(res.index_pointer_active)
        self.assertEqual(res.pointer_state, "INDEX_ACTIVE")

        # Index tip normalized x,y is base_x = -0.03, y = -0.26 relative to wrist (0.5, 0.5) => (0.47, 0.24)
        # Middle tip is (0.50, 0.21). Cursor must be near index tip (0.47 * 1280 = 601), NOT middle tip (640)
        self.assertAlmostEqual(res.index_tip_x, int(0.47 * self.width), delta=5)

    def test_03_pose_c_thumb_and_index_extended(self):
        """POSE C: Thumb extended + index extended -> INDEX ACTIVE, thumb does not control cursor."""
        dummy_rgb = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        lms = build_hand_landmarks((0.5, 0.5), index_state="EXTENDED", middle_state="CURLED",
                                   ring_state="CURLED", pinky_state="CURLED", thumb_state="EXTENDED")

        for i in range(4):
            landmarker = MockLandmarker([MockDetection([lms])])
            res = self.worker._infer(landmarker, dummy_rgb, 1000 + i * 66, self.width, self.height, (0, 0), self.width, self.height)

        self.assertTrue(res.index_pointer_active)
        self.assertEqual(res.pointer_state, "INDEX_ACTIVE")
        self.assertAlmostEqual(res.index_tip_x, int(0.47 * self.width), delta=5)

    def test_04_pose_d_middle_extended_index_curled(self):
        """POSE D: Middle extended + index curled -> INDEX INACTIVE, cursor does NOT switch to middle finger."""
        dummy_rgb = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        lms = build_hand_landmarks((0.5, 0.5), index_state="CURLED", middle_state="EXTENDED",
                                   ring_state="CURLED", pinky_state="CURLED", thumb_state="CURLED")

        for i in range(4):
            landmarker = MockLandmarker([MockDetection([lms])])
            res = self.worker._infer(landmarker, dummy_rgb, 1000 + i * 66, self.width, self.height, (0, 0), self.width, self.height)

        self.assertTrue(res.hand_detected)
        self.assertFalse(res.index_extended)
        self.assertTrue(res.middle_extended)
        # CRITICAL: Pointer must be INACTIVE, NOT switched to middle finger!
        self.assertFalse(res.index_pointer_active)
        self.assertEqual(res.pointer_state, "INDEX_INACTIVE")

    def test_05_pose_e_and_f_ring_pinky_extended(self):
        """POSE E & F: Ring or pinky extended + index curled -> INDEX INACTIVE."""
        dummy_rgb = np.zeros((self.height, self.width, 3), dtype=np.uint8)

        # Ring extended
        lms_ring = build_hand_landmarks((0.5, 0.5), index_state="CURLED", ring_state="EXTENDED")
        for i in range(4):
            landmarker = MockLandmarker([MockDetection([lms_ring])])
            res = self.worker._infer(landmarker, dummy_rgb, 1000 + i * 66, self.width, self.height, (0, 0), self.width, self.height)
        self.assertFalse(res.index_pointer_active)
        self.assertEqual(res.pointer_state, "INDEX_INACTIVE")

        # Pinky extended
        lms_pinky = build_hand_landmarks((0.5, 0.5), index_state="CURLED", pinky_state="EXTENDED")
        for i in range(4):
            landmarker = MockLandmarker([MockDetection([lms_pinky])])
            res = self.worker._infer(landmarker, dummy_rgb, 2000 + i * 66, self.width, self.height, (0, 0), self.width, self.height)
        self.assertFalse(res.index_pointer_active)
        self.assertEqual(res.pointer_state, "INDEX_INACTIVE")

    def test_06_pose_g_and_h_other_finger_motion_cross_confusion(self):
        """POSE G & H: Index extended and stationary while middle or thumb moves rapidly. Cursor stays at index."""
        dummy_rgb = np.zeros((self.height, self.width, 3), dtype=np.uint8)

        # Activate index pointer
        lms0 = build_hand_landmarks((0.5, 0.5), index_state="EXTENDED", middle_state="CURLED", thumb_state="CURLED")
        for i in range(4):
            landmarker = MockLandmarker([MockDetection([lms0])])
            res0 = self.worker._infer(landmarker, dummy_rgb, 1000 + i * 66, self.width, self.height, (0, 0), self.width, self.height)

        initial_index_x = res0.index_tip_x
        initial_index_y = res0.index_tip_y

        # Now rapidly move middle finger between extended and curled across 10 frames
        for i in range(10):
            mid_st = "EXTENDED" if (i % 2 == 0) else "CURLED"
            thb_st = "EXTENDED" if (i % 3 == 0) else "CURLED"
            lms_dyn = build_hand_landmarks((0.5, 0.5), index_state="EXTENDED", middle_state=mid_st, thumb_state=thb_st)
            landmarker = MockLandmarker([MockDetection([lms_dyn])])
            res = self.worker._infer(landmarker, dummy_rgb, 1500 + i * 66, self.width, self.height, (0, 0), self.width, self.height)

            self.assertTrue(res.index_pointer_active)
            # Cursor coordinate must NOT jump or follow moving middle/thumb
            self.assertEqual(res.index_tip_x, initial_index_x)
            self.assertEqual(res.index_tip_y, initial_index_y)

    def test_07_temporal_hysteresis(self):
        """Verify that state does not flicker on single-frame glitches and requires exactly 3 consecutive frames."""
        dummy_rgb = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        lms_ext = build_hand_landmarks((0.5, 0.5), index_state="EXTENDED")
        lms_curl = build_hand_landmarks((0.5, 0.5), index_state="CURLED")

        # Frame 1: Extended -> counter = 1 -> still INACTIVE
        r1 = self.worker._infer(MockLandmarker([MockDetection([lms_ext])]), dummy_rgb, 1000, self.width, self.height, (0, 0), self.width, self.height)
        self.assertFalse(r1.index_pointer_active)

        # Frame 2: Extended -> counter = 2 -> still INACTIVE
        r2 = self.worker._infer(MockLandmarker([MockDetection([lms_ext])]), dummy_rgb, 1066, self.width, self.height, (0, 0), self.width, self.height)
        self.assertFalse(r2.index_pointer_active)

        # Frame 3: Extended -> counter = 3 -> ACTIVE!
        r3 = self.worker._infer(MockLandmarker([MockDetection([lms_ext])]), dummy_rgb, 1133, self.width, self.height, (0, 0), self.width, self.height)
        self.assertTrue(r3.index_pointer_active)

        # Frame 4: 1-frame glitch/curl -> counter = 1 -> remains ACTIVE (hysteresis protects against glitch!)
        r4 = self.worker._infer(MockLandmarker([MockDetection([lms_curl])]), dummy_rgb, 1200, self.width, self.height, (0, 0), self.width, self.height)
        self.assertTrue(r4.index_pointer_active)

        # Frame 5: Extended again -> restores active counter -> still ACTIVE
        r5 = self.worker._infer(MockLandmarker([MockDetection([lms_ext])]), dummy_rgb, 1266, self.width, self.height, (0, 0), self.width, self.height)
        self.assertTrue(r5.index_pointer_active)

        # Frame 6, 7, 8: 3 consecutive curled frames -> DEACTIVATES cleanly
        self.worker._infer(MockLandmarker([MockDetection([lms_curl])]), dummy_rgb, 1333, self.width, self.height, (0, 0), self.width, self.height)
        self.worker._infer(MockLandmarker([MockDetection([lms_curl])]), dummy_rgb, 1400, self.width, self.height, (0, 0), self.width, self.height)
        r8 = self.worker._infer(MockLandmarker([MockDetection([lms_curl])]), dummy_rgb, 1466, self.width, self.height, (0, 0), self.width, self.height)
        self.assertFalse(r8.index_pointer_active)

    def test_08_rotation_invariance(self):
        """Verify that index extension detection works across 0, 45, 90 (sideways), and 180 deg orientations."""
        dummy_rgb = np.zeros((self.height, self.width, 3), dtype=np.uint8)

        angles_deg = [0.0, 45.0, 90.0, 135.0, 180.0, -45.0, -90.0]
        for deg in angles_deg:
            rad = math.radians(deg)
            # Test extended
            lms_ext = build_hand_landmarks((0.5, 0.5), index_state="EXTENDED", angle_rad=rad)
            for i in range(4):
                res = self.worker._infer(MockLandmarker([MockDetection([lms_ext])]), dummy_rgb, 1000 + i * 66, self.width, self.height, (0, 0), self.width, self.height)
            self.assertTrue(res.index_pointer_active, f"Failed to detect extended index at {deg} degrees rotation")

            # Test curled at same rotation
            lms_curl = build_hand_landmarks((0.5, 0.5), index_state="CURLED", angle_rad=rad)
            for i in range(4):
                res_c = self.worker._infer(MockLandmarker([MockDetection([lms_curl])]), dummy_rgb, 2000 + i * 66, self.width, self.height, (0, 0), self.width, self.height)
            self.assertFalse(res_c.index_pointer_active, f"Failed to detect curled index at {deg} degrees rotation")

    def test_09_game_dwell_interaction_with_pointer_gating(self):
        """Verify that interaction manager processes hits only when index pointer is active, and halts when curled."""
        from game import GameController
        from interaction import InteractionManager
        from game_state import LOGICAL_WIDTH, LOGICAL_HEIGHT

        gc = GameController()
        gc.start_game()

        im = InteractionManager(gc)
        cam_adapter = im.camera_adapter
        cam_adapter.set_dwell_time_ms(500)

        # Get first active target
        t = gc.targets[0]
        tx_proj = (t.x / LOGICAL_WIDTH) * 800.0
        ty_proj = (t.y / LOGICAL_HEIGHT) * 600.0

        initial_score = gc.score

        # Step 1: Hover with index active -> DWELLING
        im.process_camera_fingertip(tx_proj, ty_proj, 800, 600)
        self.assertEqual(cam_adapter.state, "HOVERING")

        # Step 2: Index curls (pointer inactive) -> handle_camera_hand_lost() called by dashboard
        im.handle_camera_hand_lost()
        self.assertEqual(cam_adapter.state, "IDLE")

        # Step 3: Index extends again over target -> dwell 550ms -> HIT!
        im.process_camera_fingertip(tx_proj, ty_proj, 800, 600)
        cam_adapter._dwell_start_time = cam_adapter._dwell_start_time - 0.55
        res = im.process_camera_fingertip(tx_proj, ty_proj, 800, 600)

        self.assertEqual(gc.score, initial_score + 10)
        self.assertEqual(cam_adapter.state, "TRIGGERED")


if __name__ == "__main__":
    unittest.main()
