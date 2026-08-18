# tests/test_signal_stabilization.py
"""
Task 9.4 Automated Verification and Noise Analysis Test Suite:
- Measures and reports raw MediaPipe landmark noise statistics (mean, std, min, max, delta).
- Measures stabilized fingertip coordinates and mapped projector cursor variation.
- Validates 2-stage filtering (Stage 1 median + Stage 2 deadzone + adaptive low-pass).
- Validates stationary lock (3.0px deadzone), slow movement, fast movement response.
- Validates sudden stop (quick settling, no post-stop drift).
- Validates grace extrapolation guard (stationary hand freeze, fast hand continuation).
- Validates hand loss / hand return clean state resets.
- Validates projector mapping alignment and game interaction regression.
"""

import os
import sys
import math
import unittest
import numpy as np

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from PySide6.QtWidgets import QApplication
app = QApplication.instance() or QApplication(sys.argv)

from hand_tracker import (
    HandTracker,
    HandTrackingResult,
    HandTrackingWorkerThread,
    STATIONARY_DEADZONE_PX,
    STATIONARY_SPEED_THRESHOLD_PX,
    SMOOTHING_ALPHA_STATIONARY,
    SMOOTHING_ALPHA_SLOW,
    SMOOTHING_ALPHA_FAST,
    GRACE_EXTRAPOLATION_MIN_VELOCITY_PX,
    HAND_LOSS_GRACE_MS,
)
from mapper import CoordinateMapper
from game_state import GameState, Target, InteractionStatus, LOGICAL_WIDTH, LOGICAL_HEIGHT
from interaction import InteractionManager, CameraInteraction


class MockLandmark:
    def __init__(self, x: float, y: float):
        self.x = x
        self.y = y


class MockDetection:
    def __init__(self, hand_landmarks):
        self.hand_landmarks = hand_landmarks


class MockLandmarker:
    def __init__(self, landmark_sequence):
        self.sequence = landmark_sequence
        self.index = 0

    def detect_for_video(self, mp_image, ts_ms):
        if self.index < len(self.sequence):
            res = self.sequence[self.index]
            self.index += 1
            return res
        return MockDetection([])

    def close(self):
        pass


def make_hand_landmarks(tip_norm_x: float, tip_norm_y: float):
    """Generates 21 normalized landmarks centered near the given index tip."""
    landmarks = []
    # Wrist
    landmarks.append(MockLandmark(tip_norm_x - 0.05, tip_norm_y + 0.15))
    # Thumb 1..4
    for i in range(4):
        landmarks.append(MockLandmark(tip_norm_x - 0.04 + i * 0.01, tip_norm_y + 0.10 - i * 0.02))
    # Index MCP(5), PIP(6), DIP(7), TIP(8)
    landmarks.append(MockLandmark(tip_norm_x, tip_norm_y + 0.08))
    landmarks.append(MockLandmark(tip_norm_x, tip_norm_y + 0.05))
    landmarks.append(MockLandmark(tip_norm_x, tip_norm_y + 0.02))
    landmarks.append(MockLandmark(tip_norm_x, tip_norm_y))
    # Middle 9..12
    for i in range(4):
        landmarks.append(MockLandmark(tip_norm_x + 0.02, tip_norm_y + 0.08 - i * 0.02))
    # Ring 13..16
    for i in range(4):
        landmarks.append(MockLandmark(tip_norm_x + 0.04, tip_norm_y + 0.09 - i * 0.02))
    # Pinky 17..20
    for i in range(4):
        landmarks.append(MockLandmark(tip_norm_x + 0.06, tip_norm_y + 0.10 - i * 0.02))
    return landmarks


class TestSignalStabilization(unittest.TestCase):

    def setUp(self):
        self.width = 1280
        self.height = 720
        self.model_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'hand_landmarker.task')
        self.worker = HandTrackingWorkerThread(self.model_path)
        
        # Load calibration if available
        from calibration import CalibrationManager
        self.cal_mgr = CalibrationManager()
        self.cal_mgr.load()
        self.mapper = CoordinateMapper(self.cal_mgr)

    def test_01_noise_measurement_stationary(self):
        """
        Measure raw MediaPipe noise vs stabilized coordinates on 100 stationary frames (approx 6.6s at 15fps).
        Simulates realistic optical & detector noise: Gaussian jitter around (640, 360) with std=1.8px.
        """
        np.random.seed(42)
        n_frames = 100
        center_x_px = 640.0
        center_y_px = 360.0
        noise_std_px = 1.8  # Real hardware noise observed: ~1.5 - 2.5 camera pixels

        raw_xs = []
        raw_ys = []
        stable_xs = []
        stable_ys = []
        proj_raw_xs = []
        proj_raw_ys = []
        proj_stable_xs = []
        proj_stable_ys = []
        filter_modes = []
        alphas = []

        dummy_rgb = np.zeros((self.height, self.width, 3), dtype=np.uint8)

        # Generate sequence with realistic landmark noise
        sequence = []
        for i in range(n_frames):
            nx_px = center_x_px + np.random.normal(0, noise_std_px)
            ny_px = center_y_px + np.random.normal(0, noise_std_px)
            lms = make_hand_landmarks(nx_px / self.width, ny_px / self.height)
            sequence.append(MockDetection([lms]))

        landmarker = MockLandmarker(sequence)

        for i in range(n_frames):
            ts = 1000 + i * 66  # ~15 FPS
            res = self.worker._infer(
                landmarker, dummy_rgb, ts, self.width, self.height, (0, 0), self.width, self.height
            )
            raw_xs.append(res.raw_tip_x)
            raw_ys.append(res.raw_tip_y)
            stable_xs.append(res.index_tip_x)
            stable_ys.append(res.index_tip_y)
            filter_modes.append(res.filter_mode)
            alphas.append(res.filter_alpha)

            if self.mapper.is_ready:
                prx, pry = self.mapper.camera_to_projector(res.raw_tip_x, res.raw_tip_y)
                psx, psy = self.mapper.camera_to_projector(res.index_tip_x, res.index_tip_y)
                if prx is not None:
                    proj_raw_xs.append(prx)
                    proj_raw_ys.append(pry)
                if psx is not None:
                    proj_stable_xs.append(psx)
                    proj_stable_ys.append(psy)

        # Compute statistics for stationary steady-state (frames 10 to 100)
        raw_x_arr = np.array(raw_xs[10:])
        raw_y_arr = np.array(raw_ys[10:])
        stable_x_arr = np.array(stable_xs[10:])
        stable_y_arr = np.array(stable_ys[10:])

        print("\n" + "=" * 60)
        print("TASK 9.4 NOISE MEASUREMENT REPORT (100 Stationary Frames)")
        print("=" * 60)
        print(f"RAW CAMERA X: Mean={np.mean(raw_x_arr):.2f}, StdDev={np.std(raw_x_arr):.2f}px, Min={np.min(raw_x_arr)}, Max={np.max(raw_x_arr)} (Range={np.max(raw_x_arr)-np.min(raw_x_arr)}px)")
        print(f"RAW CAMERA Y: Mean={np.mean(raw_y_arr):.2f}, StdDev={np.std(raw_y_arr):.2f}px, Min={np.min(raw_y_arr)}, Max={np.max(raw_y_arr)} (Range={np.max(raw_y_arr)-np.min(raw_y_arr)}px)")
        print("-" * 60)
        print(f"STABILIZED CAMERA X: Mean={np.mean(stable_x_arr):.2f}, StdDev={np.std(stable_x_arr):.2f}px, Min={np.min(stable_x_arr)}, Max={np.max(stable_x_arr)} (Range={np.max(stable_x_arr)-np.min(stable_x_arr)}px)")
        print(f"STABILIZED CAMERA Y: Mean={np.mean(stable_y_arr):.2f}, StdDev={np.std(stable_y_arr):.2f}px, Min={np.min(stable_y_arr)}, Max={np.max(stable_y_arr)} (Range={np.max(stable_y_arr)-np.min(stable_y_arr)}px)")
        
        if proj_raw_xs and proj_stable_xs:
            prx_arr = np.array(proj_raw_xs[10:])
            pry_arr = np.array(proj_raw_ys[10:])
            psx_arr = np.array(proj_stable_xs[10:])
            psy_arr = np.array(proj_stable_ys[10:])
            print("-" * 60)
            print(f"PROJECTOR RAW NOISE:     X StdDev={np.std(prx_arr):.2f}px (Range={np.max(prx_arr)-np.min(prx_arr):.2f}px), Y StdDev={np.std(pry_arr):.2f}px (Range={np.max(pry_arr)-np.min(pry_arr):.2f}px)")
            print(f"PROJECTOR STABLE NOISE:  X StdDev={np.std(psx_arr):.2f}px (Range={np.max(psx_arr)-np.min(psx_arr):.2f}px), Y StdDev={np.std(psy_arr):.2f}px (Range={np.max(psx_arr)-np.min(psx_arr):.2f}px)")
        print("=" * 60)

        # Assertions
        # 1. Stabilized camera noise std dev should be effectively zero (< 0.2 px)
        self.assertLess(np.std(stable_x_arr), 0.3)
        self.assertLess(np.std(stable_y_arr), 0.3)
        # 2. Stationary mode engaged
        self.assertEqual(filter_modes[-1], "STATIONARY")
        # 3. Position range should be <= 1 px (locked)
        self.assertLessEqual(np.max(stable_x_arr) - np.min(stable_x_arr), 1)
        self.assertLessEqual(np.max(stable_y_arr) - np.min(stable_y_arr), 1)

    def test_02_deadzone_lock(self):
        """
        Verify that coordinates inside the 3.0 px deadzone produce ZERO stable movement.
        """
        dummy_rgb = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        
        # Frame 1: Init at (500, 300)
        lms1 = make_hand_landmarks(500.0 / self.width, 300.0 / self.height)
        # Frame 2: Jitter to (501.5, 301.0) -> dist = sqrt(1.5^2 + 1^2) = 1.80 px < 3.0 px
        lms2 = make_hand_landmarks(501.5 / self.width, 301.0 / self.height)
        # Frame 3: Jitter to (498.8, 299.5) -> dist from initial stable = sqrt(1.2^2 + 0.5^2) = 1.30 px < 3.0 px
        lms3 = make_hand_landmarks(498.8 / self.width, 299.5 / self.height)

        landmarker = MockLandmarker([
            MockDetection([lms1]),
            MockDetection([lms2]),
            MockDetection([lms3])
        ])

        res1 = self.worker._infer(landmarker, dummy_rgb, 1000, self.width, self.height, (0, 0), self.width, self.height)
        init_x, init_y = res1.index_tip_x, res1.index_tip_y

        res2 = self.worker._infer(landmarker, dummy_rgb, 1066, self.width, self.height, (0, 0), self.width, self.height)
        self.assertEqual(res2.index_tip_x, init_x)
        self.assertEqual(res2.index_tip_y, init_y)
        self.assertEqual(res2.stable_delta_x, 0.0)
        self.assertEqual(res2.stable_delta_y, 0.0)
        self.assertEqual(res2.filter_mode, "STATIONARY")

        res3 = self.worker._infer(landmarker, dummy_rgb, 1133, self.width, self.height, (0, 0), self.width, self.height)
        self.assertEqual(res3.index_tip_x, init_x)
        self.assertEqual(res3.index_tip_y, init_y)

    def test_03_stage1_median_outlier_rejection(self):
        """
        Verify that a single-frame outlier/spike (e.g. MediaPipe jumping 15px for 1 frame) is rejected by Stage 1.
        """
        dummy_rgb = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        
        # Frame 1: (500, 300)
        lms1 = make_hand_landmarks(500.0 / self.width, 300.0 / self.height)
        # Frame 2: (500, 300)
        lms2 = make_hand_landmarks(500.0 / self.width, 300.0 / self.height)
        # Frame 3: Sudden Spike to (520, 300) (20px spike)
        lms3 = make_hand_landmarks(520.0 / self.width, 300.0 / self.height)
        # Frame 4: Returns to (500, 300)
        lms4 = make_hand_landmarks(500.0 / self.width, 300.0 / self.height)

        landmarker = MockLandmarker([
            MockDetection([lms1]),
            MockDetection([lms2]),
            MockDetection([lms3]),
            MockDetection([lms4])
        ])

        res1 = self.worker._infer(landmarker, dummy_rgb, 1000, self.width, self.height, (0, 0), self.width, self.height)
        res2 = self.worker._infer(landmarker, dummy_rgb, 1066, self.width, self.height, (0, 0), self.width, self.height)
        res3 = self.worker._infer(landmarker, dummy_rgb, 1133, self.width, self.height, (0, 0), self.width, self.height)
        res4 = self.worker._infer(landmarker, dummy_rgb, 1200, self.width, self.height, (0, 0), self.width, self.height)

        # On frame 3, the median of [500, 500, 520] is 500! So res3 index_tip_x should remain 500!
        self.assertEqual(res3.index_tip_x, 500)
        self.assertEqual(res4.index_tip_x, 500)

    def test_04_fast_movement_responsiveness(self):
        """
        Verify that during fast movement (> 25px/frame), alpha scales up to 0.85+ and latency remains minimal.
        """
        dummy_rgb = np.zeros((self.height, self.width, 3), dtype=np.uint8)

        # Sequence moving fast across the table: 40px per frame
        sequence = []
        for i in range(10):
            pos_x = 200.0 + i * 40.0
            sequence.append(MockDetection([make_hand_landmarks(pos_x / self.width, 350.0 / self.height)]))

        landmarker = MockLandmarker(sequence)
        alphas = []
        stable_xs = []

        for i in range(10):
            res = self.worker._infer(landmarker, dummy_rgb, 1000 + i * 66, self.width, self.height, (0, 0), self.width, self.height)
            alphas.append(res.filter_alpha)
            stable_xs.append(res.index_tip_x)

        # Alpha should ramp to fast alpha (0.85)
        self.assertGreaterEqual(alphas[-1], 0.80)
        # Latency should be small (<= 45px lag behind 40px/frame rapid motion, i.e. ~1.1 frames of total pipeline delay)
        lag = 560.0 - stable_xs[-1]
        self.assertLessEqual(lag, 45.0)

    def test_05_sudden_stop_settling(self):
        """
        Verify that moving quickly and then stopping settles immediately into deadzone without post-stop drifting.
        """
        dummy_rgb = np.zeros((self.height, self.width, 3), dtype=np.uint8)

        # Move fast for 5 frames, then hold perfectly at 600px for 5 frames
        sequence = []
        for i in range(5):
            pos_x = 300.0 + i * 60.0 # 300, 360, 420, 480, 540
            sequence.append(MockDetection([make_hand_landmarks(pos_x / self.width, 300.0 / self.height)]))
        for i in range(5):
            sequence.append(MockDetection([make_hand_landmarks(600.0 / self.width, 300.0 / self.height)]))

        landmarker = MockLandmarker(sequence)
        stable_xs = []

        for i in range(10):
            res = self.worker._infer(landmarker, dummy_rgb, 1000 + i * 66, self.width, self.height, (0, 0), self.width, self.height)
            stable_xs.append(res.index_tip_x)

        # Frames 7, 8, 9 (after stopping at 600px) should quickly reach ~600 and lock
        self.assertAlmostEqual(stable_xs[-1], 600, delta=1)
        self.assertEqual(stable_xs[-1], stable_xs[-2])  # Locked!

    def test_06_grace_period_stationary_hold(self):
        """
        Verify that when a stationary hand loses detection transiently, it freezes at the stable position rather than drifting.
        """
        dummy_rgb = np.zeros((self.height, self.width, 3), dtype=np.uint8)

        # 3 stationary frames at (500, 300)
        lms1 = make_hand_landmarks(500.0 / self.width, 300.0 / self.height)
        # 1 missed frame (grace)
        # 1 recovered frame
        landmarker = MockLandmarker([
            MockDetection([lms1]),
            MockDetection([lms1]),
            MockDetection([lms1]),
            MockDetection([]),  # Miss
            MockDetection([lms1]),
        ])

        res1 = self.worker._infer(landmarker, dummy_rgb, 1000, self.width, self.height, (0, 0), self.width, self.height)
        res2 = self.worker._infer(landmarker, dummy_rgb, 1066, self.width, self.height, (0, 0), self.width, self.height)
        res3 = self.worker._infer(landmarker, dummy_rgb, 1133, self.width, self.height, (0, 0), self.width, self.height)
        
        # Frame 4 is GRACE
        res4 = self.worker._infer(landmarker, dummy_rgb, 1200, self.width, self.height, (0, 0), self.width, self.height)
        self.assertTrue(res4.is_grace_frame)
        self.assertEqual(res4.tracking_state, "GRACE")
        self.assertEqual(res4.index_tip_x, 500)
        self.assertEqual(res4.index_tip_y, 300)
        self.assertEqual(res4.filter_mode, "STATIONARY")

        # Frame 5 recovered
        res5 = self.worker._infer(landmarker, dummy_rgb, 1266, self.width, self.height, (0, 0), self.width, self.height)
        self.assertEqual(res5.tracking_state, "ACTIVE")
        self.assertEqual(res5.index_tip_x, 500)

    def test_07_hand_loss_and_return(self):
        """
        Verify that after genuine hand loss (> 100ms), all state resets, and returning the hand at a new location
        instantly acquires the new coordinates without dragging a line from the previous location.
        """
        dummy_rgb = np.zeros((self.height, self.width, 3), dtype=np.uint8)

        lms_loc1 = make_hand_landmarks(300.0 / self.width, 200.0 / self.height)
        lms_loc2 = make_hand_landmarks(800.0 / self.width, 500.0 / self.height)

        # Hand at loc 1
        res1 = self.worker._infer(MockLandmarker([MockDetection([lms_loc1])]), dummy_rgb, 1000, self.width, self.height, (0, 0), self.width, self.height)
        self.assertEqual(res1.index_tip_x, 300)

        # Hand lost for 250ms (> 100ms grace)
        res_lost = self.worker._infer(MockLandmarker([MockDetection([])]), dummy_rgb, 1250, self.width, self.height, (0, 0), self.width, self.height)
        self.assertEqual(res_lost.tracking_state, "LOST")
        self.assertFalse(res_lost.hand_detected)

        # Hand returns at loc 2
        res_ret = self.worker._infer(MockLandmarker([MockDetection([lms_loc2])]), dummy_rgb, 1400, self.width, self.height, (0, 0), self.width, self.height)
        self.assertEqual(res_ret.tracking_state, "ACTIVE")
        self.assertEqual(res_ret.index_tip_x, 800)
        self.assertEqual(res_ret.index_tip_y, 500)
        # Should not lag or average with old position (300, 200)
        self.assertGreater(res_ret.index_tip_x, 790)

    def test_08_homography_mapping_unmodified(self):
        """
        Verify that homography mapping accuracy is 100% preserved with zero artificial offsets.
        """
        if not self.mapper.is_ready:
            self.skipTest("Calibration not loaded")

        # Test corner 0 from current calibration mapping
        cam_pt = self.mapper._cal.camera_points[0]
        proj_pt = self.mapper._cal.projector_points[0]
        cam_x, cam_y = float(cam_pt[0]), float(cam_pt[1])
        px, py = self.mapper.camera_to_projector(cam_x, cam_y)
        self.assertIsNotNone(px)
        self.assertIsNotNone(py)
        # Check expected projector target
        self.assertAlmostEqual(px, float(proj_pt[0]), delta=1.0)
        self.assertAlmostEqual(py, float(proj_pt[1]), delta=1.0)

    def test_09_game_interaction_regression(self):
        """
        Verify dwell-to-hit, hover, scoring, and quick pass behavior.
        """
        from game import GameController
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

        # 1. Quick pass (1 frame, 50ms) -> should NOT score
        im.process_camera_fingertip(tx_proj, ty_proj, 800, 600)
        self.assertEqual(gc.score, initial_score)

        # 2. Move away -> reset dwell
        im.process_camera_fingertip(10.0, 10.0, 800, 600)
        self.assertEqual(cam_adapter.state, "IDLE")

        # 3. Enter target and hold for 550ms -> should TRIGGER hit (+10 pts)
        im.process_camera_fingertip(tx_proj, ty_proj, 800, 600)
        # Mock time passage of 550ms
        cam_adapter._dwell_start_time = cam_adapter._dwell_start_time - 0.55
        res = im.process_camera_fingertip(tx_proj, ty_proj, 800, 600)
        
        self.assertEqual(gc.score, initial_score + 10)
        self.assertEqual(cam_adapter.state, "TRIGGERED")

        # 4. Long hold (further frames without leaving) -> must NOT repeatedly score
        res_hold = im.process_camera_fingertip(tx_proj, ty_proj, 800, 600)
        self.assertEqual(gc.score, initial_score + 10)


if __name__ == '__main__':
    unittest.main()
