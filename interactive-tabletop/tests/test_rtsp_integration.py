# test_rtsp_integration.py
"""
10-step Comprehensive RTSP Validation Test Suite for Interactive Tabletop System.
Validates camera connection lifecycle, FFmpeg TCP backend, frame acquisition,
telemetry, reconnection, and UI integration against the live RTSP stream.
"""

import sys
import os
import time
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from PySide6.QtWidgets import QApplication
from camera import CameraManager, mask_rtsp_url
from camera_page import CameraPage, CameraPreviewWidget


class TestRTSPIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not QApplication.instance():
            cls.app = QApplication(sys.argv)
        else:
            cls.app = QApplication.instance()
        cls.vlc_url = "rtsp://office:office123@192.168.31.108:554/stream1"

    def test_01_no_rtsp_url(self):
        """TEST 1: No RTSP URL -> Expected: NO_URL status."""
        cm = CameraManager()
        cm.connect("")
        self.assertEqual(cm.status_code, "NO_URL")
        self.assertEqual(cm.status_message, "No RTSP Stream Configured")
        self.assertFalse(cm.is_connected())

    def test_02_invalid_rtsp_url(self):
        """TEST 2: Invalid RTSP URL -> Expected: DISCONNECTED / failed safely without crash."""
        cm = CameraManager()
        # Invalid unresolvable RTSP hostname
        cm.connect("rtsp://invalid_hostname_12345:554/nonexistent")
        t0 = time.time()
        while cm.status_code == "CONNECTING" and time.time() - t0 < 10.0:
            self.app.processEvents()
            time.sleep(0.05)

        self.assertEqual(cm.status_code, "DISCONNECTED")
        self.assertFalse(cm.is_connected())
        cm.disconnect()

    def test_03_exact_working_vlc_url_connects(self):
        """TEST 3: Exact working VLC URL -> Expected: Connected."""
        cm = CameraManager()
        cm.connect(self.vlc_url)
        t0 = time.time()
        while cm.status_code == "CONNECTING" and time.time() - t0 < 10.0:
            self.app.processEvents()
            time.sleep(0.05)

        self.assertEqual(cm.status_code, "CONNECTED")
        self.assertTrue(cm.is_connected())
        cm.disconnect()

    def test_04_read_first_frame(self):
        """TEST 4: Read first frame -> Expected: ret == True and valid frame ndarray."""
        cm = CameraManager()
        cm.connect(self.vlc_url)
        t0 = time.time()
        while cm.status_code == "CONNECTING" and time.time() - t0 < 10.0:
            self.app.processEvents()
            time.sleep(0.05)

        self.assertEqual(cm.status_code, "CONNECTED")
        ret, frame = cm.read_frame()
        self.assertTrue(ret)
        self.assertIsNotNone(frame)
        self.assertGreater(frame.size, 0)
        cm.disconnect()

    def test_05_display_frame_in_preview_widget(self):
        """TEST 5: Display frame -> Expected: CameraPreviewWidget receives and builds pixmap."""
        cm = CameraManager()
        page = CameraPage(cm)
        cm.connect(self.vlc_url)
        t0 = time.time()
        while cm.status_code == "CONNECTING" and time.time() - t0 < 10.0:
            self.app.processEvents()
            time.sleep(0.05)

        # Allow frame propagation to widget
        t0 = time.time()
        while page.preview_widget._pixmap is None and time.time() - t0 < 5.0:
            self.app.processEvents()
            time.sleep(0.05)

        self.assertIsNotNone(page.preview_widget._pixmap)
        self.assertFalse(page.preview_widget._pixmap.isNull())
        self.assertEqual(page.preview_widget._status_code, "CONNECTED")
        cm.disconnect()
        page.close()

    def test_06_measure_resolution(self):
        """TEST 6: Measure resolution -> Expected: Actual camera resolution (1280 x 720)."""
        cm = CameraManager()
        cm.connect(self.vlc_url)
        t0 = time.time()
        while cm.status_code == "CONNECTING" and time.time() - t0 < 10.0:
            self.app.processEvents()
            time.sleep(0.05)

        w, h = cm.get_resolution()
        self.assertEqual((w, h), (1280, 720))
        cm.disconnect()

    def test_07_measure_fps(self):
        """TEST 7: Measure FPS -> Expected: Real measured FPS > 0."""
        cm = CameraManager()
        cm.connect(self.vlc_url)
        t0 = time.time()
        while cm.status_code == "CONNECTING" and time.time() - t0 < 10.0:
            self.app.processEvents()
            time.sleep(0.05)

        # Allow collecting frame timestamps for FPS calculation
        t0 = time.time()
        while time.time() - t0 < 2.5:
            self.app.processEvents()
            time.sleep(0.05)

        fps = cm.get_fps()
        self.assertGreater(fps, 0.0)
        cm.disconnect()

    def test_08_disconnect_cleanly(self):
        """TEST 8: Disconnect -> Expected: Stream closes cleanly, state reset."""
        cm = CameraManager()
        cm.connect(self.vlc_url)
        t0 = time.time()
        while cm.status_code == "CONNECTING" and time.time() - t0 < 10.0:
            self.app.processEvents()
            time.sleep(0.05)

        self.assertTrue(cm.is_connected())
        cm.disconnect()
        self.assertFalse(cm.is_connected())
        self.assertEqual(cm.status_code, "DISCONNECTED")
        self.assertEqual(cm.get_fps(), 0.0)

    def test_09_reconnect_flow(self):
        """TEST 9: Reconnect -> Expected: Live stream returns after reconnect call."""
        cm = CameraManager()
        cm.connect(self.vlc_url)
        t0 = time.time()
        while cm.status_code == "CONNECTING" and time.time() - t0 < 10.0:
            self.app.processEvents()
            time.sleep(0.05)

        self.assertTrue(cm.is_connected())
        
        # Trigger reconnect
        cm.reconnect()
        t0 = time.time()
        while cm.status_code == "CONNECTING" and time.time() - t0 < 10.0:
            self.app.processEvents()
            time.sleep(0.05)

        self.assertTrue(cm.is_connected())
        self.assertEqual(cm.status_code, "CONNECTED")
        ret, frame = cm.read_frame()
        self.assertTrue(ret)
        self.assertIsNotNone(frame)
        cm.disconnect()

    def test_10_close_application_and_release(self):
        """TEST 10: Close application -> Expected: Clean release without resource leak/crash."""
        cm = CameraManager()
        page = CameraPage(cm)
        cm.connect(self.vlc_url)
        t0 = time.time()
        while cm.status_code == "CONNECTING" and time.time() - t0 < 10.0:
            self.app.processEvents()
            time.sleep(0.05)

        cm.disconnect()
        page.close()
        self.app.processEvents()
        self.assertFalse(cm.is_connected())


if __name__ == "__main__":
    unittest.main()
