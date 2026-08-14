# test_camera.py
"""
Unit and Integration Tests for RTSP Camera Module, URL Masking,
Configuration Management, CameraManager, and CameraPage.
"""

import sys
import os
import tempfile
import unittest
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from PySide6.QtWidgets import QApplication
from camera import mask_rtsp_url, CameraConfig, CameraManager
from camera_page import CameraPage, CameraPreviewWidget
from dashboard import InteractiveTabletopDashboard


class TestCameraModule(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not QApplication.instance():
            cls.app = QApplication(sys.argv)
        else:
            cls.app = QApplication.instance()

    def test_mask_rtsp_url_standard(self):
        url = "rtsp://admin:secret123@192.168.1.100:554/stream"
        masked = mask_rtsp_url(url)
        self.assertEqual(masked, "rtsp://admin:********@192.168.1.100:554/stream")
        self.assertNotIn("secret123", masked)

    def test_mask_rtsp_url_special_characters(self):
        url = "rtsp://user_name:P@$$w0rd!#%@10.0.0.15:8554/live/ch0"
        masked = mask_rtsp_url(url)
        self.assertEqual(masked, "rtsp://user_name:********@10.0.0.15:8554/live/ch0")
        self.assertNotIn("P@$$w0rd!#%", masked)

    def test_mask_rtsp_url_no_credentials(self):
        url = "rtsp://192.168.1.50:554/h264Preview_01_main"
        masked = mask_rtsp_url(url)
        self.assertEqual(masked, "rtsp://192.168.1.50:554/h264Preview_01_main")

    def test_mask_rtsp_url_empty_and_invalid(self):
        self.assertEqual(mask_rtsp_url(""), "")
        self.assertEqual(mask_rtsp_url(None), "")
        self.assertEqual(mask_rtsp_url("   "), "")

    def test_camera_config_load_and_save(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            cfg_path = os.path.join(tmp_dir, "camera.json")

            # Load when file doesn't exist
            loaded = CameraConfig.load(cfg_path)
            self.assertEqual(loaded, "")

            # Save URL
            test_url = "rtsp://tester:mypass@192.168.1.200:554/feed"
            success = CameraConfig.save(test_url, cfg_path)
            self.assertTrue(success)
            self.assertTrue(os.path.isfile(cfg_path))

            # Load back URL
            loaded_back = CameraConfig.load(cfg_path)
            self.assertEqual(loaded_back, test_url)

    def test_camera_manager_initial_state(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            cfg_path = os.path.join(tmp_dir, "camera.json")
            manager = CameraManager()
            manager.load_config(cfg_path)

            self.assertFalse(manager.is_connected())
            self.assertEqual(manager.status_code, "NO_URL")
            self.assertEqual(manager.status_message, "No RTSP Stream Configured")
            self.assertEqual(manager.get_resolution(), (0, 0))
            self.assertEqual(manager.get_fps(), 0.0)

    def test_camera_manager_connect_empty_url(self):
        manager = CameraManager()
        manager.rtsp_url = ""
        result = manager.connect("")
        self.assertFalse(result)
        self.assertEqual(manager.status_code, "NO_URL")

    def test_camera_manager_save_and_masked_url(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            cfg_path = os.path.join(tmp_dir, "camera.json")
            manager = CameraManager()
            saved = manager.save_config("rtsp://admin:pass1234@192.168.1.80:554/cam1", cfg_path)
            self.assertTrue(saved)
            self.assertEqual(manager.masked_url, "rtsp://admin:********@192.168.1.80:554/cam1")
            self.assertNotIn("pass1234", manager.get_masked_url())

    def test_camera_page_ui(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            cfg_path = os.path.join(tmp_dir, "camera.json")
            manager = CameraManager()
            manager.load_config(cfg_path)

            page = CameraPage(manager)
            page.resize(1000, 700)

            self.assertIsNotNone(page.txt_rtsp_url)
            self.assertIsNotNone(page.btn_connect)
            self.assertIsNotNone(page.btn_disconnect)
            self.assertIsNotNone(page.btn_reconnect)
            self.assertIsNotNone(page.btn_save)
            self.assertIsNotNone(page.preview_widget)

            # Test textChanged updates masked URL label
            page.txt_rtsp_url.setText("rtsp://user:mysecret@10.0.0.1:554/live")
            self.assertIn("rtsp://user:********@10.0.0.1:554/live", page.lbl_masked_url.text())
            self.assertNotIn("mysecret", page.lbl_masked_url.text())

    def test_camera_preview_widget_frame_handling(self):
        manager = CameraManager()
        widget = CameraPreviewWidget(manager)
        widget.resize(640, 360)

        # Emit simulated dummy frame
        test_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        test_frame[100:200, 100:200] = (0, 255, 0)

        manager._on_status_changed("CONNECTED", "Connected")
        manager._on_resolution_updated(1280, 720)
        manager._on_fps_updated(29.8)
        manager._on_frame_received(test_frame)

        has_frame, frame = manager.read_frame()
        self.assertTrue(has_frame)
        self.assertEqual(frame.shape, (720, 1280, 3))
        self.assertEqual(manager.get_resolution(), (1280, 720))
        self.assertEqual(manager.get_fps(), 29.8)
        self.assertNotEqual(manager.get_last_frame_timestamp(), "--")

        # Repaint widget
        widget.repaint()

        # Disconnect and verify cleanup
        manager.disconnect()
        self.assertFalse(manager.is_connected())
        self.assertEqual(manager.get_fps(), 0.0)

    def test_dashboard_camera_navigation_and_cards(self):
        dash = InteractiveTabletopDashboard()
        self.assertIsNotNone(dash.camera_manager)
        self.assertIsNotNone(dash._camera_page)
        self.assertIsNotNone(dash._camera_card_val)

        # Verify navigation to Camera page (index 2)
        dash._on_nav_clicked(2)
        self.assertEqual(dash.page_stack.currentIndex(), 2)

        # Verify navigation to Settings page (index 4)
        dash._on_nav_clicked(4)
        self.assertEqual(dash.page_stack.currentIndex(), 4)

        # Verify Camera card updates on status change
        dash.camera_manager._on_status_changed("CONNECTED", "RTSP Stream Connected")
        dash.camera_manager._on_fps_updated(30.0)
        self.assertEqual(dash._camera_card_val.text(), "RTSP Live")
        self.assertEqual(dash._camera_card_sub.text(), "FPS: 30.0")

        dash.camera_manager._on_status_changed("RECONNECTING", "Reconnecting...")
        self.assertEqual(dash._camera_card_val.text(), "Reconnecting...")

        dash.camera_manager._on_status_changed("NO_FRAME", "Connected but no frames")
        self.assertEqual(dash._camera_card_val.text(), "No Frames")

        dash.close()

    def test_camera_page_no_frame_status(self):
        manager = CameraManager()
        page = CameraPage(manager)
        page.resize(800, 600)

        manager._on_status_changed("NO_FRAME", "RTSP Connected — No Video Frames Received")
        self.assertEqual(page._status_badge.text(), "⚠️ NO FRAME")
        self.assertEqual(page.diag_status.text(), "No Video Frames")

        manager._on_status_changed("CONNECTING", "Connecting to RTSP Stream...")
        self.assertEqual(page._status_badge.text(), "⏳ CONNECTING")
        self.assertEqual(page.diag_status.text(), "Connecting")

        manager._on_status_changed("RECONNECTING", "Reconnecting...")
        self.assertEqual(page._status_badge.text(), "● RECONNECTING")
        self.assertEqual(page.diag_status.text(), "Reconnecting")


if __name__ == "__main__":
    unittest.main()
