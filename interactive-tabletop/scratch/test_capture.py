import os
import sys
import time
import json
import cv2

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))
from camera import CameraConfig, mask_rtsp_url

url = CameraConfig.load()
print(f"Testing URL: {mask_rtsp_url(url)}")

# Test 1: CAP_FFMPEG with TCP
print("\n--- Test 1: CAP_FFMPEG with TCP ---")
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
t0 = time.time()
cap1 = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
t1 = time.time()
print(f"Open took: {t1-t0:.2f}s | isOpened: {cap1.isOpened()}")
if cap1.isOpened():
    ret, frame = cap1.read()
    print(f"Read frame: ret={ret}, shape={frame.shape if frame is not None else None}")
    cap1.release()

# Test 2: CAP_FFMPEG with UDP
print("\n--- Test 2: CAP_FFMPEG with UDP ---")
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;udp"
t0 = time.time()
cap2 = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
t1 = time.time()
print(f"Open took: {t1-t0:.2f}s | isOpened: {cap2.isOpened()}")
if cap2.isOpened():
    ret, frame = cap2.read()
    print(f"Read frame: ret={ret}, shape={frame.shape if frame is not None else None}")
    cap2.release()

# Test 3: CAP_ANY (Default Backend)
print("\n--- Test 3: CAP_ANY (Default Backend) ---")
if "OPENCV_FFMPEG_CAPTURE_OPTIONS" in os.environ:
    del os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"]
t0 = time.time()
cap3 = cv2.VideoCapture(url, cv2.CAP_ANY)
t1 = time.time()
print(f"Open took: {t1-t0:.2f}s | isOpened: {cap3.isOpened()}")
if cap3.isOpened():
    ret, frame = cap3.read()
    print(f"Read frame: ret={ret}, shape={frame.shape if frame is not None else None}")
    cap3.release()

# Test 4: Check if host responds to ping / socket
import socket
host = "192.168.31.108"
port = 554
s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
s.settimeout(2.0)
try:
    s.connect((host, port))
    print(f"\nSocket connection to {host}:{port} -> SUCCESS")
    s.close()
except Exception as e:
    print(f"\nSocket connection to {host}:{port} -> FAILED: {e}")
