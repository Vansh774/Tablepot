import os
import sys
import time
import cv2

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))
from camera import CameraConfig, mask_rtsp_url

url = CameraConfig.load()
print(f"Testing URL: {mask_rtsp_url(url)}")

options = [
    ("rtsp_transport;tcp", "rtsp_transport;tcp"),
    ("rtsp_transport;udp", "rtsp_transport;udp"),
    ("rtsp_transport;tcp|stimeout;5000000", "rtsp_transport;tcp|stimeout;5000000"),
    ("None", None)
]

for name, opt in options:
    print(f"\nTesting option: {name}")
    if opt is not None:
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = opt
    elif "OPENCV_FFMPEG_CAPTURE_OPTIONS" in os.environ:
        del os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"]

    cap = cv2.VideoCapture()
    # Try open with CAP_FFMPEG
    t0 = time.time()
    opened = cap.open(url, cv2.CAP_FFMPEG)
    t1 = time.time()
    print(f"  cap.open() returned: {opened}, isOpened: {cap.isOpened()}, time: {t1-t0:.2f}s")
    
    if opened or cap.isOpened():
        for i in range(5):
            ret, frame = cap.read()
            print(f"    read #{i}: ret={ret}, shape={frame.shape if frame is not None else None}")
            if ret and frame is not None:
                print(f"    SUCCESS! Frame captured: {frame.shape}")
                cv2.imwrite("scratch/test_frame.png", frame)
                break
            time.sleep(0.2)
    cap.release()
