import os
import cv2
import time

url = "rtsp://office:office123@192.168.31.108:554/stream1"

test_configs = [
    ("rtsp_transport;udp", "rtsp_transport;udp"),
    ("rtsp_transport;tcp", "rtsp_transport;tcp"),
    ("rtsp_transport;tcp|stimeout;5000000", "rtsp_transport;tcp|stimeout;5000000"),
    ("rtsp_transport;udp|stimeout;5000000", "rtsp_transport;udp|stimeout;5000000"),
    ("rtsp_transport;tcp|allowed_media_types;video", "rtsp_transport;tcp|allowed_media_types;video"),
    ("rtsp_transport;tcp|analyzeduration;1000000|probesize;1000000", "rtsp_transport;tcp|analyzeduration;1000000|probesize;1000000"),
    ("rtsp_flags;prefer_tcp", "rtsp_flags;prefer_tcp"),
    ("Empty", "")
]

for name, opt in test_configs:
    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = opt
    cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
    opened = cap.isOpened()
    print(f"{name:50s} -> isOpened: {opened}")
    if opened:
        ret, frame = cap.read()
        print(f"  --> Frame read: {ret}, shape={frame.shape if frame is not None else None}")
        if ret and frame is not None:
            cv2.imwrite("scratch/stage_a_raw_opencv_frame.png", frame)
            print("  --> WROTE scratch/stage_a_raw_opencv_frame.png")
            cap.release()
            break
    cap.release()
