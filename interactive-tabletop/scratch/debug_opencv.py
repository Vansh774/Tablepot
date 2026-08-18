import os
import sys
import time
import cv2

cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_DEBUG)

url = "rtsp://office:office123@192.168.31.108:554/stream1"

os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"

print("Trying cv2.VideoCapture with debug log level...")
cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
print("cap.isOpened():", cap.isOpened())

if not cap.isOpened():
    print("Trying open without CAP_FFMPEG flag...")
    cap = cv2.VideoCapture(url)
    print("cap.isOpened():", cap.isOpened())

if cap.isOpened():
    ret, frame = cap.read()
    print(f"ret: {ret}, frame shape: {frame.shape if frame is not None else None}")
    if ret and frame is not None:
        cv2.imwrite("scratch/stage_a_raw_opencv_frame.png", frame)
        print("Saved scratch/stage_a_raw_opencv_frame.png!")
    cap.release()
