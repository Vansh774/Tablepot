import os
import socket
import cv2
from PySide6.QtWidgets import QApplication

# Initialize Qt App and a dummy socket
app = QApplication.instance() or QApplication([])
s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)

url = "rtsp://office:office123@192.168.31.108:554/stream1"
print("Testing with Qt & Socket initialized...")
cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
print("isOpened:", cap.isOpened())
if cap.isOpened():
    ret, frame = cap.read()
    print("ret:", ret, "shape:", frame.shape if frame is not None else None)
    if ret and frame is not None:
        cv2.imwrite("scratch/stage_a_raw_opencv_frame.png", frame)
cap.release()
