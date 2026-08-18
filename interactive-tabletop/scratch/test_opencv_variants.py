import os
import cv2

cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_DEBUG)

url = "rtsp://office:office123@192.168.31.108:554/stream1"

# Clear any env var
if "OPENCV_FFMPEG_CAPTURE_OPTIONS" in os.environ:
    del os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"]

print("--- Test A: Clean URL without env vars ---")
cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
print("cap.isOpened():", cap.isOpened())

print("\n--- Test B: With CAP_PROP params ---")
params = [
    cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000,
    cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000,
]
cap2 = cv2.VideoCapture(url, cv2.CAP_FFMPEG, params)
print("cap2.isOpened():", cap2.isOpened())

print("\n--- Test C: Testing with URL without stream1 or with different format ---")
# Try with port specified vs omitted
url_noport = "rtsp://office:office123@192.168.31.108/stream1"
cap3 = cv2.VideoCapture(url_noport, cv2.CAP_FFMPEG)
print("cap3.isOpened():", cap3.isOpened())
