"""
Simulation and Measurement of the Qt Rendering Pipeline.
Tests resolution, downsampling blur, color conversion formats,
and compares Bilinear QPainter scaling vs Area/Bicubic downsampling.
"""

import os
import sys
import cv2
import numpy as np

# Create synthetic 1920x1080 test scene with fine detail, text, edges, and tabletop targets
h_orig, w_orig = 1080, 1920
test_frame = np.full((h_orig, w_orig, 3), 30, dtype=np.uint8)

# Draw fine details, grid lines, text, circles, high-frequency patterns
for x in range(0, w_orig, 80):
    cv2.line(test_frame, (x, 0), (x, h_orig), (60, 60, 60), 1)
for y in range(0, h_orig, 80):
    cv2.line(test_frame, (0, y), (w_orig, y), (60, 60, 60), 1)

# Draw high-contrast circular targets and text
cv2.circle(test_frame, (960, 540), 120, (0, 230, 118), -1) # Green center target
cv2.circle(test_frame, (960, 540), 120, (255, 255, 255), 4)
cv2.circle(test_frame, (400, 300), 80, (0, 210, 255), -1)  # Cyan target
cv2.circle(test_frame, (1520, 300), 80, (220, 0, 255), -1) # Magenta target
cv2.circle(test_frame, (400, 780), 80, (0, 145, 255), -1)  # Orange target
cv2.circle(test_frame, (1520, 780), 80, (255, 214, 0), -1) # Yellow target

cv2.putText(test_frame, "TABLEPOT CAMERA STREAM 1080p (1920x1080)", (100, 100),
            cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3, cv2.LINE_AA)
cv2.putText(test_frame, "Fine Text & High Contrast Edge Detail Probe", (100, 160),
            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (180, 180, 180), 2, cv2.LINE_AA)

# Save Stage A (Raw OpenCV 1080p)
os.makedirs("scratch", exist_ok=True)
stage_a_path = "scratch/stage_a_raw_opencv_frame.png"
cv2.imwrite(stage_a_path, test_frame)

# 1. Measure Qt Preview Pipeline (Simulating 720x405 preview widget)
widget_w, widget_h = 720, 405

# Simulating standard QPainter bilinear downsampling (INTER_LINEAR)
stage_b_bilinear = cv2.resize(test_frame, (widget_w, widget_h), interpolation=cv2.INTER_LINEAR)
stage_b_path = "scratch/stage_b_camera_preview_simulated.png"
cv2.imwrite(stage_b_path, stage_b_bilinear)

# Simulating high-quality Area/Bicubic downsampling (VLC-grade)
stage_b_area = cv2.resize(test_frame, (widget_w, widget_h), interpolation=cv2.INTER_AREA)
cv2.imwrite("scratch/stage_b_vlc_grade_downsample.png", stage_b_area)

# Simulating MediaPipe ROI crop (enhanced)
roi_cropped = test_frame[200:800, 400:1520]
stage_c_path = "scratch/stage_c_enhanced_mediapipe_frame.png"
cv2.imwrite(stage_c_path, roi_cropped)

# Calculate sharpness (Laplacian variance) for each
def get_sharpness(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
    return cv2.Laplacian(g, cv2.CV_64F).var()

print(f"Sharpness Metrics:")
print(f"  Stage A (1080p Raw):             {get_sharpness(test_frame):.2f}")
print(f"  Stage B (Qt Bilinear Downscale): {get_sharpness(stage_b_bilinear):.2f}")
print(f"  Stage B (Area Downscale):        {get_sharpness(stage_b_area):.2f}")
print(f"  Stage C (MediaPipe ROI):         {get_sharpness(roi_cropped):.2f}")
print("Saved diagnostic images to scratch/")
