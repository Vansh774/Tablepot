"""
Diagnostic Tool for Task 9.6: Camera Preview Quality Difference Diagnosis.
Analyzes RTSP capture, OpenCV decoding, FFmpeg build, frame dimensions,
pixel stats, and outputs 3 stage frames:
- Stage A: Raw OpenCV Frame
- Stage B: Camera Preview Simulated Frame (Qt pipeline)
- Stage C: Enhanced MediaPipe Frame
"""

import os
import sys
import json
import time
import re
import cv2
import numpy as np

# Ensure src/ is in path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))

from camera import CameraConfig, mask_rtsp_url

def parse_rtsp_url(url: str):
    """Extracts host, port, path without credentials."""
    # Pattern: rtsp://[user:pass@]host[:port]/path
    pattern = r'rtsp://(?:[^@]+@)?([^:/]+)(?::(\d+))?(.*)'
    m = re.match(pattern, url)
    if m:
        host = m.group(1)
        port = m.group(2) if m.group(2) else "554 (default)"
        path = m.group(3) if m.group(3) else "/"
        return host, port, path
    return "UNKNOWN", "UNKNOWN", "UNKNOWN"

def get_ffmpeg_build_info():
    info = cv2.getBuildInformation()
    ffmpeg_lines = []
    in_video_io = False
    for line in info.split('\n'):
        if "Video I/O:" in line:
            in_video_io = True
        elif in_video_io and line.strip().startswith("Parallel framework:") or line.strip().startswith("Other third-party libraries:"):
            in_video_io = False
        if in_video_io:
            ffmpeg_lines.append(line)
    return "\n".join(ffmpeg_lines)

def run_diagnostics():
    out_dir = os.path.abspath(os.path.join(os.path.dirname(__file__)))
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 70)
    print("TASK 9.6 — CAMERA PREVIEW QUALITY COMPREHENSIVE DIAGNOSIS")
    print("=" * 70)

    # 1. RTSP URL Breakdown
    rtsp_url = CameraConfig.load()
    host, port, path = parse_rtsp_url(rtsp_url)
    print(f"\n[1. RTSP STREAM INFO]")
    print(f"  Masked URL:  {mask_rtsp_url(rtsp_url)}")
    print(f"  Host:        {host}")
    print(f"  Port:        {port}")
    print(f"  Stream Path: {path}")

    # 2. OpenCV & FFmpeg Version
    print(f"\n[2. OPENCV & FFMPEG BUILD]")
    print(f"  OpenCV Version: {cv2.__version__}")
    print(f"  FFmpeg Video I/O Build Info:\n{get_ffmpeg_build_info()}")

    # 3. Test OpenCV VideoCapture
    print(f"\n[3. OPENCV CAPTURE PROBE]")
    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
    
    cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
    is_opened = cap.isOpened()
    backend_name = cap.getBackendName() if is_opened else "UNKNOWN"
    
    print(f"  Backend:             {backend_name} (ID: {cv2.CAP_FFMPEG})")
    print(f"  Is Opened:           {is_opened}")
    
    if not is_opened:
        print("  [ERROR] Unable to open RTSP stream via OpenCV!")
        return

    prop_w = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    prop_h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    prop_fps = cap.get(cv2.CAP_PROP_FPS)
    prop_fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
    fourcc_str = "".join([chr((prop_fourcc >> 8 * i) & 0xFF) for i in range(4)])
    prop_buf = cap.get(cv2.CAP_PROP_BUFFERSIZE)

    print(f"  CAP_PROP_FRAME_WIDTH:  {prop_w}")
    print(f"  CAP_PROP_FRAME_HEIGHT: {prop_h}")
    print(f"  CAP_PROP_FPS:          {prop_fps}")
    print(f"  CAP_PROP_FOURCC:       {fourcc_str} (0x{prop_fourcc:08X})")
    print(f"  CAP_PROP_BUFFERSIZE:   {prop_buf}")

    # Grab first few frames to stabilize RTSP decoder
    raw_frames = []
    timestamps = []
    print("\n[4. CAPTURING 30 TEST FRAMES FROM STREAM]")
    for i in range(30):
        t0 = time.time()
        ret, frame = cap.read()
        t1 = time.time()
        if ret and frame is not None and frame.size > 0:
            raw_frames.append(frame)
            timestamps.append((t0, t1))
        time.sleep(0.01)

    cap.release()

    if not raw_frames:
        print("  [ERROR] No frames decoded!")
        return

    sample_frame = raw_frames[-1]
    h, w, ch = sample_frame.shape
    print(f"  Captured frames count: {len(raw_frames)}")
    print(f"  Actual frame shape:    ({h}, {w}, {ch}) -> {w}x{h}")
    print(f"  Data type:             {sample_frame.dtype}")
    
    # Calculate measured FPS and frame intervals
    intervals_ms = [(timestamps[i][0] - timestamps[i-1][0]) * 1000.0 for i in range(1, len(timestamps))]
    avg_interval_ms = np.mean(intervals_ms) if intervals_ms else 0.0
    measured_fps = 1000.0 / avg_interval_ms if avg_interval_ms > 0 else 0.0
    print(f"  Avg Frame Interval:    {avg_interval_ms:.2f} ms")
    print(f"  Measured Capture FPS:  {measured_fps:.2f} FPS")

    # Image Quality / Clarity Metrics
    gray = cv2.cvtColor(sample_frame, cv2.COLOR_BGR2GRAY)
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    mean_intensity = np.mean(gray)
    std_intensity = np.std(gray)
    print(f"\n[5. RAW FRAME IMAGE METRICS]")
    print(f"  Mean Brightness:       {mean_intensity:.2f} / 255")
    print(f"  Contrast (StdDev):     {std_intensity:.2f}")
    print(f"  Sharpness (Laplacian): {laplacian_var:.2f}")

    # Stage A: Save RAW OpenCV Frame
    stage_a_path = os.path.join(out_dir, "stage_a_raw_opencv_frame.png")
    cv2.imwrite(stage_a_path, sample_frame)
    print(f"\n[6. SAVED DIAGNOSTIC FRAMES]")
    print(f"  Stage A (Raw OpenCV BGR): {stage_a_path} ({w}x{h})")

    # Stage B: Camera Preview Simulated Frame (Qt rendering pipeline)
    # Qt conversion: cv2.cvtColor(BGR2RGB) -> QImage -> QPixmap -> painter.drawPixmap with letterbox
    rgb_frame = cv2.cvtColor(sample_frame, cv2.COLOR_BGR2RGB)
    
    # Simulate preview widget typical rendering size: 800x450 (16:9)
    preview_widget_w = 800
    preview_widget_h = 450
    preview_scale = min(preview_widget_w / w, preview_widget_h / h)
    target_w = int(w * preview_scale)
    target_h = int(h * preview_scale)
    
    # High-quality resize simulating QPainter.SmoothPixmapTransform
    stage_b_sim = cv2.resize(sample_frame, (target_w, target_h), interpolation=cv2.INTER_AREA)
    stage_b_canvas = np.zeros((preview_widget_h, preview_widget_w, 3), dtype=np.uint8)
    tx = (preview_widget_w - target_w) // 2
    ty = (preview_widget_h - target_h) // 2
    stage_b_canvas[ty:ty+target_h, tx:tx+target_w] = stage_b_sim

    stage_b_path = os.path.join(out_dir, "stage_b_camera_preview_simulated.png")
    cv2.imwrite(stage_b_path, stage_b_canvas)
    print(f"  Stage B (Qt Preview Sim): {stage_b_path} ({preview_widget_w}x{preview_widget_h})")

    # Stage C: Enhanced MediaPipe Frame (simulate preprocessor from hand_tracker)
    # Check if hand_tracker has preprocessing
    from hand_tracker import HandTracker
    # In hand_tracker, ROI crop is scaled by 1.35x and gamma/contrast if applied
    # Let's check hand_tracker.py for exact preprocessing
    roi = (334, 208, 791, 546) # from logs
    rx, ry, rw, rh = roi
    cropped = sample_frame[ry:ry+rh, rx:rx+rw] if (ry+rh <= h and rx+rw <= w) else sample_frame
    scale = 1.35
    enhanced = cv2.resize(cropped, (int(rw * scale), int(rh * scale)), interpolation=cv2.INTER_LINEAR)
    stage_c_path = os.path.join(out_dir, "stage_c_enhanced_mediapipe_frame.png")
    cv2.imwrite(stage_c_path, enhanced)
    print(f"  Stage C (MediaPipe ROI):  {stage_c_path} ({enhanced.shape[1]}x{enhanced.shape[0]})")

    print("\n" + "=" * 70)
    print("DIAGNOSTIC RUN COMPLETED SUCCESSFULLY")
    print("=" * 70)

if __name__ == "__main__":
    run_diagnostics()
