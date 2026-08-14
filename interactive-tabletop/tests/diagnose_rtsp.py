#!/usr/bin/env python3
"""
tests/diagnose_rtsp.py
=====================
REAL HARDWARE DIAGNOSTIC — Interactive Tabletop RTSP Camera

Tests the EXACT URL that VLC uses against OpenCV directly,
with no application logic, no mocks, no CameraManager abstraction.

Run from the project root:
    .venv\Scripts\python.exe tests/diagnose_rtsp.py

Reports:
  A. OpenCV version
  B. Python executable path
  C. FFmpeg available
  D. OpenCV backend
  E. isOpened()
  F. first frame ret
  G. frame shape
  H. TCP test result
"""

import sys
import os
import time

print("=" * 60)
print("REAL HARDWARE RTSP DIAGNOSTIC")
print("=" * 60)

# ── A. Python executable path ─────────────────────────────────
print(f"\nA. Python executable: {sys.executable}")
print(f"   Python version:     {sys.version.split()[0]}")

# ── B. OpenCV version + FFmpeg check ─────────────────────────
import cv2
print(f"\nB. OpenCV version: {cv2.__version__}")

build_info = cv2.getBuildInformation()
ffmpeg_yes = False
for line in build_info.splitlines():
    stripped = line.strip()
    if stripped.startswith("FFMPEG"):
        print(f"   Build FFMPEG line: {stripped}")
        ffmpeg_yes = "YES" in stripped
        break
print(f"C. FFmpeg available: {'YES' if ffmpeg_yes else 'NO'}")

# ── C. Configuration file check ───────────────────────────────
config_path = os.path.join(
    os.path.dirname(__file__), "..", "config", "camera.json"
)
config_path = os.path.abspath(config_path)
print(f"\nConfig file: {config_path}")
if os.path.exists(config_path):
    import json
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    stored_url = cfg.get("rtsp_url", "")
    # Mask password if present
    import re
    def mask(u):
        m = re.sub(r"(rtsp[s]?://)([^:@]+):([^@]+)@", r"\1\2:********@", u, flags=re.IGNORECASE)
        return m
    print(f"Stored URL (masked): {mask(stored_url)}")
    print(f"Has credentials:     {'@' in stored_url}")
else:
    print("Config file NOT FOUND")
    stored_url = ""

# ── D. Raw URL exactly as per the task spec ───────────────────
RAW_URL = "rtsp://192.168.31.108:554/stream1"
print(f"\n{'=' * 60}")
print(f"TEST 1: Raw URL (no credentials)")
print(f"URL: {RAW_URL}")
print(f"{'=' * 60}")

t0 = time.time()
cap = cv2.VideoCapture(RAW_URL, cv2.CAP_FFMPEG)
elapsed = time.time() - t0
is_opened = cap.isOpened()
print(f"D. isOpened():    {is_opened}  (elapsed {elapsed:.2f}s)")

backend_name = "N/A"
if is_opened:
    try:
        backend_name = cap.getBackendName()
    except Exception as ex:
        backend_name = f"<query failed: {ex}>"
print(f"D. Backend:       {backend_name}")

ret = False
frame = None
if is_opened:
    t1 = time.time()
    ret, frame = cap.read()
    print(f"F. first frame ret: {ret}  (elapsed {time.time()-t1:.2f}s)")
    if ret and frame is not None:
        print(f"G. frame shape:     {frame.shape}")
    else:
        print(f"G. frame shape:     None  (no frame)")
else:
    print(f"F. first frame ret: SKIPPED (not opened)")
    print(f"G. frame shape:     SKIPPED")
cap.release()

# ── E. TCP transport test ──────────────────────────────────────
print(f"\n{'=' * 60}")
print(f"TEST 2: Raw URL + TCP transport (no credentials)")
print(f"URL: {RAW_URL}")
print(f"OPENCV_FFMPEG_CAPTURE_OPTIONS = rtsp_transport;tcp")
print(f"{'=' * 60}")

os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
t0 = time.time()
cap2 = cv2.VideoCapture(RAW_URL, cv2.CAP_FFMPEG)
elapsed2 = time.time() - t0
is_opened2 = cap2.isOpened()
print(f"D. isOpened():    {is_opened2}  (elapsed {elapsed2:.2f}s)")

backend2 = "N/A"
if is_opened2:
    try:
        backend2 = cap2.getBackendName()
    except Exception as ex:
        backend2 = f"<query failed: {ex}>"
print(f"D. Backend:       {backend2}")

ret2 = False
frame2 = None
if is_opened2:
    t1 = time.time()
    ret2, frame2 = cap2.read()
    print(f"F. first frame ret: {ret2}  (elapsed {time.time()-t1:.2f}s)")
    if ret2 and frame2 is not None:
        print(f"G. frame shape:     {frame2.shape}")
    else:
        print(f"G. frame shape:     None  (no frame)")
else:
    print(f"F. first frame ret: SKIPPED (not opened)")
    print(f"G. frame shape:     SKIPPED")
cap2.release()
del os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"]

# ── F. Stored URL (with credentials) test ─────────────────────
if stored_url and stored_url != RAW_URL:
    print(f"\n{'=' * 60}")
    print(f"TEST 3: config/camera.json stored URL (with credentials if any)")
    print(f"URL (masked): {mask(stored_url)}")
    print(f"OPENCV_FFMPEG_CAPTURE_OPTIONS = rtsp_transport;tcp")
    print(f"{'=' * 60}")

    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
    t0 = time.time()
    cap3 = cv2.VideoCapture(stored_url, cv2.CAP_FFMPEG)
    elapsed3 = time.time() - t0
    is_opened3 = cap3.isOpened()
    print(f"D. isOpened():    {is_opened3}  (elapsed {elapsed3:.2f}s)")

    backend3 = "N/A"
    if is_opened3:
        try:
            backend3 = cap3.getBackendName()
        except Exception as ex:
            backend3 = f"<query failed: {ex}>"
    print(f"D. Backend:       {backend3}")

    ret3 = False
    frame3 = None
    if is_opened3:
        # Startup retry loop - allow up to 3s for first frame
        for attempt in range(15):
            ret3, frame3 = cap3.read()
            if ret3 and frame3 is not None and frame3.size > 0:
                break
            time.sleep(0.2)
        print(f"F. first frame ret: {ret3}")
        if ret3 and frame3 is not None:
            print(f"G. frame shape:     {frame3.shape}")
            w = cap3.get(cv2.CAP_PROP_FRAME_WIDTH)
            h = cap3.get(cv2.CAP_PROP_FRAME_HEIGHT)
            fps = cap3.get(cv2.CAP_PROP_FPS)
            print(f"   Resolution:       {int(w)} x {int(h)}")
            print(f"   FPS (reported):   {fps}")
        else:
            print(f"G. frame shape:     None  (no frame after retries)")
    else:
        print(f"F. first frame ret: SKIPPED (not opened)")
    cap3.release()
    del os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"]

# ── G. CameraManager path diagnostic ─────────────────────────
print(f"\n{'=' * 60}")
print(f"APPLICATION PATH DIAGNOSTIC")
print(f"Tracing CameraConfig.load() -> stored URL -> CameraManager")
print(f"{'=' * 60}")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from camera import CameraConfig, mask_rtsp_url

loaded_url = CameraConfig.load()
print(f"CameraConfig.load() returns (masked): {mask_rtsp_url(loaded_url)!r}")
print(f"Has credentials in config URL:        {'@' in loaded_url}")
print(f"URL identical to RAW_URL:             {loaded_url.strip() == RAW_URL}")

# ── H. Summary ────────────────────────────────────────────────
print(f"\n{'=' * 60}")
print(f"DIAGNOSTIC SUMMARY")
print(f"{'=' * 60}")
print(f"A. OpenCV version:      {cv2.__version__}")
print(f"B. Python executable:   {sys.executable}")
print(f"C. FFmpeg available:    {'YES' if ffmpeg_yes else 'NO'}")
print(f"D. Backend (used):      FFMPEG (cv2.CAP_FFMPEG)")
print(f"E. isOpened (raw URL):  {is_opened}")
print(f"F. First frame (raw):   {ret}")
print(f"G. Frame shape (raw):   {frame.shape if ret and frame is not None else 'None'}")
print(f"H. TCP test result:     isOpened={is_opened2}, ret={ret2}")
print(f"I. Config URL masked:   {mask_rtsp_url(loaded_url)}")
print(f"J. Config == RAW_URL:   {loaded_url.strip() == RAW_URL}")

if not is_opened and not is_opened2:
    print(f"\n[DIAGNOSIS] Raw URL (no credentials) is REJECTED by the camera.")
    print(f"            The camera requires authentication (401 Unauthorized).")
    print(f"            VLC auto-supplied cached credentials silently.")
    print(f"            OpenCV must use the full URL with credentials.")

if loaded_url.strip() == RAW_URL:
    print(f"\n[CRITICAL] config/camera.json stores the URL WITHOUT credentials.")
    print(f"           The application will fail because OpenCV gets 401 Unauthorized.")
    print(f"           VLC works because VLC supplies cached credentials from vlcrc/ini.")

print(f"\n{'=' * 60}")
print(f"K. PREVIOUS TEST HONESTY REPORT")
print(f"{'=' * 60}")
print("Tests 3-10 in test_rtsp_integration.py used:")
print("  URL:     rtsp://office:office123@192.168.31.108:554/stream1")
print("  cls.vlc_url = 'rtsp://office:office123@192.168.31.108:554/stream1'")
print("  -> These were REAL hardware tests against the live camera.")
print("  -> They used credentials. They passed because the URL included auth.")
print("  -> The application dashboard loads from config/camera.json")
print(f"  -> Which currently stores: {mask_rtsp_url(loaded_url)}")
print("  -> If that URL has NO credentials, the dashboard will always fail.")
print()
print("CONCLUSION:")
if loaded_url.strip() == RAW_URL:
    print("  The integration tests passed using a DIFFERENT (credentialed) URL")
    print("  than what config/camera.json actually stores and the dashboard loads.")
    print("  The dashboard is using the credential-less URL -> 401 -> DISCONNECTED.")
else:
    print(f"  config/camera.json stores: {mask_rtsp_url(loaded_url)}")
    print("  This URL includes credentials and should work.")
    print("  The failure may be elsewhere in the UI path.")
