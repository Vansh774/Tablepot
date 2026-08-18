import os
import ctypes

dll_path = os.path.abspath(".venv/Lib/site-packages/cv2/opencv_videoio_ffmpeg500_64.dll")
print("Loading:", dll_path)
try:
    lib = ctypes.CDLL(dll_path)
    print("Loaded DLL successfully!")
    print("Exported symbols sample:", [attr for attr in dir(lib) if not attr.startswith('_')][:20])
except Exception as e:
    print("Failed to load DLL:", e)
