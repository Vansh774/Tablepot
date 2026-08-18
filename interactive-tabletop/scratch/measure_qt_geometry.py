import os
import sys
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import QSize

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))
from camera import CameraManager
from camera_page import CameraPage, CameraPreviewWidget

app = QApplication.instance() or QApplication([])

cm = CameraManager()
page = CameraPage(cm)

sizes = [
    ("Default Dashboard", 1200, 749),
    ("1366x768 Laptop", 1366, 768),
    ("1920x1080 Full HD", 1920, 1080),
    ("Compact Window", 960, 600)
]

for label, w, h in sizes:
    page.resize(w, h)
    page.show()
    app.processEvents()

    preview = page.preview_widget
    pw = preview.width()
    ph = preview.height()
    
    # Calculate 16:9 active render box inside preview widget
    scale = min(pw / 1920.0, ph / 1080.0)
    rw = int(1920.0 * scale)
    rh = int(1080.0 * scale)
    aspect = rw / rh if rh > 0 else 0

    print(f"\n[{label}] Window: {w}x{h}")
    print(f"  Preview Widget Allocated: {pw} x {ph}")
    print(f"  Active 16:9 Render Area:  {rw} x {rh} (Aspect: {aspect:.2f}:1)")
    print(f"  Device Pixel Ratio:       {preview.devicePixelRatio()}")

page.close()

