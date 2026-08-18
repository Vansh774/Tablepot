"""
Automated test: hand tracker import, init, synthetic frame process, clean stop.
Does NOT use the live camera (so it can run headlessly in the venv).
"""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from PySide6.QtWidgets import QApplication
import numpy as np

app = QApplication.instance() or QApplication(sys.argv)

print('=== Hand Tracker Automated Test ===')

# 1. Import
from hand_tracker import HandTracker, HandTrackingResult, INDEX_FINGER_TIP, HAND_CONNECTIONS
print('PASS 1: Import HandTracker, HandTrackingResult, constants')
print('  INDEX_FINGER_TIP constant:', INDEX_FINGER_TIP, '(expected 8)')
assert INDEX_FINGER_TIP == 8
print('  HAND_CONNECTIONS count:', len(list(HAND_CONNECTIONS)))

# 2. Verify model file exists
project_root = os.path.join(os.path.dirname(__file__), '..')
model_path = os.path.join(project_root, 'models', 'hand_landmarker.task')
model_path = os.path.abspath(model_path)
assert os.path.isfile(model_path), f'Model file not found: {model_path}'
print('PASS 2: Model file exists:', model_path)
print('  Size:', os.path.getsize(model_path), 'bytes')

# 3. Create a mock camera manager (just needs frame_received signal)
from camera import CameraManager
cm = CameraManager()

# 4. Instantiate HandTracker
tracker = HandTracker(cm)
print('PASS 3: HandTracker instantiated')

# 5. Start
ok = tracker.start(model_path)
assert ok, 'HandTracker.start() returned False'
print('PASS 4: HandTracker.start() returned True')

# 6. Process a synthetic blank white frame (no hand)
from PySide6.QtCore import QEventLoop, QTimer
blank = np.ones((720, 1280, 3), dtype=np.uint8) * 200

received_result = []
loop = QEventLoop()
def on_result(r):
    received_result.append(r)
    loop.quit()

tracker.hand_result_updated.connect(on_result)
cm.frame_received.emit(blank)
QTimer.singleShot(1500, loop.quit)
loop.exec()

assert len(received_result) > 0, "No result received from worker thread"
result = received_result[0]
assert isinstance(result, HandTrackingResult)
assert result.frame_width == 1280
assert result.frame_height == 720
print('PASS 5: HandTracker processed frame & returned HandTrackingResult')
print('  hand_detected:', result.hand_detected, '(expected False for blank frame)')
print('  index_tip_detected:', result.index_tip_detected)
print('  frame_width:', result.frame_width)
print('  frame_height:', result.frame_height)

# 7. Stop
tracker.stop()
assert not tracker.is_running()
print('PASS 6: HandTracker.stop() clean')

print()
print('=== ALL TESTS PASSED ===')
