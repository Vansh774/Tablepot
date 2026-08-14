import sys, os, time
sys.path.insert(0, 'src')

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from PySide6.QtWidgets import QApplication
from camera import CameraManager, CameraConfig, mask_rtsp_url

app = QApplication.instance() or QApplication(sys.argv)

print('================================================')
print('APPLICATION CONFIG PATH TEST')
print('================================================')

loaded_url = CameraConfig.load()
masked = mask_rtsp_url(loaded_url)
has_creds = '@' in loaded_url
print('URL loaded from config (masked):', masked)
print('Has credentials:                ', has_creds)

cm = CameraManager()
print('CameraManager rtsp_url (masked):', mask_rtsp_url(cm.rtsp_url))
print('Initial status_code:            ', cm.status_code)
print()

print('--- Simulating: Connect button clicked ---')
result = cm.connect(cm.rtsp_url)
print('connect() returned:', result)
print('Status immediately: ', cm.status_code)

print('Waiting for connection (up to 8s)...')
t0 = time.time()
while cm.status_code == 'CONNECTING' and time.time() - t0 < 8.0:
    app.processEvents()
    time.sleep(0.05)

elapsed = time.time() - t0
print('Time elapsed:', round(elapsed, 2), 's')
print('Status after wait:', cm.status_code)
print('is_connected():   ', cm.is_connected())

if cm.status_code == 'CONNECTED':
    w, h = cm.get_resolution()
    fps = cm.get_fps()
    print('Resolution:', w, 'x', h)
    print('FPS:       ', fps)

    t0 = time.time()
    while time.time() - t0 < 2.5:
        app.processEvents()
        time.sleep(0.05)
    fps2 = cm.get_fps()
    print('FPS after 2.5s:', fps2)

    ret, frame = cm.read_frame()
    shape = frame.shape if frame is not None else None
    print('read_frame(): ret=' + str(ret) + ', shape=' + str(shape))

    print()
    print('--- Simulating: Disconnect button clicked ---')
    cm.disconnect()
    print('Status:', cm.status_code)
    print('FPS:   ', cm.get_fps())

    time.sleep(0.5)

    print()
    print('--- Simulating: Connect again (reconnect) ---')
    cm.connect(loaded_url)
    t0 = time.time()
    while cm.status_code == 'CONNECTING' and time.time() - t0 < 8.0:
        app.processEvents()
        time.sleep(0.05)
    print('Status after reconnect:', cm.status_code)
    print('is_connected():        ', cm.is_connected())
    if cm.is_connected():
        w2, h2 = cm.get_resolution()
        ret2, frame2 = cm.read_frame()
        print('Resolution:', w2, 'x', h2)
        print('read_frame: ret=' + str(ret2))

    cm.disconnect()
    print()
    print('>>> RESULT: Dashboard will connect to real camera <<<')

else:
    print('FAILED - status:', cm.status_code)
    print('status_message:', cm.status_message)
