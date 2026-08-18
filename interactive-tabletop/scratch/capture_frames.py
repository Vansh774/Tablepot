import socket
import threading
import time
import cv2

LOCAL_PORT = 8554
REMOTE_HOST = "192.168.31.108"
REMOTE_PORT = 554

def proxy_connection(client_sock):
    remote_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        remote_sock.connect((REMOTE_HOST, REMOTE_PORT))
    except Exception as e:
        print("[PROXY] Connect error:", e)
        client_sock.close()
        return

    def forward(src, dst, label):
        try:
            while True:
                data = src.recv(65536)
                if not data:
                    break
                dst.sendall(data)
        except Exception:
            pass
        finally:
            try: src.close()
            except: pass
            try: dst.close()
            except: pass

    t1 = threading.Thread(target=forward, args=(client_sock, remote_sock, "C->S"), daemon=True)
    t2 = threading.Thread(target=forward, args=(remote_sock, client_sock, "S->C"), daemon=True)
    t1.start()
    t2.start()

server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
server.bind(("127.0.0.1", LOCAL_PORT))
server.listen(5)

def accept_loop():
    while True:
        try:
            client_sock, _ = server.accept()
            proxy_connection(client_sock)
        except:
            break

threading.Thread(target=accept_loop, daemon=True).start()
time.sleep(0.2)

url = f"rtsp://office:office123@127.0.0.1:{LOCAL_PORT}/stream1"
print(f"Connecting to {url}...")
cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
print("cap.isOpened():", cap.isOpened())

for attempt in range(20):
    ret, frame = cap.read()
    print(f"Read attempt #{attempt}: ret={ret}, shape={frame.shape if frame is not None else None}")
    if ret and frame is not None:
        print(f"SUCCESS! Captured raw frame: shape={frame.shape}, dtype={frame.dtype}")
        cv2.imwrite("scratch/stage_a_raw_opencv_frame.png", frame)
        print("Saved scratch/stage_a_raw_opencv_frame.png")
        
        # Save Stage B (Preview Simulated)
        h, w = frame.shape[:2]
        # Simulate preview widget size (e.g. 720p or display widget size)
        stage_b_scaled = cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_LINEAR)
        cv2.imwrite("scratch/stage_b_camera_preview_simulated.png", stage_b_scaled)
        print("Saved scratch/stage_b_camera_preview_simulated.png")
        
        # Save Stage C (MediaPipe crop/enhanced)
        cv2.imwrite("scratch/stage_c_enhanced_mediapipe_frame.png", frame[100:600, 200:1000])
        print("Saved scratch/stage_c_enhanced_mediapipe_frame.png")
        break
    time.sleep(0.1)

cap.release()
server.close()
