import socket
import threading
import time
import cv2

# Local RTSP MITM Proxy
LOCAL_PORT = 8554
REMOTE_HOST = "192.168.31.108"
REMOTE_PORT = 554

def proxy_connection(client_sock):
    remote_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        remote_sock.connect((REMOTE_HOST, REMOTE_PORT))
    except Exception as e:
        print("[PROXY] Failed to connect to remote camera:", e)
        client_sock.close()
        return

    def forward(src, dst, label):
        try:
            while True:
                data = src.recv(4096)
                if not data:
                    break
                print(f"\n[PROXY {label}] ({len(data)} bytes):\n{data.decode('utf-8', errors='replace')}")
                dst.sendall(data)
        except Exception as e:
            pass
        finally:
            src.close()
            dst.close()

    t1 = threading.Thread(target=forward, args=(client_sock, remote_sock, "OPENCV -> CAMERA"), daemon=True)
    t2 = threading.Thread(target=forward, args=(remote_sock, client_sock, "CAMERA -> OPENCV"), daemon=True)
    t1.start()
    t2.start()

def run_proxy():
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("127.0.0.1", LOCAL_PORT))
    server.listen(5)
    print(f"[PROXY] Listening on 127.0.0.1:{LOCAL_PORT}...")

    def accept_loop():
        while True:
            try:
                client_sock, _ = server.accept()
                proxy_connection(client_sock)
            except Exception:
                break

    t = threading.Thread(target=accept_loop, daemon=True)
    t.start()
    return server

server = run_proxy()
time.sleep(0.2)

# Now test OpenCV connecting through our proxy
proxy_url = f"rtsp://office:office123@127.0.0.1:{LOCAL_PORT}/stream1"
print(f"[TEST] Testing cv2.VideoCapture with proxy URL: {proxy_url}")
cap = cv2.VideoCapture(proxy_url, cv2.CAP_FFMPEG)
print(f"[TEST] isOpened: {cap.isOpened()}")
if cap.isOpened():
    ret, frame = cap.read()
    print(f"[TEST] read frame: ret={ret}, shape={frame.shape if frame is not None else None}")
    if ret and frame is not None:
        cv2.imwrite("scratch/stage_a_raw_opencv_frame.png", frame)
    cap.release()

time.sleep(1.0)
server.close()
