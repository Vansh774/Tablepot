import socket
import re

url = "rtsp://office:office123@192.168.31.108:554/stream1"
host = "192.168.31.108"
port = 554

s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
s.settimeout(3.0)
try:
    s.connect((host, port))
    print(f"Connected to {host}:{port}")
    req = f"OPTIONS rtsp://{host}:{port}/stream1 RTSP/1.0\r\nCSeq: 1\r\nUser-Agent: Antigravity/1.0\r\n\r\n"
    s.sendall(req.encode('utf-8'))
    resp = s.recv(4096)
    print("OPTIONS response:\n", resp.decode('utf-8', errors='replace'))

    req2 = f"DESCRIBE rtsp://{host}:{port}/stream1 RTSP/1.0\r\nCSeq: 2\r\nAccept: application/sdp\r\n\r\n"
    s.sendall(req2.encode('utf-8'))
    resp2 = s.recv(4096)
    print("DESCRIBE response:\n", resp2.decode('utf-8', errors='replace'))
    s.close()
except Exception as e:
    print("Socket error:", e)
