import socket
import base64
import hashlib
import re

host = "192.168.31.108"
port = 554
user = "office"
password = "office123"

# 1. Send DESCRIBE without auth to get realm & nonce
s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
s.settimeout(3.0)
s.connect((host, port))

req = f"DESCRIBE rtsp://{host}:{port}/stream1 RTSP/1.0\r\nCSeq: 1\r\nAccept: application/sdp\r\n\r\n"
s.sendall(req.encode('utf-8'))
resp = s.recv(4096).decode('utf-8', errors='replace')

nonce_match = re.search(r'nonce="([^"]+)"', resp)
realm_match = re.search(r'realm="([^"]+)"', resp)

if nonce_match and realm_match:
    nonce = nonce_match.group(1)
    realm = realm_match.group(1)
    uri = f"rtsp://{host}:{port}/stream1"

    # Compute Digest Auth
    # HA1 = MD5(username:realm:password)
    ha1 = hashlib.md5(f"{user}:{realm}:{password}".encode('utf-8')).hexdigest()
    # HA2 = MD5(method:uri)
    ha2 = hashlib.md5(f"DESCRIBE:{uri}".encode('utf-8')).hexdigest()
    # Response = MD5(HA1:nonce:HA2)
    response = hashlib.md5(f"{ha1}:{nonce}:{ha2}".encode('utf-8')).hexdigest()

    auth_header = f'Digest username="{user}", realm="{realm}", nonce="{nonce}", uri="{uri}", response="{response}"'

    req2 = f"DESCRIBE {uri} RTSP/1.0\r\nCSeq: 2\r\nAuthorization: {auth_header}\r\nAccept: application/sdp\r\n\r\n"
    s.sendall(req2.encode('utf-8'))
    resp2 = s.recv(4096).decode('utf-8', errors='replace')
    print("Authenticated DESCRIBE /stream1 (Main stream):\n", resp2)

    # Also test /stream2 (Substream)
    ha2_s2 = hashlib.md5(f"DESCRIBE:rtsp://{host}:{port}/stream2".encode('utf-8')).hexdigest()
    response_s2 = hashlib.md5(f"{ha1}:{nonce}:{ha2_s2}".encode('utf-8')).hexdigest()
    auth_header_s2 = f'Digest username="{user}", realm="{realm}", nonce="{nonce}", uri="rtsp://{host}:{port}/stream2", response="{response_s2}"'

    req3 = f"DESCRIBE rtsp://{host}:{port}/stream2 RTSP/1.0\r\nCSeq: 3\r\nAuthorization: {auth_header_s2}\r\nAccept: application/sdp\r\n\r\n"
    s.sendall(req3.encode('utf-8'))
    resp3 = s.recv(4096).decode('utf-8', errors='replace')
    print("Authenticated DESCRIBE /stream2 (Sub stream):\n", resp3)

s.close()
