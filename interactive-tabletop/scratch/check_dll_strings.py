import os
import re

dll_path = os.path.abspath(".venv/Lib/site-packages/cv2/opencv_videoio_ffmpeg500_64.dll")
with open(dll_path, "rb") as f:
    data = f.read()

print("DLL Size:", len(data))

# Search for network protocols
protocols = ["rtsp", "rtp", "tcp", "udp", "http", "https", "crypto", "tls"]
for proto in protocols:
    matches = len(re.findall(proto.encode('ascii'), data, re.IGNORECASE))
    print(f"Occurrences of '{proto}': {matches}")

# Search for FFmpeg configuration string
m = re.search(rb'configuration:\s*([^\x00\r\n]+)', data)
if m:
    print("FFmpeg configure options in DLL:\n", m.group(1).decode('ascii', errors='replace'))
else:
    print("No configuration string found directly.")
