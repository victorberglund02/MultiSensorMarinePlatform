
import os
import sys
import threading
from datetime import datetime

import serial

port = sys.argv[1] if len(sys.argv) > 1 else "COM6"
os.makedirs("logs", exist_ok=True)
path = os.path.join("logs", datetime.now().strftime("prop_raw_%Y%m%d_%H%M%S.csv"))
out = open(path, "w")
last_us = "0"
lock = threading.Lock()


def write(line):
    with lock:
        out.write(f"{datetime.now().isoformat(timespec='milliseconds')},{line}\n")


def notes():
    while True:
        text = input()
        write(f"N,{last_us},{text}")
        print(f"note saved: {text}")


threading.Thread(target=notes, daemon=True).start()
print(f"Logging {port} to {os.path.abspath(path)}. Type a note + Enter. Ctrl+C to stop.")

with serial.Serial(port, 115200, timeout=1) as ser:
    try:
        while True:
            line = ser.readline().decode(errors="ignore").strip()
            if not line:
                continue
            if line.startswith("#"):
                print(line)
                continue
            parts = line.split(",")
            if len(parts) > 1:
                last_us = parts[1]
            write(line)
            if parts[0] == "S":
                print(line)
    except KeyboardInterrupt:
        pass

out.close()
print("Saved.")
