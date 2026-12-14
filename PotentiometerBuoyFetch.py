import os
import socket
import time
from datetime import datetime

PORT = 4210

# ---- log files: one CSV per data type, new folder per run ----
run_dir = os.path.join("logs", datetime.now().strftime("%Y%m%d_%H%M%S"))
os.makedirs(run_dir, exist_ok=True)

HEADERS = {
    "C": ("compass.csv",    "pc_time,esp_ms,heading_deg"),
    "Q": ("quaternion.csv", "pc_time,esp_ms,qr,qi,qj,qk"),
    "A": ("accel.csv",      "pc_time,esp_ms,ax,ay,az"),
    "P": ("pots.csv",       "pc_time,esp_ms,pot1,pot2,pot3,pot4"),
    "G": ("gps.csv",        "pc_time,esp_ms,fix,lat,lng,alt_m,course_deg,speed_kmh,sats"),
}
NFIELDS = {"C": 3, "Q": 6, "A": 5, "P": 6, "G": 9}   # line field count incl. type + ms

files = {}
for t, (name, header) in HEADERS.items():
    fh = open(os.path.join(run_dir, name), "w", buffering=1)   # line-buffered
    fh.write(header + "\n")
    files[t] = fh

# ---- UDP socket ----
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
sock.bind(("0.0.0.0", PORT))

COMPASS = ["N", "N", "NE", "NE", "E", "E", "SE", "SE",
           "S", "S", "SW", "SW", "W", "W", "NW", "NW"]

def compass_dir(deg):
    return COMPASS[int((deg + 11.25) % 360 // 22.5)]

heading = None
pots = None
gps_txt = "GPS: waiting"
counts = {t: 0 for t in HEADERS}
last_draw = 0



print(f"Logging to {run_dir}")
print(f"Listening on UDP {PORT}... (Ctrl+C to stop)")

try:
    while True:
        data, addr = sock.recvfrom(1024)
        pc_time = time.time()

        for line in data.decode(errors="replace").splitlines():
            f = line.strip().split(",")
            if len(f) < 2:
                continue
            t = f[0]

            if t == "S":
                print("\n[status]", ",".join(f[2:]))
                continue
            if t not in files or len(f) != NFIELDS[t]:
                continue                       # unknown or truncated line

            # Log raw values exactly as received
            files[t].write(f"{pc_time:.3f}," + ",".join(f[1:]) + "\n")
            counts[t] += 1

            # Update the live display
            try:
                if t == "C":
                    heading = float(f[2])
                elif t == "P":
                    pots = f[2:6]
                elif t == "G":
                    gps_txt = (f"GPS: {f[3]},{f[4]} sats={f[8]}" if f[2] == "1"
                               else f"GPS: no fix sats={f[8]}")
            except ValueError:
                pass

        if pc_time - last_draw > 0.1:
            last_draw = pc_time
            h = f"{heading:6.1f}° {compass_dir(heading):<3}" if heading is not None else "  ---  "
            p = " ".join(f"{int(v):4d}" for v in pots) if pots else "---"
            print(f"\rHeading: {h} | Pots: {p} | {gps_txt}        ", end="", flush=True)

except KeyboardInterrupt:
    print("\nStopped. Lines logged:", counts)
finally:
    for fh in files.values():
        fh.close()