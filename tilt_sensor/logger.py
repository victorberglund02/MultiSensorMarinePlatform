
import csv
import os
import sys
import time
from datetime import datetime

import serial 

port = sys.argv[1] if len(sys.argv) > 1 else "COM5"
run_dir = os.path.join("logs", datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
os.makedirs(run_dir, exist_ok=True)

imu_f = open(os.path.join(run_dir, "imu.csv"), "w", newline="")
acc_f = open(os.path.join(run_dir, "accel.csv"), "w", newline="")
imu = csv.writer(imu_f)
acc = csv.writer(acc_f)
imu.writerow(["pc_time", "esp_ms", "qr", "qi", "qj", "qk", "heading_deg"])
acc.writerow(["pc_time", "esp_ms", "ax", "ay", "az"])

print(f"Logging {port} to {os.path.abspath(run_dir)}  (Ctrl+C to stop)")
with serial.Serial(port, 115200, timeout=1) as ser:
    try:
        while True:
            line = ser.readline().decode(errors="ignore").strip()
            if not line:
                continue
            t = f"{time.time():.3f}"
            p = line.split(",")
            if p[0] == "Q" and len(p) == 7:
                imu.writerow([t, *p[1:]])
            elif p[0] == "A" and len(p) == 5:
                acc.writerow([t, *p[1:]])
            elif line.startswith("#"):
                print(line)
    except KeyboardInterrupt:
        pass

imu_f.close()
acc_f.close()
print("Saved.")
