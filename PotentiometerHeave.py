"""Estimate signed buoy heave using four calibrated potentiometers and IMU tilt only.

Place this script with pots.csv and quaternion.csv, then Run in PyCharm.
Numbered copies (e.g. pots (4).csv) work if there is only one match.
Install dependencies: pip install numpy pandas scipy

Output: calculated_heave.csv, containing time_s and heave_cm.
Acceleration and compass data are not required.

The estimate is relative to the mean elevation of the four arm tips.
It assumes that mean elevation represents the reference water level.
"""

from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation, Slerp

# ------------------------- SETTINGS -------------------------
FOLDER = Path(__file__).resolve().parent
POT_FILE = "pots (4).csv"
QUATERNION_FILE = "quaternion (2).csv"
OUTPUT_FILE = "calculated_heave.csv"

ARM_LENGTH_CM = 35.0       # Effective hinge-to-tip distance
BASE_RADIUS_CM = 20.0      # Center-to-hinge distance
STOP_TIME_S = None         # Full recording; set a cutoff in seconds if needed
REFERENCE_S = (10.0, 30.0) # Assumed near-horizontal reference interval
ADC_MAX = 8192
# Previous per-arm calibration: raw ADC counts -> physical degrees.
# Column order: pot1=N, pot2=E, pot3=S, pot4=W.
CALIBRATION = [
    {"raw": [1802, 5181, 8191], "deg": [-90, 0, 80]},
    {"raw": [1772, 5054, 8191], "deg": [-90, 0, 80]},
    {"raw": [1721, 5272, 8191], "deg": [-90, 0, 80]},
    {"raw": [2007, 5066, 8191], "deg": [-90, 0, 80]},
]
# True retains the previous script's calm-reference zeroing.
# False uses the physical 0-degree points in CALIBRATION directly.
USE_REFERENCE_ZERO = True
MAX_CLOCK_OFFSET_DIFF_S = 2.0
MAX_QUAT_GAP_S = 0.5

# Set each sign so that lifting an arm gives a POSITIVE angle.
# These are assumptions until verified on the physical prototype.
ARM_SIGNS = [1, 1, 1, 1]

# Direction of each arm in the IMU/body x-y plane.
# 0 = +x, 90 = +y, 180 = -x, 270 = -y.
# Change if the IMU is mounted differently or potentiometer order differs.
ARM_AZIMUTH_DEG = [0, 90, 180, 270]

# False assumes quaternion maps sensor/body coordinates into world axes.
INVERT_QUATERNION = False
# ------------------------------------------------------------

POT_COLS = [f"pot{i}" for i in range(1, 5)]
QUAT_COLS = ["qr", "qi", "qj", "qk"]


def input_path(filename):
    path = FOLDER / filename
    if path.is_file():
        return path
    pattern = re.compile(rf"^{re.escape(Path(filename).stem)}(?:\s*\(\d+\))+\.csv$", re.I)
    matches = sorted(p for p in FOLDER.iterdir() if pattern.fullmatch(p.name))
    if len(matches) == 1:
        return matches[0]
    if matches:
        raise ValueError(f"Multiple matches for {filename}; set the exact filename.")
    raise FileNotFoundError(f"Cannot find {filename} in {FOLDER}")


def read_data(filename, columns):
    path = input_path(filename)
    data = pd.read_csv(path)
    required = ["esp_ms", *columns]
    absent = [c for c in required if c not in data.columns]
    if absent:
        raise ValueError(f"{path.name} missing columns: {absent}")
    # Keep PC time only to verify that the two files came from the same run.
    selected = required + (["pc_time"] if "pc_time" in data.columns else [])
    data = data[selected].apply(pd.to_numeric, errors="coerce")
    data = data.replace([np.inf, -np.inf], np.nan).dropna()
    data = data.sort_values("esp_ms").drop_duplicates("esp_ms")
    if len(data) < 2:
        raise ValueError(f"Too few valid samples in {path.name}")
    return data


def estimate_heave(theta, up, length, radius, azimuth):
    """Angles in rad; body-frame world-up projections from quaternion.

    The global vertical position of the arm tip relative to plate center:
    dz_i = up_x*(R+L*cos(theta_i))*cos(phi_i)
         + up_y*(R+L*cos(theta_i))*sin(phi_i)
         + up_z*L*sin(theta_i).

    If the mean of the four tip heights is the water-level reference,
    the center displacement is minus the mean of the four offsets.
    For symmetrical hinges the radius contributions cancel.
    """
    horizontal = radius + length * np.cos(theta)
    tip_z = (up[:, 0, None] * horizontal * np.cos(azimuth)
             + up[:, 1, None] * horizontal * np.sin(azimuth)
             + up[:, 2, None] * length * np.sin(theta))
    return -np.mean(tip_z, axis=1)


def main():
    if ARM_LENGTH_CM <= 0 or BASE_RADIUS_CM < 0:
        raise ValueError("Invalid buoy dimensions.")
    signs = np.asarray(ARM_SIGNS)
    azimuth = np.deg2rad(np.asarray(ARM_AZIMUTH_DEG, dtype=float))
    if signs.shape != (4,) or not np.isin(signs, [-1, 1]).all() or azimuth.shape != (4,):
        raise ValueError("Enter four arm signs and four arm azimuths.")
    if not np.allclose([np.cos(azimuth).sum(), np.sin(azimuth).sum()], 0, atol=1e-8):
        raise ValueError("Arm directions must be symmetric about the buoy center.")

    enc = read_data(POT_FILE, POT_COLS)
    quat = read_data(QUATERNION_FILE, QUAT_COLS)

    # Separate test runs can have overlapping ESP uptime values. Verify the
    # approximate PC-time minus ESP-time offset when both files provide it.
    if "pc_time" in enc.columns and "pc_time" in quat.columns:
        pot_offset = np.median(enc["pc_time"] - enc["esp_ms"] / 1000)
        quat_offset = np.median(quat["pc_time"] - quat["esp_ms"] / 1000)
        if abs(pot_offset - quat_offset) > MAX_CLOCK_OFFSET_DIFF_S:
            raise ValueError("Potentiometer and quaternion files appear to "
                             "belong to different recordings. Use the matching quaternion.csv.")
    else:
        print("Warning: pc_time missing; verify that both files are from the same recording.")

    # Same ESP clock for both files. Do NOT zero each file independently.
    origin = enc["esp_ms"].iloc[0]
    for d in (enc, quat):
        d["time_s"] = (d["esp_ms"] - origin) / 1000
    if STOP_TIME_S is not None:
        enc = enc[enc["time_s"] <= STOP_TIME_S].copy()
        quat = quat[quat["time_s"] <= STOP_TIME_S].copy()
    if len(enc) < 2 or len(quat) < 2:
        raise ValueError("Too few samples remain after cutoff.")

    # Validate ADC counts and quaternion norms.
    raw = enc[POT_COLS].to_numpy(dtype=float)
    if np.any((raw < 0) | (raw > ADC_MAX)):
        raise ValueError("Expected potentiometer ADC counts between 0 and 8192.")
    q = quat[QUAT_COLS].to_numpy(dtype=float, copy=True)
    norms = np.linalg.norm(q, axis=1)
    valid = norms > 1e-8
    quat = quat.loc[valid].copy()
    q = q[valid] / norms[valid, None]
    if len(q) < 2:
        raise ValueError("Too few valid quaternions.")
    qt = quat["time_s"].to_numpy()

    # Interpolate orientation at potentiometer timestamps, not vice versa.
    # Reject potentiometer samples that have no nearby supporting orientation.
    t_all = enc["time_s"].to_numpy()
    indices = np.searchsorted(qt, t_all, side="right")
    left = np.clip(indices - 1, 0, len(qt) - 1)
    right = np.clip(indices, 0, len(qt) - 1)
    exact = np.isclose(t_all, qt[left], rtol=0, atol=1e-9)
    good = (t_all >= qt[0]) & (t_all <= qt[-1])
    good &= exact | ((qt[right] - qt[left]) <= MAX_QUAT_GAP_S)
    t = t_all[good]
    raw = raw[good]
    if len(t) < 2:
        raise ValueError("No usable overlap between potentiometer and quaternion data.")

    # Quaternion order in the CSV: w,x,y,z. SciPy expects x,y,z,w.
    rotation = Slerp(qt, Rotation.from_quat(q[:, [1, 2, 3, 0]]))(t)
    if INVERT_QUATERNION:
        rotation = rotation.inv()
    # Third row is the global vertical projection of each body axis.
    # Heading/yaw has no effect on this row.
    up = rotation.as_matrix()[:, 2, :]

    # Piecewise-linear ADC-to-angle conversion for each individual arm.
    # np.interp clips outside the calibrated mechanical range, not the ADC range.
    angles = np.empty_like(raw)
    for i, cal in enumerate(CALIBRATION):
        if np.any((raw[:, i] < cal["raw"][0]) | (raw[:, i] > cal["raw"][-1])):
            print(f"Warning: pot{i+1} has values outside its calibrated range; "
                  "angles are clipped to calibration endpoints.")
        angles[:, i] = np.deg2rad(np.interp(raw[:, i], cal["raw"], cal["deg"]))

    if USE_REFERENCE_ZERO:
        ref = (t >= REFERENCE_S[0]) & (t <= REFERENCE_S[1])
        if ref.sum() < 2:
            raise ValueError("Set REFERENCE_S to a usable calm interval.")
        angles -= np.mean(angles[ref], axis=0)

    # Potentiometers have no periodic wrap-around. Apply direction convention.
    theta = angles * signs

    # Positive heave: center above average arm-tip elevation.
    # No temporal averaging, acceleration integration or artificial clipping.
    heave = estimate_heave(theta, up, ARM_LENGTH_CM, BASE_RADIUS_CM, azimuth)

    out = pd.DataFrame({"time_s": t, "heave_cm": heave})
    out.to_csv(FOLDER / OUTPUT_FILE, index=False, float_format="%.6f")
    print(f"Saved {FOLDER / OUTPUT_FILE}")
    print(f"Retained {len(t)} samples from {t[0]:.3f} to {t[-1]:.3f} s.")
    print(f"Skipped {len(t_all) - len(t)} potentiometer samples without valid orientation.")
    print(f"Heave range: {heave.min():.2f} to {heave.max():.2f} cm.")
    print("Verify arm signs, azimuths and reference zero calibration.")


if __name__ == "__main__":
    main()
