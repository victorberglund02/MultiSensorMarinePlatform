"""Estimate signed buoy heave using four AS5600 encoders and IMU tilt only.

Place this script with as5600.csv and quaternion.csv, then Run in PyCharm.
Numbered copies (e.g. as5600(1).csv) work if there is only one match.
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
ENCODER_FILE = "as5600 (1).csv"
QUATERNION_FILE = "quaternion (1).csv"
OUTPUT_FILE = "calculated_heave.csv"

ARM_LENGTH_CM = 35.0       # Effective hinge-to-tip distance
BASE_RADIUS_CM = 20.0      # Center-to-hinge distance
STOP_TIME_S = 240.0        # From first encoder sample; None for full recording
REFERENCE_S = (10.0, 30.0) # Assumed near-horizontal reference interval
COUNTS_PER_TURN = 4096
MAX_QUAT_GAP_S = 0.5

# Set each sign so that lifting an arm gives a POSITIVE angle.
# These are assumptions until verified on the physical prototype.
ARM_SIGNS = [1, 1, 1, 1]

# Direction of each arm in the IMU/body x-y plane.
# 0 = +x, 90 = +y, 180 = -x, 270 = -y.
# Change if the IMU is mounted differently or encoder order differs.
ARM_AZIMUTH_DEG = [0, 90, 180, 270]

# Enter measured counts with the arms horizontal relative to the base
# plate if known, e.g. [count1, count2, count3, count4].
# None uses the circular means from REFERENCE_S.
HORIZONTAL_ZERO_COUNTS = None

# False assumes quaternion maps sensor/body coordinates into world axes.
INVERT_QUATERNION = False
# ------------------------------------------------------------

ENCODER_COLS = [f"as5600_{i}" for i in range(1, 5)]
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
    data = data[required].apply(pd.to_numeric, errors="coerce")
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

    enc = read_data(ENCODER_FILE, ENCODER_COLS)
    quat = read_data(QUATERNION_FILE, QUAT_COLS)

    # Same ESP clock for both files. Do NOT zero each file independently.
    origin = enc["esp_ms"].iloc[0]
    for d in (enc, quat):
        d["time_s"] = (d["esp_ms"] - origin) / 1000
    if STOP_TIME_S is not None:
        enc = enc[enc["time_s"] <= STOP_TIME_S].copy()
        quat = quat[quat["time_s"] <= STOP_TIME_S].copy()
    if len(enc) < 2 or len(quat) < 2:
        raise ValueError("Too few samples remain after cutoff.")

    # Validate raw counts and quaternion norms.
    raw = enc[ENCODER_COLS].to_numpy(dtype=float)
    if np.any((raw < 0) | (raw >= COUNTS_PER_TURN)):
        raise ValueError("Expected raw AS5600 counts between 0 and 4095.")
    q = quat[QUAT_COLS].to_numpy(dtype=float, copy=True)
    norms = np.linalg.norm(q, axis=1)
    valid = norms > 1e-8
    quat = quat.loc[valid].copy()
    q = q[valid] / norms[valid, None]
    if len(q) < 2:
        raise ValueError("Too few valid quaternions.")
    qt = quat["time_s"].to_numpy()

    # Interpolate orientation at encoder timestamps, not vice versa.
    # Reject encoder samples that have no nearby supporting orientation.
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
        raise ValueError("No usable overlap between encoder and quaternion data.")

    # Quaternion order in the CSV: w,x,y,z. SciPy expects x,y,z,w.
    rotation = Slerp(qt, Rotation.from_quat(q[:, [1, 2, 3, 0]]))(t)
    if INVERT_QUATERNION:
        rotation = rotation.inv()
    # Third row is the global vertical projection of each body axis.
    # Heading/yaw has no effect on this row.
    up = rotation.as_matrix()[:, 2, :]

    angles = raw * (2 * np.pi / COUNTS_PER_TURN)
    if HORIZONTAL_ZERO_COUNTS is None:
        ref = (t >= REFERENCE_S[0]) & (t <= REFERENCE_S[1])
        if ref.sum() < 2:
            raise ValueError("Set REFERENCE_S to a usable calm interval.")
        zero = np.angle(np.mean(np.exp(1j * angles[ref]), axis=0))
    else:
        counts = np.asarray(HORIZONTAL_ZERO_COUNTS, dtype=float)
        if counts.shape != (4,) or not np.all((counts >= 0) & (counts < COUNTS_PER_TURN)):
            raise ValueError("HORIZONTAL_ZERO_COUNTS requires four raw counts.")
        zero = counts * 2 * np.pi / COUNTS_PER_TURN

    # Signed hinge angles, wrapped to [-pi, pi).
    theta = ((angles - zero + np.pi) % (2 * np.pi) - np.pi) * signs

    # Positive heave: center above average arm-tip elevation.
    # No temporal averaging, acceleration integration or artificial clipping.
    heave = estimate_heave(theta, up, ARM_LENGTH_CM, BASE_RADIUS_CM, azimuth)

    out = pd.DataFrame({"time_s": t, "heave_cm": heave})
    out.to_csv(FOLDER / OUTPUT_FILE, index=False, float_format="%.6f")
    print(f"Saved {FOLDER / OUTPUT_FILE}")
    print(f"Retained {len(t)} samples from {t[0]:.3f} to {t[-1]:.3f} s.")
    print(f"Skipped {len(t_all) - len(t)} encoder samples without valid orientation.")
    print(f"Heave range: {heave.min():.2f} to {heave.max():.2f} cm.")
    print("Verify arm signs, azimuths and horizontal zero calibration.")


if __name__ == "__main__":
    main()
