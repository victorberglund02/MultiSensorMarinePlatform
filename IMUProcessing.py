import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.spatial.transform import Rotation, Slerp

# ============================================================
# USER SETTINGS
# ============================================================

ACCEL_FILE = "accel (2).csv"
QUATERNION_FILE = "quaternion (3).csv"

# Reference interval in seconds
REF_START = 5.0
REF_END = 75.0

# High-pass filter frequencies (Hz)
F_STOP = 0.15
F_PASS = 0.25

# Reflection padding on each side (seconds)
PAD_SECONDS = 30.0

# Output files
DISPLACEMENT_FILE = "displacement11.csv"
WAVE_HEIGHTS_FILE = "wave_heights11.csv"


# ============================================================
# 1. LOAD AND SYNCHRONIZE DATA
# ============================================================

acc = pd.read_csv(ACCEL_FILE)
quat = pd.read_csv(QUATERNION_FILE)

acc = acc.dropna(subset=["esp_ms", "ax", "ay", "az"])
quat = quat.dropna(subset=["esp_ms", "qr", "qi", "qj", "qk"])

acc = acc.sort_values("esp_ms").drop_duplicates("esp_ms")
quat = quat.sort_values("esp_ms").drop_duplicates("esp_ms")

# Convert timestamps from milliseconds to seconds
t_acc = acc["esp_ms"].to_numpy(dtype=float) / 1000
t_quat = quat["esp_ms"].to_numpy(dtype=float) / 1000

# Use a common time origin
t_start = max(t_acc[0], t_quat[0])
t_end = min(t_acc[-1], t_quat[-1])

if t_end <= t_start:
    raise ValueError("The CSV files have no overlapping timestamps.")

t_acc -= t_start
t_quat -= t_start

duration = t_end - t_start

# Extract acceleration
ax = acc["ax"].to_numpy(dtype=float)
ay = acc["ay"].to_numpy(dtype=float)
az = acc["az"].to_numpy(dtype=float)


# ============================================================
# 2. NORMALIZE AND INTERPOLATE QUATERNIONS
# ============================================================

# SciPy uses quaternion order (x, y, z, w)
q = quat[["qi", "qj", "qk", "qr"]].to_numpy(dtype=float)

# Normalize quaternions
norms = np.linalg.norm(q, axis=1)

if np.any(norms == 0):
    raise ValueError("Zero-length quaternion detected.")

q /= norms[:, None]

# Estimate sampling frequency from acceleration timestamps
dt = np.median(np.diff(t_acc))
fs = 1 / dt

# Create a uniformly sampled time axis for the FFT
t = np.arange(0, duration, dt)

# Interpolate acceleration onto the uniform time axis
ax = np.interp(t, t_acc, ax)
ay = np.interp(t, t_acc, ay)
az = np.interp(t, t_acc, az)

# Interpolate quaternion orientation using SLERP
rotations = Rotation.from_quat(q)
slerp = Slerp(t_quat, rotations)

q_interp = slerp(t).as_quat()

x = q_interp[:, 0]
y = q_interp[:, 1]
z = q_interp[:, 2]
w = q_interp[:, 3]


# ============================================================
# 3. CALCULATE GLOBAL VERTICAL ACCELERATION
# ============================================================

a_up = (
    2 * (x*z - w*y) * ax
    + 2 * (y*z + w*x) * ay
    + (1 - 2 * (x**2 + y**2)) * az
)


# ============================================================
# 4. REMOVE CONSTANT ACCELERATION OFFSET
# ============================================================

ref_mask = (t >= REF_START) & (t <= REF_END)

if not np.any(ref_mask):
    raise ValueError(
        "The selected reference interval is outside the recording."
    )

a_offset = np.mean(a_up[ref_mask])

a_corrected = a_up - a_offset


# ============================================================
# 5. REFLECTION PADDING
# ============================================================

pad_samples = min(
    int(PAD_SECONDS * fs),
    len(a_corrected) - 1
)

a_padded = np.pad(
    a_corrected,
    (pad_samples, pad_samples),
    mode="reflect"
)

N = len(a_padded)


# ============================================================
# 6. FOURIER TRANSFORM
# ============================================================

f = np.fft.rfftfreq(N, d=dt)

A_up = np.fft.rfft(a_padded)


# ============================================================
# 7. HALF-COSINE HIGH-PASS FILTER
# ============================================================

if not 0 <= F_STOP < F_PASS < fs / 2:
    raise ValueError("Invalid high-pass filter frequencies.")

W = np.zeros_like(f)

# Passband
W[f >= F_PASS] = 1.0

# Smooth transition between stopband and passband
transition = (f > F_STOP) & (f < F_PASS)

W[transition] = 0.5 * (
    1 - np.cos(
        np.pi * (f[transition] - F_STOP)
        / (F_PASS - F_STOP)
    )
)


# ============================================================
# 8. DOUBLE INTEGRATION IN FREQUENCY DOMAIN
# ============================================================

Z = np.zeros_like(A_up, dtype=complex)

nonzero = f > 0

Z[nonzero] = (
    -W[nonzero] * A_up[nonzero]
    / (2 * np.pi * f[nonzero])**2
)

# Remove DC component
Z[0] = 0


# ============================================================
# 9. RECONSTRUCT VERTICAL DISPLACEMENT
# ============================================================

displacement_padded = np.fft.irfft(Z, n=N)

# Remove reflection padding
displacement = displacement_padded[
    pad_samples:pad_samples + len(t)
]

# Center displacement relative to reference interval
displacement -= np.mean(displacement[ref_mask])


# ============================================================
# 10. IDENTIFY UPWARD ZERO CROSSINGS
# ============================================================

crossings = np.where(
    (displacement[:-1] <= 0)
    & (displacement[1:] > 0)
)[0]

# Linear interpolation for more accurate crossing times
crossing_times = (
    t[crossings]
    - displacement[crossings]
    * (t[crossings + 1] - t[crossings])
    / (
        displacement[crossings + 1]
        - displacement[crossings]
    )
)


# ============================================================
# 11. CALCULATE INDIVIDUAL WAVE HEIGHTS
# ============================================================

waves = []

for i in range(len(crossings) - 1):

    start = crossings[i] + 1
    end = crossings[i + 1] + 1

    # Include the interpolated zero-crossing endpoints
    segment = np.concatenate(
        ([0.0], displacement[start:end], [0.0])
    )

    crest = np.max(segment)
    trough = np.min(segment)

    wave_height = crest - trough

    wave_period = crossing_times[i + 1] - crossing_times[i]

    waves.append({
        "wave_number": i + 1,
        "start_time_s": crossing_times[i],
        "end_time_s": crossing_times[i + 1],
        "period_s": wave_period,
        "crest_m": crest,
        "trough_m": trough,
        "wave_height_m": wave_height,
        "wave_height_cm": wave_height * 100
    })

waves_df = pd.DataFrame(waves, columns=[
    "wave_number",
    "start_time_s",
    "end_time_s",
    "period_s",
    "crest_m",
    "trough_m",
    "wave_height_m",
    "wave_height_cm"
])


# ============================================================
# 12. SAVE RESULTS
# ============================================================

results = pd.DataFrame({
    "time_s": t,
    "vertical_acceleration_m_s2": a_up,
    "corrected_acceleration_m_s2": a_corrected,
    "displacement_m": displacement,
    "displacement_cm": displacement * 100
})

results.to_csv(DISPLACEMENT_FILE, index=False)
waves_df.to_csv(WAVE_HEIGHTS_FILE, index=False)


# ============================================================
# 13. PRINT WAVE STATISTICS
# ============================================================

print("\n========== RESULTS ==========")

print(f"Recording duration: {duration:.2f} s")
print(f"Sampling frequency: {fs:.2f} Hz")
print(f"Acceleration offset: {a_offset:.4f} m/s²")
print(f"Number of complete waves: {len(waves_df)}")

if not waves_df.empty:

    heights = waves_df["wave_height_cm"].to_numpy()

    # Significant wave height: mean of highest third
    n_third = int(np.ceil(len(heights) / 3))
    Hs = np.mean(np.sort(heights)[-n_third:])

    print(f"Mean wave height: {np.mean(heights):.2f} cm")
    print(f"Maximum wave height: {np.max(heights):.2f} cm")
    print(f"Minimum wave height: {np.min(heights):.2f} cm")
    print(f"Significant wave height: {Hs:.2f} cm")
    print(f"Mean wave period: {waves_df['period_s'].mean():.2f} s")

print(f"\nDisplacement saved to: {DISPLACEMENT_FILE}")
print(f"Wave heights saved to: {WAVE_HEIGHTS_FILE}")


# ============================================================
# 14. PLOT RESULTS
# ============================================================

# Vertical acceleration
plt.figure(figsize=(12, 4))

plt.plot(t, a_corrected, label="Corrected vertical acceleration")
plt.xlabel("Time [s]")
plt.ylabel("Acceleration [m/s²]")
plt.title("Global Vertical Acceleration")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()


# High-pass filter
plt.figure(figsize=(8, 4))

plt.plot(f, W)
plt.xlim(0, min(1, fs / 2))
plt.xlabel("Frequency [Hz]")
plt.ylabel("Filter weight")
plt.title("Half-Cosine High-Pass Filter")
plt.grid(alpha=0.3)
plt.tight_layout()


# Vertical displacement
plt.figure(figsize=(12, 5))

plt.plot(t, displacement * 100, label="Vertical displacement")

plt.scatter(
    crossing_times,
    np.zeros_like(crossing_times),
    color="red",
    s=15,
    label="Upward zero crossings",
    zorder=3
)

plt.axhline(0, color="black", linewidth=0.8)

plt.xlabel("Time [s]")
plt.ylabel("Vertical displacement [cm]")
plt.title("IMU-Based Vertical Displacement")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()


# Individual wave heights
if not waves_df.empty:

    plt.figure(figsize=(12, 4))

    plt.bar(
        waves_df["wave_number"],
        waves_df["wave_height_cm"]
    )

    plt.axhline(
        waves_df["wave_height_cm"].mean(),
        color="red",
        linestyle="--",
        label="Mean wave height"
    )

    plt.xlabel("Wave number")
    plt.ylabel("Wave height [cm]")
    plt.title("Individual Wave Heights")
    plt.grid(axis="y", alpha=0.3)
    plt.legend()
    plt.tight_layout()

plt.show()