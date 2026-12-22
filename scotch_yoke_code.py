# Rig test, iteration 2: IMU wave height with the band-pass method and the single-frequency
# method, compared with the true stroke 2R. The Hall sensor gives the crank angle.
import numpy as np, pandas as pd

STAMP = "20261122_225909"   # run to analyse
R_MM = 100                  # crank radius [mm], true height = 2R
FS = 100                    # Hz, resampling rate

m5  = pd.read_csv(f"runs/{STAMP}_m5.csv")
rig = pd.read_csv(f"runs/{STAMP}_rig.csv")

# 1) Hall pulse times on the PC clock, false pulses removed
new = np.r_[False, np.diff(rig.hall_us) != 0]
tp = (rig.t - (rig.now_us - rig.hall_us) / 1e6)[new].values
T = np.median(np.diff(tp))
keep = [tp[0]]
for p in tp[1:]:
    if p - keep[-1] >= 0.7 * T:
        keep.append(p)
tp = np.array(keep)
T = np.median(np.diff(tp))             # median period
f0 = 1 / T                             # rotation frequency
w = 2 * np.pi * f0

def phase(t):
    """Crank angle, linear between Hall pulses."""
    n = np.searchsorted(tp, t) - 1
    return 2 * np.pi * (n + (t - tp[n]) / (tp[n + 1] - tp[n]))

# 2) Band-pass filter with double integration (same as the buoy)
F_CUT  = 0.6 * f0                      # lower cut-off
F_HIGH = min(3.0, max(1.0, 8 * f0))    # upper cut-off
TAPER  = max(2.0, 1.5 / f0)            # s faded in/out at the ends
TRIM   = max(3.0, 2.0 / f0)            # s cut from each end afterwards

def band_pass(t, y, integrate):
    tu = np.arange(t[0], t[-1], 1 / FS)
    a = np.interp(tu, t, y)
    a -= np.polyval(np.polyfit(tu, a, 1), tu)              # remove offset and linear trend
    n = len(a); L = int(TAPER * FS)
    win = np.ones(n); h = np.hanning(2 * L); win[:L], win[-L:] = h[:L], h[L:]
    x = np.concatenate([np.zeros(n), a * win, np.zeros(n)])
    A = np.fft.rfft(x); f = np.fft.rfftfreq(len(x), 1 / FS); p = f > 0
    B = np.zeros_like(f)
    B[p] = 1 / np.sqrt(1 + (F_CUT / f[p])**8) / np.sqrt(1 + (f[p] / F_HIGH)**8)
    Y = np.zeros_like(A)
    Y[p] = -B[p] * A[p] / (2 * np.pi * f[p])**2 if integrate else B[p] * A[p]
    return tu, np.fft.irfft(Y, len(x))[n:2 * n]

# Common time span (inside the Hall pulses and the IMU data)
t0 = max(tp[0], m5.t.iloc[0]) + TRIM
t1 = min(tp[-1], m5.t.iloc[-1]) - TRIM
tu = np.arange(t0, t1, 1 / FS)

t_imu, y_imu = band_pass(m5.t.values, m5.az.values, integrate=True)
tg = np.arange(t0 - TRIM, t1 + TRIM, 1 / FS)
t_ref, y_ref = band_pass(tg, R_MM / 1000 * np.cos(phase(tg)), integrate=False)

H_band = 2 * np.sqrt(2) * np.std(np.interp(tu, t_imu, y_imu)) * 1000   # mm
H_ref  = 2 * np.sqrt(2) * np.std(np.interp(tu, t_ref, y_ref)) * 1000   # mm

# 3) Single-frequency fit: az = C cos(phi) + D sin(phi) + E   (20 s / 5 s skipped)
t, az = m5.t.values, m5.az.values
use = (t > tp[0] + 20) & (t < tp[-1] - 5)
phi = phase(t[use])
M = np.column_stack([np.cos(phi), np.sin(phi), np.ones(use.sum())])
C, D, E = np.linalg.lstsq(M, az[use], rcond=None)[0]
H_fit = 2 * np.hypot(C, D) / w**2 * 1000                              # mm

H_true = 2 * R_MM
print(f"{STAMP}  f = {f0:.3f} Hz  (cut-offs {F_CUT:.3f}-{F_HIGH:.2f} Hz)")
print(f"  Single-frequency: {H_fit:6.1f} mm  ({(H_fit / H_true - 1) * 100:+.1f} %)")
print(f"  Band-pass:        {H_band:6.1f} mm  ({(H_band / H_true - 1) * 100:+.1f} %)")
print(f"  Filtered ref:     {H_ref:6.1f} mm  ({(H_ref / H_true - 1) * 100:+.1f} %)")
