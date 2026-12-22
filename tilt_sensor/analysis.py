
import argparse

import numpy as np
import pandas as pd

TRIM_START = 3.0
TRIM_END = 1.0


def rotation_matrices(q):
    r, i, j, k = q.T
    return np.array([
        [1 - 2 * (j * j + k * k), 2 * (i * j - k * r), 2 * (i * k + j * r)],
        [2 * (i * j + k * r), 1 - 2 * (i * i + k * k), 2 * (j * k - i * r)],
        [2 * (i * k - j * r), 2 * (j * k + i * r), 1 - 2 * (i * i + j * j)],
    ]).transpose(2, 0, 1)


def load_imu(path):
    d = pd.read_csv(path).dropna().reset_index(drop=True)
    d["t"] = d.pc_time - d.pc_time.iloc[0]
    q = d[["qr", "qi", "qj", "qk"]].to_numpy(float)
    q /= np.linalg.norm(q, axis=1)[:, None]
    return d, rotation_matrices(q)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", help="CSV with file,type,start_s,end_s,walk_time_s")
    ap.add_argument("--distance", type=float, default=7.5, help="pier length (m)")
    ap.add_argument("--float-time", type=float, help="float time over the distance (s), gives the depth ratio")
    ap.add_argument("--downstream", type=float, help="downstream bearing (deg); default: mean of the passes")
    a = ap.parse_args()

    runs = pd.read_csv(a.runs)
    logs = {f: load_imu(f) for f in runs.file.unique()}

    def window(row, trim=False):
        d, R = logs[row.file]
        s = row.start_s + (TRIM_START if trim else 0)
        e = row.end_s - (TRIM_END if trim else 0)
        m = ((d.t >= s) & (d.t < e)).to_numpy()
        return R[m]

    zero = np.vstack([-window(r)[:, 2, :] for r in runs.itertuples() if r.type == "zero"])
    axis = zero.mean(axis=0)
    axis /= np.linalg.norm(axis)
    print(f"Rod axis in sensor frame: {np.round(axis, 3)}")

    rows = [r for r in runs.itertuples() if r.type in ("pass", "still")]
    rod = [np.einsum("nij,j->ni", window(r, trim=(r.type == "pass")), axis) for r in rows]

    # 3. downstream direction
    if a.downstream is None:
        h = np.vstack([w for r, w in zip(rows, rod) if r.type == "pass"])
        a.downstream = np.degrees(np.arctan2(h[:, 0].mean(), h[:, 1].mean())) % 360
    dn = np.radians(a.downstream)
    print(f"Downstream bearing: {a.downstream:.0f} deg\n")

    out = []
    for r, w in zip(rows, rod):
        along = w[:, 0] * np.sin(dn) + w[:, 1] * np.cos(dn)
        tan_t = along.mean() / (-w[:, 2]).mean()
        bearing = np.degrees(np.arctan2(w[:, 0].mean(), w[:, 1].mean())) % 360
        total = np.degrees(np.arccos(np.clip(-w[:, 2], -1, 1)))   # tilt from vertical, any direction
        v = a.distance / r.walk_time_s if r.type == "pass" else np.nan
        out.append(dict(type=r.type, walk_time_s=r.walk_time_s, v=v, tan=tan_t,
                        tilt_deg=np.degrees(np.arctan(tan_t)), bearing_deg=bearing, n=len(w),
                        total_mean=total.mean(), total_median=np.median(total), total_sd=total.std()))
    res = pd.DataFrame(out)
    passes = res[res.type == "pass"].sort_values("v").reset_index(drop=True)
    passes.index += 1
    print("Passes (sorted by walking speed):")
    print(passes[["walk_time_s", "v", "tilt_deg", "bearing_deg", "n"]].round(3).to_string())
    for _, s in res[res.type == "still"].iterrows():
        print(f"\nHeld still: mean tilt {s.total_mean:.1f} deg (median {s.total_median:.1f}, "
              f"sd {s.total_sd:.1f}), bearing {s.bearing_deg:.0f} deg, {s.n} samples")

    sign = np.sign(passes.tan.to_numpy())
    idx = np.where(np.diff(sign) != 0)[0]
    if len(idx) == 0:
        print("\nNo sign change between passes: the current is outside the walked speeds.")
        return
    i = idx[0]
    p3, p4 = passes.iloc[i], passes.iloc[i + 1]
    u_c = p3.v + (p4.v - p3.v) * p3.tan / (p3.tan - p4.tan)
    print(f"\nSign change between passes {i + 1} and {i + 2}: u_c = {u_c:.3f} m/s at vane depth")
    if a.float_time:
        u_s = a.distance / a.float_time
        print(f"Surface speed {u_s:.3f} m/s -> ratio r = u_c/u_s = {u_c / u_s:.3f}")


if __name__ == "__main__":
    main()
