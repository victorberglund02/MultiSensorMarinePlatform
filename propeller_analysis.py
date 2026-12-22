
import argparse

import numpy as np
import pandas as pd

HOLD_OFF_US = 20000


def pulses_sensor_a(path):
    t_first = None
    times = []
    for line in open(path):
        p = line.strip().split(",")
        if len(p) < 3 or not p[2].lstrip("-").isdigit():
            continue
        us = int(p[2])
        if t_first is None:
            t_first = us
        if p[1] == "E" and p[3] == "A" and p[4] == "0":
            times.append(us)
    kept, last = [], -np.inf
    for us in times:
        if us - last >= HOLD_OFF_US:
            kept.append(us)
            last = us
    return (np.array(kept) - t_first) / 1e6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("passes", help="CSV with file,direction,start_s,end_s,walk_time_s,surface_time_s")
    ap.add_argument("--current", type=float, required=True, help="current at propeller depth u_c (m/s)")
    ap.add_argument("--ratio", type=float, default=0.86, help="depth-to-surface speed ratio r")
    ap.add_argument("--distance", type=float, default=7.5, help="pier length (m)")
    a = ap.parse_args()

    passes = pd.read_csv(a.passes)
    pulses = {f: pulses_sensor_a(f) for f in passes.file.unique()}

    rows = []
    for p in passes.itertuples():
        t = pulses[p.file]
        t = t[(t >= p.start_s) & (t < p.end_s)]
        n = (len(t) - 1) / (t[-1] - t[0]) if len(t) > 2 else 0.0
        if p.direction == "still":
            v = np.nan
            u = a.ratio * a.distance / p.surface_time_s
        else:
            v = a.distance / p.walk_time_s
            u = a.current + v if p.direction == "up" else a.current - v
        rows.append(dict(direction=p.direction, t_s=p.walk_time_s, v=v, u=u,
                         pulses=len(t), n=n, K=u / n if n > 0 else np.nan))

    res = pd.DataFrame(rows)
    res.index += 1
    print(res.round(3).to_string())
    k = res[res.direction != "still"].K
    print(f"\nK from the passes: mean {k.mean():.3f} m/rev, sd {k.std():.3f}, "
          f"range {k.min():.3f}-{k.max():.3f}")


if __name__ == "__main__":
    main()
