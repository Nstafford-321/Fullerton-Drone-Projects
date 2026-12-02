"""Gate detector benchmark on simulator renders: random colours / distances / angles / offsets.

    python tools/bench_gate_detector.py            # GateFinder (auto)
    python tools/bench_gate_detector.py color      # fixed-colour detector (orange gates only)

Reports detection rate, corner (PnP) availability and distance / lateral error by colour family.
"""

import math
import os
import sys
import time
from collections import defaultdict

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tello_core import config, sim  # noqa: E402
from tello_core.detection import gate_pose, make_gate_detector  # noqa: E402


def family(c):
    b, g, r = c
    if min(c) > 200:
        return "white"
    if max(c) < 60:
        return "black"
    h = cv2.cvtColor(np.uint8([[c]]), cv2.COLOR_BGR2HSV)[0, 0, 0]
    return ["red", "orange", "yellow", "green", "cyan", "blue", "purple", "pink"][min(int(h // 22.5), 7)]


def main():
    kind = sys.argv[1] if len(sys.argv) > 1 else "auto"
    if len(sys.argv) > 3:
        config.GATE_OUTER_CM = float(sys.argv[3])
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 300
    rng = np.random.default_rng(7)
    stats = defaultdict(lambda: {"n": 0, "det": 0, "pnp": 0, "derr": [], "lerr": [], "perr": []})
    t_det = []
    for i in range(n):
        col = sim.rand_gate_color(rng) if kind != "color" else (0, 120, 255)
        d = rng.uniform(150, 550)
        brg = rng.uniform(-25, 25)
        gate_yaw = rng.uniform(-45, 45)
        z = rng.uniform(30, 110)
        gx, gy = d * math.cos(math.radians(brg)), d * math.sin(math.radians(brg))
        gate = sim.SimObject("g", "gate", (gx, gy, z), (10, 80, 80), col, kind="gate", yaw=gate_yaw)
        w = sim.SimWorld([gate], seed=i, wind=False)
        w.pos[:] = (0, 0, rng.uniform(70, 150))
        w.history.clear()
        w.history.append((0.0, w.pos.copy(), 0.0, 0.0))
        img = w.render(latency=0)
        det = make_gate_detector(kind)
        dets = []
        for _ in range(config.GATE_CONFIRM_FRAMES + 1):
            t0 = time.time()
            dets = det.detect(img)
            t_det.append(time.time() - t0)
        f = family(col)
        s = stats[f]
        s["n"] += 1
        if dets:
            s["det"] += 1
            p = gate_pose(dets[0])
            if p is not None and p.source == "pnp":
                s["pnp"] += 1
                c = np.array([gx, gy, z + gate.bar + gate.opening / 2]) - w.pos
                true_d = float(np.linalg.norm(c))
                s["derr"].append(abs(p.dist - true_d) / true_d)
                # lateral offset of the drone from the gate centre line (true)
                r = math.radians(gate_yaw)
                fwd, right = np.array([math.cos(r), math.sin(r)]), np.array([-math.sin(r), math.cos(r)])
                true_lat = float(np.dot(-c[:2], right))
                s["lerr"].append(abs(p.lateral - true_lat))
                s["perr"].append(abs(((p.psi - gate_yaw) + 180) % 360 - 180))
    print(f"detector={kind}  frames={n}  detect time {1000 * np.mean(t_det):.1f} ms/frame")
    tot = {"n": 0, "det": 0, "pnp": 0}
    for f in sorted(stats):
        s = stats[f]
        for k in tot:
            tot[k] += s[k]
        de = f"{100 * np.median(s['derr']):.1f}%" if s["derr"] else "-"
        le = f"{np.median(s['lerr']):.0f}cm" if s["lerr"] else "-"
        pe = f"{np.median(s['perr']):.1f}deg" if s["perr"] else "-"
        print(f"  {f:7s} n={s['n']:3d}  detected {100 * s['det'] / s['n']:5.1f}%  corners {100 * s['pnp'] / s['n']:5.1f}%"
              f"  dist err {de:>6s}  lateral err {le:>5s}  angle err {pe:>7s}")
    print(f"  ALL     n={tot['n']:3d}  detected {100 * tot['det'] / tot['n']:5.1f}%  corners {100 * tot['pnp'] / tot['n']:5.1f}%")


if __name__ == "__main__":
    main()
