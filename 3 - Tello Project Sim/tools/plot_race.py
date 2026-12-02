"""Top-down plot of a simulated gate race: drone path, gates (with the direction they face), passes, hits.

    python tools/plot_race.py random 103            # layout, seed  -> sim_reports/race_random_103.png
    python tools/plot_race.py slalom 100 --distract
"""

import argparse
import math
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import run_simulations as rs  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("layout", default="random", nargs="?")
    ap.add_argument("seed", type=int, default=100, nargs="?")
    ap.add_argument("--distract", action="store_true")
    ap.add_argument("--laps", type=int, default=1)
    ap.add_argument("--rect", action="store_true", help="rectangular 100x70 gates (the 'rect' scenario)")
    a = ap.parse_args()

    path, states = [], []
    orig = rs.Episode.run

    def run(self, until, stop=None):
        def hook(e, r):
            path.append((e.world.pos[0], e.world.pos[1], e.world.yaw))
            states.append(r.status)
        if not any(getattr(h, "_plot", 0) for h in self.hooks):
            hook._plot = 1
            self.hooks.append(hook)
        return orig(self, until, stop)

    rs.Episode.run = run
    if a.rect:
        a.layout = "rect"
        ok, out, ep = rs.sc_rect(a.seed)
    else:
        ok, out, ep = rs.sc_race(a.seed, a.layout, distract=a.distract, laps=a.laps,
                                 color_change=a.layout == "loop")
    w = ep.world
    fig, ax = plt.subplots(figsize=(10, 8))
    p = np.array(path)
    ax.plot(p[:, 1], p[:, 0], "-", color="tab:blue", lw=1, label="drone")
    for i in range(0, len(p), 45):
        ax.annotate("", xy=(p[i, 1] + 25 * math.sin(math.radians(p[i, 2])), p[i, 0] + 25 * math.cos(math.radians(p[i, 2]))),
                    xytext=(p[i, 1], p[i, 0]), arrowprops=dict(arrowstyle="->", color="tab:blue", lw=0.8))
    for o in w.objects:
        x, y = o.pos[0], o.pos[1]
        col = np.array(o.color[::-1]) / 255.0
        if o.kind == "gate":
            r = math.radians(o.yaw)
            half = (o.opening / 2 + o.bar)
            dx, dy = -math.sin(r) * half, math.cos(r) * half          # gate plane (right vector)
            ax.plot([y - dy, y + dy], [x - dx, x + dx], "-", color=col, lw=4)
            ax.annotate("", xy=(y + 60 * math.sin(r), x + 60 * math.cos(r)), xytext=(y, x),
                        arrowprops=dict(arrowstyle="->", color="gray"))
            ax.text(y + 15, x + 15, o.name, fontsize=8)
        else:
            ax.plot(y, x, "s", color=col, ms=8)
    for c in w.contacts:
        ax.plot([], [])
    hits = [c for c in w.contacts if c["kind"] == "gate"]
    ax.set_title(f"{a.layout} seed {a.seed}: {'PASS' if ok else 'FAIL'}  in_order {out['in_order']}/{out['need']}  "
                 f"hits {len(hits)}  t={out['time']}s")
    ax.set_xlabel("y (right) cm")
    ax.set_ylabel("x (forward) cm")
    ax.axis("equal")
    ax.grid(alpha=0.3)
    os.makedirs("sim_reports", exist_ok=True)
    f = os.path.join("sim_reports", f"race_{a.layout}_{a.seed}.png")
    fig.savefig(f, dpi=90)
    print(f, out)
    for t, m in ep.events:
        if "gates" in m or "contact" in m:
            print(t, m)


if __name__ == "__main__":
    main()
