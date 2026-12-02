"""Race lab: fly the autonomous racer over every course layout the way the LIVE station flies (real-Tello stick
model: 1.9 cm/s per stick %, ~140 cm/s cap, 12 % dead band) and measure HESITATION gate by gate - slowing hard,
stopping or backing up in the last 3.5 m before a gate - plus time, laps, gates, frame contacts.

  python tools/race_lab.py                       # every layout, seeds 1-4, physical + virtual gates
  python tools/race_lab.py --only ar --seeds 1-2 # just the virtual (AR) courses
  python tools/race_lab.py --layouts demo,splits --seeds 1-8 -v

Reports go to sim_reports/race_lab_<time>.json (+ a summary table on screen).
"""
import argparse
import collections
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
os.chdir(HERE)

LIB = ["aigp chicane", "aigp procedural", "oval"]       # the simulator courses (AI-GP ones with the 'aigp' gate profile)
PHYS = ["demo", "loop", "random"]                       # hanging-gate scenes: an 8-gate loop + random unknown ones
AR = ["oval", "big oval", "random"]                    # the virtual courses flown on the real Tello


class Meter:
    """Per-tick hook: hesitation before gates (forward speed collapsing / reversing close to the target)."""

    def __init__(self):
        self.hes_t = 0.0
        self.events = 0
        self.reasons = collections.Counter()
        self.back_t = 0.0
        self.peak = 0.0
        self.in_h = False
        self.tgt = None
        self.min_ratio = []

    def __call__(self, ep, res):
        import numpy as np
        gb = ep.core.brain
        w = ep.world
        if type(gb).__name__ != "GateBrain" or not w.flying:
            return
        yaw = math.radians(w.yaw)
        vf = float(w.vel[0] * math.cos(yaw) + w.vel[1] * math.sin(yaw))
        td = res.out.target_dist
        tw = getattr(gb, "target_world", None)
        key = None if tw is None else tuple(np.round(tw[:2] / 80))
        if key != self.tgt:                          # new target: new approach
            if self.tgt is not None and self.peak > 60:
                self.min_ratio.append(getattr(self, "lo", 1.0))
            self.tgt, self.peak, self.lo, self.in_h = key, 0.0, 1.0, False
        if gb.state != "APPROACH" or td is None or td > 350:
            self.in_h = False
            return
        self.peak = max(self.peak, vf)
        if self.peak > 60:
            self.lo = min(self.lo, max(vf, 0.0) / self.peak)
        dt = 1 / 30
        hes = self.peak > 60 and (vf < 0.45 * self.peak or (res.rc[1] < -3 and vf < 40))
        if vf < -10:
            self.back_t += dt
        if hes:
            self.hes_t += dt
            if not self.in_h:
                self.events += 1
                st = (res.status or "").split(" ")
                self.reasons[" ".join(st[:3]) if st and st[0] != "GATE" else
                             ("approach-slow" if res.rc[1] >= 0 else "approach-reverse")] += 1
        self.in_h = hes


def _live(ep):
    from tello_core import config
    ep.world.v_full = config.TELLO_RC_FULL_CMS
    ep.world.real_model = True
    return ep


def run_one(job):
    kind, layout, seed, speed_mode = job
    import numpy as np  # noqa: F401
    import run_simulations as rs
    from tello_core import config
    for kv in os.environ.get('LAB_SET', '').split(';'):
        if kv:
            k, v = kv.split('=')
            setattr(config, k, eval(v))
    meter = Meter()
    orig_init, orig_run = rs.Episode.__init__, rs.Episode.run

    def init(self, *a, **k):
        orig_init(self, *a, **k)
        _live(self)
        self.core.speed_mode = speed_mode

    def run(self, *a, **k):
        if meter not in self.hooks:
            self.hooks.append(meter)
        return orig_run(self, *a, **k)
    rs.Episode.__init__, rs.Episode.run = init, run
    t0 = time.time()
    try:
        if kind == "phys":
            loop = layout in ("loop", "demo")
            ok, out, ep = rs.sc_race(seed, layout, laps=3 if loop else 1, max_s=420 if loop else 200)
            res = {"ok": bool(ok), "time": out["time"], "gates": out["in_order"], "need": out["need"],
                   "contacts": out["gate_hits"], "laps": out["lap_times"]}
        elif kind == "lib":
            ok, out, ep = rs.sc_lib(seed, layout, max_s=300, laps=2)
            res = {"ok": bool(ok), "time": out["time"], "gates": out["in_order"], "need": out["need"],
                   "contacts": out["gate_hits"], "laps": out["laps"], "wrong_dir": out["wrong_dir"]}
        else:
            ok, out, ep = rs.sc_ar(seed, layout, laps=2, max_s=420)
            res = {"ok": bool(ok), "time": out["time"], "gates": out["passes"], "need": out["gates"] * 2,
                   "contacts": out["misses"], "laps": out["laps"]}
        events = [m for _, m in ep.events if "RECOVER" in m or "MISSED" in m or "too close" in m]
    except Exception as e:  # a crash in one scenario must not kill the lab
        res, events = {"ok": False, "error": repr(e)}, []
    finally:
        rs.Episode.__init__, rs.Episode.run = orig_init, orig_run
    res.update({"kind": kind, "layout": layout, "seed": seed, "speed": speed_mode,
                "hes_s": round(meter.hes_t, 2), "hes_n": meter.events, "back_s": round(meter.back_t, 2),
                "reasons": dict(meter.reasons), "min_ratio": round(min(meter.min_ratio), 2) if meter.min_ratio else None,
                "wall": round(time.time() - t0, 1), "notes": events[:6]})
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["phys", "ar", "lib", "all"], default="all")
    ap.add_argument("--layouts", default=None, help="comma list (default: all of the chosen kind)")
    ap.add_argument("--seeds", default="1-4")
    ap.add_argument("--speed", default="FAST")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    ap.add_argument("-v", action="store_true")
    a = ap.parse_args()
    lo, _, hi = a.seeds.partition("-")
    seeds = list(range(int(lo), int(hi or lo) + 1))
    want = a.layouts.split(",") if a.layouts else None
    jobs = []
    if a.only in ("phys", "all"):
        jobs += [("phys", L, s, a.speed) for L in PHYS if not want or L in want for s in seeds]
    if a.only in ("lib", "all"):
        jobs += [("lib", L, s, a.speed) for L in LIB if not want or L in want for s in seeds]
    if a.only in ("ar", "all"):
        jobs += [("ar", L, s, a.speed) for L in AR if not want or L in want for s in seeds]
    t0 = time.time()
    with ProcessPoolExecutor(a.jobs) as ex:
        results = list(ex.map(run_one, jobs))
    by = collections.defaultdict(list)
    for r in results:
        by[(r["kind"], r["layout"])].append(r)
        if a.v or not r.get("ok"):
            print(r)
    print(f"\n{'course':24s} {'pass':>5s} {'time':>7s} {'hes s':>6s} {'hes n':>6s} {'back s':>6s} {'contact':>7s}")
    tot = collections.Counter()
    for (k, L), rs_ in by.items():
        n = len(rs_)
        ok = sum(r.get("ok", False) for r in rs_)
        f = lambda key: sum(r.get(key, 0) or 0 for r in rs_) / n  # noqa: E731
        print(f"{k + ':' + L:24s} {ok:>2d}/{n:<2d} {f('time'):7.1f} {f('hes_s'):6.2f} {f('hes_n'):6.1f} "
              f"{f('back_s'):6.2f} {f('contacts'):7.1f}")
        tot["ok"] += ok
        tot["n"] += n
        tot["hes"] += sum(r.get("hes_n", 0) for r in rs_)
        for r in rs_:
            for k2, v in r.get("reasons", {}).items():
                tot["why:" + k2] += v
    print(f"\nTOTAL {tot['ok']}/{tot['n']} passed, {tot['hes']} hesitations  ({time.time() - t0:.0f}s)")
    print("hesitation causes:", {k[4:]: v for k, v in tot.items() if k.startswith("why:")})
    os.makedirs("sim_reports", exist_ok=True)
    path = f"sim_reports/race_lab_{time.strftime('%Y%m%d_%H%M%S')}.json"
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=1)
    print("->", path)


if __name__ == "__main__":
    main()
