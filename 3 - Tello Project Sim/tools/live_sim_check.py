"""Fly a scenario headlessly the way the LIVE simulator (and the real Tello) flies: real-Tello speed model
(1.9 cm/s per stick %, ~140 cm/s cap, 12 % stick dead band), the station's speed mode, the default race settings.
run_simulations.py's Episode flies an idealised model by default - this is what exposed the live-only bugs of
2026-10-13 (laps never counted, RTH crawl).

  python tools/live_sim_check.py race <seed> [laps]     # RACE SIMULATOR course, countdown-free: takeoff, GO, laps, land
  python tools/live_sim_check.py rth <seed>             # fly out ~13 m, press R, watch it come home and ask to land
  env SPEED=FAST|NORMAL|SLOW (default FAST for race, NORMAL for rth)
"""
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
os.chdir(HERE)

import numpy as np  # noqa: E402

import run_simulations as rs  # noqa: E402
from tello_core import config, sim  # noqa: E402
from tello_core.controllers import GateBrain, ManualBrain  # noqa: E402


def live(ep, speed):
    """Make an Episode fly like the live station / real Tello."""
    ep.world.v_full = config.TELLO_RC_FULL_CMS
    ep.world.real_model = True
    ep.core.speed_mode = speed
    return ep


def race(seed, laps=3, speed="FAST", scene=None, quiet=False):
    config.GATE_LAPS = laps
    config.DEMO_AUTO_LAND = True
    gates = scene if scene is not None else sim.scene_race_demo(np.random.default_rng(seed))
    gb = GateBrain()
    ep = live(rs.Episode(gates, {"MANUAL": ManualBrain(), "GATE-RUN": gb}, "GATE-RUN", seed, gates=True), speed)
    laps_seen = []
    ep.hooks.append(lambda e, r: laps_seen.append(gb.lap) if gb.lap and (not laps_seen or laps_seen[-1] != gb.lap)
                    else None)
    times = []
    orig_log = gb.log

    def log(m):
        if m.startswith("[gates] race finished"):
            times.append(m)
        orig_log(m)
    gb.log = log
    ep.op.cmd("takeoff", 2.0)
    ep.op.cmd("go", 7.0)
    ep.run(60 + 90 * laps, stop=lambda e: e.world.t > 20 and not e.world.motors)
    out = {"laps_done": max(laps_seen or [0]), "laps": laps, "landed": not ep.world.motors, "t": round(ep.world.t, 1),
           "contacts": sum(1 for c in ep.world.contacts if c["kind"] == "gate"), "finished": times[-1] if times else None}
    if not quiet:
        print(out)
    ep.close()
    return out


def rth(seed, speed="NORMAL"):
    ep = live(rs.Episode(sim.scene_playground(np.random.default_rng(seed)), {"MANUAL": ManualBrain()}, "MANUAL", seed),
              speed)
    ep.op.cmd("takeoff", 1.0)
    ep.op.sticks.append((5.0, 15.0, {"pitch": 1.0}))
    ep.op.cmd("rth", 17.0)
    ep.core.odom.var = 300.0 ** 2                  # like after a long race
    ep.run(60)
    home = float(np.hypot(*ep.world.pos[:2]))
    out = {"home_err_cm": round(home), "flying": ep.world.flying,
           "asked_to_land": any("LAND HERE" in m for _, m in ep.events)}
    print(out)
    ep.close()
    return out


if __name__ == "__main__":
    mode, seed = sys.argv[1], int(sys.argv[2])
    if mode == "race":
        race(seed, int(sys.argv[3]) if len(sys.argv) > 3 else 3, os.environ.get("SPEED", "FAST"))
    elif mode == "rth":
        rth(seed, os.environ.get("SPEED", "NORMAL"))
