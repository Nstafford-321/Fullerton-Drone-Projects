"""State estimator (PLAN_440 Phase A): the Kalman filter's maths, and shadow mode in a simulated race."""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import run_simulations as rs  # noqa: E402
from tello_core import sim  # noqa: E402
from tello_core.controllers import GateBrain, ManualBrain  # noqa: E402
from tello_core.estimator import Estimator, rot, stick_velocity  # noqa: E402


def _fly(e, v_cmd, seconds, dt=0.05, t0=0.0, vel_meas=None):
    t = t0
    for _ in range(int(seconds / dt)):
        t += dt
        e.command(t, v_cmd)
        e.predict(t, dt)
        if vel_meas is not None:
            e.update_velocity(*vel_meas)
    return t


def test_sticks_move_it_after_the_lag():
    e = Estimator(lag_s=0.5, tau_s=0.3)
    _fly(e, (100.0, 0.0, 0.0), 0.4)
    assert abs(e.pos[0]) < 1.0                                  # still inside the stick lag: hasn't moved
    _fly(e, (100.0, 0.0, 0.0), 3.0, t0=0.4)
    assert 80 < e.vel[0] <= 100 and e.pos[0] > 150


def test_uncertainty_grows_then_a_fix_shrinks_it():
    e = Estimator()
    s0 = e.sigma
    _fly(e, (80.0, 0.0, 0.0), 5.0)
    grown = e.sigma
    assert grown > s0
    assert e.update_position(e.pos[0] + 10, e.pos[1], 8.0, "pad")
    assert e.sigma < grown


def test_velocity_measurement_corrects_a_wrong_speed_model():
    e = Estimator(tau_s=0.3)
    _fly(e, (100.0, 0.0, 0.0), 4.0, vel_meas=(60.0, 0.0))     # the drone really flies 60, not 100
    assert abs(e.vel[0] - 60.0) < 15


def test_wild_readings_are_rejected():
    e = Estimator()
    assert not e.update_position(500.0, 0.0, 5.0, "pad")       # 5 m off a fresh estimate: a wrong pad / pose
    assert e.counts["pad rejected"] == 1 and abs(e.pos[0]) < 1e-6
    assert not e.update_height(400.0)


def test_gate_sighting_pulls_the_position_and_uses_the_pose_at_frame_time():
    e = Estimator()
    e.P[0:2, 0:2] = np.eye(2) * 60.0 ** 2                      # drifted: 60 cm unsure
    gate = (300.0, 0.0, 100.0)
    # the drone is really at x = 40 (estimate says 0), facing 90 deg right: the gate is 300-40 to its LEFT
    seen = rot(90.0).T @ (np.array(gate) - np.array([40.0, 0.0, 100.0]))
    e.s[2] = 100.0
    assert e.gate_distance(gate, seen, 90.0) < e.gate_distance((300.0, 200.0, 100.0), seen, 90.0)
    assert e.update_gate(gate, seen, 90.0)
    assert 25 < e.pos[0] < 45
    # delayed: the frame was taken back at x = 0 (estimate now 50) -> the correction is judged at the old pose
    d = Estimator()
    d.s[0], d.s[2] = 50.0, 100.0
    seen_then = rot(0.0).T @ (np.array(gate) - np.array([0.0, 0.0, 100.0]))
    assert d.update_gate(gate, seen_then, 0.0, ref_pos=(0.0, 0.0, 100.0))
    assert abs(d.pos[0] - 50.0) < 1.0                           # the old sighting agrees: no false 50 cm jump


def test_stick_model_matches_the_real_tello():
    v = stick_velocity((0, 100, 0, 0), 0.0, 190.0, real_model=True)
    assert math.isclose(math.hypot(v[0], v[1]), 140.0)           # top speed indoors
    assert np.allclose(stick_velocity((0, 10, 0, 0), 0.0, 190.0, True), 0.0)   # inside the dead band
    v = stick_velocity((50, 0, 0, 0), 90.0, 120.0, real_model=False)            # right stick, nose right -> backwards
    assert v[0] < -59 and abs(v[1]) < 1e-9


def test_predicted_gate_locks_onto_the_real_gate():
    """Phase B: from lap 2 the racer predicts where the next mapped gate appears; LOCKED only when the gate it flies
    at is that one - and then the predicted box sits on the real detection."""
    from tello_core import courselib
    ep = rs.Episode([], {"MANUAL": ManualBrain(), "GATE-RUN": GateBrain()}, "MANUAL", 1, gates=True)
    courselib.install(ep.world, "oval", 1, log=lambda m: None)
    seen = {"pred": 0, "locked": 0, "off": []}

    def hook(e, r):
        pg = r.out.overlay.get("predicted_gate")
        if pg is None:
            return
        seen["pred"] += 1
        t = r.out.target
        if pg["locked"] and t is not None and getattr(t, "cls", "") == "gate":
            seen["locked"] += 1
            seen["off"].append(math.hypot(pg["center"][0] - t.cx, pg["center"][1] - t.cy) / max(pg["half"], 1.0))

    ep.hooks.append(hook)
    ep.op.cmd("race:go", 1.0)
    ep.run(240, stop=lambda e: e.core.director.phase == "RESULT" and not e.world.motors)
    assert seen["pred"] > 50 and seen["locked"] > 20, seen
    off = sorted(seen["off"])
    assert off[len(off) // 2] < 0.6, off[len(off) // 2]          # median: inside the gate's own half-size


def test_shadow_mode_in_a_simulated_race():
    objs = sim.scene_race(np.random.default_rng(3), "line")
    logs = []
    ep = rs.Episode(objs, {"MANUAL": ManualBrain(), "GATE-RUN": GateBrain()}, "MANUAL", 3, gates=True)
    ep.core.log = logs.append
    ep.world.race_format = (0, 3)
    ep.op.cmd("race:go", 1.0)
    ep.run(90, stop=lambda e: e.core.director.phase == "RESULT" and not e.world.motors)
    s = ep.core.est_stats
    assert s["n"] > 100
    est_avg, odom_avg = s["est"] / s["n"], s["odom"] / s["n"]
    assert est_avg < max(2.0 * odom_avg, 40.0), (est_avg, odom_avg)    # sane before any gate updates (Phase B)
    assert any(m.startswith("[est] est (") for m in logs)
    assert any(m.startswith("[est] flight:") for m in logs)
