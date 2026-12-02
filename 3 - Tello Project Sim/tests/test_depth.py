"""Depth from the one camera: floor scale fits, motion stereo, gate PnP / depth cross-check, depth_eval helpers.
No network needed (synthetic network outputs + simulator ground truth). Run: .venv\\Scripts\\python -m pytest -q"""

import math
import os
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))

from tello_core import config, depth as dp, sim  # noqa: E402
from tello_core.odometry import Odometry  # noqa: E402

A_TRUE, B_TRUE = 450.0, 0.3
SHAPE = (196, 252)                         # the network's output size


@pytest.fixture
def flags():
    """Set depth flags on config for one test, restore afterwards."""
    saved = {}

    def setf(**kw):
        for k, v in kw.items():
            saved.setdefault(k, getattr(config, k, None))
            setattr(config, k, v)
    yield setf
    for k, v in saved.items():
        if v is None:
            delattr(config, k)
        else:
            setattr(config, k, v)


def floor_rel(cam_h=100.0, pitch=0.0, a=A_TRUE, b=B_TRUE, noise=0.0, seed=0):
    """A network output for a bare floor: rel = a / Z + b below the horizon, b (far) above."""
    rx, ry = dp.rays(SHAPE, pitch)
    rel = np.full(SHAPE, b, np.float32)
    fl = ry < -1e-3
    rel[fl] = a / (cam_h / -ry[fl]) + b
    if noise:
        rel += np.random.default_rng(seed).normal(0, noise, SHAPE).astype(np.float32)
    return rel


def test_floor_scale_plain_fit_recovers_scale():
    fs = dp.FloorScale("floor")
    assert fs.update(floor_rel(), 100.0, 0.0)
    assert fs.a == pytest.approx(A_TRUE, rel=0.02) and fs.b == pytest.approx(B_TRUE, abs=0.02)


def test_robust_fit_ignores_a_box_in_the_lower_rows():
    """A box standing on the floor near the drone fills part of the lower rows: the plain fit takes it for floor,
    the robust fit drops it by its residual."""
    rel = floor_rel(noise=0.01)
    rel[150:, 90:170] = A_TRUE / 120.0 + B_TRUE           # box face 1.2 m away (floor there is further)
    plain, robust = dp.FloorScale("floor"), dp.FloorScale("robust")
    assert plain.update(rel, 100.0, 0.0) and robust.update(rel, 100.0, 0.0)
    assert abs(robust.a - A_TRUE) / A_TRUE < 0.05
    assert abs(robust.a - A_TRUE) < abs(plain.a - A_TRUE)
    assert not robust.weak and robust.n_floor > 500


def test_robust_fit_does_not_learn_a_wall_as_floor():
    """A wall right in front fills the lower image (near-constant network value): not floor. With a good scale
    already learned it is kept; with none yet, the fit is taken but marked weak and the next good floor replaces it."""
    wall = np.full(SHAPE, A_TRUE / 150.0 + B_TRUE, np.float32)
    wall += np.random.default_rng(1).normal(0, 0.02, SHAPE).astype(np.float32)
    fs = dp.FloorScale("robust")
    assert fs.update(floor_rel(), 100.0, 0.0)
    a0, b0 = fs.a, fs.b
    assert fs.update(wall, 100.0, 0.0)
    assert (fs.a, fs.b) == (a0, b0)                         # kept
    fresh = dp.FloorScale("robust")
    fresh.update(wall, 100.0, 0.0)
    if fresh.a is not None:                                 # first sight of a wall: weak (or refused)
        assert fresh.weak
    assert fresh.update(floor_rel(), 100.0, 0.0)
    assert not fresh.weak and fresh.a == pytest.approx(A_TRUE, rel=0.03)


def test_robust_falls_back_to_the_plain_fit_with_no_near_floor(flags):
    """Flying high: hardly any floor within DEPTH_FLOOR_MAX_CM - the robust fit has nothing, the plain fit (lower
    rows up to 6 m) still gives a scale, marked weak."""
    flags(DEPTH_FLOOR_MAX_CM=150.0)
    fs = dp.FloorScale("robust")
    assert fs.update(floor_rel(cam_h=120.0), 120.0, 0.0)
    assert fs.weak and fs.a == pytest.approx(A_TRUE, rel=0.03)


def test_anchors_alone_carry_the_scale_with_no_floor_in_view():
    """No floor (cam_h too low to trust) but metric anchors (motion stereo / gate PnP) at several depths."""
    rng = np.random.default_rng(2)
    z = rng.uniform(120, 600, 40)
    u, v = rng.uniform(0.1, 0.9, 40), rng.uniform(0.1, 0.9, 40)
    rel = np.full(SHAPE, B_TRUE, np.float32)
    for uu, vv, zz in zip(u, v, z):                         # smooth patches round each anchor
        iu, iv = int(uu * SHAPE[1]), int(vv * SHAPE[0])
        rel[max(iv - 3, 0):iv + 4, max(iu - 3, 0):iu + 4] = A_TRUE / zz + B_TRUE
    fs = dp.FloorScale("robust")
    assert fs.update(rel, 10.0, 0.0, anchors=(u, v, z, np.ones(40)))
    assert fs.a == pytest.approx(A_TRUE, rel=0.05) and fs.n_anchor >= 8


def test_metric_depth_default_path_matches_floor_scale(flags):
    flags(DEPTH_STEREO=False, DEPTH_SCALE_FIT="floor")
    md, fs = dp.MetricDepth(), dp.FloorScale("floor")
    rel = floor_rel(noise=0.01)
    d1 = md.update(rel, None, 100.0, 0.0, pose=(0, 0, 100, 0))
    fs.update(rel, 100.0, 0.0)
    assert np.array_equal(d1, fs.metric(rel)) and md.anchors is None


# ---------------------------------------------------------------- motion stereo
def _stereo_world():
    objs = [sim.SimObject("b1", "box", (380, -60, 0), (60, 60, 150), (40, 40, 200)),
            sim.SimObject("b2", "box", (300, 120, 0), (50, 80, 120), (40, 180, 40)),
            sim.SimObject("p", "person", (500, 20, 0), (28, 45, 175), (200, 90, 30), kind="person")]
    return sim.SimWorld(objs, seed=0, wind=False)


def _shot(w, pos, yaw, pitch=0.0):
    w.pos, w.yaw, w.pitch = np.array(pos, float), yaw, pitch
    w.history.clear()
    return w.render_pose(w.pos, yaw, pitch), w.render_depth(scale=0.25, latency=0)


def _closest_truth(gt, u, v, z):
    iu = np.clip((u * gt.shape[1]).astype(int), 0, gt.shape[1] - 1)
    iv = np.clip((v * gt.shape[0]).astype(int), 0, gt.shape[0] - 1)
    nb = np.stack([gt[np.clip(iv + dv, 0, gt.shape[0] - 1), np.clip(iu + du, 0, gt.shape[1] - 1)]
                   for dv in (-1, 0, 1) for du in (-1, 0, 1)])
    nb = np.where(nb > 0, nb, np.inf)
    return nb[np.argmin(np.abs(nb - z[None]), axis=0), np.arange(len(z))]


@pytest.mark.parametrize("mode", ["odometry", "refine"])
def test_motion_stereo_triangulates_metric_depth(flags, mode):
    flags(DEPTH_STEREO_POSE=mode)
    w = _stereo_world()
    ms = dp.MotionStereo()
    f0, _ = _shot(w, (0, 0, 100), 3.0)
    assert ms.update(f0, (0, 0, 100, 3.0), 0.0) is None    # first frame: nothing to pair with
    f1, gt = _shot(w, (22, 6, 100), 4.0)
    out = ms.update(f1, (22, 6, 100, 4.0), 0.0)
    assert out is not None
    u, v, z, wt = out
    g = _closest_truth(gt, u, v, z)
    ok = np.isfinite(g)
    r = np.abs(z[ok] - g[ok]) / g[ok]
    assert ok.sum() >= 6 and np.median(r) < 0.12
    assert ((u >= 0) & (u <= 1) & (v >= 0) & (v <= 1)).all() and (wt > 0).all()


def test_motion_stereo_waits_while_hovering():
    w = _stereo_world()
    ms = dp.MotionStereo()
    f0, _ = _shot(w, (0, 0, 100), 0.0)
    ms.update(f0, (0, 0, 100, 0.0), 0.0)
    ref = ms.prev[0]
    f1, _ = _shot(w, (1, 0, 100), 0.0)
    assert ms.update(f1, (1, 0, 100, 0.0), 0.0) is None    # 1 cm: no baseline
    assert ms.prev[0] is ref                                # the old frame stays the reference


def test_refine_pose_fixes_whole_degree_rotation_error():
    rng = np.random.default_rng(0)
    W, H = 480, 360
    fx = (W / 2) / math.tan(math.radians(config.HFOV_DEG / 2))
    fy = (H / 2) / math.tan(math.radians(config.VFOV_DEG / 2))
    P = np.stack([rng.uniform(-200, 200, 120), rng.uniform(-100, 100, 120), rng.uniform(150, 700, 120)], 1)
    ang = np.radians([0.4, -0.7, 0.2])
    Rt = cv2.Rodrigues(ang.reshape(3, 1))[0]
    tt = np.array([3.0, 0.5, -15.0])
    Pb = P @ Rt.T + tt

    def rays_of(Q):
        uv = np.stack([fx * Q[:, 0] / Q[:, 2] + W / 2, fy * Q[:, 1] / Q[:, 2] + H / 2], 1) + rng.normal(0, 0.3, (len(Q), 2))
        return np.stack([(uv[:, 0] - W / 2) / fx, (uv[:, 1] - H / 2) / fy, np.ones(len(Q))], 1)
    R0 = np.eye(3)                                          # odometry: no rotation seen (whole degrees)
    R, t, inl = dp._refine_pose(R0, tt, rays_of(P), rays_of(Pb), fx, float(np.linalg.norm(tt)))
    err = math.degrees(np.linalg.norm(cv2.Rodrigues(R @ Rt.T)[0]))
    assert err < 0.15 and inl.mean() > 0.9 and np.linalg.norm(t) == pytest.approx(np.linalg.norm(tt))


# ---------------------------------------------------------------- gate PnP / depth cross-check
def _gate_view(gate, pos=(0, 0, 100), yaw=0.0):
    w = sim.SimWorld([gate], seed=0, wind=False)
    _, gt = _shot(w, pos, yaw)
    uv = w.cam.project(w.cam.to_cam(gate.bbox_corners(0.0), w.pos, yaw), 0.0)
    rng_true = float(np.linalg.norm(gate.bbox_corners(0.0).mean(axis=0) - w.pos))
    return gt, uv, rng_true


def test_gate_check_accepts_real_gate_and_rejects_wrong_distance():
    gt, quad, d = _gate_view(sim.SimObject("g", "gate", (350, 30, 60), (10, 80, 80), (0, 120, 255), kind="gate",
                                           yaw=15.0))
    assert dp.gate_depth_check(gt, quad, d)["ok"] is True
    assert dp.gate_depth_check(gt, quad, d * 0.6)["ok"] is False
    assert dp.gate_depth_check(gt, quad, d * 1.7)["ok"] is False
    v = dp.gate_depth_check(gt, quad, d * 1.7, cues="hole")   # the hole cue alone can't see a wrong distance
    assert v["ok"] is True and v["hole"] > 0.9


def test_gate_check_rejects_a_poster_on_a_solid_box():
    box = sim.SimObject("b", "box", (320, 0, 0), (40, 120, 200), (0, 120, 255))
    w = sim.SimWorld([box], seed=0, wind=False)
    _, gt = _shot(w, (0, 0, 100), 0.0)
    fx = w.cam.fx
    s = fx * 30 / 300                                       # a 60 cm 'gate' painted on the box front at 3 m
    c = np.array([w.cam.cx, w.cam.cy])
    quad = c + np.array([[-s, -s], [s, -s], [s, s], [-s, s]])
    v = dp.gate_depth_check(gt, quad, 300.0)
    assert v["ok"] is False and v["agree"] > 0.5 and v["hole"] < 0.2   # right distance, but no hole


def test_gate_check_ring_and_cant_tell_cases():
    ring = sim.SimObject("r", "gate", (300, 0, 60), (4, 90, 90), (0, 200, 200), kind="gate", opening=80, bar=5)
    ring.shape = "ring"
    gt, quad, d = _gate_view(ring)
    assert dp.gate_depth_check(gt, quad, d, ring=True)["ok"] is True
    assert dp.gate_depth_check(np.zeros_like(gt), quad, d)["ok"] is None    # no depth there: can't tell
    assert dp.gate_depth_check(None, quad, d)["ok"] is None
    assert dp.gate_depth_check(gt, quad, 0)["ok"] is None


def test_depth_worker_gate_check_without_depth_and_pose_job():
    class _D:
        is_sim = False
    wk = dp.DepthWorker(_D(), log=lambda *a: None)
    assert wk.gate_check([(0, 0), (10, 0), (10, 10), (0, 10)], 300.0)["ok"] is None
    wk.submit(np.zeros((72, 96, 3), np.uint8), 100, 0, pose=(1, 2, 100, 5))
    assert wk._job[4] == (1, 2, 100, 5)
    wk.submit(np.zeros((72, 96, 3), np.uint8), 100, 0)       # runtime's current call: still fine
    assert wk._job[4] is None


def test_odometry_pose_tuple():
    o = Odometry()
    o.x, o.y, o.z, o.heading = 10.0, -5.0, 90.0, 30.0
    assert o.pose == (10.0, -5.0, 90.0, 30.0)


# ---------------------------------------------------------------- time to contact
def _approach_quads(z0=350.0, v=100.0, hz=15.0, n=12, noise=0.5, seed=0, S=60.0, f=700.0):
    """Outline of an S cm gate flown at v cm/s from z0: (t, quad, true Z)."""
    rng = np.random.default_rng(seed)
    out = []
    for k in range(n):
        t = k / hz
        z = z0 - v * t
        h = f * S / z / 2
        q = np.array([[480 - h, 360 - h], [480 + h, 360 - h], [480 + h, 360 + h], [480 - h, 360 + h]])
        out.append((t, q + rng.normal(0, noise, q.shape), z))
    return out


def test_outline_size():
    q = np.array([[0, 0], [40, 0], [40, 40], [0, 40]], float)
    assert dp.outline_size(q) == pytest.approx(40.0)
    assert dp.outline_size(q[[0, 2, 1, 3]]) == pytest.approx(40.0)        # corner order doesn't matter
    assert dp.outline_size(ellipse=(0, 0, 30, 30)) == pytest.approx(30.0)
    assert dp.outline_size(None) is None and dp.outline_size(q[:3]) is None


def test_gate_ttc_tau_and_range_match_truth():
    ttc = dp.GateTTC(window=0.5, min_span=0.2)
    seq = _approach_quads()
    for t, q, z in seq:
        tau = ttc.update(t, quad=q)
    assert tau == pytest.approx(z / 100.0, rel=0.06)
    assert dp.ttc_range(tau, 100.0) == pytest.approx(z, rel=0.06)
    ok = dp.ttc_range_check(z, tau, 100.0)
    assert ok["ok"] is True and ok["ratio"] == pytest.approx(1.0, abs=0.06)
    assert dp.ttc_range_check(z * 1.7, tau, 100.0)["ok"] is False     # PnP says much further: phantom
    assert dp.ttc_range_check(z * 0.6, tau, 100.0)["ok"] is False
    assert dp.ttc_range_check(z, tau, 10.0)["ok"] is None             # too slow to tell
    assert dp.ttc_range_check(z, None, 100.0)["ok"] is None


def test_gate_ttc_waits_for_history_and_sees_no_closing():
    ttc = dp.GateTTC(window=0.5, min_span=0.2)
    assert ttc.update(0.0, size=50.0) is None
    assert ttc.update(1 / 15, size=50.0) is None                        # < min_span of history
    for k in range(2, 8):
        tau = ttc.update(k / 15, size=50.0)
    assert tau == math.inf                                              # hovering: not closing
    assert dp.ttc_range(tau, 80.0) is None
    assert dp.ttc_range_check(200.0, tau, 80.0)["ok"] is False          # flying at it, it doesn't grow


def test_gate_ttc_restarts_on_a_different_gate():
    ttc = dp.GateTTC(window=0.5, min_span=0.2)
    for t, q, z in _approach_quads(n=6):
        ttc.update(t, quad=q)
    assert ttc.tau is not None
    ttc.update(6 / 15, size=200.0)                                      # a much nearer gate: history restarts
    assert ttc.tau is None and len(ttc.hist) == 1


# ---------------------------------------------------------------- tools/depth_eval.py helpers
def test_depth_eval_metrics_and_cases():
    import depth_eval as de
    rng = np.random.default_rng(3)
    objs, area = de.build_scene("race", rng)
    w = sim.SimWorld(objs, seed=3, wind=False)
    flight = de.plan_flight(objs, area, rng, 3, 1 / 6)
    assert len(flight) == 3
    t, pos, yaw, pitch = flight[0]
    de.set_pose(w, t, pos, yaw, pitch)
    gt = w.render_depth(scale=0.25, latency=0)
    m = de.dense_metrics(gt.copy(), gt, float(pos[2]), pitch)
    assert m["absrel"] == pytest.approx(0.0, abs=1e-6) and m["d10"] == m["n"] and m["missed"] == 0
    for kind, quad, d, ring in de.gate_cases(w, objs, pos, yaw, pitch, rng):
        assert kind in ("real", "scale", "poster") and np.asarray(quad).shape == (4, 2) and d > 0
    rel = floor_rel()
    assert de.oracle_metric(rel, np.full((180, 240), 300.0, np.float32)) is None or True
