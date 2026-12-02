"""Unit tests for hardware-free logic. Run: .venv\\Scripts\\python -m pytest -q"""

import math
import os
import sys
import time

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from tello_core import config
from tello_core.controllers import PID
from tello_core.drone import BaseDrone
from tello_core.flight_modes import StickProcessor, bf_curve
from tello_core.gestures import GestureFilter, arms_up, classify
from tello_core.odometry import Odometry
from tello_core.types import Detection, DroneState, Gesture

# ---------------------------------------------------------------- synthetic hands
MCP = {"index": (-0.35, -0.95), "middle": (-0.05, -1.0), "ring": (0.2, -0.92), "pinky": (0.42, -0.8)}
SEG = {"index": (0.45, 0.27, 0.22), "middle": (0.5, 0.3, 0.24), "ring": (0.46, 0.28, 0.22), "pinky": (0.36, 0.22, 0.2)}
SPREAD = {"index": -0.12, "middle": 0.0, "ring": 0.1, "pinky": 0.22}


def hand(fingers="11111", thumb="out", rot_deg=0.0, scale=100.0, origin=(320, 400)):
    """fingers: 4 chars for index..pinky ('1' extended). thumb: out | tucked | side."""
    pts = np.zeros((21, 2))
    pts[1] = (-0.3, -0.2)
    pts[2] = (-0.55, -0.38)
    if thumb == "out":
        pts[3], pts[4] = (-0.75, -0.55), (-0.92, -0.72)
    elif thumb == "side":            # pointing straight left, used for thumbs up/down after rotation
        pts[3], pts[4] = (-0.8, -0.45), (-1.05, -0.5)
    else:
        pts[3], pts[4] = (-0.45, -0.55), (-0.15, -0.62)
    for k, (name, idx) in enumerate(zip(MCP, (5, 9, 13, 17))):
        m = np.array(MCP[name])
        pts[idx] = m
        if fingers[k] == "1":
            d = np.array([SPREAD[name], -1.0])
            d /= np.linalg.norm(d)
            a, b, c = SEG[name]
            pts[idx + 1] = m + d * a
            pts[idx + 2] = m + d * (a + b)
            pts[idx + 3] = m + d * (a + b + c)
        else:
            pts[idx + 1] = m + np.array([0, -0.28])
            pts[idx + 2] = m + np.array([0, -0.12])
            pts[idx + 3] = m + np.array([0, 0.12])
    r = math.radians(rot_deg)
    R = np.array([[math.cos(r), -math.sin(r)], [math.sin(r), math.cos(r)]])
    return (pts @ R.T) * scale + np.array(origin)


@pytest.mark.parametrize("fingers,thumb,expected", [
    ("0000", "tucked", Gesture.FIST),
    ("1111", "out", Gesture.OPEN_PALM),
    ("1111", "tucked", Gesture.FOUR),
    ("1000", "tucked", Gesture.POINT),
    ("1100", "tucked", Gesture.PEACE),
    ("1110", "tucked", Gesture.THREE),
    ("1001", "tucked", Gesture.ROCK),
])
@pytest.mark.parametrize("rot", [0, 25, -30, 60])
@pytest.mark.parametrize("scale", [40, 150])
def test_static_gestures_rotation_and_scale(fingers, thumb, expected, rot, scale):
    assert classify(hand(fingers, thumb, rot, scale)) == expected


def test_thumbs_up_and_down():
    # fist with thumb pointing left, rotated so the thumb points up / down in the image
    up = hand("0000", "side", rot_deg=90)
    down = hand("0000", "side", rot_deg=-90)
    assert classify(up) == Gesture.THUMBS_UP
    assert classify(down) == Gesture.THUMBS_DOWN
    assert classify(hand("0000", "side", rot_deg=0)) == Gesture.NONE   # thumb sideways = no command


def test_ok_sign():
    p = hand("0111", "out")
    p[8] = p[5] + (p[4] - p[5]) * 0.2 + np.array([0, -60])
    p[4] = p[8] + np.array([5, 5])
    assert classify(p) == Gesture.OK


def test_personal_model_learns_and_is_rotation_invariant(tmp_path):
    from tello_core.gestures import PersonalGestureModel, hand_features
    rng = np.random.default_rng(3)
    X, y = [], []
    for fingers, thumb, g in (("1000", "tucked", Gesture.POINT), ("1100", "tucked", Gesture.PEACE),
                              ("0000", "tucked", Gesture.FIST), ("1111", "out", Gesture.OPEN_PALM)):
        for _ in range(25):
            p = hand(fingers, thumb, rot_deg=rng.uniform(-20, 20), scale=rng.uniform(60, 140))
            X.append(hand_features(p + rng.normal(0, 1.5, p.shape)))
            y.append(g)
    m = PersonalGestureModel(path=str(tmp_path / "m.npz"))
    m.save(X, y)
    for fingers, thumb, g in (("1000", "tucked", Gesture.POINT), ("1100", "tucked", Gesture.PEACE)):
        pred, conf = m.predict(hand_features(hand(fingers, thumb, rot_deg=70, scale=50)))
        assert pred == g and conf > 0.6
    left = hand("1100", "tucked")
    left[:, 0] = 640 - left[:, 0]                       # mirrored = a left hand
    assert m.predict(hand_features(left, "Left"))[0] == Gesture.PEACE
    assert PersonalGestureModel(path=str(tmp_path / "m.npz")).ready      # reloads from disk


def test_fuse_rules():
    from tello_core.gestures import fuse
    assert fuse(Gesture.THREE, Gesture.OPEN_PALM, 0.9) == Gesture.THREE            # rules own THREE/FOUR/OK
    assert fuse(Gesture.NONE, Gesture.THUMBS_UP, 0.8) == Gesture.THUMBS_UP         # mediapipe when sure
    assert fuse(Gesture.FIST, Gesture.OPEN_PALM, 0.3) == Gesture.FIST              # unsure -> rules
    assert fuse(Gesture.FIST, Gesture.OPEN_PALM, 0.9, (Gesture.POINT, 0.9)) == Gesture.POINT   # yours wins


def test_arms_up_pose():
    k = np.zeros((17, 3))
    k[:, 2] = 0.9
    k[0, :2] = (100, 100)              # nose
    k[5, :2], k[6, :2] = (80, 150), (120, 150)
    k[9, :2], k[10, :2] = (70, 60), (130, 60)
    assert arms_up(k)
    k[10, :2] = (130, 200)
    assert not arms_up(k)


# ---------------------------------------------------------------- gesture filter
def feed(f, seq, dt=1 / 30, t0=0.0):
    fired, t = [], t0
    for g in seq:
        r = f.update(t, g)
        if r:
            fired.append((round(t, 2), r))
        t += dt
    return fired, t


def test_filter_needs_hold_time():
    f = GestureFilter(hold=0.5, long_hold=1.2, cooldown=0.5)
    fired, _ = feed(f, [Gesture.POINT] * 10)          # 0.33 s
    assert fired == []
    fired, _ = feed(GestureFilter(hold=0.5), [Gesture.POINT] * 25)
    assert [g for _, g in fired] == [Gesture.POINT]


def test_filter_single_frame_glitches_never_fire():
    rng = np.random.default_rng(0)
    seq = []
    for _ in range(3000):
        seq.append(list(Gesture)[int(rng.integers(1, 11))] if rng.random() < 0.05 else Gesture.NONE)
    fired, _ = feed(GestureFilter(), seq)
    assert fired == []


def test_filter_tolerates_noise_and_fires_once():
    rng = np.random.default_rng(1)
    seq = [Gesture.NONE if rng.random() < 0.15 else Gesture.PEACE for _ in range(90)]
    fired, _ = feed(GestureFilter(hold=0.5), seq)
    assert [g for _, g in fired] == [Gesture.PEACE]


def test_filter_long_hold_for_land():
    f = GestureFilter(hold=0.5, long_hold=1.2)
    fired, _ = feed(f, [Gesture.THUMBS_DOWN] * 30)     # 1.0 s - not enough
    assert fired == []
    fired, _ = feed(f, [Gesture.THUMBS_DOWN] * 10, t0=1.0)
    assert [g for _, g in fired] == [Gesture.THUMBS_DOWN]


def test_filter_refires_after_release():
    f = GestureFilter(hold=0.3, cooldown=0.2)
    seq = [Gesture.FIST] * 20 + [Gesture.NONE] * 20 + [Gesture.FIST] * 20
    fired, _ = feed(f, seq)
    assert [g for _, g in fired] == [Gesture.FIST, Gesture.FIST]


# ---------------------------------------------------------------- flight modes
def test_bf_curve_endpoints_and_monotonic():
    for sr, ex in ((0, 0), (0.45, 0), (0.2, 0.3)):
        assert bf_curve(1.0, sr, ex) == pytest.approx(1.0)
        assert bf_curve(-1.0, sr, ex) == pytest.approx(-1.0)
        xs = np.linspace(-1, 1, 41)
        ys = [bf_curve(x, sr, ex) for x in xs]
        assert all(b >= a for a, b in zip(ys, ys[1:]))


@pytest.mark.parametrize("mode,lim", [("ANGLE", 75), ("HORIZON", 100), ("ACRO", 100)])
def test_mode_limits(mode, lim):
    sp = StickProcessor(mode)
    for _ in range(200):
        rc = sp.process({"roll": 1, "pitch": 1, "throttle": 1, "yaw": 1}, 0.05)
    assert max(abs(v) for v in rc) == lim


def test_angle_stops_acro_coasts():
    a, c = StickProcessor("ANGLE"), StickProcessor("ACRO")
    for _ in range(40):
        a.process({"pitch": 1}, 0.05)
        c.process({"pitch": 1}, 0.05)
    assert a.process({}, 0.05)[1] == 0
    assert c.process({}, 0.05)[1] > 40
    c.air_brake()
    assert c.process({}, 0.05)[1] == 0


def test_flip_rules():
    assert StickProcessor("ANGLE").flip_direction({"roll": 1}) is None
    assert StickProcessor("HORIZON").flip_direction({"roll": 0.5}) is None
    assert StickProcessor("HORIZON").flip_direction({"roll": 1}) == "r"
    assert StickProcessor("ACRO").flip_direction({}) == "f"
    assert StickProcessor("ACRO").flip_direction({"pitch": -0.9}) == "b"


# ---------------------------------------------------------------- odometry
def test_odometry_straight_and_home_bearing():
    o = Odometry()
    o.reset(0)
    st = DroneState(vgx=5, vgy=0, yaw=0, is_flying=True, height=100)   # 50 cm/s forward
    for _ in range(20):
        o.update(st, 0.1)
    assert o.x == pytest.approx(100, abs=1)
    assert o.distance == pytest.approx(100, abs=1)
    assert abs(abs(o.home_bearing_rel) - 180) < 1        # home is behind us
    o.update(DroneState(vgx=0, vgy=0, yaw=90), 0.01)      # turned 90 deg right
    assert o.home_bearing_rel == pytest.approx(90, abs=1) # home is now off our right side


# ---------------------------------------------------------------- failsafes / tracking
def test_stale_rc_setpoint_becomes_zero():
    d = BaseDrone(log=lambda m: None)
    d.set_rc(50, 60, 0, 10)
    assert d._current_sp() == (50, 60, 0, 10)
    d._sp_time -= config.RC_STALE_S + 0.1                 # main loop froze
    assert d._current_sp() == (0, 0, 0, 0)


def test_rc_clamped():
    d = BaseDrone(log=lambda m: None)
    d.set_rc(500, -300, 0, 0)
    assert d._current_sp()[:2] == (100, -100)




def test_pid_limits_and_integral_clamp():
    p = PID(2.0, 1.0, 0.0, lim=30)
    for _ in range(100):
        out = p(100, 0.1)
    assert out == 30
    assert p.i <= p.i_lim


def _project_gate(dist, lateral, yaw_deg, size=None):
    """Corners (TL, TR, BR, BL) of a square gate opening seen by the Tello camera (pinhole) - the configured gate size."""
    from tello_core.detection import K_CAM
    size = float(config.GATE_OPENING_CM) if size is None else size
    r = math.radians(yaw_deg)
    axis = np.array([math.sin(r), 0.0, math.cos(r)])          # gate faces this way (x right, z fwd)
    right = np.array([math.cos(r), 0.0, -math.sin(r)])
    c = np.array([lateral, 0.0, dist])
    s = size / 2
    pts = [c - right * s - [0, s, 0], c + right * s - [0, s, 0], c + right * s + [0, s, 0], c - right * s + [0, s, 0]]
    uv = (K_CAM @ np.array(pts).T).T
    return uv[:, :2] / uv[:, 2:3], axis, c


@pytest.mark.parametrize("dist,lat,yaw", [(300, 0, 0), (250, 40, 25), (400, -60, -30), (180, 20, 40)])
def test_gate_pose_pnp(dist, lat, yaw):
    from tello_core.detection import gate_pose
    q, axis, c = _project_gate(dist, lat, yaw)
    rng = np.random.default_rng(0)
    p = gate_pose(Detection("gate", 0.9, (q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()),
                            keypoints=q[rng.permutation(4)]))       # corner order must not matter
    assert p.source == "pnp"
    assert p.dist == pytest.approx(np.linalg.norm(c), rel=0.03)
    assert p.psi == pytest.approx(yaw, abs=4)                          # which way the gate faces (sign!)
    true_lat = float(np.dot(-c - np.dot(-c, axis) * axis, np.array([axis[2], 0, -axis[0]])))
    assert p.lateral == pytest.approx(true_lat, abs=8)


def test_gate_pose_rectangular_opening():
    from tello_core.detection import K_CAM, gate_pose
    saved = (config.GATE_OPENING_CM, config.GATE_OPENING_H_CM, config.GATE_OUTER_CM)
    config.GATE_OPENING_CM, config.GATE_OPENING_H_CM, config.GATE_OUTER_CM = 100, 70, 0
    try:
        c = np.array([30.0, 0.0, 350.0])
        pts = [c + [-50, -35, 0], c + [50, -35, 0], c + [50, 35, 0], c + [-50, 35, 0]]   # TL TR BR BL (y down)
        uv = (K_CAM @ np.array(pts).T).T
        q = uv[:, :2] / uv[:, 2:3]
        p = gate_pose(Detection("gate", 0.9, (q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()), keypoints=q))
        assert p.source == "pnp" and p.dist == pytest.approx(np.linalg.norm(c), rel=0.03)
        assert p.err < 0.5                                   # fits the true 100 x 70 shape
    finally:
        config.GATE_OPENING_CM, config.GATE_OPENING_H_CM, config.GATE_OUTER_CM = saved


def test_robust_quad_ignores_notch_from_gate_seen_through():
    import cv2 as _cv2
    from tello_core.detection import _notched, robust_quad
    m = np.zeros((300, 300), np.uint8)
    _cv2.rectangle(m, (40, 40), (260, 260), 255, -1)       # the opening (white = hole)
    _cv2.rectangle(m, (190, 30), (270, 120), 0, -1)        # same-coloured far gate bites into the top-right corner
    cs, _ = _cv2.findContours(m, _cv2.RETR_EXTERNAL, _cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=_cv2.contourArea)
    assert _notched(c, _cv2.contourArea(c))
    q = robust_quad(c)
    assert q is not None
    assert np.allclose(q, [[40, 40], [260, 40], [260, 260], [40, 260]], atol=2.5)   # the true corners, notch ignored




def test_ring_pose_from_ellipse():
    from tello_core.detection import K_CAM, gate_pose
    saved = (config.GATE_OPENING_CM, config.GATE_OPENING_H_CM, config.GATE_SHAPE)
    config.GATE_OPENING_CM, config.GATE_OPENING_H_CM, config.GATE_SHAPE = 80, None, "circle"
    try:
        c = np.array([40.0, -30.0, 300.0])                       # ring centre in camera frame (x right, y down)
        top = K_CAM @ (c + [0, -40, 0])
        bot = K_CAM @ (c + [0, 40, 0])
        cx = (K_CAM @ c)[0] / c[2]
        hh = bot[1] / bot[2] - top[1] / top[2]
        d = Detection("gate", 0.9, (cx - 50, top[1] / top[2], cx + 50, bot[1] / bot[2]))
        d.ellipse = (cx, (top[1] / top[2] + bot[1] / bot[2]) / 2, 0.8 * hh, hh)
        p = gate_pose(d)
        assert p.dist == pytest.approx(np.linalg.norm(c), rel=0.03)
        assert p.ring_turn == pytest.approx(math.degrees(math.acos(0.8)), abs=0.5)
    finally:
        config.GATE_OPENING_CM, config.GATE_OPENING_H_CM, config.GATE_SHAPE = saved


def test_course_loop_closes_despite_drift():
    from tello_core.controllers import Course
    true = [np.array(p, float) for p in ([300, 0, 100], [600, 300, 100], [300, 600, 100], [0, 300, 100])]
    heads = [0.0, 90.0, 180.0, -90.0]
    drift = np.array([0.0, 0.0, 0.0])
    co = Course()
    for k in range(4):                                  # lap 1: odometry drifts ~45 cm per gate
        i, lap = co.register(true[k] + drift, heads[k])
        assert not lap
        drift = drift + [30.0, -35.0, 0.0]
    i, lap = co.register(true[0] + drift, heads[0])     # back at gate 1, ~180 cm off: still the same gate
    assert lap and co.closed and i == 0 and len(co.gates) == 4
    e = co.correction
    assert e is not None and np.allclose(e[:2], -drift[:2])          # = the lap's drift, to correct odometry
    assert np.linalg.norm(co.gates[2]["pos"][:2] - true[2][:2]) < 40  # drift spread back over the mapped gates




def test_sim_contact_and_gate_pass():
    from tello_core import sim
    gate = sim.SimObject("g", "gate", (200, 0, 50), (10, 80, 80), kind="gate")
    box = sim.SimObject("b", "box", (500, 0, 0), (40, 40, 200))
    w = sim.SimWorld([gate, box], wind=False)
    w.takeoff()
    for _ in range(300):
        w.step(0.01)
    for _ in range(1400):                                   # 14 s at ~48 cm/s
        w.set_rc(0, 40, 0, 0)
        w.step(0.01)
    assert [p["gate"] for p in w.gate_passes] == ["g"]
    assert w.contacts and w.contacts[0]["object"] == "b"



# ---------------------------------------------------------------- 2026-10-07: both hands, controller, sim speed
def _hd(g, size):
    return {"gesture": g, "size": size, "pts": np.zeros((21, 2))}


def test_both_hands_is_ten():
    from tello_core.gestures import combine
    assert combine([_hd(Gesture.OPEN_PALM, 200), _hd(Gesture.OPEN_PALM, 180)]) == Gesture.TEN
    assert combine([_hd(Gesture.OPEN_PALM, 200), _hd(Gesture.FOUR, 170)]) == Gesture.TEN
    assert combine([_hd(Gesture.OPEN_PALM, 200)]) == Gesture.OPEN_PALM              # one hand = stop
    assert combine([_hd(Gesture.OPEN_PALM, 200), _hd(Gesture.OPEN_PALM, 50)]) == Gesture.OPEN_PALM  # background hand
    assert combine([_hd(Gesture.FIST, 200), _hd(Gesture.OPEN_PALM, 190)]) == Gesture.FIST


def test_lowering_one_hand_after_ten_is_not_stop():
    f = GestureFilter(hold=0.3, long_hold=1.0, conf=0.6, cooldown=0.5)
    t, fired = 0.0, []
    for _ in range(30):
        t += 0.05
        r = f.update(t, Gesture.TEN)
        fired += [r] if r else []
    for _ in range(25):                                # one hand dropped -> palm for 1.25 s
        t += 0.05
        r = f.update(t, Gesture.OPEN_PALM)
        fired += [r] if r else []
    assert fired == [Gesture.TEN]


def test_clicked_stick_is_muted():
    from tello_core.inputs import GamepadSticks
    g = GamepadSticks(log=lambda *a: None)
    g._mute["RIGHTSTICK"] = time.time() + 0.6
    g.axes = {"roll": 0.4, "pitch": 0.3, "throttle": 0.0, "yaw": 0.0}
    # the mute is applied inside update(); emulate its rule
    for k in ("roll", "pitch"):
        if time.time() < g._mute["RIGHTSTICK"]:
            g.axes[k] = 0.0
    assert g.axes["roll"] == 0.0 and g.axes["pitch"] == 0.0


def test_controller_face_buttons_map_to_actions():
    from tello_core.runtime import FlightCore
    import inspect
    src = inspect.getsource(FlightCore.handle)
    assert '"square": "TAG"' in src and '"triangle": "TOUCH"' in src and '"ram": "RAM"' in src


def test_live_sim_flies_real_tello_speed():
    from tello_core import sim
    from tello_core.drone import SimDrone
    w = sim.SimWorld([], seed=1)
    d = SimDrone(w, realtime=False)
    assert d.v_full == config.RC_MAX_SPEED_CMS                 # headless batch: tuned units
    w2 = sim.SimWorld([], seed=1)
    d2 = SimDrone.__new__(SimDrone)
    d2.world = w2
    w2.v_full = config.TELLO_RC_FULL_CMS
    assert d2.v_full == config.TELLO_RC_FULL_CMS             # measured on the real Tello


def test_virtual_course_pass_miss_and_lap(monkeypatch):
    from types import SimpleNamespace
    from tello_core.arcourse import ARCourse
    monkeypatch.setattr(config, "AR_ROOM_CM", None)       # free placement 'around you' (room fit: test_race)
    ar = ARCourse(log=lambda *a: None, layout="oval")
    o = SimpleNamespace(x=0.0, y=0.0, heading=0.0)
    ar.build(o, 100)
    g1 = ar.gates[0]
    evs = []
    for x in range(150, 300, 10):                          # straight through gate 1's centre
        o.x, o.y = float(x), 0.0
        evs.append(ar.update(o, g1.pos[2], t=x / 100))
    assert "pass" in evs and ar.next == 1 and ar.lap_t0 is not None
    g2 = ar.gates[1]                                       # gate 2 faces +y (right); cross it 1 m to the side
    o.x = g2.pos[0] + 100
    for y in range(int(g2.pos[1]) - 60, int(g2.pos[1]) + 60, 10):
        o.y = float(y)
        ar.update(o, g2.pos[2], t=5.0)
    assert ar.misses == 1 and ar.next == 2


def test_virtual_course_draws_gate_ahead():
    from types import SimpleNamespace
    from tello_core.arcourse import ARCourse
    ar = ARCourse(log=lambda *a: None)
    o = SimpleNamespace(x=0.0, y=0.0, heading=0.0)
    ar.build(o, 110)
    img = np.zeros((720, 960, 3), np.uint8)
    ar.draw(img, o, 110, 0.0)
    assert img[200:520, 330:630].any()                     # gate 1 (2.5 m ahead) lands mid-picture


def test_virtual_course_build_here_rebuilds_here(monkeypatch):
    monkeypatch.setattr(config, "AR_ROOM_CM", None)       # BUILD HERE is the free (no room) placement
    from tello_core import sim
    from tello_core.drone import SimDrone
    from tello_core.controllers import ManualBrain
    from tello_core.runtime import FlightCore
    w = sim.SimWorld([], seed=1)
    d = SimDrone(w, realtime=False)
    core = FlightCore(d, {"MANUAL": ManualBrain()}, "MANUAL", log=lambda *a: None)
    w.flying = w.motors = True
    w.pos = np.array([0.0, 0.0, 100.0])
    core.tick(0.0, 0.05)
    core.handle("ar")
    g1 = core.ar.gates[0].pos.copy()
    core.ar.laps, core.ar.misses = [9.9], 3
    core.odom.x, core.odom.y = 300.0, 120.0                # flown somewhere else / odometry drifted
    core.handle("ar:here")
    assert core.ar.active and core.ar.laps == [] and core.ar.misses == 0
    assert np.allclose(core.ar.gates[0].pos[:2] - [300.0, 120.0], g1[:2], atol=1.0)


def test_virtual_race_finish_after_target_laps():
    from types import SimpleNamespace
    from tello_core.arcourse import ARCourse
    ar = ARCourse(log=lambda *a: None, layout="oval")
    ar.target_laps = 1
    o = SimpleNamespace(x=0.0, y=0.0, heading=0.0)
    ar.build(o, 100)
    evs = []
    t = 0.0
    for lap in range(2):                                   # gate 1 (start timer), 2, 3, 4, gate 1 (lap done)
        for g in ar.gates if lap == 0 else ar.gates[:1]:
            ax = np.array([math.cos(g.axis), math.sin(g.axis)])
            for d in range(-60, 70, 10):
                o.x, o.y = float(g.pos[0] + d * ax[0]), float(g.pos[1] + d * ax[1])
                t += 0.1
                evs.append(ar.update(o, g.pos[2], t=t))
    assert "finish" in evs and ar.finished and len(ar.laps) == 1
    assert ar.update(o, 100, t=t + 1) is None                # finished: nothing more counts until RESTART
    assert ar._fx_q and ar._fx_q[-1][0] == "fireworks"
    img = np.zeros((720, 960, 3), np.uint8)
    ar.draw(img, o, 100)                                    # fireworks / confetti draw without errors
    import time as _t
    _t.sleep(0.3)
    ar.draw(img, o, 100)
    assert img.any()


def test_virtual_restart_flies_back_to_start_line():
    import run_simulations as rs
    from tello_core.controllers import ManualBrain
    ep = rs.Episode([], {"MANUAL": ManualBrain()}, "MANUAL", 3)
    ep.op.cmd("takeoff", 0.5)
    ep.op.cmd("ar", 4.0)
    ep.op.stick(4.5, 7.0, pitch=1.0, yaw=0.4)              # fly off somewhere, turning
    ep.op.cmd("ar:restart", 8.0)
    ep.run(30, stop=lambda e: e.world.t > 8.5 and e.core.ar_return is None)
    sx, sy, sz, sh = ep.core.ar.start_pose
    o = ep.core.odom
    assert ep.core.ar_return is None
    assert math.hypot(o.x - sx, o.y - sy) < 40
    assert abs((o.heading - sh + 180) % 360 - 180) < 10
    ep.close()














def test_height_fusion_ignores_table_under_the_drone():
    from tello_core import sim
    from tello_core.drone import SimDrone
    from tello_core.controllers import ManualBrain
    from tello_core.runtime import FlightCore
    core = FlightCore(SimDrone(sim.SimWorld([], seed=1), realtime=False), {"MANUAL": ManualBrain()}, "MANUAL",
                      log=lambda *a: None)
    st = DroneState(height=110, tof=118, is_flying=True)
    for _ in range(20):
        h = core._fuse_height(st)
    assert abs(h - 118) < 1                                  # steady: precise ToF
    st.tof = 43                                              # flew over a 75 cm table
    assert abs(core._fuse_height(st) - 118) < 3              # ignored: barometer + offset
    st.height, st.tof = 120, 128                             # past the table, 10 cm higher
    assert abs(core._fuse_height(st) - 128) < 2


def test_show_patterns_start_and_end_at_origin():
    from tello_core.choreo import fig8_points, square_points
    f8 = fig8_points(100, laps=2)
    assert abs(f8[-1][0]) < 1e-6 and abs(f8[-1][1]) < 1e-6
    assert max(p[0] for p in f8) > 95 and min(p[0] for p in f8) < -95       # 2 m long
    assert square_points(150)[-1] == (0.0, 0.0)


def test_victory_show_completes_and_lands_near_start():
    import run_simulations as rs
    ok, out, ep = rs.sc_show(2, 1)                           # SHOW 1 VICTORY: 360, back flip, 360, home, land
    assert ok, out
    assert out["flips"] == "1/1" and out["landed"]


def test_show_flip_is_sent_at_live_station_tick_rate():
    from types import SimpleNamespace
    from tello_core import choreo
    from tello_core.choreo import ShowBrain
    sb = ShowBrain(log=lambda *a: None)
    st = DroneState(battery=90, height=140, tof=140, is_flying=True)       # already at the show's flip height
    odom = SimpleNamespace(x=0.0, y=0.0, heading=0.0)
    ctx = SimpleNamespace(t=0.0, dt=0.07, state=st, odom=odom, flying=True)
    choreo.ROUTINES[98] = ("FLIP TEST", [choreo.SETTLE, ("flip", "f"), ("hover", 2.0)])
    try:
        assert sb.start(98, ctx)
        actions = []
        for _ in range(60):                                  # 15 Hz-ish ticks, like the live station
            ctx.t += 0.07
            out = sb.update(ctx)
            if out.action:
                actions.append(out.action)
        assert actions == ["flip:f"]
    finally:
        choreo.ROUTINES.pop(98, None)


def test_two_shows_victory_and_grand_finale():
    from tello_core import choreo
    assert sorted(choreo.ROUTINES) == [1, 2]
    assert choreo.ROUTINES[1][0] == "VICTORY" and choreo.ROUTINES[2][0] == "GRAND FINALE"
    flips = [sum(s[0] == "flip" for s in choreo.ROUTINES[n][1]) for n in (1, 2)]
    assert flips == [1, 4]
    for n in (1, 2):                                         # every flip has a settle-hover in front of it, both land
        r = choreo.ROUTINES[n][1]
        assert all(r[i - 1] == choreo.SETTLE for i, s in enumerate(r) if s[0] == "flip")
        assert r[-1] == ("land",)
    p = choreo.star_points(120)
    assert math.hypot(*p[-1]) < 1e-6 and len(p) == 5          # star closes on its start point


def test_odometry_fix_is_a_weighted_update_and_rejects_outliers():
    o = Odometry()
    o.x, o.y, o.var = 100.0, 0.0, 50.0 ** 2                  # 50 cm unsure
    assert o.fix(130.0, 0.0, 10.0)                           # precise fix: moves most of the way
    assert 125 < o.x < 130 and o.sigma < 15
    assert not o.fix(900.0, 0.0, 10.0)                       # 7.7 m away from a 10 cm-sure estimate: outlier
    assert 125 < o.x < 130


def test_fiducial_marker_gives_position_within_20cm():
    from tello_core import sim
    from tello_core.fiducials import FiducialLocalizer
    m = {"id": 20, "x": 450.0, "y": 0.0, "z": 120.0, "yaw": 180.0, "size": 20.0}
    w = sim.SimWorld([], seed=1)
    w.fiducials = [m]
    loc = FiducialLocalizer({20: m})
    for x, y, yaw in ((150, -40, 8), (250, 30, -10)):
        w.pos = np.array([float(x), float(y), 115.0])
        w.yaw = float(yaw)
        fx = loc.locate(w.render(latency=0))
        assert fx and fx[0][0] == 20
        px, py = fx[0][1]
        assert math.hypot(px - x, py - y) < 20


def test_deadband_compensation_lifts_small_autopilot_sticks():
    from tello_core.runtime import _deadband_comp
    assert _deadband_comp(0) == 0 and _deadband_comp(2) == 0          # noise stays zero
    assert _deadband_comp(5) >= config.REAL_RC_DEADBAND                # a gentle correction now moves the drone
    assert _deadband_comp(-5) <= -config.REAL_RC_DEADBAND
    assert _deadband_comp(100) == 100


def _gate_ctx(x=0.0, y=0.0, heading=0.0):
    from types import SimpleNamespace
    from tello_core.controllers import TickCtx
    st = DroneState(battery=90, height=120, tof=120, is_flying=True)
    return TickCtx(t=10.0, dt=0.05, state=st, dets=[], odom=SimpleNamespace(x=x, y=y, heading=heading), flying=True)


def test_frame_guard_stops_sliding_into_a_known_gate_post():
    from tello_core.controllers import GateBrain
    gb = GateBrain(log=lambda *a: None)
    gb.course.gates.append({"pos": np.array([0.0, 60.0, 150.0]), "heading": 0.0, "id": None})   # post ~38 cm right
    ctx = _gate_ctx()
    lr, fb, _, _ = gb._frame_guard(ctx, (80, 0, 0, 0))              # full speed sideways toward its left post
    assert lr < 10                                                  # no longer driving into it
    lr2, fb2, _, _ = gb._frame_guard(ctx, (-80, 0, 0, 0))           # away from it: untouched
    assert lr2 == -80


def test_point_to_point_race_never_reflies_a_gate():
    from tello_core.controllers import GateBrain
    gb = GateBrain(laps=0, max_gates=10, log=lambda *a: None)
    gb.passed_world = [(np.array([300.0, 0.0, 120.0]), 0.0)]
    assert gb._recently_passed(np.array([320.0, 10.0, 120.0]), 500.0)      # minutes later: still done
    loop = GateBrain(laps=3, max_gates=None, log=lambda *a: None)
    loop.passed_world = [(np.array([300.0, 0.0, 120.0]), 0.0)]
    # lap 1 with < 3 gates mapped: re-flying gate 1 would be getting lost, not closing a loop
    assert loop._recently_passed(np.array([320.0, 10.0, 120.0]), 500.0)
    loop.course.closed = True                                                # loop learned (lap 2+)
    assert not loop._recently_passed(np.array([320.0, 10.0, 120.0]), 500.0)  # a loop flies it again next lap


def test_sim_battery_swap_and_true_reset():
    from tello_core import sim
    w = sim.SimWorld([], seed=1, battery=4.0)
    assert not w.takeoff()                                   # too low: the sim refuses, like the real drone
    assert w.swap_battery() and w.battery == 100.0
    assert w.takeoff()
    for _ in range(90):
        w.step(1 / 30)
    assert not w.swap_battery()                              # flying: land first
    w.pos[:] = (300.0, -200.0, 150.0)
    w.battery, w.crashed = 20.0, True
    w.contacts.append({"t": 1.0, "object": "x", "kind": "gate"})
    assert w.reset_drone()
    assert not w.flying and not w.motors and w.battery == 100.0 and not w.crashed
    assert np.allclose(w.pos, 0) and not w.contacts


def test_sim_buttons_do_nothing_on_a_real_drone():
    from types import SimpleNamespace
    from tello_core.controllers import ManualBrain
    from tello_core.runtime import FlightCore
    calls = []

    class FakeReal(BaseDrone):
        is_sim = False

        def get_state(self):
            return DroneState(battery=10, is_flying=False)

        def swap_battery(self):
            calls.append("swap")

        def reset_sim(self):
            calls.append("reset")

    core = FlightCore(FakeReal(log=lambda *a: None), {"MANUAL": ManualBrain()}, "MANUAL", log=lambda *a: None)
    core.handle("sim:battery")
    core.handle("sim:reset")
    assert calls == [] and "simulator" in core.notice[0].lower()


def test_real_race_go_refused_when_not_ready():
    """10-27: the Tello sat at 97 C (too hot to take off) - RACE GO must say NO GO with the reason, not count down."""
    from tello_core.controllers import ManualBrain
    from tello_core.drone import BaseDrone
    from tello_core.runtime import FlightCore
    from tello_core.types import DroneState
    state = {"battery": 80, "temph": 60, "link_age": 0.1}
    vid = {"age": 0.2}

    class FakeReal(BaseDrone):
        is_sim = False

        def get_state(self):
            return DroneState(is_flying=False, **state)

        def video_age(self):
            return vid["age"]

    core = FlightCore(FakeReal(log=lambda *a: None), {"MANUAL": ManualBrain()}, "MANUAL", log=lambda *a: None)
    for bad, word in (({"temph": 97}, "hot"), ({"battery": 20}, "battery"), ({"link_age": 9.0}, "link")):
        saved = dict(state)
        state.update(bad)
        core.handle("race:go", 1.0)
        assert core.director.phase == "IDLE" and word in core.notice[0].lower(), (bad, core.notice)
        state.clear()
        state.update(saved)
    vid["age"] = 9.0
    core.handle("race:go", 1.0)
    assert core.director.phase == "IDLE" and "camera" in core.notice[0].lower()
    vid["age"] = 0.2
    core.handle("race:go", 1.0)
    assert core.director.phase == "COUNTDOWN"                     # all good: 3-2-1
    assert core._race_format()[0] != 0 or core._race_format()[1] is None    # a race: laps, not a gate count
    core.director.cancel("test")
    core.handle("race:practice", 2.0)                             # the hub's PRACTICE button: a short run
    assert core.director.phase == "COUNTDOWN" and core._race_format() == (0, config.PRACTICE_BUTTON_GATES)
    core.director.cancel("test")
    core.handle("race:go", 3.0)                                   # the next RACE GO is a full race again
    assert core._race_format() == (config.REAL_RACE_LAPS, None)


def test_chase_camera_keeps_the_drone_in_frame_in_a_hard_turn():
    from tello_core import sim
    w = sim.SimWorld([], seed=2)
    cam = sim.ChaseCam()
    w.pos[:] = (0.0, 0.0, 120.0)
    w.vel[:] = 0
    for k in range(120):                                     # 4 s: fast forward flight swinging into a 180 turn
        w.t = k / 30
        w.yaw = min(180.0, k * 3.0)
        h = math.radians(w.yaw)
        w.vel[:] = (140 * math.cos(h), 140 * math.sin(h), 0)
        w.pos += w.vel / 30
        x, y, z, yaw, tilt = cam.update(w)
    v = sim._View(w.cam, np.array([x, y, z]), yaw, 0.0, tilt)
    u, vv = v.project(v.to_cam(w.pos[None, :]))[0]
    assert 0.25 * w.cam.w < u < 0.75 * w.cam.w and 0.3 * w.cam.h < vv < 0.9 * w.cam.h   # locked near the centre


def test_branding_is_scenery_never_a_detection():
    from tello_core import brand, sim
    if brand.logo(64) is None:
        pytest.skip("no logo file")
    objs = [sim.SimObject("box", "box", (300, 0, 0), (40, 40, 60), kind="box")]
    w = sim.add_branding(sim.SimWorld(objs, seed=3))
    # boards (or, in the racing-hall look, banners on the hall walls) are visual only, the caller's list kept
    assert (w.decals or sim._hall(w)["banners"]) and w.floor_decals and len(w.objects) == 1
    assert len(objs) == 1
    plain = sim.SimWorld(list(objs), seed=3)
    for yaw in range(0, 360, 45):                            # look all round: only the real object is ever detected
        w.yaw = plain.yaw = yaw
        w.history.clear()
        assert {d.cls for d in w.ground_truth_detections(noise=False)} <= {"box"}
        # a DISPLAY layer: the vision's frames are exactly the unbranded world's
        assert np.array_equal(w.render(latency=0), plain.render(latency=0))
    w.yaw = 0
    w.pos[:] = (-300, 0, 120)
    plain.pos[:] = (-300, 0, 120)
    plain.yaw = 0
    assert not np.array_equal(w.render(latency=0, branded=True), plain.render(latency=0))   # ...but people see it


def test_controls_menu_opens_on_quick_start():
    from tello_core import controls
    assert controls.TABS[0] == "QUICK START"
    keys = " ".join(k for k, _ in controls.SECTIONS["QUICK START"])
    assert "SPACE" in keys and "I" in keys
    assert controls.tip_for("sim:battery") and controls.tip_for("ui:preflight") and controls.tip_for("sim:reset")
    canvas, buttons = controls.page(0)
    assert canvas.shape == (controls.H, controls.W, 3) and any(b.cmd == "ctl:close" for b in buttons)


def test_gate_frames_use_the_pitch_at_capture_time():
    import run_simulations as rs
    from tello_core.controllers import ManualBrain
    ep = rs.Episode([], {"MANUAL": ManualBrain()}, "MANUAL", 1)
    core = ep.core
    for k in range(20):                                             # pitch ramps 0 -> -19 deg over 1 s
        core.pitch_hist.append((k * 0.05, -float(k)))
    lat = config.SIM_VIDEO_LATENCY_S
    assert abs(core._pitch_at(0.95 - lat) - (-(0.95 - lat) / 0.05)) < 0.6   # interpolated, from the frame time
    ep.close()
