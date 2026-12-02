"""The real-race failures of 2026-10-22 (logs/horus_skyworks_20261022_135845 / _141123), each pinned down:
- every commit was called "stalled in the gate" 0.75 s in - the real Tello's sticks act ~0.6-0.9 s late;
- the racer read the Tello's raw drifting 'h' (-20 while the ToF said 95) against gate heights placed from the
  FUSED height -> climbed flat out into the top bar of a 55 cm gate mid-commit;
- it lay upside down (roll 179) for 9 s while the racer kept 'exploring';
- a gate seen face-on flipped between two mirror poses (psi -18 / +29) from one frame to the next."""
import math
import os
import sys
import time
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tello_core import config  # noqa: E402
from tello_core.controllers import GateBrain, TickCtx, _cam_h  # noqa: E402
from tello_core.detection import Detection, gate_pose, project_cam  # noqa: E402
from tello_core.drone import RealDrone  # noqa: E402
from tello_core.types import DroneState  # noqa: E402


class _Odom(SimpleNamespace):
    measured = True

    def forward_speed(self):
        return self.speed


def _ctx(t, real, speed=0.0, cam_h=None, height=90, tof=95):
    st = DroneState(height=height, tof=tof, is_flying=True)
    odom = _Odom(x=0.0, y=0.0, heading=0.0, speed=speed, vx=speed, vy=0.0, sigma=10.0)
    return TickCtx(t=t, dt=0.05, state=st, dets=[], odom=odom, flying=True, cam_h=cam_h, real=real)


def _committing(t0):
    gb = GateBrain(log=lambda m: None)
    gb.state, gb.t_state = "COMMIT", t0
    gb.commit_v, gb.commit_lr_axis = (0.0, 75.0), 0.0
    gb.commit_dist, gb.commit_plane, gb.commit_travel = 100.0, 60.0, 0.0
    gb.commit_s = 1.6 * gb.commit_dist / gb.v_commit
    gb.target_world = None
    return gb


def _run_still(gb, real, until):
    """Feed COMMIT ticks with the drone not moving yet (its sticks haven't acted) until `until` s or a RECOVER."""
    t = gb.t_state
    while t < gb.t_state + until and gb.state == "COMMIT":
        t += 0.05
        gb._commit_tick(_ctx(t, real), SimpleNamespace(rc=None, status="", color=None))
    return t - gb.t_state


def test_commit_allows_for_the_real_sticks_lag():
    sim = _committing(10.0)
    assert sim.state == "COMMIT"
    el = _run_still(sim, real=False, until=3.0)
    assert sim.state == "RECOVER" and el < 0.9            # simulator: instant sticks, a stop at 0.75 s is a clip
    real = _committing(10.0)
    _run_still(real, real=True, until=0.45 + config.REAL_STALL_GRACE_S)
    assert real.state == "COMMIT"                         # real Tello: still accelerating - not a stall


def test_real_commit_timeout_short_of_the_gate_is_not_a_pass():
    gb = _committing(10.0)
    config_backup = config.REAL_STALL_CMS
    try:
        config.REAL_STALL_CMS = 0                         # crawling (never 'stalled'), never reaching the plane
        t = gb.t_state
        while gb.state == "COMMIT" and t < gb.t_state + 10:
            t += 0.05
            gb._commit_tick(_ctx(t, True, speed=5.0), SimpleNamespace(rc=None, status="", color=None))
    finally:
        config.REAL_STALL_CMS = config_backup
    assert gb.passes == 0 and gb.state == "RECOVER"       # counting it would be a missed gate = DQ


def test_real_retries_never_drop_below_the_floor_level():
    gb = _committing(10.0)
    gb.speed = config.REAL_MIN_SPEED_LEVEL
    gb._recover(_ctx(11.0, True), SimpleNamespace(rc=None, status="", color=None), "test")
    assert gb.speed == config.REAL_MIN_SPEED_LEVEL


def test_racer_uses_the_fused_height_not_the_drifting_baro():
    assert _cam_h(_ctx(1.0, True, cam_h=95.0, height=-20, tof=95)) == 95.0
    assert _cam_h(_ctx(1.0, False, cam_h=None, height=120, tof=130)) == 120.0     # old path when no fusion


def test_commit_height_correction_is_bounded():
    gb = _committing(10.0)
    gb.target_world = np.array([50.0, 0.0, 95.0])
    gb.commit_heading = 0.0
    _, ud = gb._commit_correction(_ctx(10.5, True, cam_h=None, height=-20, tof=0))  # baro garbage, no ToF
    limit = 2.0 * config.GATE_COMMIT_DZ_MAX_CM / config.RC_MAX_VZ_CMS * 100.0
    assert 0 < ud <= limit + 1e-6                          # was a flat-out climb into the top bar


def test_racer_leads_the_gate_by_the_stick_lag():
    from tello_core.detection import GatePose
    gb = GateBrain(log=lambda m: None)
    ctx = _ctx(5.0, True, speed=100.0)                    # flying straight at it, 100 cm/s
    p = GatePose(np.array([10.0, 0.0, 200.0]), np.array([0.0, 0.0, 1.0]), 1.0, "pnp")
    q = gb._lead_pose(ctx, p, config.REAL_RC_LAG_S)
    assert abs((p.along - q.along) - 100.0 * config.REAL_RC_LAG_S) < 1e-6
    assert abs(q.lateral - p.lateral) < 1e-6              # no sideways motion, no turn -> same line


def test_memory_leg_goes_round_another_gates_frame():
    gb = GateBrain(log=lambda m: None)
    gb.course.gates = [{"pos": np.array([200.0, 0.0, 100.0]), "heading": 0.0}]      # frame across y at x = 200
    ctx = _ctx(1.0, False, cam_h=None, height=100, tof=100)
    ctx.odom.x, ctx.odom.y = 0.0, 10.0
    wp = gb._detour(ctx, np.array([400.0, 10.0, 100.0]))            # straight through it: no
    outer = config.GATE_OUTER_CM or 1.33 * config.GATE_OPENING_CM
    assert wp is not None and wp[1] >= outer / 2 + config.GATE_DETOUR_MARGIN_CM      # beside the frame...
    assert abs(wp[0] - (200.0 - config.GATE_DETOUR_BACK_CM)) < 1e-6                 # ...and back on our side of it
    assert gb._detour(ctx, np.array([150.0, 10.0, 100.0])) is None  # stops short of it
    ctx.odom.y = 300.0
    assert gb._detour(ctx, np.array([400.0, 300.0, 100.0])) is None  # passes far beside it
    ctx.odom.y = 10.0
    high = _ctx(1.0, False, cam_h=None, height=300, tof=300)
    high.odom.x, high.odom.y = 0.0, 10.0
    assert gb._detour(high, np.array([400.0, 10.0, 300.0])) is None  # well over it


def test_commit_punch_is_off_by_default():
    assert config.REAL_COMMIT_MIN_RC == 0                 # (lab evidence in config: punch cost clipped gates)


def _drone():
    d = object.__new__(RealDrone)
    d._flying, d._busy, d.last_error = True, "", None
    d.tello = SimpleNamespace(is_flying=True)
    d.log = lambda m: None
    return d


def test_upside_down_ends_the_flight():
    d = _drone()
    for _ in range(9):
        d._touchdown_check(240, -190, 179, 0)              # ToF reads the ceiling, baro meaningless
        time.sleep(config.TOUCHDOWN_S / 6)
    assert not d._flying and "DOWN" in d.last_error[0]
    d = _drone()
    for _ in range(9):
        d._touchdown_check(120, 90, 25, -20)               # hard banking flight is not a crash
        time.sleep(config.TOUCHDOWN_S / 6)
    assert d._flying


def test_face_on_gate_pose_does_not_flip():
    """A face-on 55 cm gate at 3 m with a px of corner noise: the two PnP mirror branches fit equally well -> the
    pose must not jump between +psi and -psi from frame to frame."""
    rng = np.random.default_rng(3)
    c, h = np.array([0.0, 20.0, 300.0]), 27.5
    pts = np.array([c + [-h, -h, 0], c + [h, -h, 0], c + [h, h, 0], c + [-h, h, 0]])
    uv0 = project_cam(pts)
    psis = []
    for _ in range(100):
        uv = uv0 + rng.normal(0, 1.0, (4, 2))
        x1, y1 = uv.min(0)
        x2, y2 = uv.max(0)
        p = gate_pose(Detection("gate", 1.0, (x1, y1, x2, y2), keypoints=uv), 0.0)
        psis.append(p.psi)
    assert np.percentile(np.abs(psis), 90) < 15
    assert math.isfinite(float(np.mean(psis)))
