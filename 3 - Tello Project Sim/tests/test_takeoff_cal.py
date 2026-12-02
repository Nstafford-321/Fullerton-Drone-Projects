"""TAKE-OFF CALIBRATION: right after take-off the station holds still TAKEOFF_CAL_S and locks in the home pose - heading
from the mean of the yaw readings (not one noisy sample), the velocity telemetry's bias while still, the floor offset.
Sticks skip it; the race starts after it."""
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import run_simulations as rs  # noqa: E402
from tello_core import config  # noqa: E402
from tello_core.controllers import GateBrain, ManualBrain  # noqa: E402
from tello_core.odometry import Odometry  # noqa: E402


def _st(yaw, vgx=0, vgy=0, tof=100, h=90):
    return SimpleNamespace(yaw=yaw, vgx=vgx, vgy=vgy, tof=tof, height=h, busy="", is_flying=True)


def test_heading_bias_and_floor_from_the_hover():
    o = Odometry()
    o.reset(40.0)                                   # the single sample at take-off: 3 deg off
    o.start_cal(0.0)
    t, done, k = 0.0, False, 0
    while not done and k < 100:
        t += config.TAKEOFF_CAL_S / 29
        done = o.cal_sample(_st(37 + (k % 3 - 1), vgx=1, tof=100, h=90), t)
        k += 1
    assert done and not o.calibrating and k >= 25
    assert abs(o.yaw0 - config.YAW_SIGN * 37.0) < 0.6
    assert o.vel_bias == (1.0, 0.0) and o.floor_off == 10.0
    assert (o.x, o.y) == (0.0, 0.0)


def test_drifting_hover_is_not_a_bias():
    o = Odometry()
    o.reset(0.0)
    o.start_cal(0.0)
    for k in range(20):
        o.cal_sample(_st(0, vgx=4), config.TAKEOFF_CAL_S * (k + 1) / 20)
    assert o.vel_bias == (0.0, 0.0)


def test_station_holds_still_then_locks_home():
    saved = config.TAKEOFF_CAL_SIM
    config.TAKEOFF_CAL_SIM = True                   # (real-Tello feature; the simulator runs it only when asked)
    try:
        ep = rs.Episode([], {"MANUAL": ManualBrain(), "GATE-RUN": GateBrain()}, "MANUAL", 1, gates=True)
        ep.op.cmd("takeoff", 0.5)
        ep.run(6.0, stop=lambda e: any("[cal] home locked" in m for _, m in e.events))
        msgs = [m for _, m in ep.events]
        assert any("[cal] home locked" in m for m in msgs), msgs[-10:]
        assert not ep.core.odom.calibrating and ep.core.odom.cal_result["samples"] > 5
        ep.close()
    finally:
        config.TAKEOFF_CAL_SIM = saved
