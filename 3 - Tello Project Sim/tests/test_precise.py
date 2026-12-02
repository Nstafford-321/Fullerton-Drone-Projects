"""PRECISE racer (precise.py, 11-17): SDK moves (turn + go) through the gate centre; a refused move is never a pass;
virtual laps counted like the AR course; moves capped; the gate colour check; the SDK command details."""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import run_simulations as rs  # noqa: E402
from tello_core import config  # noqa: E402
from tello_core.drone import _go_axes, _sdk_timeout  # noqa: E402
from tello_core.precise import _is_gate_colour  # noqa: E402
from tello_core.types import Detection  # noqa: E402


def test_sdk_go_axes_and_timeouts():
    assert _go_axes(100, 50, -30) == (100, -50, -30)          # +y is the Tello's LEFT
    assert _go_axes(100, 8, 5) == (100, -8, 5)                # small corrections ride along (SDK: one axis >= 20)
    assert _go_axes(10, 5, 15) == (None, None, None)          # the whole move under 20 cm: nothing to fly
    assert _go_axes(900, 0, 0)[0] == 500
    assert abs(_sdk_timeout("go 200 0 0 50") - 10.0) < 0.01 and _sdk_timeout("cw 90") < 7


def test_virtual_course_flown_by_sdk_moves_through_the_centre(monkeypatch):
    monkeypatch.setattr(config, "RACE_PRECISE", True)
    monkeypatch.setattr(config, "AR_ROOM_CM", (500, 400))
    from tello_core import arcourse
    arcourse._K.clear()
    ok, out, ep = rs.sc_ar(1, "oval", laps=2, max_s=300)
    assert ok, out
    assert len(out["laps"]) == 2 and out["misses"] == 0
    offs = [m for _, m in ep.events if m.startswith("[AR] gate")]
    for m in offs:                                           # "[AR] gate 2 (+4, -2 cm off centre)"
        lat = float(m.split("(")[1].split(",")[0])
        assert abs(lat) < 20, m


def test_a_refused_move_is_never_a_pass(monkeypatch):
    monkeypatch.setattr(config, "RACE_PRECISE", True)
    monkeypatch.setattr(config, "AR_ROOM_CM", (500, 400))
    from tello_core import arcourse, sim
    arcourse._K.clear()
    real_go = sim.SimWorld.go_rel

    def refuse_fast_moves(self, fwd, right, up, speed):      # every COMMIT (faster than the approach) is refused
        if speed > config.PRECISE_APPROACH_SPEED:
            self.sdk_fail = getattr(self, "sdk_fail", 0) + 1
            return False
        return real_go(self, fwd, right, up, speed)
    monkeypatch.setattr(sim.SimWorld, "go_rel", refuse_fast_moves)
    monkeypatch.setattr(config, "PRECISE_COMMIT_SPEEDS", [55, 65, 80, 95])
    ok, out, ep = rs.sc_ar(1, "oval", laps=1, max_s=60)
    assert ep.core.brain.passes == 0                         # nothing flown -> nothing counted
    assert any("not completed" in m for _, m in ep.events)


def test_gate_colour_check_tells_noodles_from_a_screen():
    img = np.full((720, 960, 3), 200, np.uint8)
    cv2.rectangle(img, (380, 280), (580, 480), (170, 60, 230), 40)     # pink noodle frame
    cv2.rectangle(img, (100, 100), (300, 250), (40, 40, 40), 30)       # black screen bezel
    q1 = np.array([[400, 300], [560, 300], [560, 460], [400, 460]], float)
    q2 = np.array([[115, 115], [285, 115], [285, 235], [115, 235]], float)
    gate = Detection("gate", 0.9, (400, 300, 560, 460), keypoints=q1)
    screen = Detection("gate", 0.9, (115, 115, 285, 235), keypoints=q2)
    assert _is_gate_colour(img, gate) and not _is_gate_colour(img, screen)
