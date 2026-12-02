"""AI Grand Prix courses in the simulator course library: Elodin practice-sim gates (1.5 m opening, 2.7 m frame,
standing), their EASY_COURSE, a chicane, seeded procedural courses, and the gate PROFILE each course declares."""
import math
import os
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import run_simulations as rs  # noqa: E402
from tello_core import config, courselib  # noqa: E402
from tello_core.controllers import GateBrain, ManualBrain  # noqa: E402
from tello_core.detection import apply_gate_profile  # noqa: E402

AIGP = ("aigp chicane", "aigp procedural")


def _gates(name, seed=1):
    objs, fmt, brief = courselib.build(name, np.random.default_rng(seed))
    return [o for o in objs if o.kind == "gate"], fmt, brief


def _centre(g):
    return np.array([g.pos[0], g.pos[1], g.pos[2] + g.bar + g.opening / 2])


def _heading(a, b):
    return math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))


def _off(a, b):
    return abs((a - b + 180) % 360 - 180)


def _assert_aigp_gate(g):
    assert g.kind == "gate" and g.opening == 150 and g.bar == 60
    assert g.opening + 2 * g.bar == 270                        # outer frame 2.7 m
    assert not getattr(g, "hanging", False)                    # standing on legs, not hanging from a ceiling
    assert g.color == config.AR_GATE_COLOR


def test_aigp_chicane_is_flyable():
    gates, fmt, _ = _gates("aigp chicane")
    assert len(gates) == 5 and fmt == (0, 5)
    assert [g.pos[1] for g in gates] == [0, 350, -350, 350, 0]
    prev = (0.0, 0.0)
    for i, g in enumerate(gates):
        _assert_aigp_gate(g)
        assert 150 <= _centre(g)[2] <= 200
        # every opening is met and left well inside 45 deg of its axis (never edge-on)
        assert _off(_heading(prev, g.pos), g.yaw) < 45
        if i + 1 < len(gates):
            assert _off(_heading(g.pos, gates[i + 1].pos), g.yaw) < 45
        prev = g.pos


def test_aigp_procedural_courses():
    seen = set()
    for seed in range(5):
        gates, fmt, brief = _gates("aigp procedural", seed)
        assert 6 <= len(gates) <= 8 and fmt == (0, len(gates)) and brief is None
        xy = [np.array(g.pos[:2], float) for g in gates]
        route = [np.zeros(2)] + xy
        for g in gates:
            _assert_aigp_gate(g)
            assert 150 <= _centre(g)[2] <= 220
        for i in range(len(xy)):
            for j in range(i):
                assert np.linalg.norm(xy[i] - xy[j]) >= 600, (seed, i, j)       # gates >= 6 m apart
        heads = [_heading(a, b) for a, b in zip(route, route[1:])]
        for k, (a, b) in enumerate(zip(route, route[1:])):
            assert 800 - 1e-6 <= np.linalg.norm(b - a) <= 1200 + 1e-6, (seed, k)  # legs 8-12 m
            if k:
                assert _off(heads[k], heads[k - 1]) <= 45 + 1e-6, (seed, k)      # turns up to +-45 deg
        for g, h_in, h_out in zip(gates, heads, heads[1:] + heads[-1:]):
            assert _off(g.yaw, h_in) <= 22.5 + 1e-6 and _off(g.yaw, h_out) <= 22.5 + 1e-6   # direction of travel
        again, _, _ = _gates("aigp procedural", seed)
        assert [g.pos for g in again] == [g.pos for g in gates]                # seeded: same seed, same course
        seen.add(tuple(round(v) for g in gates for v in g.pos))
    assert len(seen) == 5


def test_courses_declare_their_gate_profile():
    for name in AIGP:
        assert courselib.profile_for(name) == "aigp"
    assert courselib.profile_for("oval") == "small"
    assert set(courselib.PROFILE) <= set(courselib.LIBRARY)
    assert set(courselib.NAMES) == set(courselib.LIBRARY) and len(courselib.NAMES) == 3   # the three courses


def test_course_built_under_its_own_profile():
    """A small-gate layout built while the AI-GP profile is on still gets 60 / 80 cm gates, and the profile in use is
    left exactly as it was."""
    try:
        apply_gate_profile("aigp")
        gates, _, _ = _gates("oval")
        op, outer = config.SMALL_GATE_CM                     # YOUR gates' size (the 'small' profile)
        assert all(g.opening == op and abs(g.opening + 2 * g.bar - outer) < 1e-6 for g in gates)
        assert config.GATE_PROFILE == "aigp" and config.GATE_OPENING_CM == 150 and config.GATE_OUTER_CM == 270
    finally:
        apply_gate_profile("small")


def test_switching_course_switches_the_gate_profile():
    try:
        ep = rs.Episode([], {"MANUAL": ManualBrain(), "GATE-RUN": GateBrain()}, "MANUAL", 1, gates=True)
        ep.run(0.3)
        ep.core.handle("simcourse:aigp chicane", ep.world.t)
        assert ep.world.course_name == "aigp chicane" and ep.world.gate_profile == "aigp"
        assert config.GATE_PROFILE == "aigp" and config.GATE_OPENING_CM == 150 and config.GATE_OUTER_CM == 270
        assert ep.core._race_format() == (0, 5)
        ep.core.handle("simcourse:oval", ep.world.t)
        assert config.GATE_PROFILE == "small" and config.GATE_OPENING_CM == config.SMALL_GATE_CM[0]
    finally:
        apply_gate_profile("small")


def test_start_with_an_aigp_sim_course():
    from tello_core.drone import make_drone
    saved = config.SIM_COURSE
    try:
        config.SIM_COURSE = "aigp chicane"
        d = make_drone(SimpleNamespace(sim=True, seed=1, webcam_cam=None), log=lambda m: None)
        assert d.world.course_name == "aigp chicane" and len([o for o in d.world.objects if o.kind == "gate"]) == 5
        assert config.GATE_PROFILE == "aigp" and config.GATE_OPENING_CM == 150
    finally:
        config.SIM_COURSE = saved
        apply_gate_profile("small")


def test_aigp_chicane_headless_race():
    """The AI-GP chicane flown end to end with the 'aigp' gate profile (1.5 m openings, 2.7 m frames)."""
    try:
        apply_gate_profile("aigp")
        ok, out, _ = rs.sc_lib(1, "aigp chicane", max_s=240)
        assert ok, out
    finally:
        apply_gate_profile("small")
