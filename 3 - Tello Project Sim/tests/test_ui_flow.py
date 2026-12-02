"""UI flow on the REAL control station, headless (tools/ui_monkey.py): a short random monkey, the course picker ->
new random course flow, no dead ends (classic hub), refusals said on screen, the view remembered between sessions,
per-gate splits on the race card."""
import json
import os
import sys
import time
import types

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

import ui_monkey as um  # noqa: E402
from tello_core import config, hud  # noqa: E402


def _tap(hs, cmd, window="hub", wait=0.3):
    f = hs.find(cmd, window)
    assert f is not None, f"no {cmd} on {window}: {[b.cmd for b in dict(hs.windows())[window].buttons]}"
    hs.tap(*f)
    hs.run(wait)


def test_short_monkey_no_crash_no_stuck_state():
    r = um.run_seed(7, 30, course="oval", start="GATE-RUN", closing=False)
    assert r["crash"] is None, r["crash"][0]
    assert not r["problems"], [(k, d) for k, d, _ in r["problems"]]
    assert r["steps"] == 30


def test_course_picker_new_random_course_then_race_go():
    with um.HeadlessStation(3, course="oval", start="GATE-RUN") as hs:
        before = hs.world.objects
        _tap(hs, "ui:courses")
        assert hs.sess.course_page
        _tap(hs, "simcourse:random")
        assert not hs.sess.course_page                               # picked: the picker closes...
        assert hs.world.objects is not before                        # ...and a new course is up
        assert hs.world.course_name == "aigp procedural"
        _tap(hs, "race:go")
        assert hs.core.director.phase == "COUNTDOWN"
        _tap(hs, "ui:courses", wait=1.0)                             # picker open during the countdown...
        hs.run(config.RACE_COUNTDOWN_S + 1.0)
        assert hs.core.director.phase in ("TAKEOFF", "RACING")
        f = hs.find("kill", "hub")                                   # KILL always works (double tap)
        hs.tap(*f, double=True)
        hs.run(0.2)
        assert not hs.world.motors
    from tello_core.detection import apply_gate_profile
    apply_gate_profile("small")                                      # (the AI-GP course switched the vision's size)


def test_course_arrows_step_from_the_course_shown():
    from tello_core import courselib
    with um.HeadlessStation(2, course="oval", start="GATE-RUN") as hs:
        names = courselib.NAMES + ["playground"]
        i = names.index("oval")
        for k in (1, 2, 3):
            _tap(hs, "simcourse:next", "station", wait=0.05)
            assert hs.core.sim_course_pick == names[(i + k) % len(names)]
        _tap(hs, "simcourse:prev", "station", wait=0.05)
        assert hs.core.sim_course_pick == names[(i + 2) % len(names)]
        assert hs.world.course_name == "oval"                       # (only LOAD loads it)


def test_classic_hub_is_not_a_dead_end_and_refusals_show():
    with um.HeadlessStation(4, course="oval", start="GATE-RUN") as hs:
        hs.sess._ui_event(hs.core, "ui:hudstyle", time.time())
        hs.run(0.1)
        assert config.HUD_STYLE == "classic"
        assert hs.find("ui:courses", "hub") is None
        _tap(hs, "ui:hudstyle")                                      # CLEAN HUB on the classic view
        assert config.HUD_STYLE == "clean" and hs.find("ui:courses", "hub") is not None
        hs.press(ord("f"))                                           # FLIP outside MANUAL: says why on screen
        assert "FLIP" in (hs.core.notice[0] or "") and hs.core.notice[1] > time.time()
        hs.press(ord("r"))                                           # RTH while landed
        assert "RETURN HOME" in hs.core.notice[0]


def test_race_speed_picked_while_landed_is_the_speed_raced():
    with um.HeadlessStation(6, course="oval", start="GATE-RUN") as hs:
        base = config.GATE_SPEED_LEVEL
        _tap(hs, "do:speed-")                                         # (races start at the top level: pick one down)
        assert config.GATE_SPEED_LEVEL == base - 1 and "RACE SPEED" in hs.core.notice[0]
        _tap(hs, "race:go")
        hs.run(20.0, until=lambda h: h.core.director.phase == "RACING", render_every=30)
        assert hs.core.director.phase == "RACING"
        assert hs.core.brain.speed == base - 1                      # (was reset to the config level at GO)
        config.GATE_SPEED_LEVEL = base


def test_view_is_remembered_between_sessions():
    with um.HeadlessStation(5, course="oval", start="GATE-RUN") as hs:
        path = config.UI_PREFS_FILE
        hs.press(ord("'"))                                           # EDGES on
        hs.press(ord(","))                                           # map off
        hs.run(0.1)
        assert hs.sess.hub["edges"] and not hs.sess.hub["map"]
        with open(path, encoding="utf-8") as f:
            saved = json.load(f)
        assert saved["hub"]["edges"] is True and saved["hub"]["map"] is False
        from tello_core.runtime import LiveSession
        import tello_master
        s2 = LiveSession(tello_master.APP, tello_master.make_brains(), "GATE-RUN", hs.sess.args, station=True,
                         **tello_master.SESSION_KW)
        assert s2.hub["edges"] and not s2.hub["map"]
        hs.sess._ui_event(hs.core, "ui:clean", time.time())          # CLEAN hides everything...
        assert not any(hs.sess.hub[k] for k in ("map", "actions", "info", "details", "edges"))
        hs.sess._ui_event(hs.core, "ui:clean", time.time())          # ...SHOW ALL brings back what was there
        assert hs.sess.hub["edges"] and hs.sess.hub["actions"]


def test_gate_splits_tracked_and_on_the_result_card():
    from tello_core.runtime import FlightCore
    from tello_core.controllers import GateBrain
    gb = GateBrain()
    core = types.SimpleNamespace(director=types.SimpleNamespace(phase="RACING", race_t0=10.0),
                                 _brain_of=lambda cls: ("GATE-RUN", gb))
    gb.passes = 0
    for t, n in ((10.5, 0), (12.0, 1), (12.1, 1), (15.5, 3)):
        gb.passes = n
        FlightCore._track_splits(core, t)
    assert core.race_splits == [(1, 2.0), (2, 3.5), (3, 3.5)]
    img = np.zeros((hud.FPV_H, hud.FPV_W, 3), np.uint8)
    res = {"status": "FINISHED", "course": "sim: oval", "total": 9.0, "laps": [9.0], "gates": 3, "rank": 1,
           "time": "2026-10-14 10:00:00"}
    hud.result_card(img, res, [res], core.race_splits)
    assert img.any()
