"""GROUND CONTROL, clean look: per mode only its key actions + the safety row, the rarely used options in ONE collapsed
MORE section, nothing overlaps, the accordion keeps everything open inside the panel; the classic look still renders."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import run_simulations as rs  # noqa: E402
from tello_core import config, sim, ui  # noqa: E402
from tello_core.controllers import GateBrain, ManualBrain  # noqa: E402

SAFETY = {"takeoff", "land", "hover", "rth", "padland", "do:cancel", "kill"}


def _episode(start="GATE-RUN"):
    ep = rs.Episode(sim.scene_race_demo(np.random.default_rng(1)), {"MANUAL": ManualBrain(), "GATE-RUN": GateBrain()},
                    start, 1, gates=True)
    ep.run(0.5)
    return ep


def _render(ep, secs):
    return ui.station_view(None, ep.core, ep.res, None, None, False, None, False, {"loop": 30}, secs)


def _overlap(buttons):
    rects = [b.rect for b in buttons]
    for i, a in enumerate(rects):
        for b in rects[i + 1:]:
            if a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]:
                return a, b
    return None


def test_clean_station_streamlined_more_section():
    ep = _episode()
    secs = dict(ui.SEC_DEFAULT)
    _, btns = _render(ep, secs)
    cmds = {b.cmd for b in btns}
    assert SAFETY <= cmds and next(b for b in btns if b.cmd == "kill").enabled
    assert "race:go" in cmds and "ui:sec:more" in cmds
    assert not cmds & {"gatedet:auto", "objdet:fast", "ui:flightlog", "ui:gestures_all", "speed:NORMAL"}  # in MORE
    assert _overlap(btns) is None
    W, H = config.STATION_WIN_SIZE
    assert all(0 <= b.rect[0] < b.rect[2] <= W and 0 <= b.rect[1] < b.rect[3] <= H for b in btns)
    n_clean = len(btns)
    # MORE opened: the others make room (accordion), all of it inside the panel, nothing overlaps
    secs["more"] = True
    ui.fit_sections(secs, "more")
    _, btns = _render(ep, secs)
    cmds = {b.cmd for b in btns}
    # everyday rows only: detection on AUTO, the manual picks under ADVANCED (closed)
    assert {"ui:detauto", "ui:advanced", "ui:cloud", "speed:NORMAL", "ui:flightlog"} <= cmds
    assert not cmds & {"gatedet:auto", "gateprof:small", "objdet:fast"}
    assert SAFETY <= cmds and secs["more"]
    assert _overlap(btns) is None
    assert all(b.rect[3] <= ui.SEC_BOTTOM for b in btns if b.cmd not in SAFETY)
    adv = config.STATION_ADVANCED
    try:                                                  # ADVANCED + : the manual picks, still all inside the panel
        config.STATION_ADVANCED = True
        ui.fit_sections(secs, "more")
        _, btns = _render(ep, secs)
    finally:
        config.STATION_ADVANCED = adv
    cmds = {b.cmd for b in btns}
    assert {"gatedet:auto", "gateprof:small", "objdet:fast", "ui:cloudclear"} <= cmds
    assert _overlap(btns) is None
    assert all(b.rect[3] <= ui.SEC_BOTTOM for b in btns if b.cmd not in SAFETY)
    # the classic look (config.STATION_STYLE) still renders - with many more buttons
    style = config.STATION_STYLE
    try:
        config.STATION_STYLE = "classic"
        _, classic = _render(ep, {"race": True, "virtual": True, "simcourse": True, "detection": False})
    finally:
        config.STATION_STYLE = style
    assert SAFETY <= {b.cmd for b in classic} and n_clean < len(classic)


def test_clean_station_per_mode_and_real_drone():
    ep = _episode("MANUAL")
    secs = dict(ui.SEC_DEFAULT)
    _, btns = _render(ep, secs)
    cmds = {b.cmd for b in btns}
    assert "ar" in cmds and "race:go" not in cmds and SAFETY <= cmds      # MANUAL: virtual gates, no RACE GO
    ep.core.drone.is_sim = False                                          # real Tello: no simulator course controls
    try:
        _, btns = _render(ep, secs)
    finally:
        ep.core.drone.is_sim = True
    cmds = {b.cmd for b in btns}
    assert not any(c.startswith("simcourse:") for c in cmds) and SAFETY <= cmds
    assert _overlap(btns) is None




def test_mode_tabs_are_manual_race_and_shows():
    from types import SimpleNamespace
    core = SimpleNamespace(brains={"MANUAL": 0, "GATE-RUN": 0, "SHOW": 0}, active="GATE-RUN",
                           drone=SimpleNamespace(is_sim=False))
    tabs = ui.visible_modes(core)
    assert [lab for _, lab, _ in tabs] == ["MANUAL", "RACE GATES", "SHOWS"]
    assert [n for n, _, act in tabs if act] == ["GATE-RUN"]
    core.drone.is_sim = True
    assert "SHOWS" not in [lab for _, lab, _ in ui.visible_modes(core)]     # simulator: no shows (flips)
