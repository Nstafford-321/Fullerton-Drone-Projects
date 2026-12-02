"""Simulator course library, ladder detection, floor rejection, the clean FLIGHT HUB and GROUND CONTROL."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import run_simulations as rs  # noqa: E402
from tello_core import config, courselib, sim  # noqa: E402
from tello_core.controllers import GateBrain, ManualBrain  # noqa: E402
from tello_core.detection import GateFinder, gate_pose, make_gate_detector  # noqa: E402


def test_every_library_course_builds():
    for name in courselib.LIBRARY:
        objs, fmt, brief = courselib.build(name, np.random.default_rng(2))
        gates = [o for o in objs if o.kind == "gate"]
        assert gates, name
        laps, max_gates = fmt
        assert laps or max_gates == len(gates), name
        if brief is not None:
            assert len(brief) == len(gates), name


def test_library_gates_match_the_gate_profile():
    """A frame thicker than the profile's outer size made every pose ~20 % short (grand prix frame clips)."""
    objs, _, _ = courselib.build("oval", np.random.default_rng(1))
    g = objs[0]
    assert abs((g.opening + 2 * g.bar) - config.GATE_OUTER_CM) < 1


def test_flat_squares_are_not_gates():
    q_gate = np.array([[100, 100], [200, 100], [200, 200], [100, 200]], float)
    q_floor = np.array([[130, 100], [170, 100], [200, 160], [100, 160]], float)    # far edge much narrower
    assert GateFinder._level_edges(q_gate) and not GateFinder._level_edges(q_floor)


def test_sim_course_switch_command():
    ep = rs.Episode([], {"MANUAL": ManualBrain(), "GATE-RUN": GateBrain()}, "MANUAL", 1, gates=True)
    ep.run(0.5)
    from tello_core.detection import apply_gate_profile
    try:
        ep.core.handle("simcourse:aigp chicane", ep.world.t)
        assert ep.world.course_name == "aigp chicane"
        assert ep.world.race_format == (0, 5) and ep.world.race_brief is None
        assert ep.core._race_format() == (0, 5)
    finally:
        apply_gate_profile("small")                              # (the AI-GP course switched the vision's size)


def test_clean_hub_and_station_render():
    from tello_core import hud, ui
    ep = rs.Episode(sim.scene_race_demo(np.random.default_rng(1)), {"MANUAL": ManualBrain(), "GATE-RUN": GateBrain()},
                    "GATE-RUN", 1, gates=True)
    ep.op.cmd("takeoff", 0.3)
    ep.op.cmd("race:go", 0.5)
    ep.run(9)
    frame = ep.world.render()
    info = {"status": ep.res.status, "sim": True, "warnings": [], "gesture_prog": (None, 0)}
    canvas, buttons = hud.flight_hub(frame, ep.core, ep.res, info, False, hud.default_state(), [], ep.gate_dets)
    assert canvas.shape[:2] == (config.DRONE_WIN_SIZE[1], config.DRONE_WIN_SIZE[0])
    cmds = {b.cmd for b in buttons}
    assert "kill" in cmds and "land" in cmds                 # safety always on the rail
    st, sb = ui.station_view(None, ep.core, ep.res, None, None, False, None, False, {"loop": 30})
    assert "race:go" in {b.cmd for b in sb} or "hover" in {b.cmd for b in sb}
