"""Race heartbeat (director), race formats, virtual open courses and the no-hesitation approach."""
import json
import math
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import run_simulations as rs  # noqa: E402
from tello_core import config, sim  # noqa: E402
from tello_core.arcourse import ARCourse, is_open  # noqa: E402
from tello_core.controllers import GateBrain, ManualBrain  # noqa: E402
from tello_core.racedirector import leaderboard, load_results  # noqa: E402


def _ep(objs, seed=3):
    gb = GateBrain()
    ep = rs.Episode(objs, {"MANUAL": ManualBrain(), "GATE-RUN": gb}, "MANUAL", seed, gates=True)
    return ep, gb


def test_director_full_cycle(tmp_path):
    ep, gb = _ep(sim.scene_race(np.random.default_rng(3), "line"))
    ep.world.race_format, ep.world.course_name = (0, 3), "line test"
    ep.core.director.path = str(tmp_path / "r.jsonl")
    phases = []
    ep.hooks.append(lambda e, r: phases.append(e.core.director.phase)
                    if not phases or phases[-1] != e.core.director.phase else None)
    ep.op.cmd("race:go", 1.0)
    ep.run(90, stop=lambda e: e.core.director.phase == "RESULT" and not e.world.motors)
    assert phases == ["IDLE", "COUNTDOWN", "TAKEOFF", "RACING", "LANDING", "RESULT"]
    assert not ep.world.motors
    res = ep.core.director.result
    assert res["status"] == "FINISHED" and res["gates"] == 3 and res["total"] > 0
    rows = load_results(ep.core.director.path)
    assert len(rows) == 1 and rows[0]["course"] == "sim: line test"


def test_director_hover_is_dnf(tmp_path):
    ep, gb = _ep(sim.scene_race(np.random.default_rng(3), "line"))
    ep.world.race_format = (0, 3)
    ep.core.director.path = str(tmp_path / "r.jsonl")
    ep.op.cmd("race:go", 1.0)
    ep.op.cmd("hover", 11.0)
    ep.run(14)
    assert ep.core.director.phase == "RESULT"
    assert ep.core.director.result["status"] == "DNF"
    assert ep.world.motors                       # a DNF doesn't land by itself: the pilot has it


def test_leaderboard_order(tmp_path):
    p = tmp_path / "r.jsonl"
    rows = [{"course": "c", "status": "FINISHED", "total": 30.0, "sim": True},
            {"course": "c", "status": "FINISHED", "total": 21.5, "sim": True},
            {"course": "c", "status": "DNF", "total": 5.0, "sim": True},
            {"course": "d", "status": "FINISHED", "total": 1.0, "sim": True}]
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    assert [r["total"] for r in leaderboard("c", path=str(p))] == [21.5, 30.0]


def test_open_layouts_finish_at_last_gate():
    class O:
        x = y = 0.0
        heading = 0.0
    ar = ARCourse(log=lambda *a: None, layout="random")
    ar.build(O(), 100)
    assert ar.layout == "random" and len(ar.gates) >= 4          # generated inside the default room, over the 4 pads
    assert is_open("random") and ar.race_format() == (0, len(ar.gates))
    events = []
    for i, g in enumerate(ar.gates):            # fly straight through every gate centre in order
        for k, s in enumerate((-30.0, 30.0)):     # 30 cm before the gate plane, then 30 cm past it
            p = g.pos + s * np.array([np.cos(g.axis), np.sin(g.axis), 0.0])
            O.x, O.y = p[0], p[1]
            events.append(ar.update(O, g.pos[2], t=10.0 * i + k))
    assert events[-1] == "finish" and ar.finished and len(ar.laps) == 1 and ar.misses == 0


def test_ar_geofence_covers_long_course():
    ar = ARCourse(log=lambda *a: None, layout="random")

    class O:
        x = y = 0.0
        heading = 0.0
    ar.build(O(), 100)
    assert ar.reach_cm() > 0 and ar.reach_cm() + config.AR_FENCE_MARGIN_CM > ar.reach_cm()


def test_no_stop_in_front_of_a_higher_gate():
    """Virtual big oval: gates at 90-170 cm. The racer must not stall in front of a gate to wait for the climb (it
    used to drop to ~20 % of its approach speed)."""
    ok, out, ep = rs.sc_ar(1, "big oval", laps=1, max_s=160)
    assert ok, out


def test_virtual_race_goes_round_a_real_obstacle_instead_of_stopping():
    """11-04: in the virtual race obstacle avoidance braked / stopped (or was off and it hit something). Virtual
    gates aren't there - a REAL obstacle ahead is slid round, not stopped at."""
    from types import SimpleNamespace
    from tello_core.controllers import GateBrain
    from tello_core.runtime import FlightCore
    from tello_core.sim import SimWorld
    from tello_core.drone import SimDrone
    core = FlightCore(SimDrone(SimWorld([], seed=1), realtime=False), {"GATE-RUN": GateBrain()}, "GATE-RUN",
                      log=lambda *a: None)
    core.ar.active = True
    import time
    core.obstacle, core.obstacle_t, core.obstacle_src = {"centre": 50.0, "left": 300.0, "right": 80.0}, time.time(), "sim"
    core.obst_mem = None
    rc, warn = core._avoid((0, 60, 0, 0), True, SimpleNamespace())
    assert rc[1] <= 0 and rc[0] < -20 and "going round" in warn and "left" in warn   # slides to the open left side
    core.ar.active = False                                                              # real-gate race: no avoidance
    assert core._avoid((0, 60, 0, 0), True, SimpleNamespace())[0] == (0, 60, 0, 0)


def test_stack_partner_of_the_gate_just_flown_is_not_the_next_gate():
    """10-28 real course (2-high noodle stacks): after the bottom gate it chased the TOP gate of the same stack ("can't
    get closer to the remembered spot") and lost 40 s. Without a ladder brief the partner counts as done for a while."""
    gb = GateBrain()
    gb.passed_world = [(np.array([300.0, 0.0, 80.0]), 10.0)]          # just flew the bottom gate of a stack
    assert gb._recently_passed(np.array([305.0, 8.0, 145.0]), 12.0)       # the gate right above it: skip
    assert not gb._recently_passed(np.array([700.0, 150.0, 145.0]), 12.0) # the next stack: fly it
    assert not gb._recently_passed(np.array([305.0, 8.0, 145.0]), 40.0)   # much later (a lap on): allowed again
    gb.brief = [{"dir": 1, "below": False}]                               # a ladder course says when: not skipped
    assert not gb._recently_passed(np.array([305.0, 8.0, 145.0]), 12.0)


def test_virtual_courses_fit_inside_the_room_and_fly_over_the_pads():
    """11-04: virtual gates were placed 'around you' with no idea of the walls - some sat inside a wall. In a room
    every gate frame + its runway is inside the walls, and every course flies over all 4 mission pads (drift fix)."""
    from tello_core.arcourse import room_pads, room_rect, _reach

    class O:
        x = y = 0.0
        heading = 0.0
    keep_room = config.AR_ROOM_CM
    for room in [(600, 500), (900, 700), (1400, 1000)]:
        config.AR_ROOM_CM = room
        try:
            x0, x1, y0, y1 = room_rect()
            pads = room_pads()
            assert len(pads) == 4
            for lay in ("oval", "big oval", "random"):
                ar = ARCourse(log=lambda *a: None, layout=lay)
                assert ar.build(O(), 100) and ar.layout == lay
                outer = ar.gates[0].opening * 1.45
                for g in ar.gates:
                    ex, ey = _reach(math.degrees(g.axis), outer, ar.k)          # (small room: tighter, slower)
                    assert x0 < g.pos[0] - ex and g.pos[0] + ex < x1, (room, lay, g.pos)
                    assert y0 < g.pos[1] - ey and g.pos[1] + ey < y1, (room, lay, g.pos)
                    assert 80 <= g.pos[2] <= 160
                for mid, (px, py) in pads.items():        # a gate right above every pad, low enough to see it
                    assert any(math.hypot(g.pos[0] - px, g.pos[1] - py) < 2 and g.pos[2] <= 120 for g in ar.gates)
        finally:
            config.AR_ROOM_CM = keep_room


def test_virtual_race_never_moves_its_own_frame():
    """The 641 cm jump of 11-04: the racer closed a loop against the previous layout's gates and moved odometry -
    every virtual gate (fixed in that frame) jumped with it. Racing a virtual course it gets the gates as a fixed,
    known map; passing them never nudges odometry, and laps count from gate 1 to gate 1."""
    from tello_core.controllers import Course
    c = Course.known([(np.array([300.0, 0.0, 100.0]), 0.0, 1), (np.array([500.0, 200.0, 100.0]), 90.0, 2),
                      (np.array([300.0, 400.0, 100.0]), 180.0, 3)])
    assert c.fixed and c.closed
    seq = [c.register(np.array(p), 0.0, gid) for p, gid in [((310, 5, 100), 1), ((505, 190, 100), 2),
                                                             ((290, 395, 100), 3), ((300, -3, 100), 1)]]
    assert [i for i, _ in seq] == [0, 1, 2, 0] and [lap for _, lap in seq] == [False, False, False, True]
    assert c.correction is None and np.allclose(c.gates[0]["pos"], [300.0, 0.0, 100.0])


def test_room_guard_stops_short_of_a_wall_and_slides_along_it():
    from tello_core.runtime import FlightCore
    from tello_core.sim import SimWorld
    from tello_core.drone import SimDrone
    core = FlightCore(SimDrone(SimWorld([], seed=1), realtime=False), {"GATE-RUN": GateBrain()}, "GATE-RUN",
                      log=lambda *a: None)
    ar = core.ar
    ar.layout = "oval"
    ar.build(core.odom, 100)
    x0, x1, y0, y1 = ar.room
    core.odom.x, core.odom.y, core.odom.heading = x1 - 50, 0.0, 0.0     # 50 cm from the FRONT wall, facing it
    rc, warn = core._room_guard((30, 80, 0, 0), True)
    assert rc[1] < 35 and abs(rc[0] - 30) < 1 and "front" in warn    # forward capped, sideways untouched
    core.odom.x = 0.0                                                  # middle of the room: nothing changes
    assert core._room_guard((30, 80, 0, 0), True) == ((30, 80, 0, 0), "")
    core.odom.x = x1 + 20                                              # past the wall: pushed back
    assert core._room_guard((0, 50, 0, 0), True)[0][1] < 0


def test_virtual_random_course_in_the_room_with_pads():
    ok, out, ep = rs.sc_ar(2, "random", laps=1, max_s=200)
    assert ok, out
    assert out["wall_cm"] < -30 and ep.core.odom.fixes > 0            # well inside the walls, pads fixed the drift


def test_video_latency_is_measured_from_the_picture_pan():
    """The virtual gates are drawn for the pose at (frame arrival - video latency). The latency is MEASURED: the
    picture's pan rate vs the telemetry yaw rate - here a camera panning over a texture, the video 0.23 s late."""
    from tello_core.latency import VideoLatency
    rng = np.random.default_rng(1)
    pano = cv2.GaussianBlur((rng.random((240, 4000)) * 255).astype(np.uint8), (0, 0), 2.0)
    pano = cv2.cvtColor(pano, cv2.COLOR_GRAY2BGR)
    deg_px = config.HFOV_DEG / 320                       # the panorama at 320 px per HFOV
    lat_true = 0.23
    vl = VideoLatency(default=0.15)

    def heading(t):                                       # turning left and right like a racer between gates
        return 40 * math.sin(1.3 * t) + 25 * math.sin(3.1 * t + 0.5)
    t = 0.0
    while t < 14.0:                                       # telemetry yaw at 20 Hz
        vl.feed_yaw(t, heading(t))
        t = round(t + 0.05, 4)
    for k in range(int(14.0 * 30)):
        ta = k / 30.0                                     # frame arrives at ta, shows the view of ta - latency
        if ta < 0.5:
            continue
        x = int(1800 + heading(ta - lat_true) / deg_px)
        vl.feed_frame(cv2.resize(pano[:, x:x + 320], (960, 720)), ta)
    vl.estimate(14.0, every=0.0)
    assert vl.value is not None and abs(vl.value - lat_true) < 0.03, (vl.value, vl.quality)


def test_virtual_gates_turn_with_the_cameras_roll():
    """Banking turns the real Tello's picture: a gate off to the right is drawn HIGHER when rolled right (+)."""
    from types import SimpleNamespace
    config.AR_ROOM_CM, old = None, config.AR_ROOM_CM
    try:
        ar = ARCourse(log=lambda *a: None, layout="oval")
        ar.build(SimpleNamespace(x=0.0, y=0.0, heading=0.0), 110)
        ar.gates = [ar.gates[0]]
        ar.gates[0].pos = np.array([300.0, 120.0, 110.0])      # ahead and to the right, at camera height

        def top_row(roll):
            img = np.zeros((720, 960, 3), np.uint8)
            ar.draw(img, SimpleNamespace(x=0.0, y=0.0, heading=0.0, roll=roll), 110, 0.0, t=0.0)
            ys =np.nonzero((img[:, 700:900, 2] > 200).any(axis=1))[0]
            return ys.mean()
        assert top_row(9.0) < top_row(0.0) - 15
    finally:
        config.AR_ROOM_CM = old


def test_a_pad_fix_moves_the_drawn_gates_smoothly_not_in_one_jump():
    from tello_core.runtime import FlightCore
    from tello_core.sim import SimWorld
    from tello_core.drone import SimDrone
    core = FlightCore(SimDrone(SimWorld([], seed=1), realtime=False), {"GATE-RUN": GateBrain()}, "GATE-RUN",
                      log=lambda *a: None)
    o = core.odom
    o.x, o.y, o.vx, o.vy = 100.0, 0.0, 0.0, 0.0
    core._display_offset(0.05)
    o.x += 40.0                                            # a pad fix: odometry jumps 40 cm in one tick
    dx, _ = core._display_offset(0.05)
    assert -40.0 < dx < -30.0                              # the picture still shows (almost) the old place...
    for _ in range(30):                                    # ...and eases over in ~1 s
        dx, _ = core._display_offset(0.05)
    assert abs(dx) < 1.0
    o.vx = 100.0                                           # normal flight is not a 'fix'
    for _ in range(10):
        o.x += o.vx * 0.05
        dx, _ = core._display_offset(0.05)
    assert abs(dx) < 1.0


def test_finished_race_ends_with_the_victory_lap(tmp_path):
    from tello_core.choreo import ShowBrain
    gb = GateBrain()
    sb = ShowBrain(log=lambda *a: None)
    ep = rs.Episode(sim.scene_race(np.random.default_rng(3), "line"),
                    {"MANUAL": ManualBrain(), "GATE-RUN": gb, "SHOW": sb}, "MANUAL", 3, gates=True, battery=95)
    ep.world.race_format, ep.world.course_name = (0, 3), "line test"
    ep.core.director.path = str(tmp_path / "r.jsonl")
    shows = []
    ep.hooks.append(lambda e, r: shows.append(sb.show) if sb.show and (not shows or shows[-1] != sb.show) else None)
    ep.op.cmd("race:go", 1.0)
    ep.run(160, stop=lambda e: e.core.director.phase == "RESULT" and not e.world.motors)
    assert ep.core.director.result["status"] == "FINISHED"
    assert shows == [1] and not ep.world.motors               # the VICTORY show flew, and it landed
    assert any(k == "flip" for _, k, *_ in ep.world.events)   # with its flip (battery 95 %)


def test_small_room_walls_are_not_obstacles_but_things_in_front_of_them_are():
    import time as _t
    from types import SimpleNamespace
    from tello_core.runtime import FlightCore
    from tello_core.sim import SimWorld
    from tello_core.drone import SimDrone
    config.AR_ROOM_CM, old = (400, 400), config.AR_ROOM_CM
    try:
        core = FlightCore(SimDrone(SimWorld([], seed=1), realtime=False), {"GATE-RUN": GateBrain()}, "GATE-RUN",
                          log=lambda *a: None)
        core.ar.layout = "oval"
        assert core.ar.build(core.odom, 100) and len(core.ar.gates) == 4
        core.odom.x, core.odom.y, core.odom.heading = 0.0, 0.0, 0.0            # front wall 2.8 m ahead
        wall = core._wall_ahead(core.ar.room)
        assert abs(wall - 280) < 1
        core.obst_mem = None
        core.obstacle, core.obstacle_t, core.obstacle_src = {"centre": 0.9 * wall, "left": 300.0, "right": 300.0}, _t.time(), "sim"
        assert core._avoid((0, 60, 0, 0), True, SimpleNamespace())[0] == (0, 60, 0, 0)    # that's the wall: ignored
        core.obstacle = {"centre": 50.0, "left": 300.0, "right": 80.0}                       # a chair in front of it
        rc, warn = core._avoid((0, 60, 0, 0), True, SimpleNamespace())
        assert rc[1] <= 0 and "going round" in warn
    finally:
        config.AR_ROOM_CM = old
