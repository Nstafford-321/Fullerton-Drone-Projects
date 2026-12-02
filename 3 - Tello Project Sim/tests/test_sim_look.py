"""Simulator racing-hall look + camera realism: a DISPLAY layer - the vision's frames stay exactly as they were."""
import math

import numpy as np
import pytest

from tello_core import config, courselib, sim
from tello_core.drone import SimDrone


@pytest.fixture
def flags():
    keys = ["SIM_LOOK", "SIM_LOOK_VISION", "SIM_CAM_FX", "SIM_CAM_FX_VISION", "SIM_LOOK_SHADOWS",
            "SIM_LOOK_FLOOR_TEX", "SIM_BRANDING_VISION", "SIM_DOMAIN_RAND", "SIM_DOMAIN_RAND_SEED",
            "SIM_AIGP_DARK_BLUE", "SIM_VISION_DROP_PCT", "SIM_VISION_CORRUPT_PCT", "SIM_DISPLAY_GRADE"]
    saved = {k: getattr(config, k) for k in keys}
    yield
    for k, v in saved.items():
        setattr(config, k, v)


def _world(name="oval", seed=1):
    w = sim.SimWorld([], seed=seed)
    courselib.install(w, name, seed, log=lambda m: None)
    return w


def _pose(w):
    g = [o for o in w.objects if o.kind == "gate"][0]
    fwd, _ = sim._yaw_vecs(g.yaw)
    c = np.array(g.pos, float) + [0, 0, g.bar + g.opening / 2]
    pos = c - fwd * 300
    return pos, math.degrees(math.atan2(c[1] - pos[1], c[0] - pos[0]))


def test_vision_frames_ignore_the_display_look(flags):
    w = _world()
    pos, yaw = _pose(w)
    config.SIM_LOOK = config.SIM_CAM_FX = False
    plain = w.render_pose(pos, yaw, -3.0)
    config.SIM_LOOK = config.SIM_CAM_FX = True
    assert np.array_equal(w.render_pose(pos, yaw, -3.0), plain)          # the vision never sees the hall
    assert np.array_equal(w.render(latency=0), w.render(latency=0))      # and stays deterministic


def test_display_is_the_hall(flags):
    w = _world()
    pos, yaw = _pose(w)
    config.SIM_LOOK, config.SIM_CAM_FX = True, False
    vis = w.render_pose(pos, yaw, 0.0)
    dsp = w.render_display(pos, yaw, 0.0)
    assert dsp.shape == vis.shape and not np.array_equal(dsp, vis)
    hy = int(w.cam.cy)
    assert dsp[: hy // 3].mean() < vis[: hy // 3].mean() - 60             # dark hall ceiling, not a pale sky


def test_ab_switch_puts_the_look_in_the_vision(flags):
    w = _world()
    pos, yaw = _pose(w)
    config.SIM_LOOK_VISION = False
    plain = w.render_pose(pos, yaw, 0.0)
    config.SIM_LOOK_VISION = True
    assert not np.array_equal(w.render_pose(pos, yaw, 0.0), plain)


def test_display_differs_and_station_display_frame(flags):
    w = sim.SimWorld(sim.scene_gates(np.random.default_rng(0)), seed=0)  # no branding layer at all
    config.SIM_LOOK = config.SIM_CAM_FX = False
    config.SIM_DISPLAY_GRADE = True
    assert w.display_differs()                                           # the display grade alone is a difference
    config.SIM_DISPLAY_GRADE = False
    assert not w.display_differs()
    d = SimDrone(w, realtime=False, log=lambda m: None)
    d.get_frame()
    assert d.display_frame() is None                                     # nothing to add: the vision frame is shown
    config.SIM_LOOK = True
    assert w.display_differs()
    d._disp = None
    disp = d.display_frame()
    assert disp is not None and disp.shape == d.get_frame()[0].shape
    config.SIM_LOOK_VISION = True                                        # vision has the look too: nothing to add
    assert not w.display_differs()


def test_display_effects_never_touch_the_world_rng(flags):
    w = _world()
    pos, yaw = _pose(w)
    config.SIM_LOOK = config.SIM_CAM_FX = True
    w.motors = True
    w.vel[:] = [250.0, 60.0, 0.0]
    w.yaw_rate = 90.0
    before = w.rng.bit_generator.state
    w.render_display(pos, yaw, 0.0)
    w.render_chase()
    assert w.rng.bit_generator.state == before                           # physics / wind / detections unchanged


def test_contact_shadow_under_a_standing_gate(flags):
    g = sim.SimObject("gateA", "gate", (300, 0, 40), (10, 80, 80), (0, 120, 255), kind="gate")
    w = sim.SimWorld([g], seed=0)
    pos, yaw = np.array([60.0, 0.0, 160.0]), 0.0
    config.SIM_CAM_FX = False
    config.SIM_LOOK_SHADOWS = True
    on = w.render_display(pos, yaw, -20.0).astype(int)
    config.SIM_LOOK_SHADOWS = False
    off = w.render_display(pos, yaw, -20.0).astype(int)
    # the floor straight below the gate (projected) is darker with shadows on
    cam = w.cam
    c = cam.to_cam(np.array([[300.0, 0.0, 0.0]]), pos, yaw)
    u, v = cam.project(c, -20.0)[0]
    u, v = int(u), int(v)
    assert on[v - 3:v + 3, u - 30:u + 30].mean() < off[v - 3:v + 3, u - 30:u + 30].mean() - 8


def test_hall_wraps_the_course(flags):
    w = _world("aigp chicane")
    x0, x1, y0, y1, h = sim._hall(w)["box"]
    for o in w.objects:
        assert x0 < o.pos[0] < x1 and y0 < o.pos[1] < y1
    assert x0 < 0 < x1 and y0 < 0 < y1 and h > 300
    config.SIM_CAM_FX = False
    pos, yaw = _pose(w)
    assert w.render_display(pos, yaw, 0.0).shape == (config.FRAME_H, config.FRAME_W, 3)


def test_chase_view_and_motion_blur_run(flags):
    w = _world("oval")
    config.SIM_LOOK = config.SIM_CAM_FX = True
    w.motors = w.flying = True
    w.pos[:] = [0.0, 0.0, 120.0]
    w.vel[:] = [300.0, 0.0, 0.0]
    w.yaw_rate = 120.0
    cam = sim.ChaseCam()
    for _ in range(5):
        w.t += 0.05
        img = w.render_chase(cam.update(w))
    assert img.shape == (config.FRAME_H, config.FRAME_W, 3)
    pos, yaw = _pose(w)
    blurred = w.render_display(pos, yaw, 0.0)
    w.vel[:] = 0.0
    w.yaw_rate = 0.0
    sharp = w.render_display(pos, yaw, 0.0)
    # sharpness: horizontal gradient energy drops with the turn blur
    g = lambda im: np.abs(np.diff(im.astype(int), axis=1)).mean()  # noqa: E731
    assert g(blurred) < g(sharp)


def test_domain_randomisation_is_per_run_and_off_by_default(flags):
    w = _world("oval", seed=2)
    pos, yaw = _pose(w)
    plain = w.render_pose(pos, yaw, 0.0)
    config.SIM_DOMAIN_RAND = True
    before = w.rng.bit_generator.state
    a = w.render_pose(pos, yaw, 0.0)
    assert not np.array_equal(a, plain)                                   # lighting / floor / gates / background
    assert np.array_equal(w.render_pose(pos, yaw, 0.0), a)                 # one draw per run: steady frames
    assert w.rng.bit_generator.state == before                            # physics / wind / detections unchanged
    other = _world("oval", seed=2)
    other.seed = 5                                                        # another run: another appearance
    assert not np.array_equal(other.render_pose(pos, yaw, 0.0), a)
    config.SIM_DOMAIN_RAND_SEED = 5                                       # a fixed draw for every run
    assert np.array_equal(w.render_pose(pos, yaw, 0.0), other.render_pose(pos, yaw, 0.0))
    config.SIM_DOMAIN_RAND = False
    assert np.array_equal(w.render_pose(pos, yaw, 0.0), plain)


def test_dark_blue_gates_only_on_aigp_courses(flags):
    config.SIM_AIGP_DARK_BLUE = True
    w = _world("oval")
    assert sim._appearance(w) is None                                     # small-gate course: untouched
    w = _world("aigp chicane")
    ap = sim._appearance(w)
    gates = [o for o in w.objects if o.kind == "gate"]
    assert all(ap["colors"][id(g)] == tuple(config.SIM_AIGP_DARK_BLUE_BGR) for g in gates)
    pos, yaw = _pose(w)
    img = w.render_pose(pos, yaw, 0.0)
    b, g_, r = (img[..., k].astype(int) for k in range(3))
    assert ((b > 60) & (b > r + 40) & (g_ < b)).sum() > 2000             # the frame is blue now
    config.SIM_AIGP_DARK_BLUE = False
    assert sim._appearance(w) is None and gates[0].color == config.AR_GATE_COLOR


def test_vision_frame_stress_drop_and_corrupt(flags):
    w = _world()
    pos, yaw = _pose(w)
    first = w.render_pose(pos, yaw, 0.0)
    config.SIM_VISION_DROP_PCT = 100.0
    a = w.render_pose(pos, yaw, 0.0)                                      # nothing to repeat yet: delivered
    moved = w.render_pose(pos + [50.0, 0, 0], yaw, 0.0)
    assert np.array_equal(a, first) and np.array_equal(moved, a)          # lost: the last frame again
    assert w.stress["dropped"] == 1
    config.SIM_VISION_DROP_PCT, config.SIM_VISION_CORRUPT_PCT = 0.0, 100.0
    bad = [w.render_pose(pos, yaw, 0.0) for _ in range(6)]
    assert all(not np.array_equal(b, first) for b in bad) and w.stress["corrupted"] == 6
    config.SIM_VISION_CORRUPT_PCT = 0.0
    assert np.array_equal(w.render_pose(pos, yaw, 0.0), first)
