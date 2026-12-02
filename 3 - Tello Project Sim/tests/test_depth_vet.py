"""A square on a WALL (picture frame / TV bezel / window) looks like a gate to the vision - the depth says it isn't one:
its opening is no hole (the wall right behind it). A real free-standing gate passes. (runtime._depth_vet uses this.)"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tello_core import config, sim  # noqa: E402
from tello_core.depth import gate_depth_check  # noqa: E402
from tello_core.detection import GateFinder, gate_pose  # noqa: E402


def _gate(x, y, color):
    op, bar = config.GATE_OPENING_CM, (config.GATE_OUTER_CM - config.GATE_OPENING_CM) / 2
    g = sim.SimObject("g", "gate", (x, y, 140 - bar - op / 2), (bar, op + 2 * bar, op + 2 * bar), color,
                      kind="gate", yaw=0.0, opening=op, bar=bar)
    return g


def test_square_on_a_wall_is_not_a_gate():
    real = _gate(300, -70, (0, 140, 255))                      # orange gate standing free in the room
    fake = _gate(400, 70, (255, 80, 0))                         # blue frame hung flat on a wall...
    wall = sim.SimObject("wall", "wall", (406, 70, 0), (6, 300, 260), (170, 170, 165), kind="box")   # ...right behind
    w = sim.SimWorld([real, fake, wall], seed=1)
    pos = np.array([0.0, 0.0, 140.0])
    w.pos[:] = pos                                              # (render_depth looks from the drone's own pose)
    w.yaw = 0.0
    w.history.clear()
    frame = w.render_pose(pos, 0.0, 0.0, None)
    depth = w.render_depth(scale=0.25, latency=0)
    f = GateFinder()
    dets = []
    for _ in range(4):
        dets = f.detect(frame)
    assert len(dets) >= 2, "the vision should see both squares"
    verdict = {}
    for d in dets:
        p = gate_pose(d, 0.0)
        side = "left" if d.cx < config.FRAME_W / 2 else "right"
        verdict[side] = gate_depth_check(depth, d.keypoints, p.dist, 0.0, getattr(d, "outer", None))["ok"]
    assert verdict.get("left") is True, verdict                 # the real gate: a hole, at its distance
    assert verdict.get("right") is False, verdict               # the square on the wall: no see-through
