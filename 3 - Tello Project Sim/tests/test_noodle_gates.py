"""PVC + pool-noodle gates: the coloured noodles stop at bare WHITE corner joints, so the colour mask is four separate
bars - no closed frame, no hole. Without corner bridging such a gate wasn't found at any distance; with it, every
distance 1.5-6 m, distance within a few %."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tello_core import config, sim  # noqa: E402
from tello_core.detection import GateFinder, gate_pose  # noqa: E402


def _seen(dist_cm, colour):
    op, outer = config.SMALL_GATE_CM
    bar = (outer - op) / 2
    g = sim.SimObject("g", "gate", (dist_cm, 0, 140 - bar - op / 2), (bar, outer, outer), colour, kind="gate",
                      yaw=0.0, opening=op, bar=bar)
    g.corner_color = config.SIM_GATE_CORNER_COLOR                     # bare white PVC elbows
    img = sim.SimWorld([g], seed=1).render_pose(np.array([0.0, 0.0, 140.0]), 0.0, 0.0, None)
    f = GateFinder()
    dets = []
    for _ in range(4):
        dets = f.detect(img)
    return gate_pose(dets[0], 0.0).dist if dets else None


def test_noodle_gate_with_bare_corners_is_found_at_every_range():
    for colour in ((0, 140, 255), (200, 60, 30)):                     # orange, blue noodles
        for d in (150, 250, 350, 450, 600):
            got = _seen(d, colour)
            assert got is not None, (colour, d)
            assert abs(got - d) < 0.06 * d, (colour, d, got)
