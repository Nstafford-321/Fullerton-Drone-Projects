"""Occupancy map (tello_core/mapping.py) + the FLIGHT HUB map that draws it (hud.hub_map)."""

import time
from collections import deque
from types import SimpleNamespace

import numpy as np
import pytest

from tello_core import config, mapping


@pytest.fixture
def flags():
    saved = {}

    def set_(**kw):
        for k, v in kw.items():
            saved.setdefault(k, getattr(config, k, None))
            setattr(config, k, v)
    yield set_
    for k, v in saved.items():
        if v is None and k in mapping.DEFAULTS:
            delattr(config, k)
        else:
            setattr(config, k, v)


def _wall_depth(dist=300.0, shape=(90, 120)):
    """Depth image of a flat wall `dist` cm straight ahead (level camera)."""
    return np.full(shape, dist, np.float32)


def test_scan_has_obstacle_points_at_the_wall(flags):
    flags(MAP_POINT_HITS=True)
    b, r, h, pts = mapping.scan_from_depth(_wall_depth(), 100.0, 0.0)
    assert h.all() and np.allclose(r.min(), 300, atol=15)
    f, s = pts
    assert len(f) > 50 and np.allclose(f, 300.0) and s.min() < -100 < 100 < s.max()   # the wall's whole width


def test_one_scan_is_not_enough_two_agree(flags):
    flags(MAP_POINT_HITS=True)
    g = mapping.OccupancyGrid()
    sc = mapping.scan_from_depth(_wall_depth(), 100.0, 0.0)
    g.update_scan(0.0, 0.0, 0.0, *sc)
    i, j = g.cell(305.0, 0.0)
    assert not g.occupied()[i, j]                           # a one-frame glitch doesn't make a wall
    g.update_scan(0.0, 0.0, 0.0, *sc)
    assert g.occupied()[i, j]
    assert g.log[g.cell(150.0, 0.0)] < 0                    # the way to it is free
    assert g.occupied()[g.cell(305.0, 150.0)]               # ... and the wall is mapped across its width


def test_old_three_tuple_scan_still_maps(flags):
    flags(MAP_POINT_HITS=False)
    sc = mapping.scan_from_depth(_wall_depth(), 100.0, 0.0)
    assert sc[3] is None
    g = mapping.OccupancyGrid()
    g.update_scan(0.0, 0.0, 0.0, *sc[:3])
    assert g.occupied().sum() > 0                           # the old one-hit-per-ray map: one scan is enough
    assert g.match(0.0, 0.0, 0.0, *sc) is None              # match() takes the 4-element scan too


def test_hub_map_draws_surroundings_fast():
    from tello_core import hud
    g = mapping.OccupancyGrid()
    sc = mapping.scan_from_depth(_wall_depth(250.0), 100.0, 0.0)
    for _ in range(3):
        g.update_scan(0.0, 0.0, 0.0, *sc)
    odom = SimpleNamespace(trail=deque([(float(x), 0.0) for x in range(-100, 1, 10)]), x=0.0, y=0.0, heading=0.0)
    core = SimpleNamespace(odom=odom, brain=None, brains={}, people=None, spatial=None, ar=None, map=g)
    img = np.zeros((700, 1100, 3), np.uint8)
    rect = (800, 400, 1030, 570)
    hud.hub_map(img, rect, core)
    roi = img[rect[1]:rect[3], rect[0]:rect[2]]
    wall = (roi[:, :, 2] > 150) & (roi[:, :, 1] > 150) & (roi[:, :, 0] > 150) & (roi[:, :, 0] < 230)
    assert wall.sum() > 30                                  # the mapped wall shows up as light shading
    t0 = time.perf_counter()
    for _ in range(20):
        hud.hub_map(img, rect, core)
    assert (time.perf_counter() - t0) / 20 < 0.008          # ~2 ms here; generous for slow CI machines
