"""Phase 4: the live 3D point cloud - depth -> room points in the odometry frame, noise needs two frames, the
GROUND CONTROL view renders, and the flight's cloud exports as .ply."""
import os
import sys
from collections import deque
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tello_core import config  # noqa: E402
from tello_core.mapping import PointCloud, cloud_from_depth  # noqa: E402


def _wall_depth(dist=300.0, shape=(90, 120)):
    return np.full(shape, dist, np.float32)                # a flat wall straight ahead


def test_wall_lands_where_it_is():
    f, r, up, bgr = cloud_from_depth(_wall_depth(), cam_h=100.0, pitch=0.0)
    assert bgr is None                                     # no camera frame given: no colours
    pc = PointCloud()
    for _ in range(2):
        pc.add(50.0, 0.0, 0.0, f, r, up)                  # drone 50 cm forward of home, facing +x
    p = pc.points()
    assert len(p) > 20
    assert np.all(np.abs(p[:, 0] - 350.0) <= config.CLOUD_VOXEL_CM)   # the wall is 3 m ahead of the drone
    assert p[:, 2].min() < 60 and p[:, 2].max() > 140                 # spans the camera's view up and down


def test_one_noisy_frame_does_not_show():
    pc = PointCloud()
    pc.add(0.0, 0.0, 90.0, *cloud_from_depth(_wall_depth(200.0), 100.0, 0.0))
    assert len(pc) > 0 and len(pc.points()) == 0           # seen once: kept, not shown yet
    pc.add(0.0, 0.0, 90.0, *cloud_from_depth(_wall_depth(200.0), 100.0, 0.0))
    p = pc.points()
    assert len(p) and np.all(np.abs(p[:, 1] - 200.0) <= config.CLOUD_VOXEL_CM)   # heading 90 = to the right (+y)


def test_voxels_take_the_camera_colour(tmp_path):
    frame = np.zeros((360, 480, 3), np.uint8)
    frame[:] = (20, 40, 220)                               # a red wall (BGR)
    pc = PointCloud()
    for _ in range(2):
        pc.add(0.0, 0.0, 0.0, *cloud_from_depth(_wall_depth(), 100.0, 0.0, frame=frame))
    p, cols = pc.colored()
    assert len(p) and cols is not None and np.all(np.abs(cols.astype(int) - (20, 40, 220)) <= 2)
    head = open(pc.save_ply(str(tmp_path / "c.ply")), encoding="utf-8").read(300)
    assert "property uchar red" in head and " 220 40 20" in open(tmp_path / "c.ply", encoding="utf-8").read()


def test_venue_map_saves_and_reloads(tmp_path):
    frame = np.full((360, 480, 3), (200, 100, 50), np.uint8)
    pc = PointCloud()
    for _ in range(2):
        pc.add(0.0, 0.0, 0.0, *cloud_from_depth(_wall_depth(), 100.0, 0.0, frame=frame))
    p = pc.save_npz(str(tmp_path / "venue.npz"), takeoff_yaw=33.0)
    back, yaw = PointCloud.load_npz(p)
    assert yaw == 33.0 and len(back) == len(pc)
    a, ca = pc.colored()
    b, cb = back.colored()
    assert np.allclose(np.sort(a, axis=0), np.sort(b, axis=0)) and np.abs(ca.mean(0) - cb.mean(0)).max() < 1
    assert PointCloud.load_npz(str(tmp_path / "missing.npz")) == (None, None)


def test_view_renders_and_ply_exports(tmp_path):
    from tello_core.hud import cloud_view
    pc = PointCloud()
    for x in range(0, 200, 20):                            # flying toward a wall 4 m from home
        pc.add(float(x), 0.0, 0.0, *cloud_from_depth(_wall_depth(400.0 - x), 100.0, 0.0))
    assert len(pc.points()) > 20
    odom = SimpleNamespace(x=150.0, y=0.0, heading=0.0, trail=deque([(0.0, 0.0), (75.0, 0.0), (150.0, 0.0)]))
    core = SimpleNamespace(cloud=pc, odom=odom, _h_est=100.0, brain=None, brains={}, people=None, ar=None)
    img = np.zeros((240, 320, 3), np.uint8)
    cloud_view(img, (0, 0, 320, 240), core, t=3.0)
    assert int(img.sum()) > 0 and len(np.unique(img.reshape(-1, 3), axis=0)) > 20     # coloured points drawn
    out = pc.save_ply(str(tmp_path / "c.ply"))
    head = open(out, encoding="utf-8").read(200)
    assert head.startswith("ply") and "element vertex" in head


def test_3d_map_window_drag_zoom_and_render():
    import cv2
    from tello_core import ui
    pc = PointCloud()
    for x in range(0, 200, 20):
        pc.add(float(x), 0.0, 0.0, *cloud_from_depth(_wall_depth(400.0 - x), 100.0, 0.0))
    odom = SimpleNamespace(x=150.0, y=0.0, heading=0.0, trail=deque([(0.0, 0.0), (150.0, 0.0)]))
    core = SimpleNamespace(cloud=pc, odom=odom, _h_est=100.0, brain=None, brains={}, people=None, ar=None)
    win = ui.CloudWindow("3D test", ui.CLOUD_WIN, headless=True)
    canvas, buttons = ui.cloud_page(core, win.view)
    assert canvas.shape[:2] == (ui.CLOUD_WIN[1], ui.CLOUD_WIN[0]) and {b.cmd for b in buttons} >= {"ui:cloudwin"}
    az0 = win.view["az_now"]
    win._mouse(cv2.EVENT_LBUTTONDOWN, 500, 400, 0, None)              # drag right + down: turn and tilt
    win._mouse(cv2.EVENT_MOUSEMOVE, 600, 450, cv2.EVENT_FLAG_LBUTTON, None)
    win._mouse(cv2.EVENT_LBUTTONUP, 600, 450, 0, None)
    assert win.view["az"] is not None and abs(((win.view["az"] - az0 + 180) % 360) - 180) > 30
    assert win.view["el"] > 30.0
    win._mouse(cv2.EVENT_MOUSEWHEEL, 600, 450, 120 << 16, None)        # wheel forward: zoom in
    assert win.view["zoom"] < 1.0
    win._mouse(cv2.EVENT_LBUTTONDBLCLK, 600, 450, 0, None)
    assert win.view["az"] is None and win.view["zoom"] == 1.0
