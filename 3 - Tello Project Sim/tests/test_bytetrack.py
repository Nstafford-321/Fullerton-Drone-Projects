"""ByteTrack for gates: ids survive dropouts, low-confidence frames and the drone's own yaw."""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tello_core import config  # noqa: E402
from tello_core.bytetrack import ByteTracker, iou_matrix  # noqa: E402

FX = (config.FRAME_W / 2) / math.tan(math.radians(config.HFOV_DEG / 2))


def _scene(n_frames=90, yaw_rate=60.0, hz=15.0, seed=0):
    """3 static gates seen by a camera yawing at `yaw_rate` deg/s (sweeping left-right), with box noise, 10 %
    dropouts and some low-confidence frames. Yields (boxes, scores, true_ids, dyaw)."""
    rng = np.random.default_rng(seed)
    gates = [(-15.0, 360, 90), (5.0, 300, 70), (22.0, 420, 110)]      # (bearing deg, cy px, size px)
    yaw = 0.0
    for k in range(n_frames):
        dyaw = yaw_rate / hz * (1 if (k // 30) % 2 == 0 else -1)
        yaw += dyaw
        boxes, scores, ids = [], [], []
        for gid, (brg, cy, s) in enumerate(gates):
            x = config.FRAME_W / 2 + FX * math.tan(math.radians(brg - yaw))
            if not (s / 2 < x < config.FRAME_W - s / 2) or rng.random() < 0.10:
                continue
            j = rng.normal(0, 3, 4)
            boxes.append((x - s / 2 + j[0], cy - s / 2 + j[1], x + s / 2 + j[2], cy + s / 2 + j[3]))
            scores.append(0.4 if rng.random() < 0.15 else 0.85)           # sometimes a weak detection
            ids.append(gid)
        yield boxes, scores, ids, dyaw


def _id_switches(track_for_frame):
    seen, switches = {}, 0
    for true_ids, got in track_for_frame:
        for t, g in zip(true_ids, got):
            if g < 0:
                continue
            if t in seen and seen[t] != g:
                switches += 1
            seen[t] = g
    return switches


def _run(use_ego):
    tr = ByteTracker()
    out = []
    for boxes, scores, ids, dyaw in _scene():
        out.append((ids, tr.update(boxes, scores, dyaw_deg=dyaw if use_ego else 0.0)))
    return _id_switches(out)


def test_iou_matrix():
    m = iou_matrix([(0, 0, 10, 10)], [(5, 0, 15, 10), (20, 20, 30, 30)])
    assert abs(m[0, 0] - 1 / 3) < 1e-6 and m[0, 1] == 0


def test_ego_motion_keeps_ids_through_fast_yaw():
    with_ego, without = _run(True), _run(False)
    # measured: 3 vs 35 - the few left are gates out of the picture longer than the track buffer (new id, fine)
    assert with_ego <= 4, with_ego
    assert with_ego * 5 < without                 # 60 deg/s yaw: plain IoU matching loses the ids


def test_lost_track_is_recovered_with_same_id():
    tr = ByteTracker()
    a = tr.update([(100, 100, 200, 200)], [0.9])[0]
    tr.update([(100, 100, 200, 200)], [0.9])
    for _ in range(5):                            # gone for 5 frames
        tr.update([], [])
    b = tr.update([(104, 100, 204, 200)], [0.9])[0]
    assert a == b
