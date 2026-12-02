"""ByteTrack for a camera that FLIES (gates, any boxes) - numpy only.

ByteTrack (Zhang et al. 2022): associate EVERY detection box, not just confident ones -
  1. predict each track with a constant-velocity Kalman filter (centre x / y, aspect, height + velocities)
  2. first pass: high-confidence boxes <-> tracks by IoU
  3. second pass: the LOW-confidence boxes <-> tracks still unmatched (a gate half out of the picture, motion blur,
     a partly hidden person keeps its id instead of being dropped)
  4. unmatched tracks stay 'lost' for `buffer` frames (re-found with the same id); unmatched confident boxes start
     new tracks.
On a drone the CAMERA moves: yawing 60 deg/s slides everything ~1000 px/s sideways and plain IoU matching loses every
id. predict() takes the drone's own yaw / pitch change since the last frame and shifts the predictions by it (ego-
motion compensation - what BoT-SORT's GMC does with optical flow, here straight from the IMU, for free).

  tr = ByteTracker()
  ids = tr.update(boxes, scores, dyaw_deg=..., dpitch_deg=...)   # -> track id per box (-1 = not tracked yet)
"""

import math

import numpy as np

from . import config


def iou_matrix(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    a, b = np.asarray(a, float), np.asarray(b, float)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + ab[None, :] - inter, 1e-9)


def greedy_match(cost_iou, thresh):
    """Highest-IoU pairs first (few objects per frame: as good as Hungarian here, no scipy)."""
    pairs = []
    if cost_iou.size == 0:
        return pairs, list(range(cost_iou.shape[0])), list(range(cost_iou.shape[1]))
    used_r, used_c = set(), set()
    order = np.dstack(np.unravel_index(np.argsort(-cost_iou, axis=None), cost_iou.shape))[0]
    for r, c in order:
        if cost_iou[r, c] < thresh:
            break
        if r in used_r or c in used_c:
            continue
        used_r.add(r)
        used_c.add(c)
        pairs.append((int(r), int(c)))
    return pairs, [r for r in range(cost_iou.shape[0]) if r not in used_r], \
        [c for c in range(cost_iou.shape[1]) if c not in used_c]


class _KF:
    """Constant-velocity Kalman filter on (cx, cy, a, h) - the ByteTrack / SORT box model."""
    _F = np.eye(8)
    _F[:4, 4:] = np.eye(4)
    _H = np.eye(4, 8)

    def __init__(self, box):
        x1, y1, x2, y2 = box
        w, h = x2 - x1, y2 - y1
        self.x = np.array([x1 + w / 2, y1 + h / 2, w / max(h, 1e-6), h, 0, 0, 0, 0], float)
        s = max(h, 1.0)
        self.P = np.diag([(0.1 * s) ** 2, (0.1 * s) ** 2, 1e-2, (0.1 * s) ** 2,
                          (0.5 * s) ** 2, (0.5 * s) ** 2, 1e-4, (0.5 * s) ** 2])

    def predict(self, dx=0.0, dy=0.0):
        h = max(self.x[3], 1.0)
        q = np.diag([(0.05 * h) ** 2, (0.05 * h) ** 2, 1e-4, (0.05 * h) ** 2,
                     (0.02 * h) ** 2, (0.02 * h) ** 2, 1e-6, (0.02 * h) ** 2])
        self.x = self._F @ self.x
        self.x[0] += dx                                     # ego-motion: the whole picture slid this far
        self.x[1] += dy
        self.P = self._F @ self.P @ self._F.T + q

    def update(self, box):
        x1, y1, x2, y2 = box
        w, h = x2 - x1, y2 - y1
        z = np.array([x1 + w / 2, y1 + h / 2, w / max(h, 1e-6), h])
        r = np.diag([(0.05 * h) ** 2, (0.05 * h) ** 2, 1e-2, (0.05 * h) ** 2])
        S = self._H @ self.P @ self._H.T + r
        K = self.P @ self._H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (z - self._H @ self.x)
        self.P = (np.eye(8) - K @ self._H) @ self.P

    def box(self):
        cx, cy, a, h = self.x[:4]
        w = a * h
        return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


class ByteTracker:
    def __init__(self, high=None, low=None, new=None, match=None, buffer=None, first_id=10001):
        self.high = config.BT_HIGH if high is None else high
        self.low = config.BT_LOW if low is None else low
        self.new = config.BT_NEW if new is None else new
        self.match = config.BT_MATCH_IOU if match is None else match
        self.buffer = config.BT_BUFFER if buffer is None else buffer
        self.tracks = []                                    # {"id", "kf", "hits", "lost"}
        self._next = first_id
        self.fx = (config.FRAME_W / 2) / math.tan(math.radians(config.HFOV_DEG / 2))
        self.fy = (config.FRAME_H / 2) / math.tan(math.radians(config.VFOV_DEG / 2))

    def update(self, boxes, scores, dyaw_deg=0.0, dpitch_deg=0.0):
        """boxes: [(x1, y1, x2, y2)], scores: [conf]. dyaw / dpitch: the DRONE's turn since the last call (deg,
        yaw right +, nose down +). Returns a track id per box (-1 = low-confidence box not attached to a track)."""
        dx = -math.tan(math.radians(dyaw_deg)) * self.fx            # turning right: everything slides left
        dy = -math.tan(math.radians(dpitch_deg)) * self.fy          # nose down: the camera looks lower, boxes go up
        for t in self.tracks:
            t["kf"].predict(dx, dy)
        boxes = [tuple(map(float, b)) for b in boxes]
        scores = [float(s) for s in scores]
        ids = [-1] * len(boxes)
        hi = [i for i, s in enumerate(scores) if s >= self.high]
        lo = [i for i, s in enumerate(scores) if self.low <= s < self.high]
        active = [t for t in self.tracks]
        pred = [t["kf"].box() for t in active]
        # 1) confident boxes <-> all tracks
        m, un_t, un_d = greedy_match(iou_matrix(pred, [boxes[i] for i in hi]), 1 - self.match)
        for ti, di in m:
            self._hit(active[ti], boxes[hi[di]])
            ids[hi[di]] = active[ti]["id"]
        # 2) low-confidence boxes <-> tracks left over (only ones seen recently: no resurrecting old ids from junk)
        rest = [active[i] for i in un_t if active[i]["lost"] <= 2]
        m2, _, _ = greedy_match(iou_matrix([t["kf"].box() for t in rest], [boxes[i] for i in lo]), 0.5)
        matched = {id(active[ti]) for ti, _ in m}
        for ti, di in m2:
            self._hit(rest[ti], boxes[lo[di]])
            ids[lo[di]] = rest[ti]["id"]
            matched.add(id(rest[ti]))
        # 3) new tracks from confident leftovers; age the unmatched
        for di in un_d:
            i = hi[di]
            if scores[i] >= self.new:
                t = {"id": self._next, "kf": _KF(boxes[i]), "hits": 1, "lost": 0}
                self._next += 1
                self.tracks.append(t)
                ids[i] = t["id"]
        for t in active:                                    # (tracks born this frame aren't in `active`)
            if id(t) not in matched:
                t["lost"] += 1
        self.tracks = [t for t in self.tracks if t["lost"] <= self.buffer]
        return ids

    @staticmethod
    def _hit(t, box):
        t["kf"].update(box)
        t["hits"] += 1
        t["lost"] = 0
