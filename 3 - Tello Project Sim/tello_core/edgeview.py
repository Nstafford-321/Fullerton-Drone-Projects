"""EDGES view - what the gate vision sees, to tell GATES from everything else.

The camera picture dimmed, the edge map (Canny) in cyan, every gate the RACER is using outlined in green (its current
target in gold, with gate number + distance; the outer frame dotted when the 8-corner pose uses it), and every
square-ish shape the finder TURNED DOWN outlined in red with the reason:
  "flat (floor)"                   top / bottom edges of different widths -> a square lying on the floor
  "inside a gate (floor / wall)"   a patch bounded by a gate's own edges (floor grid seen through an opening)
  "not upright"                    sides not vertical (posters, tiles, perspective junk)
  "door (flat, not turned)"        a narrow shape with equal sides: a door / window facing us, not a turned gate
  "solid board (no see-through)"   the 'opening' is one flat colour: a board / poster
Runs its own finder only while the view is on (for the turned-down shapes; no cost otherwise). Toggle: EDGES chip on
the FLIGHT HUB rail or ';'.
"""

import cv2
import numpy as np

from .detection import GateFinder, gate_pose, order_quad
from .osd import text

_finder = None
GREEN, GOLD, RED, CYAN, TEAL = (60, 230, 60), (60, 200, 255), (60, 60, 235), (255, 220, 60), (200, 200, 90)


def _dotted(img, q, col):
    for a, b in zip(q, np.roll(q, -1, axis=0)):
        n = max(2, int(np.hypot(*(b - a)) / 9))
        for k in range(0, n, 2):
            p0 = a + (b - a) * k / n
            p1 = a + (b - a) * min(k + 1, n) / n
            cv2.line(img, tuple(int(v) for v in p0), tuple(int(v) for v in p1), col, 2, cv2.LINE_AA)


def _free(box, used):
    """A label box that doesn't overlap the ones already placed."""
    x1, y1, x2, y2 = box
    return all(x2 < u1 or x1 > u2 or y2 < v1 or y1 > v2 for u1, v1, u2, v2 in used)


DEPTH_MAX_CM = 1000.0


def _depth_colours(depth, shape):
    """Depth (cm, any resolution) -> BGR per pixel of the frame: near red -> yellow -> green -> far blue (0 = none)."""
    d = cv2.resize(np.asarray(depth, np.float32), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    k = np.clip(d / DEPTH_MAX_CM, 0, 1)
    v = (255 * (1 - k)).astype(np.uint8)                       # near = high
    col = cv2.applyColorMap(v, cv2.COLORMAP_TURBO)             # turbo: high = red, low = blue
    col[d <= 0] = CYAN                                          # no depth there (sky / out of range): plain edges
    return col


def render(frame, dets=None, target_id=None, pitch=0.0, depth=None):
    """dets: the racer's own gate detections (None = this view's finder's); target_id: the racer's target track;
    depth: the latest depth map (cm) - edges are then coloured by distance (near red, far blue)."""
    global _finder
    if _finder is None:
        _finder = GateFinder()
        _finder.keep_rejects = True
    own = _finder.detect(frame)
    dets = own if dets is None else dets
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    out = (cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR) * 0.35).astype(np.uint8)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 40, 110)
    on = edges > 0
    if depth is not None and np.size(depth) > 0:
        try:
            out[on] = _depth_colours(depth, out.shape)[on]     # edges coloured by DEPTH: what's near pops out
        except cv2.error:
            out[on] = CYAN
            depth = None
    else:
        out[on] = CYAN
    used = []
    gate_boxes = []
    for d in dets:
        if d.keypoints is None:
            continue
        q = order_quad(np.asarray(d.keypoints, float))
        gate_boxes.append((q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()))
        tgt = target_id is not None and d.track_id == target_id
        col = GOLD if tgt else GREEN
        if getattr(d, "outer", None) is not None:
            _dotted(out, order_quad(np.asarray(d.outer, float)), TEAL)        # 8-corner pose: outer frame too
        cv2.polylines(out, [q.astype(np.int32)], True, col, 3 if tgt else 2, cv2.LINE_AA)
        try:
            dist = f"  {gate_pose(d, pitch).dist / 100:.1f} m"
        except Exception:  # bearing-only detections have no full pose
            dist = ""
        lab = ("TARGET" if tgt else "GATE") + dist
        x, y = int(q[:, 0].min()), int(q[:, 1].min()) - 10
        text(out, lab, (x, max(18, y)), 0.55, col, 2)
        used.append((x, max(18, y) - 18, x + 11 * len(lab), max(18, y) + 4))
    rejects = getattr(_finder, "rejects", [])
    for q, why in rejects[:25]:
        q = order_quad(np.asarray(q, float))
        b = (q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max())
        # a reject that IS a gate the racer uses (same outline, other pass) isn't worth a red box over the green one
        if any(abs(b[0] - g[0]) + abs(b[1] - g[1]) + abs(b[2] - g[2]) + abs(b[3] - g[3]) < 24 for g in gate_boxes):
            continue
        cv2.polylines(out, [q.astype(np.int32)], True, RED, 2, cv2.LINE_AA)
        x, y = int(b[0]), int(b[3]) + 16
        box = (x, y - 13, x + 8 * len(why), y + 3)
        if _free(box, used):                                  # labels never pile up on top of each other
            text(out, why, (x, y), 0.42, (110, 110, 255), 1)
            used.append(box)
    H, W = out.shape[:2]
    legend = [("edges" if depth is None else "edges by depth", CYAN), ("gate", GREEN), ("target", GOLD), ("outer frame", TEAL),
              (f"turned down ({len(rejects)})", (110, 110, 255))]
    x, y0 = 12, 146                                           # top-left, under the status pill (clear of the race bar)
    cv2.rectangle(out, (x - 6, y0 - 4), (x + 150, y0 + 22 * len(legend) + 2), (20, 20, 20), -1)
    for k, (lab, col) in enumerate(legend):
        y = y0 + 22 * k
        cv2.rectangle(out, (x, y + 3), (x + 12, y + 15), col, -1)
        text(out, lab, (x + 20, y + 15), 0.45, (235, 235, 235), 1)
    if depth is not None:                                     # depth scale: 0 m (red) ... 10 m (blue)
        yb = y0 + 22 * len(legend) + 8
        bar = cv2.applyColorMap(np.linspace(255, 0, 140).astype(np.uint8).reshape(1, -1), cv2.COLORMAP_TURBO)
        out[yb:yb + 10, x:x + 140] = cv2.resize(bar, (140, 10), interpolation=cv2.INTER_NEAREST)
        text(out, "0 m", (x, yb + 26), 0.4, (235, 235, 235), 1)
        text(out, f"{DEPTH_MAX_CM / 100:.0f} m", (x + 112, yb + 26), 0.4, (235, 235, 235), 1)
    return out
