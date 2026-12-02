"""What the drone SAW: every object the detector tracked (YOLO + tracker IDs), where it was in the room, kept as a log
and used while flying.

  in flight   - each tracked object: class, first / last seen, frames, best confidence, its place in the room (bearing
                + distance from its known size), its best snapshot. Things that stay put (chair, table, bag...) become
                OBSTACLES in the avoidance memory - remembered when they leave the camera's view.
              - a gate-finder outline sitting on a TV / laptop / picture / book / door-like object is NOT a gate: the
                edge finder's look-alikes are thrown out at once (not_gates) and saved as HARD NEGATIVES for training.
  after       - DATA/Learning/Seen/<flight>/seen.jsonl + snapshots; DATA/Learning/Not Gates/<flight>/ (frames + the
                boxes that fooled the gate finder). learned_not_gate_classes() reads them back: an object class that
                fooled the finder 3+ times in past flights joins the not-a-gate list for the next flight.

Nicholas Stafford, developed with Claude Code.
"""
import collections
import glob
import json
import math
import os
import time

import cv2
import numpy as np

from . import config
from .detection import estimate_distance, px_to_deg_x

MOVING = {"person", "dog", "cat", "bird", "horse", "sports ball", "frisbee", "kite"}


class SeenLog:
    def __init__(self, log=print):
        self.log = log
        self.tracks = {}
        self.start = time.strftime("%Y-%m-%d %H-%M-%S")
        self.n_not_gates = 0
        self._ng_t = 0.0

    # ------------------------------------------------ in flight
    def update(self, t, dets, frame, odom, cam_h=None, pitch=0.0):
        """New tracked detections for a frame (the drone's pose at that frame)."""
        h = math.radians(odom.heading)
        for d in dets:
            if d.track_id is None or d.track_id < 0 or d.cls == "gate" or d.conf < config.SEEN_MIN_CONF:
                continue
            dist = estimate_distance(d, cam_h, pitch)
            x1, y1, x2, y2 = d.box
            brg = math.radians(px_to_deg_x((x1 + x2) / 2 - config.FRAME_W / 2))
            pos = None
            if dist is not None and 20 < dist < config.SEEN_MAX_DIST_CM:
                pos = np.array([odom.x + dist * math.cos(h + brg), odom.y + dist * math.sin(h + brg)])
            key = (d.cls, int(d.track_id))
            tr = self.tracks.get(key)
            if tr is None:
                tr = self.tracks[key] = {"cls": d.cls, "id": int(d.track_id), "first": t, "n": 0, "conf": 0.0,
                                         "pos": None, "spread": 0.0, "crop": None, "dist": dist}
            tr["last"], tr["n"] = t, tr["n"] + 1
            if pos is not None:
                if tr["pos"] is None:
                    tr["pos"] = pos
                else:
                    tr["spread"] = 0.8 * tr["spread"] + 0.2 * float(np.linalg.norm(pos - tr["pos"]))
                    tr["pos"] = 0.85 * tr["pos"] + 0.15 * pos
                tr["dist"] = dist
            if d.conf > tr["conf"] and frame is not None:
                tr["conf"] = float(d.conf)
                xa, ya, xb, yb = (int(max(0, v)) for v in (x1, y1, x2, y2))
                c = frame[ya:yb, xa:xb]
                if c.size:
                    s = 96.0 / max(c.shape[:2])
                    tr["crop"] = cv2.resize(c, (max(1, int(c.shape[1] * s)), max(1, int(c.shape[0] * s))))

    def static_obstacles(self, t):
        """Things that stay put, seen recently: [(x, y, radius cm, class)] for the avoidance memory."""
        out = []
        for tr in self.tracks.values():
            if (tr["cls"] in MOVING or tr["pos"] is None or tr["n"] < config.SEEN_STATIC_FRAMES
                    or t - tr["last"] > config.SEEN_STATIC_KEEP_S or tr["spread"] > config.SEEN_STATIC_SPREAD_CM):
                continue
            w = config.OBJECT_SIZES_CM.get(tr["cls"], config.DEFAULT_OBJECT_SIZE)[1]
            out.append((float(tr["pos"][0]), float(tr["pos"][1]), max(20.0, 0.5 * float(w)), tr["cls"]))
        return out

    @staticmethod
    def obstacle_points(objs):
        """Ring points round each object (x, y) for the avoidance memory."""
        pts = []
        for x, y, r, _ in objs:
            for a in np.linspace(0, 2 * math.pi, 12, endpoint=False):
                pts.append((x + r * math.cos(a), y + r * math.sin(a)))
            pts.append((x, y))
        return np.array(pts, float).reshape(-1, 2)

    def not_gates(self, gate_dets, obj_dets, frame=None, classes=None):
        """Gate-finder outlines that sit ON a known non-gate object (TV, laptop, picture...) -> dropped; the frame is
        saved as a hard negative for the gate model. Returns the gates to keep."""
        classes = classes if classes is not None else set(config.NOT_GATE_CLASSES)
        objs = [o for o in obj_dets if o.cls in classes and o.conf >= config.SEEN_MIN_CONF]
        if not objs or not gate_dets:
            return gate_dets
        keep, dropped = [], []
        for g in gate_dets:
            hit = next((o for o in objs if _overlap(g.box, o.box) > config.NOT_GATE_OVERLAP), None)
            (dropped if hit is not None else keep).append((g, hit))
        if dropped:
            self.n_not_gates += len(dropped)
            if frame is not None and time.time() - self._ng_t > 1.0:
                self._ng_t = time.time()
                self._save_not_gate(frame, dropped)
        return [g for g, _ in keep]

    def record_lookalike(self, gate_det, obj_dets, frame=None):
        """The depth check threw out a gate outline (a flat square - nothing seen through it): note WHAT it was (the
        object under it, any class) - a class that does this again and again joins the not-a-gate list next flight."""
        hit = max(obj_dets or [], key=lambda o: _overlap(gate_det.box, o.box), default=None)
        if hit is not None and _overlap(gate_det.box, hit.box) <= config.NOT_GATE_OVERLAP:
            hit = None
        if frame is not None and time.time() - self._ng_t > 1.0:
            self._ng_t = time.time()
            self._save_not_gate(frame, [(gate_det, hit)])

    def _save_not_gate(self, frame, dropped):
        from . import paths
        d = os.path.join(paths.learning(), "Not Gates", self.start)
        try:
            os.makedirs(d, exist_ok=True)
            name = f"ng{int(time.time() * 1000) % 100000000:08d}.jpg"
            cv2.imwrite(os.path.join(d, name), frame)
            with open(os.path.join(d, "index.jsonl"), "a", encoding="utf-8") as fh:
                fh.write(json.dumps({"file": name, "t": time.time(),
                                     "boxes": [{"gate_box": [round(v, 1) for v in g.box],
                                                "was": o.cls if o is not None else None} for g, o in dropped]}) + "\n")
        except OSError:
            pass

    # ------------------------------------------------ after the flight
    def summary(self):
        c = collections.Counter(tr["cls"] for tr in self.tracks.values() if tr["n"] >= config.SEEN_MIN_FRAMES)
        return ", ".join(f"{n} {k}" for k, n in c.most_common(8))

    def save(self, log=None):
        """DATA/Learning/Seen/<flight>/seen.jsonl + the best snapshot of each object."""
        log = log or self.log
        good = [tr for tr in self.tracks.values() if tr["n"] >= config.SEEN_MIN_FRAMES]
        if not good:
            return None
        from . import paths
        d = os.path.join(paths.learning(), "Seen", self.start)
        try:
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, "seen.jsonl"), "w", encoding="utf-8") as fh:
                for tr in sorted(good, key=lambda r: r["first"]):
                    snap = None
                    if tr["crop"] is not None:
                        snap = f"{tr['cls'].replace(' ', '_')}_{tr['id']}.jpg"
                        cv2.imwrite(os.path.join(d, snap), tr["crop"])
                    fh.write(json.dumps({
                        "class": tr["cls"], "track": tr["id"], "first": round(tr["first"], 2),
                        "last": round(tr["last"], 2), "frames": tr["n"], "conf": round(tr["conf"], 2),
                        "x": None if tr["pos"] is None else round(float(tr["pos"][0])),
                        "y": None if tr["pos"] is None else round(float(tr["pos"][1])),
                        "static": tr["cls"] not in MOVING and tr["spread"] <= config.SEEN_STATIC_SPREAD_CM,
                        "snapshot": snap}) + "\n")
        except OSError as e:
            log(f"[seen] log not saved ({e})")
            return None
        log(f"[seen] this flight saw: {self.summary()}" + (f" | {self.n_not_gates} gate look-alikes thrown out"
                                                           if self.n_not_gates else "") + f" -> {d}")
        return d


def _overlap(a, b):
    """Share of box a covered by box b."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    return ix * iy / area


def learned_not_gate_classes(log=None):
    """LEARNING FROM THE LOGS: object classes that fooled the gate finder 3+ times in past flights join the defaults."""
    from . import paths
    c = collections.Counter()
    for f in glob.glob(os.path.join(paths.learning(), "Not Gates", "*", "index.jsonl")):
        try:
            with open(f, encoding="utf-8") as fh:
                for line in fh:
                    for b in json.loads(line).get("boxes", []):
                        c[b.get("was")] += 1
        except (OSError, ValueError):
            continue
    learned = {k for k, n in c.items() if k and n >= 3}
    if log and c:
        log("[seen] gate look-alikes in past flights: " + ", ".join(f"{k} x{n}" for k, n in c.most_common(5)))
    return set(config.NOT_GATE_CLASSES) | learned
