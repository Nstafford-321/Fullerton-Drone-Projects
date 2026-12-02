"""Hand-gesture recognition (MediaPipe landmarks -> Gesture) with debouncing.

Classifier uses distance ratios from the wrist, so it works with the hand
tilted or rotated, not just fingers-straight-up like a tip.y < pip.y check.
"""

import math
import os
import threading
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("GLOG_minloglevel", "3")

import cv2
import numpy as np

from . import config
from .types import Gesture

# finger: (tip, pip, mcp)
FINGERS = {"index": (8, 6, 5), "middle": (12, 10, 9), "ring": (16, 14, 13), "pinky": (20, 18, 17)}
HAND_CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
                    (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17),
                    (17, 18), (18, 19), (19, 20)]


def _d(a, b):
    return float(math.hypot(a[0] - b[0], a[1] - b[1]))


def finger_states(lm):
    """lm: (21, 2+) landmarks in any consistent units, image y pointing down.
    Returns (thumb, index, middle, ring, pinky) booleans and the palm size."""
    lm = np.asarray(lm, dtype=float)[:, :2]
    palm = max(_d(lm[0], lm[9]), 1e-6)
    states = []
    for tip, pip, mcp in FINGERS.values():
        r = _d(lm[0], lm[tip]) / max(_d(lm[0], lm[mcp]), 1e-6)
        states.append(r > 1.45 and _d(lm[0], lm[tip]) > _d(lm[0], lm[pip]))
    thumb = _d(lm[4], lm[9]) / palm > 0.75 and _d(lm[4], lm[0]) / palm > 0.8
    return (thumb, *states), palm


def classify(lm):
    """Landmarks -> Gesture."""
    lm = np.asarray(lm, dtype=float)[:, :2]
    (t, i, m, r, p), palm = finger_states(lm)

    if _d(lm[4], lm[8]) < 0.30 * palm and m and r and p:
        return Gesture.OK
    if i and m and r and p:
        return Gesture.OPEN_PALM if t else Gesture.FOUR
    if i and m and r and not p:
        return Gesture.THREE
    if i and m and not r and not p:
        return Gesture.PEACE
    if i and not m and not r and p:
        return Gesture.ROCK
    if i and not m and not r and not p:
        return Gesture.POINT
    if not (i or m or r or p):
        if t:
            v = lm[4] - lm[2]
            n = np.linalg.norm(v)
            if n > 0.45 * palm:
                if v[1] < -0.6 * n:
                    return Gesture.THUMBS_UP
                if v[1] > 0.6 * n:
                    return Gesture.THUMBS_DOWN
            return Gesture.NONE
        return Gesture.FIST
    return Gesture.NONE


def arms_up(keypoints, min_conf=0.5):
    """COCO-17 pose keypoints (17,3): both wrists above the head -> True."""
    if keypoints is None:
        return False
    k = np.asarray(keypoints)
    if k.shape[0] < 11:
        return False
    nose, lw, rw, ls, rs = k[0], k[9], k[10], k[5], k[6]
    if min(nose[2], lw[2], rw[2], ls[2], rs[2]) < min_conf:
        return False
    sw = abs(ls[0] - rs[0]) + 1e-6
    return lw[1] < nose[1] - 0.15 * sw and rw[1] < nose[1] - 0.15 * sw


# ====================================================================== learned classifiers
# MediaPipe's pre-trained gesture model (large training set, robust to angle / lighting) covers these;
# the rule classifier above covers THREE, FOUR and OK which it doesn't know.
MP_MAP = {"Closed_Fist": Gesture.FIST, "Open_Palm": Gesture.OPEN_PALM, "Pointing_Up": Gesture.POINT,
          "Thumb_Down": Gesture.THUMBS_DOWN, "Thumb_Up": Gesture.THUMBS_UP, "Victory": Gesture.PEACE,
          "ILoveYou": Gesture.ROCK}
RULE_ONLY = {Gesture.THREE, Gesture.FOUR, Gesture.OK}


def hand_features(lm, handed="Right"):
    """21 landmarks -> 42-D vector invariant to position, size, in-plane rotation and left/right hand."""
    p = np.asarray(lm, dtype=float)[:, :2].copy()
    p -= p[0]
    if handed.lower().startswith("l"):
        p[:, 0] = -p[:, 0]                        # mirror left hands onto right hands
    v = p[9]
    n = np.linalg.norm(v)
    if n < 1e-6:
        return None
    a = math.atan2(v[0], -v[1])                   # rotate so wrist -> middle knuckle points straight up
    c, s = math.cos(a), math.sin(a)
    R = np.array([[c, s], [-s, c]])
    p = (p @ R.T) / n
    return p.reshape(-1)


class PersonalGestureModel:
    """k-nearest-neighbour model trained on YOUR hands (gesture_trainer.py --record, or labelled video
    clips via tools/train_gestures_from_videos.py). Saved to config.GESTURE_USER_MODEL."""

    def __init__(self, path=None, k=7):
        self.path = path or config.GESTURE_USER_MODEL
        self.k = k
        self.X = None
        self.y = None
        self.reject = 1.0
        self.load()

    @property
    def ready(self):
        return self.X is not None and len(self.X) >= self.k * 2

    def load(self):
        if os.path.exists(self.path):
            d = np.load(self.path, allow_pickle=False)
            self.set(d["X"], [Gesture(s) for s in d["y"]])

    def set(self, X, y):
        self.X = np.asarray(X, float)
        self.y = list(y)
        if len(self.X) > self.k:
            # reject threshold: well beyond the typical distance between samples of the same gesture
            dists = []
            for i in range(min(len(self.X), 400)):
                same = [j for j in range(len(self.X)) if j != i and self.y[j] == self.y[i]]
                if same:
                    dists.append(np.min(np.linalg.norm(self.X[same] - self.X[i], axis=1)))
            self.reject = 3.0 * float(np.median(dists)) + 0.15 if dists else 1.0

    def save(self, X, y):
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        np.savez(self.path, X=np.asarray(X, float), y=np.array([g.value for g in y]))
        self.set(X, y)

    def predict(self, feat):
        """-> (Gesture, confidence 0..1) or (NONE, 0)."""
        if not self.ready or feat is None:
            return Gesture.NONE, 0.0
        d = np.linalg.norm(self.X - feat, axis=1)
        idx = np.argsort(d)[:self.k]
        if d[idx[0]] > self.reject:
            return Gesture.NONE, 0.0
        votes = {}
        for i in idx:
            votes[self.y[i]] = votes.get(self.y[i], 0) + 1.0 / (1e-3 + d[i])
        g = max(votes, key=votes.get)
        return g, votes[g] / sum(votes.values())


def fuse(rule_g, mp_g=None, mp_score=0.0, user=(Gesture.NONE, 0.0)):
    """Combine the three classifiers. Your personal model wins when confident; the rules own the
    gestures MediaPipe doesn't know (THREE / FOUR / OK); otherwise MediaPipe when it's sure."""
    ug, uc = user
    if ug != Gesture.NONE and uc >= config.GESTURE_USER_MIN_CONF:
        return ug
    if rule_g in RULE_ONLY:
        return rule_g
    if mp_g is not None and mp_g != Gesture.NONE and mp_score >= config.GESTURE_MP_MIN_SCORE:
        return mp_g
    return rule_g


OPENISH = {Gesture.OPEN_PALM, Gesture.FOUR}        # an open hand read as 4 when the thumb is tucked


def combine(hands):
    """Frame gesture from all hands seen: BOTH hands open (10 fingers, similar size = the same person, not a
    hand far in the background) = TEN (follow me); otherwise the biggest hand's gesture."""
    if not hands:
        return Gesture.NONE
    if len(hands) >= 2:
        a, b = hands[0], hands[1]                      # sorted biggest first
        if a["gesture"] in OPENISH and b["gesture"] in OPENISH and b["size"] >= 0.5 * a["size"] \
                and Gesture.OPEN_PALM in (a["gesture"], b["gesture"]):
            return Gesture.TEN
    return hands[0]["gesture"]


# ====================================================================== filter
class GestureFilter:
    """Turns a noisy per-frame gesture stream into clean one-shot events.

    A sliding-window majority vote (last `window` s) gives the 'stable' gesture;
    single-frame misreads can never become a candidate. A gesture fires once it
    has been stable for `hold` seconds (long_hold for committing gestures). The
    same gesture won't re-fire until the hand changes.
    """

    LONG = {Gesture.THUMBS_DOWN, Gesture.THUMBS_UP, Gesture.OK}     # land / lock / takeoff: hold longer

    def __init__(self, hold=None, long_hold=None, conf=None, cooldown=None, window=0.35):
        self.hold = config.GESTURE_HOLD_S if hold is None else hold
        self.long_hold = config.GESTURE_HOLD_LONG_S if long_hold is None else long_hold
        self.conf = config.GESTURE_CONFIDENCE if conf is None else conf
        self.cooldown = config.GESTURE_COOLDOWN_S if cooldown is None else cooldown
        self.window = window
        self.reset()

    def reset(self):
        self.cand = Gesture.NONE
        self.start = 0.0
        self.fired = None
        self.cool_until = 0.0
        self.last_raw = Gesture.NONE
        self.hist = []
        self.n_match = 0
        self.n_total = 0

    def required(self, g):
        return self.long_hold if g in self.LONG else self.hold

    def _stable(self):
        counts = {}
        for _, g in self.hist:
            counts[g] = counts.get(g, 0) + 1
        n = len(self.hist)
        best = max(counts, key=counts.get)
        if counts[best] / n >= 0.6:
            return best
        if self.cand != Gesture.NONE and counts.get(self.cand, 0) / n >= 0.35:
            return self.cand                     # hysteresis: keep a noisy-but-present gesture
        return Gesture.NONE

    def update(self, t, g):
        self.last_raw = g
        self.hist.append((t, g))
        while self.hist and self.hist[0][0] < t - self.window:
            self.hist.pop(0)
        stable = self._stable()
        if stable != self.cand:
            self.cand = stable
            self.start = t
            self.fired = None
            self.n_match = self.n_total = 0
        if self.cand == Gesture.NONE:
            return None
        self.n_total += 1
        self.n_match += g == self.cand
        # lowering one hand after BOTH HANDS (follow me) leaves an open palm - that must not read as STOP
        if self.cand == Gesture.TEN:
            self.ten_t = t                              # last time both hands were up
        if self.cand == Gesture.OPEN_PALM and t - getattr(self, "ten_t", -1e9) < 2.0:
            return None
        if (self.fired != self.cand and t >= self.cool_until
                and t - self.start >= self.required(self.cand)
                and self.n_match / max(self.n_total, 1) >= self.conf):
            self.fired = self.cand
            if self.cand == Gesture.TEN:
                self.ten_t = t
            self.cool_until = t + self.cooldown
            return self.cand
        return None

    def progress(self, t):
        """(candidate, 0..1) for the OSD hold bar."""
        if self.cand == Gesture.NONE or self.fired == self.cand:
            return self.cand, (1.0 if self.fired == self.cand and self.cand != Gesture.NONE else 0.0)
        return self.cand, min(1.0, (t - self.start) / self.required(self.cand))


# ====================================================================== mediapipe engine
class HandEngine:
    """MediaPipe hands. Uses the GestureRecognizer model (landmarks + a pre-trained gesture classifier)
    when available, else the plain HandLandmarker; each hand's gesture = fuse(rules, MediaPipe, personal)."""

    def __init__(self, num_hands=2, min_conf=0.5):
        import mediapipe as mp
        from mediapipe.tasks import python as mpp
        from mediapipe.tasks.python import vision
        self.mp = mp
        self.user = PersonalGestureModel()
        self.recognizer = False
        rec = config.GESTURE_RECOGNIZER_MODEL
        if config.GESTURE_USE_RECOGNIZER and not os.path.exists(rec):
            try:
                import urllib.request
                urllib.request.urlretrieve("https://storage.googleapis.com/mediapipe-models/gesture_recognizer/"
                                           "gesture_recognizer/float16/1/gesture_recognizer.task", rec)
            except Exception:
                pass
        if config.GESTURE_USE_RECOGNIZER and os.path.exists(rec):
            opts = vision.GestureRecognizerOptions(
                base_options=mpp.BaseOptions(model_asset_path=rec), num_hands=num_hands,
                min_hand_detection_confidence=min_conf, min_hand_presence_confidence=min_conf,
                min_tracking_confidence=min_conf)
            self.det = vision.GestureRecognizer.create_from_options(opts)
            self.recognizer = True
            return
        path = config.HAND_MODEL
        if not os.path.exists(path):
            import urllib.request
            url = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
                   "hand_landmarker/float16/1/hand_landmarker.task")
            urllib.request.urlretrieve(url, path)
        opts = vision.HandLandmarkerOptions(
            base_options=mpp.BaseOptions(model_asset_path=path),
            num_hands=num_hands,
            min_hand_detection_confidence=min_conf,
            min_hand_presence_confidence=min_conf,
            min_tracking_confidence=min_conf,
        )
        self.det = vision.HandLandmarker.create_from_options(opts)

    def process(self, bgr, roi=None):
        """Returns list of dicts: gesture, pts (21,2 px in full frame), handed, size."""
        H, W = bgr.shape[:2]
        ox = oy = 0
        img = bgr
        scale = 1.0
        if roi is not None:
            x1, y1, x2, y2 = [int(v) for v in roi]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(W, x2), min(H, y2)
            if x2 - x1 < 20 or y2 - y1 < 20:
                return []
            img = bgr[y1:y2, x1:x2]
            ox, oy = x1, y1
            long_side = max(img.shape[:2])
            if long_side < 480:
                scale = 480 / long_side
                img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
        rgb = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        mimg = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        res = self.det.recognize(mimg) if self.recognizer else self.det.detect(mimg)
        h, w = img.shape[:2]
        out = []
        for idx, hand in enumerate(res.hand_landmarks or []):
            pts = np.array([[lm.x * w / scale + ox, lm.y * h / scale + oy] for lm in hand])
            handed = res.handedness[idx][0].category_name if res.handedness else "?"
            size = float(np.ptp(pts[:, 0]) + np.ptp(pts[:, 1]))
            rule_g = classify(pts)
            mp_g, mp_s = None, 0.0
            if self.recognizer and res.gestures and idx < len(res.gestures) and res.gestures[idx]:
                top = res.gestures[idx][0]
                mp_g, mp_s = MP_MAP.get(top.category_name, Gesture.NONE), float(top.score)
            feat = hand_features(pts, handed)
            user = self.user.predict(feat)
            g = fuse(rule_g, mp_g, mp_s, user)
            out.append({"gesture": g, "pts": pts, "handed": handed, "size": size, "feat": feat,
                        "rule": rule_g, "mp": (mp_g, mp_s), "user": user})
        out.sort(key=lambda d: -d["size"])
        return out


def draw_hands(img, hands, color=(255, 255, 0)):
    for hd in hands:
        pts = hd["pts"].astype(int)
        for a, b in HAND_CONNECTIONS:
            cv2.line(img, tuple(pts[a]), tuple(pts[b]), color, 2, cv2.LINE_AA)
        for p in pts:
            cv2.circle(img, tuple(p), 3, (255, 255, 255), -1, cv2.LINE_AA)
        x, y = pts[:, 0].min(), pts[:, 1].min()
        from .osd import outlined
        outlined(img, hd["gesture"].value, (int(x), max(15, int(y) - 8)), 0.6, color, 2)


# ====================================================================== sources
class _Latest:
    def __init__(self):
        self.lock = threading.Lock()
        self.gesture = Gesture.NONE
        self.hands = []
        self.preview = None
        self.frame = None
        self.t = 0.0
        self.fps = 0.0
        self.seq = 0


class NullGestureSource:
    name = "none"

    def start(self):
        pass

    def submit(self, frame, roi=None):
        pass

    def latest(self):
        return Gesture.NONE, [], None, 0.0, 0

    def stop(self):
        pass

    fps = 0.0


class WebcamGestureSource:
    """Laptop webcam in its own thread. Operator stands behind / beside the drone."""
    name = "webcam"

    def __init__(self, index=config.WEBCAM_INDEX, log=print):
        self.index = index
        self.log = log
        self._l = _Latest()
        self._stop = threading.Event()
        self.ok = False

    @property
    def fps(self):
        return self._l.fps

    def start(self):
        threading.Thread(target=self._run, daemon=True, name="webcam-gestures").start()

    def submit(self, frame, roi=None):
        pass

    def _run(self):
        cap = cv2.VideoCapture(self.index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            self.log(f"[gestures] webcam {self.index} not available - gestures disabled (use number keys)")
            return
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        engine = HandEngine()
        self.ok = True
        self.log(f"[gestures] webcam {self.index} running")
        last = time.time()
        while not self._stop.is_set():
            ok, img = cap.read()
            if not ok:
                time.sleep(0.05)
                continue
            img = cv2.flip(img, 1)
            try:
                hands = engine.process(img)
            except RuntimeError:
                break                                  # interpreter shutting down
            if self._stop.is_set():
                break
            prev = img.copy()
            draw_hands(prev, hands)
            now = time.time()
            with self._l.lock:
                self._l.gesture = combine(hands)
                self._l.hands = []
                self._l.frame = prev
                self._l.preview = cv2.resize(prev, (240, 180))
                self._l.t = now
                self._l.fps = 0.9 * self._l.fps + 0.1 / max(now - last, 1e-3)
                self._l.seq += 1
            last = now
        cap.release()

    def latest(self):
        with self._l.lock:
            return self._l.gesture, self._l.hands, self._l.preview, self._l.t, self._l.seq

    def latest_frame(self):
        """Full-size annotated laptop-camera frame (ground-station view), or None."""
        with self._l.lock:
            return self._l.frame

    def stop(self):
        self._stop.set()


class FrameGestureSource:
    """Runs hand detection on drone-camera frames (optionally inside an ROI around the target person)."""
    name = "drone"

    def __init__(self, log=print):
        self.log = log
        self._l = _Latest()
        self._stop = threading.Event()
        self._in = None
        self._in_lock = threading.Lock()
        self._evt = threading.Event()

    @property
    def fps(self):
        return self._l.fps

    def start(self):
        threading.Thread(target=self._run, daemon=True, name="drone-gestures").start()

    def submit(self, frame, roi=None):
        with self._in_lock:
            self._in = (frame, roi, time.time())
        self._evt.set()

    def _run(self):
        engine = HandEngine()
        self.log("[gestures] drone-camera hand tracking running")
        last = time.time()
        while not self._stop.is_set():
            if not self._evt.wait(0.2):
                continue
            self._evt.clear()
            with self._in_lock:
                item = self._in
            if item is None:
                continue
            frame, roi, t_in = item
            try:
                hands = engine.process(frame, roi)
            except RuntimeError:
                break                                  # interpreter shutting down
            now = time.time()
            with self._l.lock:
                self._l.gesture = combine(hands)
                self._l.hands = hands
                self._l.t = t_in
                self._l.fps = 0.9 * self._l.fps + 0.1 / max(now - last, 1e-3)
                self._l.seq += 1
            last = now

    def latest(self):
        with self._l.lock:
            return self._l.gesture, self._l.hands, None, self._l.t, self._l.seq

    def stop(self):
        self._stop.set()
        self._evt.set()


def make_gesture_source(kind, log=print):
    if kind == "webcam":
        return WebcamGestureSource(log=log)
    if kind == "drone":
        return FrameGestureSource(log=log)
    return NullGestureSource()
