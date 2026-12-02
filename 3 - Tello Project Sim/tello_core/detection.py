"""Object detection: YOLO (threaded, with ByteTrack IDs), sim ground truth, colour gates,
plus pinhole distance estimates from known object sizes."""

import math
import threading
import time

import cv2
import numpy as np

from . import config
from .types import Detection

FX = (config.FRAME_W / 2) / math.tan(math.radians(config.HFOV_DEG / 2))
FY = (config.FRAME_H / 2) / math.tan(math.radians(config.VFOV_DEG / 2))


def px_to_deg_x(px_offset):
    return math.degrees(math.atan2(px_offset, FX))


def px_to_deg_y(px_offset):
    return math.degrees(math.atan2(px_offset, FY))


def elevation_deg(y_px, pitch=0.0):
    """Angle of an image row above the horizontal (deg). The Tello camera tilts with the drone, so
    the reported pitch is added back (nose-down pitch is negative with PITCH_SIGN = +1)."""
    return math.degrees(math.atan2(config.FRAME_H / 2 - y_px, FY)) + cam_pitch(pitch)


def estimate_distance(det, cam_h=None, pitch=0.0, W=config.FRAME_W, H=config.FRAME_H):
    """Distance (cm) from the camera to the object, or None if it can't be estimated.

    People: shoulder->hip length from pose keypoints (doesn't change when they turn sideways, unlike
    box width), else full box height. If the feet are cut off by the frame, the camera height
    (drone altitude) + the angle to the top of the head gives another estimate and the SMALLER
    (safer) one is used - box width alone overestimates a side-on person by ~1.6x."""
    real_h, real_w = config.OBJECT_SIZES_CM.get(det.cls, config.DEFAULT_OBJECT_SIZE)
    x1, y1, x2, y2 = det.box
    edge = 3
    clip_top, clip_bot = y1 <= edge, y2 >= H - edge
    clip_v = clip_top or clip_bot
    clip_h = x1 <= edge or x2 >= W - edge
    if det.cls == "person" and det.keypoints is not None:
        k = np.asarray(det.keypoints)
        if k.shape[0] >= 13 and min(k[5, 2], k[6, 2], k[11, 2], k[12, 2]) > 0.5:
            torso = abs((k[11, 1] + k[12, 1]) / 2 - (k[5, 1] + k[6, 1]) / 2)
            if torso > 10:
                return FY * config.PERSON_TORSO_CM / torso
    if not clip_v and det.h > 4:
        return FY * real_h / det.h
    cands = []
    if not clip_h and det.w > 4:
        cands.append(FX * real_w / det.w)
    if det.cls == "person" and cam_h is not None and cam_h > 20:
        if clip_bot and not clip_top:
            up = elevation_deg(y1, pitch)                     # head top above the camera
            if up > 3 and real_h - cam_h > 15:
                cands.append((real_h - cam_h) / math.tan(math.radians(up)))
        elif clip_top and not clip_bot:
            down = -elevation_deg(y2, pitch)                  # feet below the camera
            if down > 3:
                cands.append(cam_h / math.tan(math.radians(down)))
    if clip_bot and not clip_top and det.h > 4:
        cands.append(FY * real_h / det.h)                     # upper bound: the visible part is shorter
    return min(cands) if cands else None


# ====================================================================== YOLO
def _tracker_cfg():
    """config.PERSON_TRACKER (project trackers/*.yaml, drone-tuned) if it exists, else ultralytics' ByteTrack."""
    import os
    p = config.PERSON_TRACKER
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    full = p if os.path.isabs(p) else os.path.join(root, p)
    return full if os.path.exists(full) else "bytetrack.yaml"


class YoloDetector:
    """Runs YOLO + a multi-object tracker (BoT-SORT with camera-motion compensation by default - the camera
    flies - or ByteTrack) on the newest submitted frame in a worker thread."""

    def __init__(self, model_path=config.YOLO_MODEL, classes=None, log=print):
        self.model_path = model_path
        self.classes = classes
        self.log = log
        self._lock = threading.Lock()
        self._in = None
        self._evt = threading.Event()
        self._stop = threading.Event()
        self._dets = []
        self._fid = -1
        self.fps = 0.0
        self.ready = False
        self.names = {}

    def start(self):
        threading.Thread(target=self._run, daemon=True, name="yolo").start()

    def submit(self, frame, fid):
        with self._lock:
            self._in = (frame, fid)
        self._evt.set()

    def _run(self):
        from ultralytics import YOLO
        self.log(f"[yolo] loading {self.model_path} ...")
        open_vocab = "yoloe" in str(self.model_path).lower()
        if open_vocab:                                         # YOLOE prompt-free: thousands of object names
            from ultralytics import YOLOE
            model = YOLOE(self.model_path)
        else:
            model = YOLO(self.model_path)
        self.names = model.names
        keep = {n.lower() for n in config.OPEN_VOCAB_TARGETS} | {"person"} if open_vocab else None
        model.predict(np.zeros((config.FRAME_H, config.FRAME_W, 3), np.uint8), imgsz=config.YOLO_IMGSZ, verbose=False)
        self.ready = True
        self.log("[yolo] ready")
        last = time.time()
        while not self._stop.is_set():
            if not self._evt.wait(0.2):
                continue
            self._evt.clear()
            with self._lock:
                item = self._in
            if item is None:
                continue
            frame, fid = item
            try:
                res = model.track(frame, persist=True, conf=config.YOLO_CONF, imgsz=config.YOLO_IMGSZ,
                                  classes=self.classes, verbose=False, tracker=_tracker_cfg())[0]
            except Exception as e:
                self.log(f"[yolo] track failed ({e}); falling back to predict")
                res = model.predict(frame, conf=config.YOLO_CONF, imgsz=config.YOLO_IMGSZ,
                                    classes=self.classes, verbose=False)[0]
            dets = []
            boxes = res.boxes
            kps = getattr(res, "keypoints", None)
            kdata = kps.data.cpu().numpy() if kps is not None and kps.data is not None else None
            for i in range(len(boxes)):
                b = boxes[i]
                if keep is not None and self.names[int(b.cls[0])].lower() not in keep:
                    continue                                   # open vocabulary: only the target list
                tid = int(b.id[0]) if b.id is not None else -1
                dets.append(Detection(
                    cls=self.names[int(b.cls[0])], conf=float(b.conf[0]),
                    box=tuple(float(v) for v in b.xyxy[0]), track_id=tid,
                    keypoints=kdata[i] if kdata is not None and i < len(kdata) else None))
            now = time.time()
            with self._lock:
                self._dets = dets
                self._fid = fid
            self.fps = 0.9 * self.fps + 0.1 / max(now - last, 1e-3)
            last = now

    def latest(self):
        with self._lock:
            return list(self._dets), self._fid

    def stop(self):
        self._stop.set()
        self._evt.set()


class SimDetector:
    """Ground-truth detections from the simulator (with noise / dropouts / latency)."""

    def __init__(self, drone, persons_only=False):
        self.drone = drone
        self.persons_only = persons_only      # mimic the pose model (people only) vs the full detector
        self.fps = 30.0
        self.ready = True
        self._dets = []
        self._fid = -1

    def start(self):
        pass

    def submit(self, frame, fid):
        d = self.drone.detections()
        self._dets = [x for x in d if x.cls == "person"] if self.persons_only else d
        self._fid = fid

    def latest(self):
        return list(self._dets), self._fid

    def stop(self):
        pass


class NullDetector:
    fps = 0.0
    ready = True

    def start(self):
        pass

    def submit(self, frame, fid):
        pass

    def latest(self):
        return [], -1

    def stop(self):
        pass


# ====================================================================== gates
K_CAM = np.array([[FX, 0, config.FRAME_W / 2], [0, FY, config.FRAME_H / 2], [0, 0, 1]], np.float64)


_KERNELS = {}


def _round_kernel(k):
    if k not in _KERNELS:
        _KERNELS[k] = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(k), int(k)))
    return _KERNELS[k]


def order_quad(q):
    """4 image points -> TL, TR, BR, BL (gates stand upright, so top/bottom split by y works)."""
    q = np.asarray(q, np.float64).reshape(-1, 2)
    top = q[np.argsort(q[:, 1])[:2]]
    bot = q[np.argsort(q[:, 1])[2:]]
    tl, tr = top[np.argsort(top[:, 0])]
    bl, br = bot[np.argsort(bot[:, 0])]
    return np.array([tl, tr, br, bl])


def refine_quad(contour, q):
    """Sharper corners: fit a straight line to each side of the opening's outline and intersect
    neighbours (sub-pixel), instead of trusting approxPolyDP vertices. Falls back to q."""
    pts = np.asarray(contour, np.float64).reshape(-1, 2)
    q = order_quad(q)
    lines = []
    for a, b in ((q[0], q[1]), (q[1], q[2]), (q[2], q[3]), (q[3], q[0])):
        ab = b - a
        L = float(np.linalg.norm(ab))
        if L < 6:
            return q
        u = ab / L
        n = np.array([-u[1], u[0]])
        rel = pts - a
        t, d = rel @ u, np.abs(rel @ n)
        sel = pts[(d < max(2.0, 0.05 * L)) & (t > 0.12 * L) & (t < 0.88 * L)]
        if len(sel) < 5:
            return q
        vx, vy, x0, y0 = cv2.fitLine(sel.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        lines.append((np.array([x0, y0], np.float64), np.array([vx, vy], np.float64)))
    out = []
    for i in range(4):                       # corner i = side (i-1) x side i  -> TL, TR, BR, BL
        p1, d1 = lines[i - 1]
        p2, d2 = lines[i]
        A = np.array([d1, -d2]).T
        if abs(np.linalg.det(A)) < 1e-6:
            return q
        s = np.linalg.solve(A, p2 - p1)
        out.append(p1 + s[0] * d1)
    out = np.array(out)
    if np.max(np.linalg.norm(out - q, axis=1)) > 0.15 * max(np.ptp(q[:, 0]), np.ptp(q[:, 1]), 1):
        return q                             # a line fit went wild (occlusion) -> keep the rough corners
    return out


def robust_quad(contour):
    """Corners of an opening whose outline is NOTCHED - e.g. a same-coloured gate seen THROUGH it touches its
    edge. Outline points are sorted into top / right / bottom / left sides by their direction, each side's
    dominant straight line is found with RANSAC (the notch is the outlier) and neighbours are intersected
    (line-based corners, as in MonoRace / A2RL 2025). Returns TL, TR, BR, BL or None."""
    P = np.asarray(contour, np.float64).reshape(-1, 2)
    n = len(P)
    if n < 40:
        return None
    k = max(2, n // 80)
    d = np.roll(P, -k, axis=0) - np.roll(P, k, axis=0)
    ang = np.degrees(np.arctan2(d[:, 1], d[:, 0])) % 180.0
    horiz, vert = (ang < 30) | (ang > 150), (ang > 60) & (ang < 120)
    c = P.mean(axis=0)
    rng = np.random.default_rng(0)
    lines = []
    for m in (horiz & (P[:, 1] < c[1]), vert & (P[:, 0] > c[0]), horiz & (P[:, 1] > c[1]), vert & (P[:, 0] < c[0])):
        pts = P[m]                                        # top, right, bottom, left
        if len(pts) < 10:
            return None
        best = None
        for _ in range(40):
            i, j = rng.choice(len(pts), 2, replace=False)
            u = pts[j] - pts[i]
            L = float(np.linalg.norm(u))
            if L < 5:
                continue
            inl = np.abs((pts - pts[i]) @ (np.array([-u[1], u[0]]) / L)) < 1.5
            if best is None or inl.sum() > best.sum():
                best = inl
        if best is None or best.sum() < 8:
            return None
        vx, vy, x0, y0 = cv2.fitLine(pts[best].astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01).ravel()
        lines.append((np.array([x0, y0], np.float64), np.array([vx, vy], np.float64)))
    out = []
    for a, b in ((3, 0), (0, 1), (1, 2), (2, 3)):         # TL = left x top, TR = top x right, ...
        (p1, d1), (p2, d2) = lines[a], lines[b]
        A = np.array([d1, -d2]).T
        if abs(np.linalg.det(A)) < 1e-6:
            return None
        out.append(p1 + np.linalg.solve(A, p2 - p1)[0] * d1)
    return np.array(out)


def _notched(contour, area):
    """Opening outline with a bite out of it (solidity < 0.97): a clean quadrilateral hole is convex."""
    hull = cv2.contourArea(cv2.convexHull(contour))
    return hull > 0 and area / hull < 0.97


def cam_pitch(pitch):
    """The CAMERA's pitch (deg, nose-down negative): the body's pitch + the camera's own fixed tilt. 11-17: the real
    Tello's picture looks ~14 deg DOWN (level drone, 1.85 m up: the horizon at row ~188, not 360) - unmodelled, every
    gate was judged ~d*tan(14 deg) too HIGH (it flew over them) and virtual gates were drawn too low."""
    return config.PITCH_SIGN * pitch + config.CAM_TILT_ACTIVE_DEG


def level(v, pitch, inverse=False):
    """Camera-frame vector (x right, y down, z forward) -> level frame (camera tilts with the body + its own tilt).
    inverse=True: level frame -> camera frame."""
    a = math.radians(-cam_pitch(pitch))                      # nose-down -> positive tilt
    if inverse:
        a = -a
    c, s = math.cos(a), math.sin(a)
    x, y, z = v
    return np.array([x, c * y + s * z, -s * y + c * z])


def project_cam(pts):
    """Camera-frame points (N,3) -> pixel coordinates (N,2) (points behind the camera -> None)."""
    pts = np.asarray(pts, np.float64).reshape(-1, 3)
    if np.any(pts[:, 2] < 5):
        return None
    uv = (K_CAM @ pts.T).T
    return uv[:, :2] / uv[:, 2:3]


class GatePose:
    """Where a gate is and which way it faces, in the camera's LEVEL frame (x right, y down, z forward, cm).
    `axis` is the horizontal direction to fly THROUGH it (away from the camera)."""

    def __init__(self, center, axis, err=0.0, source="pnp"):
        self.center = np.asarray(center, float)
        a = np.asarray(axis, float).copy()
        a[1] = 0.0
        n = np.linalg.norm(a)
        self.axis = a / n if n > 1e-6 else np.array([0.0, 0.0, 1.0])
        self.err = err
        self.source = source

    @property
    def right(self):
        return np.array([self.axis[2], 0.0, -self.axis[0]])   # horizontal, 90 deg right of the axis

    @property
    def dist(self):
        return float(np.linalg.norm(self.center))

    @property
    def view_deg(self):
        """How obliquely the gate is seen: 0 = straight through it, 90 = edge-on. PnP is poor past ~60-65 deg (the
        AI Grand Prix qualifier teams only trusted it below 65)."""
        n = np.linalg.norm(self.center)
        if n < 1e-6:
            return 0.0
        return float(np.degrees(np.arccos(np.clip(np.dot(self.center / n, self.axis), -1.0, 1.0))))

    @property
    def along(self):
        """Distance still to fly along the gate axis before reaching the gate plane (cm)."""
        return float(np.dot(self.center, self.axis))

    @property
    def lateral(self):
        """Signed sideways offset of the DRONE from the gate's centre line (cm, + = drone is right of it)."""
        o = -self.center - np.dot(-self.center, self.axis) * self.axis
        return float(np.dot(o, self.right))

    @property
    def vertical(self):
        """+ = gate centre is BELOW the camera (cm)."""
        return float(self.center[1])

    @property
    def psi(self):
        """Angle of the gate axis relative to the nose (deg, + = axis points to the right)."""
        return math.degrees(math.atan2(self.axis[0], self.axis[2]))

    @property
    def bearing(self):
        """Angle to the gate centre relative to the nose (deg, + = right)."""
        return math.degrees(math.atan2(self.center[0], self.center[2]))


def _reproj_err(obj, img, R, t):
    proj, _ = cv2.projectPoints(obj, cv2.Rodrigues(R)[0], t, K_CAM, None)
    return float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img) ** 2, axis=1))))


def square_pnp(obj, img):
    """Pose of a planar square from its 4 corners -> [(err_px, R, t), ...] best first (both ambiguity branches).

    NOTE: OpenCV 5.0's IPPE / IPPE_SQUARE return wrong rotations (~200 px reprojection error, verified in
    tests/test_core.py::test_gate_pose_pnp), so this uses the iterative solver and builds the mirror-image
    candidate itself: a small / distant square looks almost the same tilted left or right, so the normal
    reflected about the line of sight is refined as a second hypothesis."""
    ok, rv, tv = cv2.solvePnP(obj, img, K_CAM, None, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return []
    R1, _ = cv2.Rodrigues(rv)
    t1 = tv.reshape(3)
    sols = [(_reproj_err(obj, img, R1, t1), R1, t1)]
    v = t1 / max(np.linalg.norm(t1), 1e-9)
    n1 = R1[:, 2]
    n2 = 2 * np.dot(n1, v) * v - n1                  # normal reflected about the line of sight
    x2 = R1[:, 0] - np.dot(R1[:, 0], n2) * n2
    if np.linalg.norm(x2) > 1e-6:
        x2 /= np.linalg.norm(x2)
        y2 = np.cross(n2, x2)
        R2 = np.stack([x2, y2, n2], axis=1)
        ok2, rv2, tv2 = cv2.solvePnP(obj, img, K_CAM, None, rvec=cv2.Rodrigues(R2)[0], tvec=t1.reshape(3, 1).copy(),
                                     useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
        if ok2:
            R2r, _ = cv2.Rodrigues(rv2)
            t2 = tv2.reshape(3)
            if abs(np.dot(R2r[:, 2], R1[:, 2])) < 0.9999:            # genuinely different branch
                sols.append((_reproj_err(obj, img, R2r, t2), R2r, t2))
    sols.sort(key=lambda s: s[0])
    return sols


def gate_opening():
    """(width, height) of the gate opening in cm (square unless GATE_OPENING_H_CM is set)."""
    w = config.GATE_OPENING_CM
    return w, (config.GATE_OPENING_H_CM or w)


def gate_outer():
    """(width, height) of the gate's outer frame in cm, or None if unknown."""
    if not config.GATE_OUTER_CM:
        return None
    w = config.GATE_OUTER_CM
    if config.GATE_OUTER_H_CM:
        return w, config.GATE_OUTER_H_CM
    ow, oh = gate_opening()
    return w, oh + (w - ow)                      # same bar width all round


def gate_pose(det, pitch=0.0, size=None):
    """Full 3D gate pose (see _gate_pose). A gate CUT OFF by the picture's edge gets source 'trunc': steer to it (it
    comes fully into view), but never commit on its rebuilt corners (grand prix 12: 2/6 committing on them)."""
    p = _gate_pose(det, pitch, size)
    if p is not None and getattr(det, "truncated", False):
        p.source = "trunc"
    return p


def _gate_pose(det, pitch=0.0, size=None):
    """Full 3D gate pose from the 4 corners of the opening (PnP), or a bearing-only estimate from the box
    if the corners aren't available. Returns a GatePose in the level frame. size: square opening override."""
    gw, gh = (size, size) if size else gate_opening()
    ell = getattr(det, "ellipse", None)
    if ell is not None:
        # ring: range from the opening's HEIGHT (a hanging ring turns about the vertical, so its height is
        # never foreshortened), centre ray from the ellipse centre. Which way it's turned is ambiguous from
        # one view -> axis = line of sight; |turn| = acos(width / height) is kept for the controllers.
        cx, cy, ww, hh = ell
        z = FY * gh / max(hh, 1.0)
        c = level(np.array([(cx - config.FRAME_W / 2) / FX * z, (cy - config.FRAME_H / 2) / FY * z, z]), pitch)
        pose = GatePose(c, [c[0], 0.0, c[2]], 0.5, "pnp")
        pose.fit4 = 0.0
        pose.ring_turn = math.degrees(math.acos(min(1.0, ww / max(hh, 1.0))))
        return pose
    q = det.keypoints
    if q is not None and len(q) == 4:
        tl, tr, br, bl = order_quad(q)
        sx, sy = gw / 2, gh / 2
        obj = np.array([[-sx, sy, 0], [sx, sy, 0], [sx, -sy, 0], [-sx, -sy, 0]], np.float64)   # TL TR BR BL, y up
        img = np.array([tl, tr, br, bl], np.float64)
        try:
            cands = square_pnp(obj, img)
        except cv2.error:
            cands = []
        if cands:
            hl, hr = abs(bl[1] - tl[1]), abs(br[1] - tr[1])
            sols = []
            for e, R, t in cands:
                zl = (R @ obj[0] + t)[2]              # depth of the left vs right edge
                zr = (R @ obj[1] + t)[2]
                agrees = (zl < zr) == (hl > hr) or abs(hl - hr) < 1.0
                sols.append((e, not agrees, R, t))
            # lowest reprojection error, but the two IPPE solutions are often equally good from far away:
            # then trust the 'nearer edge looks taller' cue
            sols.sort(key=lambda s_: s_[0])
            mirror = None
            if len(sols) > 1 and sols[1][0] < 1.5 * sols[0][0] + 0.5:
                sols.sort(key=lambda s_: (s_[1], s_[0]))
                if abs(hl - hr) < max(config.GATE_PNP_FRONTAL_PX, config.GATE_PNP_FRONTAL_K * (hl + hr) / 2):
                    mirror = sols[1]
            e, _, R, t = sols[0]
            if mirror is not None:
                # nearly FRONTAL: both edges look equally tall, so neither mirror branch is believable - corner noise
                # of a px or two flipped the real Tello's gate between psi -18 and +29 on alternate frames (race
                # 2026-10-22: it swerved yaw +-60 in front of gate 1 and never lined up). Take the face-on middle.
                n1 = R[:, 2] if np.dot(R[:, 2], t) > 0 else -R[:, 2]
                R2m, t2m = mirror[2], mirror[3]
                n2 = R2m[:, 2] if np.dot(R2m[:, 2], t2m) > 0 else -R2m[:, 2]
                nm = n1 + n2
                if np.linalg.norm(nm) > 1e-6:
                    nm /= np.linalg.norm(nm)
                    t = (t + t2m) / 2
                    xm = R[:, 0] - np.dot(R[:, 0], nm) * nm
                    xm /= max(np.linalg.norm(xm), 1e-9)
                    R = np.stack([xm, np.cross(nm, xm), nm], axis=1)
            fit4 = e                                  # how well the OPENING alone fits the gate's shape
            # 8-point refinement with the outer frame corners when the gate's outer size is known:
            # far more leverage on the gate's angle than the inner opening alone
            oq = getattr(det, "outer", None)
            outer = gate_outer() if not size else None
            if oq is not None and outer and len(oq) == 4:
                ox, oy = outer[0] / 2, outer[1] / 2
                obj8 = np.vstack([obj, [[-ox, oy, 0], [ox, oy, 0], [ox, -oy, 0], [-ox, -oy, 0]]])
                img8 = np.vstack([img, order_quad(oq)])
                ok, rv, tv = cv2.solvePnP(obj8, img8, K_CAM, None, rvec=cv2.Rodrigues(R)[0], tvec=t.reshape(3, 1).copy(),
                                          useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
                if ok:
                    R8, _ = cv2.Rodrigues(rv)
                    t8 = tv.reshape(3)
                    e8 = _reproj_err(obj8, img8, R8, t8)
                    if e8 < max(3.0, 2.5 * e):
                        R, t, e = R8, t8, e8
            normal = R[:, 2]
            axis = normal if np.dot(normal, t) > 0 else -normal
            pose = GatePose(level(t, pitch), level(axis, pitch), e, "pnp")
            pose.fit4 = fit4
            return pose
    # fallback: distance from the box size, centre from the box, assume it faces us
    x1, y1, x2, y2 = det.box
    if max(x2 - x1, y2 - y1) < 4:
        return None
    z = FX * gh / (y2 - y1) if (y2 - y1) >= (x2 - x1) * gh / gw else FX * gw / (x2 - x1)   # the less foreshortened side
    c = np.array([(det.cx - config.FRAME_W / 2) / FX * z, (det.cy - config.FRAME_H / 2) / FY * z, z])
    c = level(c, pitch)
    return GatePose(c, [c[0], 0.0, c[2]], 99.0, "box")


class ArucoGateDetector:
    """Gates carrying an ArUco marker (DICT_4X4_50) centred on the TOP bar; marker id = gate number.
    Exact pose + which gate it is, even in a messy room. Emits the same 'gate' Detections as the colour
    detector (box/keypoints = the opening), so the race brain doesn't care which one found it."""

    def __init__(self, marker_cm=None, offset_cm=None, size_cm=None):
        self.m = marker_cm or config.GATE_ARUCO_MARKER_CM
        self.off = offset_cm if offset_cm is not None else config.GATE_ARUCO_OFFSET_CM
        self.size = size_cm or config.GATE_OPENING_CM
        d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        self.det = cv2.aruco.ArucoDetector(d, cv2.aruco.DetectorParameters())

    def detect(self, bgr):
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self.det.detectMarkers(gray)
        out = []
        if ids is None:
            return out
        h = self.m / 2
        mobj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], np.float64)
        s = self.size / 2
        oc = np.array([[-s, -self.off + s, 0], [s, -self.off + s, 0], [s, -self.off - s, 0], [-s, -self.off - s, 0]])
        for c, i in zip(corners, ids.ravel()):
            sols = square_pnp(mobj, c.reshape(4, 2).astype(np.float64))
            if not sols:
                continue
            _, R, t = sols[0]                        # markers are close + sharp: lowest error is reliable
            pts = (R @ oc.T).T + t
            uv = project_cam(pts)
            if uv is None:
                continue
            x1, y1 = uv.min(axis=0)
            x2, y2 = uv.max(axis=0)
            out.append(Detection("gate", 1.0, (float(x1), float(y1), float(x2), float(y2)),
                                 track_id=int(i), keypoints=uv))
        out.sort(key=lambda d: -(d.w * d.h))
        return out


class GateFinder:
    """Colour-agnostic gate detector for UNKNOWN courses (gates of any / changing colour).

    Like the AI Grand Prix: you don't get told what the gates look like. Every frame is scanned for
    square FRAMES - a solid band around a square-ish hole - in every hue band (coloured / lit gates)
    plus a brightness pass for white / grey / black gates. Candidates are scored on squareness, hole
    size and how uniform the frame band is, and must persist a few frames before they are trusted.
    Hues of confirmed gates are learned and searched first, but all hues keep being scanned so a
    course that changes colour mid-race is still found. Output = the same 'gate' Detections (box +
    4 corner keypoints of the opening) as the fixed-colour detector, with stable track ids."""

    HUE_BINS = 12

    def __init__(self, min_area=500, scale=0.5):
        self.scale = scale
        self.min_area = min_area * scale * scale
        self.tracks = {}            # id -> {"box", "hits", "miss", "hue"}
        self._next = 10001          # track ids >= 10000: NOT gate numbers (ArUco ids < 1000 are)
        self.learned = {}           # hue bin -> confidence
        self.mask = None

    @staticmethod
    def _upright(q, tol_deg=16.0):
        """Gate sides stay vertical in a level camera from any viewing angle (floor tiles, posters on
        the floor, table tops don't): both side edges of the opening within tol of vertical."""
        tl, tr, br, bl = order_quad(q)
        for a, b in ((tl, bl), (tr, br)):
            dx, dy = b[0] - a[0], b[1] - a[1]
            if abs(math.degrees(math.atan2(abs(dx), abs(dy) + 1e-6))) > tol_deg:
                return False
        return True

    @staticmethod
    def _join_holes(shape, a, b):
        """Two holes separated only by a thin line -> one contour (closing bridges <= ~4 px without growing
        the outline). None if they don't join into one blob."""
        m = np.zeros(shape, np.uint8)
        cv2.drawContours(m, [a, b], -1, 255, -1)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        return cs[0] if len(cs) == 1 else None

    def _ring_in(self, outer, hole, area, hole_a, hue_bin, out):
        """Circular gate (ICONIP-style ring): the opening is an ellipse - upright (a hanging ring turns about
        the vertical, so its height is never foreshortened), well filled, centred in the ring."""
        if len(hole) < 12:
            return
        x, y, w, h = cv2.boundingRect(hole)
        ox, oy, ow, oh = cv2.boundingRect(outer)
        if h < 8 or not 0.22 < w / h < 1.25:
            return
        (ex, ey), (ea, eb), _ = cv2.fitEllipse(hole)
        fill = hole_a / max(math.pi / 4 * ea * eb, 1.0)
        if not 0.85 < fill < 1.12:
            return
        if abs((x + w / 2) - (ox + ow / 2)) > 0.2 * ow or abs((y + h / 2) - (oy + oh / 2)) > 0.2 * oh:
            return
        if not 0.04 < (area - hole_a) / max(area, 1) < 0.85:
            return
        s = 1.0 / self.scale
        # opening extents (outline runs along ring pixels: +1 px), full resolution
        cx, cy, ww, hh = (x + w / 2) * s, (y + h / 2) * s, (w + 1) * s, (h + 1) * s
        q = np.array([[cx, cy - hh / 2], [cx + ww / 2, cy], [cx, cy + hh / 2], [cx - ww / 2, cy]])
        score = min(fill, 1.0) * (0.6 + 0.4 * min(w / h, 1.0))
        if hue_bin in self.learned:
            score *= 1.15
        out.append((score, q, (cx - ww / 2, cy - hh / 2, cx + ww / 2, cy + hh / 2), hue_bin, None,
                    (cx, cy, ww, hh)))

    @staticmethod
    def _level_edges(q, tol=None):
        """Upright planar square -> top and bottom edges project to (nearly) the same width (camera pitch adds a
        few % of keystone). A flat square on the floor is a trapezoid narrowing toward the far (top) edge."""
        tol = config.GATE_KEYSTONE_TOL if tol is None else tol
        tl, tr, br, bl = order_quad(q)
        top, bot = float(np.hypot(*(tr - tl))), float(np.hypot(*(br - bl)))
        return abs(top / max(bot, 1e-6) - 1.0) <= tol

    def _solid_inside(self, hole, outer):
        """Edge-outline candidate whose 'opening' is one flat colour clearly unlike what's around it: a solid board /
        poster (its own outline made the 'frame'). A real gate's opening shows the background through it."""
        img = getattr(self, "_small", None)
        if img is None:
            return False
        hm = np.zeros(img.shape[:2], np.uint8)
        cv2.drawContours(hm, [hole], -1, 255, -1)
        hm = cv2.erode(hm, np.ones((3, 3), np.uint8))
        om = np.zeros_like(hm)
        cv2.drawContours(om, [outer], -1, 255, -1)
        # surroundings = a ring BEYOND any frame band (a gate's own frame is up to ~0.45 x its opening wide): for a
        # real gate that's the background - the same thing seen through the opening
        _, _, ww, hh = cv2.boundingRect(hole)
        k1 = max(5, int(0.6 * max(ww, hh)))
        ring = cv2.dilate(om, np.ones((k1 + 8, k1 + 8), np.uint8)) & ~cv2.dilate(om, np.ones((k1, k1), np.uint8))
        if cv2.countNonZero(hm) < 20 or cv2.countNonZero(ring) < 20:
            return False
        m_in, s_in = cv2.meanStdDev(img, mask=hm)
        m_out, _ = cv2.meanStdDev(img, mask=ring)
        return float(s_in.mean()) < config.GATE_SOLID_STD and \
            float(np.abs(m_in - m_out).sum()) > config.GATE_SOLID_DIFF

    @staticmethod
    def _perspective_ok(q, rel_aspect):
        """A SQUARE gate only looks narrow when it is turned away - and then its near side is taller than its far
        side (perspective). A narrow shape with two EQUAL sides is a tall flat rectangle facing us: a door / window,
        not a gate. Expected side-height difference for a turned square: sin(angle) * (opening px / focal px)."""
        if rel_aspect >= config.GATE_DOOR_ASPECT:
            return True
        tl, tr, br, bl = order_quad(q)
        hl, hr = float(np.hypot(*(bl - tl))), float(np.hypot(*(br - tr)))
        h = max(hl, hr, 1.0)
        if h < config.GATE_DOOR_MIN_PX:                      # too small to measure the side heights reliably
            return True
        theta = math.acos(min(1.0, max(rel_aspect, 0.0)))
        fy = (config.FRAME_H / 2) / math.tan(math.radians(config.VFOV_DEG / 2))
        expected = math.sin(theta) * h * 2.0 / fy            # (q is in half-scale px -> x2 to full scale)
        actual = abs(hl - hr) / h
        return expected < 0.04 or actual > config.GATE_DOOR_PERSP_K * expected

    def _reject(self, q, why, hue_bin):
        """Remember what was turned down this frame (the EDGES view shows it)."""
        if q is not None and getattr(self, "keep_rejects", False):
            self.rejects.append(((np.asarray(q, float) + 0.5) / self.scale - 0.5, why))

    @staticmethod
    def _stacked(holes):
        """Openings of a LADDER (gates built on top of one another, sharing bars): >= 2 big holes one above the
        other, overlapping sideways, separated by a solid bar. Returns their bounding boxes (top first) + the bar
        thickness in px, or None."""
        if len(holes) < 2:
            return None
        boxes = sorted((cv2.boundingRect(h) for h in holes), key=lambda b: b[1])
        gaps = []
        for (ax, ay, aw, ah), (bx, by, bw, bh) in zip(boxes, boxes[1:]):
            ov = min(ax + aw, bx + bw) - max(ax, bx)
            gap = by - (ay + ah)
            if ov < 0.6 * min(aw, bw) or not 2 <= gap <= 0.7 * max(ah, bh):
                return None
            gaps.append(gap)
        return boxes, max(2, int(min(gaps)))

    def _bridge_groups(self, cm):
        """Corner bridging sized to each gate's OWN bar thickness: the colour blobs grouped by thickness (half-octave
        buckets) -> (mask of that group, kernel = GATE_BRIDGE_K x thickness). A fixed big kernel merged a near gate's
        bars with a far gate seen through its opening (slalom: gate 1 judged 35-40 cm off-centre, flown into); a far
        gate's bars are thinner in the picture, so it lands in another group and never merges."""
        n, lab, stats, _ = cv2.connectedComponentsWithStats(cm, connectivity=8)
        if n <= 1:
            return []
        dt = cv2.distanceTransform(cm, cv2.DIST_L2, 3)
        groups = {}
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            if area < max(8, self.min_area // 8):
                continue
            sl = lab[y:y + h, x:x + w] == i
            t = 2.0 * float(dt[y:y + h, x:x + w][sl].max())          # bar thickness (px)
            if t < 2.0:
                continue
            b = int(round(2 * math.log2(t)))
            groups.setdefault(b, []).append(i)
        out = []
        for b, ids in groups.items():
            t = 2 ** (b / 2)
            k = int(np.clip(config.GATE_BRIDGE_K * t, 5, 61)) | 1
            out.append(((np.isin(lab, ids)).astype(np.uint8) * 255, k))
        return out

    @staticmethod
    def _close_bottom(mask):
        """A gate close in front and LOW shows its top bar + both sides running off the bottom of the picture (no
        bottom bar - grand prix 12: gate 11 1 m ahead, never seen, flown into). Where ONE blob meets the bottom row in
        separate runs (its two sides), join them along that row: the opening becomes a hole, cut by the edge."""
        Hm = mask.shape[0]
        if not mask[Hm - 1].any():
            return mask
        n, lab = cv2.connectedComponents((mask > 0).astype(np.uint8))
        bot = lab[Hm - 1]
        out = None
        for c in np.unique(bot[bot > 0]):
            xs = np.flatnonzero(bot == c)
            if xs[-1] - xs[0] + 1 > xs.size + 6:              # gaps between its runs: the sides of an opening
                if out is None:
                    out = mask.copy()
                out[Hm - 1, xs[0]:xs[-1] + 1] = 255
        return mask if out is None else out

    @staticmethod
    def _outer_fits(q, oq):
        """The outer frame's corners where the opening + the known frame geometry put them (homography of the opening,
        within GATE_OUTER_CHECK_TOL x the opening width). The EDGES view showed outer quads merged with a gate / rope
        behind (one side slanting off) - fed to the 8-point pose they skew distance and angle."""
        go = gate_outer()
        if go is None:
            return True
        gw, gh = gate_opening()
        a, b = (go[0] - gw) / (2 * gw), (go[1] - gh) / (2 * gh)
        qo = order_quad(q)
        H = cv2.getPerspectiveTransform(np.float32([[0, 0], [1, 0], [1, 1], [0, 1]]), qo.astype(np.float32))
        exp = cv2.perspectiveTransform(np.float32([[[-a, -b], [1 + a, -b], [1 + a, 1 + b], [-a, 1 + b]]]), H)[0]
        width = float(np.hypot(*(qo[1] - qo[0])) + np.hypot(*(qo[2] - qo[3]))) / 2
        dev = float(np.max(np.hypot(*(order_quad(oq) - exp).T)))
        return dev <= config.GATE_OUTER_CHECK_TOL * max(width, 1.0)

    def _outer_frame(self, c, mask, hue_bin, out):
        """THICK frame (AI-GP: 60 cm bars round a 150 cm opening) found from its OUTER outline. The gates behind it
        fill its opening from far away (in a line: gate 2's frame fills gate 1's opening, gate 3's frame gate 2's),
        so the opening is no clean hole - but the outline is still a clean upright square and the opening's corners
        follow from the known frame geometry (homography). Checked: the frame band is solid gate colour, and the
        opening is not (a solid board isn't a gate)."""
        go = gate_outer()
        if go is None or config.GATE_SHAPE == "circle":
            return
        gw, gh = gate_opening()
        kx, ky = (go[0] - gw) / (2 * go[0]), (go[1] - gh) / (2 * go[1])
        if min(kx, ky) < 0.15:                       # thin frames: the band is too thin to check from afar
            return
        x, y, w, h = cv2.boundingRect(c)
        if min(w, h) < 24:
            return
        oq = robust_quad(c) if len(c) >= 40 else None
        if oq is None:
            oq = GateColorDetector._quad(c)
        if oq is None:
            return
        oq = order_quad(oq)
        if not self._upright(oq) or not self._level_edges(oq):
            return
        ow = float(np.hypot(*(oq[1] - oq[0])) + np.hypot(*(oq[2] - oq[3]))) / 2
        oh = float(np.hypot(*(oq[3] - oq[0])) + np.hypot(*(oq[2] - oq[1]))) / 2
        if not 0.35 < (ow / max(oh, 1.0)) / (go[0] / go[1]) < 1.25:
            return
        H = cv2.getPerspectiveTransform(np.float32([[0, 0], [1, 0], [1, 1], [0, 1]]), oq.astype(np.float32))
        q = cv2.perspectiveTransform(np.float32([[[kx, ky], [1 - kx, ky], [1 - kx, 1 - ky], [kx, 1 - ky]]]),
                                     H)[0].astype(np.float64)
        pm, im = np.zeros_like(mask), np.zeros_like(mask)
        cv2.fillPoly(pm, [np.round(oq).astype(np.int32)], 255)
        cv2.fillPoly(im, [np.round(q).astype(np.int32)], 255)
        band = cv2.erode(pm, np.ones((3, 3), np.uint8)) & ~cv2.dilate(im, np.ones((3, 3), np.uint8))
        nb, ni = cv2.countNonZero(band), cv2.countNonZero(im)
        if nb < 40 or ni < 20:
            return
        fill = cv2.countNonZero(mask & band) / nb
        inner = cv2.countNonZero(mask & im) / ni
        if fill < 0.85 or inner > 0.97:                 # tunnel of gates in a line: ~0.9 filled, a board: 1.0
            self._reject(q, "outer frame: band not solid / solid inside", hue_bin)
            return
        s = self.scale
        q_full = (q + 0.5) / s - 0.5
        box = (float(q_full[:, 0].min()), float(q_full[:, 1].min()), float(q_full[:, 0].max()), float(q_full[:, 1].max()))
        out.append((0.65 * fill, q_full, box, hue_bin, (oq + 0.5) / s - 0.5))

    def _frames_in(self, mask, hue_bin, out, edge=False, depth=0, bridged=False):
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        contours, hier = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        if hier is None:
            return
        hier = hier[0]
        for i, c in enumerate(contours):
            if hier[i][3] != -1:
                continue
            area = cv2.contourArea(c)
            if area < self.min_area:
                continue
            child, best, best_a, second, second_a = hier[i][2], None, 0.0, None, 0.0
            kids = []
            while child != -1:
                a = cv2.contourArea(contours[child])
                kids.append((contours[child], a))
                if a > best_a:
                    best, best_a, second, second_a = contours[child], a, best, best_a
                elif a > second_a:
                    second, second_a = contours[child], a
                child = hier[child][0]
            if depth == 0 and second_a > 0.3 * best_a:
                st = self._stacked([k for k, a in kids if a > 0.3 * best_a])
                if st is not None:
                    # a ladder: each opening is its own gate - cut it out with its own band of frame round it
                    boxes, g = st
                    for x, y, w, h in boxes:
                        sub = np.zeros_like(mask)
                        x1, y1 = max(0, x - g), max(0, y - g)
                        x2, y2 = min(mask.shape[1], x + w + g), min(mask.shape[0], y + h + g)
                        sub[y1:y2, x1:x2] = mask[y1:y2, x1:x2]
                        self._frames_in(sub, hue_bin, out, edge, depth + 1)
                    continue
            if not edge and depth == 0:
                self._outer_frame(c, mask, hue_bin, out)     # thick frames only (AI-GP); duplicates dedup later
            joined = second_a > 0.3 * best_a
            if joined:
                # opening cut in two by a thin line (the horizon / a pole seen through it). Half an opening
                # looks like a smaller, FARTHER gate (phantom in the race map): join the halves, or skip.
                best = self._join_holes(mask.shape, best, second)
                if best is None:
                    continue
                best_a = cv2.contourArea(best)
            if best is None or best_a < 0.18 * area:
                continue
            if config.GATE_SHAPE == "circle":
                self._ring_in(c, best, area, best_a, hue_bin, out)
                continue
            q = GateColorDetector._quad(best)
            # a same-coloured gate seen THROUGH this one can bite into the opening: corners from its 4 sides
            # (a bridged mask's rounded corners are fine: refine_quad fits lines on the middle of each side)
            # far (small) bridged openings: the rounded corners are a big part of them -> line-fit corners (cheap when
            # small: 6 m read 694 cm without, 591 with); near ones: the usual refinement is exact and much faster
            notched = _notched(best, best_a) or (bridged and max(cv2.boundingRect(best)[2:]) < config.GATE_BRIDGE_ROBUST_PX)
            if notched:
                rq = robust_quad(best)
                q = rq if rq is not None else q
            if q is None or not self._upright(q):
                self._reject(q, "not upright", hue_bin)
                continue
            if not self._level_edges(q):
                # top edge clearly narrower / wider than the bottom one: a square lying FLAT (floor tiles, mats,
                # a gate's own shadow) - an upright gate's top and bottom edges are the same width from any angle
                self._reject(q, "flat (floor)", hue_bin)
                continue
            x, y, w, h = cv2.boundingRect(best)
            ox, oy, ow, oh = cv2.boundingRect(c)
            gw, gh = gate_opening()
            shape = gw / gh                               # 1 = square opening
            aspect = w / max(h, 1)
            # cut off by the picture's bottom edge (closed there by _close_bottom): shorter than it really is
            trunc = (config.GATE_TRUNCATED and not edge and depth == 0 and y + h >= mask.shape[0] - 2
                     and aspect > 1.15 * shape)
            if not 0.35 * shape < aspect < (4.0 * shape if trunc else 1.6 * max(shape, 1.0)):
                continue
            if not trunc and not self._perspective_ok(q, aspect / shape):
                self._reject(q, "door (flat, not turned)", hue_bin)
                continue
            fill = best_a / max(w * h, 1)                 # hole is a clean quadrilateral
            band = area - best_a                          # solid frame material around the hole
            frame_ratio = band / max(area, 1)
            lo_ratio = 0.04 if edge else 0.15             # an outline ring is thin; a painted frame isn't
            if fill < (0.78 if edge else 0.7) or not lo_ratio < frame_ratio < 0.85:
                continue
            if edge and self._solid_inside(best, c):
                self._reject(q, "solid board (no see-through)", hue_bin)
                continue
            # the hole must sit roughly centred in the outer frame (rules out L-shapes, partial blobs)
            cx_off = abs((x + w / 2) - (ox + ow / 2)) / max(ow, 1)
            cy_off = abs((y + h / 2) - (oy + oh / 2)) / max(oh, 1)
            if cx_off > 0.2 or (cy_off > 0.25 and not trunc):
                continue
            r = aspect / shape if not trunc else 1.0
            score = fill * (1 - abs(1 - min(r, 1 / r)) * 0.5) * (1 - cx_off - cy_off)
            if hue_bin in self.learned:
                score *= 1.15
            if joined:
                score *= 0.8              # less precise outline: only used when no other pass found this gate
            if bridged:
                score *= config.GATE_BRIDGE_SCORE   # a plain pass's view of the same gate wins (dense courses)
            # the hole outline runs along frame pixels: shift it half a pixel outward onto the edge
            q = (q if notched else refine_quad(best, q)) + 0.0
            ctr = q.mean(axis=0)
            q = ctr + (q - ctr) * (1 + 1.0 / max(w, h, 1))
            if trunc:
                # the top corners and the sides are real: the bottom corners go down the sides to the full height
                # the opening's known shape gives (below the picture) - pose from that; scored low, no outer frame
                tl, tr, br, bl = order_quad(q)
                width = float(np.hypot(*(tr - tl)))
                full = width * gh / gw
                dl, dr = bl - tl, br - tr
                dl, dr = dl / max(np.hypot(*dl), 1e-6), dr / max(np.hypot(*dr), 1e-6)
                q = np.array([tl, tr, tr + dr * full, tl + dl * full])
                score *= 0.7
                h = int(max(h, q[:, 1].max() - y))
            # outer frame corners too (8-point PnP, like AIGP teams' 8-keypoint gate models)
            oq = GateColorDetector._quad(c) if not edge and not trunc else None
            if oq is not None and self._upright(oq, 20):
                oq = refine_quad(c, oq)
                if config.GATE_OUTER_CHECK and not self._outer_fits(q, oq):
                    oq = None                    # merged with something behind it: the 4 opening corners only
            if oq is not None:
                octr = oq.mean(axis=0)
                oq = (octr + (oq - octr) * (1 - 1.0 / max(ow, oh, 1)) + 0.5) / self.scale - 0.5
            else:
                oq = None
            out.append((score, (q + 0.5) / self.scale - 0.5,
                        (x / self.scale, y / self.scale, (x + w) / self.scale,
                                                 (y + h) / self.scale), hue_bin, oq) + ((None, True) if trunc else ()))

    def detect(self, bgr):
        self.rejects = []
        small = cv2.resize(bgr, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        self._small = small
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        H, S, V = cv2.split(hsv)
        cands = []
        colourful = (S >= 90) & (V >= 70)
        step = 180 // self.HUE_BINS
        for b in range(self.HUE_BINS):
            lo, hi = b * step - step // 2, b * step + step + step // 2      # overlapping bands
            if lo < 0:
                hm = (H >= 180 + lo) | (H < hi)
            elif hi > 180:
                hm = (H >= lo) | (H < hi - 180)
            else:
                hm = (H >= lo) & (H < hi)
            m = (hm & colourful).astype(np.uint8) * 255
            if cv2.countNonZero(m) * 1.0 >= self.min_area:
                if config.GATE_TRUNCATED:
                    m = self._close_bottom(m)          # a gate cut off by the picture's bottom edge: close it there
                self._frames_in(m, b, cands)
        if config.GATE_CORNER_BRIDGE_PX:
            # PVC + pool-noodle gates: the coloured bars stop at bare (white) corner joints - four separate bars, no
            # closed frame, no hole. Bridge gaps up to k px (half scale; a round kernel - a square one doesn't fill a
            # DIAGONAL corner gap) and look again - a small k for far gates, a big one for near ones (a big k only fills
            # openings narrower than itself: far gates). Once on ALL strong colours together (per colour band it
            # quadrupled the finder's time); the rounded corners are rebuilt from line fits on the 4 sides. Extra
            # candidates only - duplicates dedup below
            cm = colourful.astype(np.uint8) * 255
            if cv2.countNonZero(cm) >= self.min_area:
                groups = (self._bridge_groups(cm) if config.GATE_BRIDGE_K
                          else [(cm, k) for k in config.GATE_CORNER_BRIDGE_PX])
                for sub, k in groups:
                    self._frames_in(cv2.morphologyEx(sub, cv2.MORPH_CLOSE, _round_kernel(k)), "bridge", cands,
                                    bridged=True)
        # white / grey / black gates: thin bars brighter / darker than their LOCAL surroundings
        # (top-hat / black-hat), so a white gate in front of a bright wall or sky still stands out
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (31, 31))
        low_sat = S < 60
        masks = [("white", (S < 45) & (V >= 190)), ("white", (S < 38) & (V >= 145)), ("black", V < 55)]
        for vb, op in (("white", cv2.MORPH_TOPHAT), ("black", cv2.MORPH_BLACKHAT)):
            masks.append((vb, (cv2.morphologyEx(V, op, k) > 28) & low_sat))
        for vb, vm in masks:
            m = vm.astype(np.uint8) * 255
            if cv2.countNonZero(m) >= self.min_area:
                self._frames_in(m, vb, cands)
        # outlines: any gate with some contrast to its background
        gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (3, 3), 0)
        edges = cv2.dilate(cv2.Canny(gray, 25, 75), np.ones((3, 3), np.uint8))
        self._frames_in(edges, "edge", cands, edge=True)
        # the same gate's OUTER outline (edge pass) is a bigger concentric square around the real
        # opening -> drop it. (A far gate seen THROUGH a near one is much smaller / off-centre: kept.)
        def area(b):
            return max((b[2] - b[0]) * (b[3] - b[1]), 1.0)

        # thick AI-GP frames: the outline of the 2.7 m frame round a 1.5 m opening is 3.2x its area (more at an angle)
        go = gate_outer()
        r_hi = max(2.9, 1.4 * (go[0] * go[1]) / max(gate_opening()[0] * gate_opening()[1], 1.0)) if go else 2.9

        def colour(c):
            return isinstance(c[3], (int, np.integer)) or c[3] == "bridge"     # (bridged = from the colour masks)

        def outer_of(big, small, big_colour=True):
            r = area(big) / area(small)
            if not 1.15 < r < (2.9 if big_colour else r_hi):
                return False
            if not (big[0] <= small[0] + 2 and big[1] <= small[1] + 2 and big[2] >= small[2] - 2 and big[3] >= small[3] - 2):
                return False
            s = math.sqrt(area(small))
            return (abs((big[0] + big[2]) - (small[0] + small[2])) / 2 < 0.15 * s and
                    abs((big[1] + big[3]) - (small[1] + small[3])) / 2 < 0.15 * s)

        cands = [c for c in cands if not any(o is not c and outer_of(c[2], o[2], colour(c)) for o in cands)]
        # ...and an outline that IS a found gate's outer frame (its 8-point outer quad) is that gate, not another one
        outers = [(float(c[4][:, 0].min()), float(c[4][:, 1].min()), float(c[4][:, 0].max()), float(c[4][:, 1].max()))
                  for c in cands if len(c) > 4 and c[4] is not None]
        cands = [c for c in cands if colour(c) or not any(_iou(c[2], ob) > 0.6 for ob in outers)]

        # a far gate seen THROUGH an opening floats inside it; a patch of floor / wall bounded BY the opening's own
        # edges (floor grid seen through the bottom gate of a ladder) touches two or more of them -> fragment
        def fragment_of(small, big):
            if area(small) > 0.6 * area(big):
                return False
            m = 0.02 * math.sqrt(area(big)) + 3
            if not (big[0] - m <= small[0] and big[1] - m <= small[1] and small[2] <= big[2] + m and small[3] <= big[3] + m):
                return False
            touch = sum((abs(small[0] - big[0]) < m, abs(small[1] - big[1]) < m, abs(small[2] - big[2]) < m,
                         abs(small[3] - big[3]) < m))
            return touch >= 2

        frag = [c for c in cands if any(o is not c and fragment_of(c[2], o[2]) for o in cands)]
        for c in frag:
            if getattr(self, "keep_rejects", False):
                self.rejects.append((np.asarray(c[1], float), "inside a gate (floor / wall)"))
        cands = [c for c in cands if not any(c is f for f in frag)]
        # same opening found in overlapping hue bands / the edge pass -> keep the best-scoring one
        cands.sort(key=lambda c: -c[0])
        kept = []
        for c in cands:
            if all(_iou(c[2], k[2]) < 0.5 for k in kept):
                kept.append(c)
        return self._track(kept)

    def set_ego(self, dyaw_deg, dpitch_deg):
        """The drone's own turn since the last frame (deg): ByteTrack shifts its predictions by it."""
        e = getattr(self, "ego", (0.0, 0.0))
        self.ego = (e[0] + dyaw_deg, e[1] + dpitch_deg)

    def _track(self, kept):
        if config.GATE_TRACKER == "bytetrack":
            return self._track_bt(kept)
        return self._track_iou(kept)

    def _track_bt(self, kept):
        """ByteTrack (two-stage association, Kalman motion, drone ego-motion) - gate ids survive fast yaw."""
        from .bytetrack import ByteTracker
        if getattr(self, "bt", None) is None:
            self.bt = ByteTracker(first_id=self._next)
        boxes = [item[2] for item in kept]
        scores = [min(0.95, 0.55 + 0.4 * item[0]) for item in kept]
        dyaw, dpitch = getattr(self, "ego", (0.0, 0.0))
        self.ego = (0.0, 0.0)
        ids = self.bt.update(boxes, scores, dyaw, dpitch)
        hits = {t["id"]: t["hits"] for t in self.bt.tracks}
        out = []
        for item, tid, conf in zip(kept, ids, scores):
            if tid < 0 or hits.get(tid, 0) < config.GATE_CONFIRM_FRAMES:
                continue
            score, q, box, hb = item[:4]
            self.learned[hb] = min(1.0, self.learned.get(hb, 0.0) + 0.1)
            det = Detection("gate", conf, tuple(float(v) for v in box), track_id=tid, keypoints=np.asarray(q, np.float64))
            det.outer = item[4] if len(item) > 4 else None
            det.ellipse = item[5] if len(item) > 5 else None
            det.truncated = bool(item[6]) if len(item) > 6 else False
            out.append(det)
        out.sort(key=lambda d: -(d.w * d.h))
        return out

    def _track_iou(self, kept):
        for tr in self.tracks.values():
            tr["seen"] = False
        out = []
        for item in kept:
            score, q, box, hb = item[:4]
            oq = item[4] if len(item) > 4 else None
            ell = item[5] if len(item) > 5 else None
            q = np.asarray(q, np.float64)
            best, bi = None, 0.3
            for tid, tr in self.tracks.items():
                if tr["seen"]:
                    continue
                v = _iou(box, tr["box"])
                if v > bi:
                    best, bi = tid, v
            if best is None:
                best = self._next
                self._next += 1
                self.tracks[best] = {"box": box, "hits": 0, "miss": 0, "hue": hb}
            tr = self.tracks[best]
            tr.update(box=box, hits=tr["hits"] + 1, miss=0, seen=True, hue=hb)
            if tr["hits"] >= config.GATE_CONFIRM_FRAMES:
                self.learned[hb] = min(1.0, self.learned.get(hb, 0.0) + 0.1)
                conf = min(0.95, 0.55 + 0.4 * score)
                det = Detection("gate", conf, tuple(float(v) for v in box), track_id=best, keypoints=q)
                det.outer = oq                       # outer frame corners (or None) for 8-point PnP
                det.ellipse = ell                    # ring gates: (cx, cy, w, h) of the opening
                det.truncated = bool(item[6]) if len(item) > 6 else False   # cut off by the picture's edge
                out.append(det)
        for tid in list(self.tracks):
            tr = self.tracks[tid]
            if not tr["seen"]:
                tr["miss"] += 1
                if tr["miss"] > 6:
                    del self.tracks[tid]
        out.sort(key=lambda d: -(d.w * d.h))
        return out


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


class YoloGateDetector:
    """Learned gate detector: YOLO11n-pose trained on synthetic sim renders (tools/make_gate_dataset.py +
    tools/train_gate_detector.py), outputs a box + the 4 corners of the opening per gate - the same thing
    the AI-Grand-Prix teams train (synthetic data, domain randomisation)."""

    def __init__(self, model_path, conf=None):
        from ultralytics import YOLO
        self.model = YOLO(model_path, task="pose")
        self.conf = conf or config.GATE_YOLO_CONF
        self._tracker = GateFinder()                 # reuse its IoU tracker for stable ids
        self.mask = None

    def raw(self, bgr):
        r = self.model.predict(bgr, imgsz=config.GATE_YOLO_IMGSZ, conf=self.conf, verbose=False)[0]
        out = []
        if r.keypoints is None or len(r.boxes) == 0:
            return out
        kp = r.keypoints.data.cpu().numpy()
        for i in range(len(r.boxes)):
            k = kp[i]
            if k.shape[0] < 4 or np.min(k[:4, 2]) < 0.4:
                q = None
            else:
                q = k[:4, :2].astype(np.float64)
            box = tuple(float(v) for v in r.boxes.xyxy[i])
            out.append((float(r.boxes.conf[i]), q, box))
        return out

    def detect(self, bgr):
        cands = []
        for conf, q, box in self.raw(bgr):
            if q is None:
                continue
            cands.append((conf, q, box, "yolo"))
        return self._tracker._track(cands)


class _FusedGates:
    """Learned detector + colour-agnostic finder: either one finding a gate is enough; when both do,
    the learned corners are used (they were trained for exactly this)."""

    def __init__(self, learned, classic):
        self.learned, self.classic = learned, classic
        self._tracker = GateFinder()
        self.mask = None

    def detect(self, bgr):
        a = [(c, q, b, "yolo", None) for c, q, b in self.learned.raw(bgr) if q is not None]
        for d in self.classic.detect(bgr):
            oq = getattr(d, "outer", None)
            same = [k for k, x in enumerate(a) if _iou(d.box, x[2]) >= 0.4]
            if not same:
                a.append((d.conf, np.asarray(d.keypoints, np.float64), d.box, "classic", oq))
            elif oq is not None and a[same[0]][4] is None:
                a[same[0]] = a[same[0]][:4] + (oq,)     # same gate: learned corners + the finder's outer frame
        return self._tracker._track(a)


def feed_ego(det, dyaw_deg, dpitch_deg):
    """Hand the drone's own turn since the last frame to every GateFinder inside a (combined) gate detector."""
    seen = set()
    stack = [det]
    while stack:
        d = stack.pop()
        if d is None or id(d) in seen:
            continue
        seen.add(id(d))
        if hasattr(d, "set_ego"):
            d.set_ego(dyaw_deg, dpitch_deg)
        for k in ("classic", "learned", "primary", "secondary"):
            stack.append(getattr(d, k, None))


def make_gate_detector(kind=None):
    import os
    kind = kind or config.GATE_DETECTOR
    if kind == "color":
        return GateColorDetector()
    if kind == "aruco":
        return ArucoGateDetector()
    if kind == "both":
        return _CombinedGates(ArucoGateDetector(), GateFinder())
    model = resolve_model(config.GATE_YOLO_CANDIDATES, None)
    if kind == "all":
        # AUTO - ALL AT ONCE (no picking): ArUco markers when a gate carries one (exact + numbered), the trained gate
        # network fused with the colour-agnostic finder when that model exists, else the finder alone (every hue,
        # white / black frames, bare noodle corners) - one detector, the best of each per frame
        rest = GateFinder()
        if config.GATE_AUTO_AI and model and os.path.exists(model):      # (off: +75 ms a frame on this laptop)
            try:
                rest = _FusedGates(YoloGateDetector(model), GateFinder())
            except Exception:
                pass
        return _CombinedGates(ArucoGateDetector(), rest)
    if kind == "yolo" and model:
        return YoloGateDetector(model)
    if (kind == "fused" or (kind == "auto" and config.GATE_USE_LEARNED)) and model and os.path.exists(model):
        try:
            return _FusedGates(YoloGateDetector(model), GateFinder())
        except Exception:
            pass
    return GateFinder()


class _CombinedGates:
    """ArUco gates (exact, numbered) first; colour-agnostic finder fills in unmarked gates."""

    def __init__(self, primary, secondary):
        self.primary, self.secondary = primary, secondary
        self.mask = None

    def detect(self, bgr):
        a = self.primary.detect(bgr)
        b = [d for d in self.secondary.detect(bgr) if all(_iou(d.box, x.box) < 0.3 for x in a)]
        return a + b


class GateColorDetector:
    """Finds square gates of a solid colour (config.GATE_HSV_LO/HI).
    Returns Detections with cls='gate'; box = the inner opening; keypoints = 4 corners."""

    def __init__(self, lo=None, hi=None, min_area=900):
        self.set_hsv(lo or config.GATE_HSV_LO, hi or config.GATE_HSV_HI)
        self.min_area = min_area
        self.mask = None

    def set_hsv(self, lo, hi):
        self.lo = np.array(lo, np.uint8)
        self.hi = np.array(hi, np.uint8)

    @staticmethod
    def _quad(contour):
        hull = cv2.convexHull(contour)
        peri = cv2.arcLength(hull, True)
        for eps in (0.02, 0.035, 0.05, 0.07, 0.09):
            q = cv2.approxPolyDP(hull, eps * peri, True).reshape(-1, 2)
            if len(q) == 4:
                return q
        return None

    def detect(self, bgr):
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        lo, hi = self.lo, self.hi
        if lo[0] > hi[0]:                   # red wraps around hue 180 -> two ranges
            mask = cv2.inRange(hsv, lo, np.array([179, hi[1], hi[2]], np.uint8)) | \
                cv2.inRange(hsv, np.array([0, lo[1], lo[2]], np.uint8), hi)
        else:
            mask = cv2.inRange(hsv, lo, hi)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        self.mask = mask
        contours, hier = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        out = []
        if hier is None:
            return out
        hier = hier[0]
        for i, c in enumerate(contours):
            if hier[i][3] != -1:            # only outer contours
                continue
            area = cv2.contourArea(c)
            if area < self.min_area:
                continue
            # look for the largest hole inside -> the opening
            child = hier[i][2]
            best, best_area = None, 0
            while child != -1:
                a = cv2.contourArea(contours[child])
                if a > best_area:
                    best, best_area = contours[child], a
                child = hier[child][0]
            ox, oy, ow, oh = cv2.boundingRect(c)
            if best is not None and best_area > 0.15 * area:
                x, y, w, h = cv2.boundingRect(best)
                quad = self._quad(best)
                if _notched(best, best_area):              # a gate seen through this one bites into the opening
                    rq = robust_quad(best)
                    quad = rq if rq is not None else quad
                conf = 0.9 if quad is not None else 0.7
            else:
                # opening not visible (too close / partially out of frame): estimate from outer frame
                b = max(ow, oh) * 0.12
                x, y, w, h = ox + b, oy + b, ow - 2 * b, oh - 2 * b
                quad = None
                conf = 0.5
            if w < 8 or h < 8:
                continue
            out.append(Detection("gate", conf, (float(x), float(y), float(x + w), float(y + h)),
                                 keypoints=quad))
        out.sort(key=lambda d: -(d.w * d.h))
        return out


def resolve_model(candidates, fallback):
    """First model file / OpenVINO folder that exists (fastest first), else the fallback name."""
    import os
    for c in candidates:
        if os.path.exists(c):
            return c
    return fallback


def draw_detections(img, dets, highlight_id=None, selected_id=None, people=None):
    for d in dets:
        x1, y1, x2, y2 = (int(v) for v in d.box)
        if highlight_id is not None and d.track_id == highlight_id:
            continue
        col = (0, 200, 255) if (selected_id is not None and d.track_id == selected_id) else (80, 220, 80)
        cv2.rectangle(img, (x1, y1), (x2, y2), col, 2, cv2.LINE_AA)
        if d.cls == "person" and people is not None and people.label(d.track_id) != "?":
            label = f"{people.label(d.track_id)} #{d.track_id}"
        else:
            label = f"{d.cls} #{d.track_id} {d.conf:.2f}" if d.track_id >= 0 else f"{d.cls} {d.conf:.2f}"
        from .osd import outlined
        outlined(img, label, (x1, max(14, y1 - 6)), 0.5, col, 1)


GATE_PROFILES = {          # name: (shape, opening cm, outer frame cm) - the station's GATE SIZE buttons / --gate-profile
    "small": ("square", 60.0, 80.0),
    "aigp": ("square", 150.0, 270.0),
}


def apply_gate_profile(name):
    """Switch the gate size / shape everything uses (detector, pose, racer, virtual gates). Returns a label."""
    shape, opening, outer = GATE_PROFILES[name]
    if name == "small":                                  # your own gates' size (config.SMALL_GATE_CM)
        opening, outer = (float(v) for v in config.SMALL_GATE_CM)
    config.GATE_SHAPE = shape
    config.GATE_OPENING_CM, config.GATE_OPENING_H_CM = opening, None
    config.GATE_OUTER_CM, config.GATE_OUTER_H_CM = outer, None
    config.OBJECT_SIZES_CM["gate"] = (opening, opening)
    config.GATE_PROFILE = name
    return f"{name.upper()} {'ring' if shape == 'circle' else 'gate'} {opening:.0f} cm"
