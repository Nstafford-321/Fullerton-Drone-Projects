"""Depth + obstacle sensing from the Tello's ONE camera.

A Tello has a single forward camera, so real stereo is impossible. Instead:

  * DepthNet   - Depth Anything V2 Small (pretrained on ~62 M images, Apache-2.0), run with OpenVINO on the CPU
                 (~150 ms at 252x196). It gives RELATIVE inverse depth: near = big, but no units.
  * floor_scale - turns that into CENTIMETRES with the floor: from the camera height (ToF) and tilt we know how far
                 away each floor row is, so a robust fit of 1/Z against the network output on the lower image
                 rows gives the scale (smoothed over time). No floor in view -> keep the last scale.
  * corridors  - from a metric depth image: for the drone's flight corridor (its width + margin, at its height
                 +- a band - floor and ceiling ignored) the nearest obstacle straight ahead, to the left and to
                 the right. That is what obstacle avoidance (runtime) acts on.

In the simulator the GROUND-TRUTH depth (SimWorld.render_depth) can replace the network (DEPTH_SOURCE = "auto"),
which is how the avoidance behaviour is trained / tuned over hundreds of runs; the network is checked against it.

Optional extras (flags below, read from config at call time so race_lab / depth_eval can A/B them; measured with
tools/depth_eval.py against the simulator's ground truth):
  * robust floor fit  (DEPTH_SCALE_FIT = "robust"): the floor fit grows from the lower rows to every pixel the
                 network agrees is floor (wider 1/Z range -> the offset b is pinned down), outliers (legs, boxes)
                 dropped by their residual
  * MOTION STEREO     (DEPTH_STEREO, on): one camera, two poses. Corners tracked from a KEYFRAME (kept until the
                 drone has moved DEPTH_STEREO_MIN_BASE_CM, i.e. over several depth frames) into the new frame
                 (optical flow) are triangulated with the odometry pose change -> metric depth samples on objects,
                 which join the floor in the scale fit (and keep the scale alive with no floor in view)
  * gate_depth_check : does the depth image agree with a gate's PnP distance (and is the opening a HOLE)? A
                 phantom gate (poster, box face, door frame) fails one or both.
"""

import math
import os
import threading
import time

import cv2
import numpy as np

from . import config

MODEL = "models/depth_anything_v2_small.onnx"
URL = "https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model.onnx"
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)

# flags (config.<NAME> overrides; defaults = the behaviour before these existed, except DEPTH_SCALE_FIT - measured)
DEFAULTS = {
    "DEPTH_SCALE_FIT": "robust",         # "floor" (lower rows, plain least squares) | "robust" (grown floor + outliers out)
                                         # robust is the default since depth_eval (36 flights, network on sim):
                                         # absrel 0.443 -> 0.355, obstacle err 0.57 -> 0.45, 2.4 ms (p95 3.7)
    "DEPTH_STEREO": True,                # motion-stereo depth samples join the scale fit (needs the odometry pose).
                                         # ON since depth_eval (36 flights, network on sim, Tello-like odometry):
                                         # with the 20 cm keyframe baseline absrel 0.355 -> 0.336, d25 63.6 ->
                                         # 67.0 %, obstacle err 0.448 -> 0.430, corridor err 141 -> 131 cm, no more
                                         # phantoms / misses; 4.2 ms per depth frame (p95 9.6)
    "DEPTH_STEREO_WIDTH": 480,           # motion stereo works on a frame this wide (cost ~ width^2)
    "DEPTH_STEREO_MIN_BASE_CM": 20.0,    # KEYFRAME baseline: the reference frame is kept until the drone has moved
                                         # this far, then the tracks are triangulated across the whole hop (several
                                         # depth frames). 4 cm (frame to frame: 5-20 cm at 6 Hz) made it WORSE than
                                         # no stereo (absrel 0.412); 12: 0.383, 20: 0.336, 25-30: same + 2.8 % phantoms
    "DEPTH_STEREO_MIN_PARALLAX_DEG": 1.0,
    "DEPTH_STEREO_POSE": "refine",       # "refine": odometry pose refined on the tracks (odometry as the prior);
                                         # "essential": free essential matrix (only the baseline length from
                                         # odometry); "odometry": pose as is (whole-degree yaw / pitch!)
    "DEPTH_STEREO_ROT_SIGMA_DEG": 0.7,   # refine: how far the image may turn the odometry's rotation (1 sigma)
    "DEPTH_SCALE_SMOOTH": 0.8,           # scale EMA: share of the old scale kept per update
    "DEPTH_FLOOR_MAX_CM": 350.0,         # robust fit: floor pixels up to this far join the fit (900 -> 350:
                                         # the near range is what avoidance needs; room-scene misses 27 -> 12 %)
    "DEPTH_FLOOR_MIN_R2": 0.85,         # robust fit: the floor line must explain this much of the floor pixels
    "DEPTH_GATE_TOL": 0.35,              # gate check: depth within +- this fraction of the PnP distance = agrees
    "DEPTH_GATE_CUES": "auto",           # gate check cues: "auto" (both on sim truth, hole only on the network),
                                         # "both", "hole", "range"
    "DEPTH_TTC_WINDOW_S": 0.5,           # time to contact: 1/size line fitted over this much history (s)
    "DEPTH_TTC_MIN_SPAN_S": 0.2,         #   ... and at least this much before a tau is given
    "DEPTH_TTC_TOL": 0.35,               # PnP range vs speed x tau: agree within a factor (1 + this) either way
    "DEPTH_TTC_MIN_SPEED": 25.0,         # cm/s: slower than this the size hardly grows - can't tell
}


def _cfg(name):
    return getattr(config, name, DEFAULTS[name])


class DepthNet:
    """Depth Anything V2 Small via OpenVINO. infer(bgr) -> relative inverse depth (H, W) float32."""

    def __init__(self, size=(252, 196)):
        import openvino as ov
        if not os.path.exists(MODEL):
            import urllib.request
            urllib.request.urlretrieve(URL, MODEL)
        self.w, self.h = size
        core = ov.Core()
        m = core.read_model(MODEL)
        m.reshape({m.inputs[0].get_any_name(): [1, 3, self.h, self.w]})
        self.net = core.compile_model(m, "CPU", {"PERFORMANCE_HINT": "LATENCY"})

    def infer(self, bgr):
        x = cv2.resize(bgr, (self.w, self.h), interpolation=cv2.INTER_AREA)[:, :, ::-1].astype(np.float32) / 255.0
        x = ((x - MEAN) / STD).transpose(2, 0, 1)[None]
        return self.net(x)[0][0].astype(np.float32)


def rays(shape, pitch_deg):
    """Per-pixel ray (right, up) per unit forward distance for a depth image of `shape` (Tello camera model)."""
    H, W = shape
    fx = (W / 2) / math.tan(math.radians(config.HFOV_DEG / 2))
    fy = (H / 2) / math.tan(math.radians(config.VFOV_DEG / 2))
    shift = fy * math.tan(math.radians(pitch_deg + config.CAM_TILT_ACTIVE_DEG))   # (+ the camera's own tilt)
    u = (np.arange(W, dtype=np.float32) + 0.5)[None, :]
    v = (np.arange(H, dtype=np.float32) + 0.5)[:, None]
    return np.broadcast_to((u - W / 2) / fx, (H, W)), np.broadcast_to((H / 2 + shift - v) / fy, (H, W))


class FloorScale:
    """Metric scale for the network: inv_depth ~ a / Z + b, fitted on floor pixels of the lower image rows.
    mode "robust" (DEPTH_SCALE_FIT): floor grown over the whole lower image + metric anchors (motion stereo,
    gate PnP) in the same fit - see _update_robust."""

    def __init__(self, mode=None):
        self.a, self.b = None, 0.0
        self.mode = mode
        self.n_floor = self.n_anchor = 0        # samples behind the last fit (robust mode)
        self.weak = False                       # robust mode: current scale came from a fit that failed the gate

    def update(self, rel, cam_h, pitch, anchors=None):
        """anchors: optional (u, v, z, w) arrays - image fractions (0..1), metric forward depth cm, weight."""
        mode = self.mode or _cfg("DEPTH_SCALE_FIT")
        if mode == "robust" or (anchors is not None and len(anchors[0])):
            if self._update_robust(rel, cam_h, pitch, anchors):
                return True
            # no scale at all yet (too little near floor for the robust fit): the plain fit, marked weak - some
            # depth beats none for the obstacle guard, the next good robust fit replaces it
            if not self._update_plain(rel, cam_h, pitch):
                return False
            self.weak = True
            return True
        return self._update_plain(rel, cam_h, pitch)

    def _update_plain(self, rel, cam_h, pitch):
        H, W = rel.shape
        rx, ry = rays(rel.shape, pitch)
        rows = slice(int(H * 0.72), H)                      # lower image: mostly floor near the drone
        cols = slice(int(W * 0.15), int(W * 0.85))
        r_floor = ry[rows, cols]
        ok = r_floor < -0.05
        if cam_h < 25 or ok.sum() < 50:
            return self.a is not None
        z = cam_h / -r_floor[ok]                            # true floor distance of those pixels
        y = rel[rows, cols][ok]
        inv = 1.0 / z
        keep = (z > 30) & (z < 600)
        if keep.sum() < 50:
            return self.a is not None
        A = np.stack([inv[keep], np.ones(keep.sum())], axis=1)
        sol, *_ = np.linalg.lstsq(A, y[keep], rcond=None)   # (a, b)
        a, b = float(sol[0]), float(sol[1])
        if a <= 0:
            return self.a is not None
        if self.a is None:
            self.a, self.b = a, b
        else:                                               # smooth: one frame can't swing the scale
            self.a, self.b = 0.8 * self.a + 0.2 * a, 0.8 * self.b + 0.2 * b
        return True

    def _update_robust(self, rel, cam_h, pitch, anchors):
        """Weighted fit of rel = a / Z + b over (1) floor pixels and (2) metric anchors.
        Floor: seeded on the lower rows (as before) or on last frame's scale, then every pixel below the horizon
        whose network value agrees with the floor prediction joins (3 rounds; objects standing on the floor look
        NEARER than the floor behind them and drop out by their residual). The grown floor spans a much wider 1/Z
        range than the bottom rows alone, so the offset b is far better determined.
        Quality gate: a wall / big box filling the lower image is not floor - its network value hardly changes over
        rows whose floor distance changes a lot, so the line explains little (R^2 < DEPTH_FLOOR_MIN_R2). Such a fit
        is not learned (last scale kept). With no scale at all yet it is taken anyway, marked weak (= what the plain
        floor fit would do: some depth beats none for the obstacle guard), and the next good fit replaces it."""
        H, W = rel.shape
        rx, ry = rays(rel.shape, pitch)
        sub = (slice(0, H, 2), slice(int(W * 0.08), int(W * 0.92), 2))      # every 2nd pixel: plenty, half the cost
        r_s, y_s = ry[sub], rel[sub]
        cand = r_s < -0.03
        inv_f = np.zeros_like(r_s)
        z_f = np.zeros_like(r_s)
        if cam_h >= 25:
            z_f[cand] = cam_h / -r_s[cand]
            cand &= (z_f > 30) & (z_f < _cfg("DEPTH_FLOOR_MAX_CM"))
            inv_f[cand] = 1.0 / z_f[cand]
        else:
            cand[:] = False
        x_f, v_f = inv_f[cand].astype(np.float64), y_s[cand].astype(np.float64)
        rows = np.broadcast_to(np.arange(0, H, 2)[:, None], r_s.shape)[cand]
        # anchors (motion stereo / gates): sample the network at their pixels
        xa = va = wa = np.zeros(0)
        if anchors is not None and len(anchors[0]):
            u, v, z, w = (np.asarray(a_, np.float64) for a_ in anchors)
            ok = (z > 20) & (z < 1500) & (w > 0)
            iu = np.clip((u[ok] * W).astype(int), 0, W - 1)
            iv = np.clip((v[ok] * H).astype(int), 0, H - 1)
            # corners sit on object outlines: where the network's value jumps within +-2 px the sample could be
            # either side of the edge - keep only anchors on smooth network depth
            nb = np.stack([rel[np.clip(iv + dv, 0, H - 1), np.clip(iu + du, 0, W - 1)]
                           for dv in (-2, 0, 2) for du in (-2, 0, 2)])
            smooth = nb.max(axis=0) < 1.12 * np.maximum(nb.min(axis=0), 1e-3)
            xa, va, wa = 1.0 / z[ok][smooth], rel[iv, iu][smooth].astype(np.float64), w[ok][smooth]
        seed = rows >= int(H * 0.72)
        fit = None
        if self.a is not None and not self.weak:            # last frame's scale is a good start
            fit = self._fit(x_f, v_f, seed, xa, va, wa, self.a, self.b)
        if fit is None or not fit[4]:                       # no / failed prior: start from the lower rows
            f2 = self._fit(x_f, v_f, seed, xa, va, wa, None, None)
            if f2 is not None and (fit is None or f2[4]):
                fit = f2
        if fit is None:
            return self.a is not None
        a, b, nf, na, good = fit
        if not good:
            if self.a is not None:
                return True                                 # keep the last scale
            self.weak = True                                # nothing better yet: take it, replace when possible
            self.a, self.b, self.n_floor, self.n_anchor = a, b, nf, na
            return True
        self.n_floor, self.n_anchor = nf, na
        k = _cfg("DEPTH_SCALE_SMOOTH")
        if self.a is None or self.weak:
            self.a, self.b, self.weak = a, b, False
        else:
            self.a, self.b = k * self.a + (1 - k) * a, k * self.b + (1 - k) * b
        return True

    @staticmethod
    def _fit(x_f, v_f, seed, xa, va, wa, a, b):
        """(a, b, floor samples, anchors, good) or None. a, b = start (None: least squares on the seed rows)."""
        if a is None and seed.sum() < 30 and len(xa) < 8:
            return None
        if a is None and seed.sum() >= 30:
            # start: line through the per-row MEDIANS of the lower rows (every pixel of a row has the same floor
            # distance) - a box covering part of the rows can't drag it, a plain least-squares start would
            xs, vs = x_f[seed], v_f[seed]
            ux, inv_idx = np.unique(xs, return_inverse=True)
            if len(ux) >= 4:
                order = np.lexsort((vs, inv_idx))               # grouped by row, sorted within: one pass
                vs_sorted = vs[order]
                cuts = np.searchsorted(inv_idx[order], np.arange(len(ux) + 1))
                med = np.array([0.5 * (vs_sorted[lo + (hi - lo - 1) // 2] + vs_sorted[lo + (hi - lo) // 2])
                                for lo, hi in zip(cuts[:-1], cuts[1:])])
                A_ = np.stack([ux, np.ones(len(ux))], axis=1)
                (a0, b0), *_ = np.linalg.lstsq(A_, med, rcond=None)
                if a0 > 0:
                    a, b = float(a0), float(b0)
        use = seed.copy()
        keep_a = np.ones(len(xa), bool)
        nf = na = 0
        for _ in range(3):
            if a is not None:
                if len(x_f):
                    pred = a * x_f + b
                    res = v_f - pred
                    mad = float(np.median(np.abs(res[use]))) if use.sum() >= 30 else float(np.median(np.abs(res)))
                    tol = max(2.5 * 1.4826 * mad, 0.04 * float(np.median(np.abs(pred))) + 1e-3)
                    use = np.abs(res) < tol
                else:
                    tol = 0.0
                if len(xa):                                 # anchors: drop the ones far off the current fit
                    pa = a * xa + b
                    ra = va - pa
                    spread = 3.0 * tol if len(x_f) else 2.5 * 1.4826 * float(np.median(np.abs(ra)))  # no floor
                    tol_a = max(spread, 0.25 * float(np.median(np.abs(pa))))
                    keep_a = np.abs(ra) < tol_a
            nf, na = int(use.sum()), int(keep_a.sum())
            if nf < 30 and na < 8:
                return None
            # floor pixels outnumber anchors 100:1 - give the anchors as a group a real say (up to ~1/2 the weight)
            wan = wa[keep_a] * (max(nf, 1) / max(float(wa[keep_a].sum()), 1e-6)) if na else wa[keep_a]
            X = np.concatenate([x_f[use], xa[keep_a]])
            Y = np.concatenate([v_f[use], va[keep_a]])
            Wt = np.concatenate([np.ones(nf), wan])
            sw, sx, sy = Wt.sum(), (Wt * X).sum(), (Wt * Y).sum()
            sxx, sxy = (Wt * X * X).sum(), (Wt * X * Y).sum()
            den = sw * sxx - sx * sx
            if den <= 1e-12:                                # all samples at one distance: scale only, offset kept
                if a is None or sx <= 0:
                    return None
                a = float((sy - b * sw) / sx)
            else:
                a = float((sw * sxy - sx * sy) / den)
                b = float((sy - a * sx) / sw)
            if a <= 0:
                return None
        good = na >= 8
        if not good and nf >= 30:                           # floor only: is it really floor?
            xf, vf = x_f[use], v_f[use]
            if (xf.max() - xf.min()) >= 0.25 * xf.mean():
                ss_tot = float(((vf - vf.mean()) ** 2).sum())
                r2 = 1.0 - float(((vf - (a * xf + b)) ** 2).sum()) / max(ss_tot, 1e-12)
                good = r2 >= _cfg("DEPTH_FLOOR_MIN_R2")
        return a, b, nf, na, good

    def metric(self, rel):
        if self.a is None:
            return None
        with np.errstate(divide="ignore", invalid="ignore"):
            z = self.a / np.maximum(rel - self.b, 1e-3)
        z[(z < 0) | (z > 2000)] = 0
        return z.astype(np.float32)


def corridors(depth, cam_h, pitch):
    """Nearest obstacle (cm) in the CENTRE flight corridor and the LEFT / RIGHT escape corridors.
    depth: metric (cm, 0 = no return). Points within OBST_FLOOR_CM of the floor are floor, not obstacles."""
    rx, ry = rays(depth.shape, pitch)
    valid = depth > 0
    X = depth * rx                                          # lateral (cm, + right)
    Zup = cam_h + depth * ry                                 # height above the floor of each point
    band = valid & (Zup > config.OBST_FLOOR_CM) & (np.abs(Zup - cam_h) < config.OBST_BAND_CM)
    half = config.OBST_CORRIDOR_CM / 2
    out = {}
    for name, lo, hi in (("centre", -half, half), ("left", -half - config.OBST_SIDE_CM, -half),
                         ("right", half, half + config.OBST_SIDE_CM)):
        m = band & (X >= lo) & (X < hi)
        if m.sum() < config.OBST_MIN_PIXELS:
            out[name] = 9999.0
        else:
            out[name] = float(np.percentile(depth[m], 5))   # 5th percentile: robust to a stray pixel
    return out


def obstacle_points(depth, cam_h, pitch, step=3):
    """Obstacle points (forward cm, right cm) from a metric depth image - floor / ceiling excluded, subsampled.
    The flight core keeps them in room coordinates for a few seconds (obstacle MEMORY), so an obstacle that has
    left the camera's 70 deg view (beside the drone) still blocks moving into it."""
    d = depth[::step, ::step]
    rx, ry = rays(depth.shape, pitch)
    rx, ry = rx[::step, ::step], ry[::step, ::step]
    valid = d > 0
    up = cam_h + d * ry
    m = valid & (up > config.OBST_FLOOR_CM) & (np.abs(up - cam_h) < config.OBST_BAND_CM) & (d < config.OBST_VIS_MAX_CM)
    return d[m].astype(np.float32), (d * rx)[m].astype(np.float32)


_USAC = getattr(cv2, "USAC_FAST", cv2.RANSAC)        # OpenCV's faster RANSAC when present (~2 ms vs ~4 ms)


def _skew(v):
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def _refine_pose(R0, t0, xa, xb, f, base, iters=5):
    """Odometry pose change refined on the tracks: rotation (3) + direction of travel (2), Gauss-Newton on the
    Sampson epipolar error (px, Huber-weighted) WITH the odometry as a prior (rotation +-DEPTH_STEREO_ROT_SIGMA_DEG:
    the Tello reports whole degrees; direction +-atan(1.5 cm / baseline)). Without the prior a short, mostly
    forward hop is ambiguous (a small turn looks like a sideways drift - the 'bas-relief' ambiguity), which is why
    the free essential matrix does badly here. xa, xb: normalised rays (x right, y down, z = 1) of the tracks.
    Returns (R, t (cm, length = odometry baseline), inlier mask) or (None, None, None)."""
    if len(xa) < 8 or base <= 0:
        return None, None, None
    tn = t0 / base
    hlp = np.array([1.0, 0.0, 0.0]) if abs(tn[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(tn, hlp)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(tn, e1)
    s_rot = math.radians(_cfg("DEPTH_STEREO_ROT_SIGMA_DEG"))
    s_dir = max(math.atan2(1.5, base), 0.02)
    sig = np.array([s_rot] * 3 + [s_dir] * 2)

    def pose(p):
        td = tn + p[3] * e1 + p[4] * e2
        return cv2.Rodrigues(p[:3].reshape(3, 1))[0] @ R0, td / np.linalg.norm(td)

    def resid(p):
        R, td = pose(p)
        E = _skew(td) @ R
        Ex, Etx = xa @ E.T, xb @ E
        num = (xb * Ex).sum(1)
        den = np.sqrt(Ex[:, 0] ** 2 + Ex[:, 1] ** 2 + Etx[:, 0] ** 2 + Etx[:, 1] ** 2) + 1e-12
        return f * num / den

    p = np.zeros(5)
    prior_J = np.diag(1.0 / sig)
    for _ in range(iters):
        r = resid(p)
        sw = np.sqrt(np.where(np.abs(r) < 1.5, 1.0, 1.5 / np.maximum(np.abs(r), 1e-9)))    # Huber, 1.5 px
        J = np.empty((len(r), 5))
        for j in range(5):
            dp = np.zeros(5)
            dp[j] = 1e-6
            J[:, j] = (resid(p + dp) - r) / 1e-6
        A = np.vstack([J * sw[:, None], prior_J])
        y = np.concatenate([-r * sw, -p / sig])
        step = np.linalg.lstsq(A, y, rcond=None)[0]
        p += step
        if np.abs(step).max() < 1e-6:
            break
    inl = np.abs(resid(p)) < 2.0
    if inl.sum() < 6:
        return None, None, None
    R, td = pose(p)
    return R, td * base, inl


def _cam_axes(yaw_deg):
    """Rows = the level camera's axes (OpenCV: right, down, forward) in the odometry frame (x fwd, y right, z up)."""
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    return np.array([[-s, c, 0.0], [0.0, 0.0, -1.0], [c, s, 0.0]])


class MotionStereo:
    """MOTION STEREO with the one camera: the drone's own movement between two frames is the stereo baseline.

    Corners found in the previous frame are tracked into the new one (pyramidal Lucas-Kanade, forward-backward
    checked). The odometry gives both camera poses (position + yaw; pitch from the IMU), so every track is two rays
    from two known points -> triangulated (closest point of the two rays). Kept: tracks with enough parallax (a
    point straight ahead on a forward flight has none - the epipole), a small ray gap and depth in front of both
    cameras. Output = sparse METRIC depth samples (u, v, z, weight) for the current frame; FloorScale uses them as
    anchors. Cost ~3-5 ms at 480 px wide (FAST corners + 2-level LK both ways).
    pose = (x, y, z, yaw_deg) in the odometry frame (cm). Moving people / a wrong pose give outliers - the scale fit
    is robust to a share of them."""

    def __init__(self, width=None):
        self.width = width
        self.prev = None                # (gray, pose, pitch, corners Nx1x2)
        self.last = None                # last result (u, v, z, w)
        self.tracks = 0
        self._fast = cv2.FastFeatureDetector_create(threshold=12, nonmaxSuppression=True)

    def reset(self):
        self.prev = None

    def update(self, frame, pose, pitch):
        W = int(self.width or _cfg("DEPTH_STEREO_WIDTH"))
        h0, w0 = frame.shape[:2]
        H = int(round(W * h0 / w0))
        g = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        g = cv2.resize(g, (W, H), interpolation=cv2.INTER_AREA)
        pose = tuple(float(p) for p in pose)
        out = None
        prev = self.prev
        if prev is not None and prev[3] is not None and len(prev[3]) >= 8:
            base = math.dist(pose[:3], prev[1][:3])
            if _cfg("DEPTH_STEREO_MIN_BASE_CM") <= base <= 150:
                out = self._triangulate(prev, g, pose, float(pitch), W, H)
            elif base < _cfg("DEPTH_STEREO_MIN_BASE_CM"):
                # hovering: keep the OLD frame as the reference until the baseline is long enough
                self.last = None
                return None
        # FAST corners (strongest 200): <1 ms at 480 px where Shi-Tomasi took ~8 ms
        kps = sorted(self._fast.detect(g), key=lambda k_: -k_.response)[:200]
        pts = np.float32([k_.pt for k_ in kps]).reshape(-1, 1, 2) if kps else None
        self.prev = (g, pose, float(pitch), pts)
        self.last = out
        return out

    def _triangulate(self, prev, g, pose, pitch, W, H):
        g0, pose0, pitch0, p0 = prev
        lk = dict(winSize=(15, 15), maxLevel=2, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03))
        p1, st, _ = cv2.calcOpticalFlowPyrLK(g0, g, p0, None, **lk)
        if p1 is None:
            return None
        mode = _cfg("DEPTH_STEREO_POSE")
        if mode == "essential":
            ok = st.reshape(-1) == 1                        # the RANSAC removes bad tracks
        else:                                               # forward-backward check (track back = same corner)
            pb, st2, _ = cv2.calcOpticalFlowPyrLK(g, g0, p1, None, **lk)
            fb = np.linalg.norm((p0 - pb).reshape(-1, 2), axis=1)
            ok = (st.reshape(-1) == 1) & (st2.reshape(-1) == 1) & (fb < 0.7)
        a, b = p0.reshape(-1, 2)[ok].astype(np.float64), p1.reshape(-1, 2)[ok].astype(np.float64)
        b_in = (b[:, 0] >= 0) & (b[:, 0] < W) & (b[:, 1] >= 0) & (b[:, 1] < H)
        a, b = a[b_in], b[b_in]
        self.tracks = len(a)
        if len(a) < 6:
            return None
        fx = (W / 2) / math.tan(math.radians(config.HFOV_DEG / 2))
        fy = (H / 2) / math.tan(math.radians(config.VFOV_DEG / 2))
        # odometry pose change -> camera a -> camera b (OpenCV axes: x right, y down, z forward)
        Ma, Mb = _cam_axes(pose0[3]), _cam_axes(pose[3])
        R = Mb @ Ma.T
        t = Mb @ (np.array(pose0[:3]) - np.array(pose[:3]))
        base = float(np.linalg.norm(t))
        if mode == "essential":
            # the Tello reports yaw / pitch in WHOLE degrees: +-0.5 deg is ~3 px at 480 px - as big as the
            # parallax itself. Rotation + direction of travel from the image (essential matrix, RANSAC), only the
            # LENGTH of the baseline from the odometry. Tracks that don't fit (moving people) drop out here too.
            K = np.array([[fx, 0, W / 2], [0, fy, H / 2], [0, 0, 1.0]])
            try:
                E, inl = cv2.findEssentialMat(a, b, K, method=_USAC, prob=0.99, threshold=1.0, maxIters=200)
            except cv2.error:
                E = None
            if E is None or E.shape[0] < 3 or inl is None or int(inl.sum()) < 8:
                return None
            # of the 4 (R, t) an essential matrix allows, take the one nearest the odometry (no cheirality pass
            # needed: the odometry knows which way we flew)
            R1, R2, te = cv2.decomposeEssentialMat(E[:3])
            Re = R1 if np.trace(R1 @ R.T) > np.trace(R2 @ R.T) else R2
            te = te.reshape(3)
            ce, co = -Re.T @ te, -R.T @ t                  # camera b's centre in camera a, image vs odometry
            if float(ce @ co) < 0:
                te, ce = -te, -ce
            if float(ce @ co) < math.cos(math.radians(40)) * np.linalg.norm(ce) * base:
                return None                                 # image and odometry disagree on the direction: skip
            R, t = Re, te * base
            sel = inl.reshape(-1) > 0                       # RANSAC inliers (moving people etc. drop out)
            a, b = a[sel], b[sel]
            cya = cyb = H / 2
        else:                                               # pitch from the IMU = vertical shift of the image
            cya = H / 2 + fy * math.tan(math.radians(pitch0))
            cyb = H / 2 + fy * math.tan(math.radians(pitch))
        da = np.stack([(a[:, 0] - W / 2) / fx, (a[:, 1] - cya) / fy, np.ones(len(a))], axis=1)
        xb = np.stack([(b[:, 0] - W / 2) / fx, (b[:, 1] - cyb) / fy, np.ones(len(b))], axis=1)
        if mode == "refine":
            R, t, inl = _refine_pose(R, t, da, xb, fx, base)
            if R is None:
                return None
            da, xb, b = da[inl], xb[inl], b[inl]
        db = xb @ R                                         # camera b's rays in camera a (R^T x)
        w0 = R.T @ t                                        # = camera a's origin minus camera b's centre
        aa, bb, cc = (da * da).sum(1), (da * db).sum(1), (db * db).sum(1)
        dd, ee = da @ w0, db @ w0
        den = aa * cc - bb * bb
        with np.errstate(divide="ignore", invalid="ignore"):
            s = (bb * ee - cc * dd) / den
            z = (aa * ee - bb * dd) / den               # depth in the NEW camera (its ray has z = 1)
            cosp = bb / np.sqrt(aa * cc)
        par = np.degrees(np.arccos(np.clip(cosp, -1, 1)))
        gap = np.linalg.norm(w0 + s[:, None] * da - z[:, None] * db, axis=1)
        rng_b = z * np.sqrt(cc)
        keep = (den > 1e-12) & (s > 20) & (z > 20) & (z < 1500) & (par >= _cfg("DEPTH_STEREO_MIN_PARALLAX_DEG")) \
            & (gap < 2.5 * rng_b / fx + 1.0)
        if keep.sum() < 4:
            return None
        u, v, z = b[keep, 0] / W, b[keep, 1] / H, z[keep]
        w = np.clip(par[keep] / 4.0, 0.1, 1.0)         # more parallax -> better depth
        return u.astype(np.float32), v.astype(np.float32), z.astype(np.float32), w.astype(np.float32)


_UNIT_SQ = np.float32([[-1, -1], [1, -1], [1, 1], [-1, 1]])


def _round_quad(q):
    q = np.asarray(q, np.float64).reshape(4, 2)
    c = q.mean(axis=0)
    return q[np.argsort(np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0]))]   # TL TR BR BL for an upright square


def _gate_poly(Hm, k, ring, n=28):
    """The opening grown by k, through the opening's own perspective (a gate seen at an angle gets an angled
    frame): square -> its 4 corners, ring -> the ellipse inscribed in the opening's quad."""
    if ring:
        th = np.linspace(0, 2 * math.pi, n, endpoint=False)
        pts = np.stack([np.cos(th), np.sin(th)], axis=1) * k
    else:
        pts = _UNIT_SQ * k
    return cv2.perspectiveTransform(pts.reshape(-1, 1, 2).astype(np.float32), Hm).reshape(-1, 2)


def _blank_check():
    return {"ok": None, "range": None, "ratio": None, "agree": 0.0, "hole": None, "n": 0}


def gate_depth_check(depth, quad, pnp_dist, pitch=0.0, outer=None, tol=None, frame_size=None, ring=False,
                     cues="both"):
    """Cross-check a gate's PnP distance against a metric depth image - for rejecting PHANTOM gates.

    quad: the opening's 4 corners in frame pixels (any order round the quad; det.keypoints - for a ring, the
    corners of the ellipse's box, ring=True), outer: the outer frame's 4 corners if known (det.outer), else the
    opening grown by GATE_OUTER_CM / GATE_OPENING_CM (ring: x1.15).
    Two cues:
      * range   - the frame's BARS (between opening and outer edge) must be at the PnP distance (+- tol)
      * hole    - the OPENING must be a hole: what is seen through it is behind the plane of the bars (or nothing).
                  Scale-free, so it still works on the network's depth: a poster / painted square / box face fails.
    cues: "both" (metric depth you trust: simulator truth), "hole" (network depth: its thin-bar ranges are too
    rough for the range cue - measured with tools/depth_eval.py), "range".
    Returns {"ok": True (agrees) / False (disagrees: phantom?) / None (can't tell: too few depth pixels),
             "range": median bar range cm, "ratio": range / pnp_dist, "agree": share of bar pixels within tol,
             "hole": share of opening pixels behind the bars' plane, "n": bar pixels used}."""
    tol = _cfg("DEPTH_GATE_TOL") if tol is None else tol
    out = _blank_check()
    if depth is None or quad is None or len(quad) != 4 or not pnp_dist or pnp_dist <= 0:
        return out
    H, W = depth.shape
    fw, fh = frame_size or (config.FRAME_W, config.FRAME_H)
    sc = np.array([W / fw, H / fh])
    q = _round_quad(quad) * sc
    Hm = cv2.getPerspectiveTransform(_UNIT_SQ, q.astype(np.float32))
    if outer is not None and len(outer) == 4:
        od = _round_quad(outer) * sc
    else:
        k = 1.15 if ring else ((config.GATE_OUTER_CM / config.GATE_OPENING_CM) if config.GATE_OUTER_CM else 1.3)
        od = _gate_poly(Hm, max(k, 1.12), ring)
    qd = _gate_poly(Hm, 0.94, True) if ring else q
    x1, y1 = np.floor(od.min(axis=0)).astype(int) - 1
    x2, y2 = np.ceil(od.max(axis=0)).astype(int) + 2
    x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, W), min(y2, H)
    if x2 - x1 < 3 or y2 - y1 < 3:
        return out
    off = np.array([x1, y1])
    m_out = np.zeros((y2 - y1, x2 - x1), np.uint8)
    m_in = np.zeros_like(m_out)
    cv2.fillPoly(m_out, [np.round(od - off).astype(np.int32)], 1)
    cv2.fillPoly(m_in, [np.round(qd - off).astype(np.int32)], 1)
    hole_core = cv2.erode(m_in, np.ones((3, 3), np.uint8)) if min(m_in.shape) > 6 else m_in
    bar = (m_out > 0) & (m_in == 0)
    rx, ry = rays(depth.shape, pitch)
    rx, ry = rx[y1:y2, x1:x2], ry[y1:y2, x1:x2]
    d = depth[y1:y2, x1:x2]
    rng = d * np.sqrt(1.0 + rx ** 2 + ry ** 2)
    bm = bar & (d > 0)
    br = rng[bm]
    out["n"] = int(br.size)
    if br.size < 6:
        return out
    near = np.abs(br / pnp_dist - 1.0) < tol
    out["agree"] = float(near.mean())
    # the bars' range: the cluster nearest the PnP distance when present (bars are thin - some bar pixels show
    # the background), else the near quantile (the frame is in front of whatever is behind it)
    bar_rng = float(np.median(br[near])) if near.sum() >= 4 else float(np.percentile(br, 30))
    out["range"], out["ratio"] = bar_rng, bar_rng / pnp_dist
    inner = hole_core > 0
    if inner.sum() >= 6:                                    # (an opening seen almost edge-on: can't tell)
        # plane of the bars: 1 / depth is affine in the ray (rx, ry) for any plane -> fit it on the bar pixels
        # at the gate's range, then 'hole' = seen BEHIND that plane (works for a gate seen at an angle, and for
        # the floor seen through a low gate from above)
        sel = np.abs(rng / bar_rng - 1.0) < tol
        pb = bm & sel
        z_in = None
        if pb.sum() >= 8:
            A = np.stack([np.ones(int(pb.sum())), rx[pb], ry[pb]], axis=1)
            coef, *_ = np.linalg.lstsq(A, 1.0 / d[pb], rcond=None)
            inv = coef[0] + coef[1] * rx[inner] + coef[2] * ry[inner]
            if (inv > 0).all():
                z_in = 1.0 / inv
        if z_in is None:                                    # too few bar pixels for a plane: the bars' median
            z_in = np.full(int(inner.sum()), float(np.median(d[pb])) if pb.any() else bar_rng)
        di = d[inner]
        out["hole"] = float(((di <= 0) | (di > z_in * 1.04 + 8.0)).mean())
    agrees = out["agree"] >= 0.25 or cues == "hole"
    holed = out["hole"] is None or out["hole"] >= 0.4 or cues == "range"
    out["ok"] = bool(agrees and holed)
    return out


# ---------------------------------------------------------------- time to contact (scale-free range cross-check)
def outline_size(quad=None, ellipse=None):
    """Image size of a gate outline (px) that changes as 1 / distance: sqrt of the quad's area (averages the 4
    corners' noise; an angled gate's foreshortening hardly changes over a short approach), or sqrt(w * h) of a
    ring's ellipse (cx, cy, w, h). None if neither is usable."""
    if ellipse is not None:
        return math.sqrt(max(float(ellipse[2]) * float(ellipse[3]), 0.0)) or None
    if quad is None or len(quad) != 4:
        return None
    q = _round_quad(quad)
    x, y = q[:, 0], q[:, 1]
    a = 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
    return math.sqrt(a) if a > 1.0 else None


class GateTTC:
    """TIME TO CONTACT from the growth of ONE gate's outline - needs no metric scale, no gate size, no depth net.

    Image size s = f S / Z, so tau = s / (ds/dt) = Z / closing speed (s to reach the gate plane). Frame-to-frame
    ds/dt is noise, so the fit is over a short window: 1/s = Z / (f S) is LINEAR in time at constant speed - a line
    through 1/s over the last `window` s gives tau = (1/s)_now / -slope (the line's value at the newest sample).
      * time the commit:          tau (s) itself
      * sanity-check PnP range:   ttc_range_check(pnp forward distance, tau, forward speed) - range ~ speed x tau
    A size jump the line can't explain (another gate / a bad outline) restarts the history. Feed one tracked gate
    (reset() when the tracked gate changes)."""

    def __init__(self, window=None, min_span=None):
        self.window = window if window is not None else _cfg("DEPTH_TTC_WINDOW_S")
        self.min_span = min_span if min_span is not None else _cfg("DEPTH_TTC_MIN_SPAN_S")
        self.hist = []              # [(t, 1/s)]
        self.tau = None             # s to the gate plane (math.inf: not closing), None: not enough history
        self.n = 0

    def reset(self):
        self.hist = []
        self.tau, self.n = None, 0

    def update(self, t, quad=None, size=None, ellipse=None):
        """t: frame time (s); the outline as quad (4 corners px) / ellipse, or its size (px). -> tau or None."""
        s = size if size is not None else outline_size(quad, ellipse)
        if not s or s <= 2:
            return self.tau
        inv = 1.0 / float(s)
        if self.hist:
            t_last, i_last = self.hist[-1]
            if t <= t_last:                                 # same / older frame: ignore
                return self.tau
            pred = self._predict(t)
            ref = pred if pred is not None else i_last
            if abs(inv / ref - 1.0) > 0.25 or t - t_last > 0.5:   # another gate / a gap: start over
                self.hist = []
        self.hist.append((float(t), inv))
        while self.hist and self.hist[0][0] < t - self.window:
            self.hist.pop(0)
        self.tau = self._fit()
        return self.tau

    def _line(self):
        if len(self.hist) < 3 or self.hist[-1][0] - self.hist[0][0] < self.min_span:
            return None
        h = np.asarray(self.hist, np.float64)
        tt = h[:, 0] - h[-1, 0]
        slope, icpt = np.polyfit(tt, h[:, 1], 1)
        return float(slope), float(icpt)

    def _predict(self, t):
        ln = self._line()
        if ln is None:
            return None
        v = ln[1] + ln[0] * (t - self.hist[-1][0])
        return v if v > 0 else None

    def _fit(self):
        ln = self._line()
        self.n = len(self.hist)
        if ln is None:
            return None
        slope, icpt = ln
        if icpt <= 0:
            return None
        if slope >= -1e-12:
            return math.inf                                 # not closing in (hovering / backing off)
        return icpt / -slope


def ttc_range(tau, v_closing):
    """Distance to the gate PLANE along the line of flight (cm) ~ closing speed (cm/s, along the camera axis:
    Odometry.forward_speed()) x tau. None if tau / the speed can't tell (hovering, receding)."""
    if tau is None or not math.isfinite(tau) or v_closing is None or v_closing <= 0:
        return None
    return float(v_closing) * float(tau)


def ttc_range_check(pnp_fwd, tau, v_closing, tol=None, min_speed=None):
    """Does the gate's PnP range agree with speed x time-to-contact? pnp_fwd: the PnP gate centre's FORWARD
    distance (cm, GatePose.center[2] in the level frame - tau measures the depth along the line of flight, not the
    slant range). Scale-free on the image side, so a phantom with the wrong size (poster, a gate of another size, a
    far gate taken for a near one) fails it. Returns {"ok": True / False / None (can't tell: too slow, no tau),
    "range": speed x tau cm, "ratio": range / pnp_fwd}."""
    tol = _cfg("DEPTH_TTC_TOL") if tol is None else tol
    min_speed = _cfg("DEPTH_TTC_MIN_SPEED") if min_speed is None else min_speed
    out = {"ok": None, "range": None, "ratio": None}
    if not pnp_fwd or pnp_fwd <= 0 or v_closing is None or v_closing < min_speed:
        return out
    r = ttc_range(tau, v_closing)
    if r is None:
        if tau is not None and math.isinf(tau):             # flying at it but it doesn't grow: far beyond PnP
            out["ok"] = False
        return out
    out["range"], out["ratio"] = r, r / pnp_fwd
    out["ok"] = bool(abs(math.log(max(out["ratio"], 1e-6))) < math.log(1.0 + tol))
    return out


class MetricDepth:
    """Network output -> metric depth (cm): floor scale, plus motion-stereo anchors when DEPTH_STEREO is on and the
    frame comes with its odometry pose. Shared by DepthWorker and tools/depth_eval.py (what is measured is what
    flies)."""

    def __init__(self, mode=None):
        self.scale = FloorScale(mode)
        self.stereo = MotionStereo()
        self.anchors = None

    def update(self, rel, frame, cam_h, pitch, pose=None):
        self.anchors = None
        if _cfg("DEPTH_STEREO") and pose is not None and frame is not None:
            self.anchors = self.stereo.update(frame, pose, pitch)
        if not self.scale.update(rel, cam_h, pitch, self.anchors):
            return None
        return self.scale.metric(rel)


class DepthWorker:
    """Background thread: newest frame -> metric depth + corridor clearances (network or simulator truth)."""

    def __init__(self, drone, log=print):
        self.drone, self.log = drone, log
        self._lock = threading.Lock()
        self._job = None
        self._evt = threading.Event()
        self.depth = None           # latest metric depth image (cm)
        self.clear = None           # latest corridor clearances
        self.t = 0.0
        self.fps = 0.0
        self.source = None
        self.metric = MetricDepth()
        self.scale = self.metric.scale
        self.ok = False

    def start(self):
        threading.Thread(target=self._run, daemon=True, name="depth").start()
        return self

    def submit(self, frame, cam_h, pitch, pose=None):
        """pose: optional odometry (x, y, z, yaw_deg) of this frame - enables motion stereo (DEPTH_STEREO)."""
        with self._lock:
            self._job = (frame, float(cam_h), float(pitch), time.time(), pose)
        self._evt.set()

    def _run(self):
        src = config.DEPTH_SOURCE
        if src == "auto":
            src = "sim" if getattr(self.drone, "is_sim", False) and hasattr(self.drone, "world") else "net"
        net = None
        if src == "net":
            try:
                net = DepthNet()
            except Exception as e:
                self.log(f"[depth] depth network unavailable ({e}) - obstacle avoidance off")
                return
        self.source = src
        self.ok = True
        self.log(f"[depth] obstacle sensing on ({'Depth Anything V2 network' if net else 'simulator ground truth'})")
        last = time.time()
        while True:
            if not self._evt.wait(0.5):
                continue
            self._evt.clear()
            with self._lock:
                job = self._job
            if job is None:
                continue
            frame, cam_h, pitch, t, pose = job
            try:
                if net is None:
                    depth = self.drone.world.render_depth(scale=0.25)
                else:
                    rel = net.infer(frame)
                    depth = self.metric.update(rel, frame, cam_h, pitch, pose)
                    if depth is None:
                        continue
                clear = corridors(depth, cam_h, pitch)
                pts = obstacle_points(depth, cam_h, pitch)
                from .mapping import cloud_from_depth, scan_from_depth
                self.scan = scan_from_depth(depth, cam_h, pitch)
                self.cloud = (cloud_from_depth(depth, cam_h, pitch, frame=frame if config.CLOUD_COLOUR else None)
                              if config.CLOUD_ON else None)
            except Exception as e:
                self.log(f"[depth] frame skipped ({e})")
                continue
            now = time.time()
            with self._lock:
                self.depth, self.clear, self.t, self.pts = depth, clear, t, pts
            self.fps = 0.8 * self.fps + 0.2 / max(now - last, 1e-3)
            last = now

    def latest(self):
        with self._lock:
            return self.depth, self.clear, self.t, getattr(self, "pts", None)

    def gate_check(self, quad, pnp_dist, pitch=0.0, outer=None, ring=False, max_age=0.35):
        """gate_depth_check on the newest depth image (None verdict if there is none, or it is older than
        max_age s - the drone has moved and the gate's pixels with it). Cues (DEPTH_GATE_CUES "auto"): range + hole
        on simulator truth, hole only on the network's depth."""
        depth, _, t, _ = self.latest()
        if depth is None or time.time() - t > max_age:
            return _blank_check()
        cues = _cfg("DEPTH_GATE_CUES")
        if cues == "auto":
            cues = "both" if self.source == "sim" else "hole"
        return gate_depth_check(depth, quad, pnp_dist, pitch, outer, ring=ring, cues=cues)


def depth_colour(depth, size):
    """Colour picture of a depth image for the ground station (near = bright)."""
    near = np.clip(1.0 - depth / config.OBST_VIS_MAX_CM, 0, 1) * (depth > 0)
    img = cv2.applyColorMap((near * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    return cv2.resize(img, size, interpolation=cv2.INTER_NEAREST)
