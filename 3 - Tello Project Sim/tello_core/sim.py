"""Tello flight simulator: physics, collisions, gate passes, synthetic camera, ground-truth detections.

World frame: x forward (takeoff heading), y right, z up, all in cm.
Yaw is degrees clockwise from +x toward +y, the same sign as Tello rc yaw.
"""

import math
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import config
from .types import Detection, DroneState, Gesture

G_CMS2 = 981.0


# ============================================================ world objects
@dataclass
class SimObject:
    name: str
    cls: str
    pos: tuple                       # x, y, z_base (cm)
    size: tuple                      # depth(x), width(y), height(z) (cm)
    color: tuple = (60, 60, 200)     # BGR
    kind: str = "box"                # box | person | gate
    yaw: float = 0.0                 # gates only: direction the gate faces
    path: object = None              # fn(t) -> (x, y, heading) for moving people
    gestures: list = field(default_factory=list)   # [(t0, t1, Gesture)]
    opening: float = config.GATE_OPENING_CM        # gates only
    bar: float = 10.0                              # gates only: frame thickness

    def at(self, t):
        if self.path is not None:
            x, y, _ = self.path(t)
            return np.array([x, y, self.pos[2]], dtype=float)
        return np.array(self.pos, dtype=float)

    def gesture_at(self, t):
        for t0, t1, g in self.gestures:
            if t0 <= t < t1:
                return g
        return Gesture.NONE

    def prims(self, t):
        """Return a list of (corners(8,3), color) boxes that make up this object."""
        if self.path is None:
            key = (tuple(self.pos), self.yaw, self.color)
            cache = getattr(self, "_cache", None)
            if cache is not None and cache[0] == key:
                return cache[1]
            out = self._prims(t)
            self._cache = (key, out)
            return out
        return self._prims(t)

    def _prims(self, t):
        p = self.at(t)
        if self.kind == "gate" and getattr(self, "shape", "square") == "ring":
            return ring_bars(p + [0, 0, self.bar + self.opening / 2], self.yaw, self.opening, self.bar, self.color)
        if self.kind == "gate":
            corner = getattr(self, "corner_color", None)
            if corner is None and config.SIM_GATE_CORNERS:     # PVC + pool-noodle gates: bare corner joints
                corner = config.SIM_GATE_CORNER_COLOR
            return gate_bars(p, self.yaw, self.opening, self.bar, self.color, getattr(self, "opening_h", None),
                             hanging=getattr(self, "hanging", False), depth=getattr(self, "depth", None),
                             corner=corner, corner_ext=config.SIM_GATE_CORNER_CM if corner is not None else 0.0,
                             open_bottom=getattr(self, "open_bottom", False), up_ext=getattr(self, "up_ext", 0.0))
        if self.kind == "person":
            d, w, h = self.size
            legs = box_corners(p, d * 0.8, w * 0.8, h * 0.47, 0)
            torso = box_corners(p + [0, 0, h * 0.47], d, w, h * 0.38, 0)
            head = box_corners(p + [0, 0, h * 0.86], d * 0.7, w * 0.45, h * 0.14, 0)
            return [(legs, (70, 50, 40)), (torso, self.color), (head, (140, 170, 210))]
        d, w, h = self.size
        return [(box_corners(p, d, w, h, 0), self.color)]

    def bbox_corners(self, t):
        """Corners that define the detection box (gate -> the opening only)."""
        p = self.at(t)
        if self.kind == "gate":
            half = self.opening / 2
            c = p + [0, 0, self.bar + half]
            hx, hy = _yaw_vecs(self.yaw)
            pts = []
            for s in (-1, 1):
                for zz in (-1, 1):
                    pts.append(c + hy * s * half + np.array([0, 0, zz * half]))
            return np.array(pts)
        d, w, h = self.size
        return box_corners(p, d, w, h, 0)


def _yaw_vecs(yaw_deg):
    r = math.radians(yaw_deg)
    fwd = np.array([math.cos(r), math.sin(r), 0.0])
    right = np.array([-math.sin(r), math.cos(r), 0.0])
    return fwd, right


def box_corners(base_center, d, w, h, yaw_deg):
    fwd, right = _yaw_vecs(yaw_deg)
    base = np.asarray(base_center, dtype=float)
    pts = []
    for sz in (0, 1):
        for sx in (-1, 1):
            for sy in (-1, 1):
                pts.append(base + fwd * sx * d / 2 + right * sy * w / 2 + np.array([0, 0, sz * h]))
    return np.array(pts)


def oriented_box(base_center, ax_d, ax_w, ax_up, d, w, h):
    """Box corners like box_corners() but along arbitrary unit axes (depth, width, up)."""
    base = np.asarray(base_center, dtype=float)
    pts = []
    for sz in (0, 1):
        for sx in (-1, 1):
            for sy in (-1, 1):
                pts.append(base + ax_d * sx * d / 2 + ax_w * sy * w / 2 + ax_up * sz * h)
    return np.array(pts)


def ring_bars(center, yaw, diameter, band, color, ceiling=300.0, segments=24):
    """Circular gate (ICONIP style): a ring of `diameter` (inner) and `band` thickness facing `yaw`, hanging
    from the ceiling on a rope."""
    fwd, right = _yaw_vecs(yaw)
    up = np.array([0.0, 0.0, 1.0])
    c = np.asarray(center, dtype=float)
    r_in = diameter / 2
    seg = 2 * math.pi * (r_in + band / 2) / segments * 1.08
    prims = []
    for k in range(segments):
        th = 2 * math.pi * (k + 0.5) / segments
        radial = right * math.cos(th) + up * math.sin(th)
        tangent = -right * math.sin(th) + up * math.cos(th)
        prims.append((oriented_box(c + radial * r_in, fwd, tangent, radial, 4.0, seg, band), color))
    top = c[2] + r_in + band
    if top < ceiling:
        prims.append((box_corners(c + [0, 0, r_in + band], 1.5, 1.5, ceiling - top, 0), (90, 90, 90)))
    return prims


def _frame_prims(c, right, o, oh, bar, d, yaw, color, corner=None, ext=0.0):
    """The frame's boxes. corner = a different colour for the 4 CORNERS (PVC gates: bare white elbow joints where
    the pool noodles stop), each reaching `ext` cm along the bars past the corner square."""
    leg_h, outer = bar, o + 2 * bar
    if corner is None:
        prims = [(box_corners(c + [0, 0, leg_h - bar], d, outer, bar, yaw), color),     # bottom & top bars
                 (box_corners(c + [0, 0, leg_h + oh], d, outer, bar, yaw), color)]
        for s in (-1, 1):                                                               # side bars
            prims.append((box_corners(c + right * s * (o / 2 + bar / 2) + [0, 0, leg_h], d, bar, oh, yaw), color))
        return prims
    prims = [(box_corners(c + [0, 0, leg_h - bar], d, o - 2 * ext, bar, yaw), color),
             (box_corners(c + [0, 0, leg_h + oh], d, o - 2 * ext, bar, yaw), color)]
    p = config.SIM_GATE_PIPE_CM                       # the bare PVC pipe / elbow: thinner than the noodle on it
    xs = o / 2 + bar / 2                              # side bars' centre line
    for s in (-1, 1):
        prims.append((box_corners(c + right * s * xs + [0, 0, leg_h + ext], d, bar, oh - 2 * ext, yaw), color))
        for zc, up in ((leg_h - bar / 2, -1), (leg_h + oh + bar / 2, 1)):   # bottom / top bar centre lines
            # horizontal pipe from where the noodle stops to the corner, and the vertical one down / up to the side bar
            w_h = xs - (o / 2 - ext) + p / 2
            prims.append((box_corners(c + right * s * ((o / 2 - ext) + w_h / 2) + [0, 0, zc - p / 2], p, w_h, p, yaw),
                          corner))
            z_lo, z_hi = (zc - p / 2, leg_h + ext) if up < 0 else (leg_h + oh - ext, zc + p / 2)
            prims.append((box_corners(c + right * s * xs + [0, 0, z_lo], p, p, z_hi - z_lo, yaw), corner))
    return prims


def _open_frame_prims(c, fwd, right, o, oh, bar, d, yaw, color, corner, up_ext):
    """The classroom's real gates (11-05 photos): pool noodles on PVC - a TOP bar and two side posts, NO bottom bar;
    the posts' noodles stop at the opening's bottom, white PVC pipe goes on down to T-feet on the floor; white elbow
    joints at the top corners; posts may carry on up (a stacked gate above). Opening bottom = c.z + bar."""
    white = corner if corner is not None else (235, 235, 235)
    p = config.SIM_GATE_PIPE_CM
    xs = o / 2 + bar / 2
    z_bot, z_top = float(c[2]) + bar, float(c[2]) + bar + oh            # opening bottom / top
    prims = [(box_corners(c + [0, 0, z_top - c[2]], d, o, bar, yaw), color)]   # top bar (between the joints)
    for s in (-1, 1):
        pc = c + right * s * xs
        prims.append((box_corners(pc + [0, 0, bar], d, bar, oh, yaw), color))       # side noodle: opening height
        prims.append((box_corners(pc + [0, 0, z_top - c[2]], bar * 1.1, bar * 1.1, bar, yaw), white))   # elbow
        if up_ext > 0:                                                              # post carries on up
            prims.append((box_corners(pc + [0, 0, z_top - c[2] + bar], d, bar, up_ext, yaw), color))
        prims.append((box_corners(pc - [0, 0, c[2]], p, p, z_bot, yaw), white))    # PVC down to the floor
        foot = pc.copy()
        foot[2] = 0.0
        prims.append((box_corners(foot, 50, p, p, yaw), white))                    # T-foot along the flight axis
    return prims


def gate_bars(base, yaw, opening, bar, color, opening_h=None, hanging=False, ceiling=300.0, depth=None,
              corner=None, corner_ext=0.0, open_bottom=False, up_ext=0.0):
    """Four bars forming a frame (square unless opening_h is given) standing on two legs - or hanging from the
    ceiling on two ropes (hanging=True). Faces `yaw`. depth = frame depth along the flight axis (default: the bar
    width; AI-GP frames are 60 cm wide but only 26 cm deep); corner = colour of bare corner joints (see _frame_prims).
    open_bottom = the real classroom noodle gates: top bar + posts on PVC feet, no bottom bar (_open_frame_prims)."""
    d = depth or bar
    fwd, right = _yaw_vecs(yaw)
    o = opening
    oh = opening_h or opening
    c = np.asarray(base, dtype=float)
    if open_bottom and not hanging:
        return _open_frame_prims(c, fwd, right, o, oh, bar, d, yaw, color, corner, up_ext)
    prims = _frame_prims(c, right, o, oh, bar, d, yaw, color, corner, corner_ext)
    if hanging:
        top = float(base[2]) + bar + oh + bar
        for s in (-1, 1):
            pc = c + right * s * (opening / 2 + bar / 2)
            if top < ceiling:
                prims.append((box_corners(pc + [0, 0, top - base[2]], 1.5, 1.5, ceiling - top, yaw), (90, 90, 90)))
        return prims
    leg_h = bar                       # opening bottom sits `bar` cm above base z
    # stand legs down to floor
    if c[2] > 0:
        for s in (-1, 1):
            pc = c + right * s * (o / 2 + bar / 2)
            prims.append((box_corners(pc - [0, 0, c[2]], 4, 4, c[2] + leg_h - bar, yaw), (80, 80, 80)))
    return prims


# ============================================================ camera
class Camera:
    def __init__(self, w=config.FRAME_W, h=config.FRAME_H):
        self.w, self.h = w, h
        self.fx = (w / 2) / math.tan(math.radians(config.HFOV_DEG / 2))
        self.fy = (h / 2) / math.tan(math.radians(config.VFOV_DEG / 2))
        self.cx, self.cy = w / 2, h / 2

    def to_cam(self, pts, pos, yaw):
        """World points -> camera coords (forward, right, up)."""
        fwd, right = _yaw_vecs(yaw)
        rel = np.asarray(pts, dtype=float) - pos
        return np.stack([rel @ fwd, rel @ right, rel[:, 2]], axis=1)

    def project(self, cam_pts, pitch_deg=0.0):
        # camera is fixed to the body: nose-down (negative pitch) tilts it down -> scene moves UP
        shift = self.fy * math.tan(math.radians(pitch_deg))
        f = cam_pts[:, 0]
        u = self.cx + self.fx * cam_pts[:, 1] / f
        v = self.cy - self.fy * cam_pts[:, 2] / f + shift
        return np.stack([u, v], axis=1)


class _View:
    """A camera pose for the renderer. pitch: the Tello camera's body pitch (applied as an image shift, as
    before); tilt: a real downward tilt (degrees) for the third-person chase camera."""

    def __init__(self, cam, pos, yaw, pitch=0.0, tilt=0.0):
        self.cam, self.pos, self.yaw, self.pitch, self.tilt = cam, np.asarray(pos, float), yaw, pitch, tilt
        self._ct, self._st = math.cos(math.radians(tilt)), math.sin(math.radians(tilt))

    def to_cam(self, pts, pos=None, yaw=None):            # pos / yaw ignored: the view's own
        c = self.cam.to_cam(pts, self.pos, self.yaw)
        if self.tilt:
            f = c[:, 0] * self._ct - c[:, 2] * self._st
            u = c[:, 0] * self._st + c[:, 2] * self._ct
            c = np.stack([f, c[:, 1], u], axis=1)
        return c

    def project(self, cam_pts, pitch_deg=None):
        return self.cam.project(cam_pts, self.pitch)


# ---------------------------------------------------------------- DJI Tello model (ryzerobotics.com/tello/specs)
# 98 x 92.5 x 41 mm frame, 80 g, 3-inch (7.6 cm) props, prop guards. Units: cm, body frame x fwd / y right / z up.
TELLO_MOTORS = [(3.3, 3.1), (3.3, -3.1), (-3.3, 3.1), (-3.3, -3.1)]
TELLO_WHITE, TELLO_GREY, TELLO_DARK = (232, 232, 228), (200, 200, 196), (30, 30, 30)
# Tello EDU (the team's drone, photo 10-27): dark grey shell with a lighter hex-pattern top, black arms and props,
# silver motors, open dark-grey prop guards (arcs + 3 spokes). BGR.
EDU_BODY, EDU_TOP, EDU_ARM = (52, 54, 58), (78, 80, 86), (34, 34, 36)
EDU_MOTOR, EDU_PROP, EDU_GUARD = (150, 150, 158), (46, 46, 50), (58, 58, 62)
EDU_LENS, EDU_LENS_RIM = (16, 16, 18), (120, 122, 128)


def _body_box(c, d, w, h, yaw_deg=0.0):
    """8 corners (box_corners order) of a d x w x h box centred at body point c, turned yaw_deg in the body."""
    r = math.radians(yaw_deg)
    fx, fy = np.array([math.cos(r), math.sin(r), 0.0]), np.array([-math.sin(r), math.cos(r), 0.0])
    c = np.asarray(c, float)
    return np.array([c + fx * sx * d / 2 + fy * sy * w / 2 + np.array([0, 0, (sz - 0.5) * h])
                     for sz in (0, 1) for sx in (-1, 1) for sy in (-1, 1)])


_TELLO_STATIC = None


def _tello_static():
    """Body-frame boxes that don't move (built once): fuselage, shell, camera, LED, arms, motor pods, guards."""
    global _TELLO_STATIC
    if _TELLO_STATIC is None and config.SIM_DRONE_MODEL == "edu":
        _TELLO_STATIC = _tello_edu_static()
    if _TELLO_STATIC is None:
        parts = [(_body_box((0, 0, 0.3), 5.6, 3.8, 2.6), TELLO_WHITE),        # fuselage
                 (_body_box((-0.4, 0, 1.8), 3.6, 3.0, 0.4), TELLO_GREY),      # top shell / battery door
                 (_body_box((2.9, 0, 0.4), 0.5, 1.4, 1.2), TELLO_DARK),       # camera window (front)
                 (_body_box((2.85, 1.3, 0.9), 0.4, 0.4, 0.3), (60, 200, 60))]  # status LED
        for mx, my in TELLO_MOTORS:
            ang = math.degrees(math.atan2(my, mx))
            parts.append((_body_box((mx * 0.55, my * 0.55, 0.4), 2.6, 1.0, 0.8, ang), TELLO_WHITE))  # arm
            parts.append((_body_box((mx, my, 0.3), 1.6, 1.6, 1.8), TELLO_GREY))                        # motor pod
            for s in range(8):                                                                          # guard
                a = 45 * s + 22.5
                parts.append((_body_box((mx + 4.3 * math.cos(math.radians(a)), my + 4.3 * math.sin(math.radians(a)),
                                         1.2), 0.35, 3.4, 0.6, a), TELLO_WHITE))
        _TELLO_STATIC = (np.array([c for c, _ in parts]), [col for _, col in parts])
    return _TELLO_STATIC


def _tello_edu_static():
    """The Tello EDU from many small boxes: a shell that narrows to the front (camera nose), lighter top panel,
    camera lens with a rim, LED; slim arms angled down to round-ish silver motors (two boxes 45 deg apart); open prop
    guards - a 300 deg arc of short segments on the outer side, held by 3 thin spokes."""
    parts = [(_body_box((-0.4, 0, 0.35), 5.0, 4.3, 2.4), EDU_BODY),          # main shell
             (_body_box((2.45, 0, 0.25), 1.4, 3.5, 2.0), EDU_BODY),          # tapered nose
             (_body_box((3.15, 0, 0.2), 0.5, 2.6, 1.6), EDU_BODY),           # nose tip
             (_body_box((-0.5, 0, 1.6), 4.3, 3.7, 0.35), EDU_TOP),           # top panel (hex pattern)
             (_body_box((-2.95, 0, 0.5), 0.4, 3.7, 1.7), EDU_TOP),           # rear battery cap
             (_body_box((3.42, 0, 0.35), 0.12, 1.4, 1.2), EDU_LENS_RIM),     # lens rim
             (_body_box((3.47, 0, 0.35), 0.1, 0.85, 0.75), EDU_LENS),        # camera lens
             (_body_box((3.3, 1.05, 0.9), 0.25, 0.35, 0.25), (60, 200, 60))]  # status LED
    for mx, my in TELLO_MOTORS:
        ang = math.degrees(math.atan2(my, mx))
        r = math.hypot(mx, my)
        ux, uy = mx / r, my / r
        parts.append((_body_box((ux * 1.9, uy * 1.9, 0.25), 1.4, 1.1, 0.75, ang), EDU_ARM))       # arm root
        parts.append((_body_box((ux * 3.0, uy * 3.0, 0.1), 1.6, 0.7, 0.55, ang), EDU_ARM))        # arm (thin)
        for a0 in (0.0, 45.0):                                                                     # motor bell
            parts.append((_body_box((mx, my, 0.55), 1.15, 1.15, 1.3, ang + a0), EDU_MOTOR))
        parts.append((_body_box((mx, my, -0.25), 1.3, 1.3, 0.35, ang), EDU_ARM))                   # motor base
        out_ang = ang                                                                              # guard faces out
        for s in range(14):                                                                        # 280 deg arc,
            a = math.radians(out_ang - 140 + 10 + 20 * s)                                          # open to the body
            parts.append((_body_box((mx + 4.3 * math.cos(a), my + 4.3 * math.sin(a), 0.75), 0.2, 1.55, 0.38,
                                    math.degrees(a)), EDU_GUARD))                                  # (w = along arc)
        for da in (-110.0, 0.0, 110.0):                                                            # 3 thin spokes
            a = math.radians(out_ang + da)
            parts.append((_body_box((mx + 2.35 * math.cos(a), my + 2.35 * math.sin(a), 0.25), 3.7, 0.2, 0.22,
                                    math.degrees(a)), EDU_GUARD))
    return (np.array([c for c, _ in parts]), [col for _, col in parts])


def _edu_props(t, spinning):
    """Two-blade props: each blade a wide root + a slimmer tip (the real blade shape), turning when spinning."""
    boxes = []
    for k, (mx, my) in enumerate(TELLO_MOTORS):
        base = (t * 1500.0 * (1 if k in (0, 3) else -1) + 45 * k) if spinning else 45.0 * k
        for b in (0.0, 180.0):
            a = math.radians(base + b)
            ca, sa = math.cos(a), math.sin(a)
            boxes.append(_body_box((mx + 1.2 * ca, my + 1.2 * sa, 1.35), 2.2, 0.95, 0.16, base + b))   # root
            boxes.append(_body_box((mx + 3.0 * ca, my + 3.0 * sa, 1.38), 1.6, 0.62, 0.13, base + b))   # tip
    return boxes


def tello_model(pos, yaw, pitch, roll, t=0.0, spinning=True):
    """List of (corners(8,3), BGR) boxes: a Tello at world `pos`, heading `yaw`, attitude pitch (- = nose down) /
    roll (+ = right side down) in degrees. Props turn when `spinning`."""
    static, cols = _tello_static()
    edu = config.SIM_DRONE_MODEL == "edu"
    if edu:
        props = _edu_props(t, spinning)
    else:
        props = [_body_box((mx, my, 1.35), 7.6, 0.9, 0.15,
                           (t * 1500.0 * (1 if k in (0, 3) else -1) + 45 * k) if spinning else 45.0 * k)
                 for k, (mx, my) in enumerate(TELLO_MOTORS)]                   # 2-blade 3-inch props
    body = np.concatenate([static, np.array(props)])                           # (N, 8, 3)
    # attitude: roll (right side down), then pitch (nose up +), then heading + position in the world
    cr, sr = math.cos(math.radians(roll)), math.sin(math.radians(roll))
    cp, sp = math.cos(math.radians(pitch)), math.sin(math.radians(pitch))
    roll_m = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])                  # row-vector form: p @ M
    pitch_m = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    fwd, right = _yaw_vecs(yaw)
    world_m = np.array([fwd, right, [0.0, 0.0, 1.0]])
    wc = body @ (roll_m @ pitch_m @ world_m) + np.asarray(pos, float)
    out = list(zip(wc, cols + [EDU_PROP if edu else (70, 70, 70)] * len(props)))
    shadow = _body_box((0, 0, 0), 10.0, 9.5, 0.2) @ world_m                   # soft floor shadow (depth cue)
    out.append((shadow + np.asarray(pos, float) * np.array([1, 1, 0]) + np.array([0, 0, 0.3]), (70, 82, 78)))
    return out


_GRID_SEGS = np.array([seg for k in range(-20, 21)
                       for seg in (((k * 100, -2000, 0), (k * 100, 2000, 0)), ((-2000, k * 100, 0), (2000, k * 100, 0)))],
                      float)                                   # floor grid: 82 segments (1 m squares, +-20 m)


def _look_shade(n, light):
    """Hall lighting for face normals n (..., 3): ambient + overhead key light + sky-dome fill (tops bright, under-
    sides dark) - more modelling than the plain look's flat 0.70 ambient."""
    ln = light / np.linalg.norm(light)
    return 0.50 + 0.28 * np.maximum(0.0, n @ ln) + 0.22 * (0.5 + 0.5 * n[..., 2])


def _hazed(color, s, d, haze):
    """Shaded colour faded toward the hall air with distance d (cm)."""
    f = min(max((d - 700.0) / 7000.0, 0.0), 0.35)
    return tuple(int(c * s * (1 - f) + h * f) for c, h in zip(color, haze))


def _scene_faces(v, prims, light, look=False, amb=0.70, key=0.30):
    """Painter's-list entries for the scene's boxes [(cls, corners(8,3), colour)], in the same order and with the
    same numbers as drawing them face by face: faces fully in front are done in one numpy pass, faces crossing the
    near plane are clipped one by one (they are few). look: hall lighting + distance haze (display layer).
    amb / key: the plain look's ambient and key light (domain randomisation changes them)."""
    C = np.array([c for _, c, _ in prims], float)                              # (N, 8, 3)
    N = len(C)
    F = np.array(_FACES)
    wf = C[:, F]                                                               # (N, 6, 4, 3)
    fc = wf.mean(axis=2)
    n = fc - C.mean(axis=1)[:, None, :]
    nn = np.linalg.norm(n, axis=2)
    valid = nn >= 1e-6
    n = n / np.maximum(nn, 1e-12)[..., None]
    front = valid & (((fc - v.pos) * n).sum(axis=2) < 0)
    cf = v.to_cam(C.reshape(-1, 3)).reshape(N, 8, 3)[:, F]                     # (N, 6, 4, 3)
    infront = cf[..., 0] >= NEAR
    full = front & infront.all(axis=2)
    part = front & infront.any(axis=2) & ~full
    if look:
        from . import brand
        shade, haze = _look_shade(n, light), brand.ARENA_HAZE
    else:
        shade = amb + key * np.maximum(0.0, n @ light)                         # indoor: lots of ambient light
    out = {}
    if full.any():
        idx = np.argwhere(full)
        uv = v.project(cf[full].reshape(-1, 3)).reshape(-1, 4, 2)
        depth = cf[full][..., 0].mean(axis=1)
        for (b, f), d, u in zip(idx.tolist(), depth.tolist(), uv):
            cls, _, color = prims[b]
            s = shade[b, f]
            col = _hazed(color, s, d, haze) if look else tuple(int(c * s) for c in color)
            out[(b, f)] = (1e9 if cls == "wall" else d, None, col, u)
    for b, f in np.argwhere(part).tolist():                                    # crossing the near plane: clip
        poly = _clip_near(list(cf[b, f]))
        if len(poly) < 3:
            continue
        cls, _, color = prims[b]
        s = shade[b, f]
        d = 1e9 if cls == "wall" else float(np.mean([p[0] for p in poly]))
        col = _hazed(color, s, min(d, 1e5), haze) if look else tuple(int(c * s) for c in color)
        out[(b, f)] = (d, poly, col, None)
    return [out[k] for k in sorted(out)]


def _draw_texture(img, tex, uv):
    """Warp texture `tex` onto the projected quad uv (4x2 int, corners in tex order TL TR BR BL), touching only the
    quad's bounding box. Tiny / degenerate quads fall back to the texture's mean colour."""
    H, W = img.shape[:2]
    x0, y0 = max(int(uv[:, 0].min()), 0), max(int(uv[:, 1].min()), 0)
    x1, y1 = min(int(uv[:, 0].max()) + 1, W), min(int(uv[:, 1].max()) + 1, H)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return
    if (x1 - x0) * (y1 - y0) < 64:
        cv2.fillPoly(img, [uv.astype(np.int32)], tuple(int(c) for c in tex.reshape(-1, 3).mean(axis=0)), cv2.LINE_AA)
        return
    th, tw = tex.shape[:2]
    src = np.float32([[0, 0], [tw - 1, 0], [tw - 1, th - 1], [0, th - 1]])
    dst = (uv - np.array([x0, y0])).astype(np.float32)
    try:
        M = cv2.getPerspectiveTransform(src, dst)
    except cv2.error:
        return
    roi = img[y0:y1, x0:x1]
    warped = cv2.warpPerspective(tex, M, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR)
    mask = np.zeros((y1 - y0, x1 - x0), np.uint8)              # the quad itself (cheaper than warping a mask)
    cv2.fillPoly(mask, [np.round(dst).astype(np.int32)], 1)
    np.copyto(roi, warped, where=mask.view(bool)[..., None])  # = roi[mask] = warped[mask], ~3x faster


def _model_faces(v, prims, light, look=False):
    """Vectorised faces for many small boxes (the drone model): back-face cull, near cull, shade, project.
    Returns [(depth, None, colour, uv)] entries for the painter's list. look: hall lighting (display layer)."""
    C = np.array([c for c, _ in prims])                                        # (N, 8, 3)
    cols = np.array([col for _, col in prims], float)
    N = len(C)
    F = np.array(_FACES)
    wf = C[:, F]                                                               # (N, 6, 4, 3)
    fc = wf.mean(axis=2)
    n = fc - C.mean(axis=1)[:, None, :]
    n /= np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-9)
    front = ((fc - v.pos) * n).sum(axis=2) < 0
    cf = v.to_cam(C.reshape(-1, 3)).reshape(N, 8, 3)[:, F]                     # (N, 6, 4, 3)
    ok = front & (cf[..., 0] > NEAR).all(axis=2)
    if not ok.any():
        return []
    depth = cf[..., 0].mean(axis=2)[ok]
    shade = (_look_shade(n, light) if look else 0.70 + 0.30 * np.clip(n @ light, 0, None))[ok]
    colour = (np.repeat(cols[:, None, :], 6, axis=1)[ok] * shade[:, None]).astype(int)
    uv = v.project(cf[ok].reshape(-1, 3)).reshape(-1, 4, 2)
    return [(float(d), None, tuple(int(x) for x in c), u) for d, c, u in zip(depth, colour, uv)]


class ChaseCam:
    """Third-person camera behind and above the drone (display only). It sits behind the drone's nose - swung
    toward its direction of travel when it moves fast (racers strafe and turn hard) - and AIMS AT the drone
    (a little ahead along its motion), so the drone stays locked in the same spot of the picture instead of
    sliding off-centre in turns."""

    def __init__(self, back=None, up=None, tilt=None):
        self.back = back or config.SIM_CHASE_BACK_CM
        self.up = up or config.SIM_CHASE_UP_CM
        self.below = config.SIM_CHASE_TILT_DEG - math.degrees(math.atan2(self.up, self.back))   # drone below centre
        self.p, self.yaw_b, self.aim, self.t = None, None, None, None

    def update(self, world):
        t = world.t
        dt = 0.05 if self.t is None else max(0.0, min(0.5, t - self.t))
        self.t = t
        pos = np.array(world.pos, float)
        vel = np.array(world.vel, float)
        h = world.yaw
        sp = math.hypot(vel[0], vel[1])
        if sp > 40:                                            # moving fast: sit behind the flight path
            hv = math.degrees(math.atan2(vel[1], vel[0]))
            h += min(1.0, (sp - 40) / 80) * 0.6 * ((hv - h + 180) % 360 - 180)
        if self.yaw_b is None:
            self.yaw_b = h
        self.yaw_b += ((h - self.yaw_b + 180) % 360 - 180) * (1 - math.exp(-dt / 0.30))
        fwd, _ = _yaw_vecs(self.yaw_b)
        want = pos - fwd * self.back + np.array([0, 0, self.up])
        want[2] = max(want[2], 15.0)                          # never under the floor
        self.p = want if self.p is None else self.p + (want - self.p) * (1 - math.exp(-dt / 0.15))
        aim = pos + vel * 0.15                                 # look slightly ahead of the drone
        self.aim = aim if self.aim is None else self.aim + (aim - self.aim) * (1 - math.exp(-dt / 0.06))
        d = self.aim - self.p
        yaw = math.degrees(math.atan2(d[1], d[0]))
        tilt = math.degrees(math.atan2(-d[2], max(math.hypot(d[0], d[1]), 1.0))) + self.below
        return (self.p[0], self.p[1], self.p[2], yaw, tilt)


NEAR = 5.0
_FACES = [(0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)]


def _clip_near(poly):
    out = []
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        ina, inb = a[0] >= NEAR, b[0] >= NEAR
        if ina:
            out.append(a)
        if ina != inb:
            t = (NEAR - a[0]) / (b[0] - a[0])
            out.append(a + (b - a) * t)
    return out


# ============================================================ arena look (display layer)
# The operator's views (render_display = the drone camera as the pilot sees it, render_chase = 3rd person) are drawn
# as an INDOOR RACING HALL like the AI Grand Prix virtual qualifier's arena: charcoal hall walls with padded barriers
# (brand navy, gold top edge), a ceiling with rows of LED panels and a truss where the hanging gates' ropes end, a grey
# epoxy floor with tape lines and soft reflections of the lights, soft contact shadows under gates / people / props,
# light from above + ambient on every face and a little haze with distance - then camera realism (tone curve, auto
# exposure, vignette, sensor noise, motion blur). DISPLAY ONLY by default, like the logos: the gate vision was tuned on
# the plain look and the ceiling panels are bright rectangles (what the any-colour gate finder looks for).
# SIM_LOOK_VISION / SIM_CAM_FX_VISION put them in the vision's frames for A/B tests.
_LOOK_RNG = np.random.default_rng(7)          # display effects never draw from the world's rng (physics unchanged)
_TRUSS_Z = 300.0                              # ropes of hanging gates / rings end here (gate_bars / ring_bars ceiling)
_SKY_CACHE = {}                               # plain look: sky gradient column per horizon row (same pixels as before)
_LOOK_CACHE = {}                              # textures / maps built once: floor, noise, vignette, tone curves


def _fill_rows(img, r0, r1, color):
    """img[r0:r1] = color, fast: numpy broadcasts a full (W, 3) uint8 row ~100x faster than a colour tuple."""
    W = img.shape[1]
    key = ("row", W, tuple(int(c) for c in color))
    row = _LOOK_CACHE.get(key)
    if row is None:
        row = _LOOK_CACHE[key] = np.full((W, 3), color, np.uint8)
    img[r0:r1] = row


def _sky_column(hy_c):
    col = _SKY_CACHE.get(hy_c)
    if col is None:
        grad = np.linspace(235, 190, hy_c, dtype=np.float32)[:, None]
        col = np.stack([grad, grad * 0.92, grad * 0.80], axis=2).astype(np.uint8)       # (hy_c, 1, 3)
        _SKY_CACHE[hy_c] = col
    return col


def _floor_texture():
    """Tileable grey epoxy (512 px = 30.72 m, 6 cm a texel): soft blotches + faint trowel streaks, no hard edges
    (nothing a gate finder could take for a frame). Procedural - no image files."""
    tex = _LOOK_CACHE.get("floor")
    if tex is None:
        from . import brand
        tex = _tint_field(_floor_field("epoxy"), brand.ARENA_FLOOR)
        _LOOK_CACHE["floor"] = tex
    return tex


def _tint_field(k, color):
    """A brightness field k (n, n) -> BGR texture of `color`."""
    return np.clip(np.array(color, np.float32)[None, None, :] * k[..., None], 0, 255).astype(np.uint8)


def _floor_field(kind):
    """Tileable 512 x 512 brightness fields (1.0 = the floor colour), 6 cm a texel: 'epoxy' (soft blotches + faint
    trowel streaks), 'concrete' (fine grain + blotches), 'tiles' (48 cm tiles, slightly different shades, dark
    grout). Cached."""
    key = ("field", kind)
    k = _LOOK_CACHE.get(key)
    if k is not None:
        return k
    n = 512
    fy, fx = np.meshgrid(np.fft.fftfreq(n), np.fft.fftfreq(n), indexing="ij")
    if kind == "tiles":
        rng = np.random.default_rng(13)
        cell = rng.normal(0.0, 0.035, (n // 8, n // 8))
        k = 1.0 + np.kron(cell, np.ones((8, 8)))                                          # 48 cm tiles (8 texels)
        k[::8, :] *= 0.86                                                                 # grout lines
        k[:, ::8] *= 0.86
    else:
        rng = np.random.default_rng(11)
        f = np.hypot(fx, fy)
        spec = (rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))) / np.maximum(f, 1.0 / n) ** 1.6
        spec[f > 0.08] = 0                                       # low frequencies only: periodic, smooth
        blot = np.real(np.fft.ifft2(spec))
        blot = (blot - blot.mean()) / (blot.std() + 1e-9)
        gauss = np.exp(-2 * math.pi ** 2 * ((9.0 * fx) ** 2 + (1.2 * fy) ** 2))     # streaks along x, wraps round
        streak = np.real(np.fft.ifft2(np.fft.fft2(rng.normal(size=(n, n))) * gauss))
        streak /= streak.std() + 1e-9
        k = 1.0 + 0.055 * blot + 0.018 * streak
        if kind == "concrete":
            grain = np.real(np.fft.ifft2(np.fft.fft2(rng.normal(size=(n, n))) *
                                         np.exp(-2 * math.pi ** 2 * 1.2 ** 2 * (fx ** 2 + fy ** 2))))
            k = k + 0.06 * blot + 0.07 * grain / (grain.std() + 1e-9)
    _LOOK_CACHE[key] = k
    return k


def _checker(cols=16, rows=2, px=12):
    key = ("checker", cols, rows)
    tex = _LOOK_CACHE.get(key)
    if tex is None:
        yy, xx = np.mgrid[0:rows * px, 0:cols * px]
        on = ((yy // px + xx // px) % 2).astype(bool)
        tex = np.where(on[..., None], np.uint8(235), np.uint8(24)).repeat(3, axis=2).astype(np.uint8)
        _LOOK_CACHE[key] = tex
    return tex


def _hall(world):
    """The hall round the course, cached until the objects change: {'box': (x0, x1, y0, y1, height), 'quads',
    'colors', 'cull' (wall side per quad), 'segs', 'seg_colors', 'mirror' (light panels reflected in the floor),
    'truss' (display-only boxes), 'decals' (start / finish line)}. A room with walls (ICONIP arena) IS the hall."""
    from . import brand
    key = (id(world.objects), len(world.objects), tuple(id(o) for o in world.objects[:3]),
           getattr(world, "course_name", None))
    c = world.__dict__.get("_hall_cache")
    if c is not None and c[0] == key:
        return c[1]
    walls = [o for o in world.objects if o.cls == "wall"]
    if walls:
        boxes = [_aabb(o.prims(world.t)[0][0]) for o in walls]
        lo, hi = np.min([b[0] for b in boxes], axis=0), np.max([b[1] for b in boxes], axis=0)
        th = min(min(o.size[0], o.size[1]) for o in walls)
        x0, x1, y0, y1 = lo[0] + th, hi[0] - th, lo[1] + th, hi[1] - th
        H = float(hi[2])
    else:
        pts = [o.at(world.t)[:2] for o in world.objects] + [np.zeros(2)]
        m = config.SIM_HALL_MARGIN_CM
        xs, ys = [float(p[0]) for p in pts], [float(p[1]) for p in pts]
        x0, x1, y0, y1 = min(xs) - m, max(xs) + m, min(ys) - m, max(ys) + m
        H = float(config.SIM_HALL_H_CM)
    quads, colors, cull = [], [], []

    tile = float(config.SIM_HALL_TILE_CM)

    def wall_quads(z0, z1, col, inset):
        # walls built from TILES (not one huge quad each): a quad with a corner behind the camera is dropped / clipped
        # into triangles - one wall-sized quad made whole walls flicker in and out as the chase camera turned
        nz = max(1, int(math.ceil((z1 - z0) / tile)))
        for side, (a, b) in enumerate((((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)),
                                       ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0)))):
            n = [(0, inset), (-inset, 0), (0, -inset), (inset, 0)][side]
            k = 1.0 if side % 2 else 0.86                           # the two pairs of walls catch the light differently
            c = tuple(int(v * k) for v in col)
            L = math.hypot(b[0] - a[0], b[1] - a[1])
            nu = max(1, int(math.ceil(L / tile)))
            for i in range(nu):
                u0, u1 = i / nu, (i + 1) / nu
                pa = (a[0] + (b[0] - a[0]) * u0 + n[0], a[1] + (b[1] - a[1]) * u0 + n[1])
                pb = (a[0] + (b[0] - a[0]) * u1 + n[0], a[1] + (b[1] - a[1]) * u1 + n[1])
                for j in range(nz):
                    za, zb = z0 + (z1 - z0) * j / nz, z0 + (z1 - z0) * (j + 1) / nz
                    quads.append([(pa[0], pa[1], za), (pb[0], pb[1], za), (pb[0], pb[1], zb), (pa[0], pa[1], zb)])
                    colors.append(c)
                    cull.append(side)

    wall_quads(0.0, H, brand.ARENA_WALL, 0.0)
    pad_h = min(110.0, H * 0.4)
    wall_quads(0.0, pad_h, brand.ARENA_PAD, 3.0)                    # padded barrier
    wall_quads(pad_h - 7.0, pad_h, brand.ARENA_PAD_TOP, 4.0)        # its gold top edge
    cnx, cny = max(1, int(math.ceil((x1 - x0) / (2 * tile)))), max(1, int(math.ceil((y1 - y0) / (2 * tile))))
    for i in range(cnx):                                            # ceiling: tiles too
        for j in range(cny):
            ax, bx_ = x0 + (x1 - x0) * i / cnx, x0 + (x1 - x0) * (i + 1) / cnx
            ay, by_ = y0 + (y1 - y0) * j / cny, y0 + (y1 - y0) * (j + 1) / cny
            quads.append([(ax, ay, H), (bx_, ay, H), (bx_, by_, H), (ax, by_, H)])
            colors.append(brand.ARENA_CEILING)
            cull.append(4)
    # LED light panels on the ceiling: a soft glow round each, reflected in the epoxy floor
    nx = int(np.clip(round((x1 - x0) / 450.0), 2, 10))
    ny = int(np.clip(round((y1 - y0) / 450.0), 2, 8))
    mirror = []
    zc = H - 1.0
    for i in range(nx):
        for j in range(ny):
            px, py = x0 + (i + 0.5) * (x1 - x0) / nx, y0 + (j + 0.5) * (y1 - y0) / ny
            for (hw, hd, col) in ((125.0, 45.0, tuple(int(v * 0.55 + w * 0.45) for v, w in
                                                      zip(brand.ARENA_LIGHT, brand.ARENA_CEILING))),
                                  (95.0, 24.0, brand.ARENA_LIGHT)):
                quads.append([(px - hw, py - hd, zc), (px + hw, py - hd, zc), (px + hw, py + hd, zc),
                              (px - hw, py + hd, zc)])
                colors.append(col)
                cull.append(4)
            mirror.append([(px - 95, py - 24, -H), (px + 95, py - 24, -H), (px + 95, py + 24, -H),
                           (px - 95, py + 24, -H)])
    # floor tape: a boundary 1 m inside the walls; faint 2 m layout grid; vertical wall seams every 4 m
    segs, seg_cols = [], []
    b = 100.0
    tape = [(x0 + b, y0 + b), (x1 - b, y0 + b), (x1 - b, y1 - b), (x0 + b, y1 - b)]
    for k in range(4):
        (ax, ay), (bx, by) = tape[k], tape[(k + 1) % 4]
        segs.append([(ax, ay, 0.2), (bx, by, 0.2)])
        seg_cols.append((206, 214, 218))
    grid = tuple(int(v * 1.08) for v in brand.ARENA_FLOOR)
    for gx in np.arange(math.ceil((x0 + b) / 200) * 200, x1 - b, 200):
        segs.append([(gx, y0 + b, 0.1), (gx, y1 - b, 0.1)])
        seg_cols.append(grid)
    for gy in np.arange(math.ceil((y0 + b) / 200) * 200, y1 - b, 200):
        segs.append([(x0 + b, gy, 0.1), (x1 - b, gy, 0.1)])
        seg_cols.append(grid)
    seam = tuple(int(v * 0.8) for v in brand.ARENA_WALL)
    for sx in np.arange(x0 + 400, x1, 400):
        for yy in (y0 + 0.5, y1 - 0.5):
            segs.append([(sx, yy, pad_h), (sx, yy, H)])
            seg_cols.append(seam)
    for sy in np.arange(y0 + 400, y1, 400):
        for xx in (x0 + 0.5, x1 - 0.5):
            segs.append([(xx, sy, pad_h), (xx, sy, H)])
            seg_cols.append(seam)
    # truss beams where the ropes of hanging gates / rings end, and the start / finish line under gate 1
    truss, decals = [], []
    for o in world.objects:
        if o.kind != "gate" or o.path is not None:
            continue
        ring = getattr(o, "shape", "square") == "ring"
        if (ring or getattr(o, "hanging", False)) and H > _TRUSS_Z + 30:
            span = o.opening + 2 * o.bar + 70
            truss.append(("truss", box_corners((o.pos[0], o.pos[1], _TRUSS_Z), 14, span, 14, o.yaw), (64, 62, 60)))
        if o.name == "gate1":
            fwd, right = _yaw_vecs(o.yaw)
            w_ = o.opening + 2 * o.bar + 40
            p = np.array([o.pos[0], o.pos[1], 0.35])
            cols_ = max(4, int(round(w_ / 18.0)))
            decals.append({"quad": np.array([p - right * w_ / 2 + fwd * 18, p + right * w_ / 2 + fwd * 18,
                                             p + right * w_ / 2 - fwd * 18, p - right * w_ / 2 - fwd * 18]),
                           "tex": _checker(cols_), "color": (120, 120, 120)})
    # arena banners high on the hall walls (the company's own logo file only - none if it isn't there), a few per wall
    banners = []
    tex = _brand_tex("billboard") if (config.SIM_HALL_BANNERS and not walls) else None
    if tex is not None:
        bw, bh = 520.0, 520.0 * 174.0 / 300.0
        zc = min(H - bh / 2 - 60, 160 + 110 + bh / 2)                # above the padded barrier, below the lights
        for (a, b), n in ((((x0, y0), (x1, y0)), (0, 1, 0)), (((x1, y0), (x1, y1)), (-1, 0, 0)),
                          (((x1, y1), (x0, y1)), (0, -1, 0)), (((x0, y1), (x0, y0)), (1, 0, 0))):
            L = math.hypot(b[0] - a[0], b[1] - a[1])
            k = int(np.clip(L // 1400, 1, 3))
            for i in range(k):
                u = (i + 1) / (k + 1)
                c = np.array([a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u, zc]) + np.array(n, float) * 2.0
                banners.append({"quad": _quad(c, n, bw, bh), "n": np.array(n, float), "tex": tex})
    hall = {"box": (x0, x1, y0, y1, H), "quads": np.array(quads, float), "colors": colors, "cull": cull,
            "segs": np.array(segs, float).reshape(-1, 2, 3), "seg_colors": seg_cols,
            "mirror": np.array(mirror, float).reshape(-1, 4, 3), "truss": truss, "decals": decals,
            "banners": banners}
    world._hall_cache = (key, hall)
    return hall


def _draw_segments(img, v, segs, colors, thickness=1):
    """Draw world segments (N, 2, 3): near-clipped, projected and screen-clipped all at once."""
    if not len(segs):
        return
    H, W = img.shape[:2]
    a_, b_ = segs[:, 0], segs[:, 1]
    ca, cb = v.to_cam(a_), v.to_cam(b_)
    keep = ~((ca[:, 0] < NEAR) & (cb[:, 0] < NEAR))
    fa = ca[:, 0] < NEAR
    fb = (~fa) & (cb[:, 0] < NEAR)
    with np.errstate(divide="ignore", invalid="ignore"):
        ca2 = np.where(fa[:, None], ca + (cb - ca) * (NEAR - ca[:, 0])[:, None] / (cb[:, 0] - ca[:, 0])[:, None], ca)
        cb2 = np.where(fb[:, None], cb + (ca - cb) * (NEAR - cb[:, 0])[:, None] / (ca[:, 0] - cb[:, 0])[:, None], cb)
    if not keep.any():
        return
    ua = np.clip(v.project(ca2[keep]), -1e6, 1e6).astype(int)
    ub = np.clip(v.project(cb2[keep]), -1e6, 1e6).astype(int)
    cols = [c for c, k in zip(colors, keep.tolist()) if k] if not isinstance(colors, tuple) else None
    for i, ((x1, y1), (x2, y2)) in enumerate(zip(ua.tolist(), ub.tolist())):
        ok, p1, p2 = cv2.clipLine((0, 0, W, H), (x1, y1), (x2, y2))
        if ok:
            cv2.line(img, p1, p2, colors if cols is None else cols[i], thickness, cv2.LINE_AA)


def _fill_quads(img, v, quads, colors, scale=1.0, which=None, offset=(0.0, 0.0)):
    """Fill world polygons (M, 4, 3) in order (no depth test: callers order them), clipped at the near plane.
    Image coordinates are (uv - offset) * scale (layers drawn at reduced resolution / for part of the frame)."""
    if not len(quads):
        return
    M = len(quads)
    cq = v.to_cam(quads.reshape(-1, 3)).reshape(M, 4, 3)
    inf = cq[..., 0] >= NEAR
    full = inf.all(axis=1)
    lim = 4 * max(img.shape[:2]) / max(scale, 1e-6)
    off = np.asarray(offset, float)
    uv_all = np.zeros((M, 4, 2))
    if full.any():
        uv_all[full] = v.project(cq[full].reshape(-1, 3)).reshape(-1, 4, 2)          # one projection for all
    for m in range(M) if which is None else which:
        if full[m]:
            uv = uv_all[m]
        elif inf[m].any():
            poly = _clip_near(list(cq[m]))
            if len(poly) < 3:
                continue
            uv = v.project(np.array(poly))
        else:
            continue
        if np.abs(uv).max() > lim:
            # CLIP the polygon to the limit square (Sutherland-Hodgman) - clamping each corner separately bent
            # walls near the camera into slivers / triangles as the drone flew past them
            uv = _clip_rect(uv, -lim, lim)
            if len(uv) < 3:
                continue
        uv = (uv - off) * scale
        cv2.fillPoly(img, [uv.astype(np.int32)], colors[m], cv2.LINE_AA)


def _clip_rect(poly, lo, hi):
    """Polygon (N, 2) clipped to the square [lo, hi]^2 (Sutherland-Hodgman) - keeps its true shape, unlike clamping
    each corner."""
    pts = [np.asarray(p, float) for p in poly]
    for axis in (0, 1):
        for bound, keep in ((hi, lambda c, b: c <= b), (lo, lambda c, b: c >= b)):
            if not pts:
                return np.zeros((0, 2))
            out = []
            for i, p in enumerate(pts):
                q = pts[i - 1]
                pin, qin = keep(p[axis], bound), keep(q[axis], bound)
                if pin != qin:                                  # edge crosses the boundary: add the crossing
                    t = (bound - q[axis]) / (p[axis] - q[axis])
                    out.append(q + t * (p - q))
                if pin:
                    out.append(p)
            pts = out
    return np.array(pts) if pts else np.zeros((0, 2))


def _floor_homography(v):
    """3x3 matrix: floor point (x, y, 1) -> homogeneous image point for view v (the floor is one plane)."""
    c = v.to_cam(np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]))
    A = np.stack([c[1] - c[0], c[2] - c[0], c[0]], axis=1)                     # (f, r, u) per (x, y, 1)
    cam = v.cam
    shift = cam.fy * math.tan(math.radians(v.pitch))
    K = np.array([[cam.cx, cam.fx, 0.0], [cam.cy + shift, 0.0, -cam.fy], [1.0, 0.0, 0.0]])
    return K @ A


def _ray_down(v, rows):
    """For image rows: (forward, up) parts of the centre-column ray in the level frame (tilted views too)."""
    cam = v.cam
    shift = cam.fy * math.tan(math.radians(v.pitch))
    u_ = (cam.cy + shift - rows) / cam.fy
    f = v._ct + v._st * u_
    u = -v._st + v._ct * u_
    return f, u


def _shadow_polys(world, drone=None):
    """Soft contact shadows: a floor quad + darkness (0-1) under every gate / person / prop - darker and tighter
    the nearer the floor (stands touch it), fainter and wider for gates hanging high. drone: (pos, yaw) of the drone
    model in a chase view."""
    polys, dark = [], []
    if drone is not None:
        p, yaw = drone
        z = max(float(p[2]), 0.0)
        fwd, right = _yaw_vecs(yaw)
        soft = 3.0 + 0.06 * z
        c = np.array([p[0], p[1], 0.0])
        polys.append([c - (fwd + right) * (5 + soft), c + (fwd - right) * (5 + soft), c + (fwd + right) * (5 + soft),
                      c - (fwd - right) * (5 + soft)])
        dark.append(0.5 * math.exp(-z / 150.0) + 0.08)
    for o in world.objects:
        if o.cls == "wall":
            continue
        p = o.at(world.t)
        z = max(float(p[2]), 0.0)                                   # frame / ring / box bottom
        if o.kind == "gate":
            fwd, right = _yaw_vecs(o.yaw)
            soft = 8.0 + 0.10 * z
            hd, hw = o.bar / 2 + soft, o.opening / 2 + o.bar + soft * 0.6
            k = 0.42 * math.exp(-z / 260.0) + 0.06
        else:
            fwd, right = _yaw_vecs(0.0)
            d, w_, _h = o.size
            soft = 6.0 + 0.10 * z
            hd, hw = d / 2 + soft, w_ / 2 + soft
            k = 0.45 * math.exp(-z / 200.0)
        c = np.array([p[0], p[1], 0.0])
        polys.append([c - fwd * hd - right * hw, c + fwd * hd - right * hw, c + fwd * hd + right * hw,
                      c - fwd * hd + right * hw])
        dark.append(min(k, 0.6))
    return np.array(polys, float).reshape(-1, 4, 3), dark


def _warp_floor(v, top, w2, h2, tex):
    """The tileable floor texture `tex` (6 cm a texel) in perspective, at HALF resolution for the image rows from
    `top` down (w2 x h2). None when the camera sits on the floor or the warp fails."""
    if v.pos[2] <= 1.0:
        return None
    s = 6.0                                                            # cm per texel
    T = np.array([[s, 0, 0], [0, s, 0], [0, 0, 1.0]])                  # texel (col, row) -> floor (x, y)
    Sh = np.array([[0.5, 0, 0], [0, 0.5, -0.5 * top], [0, 0, 1.0]])    # -> half-res rows from `top`
    try:
        return cv2.warpPerspective(tex, Sh @ _floor_homography(v) @ T, (w2, h2), flags=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_WRAP)
    except cv2.error:
        return None


def _look_floor(world, img, v, top, drone=None):
    """The hall floor below the horizon, built at HALF resolution and scaled up once (it is all soft detail): the
    epoxy texture in perspective (one warp), haze toward the horizon, contact shadows and the ceiling lights'
    reflections (one multiply)."""
    from . import brand
    H, W = img.shape[:2]
    if top >= H:
        return
    h2, w2 = (H - top + 1) // 2, (W + 1) // 2
    floor = _warp_floor(v, top, w2, h2, _floor_texture()) if config.SIM_LOOK_FLOOR_TEX else None
    if floor is None:
        floor = np.full((h2, w2, 3), brand.ARENA_FLOOR, np.uint8)
    # haze: the far floor fades into the hall air (rows near the horizon only)
    f, u = _ray_down(v, top + 2.0 * np.arange(h2, dtype=np.float32) + 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        dist = np.where(u < -1e-4, float(v.pos[2]) * np.abs(f) / -u, 1e5)    # ground distance where the ray lands
    haze = np.clip((dist - 700.0) / 6500.0, 0.0, 0.5).astype(np.float32)
    band = int(np.count_nonzero(haze > 0.01))
    if band:
        a = haze[:band, None, None]
        floor[:band] = (floor[:band] * (1 - a) + np.array(brand.ARENA_HAZE, np.float32) * a).astype(np.uint8)
    if config.SIM_LOOK_SHADOWS:
        layer = np.full((h2, w2), 128, np.uint8)                           # 128 = unchanged
        hall = _hall(world)
        if len(hall["mirror"]):                                            # light reflections: brighter
            _fill_quads(layer, v, hall["mirror"], [150] * len(hall["mirror"]), 0.5, offset=(0.0, top))
        polys, dark = _shadow_polys(world, drone)
        if len(polys):
            _fill_quads(layer, v, polys, [int(128 * (1 - k)) for k in dark], 0.5, offset=(0.0, top))
        if (layer != 128).any():
            layer = cv2.GaussianBlur(layer, (0, 0), 4.0)
            cv2.multiply(floor, cv2.cvtColor(layer, cv2.COLOR_GRAY2BGR), floor, scale=1 / 128.0)
    img[top:] = cv2.resize(floor, (W, h2 * 2), interpolation=cv2.INTER_LINEAR)[:H - top]


def _look_background(world, img, v, hy_c, drone=None):
    """Hall background: floor (texture, haze, shadows, reflections), tape lines, walls with padded barriers,
    ceiling with LED panels."""
    from . import brand
    hall = _hall(world)
    H, W = img.shape[:2]
    x0, x1, y0, y1, Hc = hall["box"]
    _fill_rows(img, 0, hy_c, brand.ARENA_CEILING)
    _look_floor(world, img, v, hy_c, drone)
    _draw_segments(img, v, hall["segs"], hall["seg_colors"])
    # walls only from the inside (a camera outside the hall on one side skips that wall), ceiling from below
    p = v.pos
    inside = [p[1] > y0, p[0] < x1, p[1] < y1, p[0] > x0, p[2] < Hc]
    which = [m for m, side in enumerate(hall["cull"]) if inside[side]]
    _fill_quads(img, v, hall["quads"], hall["colors"], which=which)


def _tone_lut(gain, lift=0.0):
    """Per-channel tone curve: exposure gain, a gentle filmic S, slightly warm whites (cached by gain). `lift` grey
    levels are taken off to make room for the (one-sided) sensor noise added afterwards."""
    key = ("tone", gain, lift)
    lut = _LOOK_CACHE.get(key)
    if lut is None:
        x = np.clip(np.arange(256, dtype=np.float32) / 255.0 * gain, 0, 1)
        y = 0.82 * x + 0.18 * (x * x * (3 - 2 * x))
        lut = np.stack([np.clip(y * k * 255.0 - lift, 0, 255) for k in (0.985, 1.0, 1.02)], axis=1)
        lut = lut.astype(np.uint8).reshape(256, 1, 3)
        if len(_LOOK_CACHE) > 200:
            for k in [k for k in _LOOK_CACHE if isinstance(k, tuple) and k[0] == "tone"]:
                del _LOOK_CACHE[k]
        _LOOK_CACHE[key] = lut
    return lut


def _vignette(W, H, k):
    key = ("vig", W, H, k)
    m = _LOOK_CACHE.get(key)
    if m is None:
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        r2 = ((xx - W / 2) / (W / 2)) ** 2 * 0.62 + ((yy - H / 2) / (H / 2)) ** 2 * 0.38
        m = cv2.cvtColor(np.clip(255 * (1 - k * r2 ** 1.25), 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        _LOOK_CACHE[key] = m
    return m


def _noise_tile(W, H, sigma):
    """Grey sensor-noise tile (64 px bigger than the frame, cut at a random offset each frame), offset by +2 sigma so
    one saturating add does it (the tone curve takes the 2 sigma back off)."""
    key = ("noise", W, H, sigma)
    t = _LOOK_CACHE.get(key)
    if t is None:
        n = np.random.default_rng(5).normal(2 * sigma, sigma, (H + 64, W + 64)).astype(np.float32)
        t = cv2.cvtColor(np.clip(n, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        _LOOK_CACHE[key] = t
    return t


def cam_fx(world, img, key="fpv", motion=True, noise=True):
    """Camera realism on a finished frame (in place where possible): motion blur from the drone's own motion (turn
    rate, strafing, fast forward flight), auto exposure easing toward mid grey, tone curve, vignette, sensor noise.
    State (exposure) is kept per view `key` on the world; random numbers come from the display's own generator."""
    H, W = img.shape[:2]
    if motion and config.SIM_CAM_MOTION_BLUR and world.motors:
        t_exp = 1 / 120.0                                        # indoor exposure time of the Tello's camera (about)
        fx = (W / 2) / math.tan(math.radians(config.HFOV_DEG / 2))
        fwd, right = _yaw_vecs(world.yaw)
        v_r, v_f = float(world.vel @ right), float(world.vel @ fwd)
        px = abs(fx * math.radians(world.yaw_rate) * t_exp + fx * v_r / 350.0 * t_exp)
        k = int(min(px, 31))
        if k >= 3:
            img = cv2.blur(img, (k, 1))
        zoom = v_f * t_exp / 400.0                                  # forward flight: a little zoom blur
        if zoom * W / 2 > 2.0:
            Mz = cv2.getRotationMatrix2D((W / 2, H / 2), 0, 1 + min(zoom, 0.03))
            img = cv2.addWeighted(img, 0.6, cv2.warpAffine(img, Mz, (W, H), borderMode=cv2.BORDER_REFLECT), 0.4, 0)
    st = world.__dict__.setdefault("_ae", {})
    small = img[H // 48::H // 24, W // 64::W // 32]                       # 24 x 32 metering grid (a view, no copy)
    lum = float(small[4:20, 6:26].mean()) * 0.6 + float(small.mean()) * 0.4       # centre-weighted metering
    want = float(np.clip(122.0 / max(lum, 1.0), 0.85, 1.35))
    g = st.get(key, want)
    g += (want - g) * 0.12
    st[key] = g
    sigma = round(float(config.SIM_CAM_NOISE), 2) if noise else 0.0
    img = cv2.LUT(img, _tone_lut(round(g, 2), 2 * sigma))
    if config.SIM_CAM_VIGNETTE > 0:
        cv2.multiply(img, _vignette(W, H, round(float(config.SIM_CAM_VIGNETTE), 3)), img, scale=1 / 255.0)
    if sigma > 0:
        oy, ox = (int(v) for v in _LOOK_RNG.integers(0, 64, 2))
        cv2.add(img, _noise_tile(W, H, sigma)[oy:oy + H, ox:ox + W], img)
    return img


_GRADE_LUT = {}


def _grade_lut():
    """Filmic S-curve with cool shadows / warm highlights (BGR per-channel LUT)."""
    lut = _GRADE_LUT.get("lut")
    if lut is None:
        x = np.arange(256, dtype=np.float32) / 255.0
        s = np.clip(0.012 + 0.98 * (0.65 * x + 0.35 * (3 * x ** 2 - 2 * x ** 3)), 0, 1)   # gentle S, lifted blacks
        b = np.clip(s + 0.035 * (1 - x) - 0.02 * x, 0, 1)                # cool shadows
        r = np.clip(s - 0.02 * (1 - x) + 0.03 * x, 0, 1)                 # warm highlights
        lut = np.stack([b, s, r], axis=1)[None].astype(np.float32) * 255
        lut = np.clip(lut, 0, 255).astype(np.uint8)
        _GRADE_LUT["lut"] = lut
    return lut


def display_grade(img):
    """DISPLAY ONLY (the operator's view - never the vision's frames): bloom on the bright LED panels / lights, a
    filmic contrast curve and a subtle cool-shadow / warm-highlight grade. ~2 ms at 960 x 720 (bloom at 1/4 size)."""
    if not config.SIM_DISPLAY_GRADE:
        return img
    H, W = img.shape[:2]
    small = cv2.resize(img, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    lum = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    _, m = cv2.threshold(lum, 205, 255, cv2.THRESH_TOZERO)
    if m.any():
        glow = cv2.GaussianBlur(cv2.bitwise_and(small, small, mask=(m > 0).astype(np.uint8)), (0, 0), 6)
        glow = cv2.resize(glow, (W, H), interpolation=cv2.INTER_LINEAR)
        img = cv2.addWeighted(img, 1.0, glow, 0.45, 0)
    return cv2.LUT(img, _grade_lut())


# ============================================================ robustness tests: domain randomisation, frame stress
# SIM_DOMAIN_RAND: one random APPEARANCE per run (drawn from the world's seed with its own generator - physics, wind
# and detections never see it): lighting (brightness, colour temperature, light direction, ambient), the floor (colour
# and texture), every gate's colour shade and the background colours. It changes the world, so the vision's frames and
# the operator's views both show it. SIM_AIGP_DARK_BLUE: AI-GP courses with dark blue gates. Both default off.
_FLOOR_KINDS = ("plain", "epoxy", "tiles", "concrete")


def _shade_color(rng, color, hue=8.0, sat=(0.75, 1.10), val=(0.70, 1.15)):
    """`color` (BGR) with its hue / saturation / value jittered (white and black gates stay grey)."""
    hsv = cv2.cvtColor(np.uint8([[color]]), cv2.COLOR_BGR2HSV)[0, 0].astype(float)
    hsv[0] = (hsv[0] + rng.uniform(-hue, hue)) % 180
    hsv[1] = np.clip(hsv[1] * rng.uniform(*sat), 0, 255)
    hsv[2] = np.clip(hsv[2] * rng.uniform(*val), 0, 255)
    return tuple(int(c) for c in cv2.cvtColor(np.uint8([[hsv]]), cv2.COLOR_HSV2BGR)[0, 0])


def _appearance(world):
    """This run's appearance changes, or None (both flags off - the frames are exactly as before). Cached on the world
    until the course / flags change: {'colors': {id(gate): BGR}, 'light', 'amb', 'key', 'lut' (gain + tint, 256x1x3),
    'floor' (BGR), 'floor_kind', 'grid' (BGR or None), 'sky' ((top BGR), (horizon BGR)), 'pad' (BGR)}."""
    blue = bool(config.SIM_AIGP_DARK_BLUE) and getattr(world, "gate_profile", None) == "aigp"
    dr = bool(config.SIM_DOMAIN_RAND)
    if not (dr or blue):
        return None
    seed = config.SIM_DOMAIN_RAND_SEED
    seed = int(getattr(world, "seed", 0) if seed is None else seed)
    key = (dr, blue, seed, tuple(config.SIM_AIGP_DARK_BLUE_BGR), id(world.objects), len(world.objects),
           getattr(world, "course_name", None))
    c = world.__dict__.get("_appearance")
    if c is not None and c[0] == key:
        return c[1]
    gates = [o for o in world.objects if o.kind == "gate"]
    ap = {"colors": {}}
    if blue:
        ap["colors"] = {id(o): tuple(int(x) for x in config.SIM_AIGP_DARK_BLUE_BGR) for o in gates}
    if dr:
        rng = np.random.default_rng([abs(seed), 9001])
        gain = rng.uniform(0.62, 1.25)                               # dim hall ... bright hall
        warm = rng.uniform(-0.12, 0.12)                              # colour temperature: + warm, - cool
        tint = (1.0 - warm, 1.0 + rng.uniform(-0.04, 0.04), 1.0 + warm)
        x = np.arange(256, dtype=np.float32)
        ap["lut"] = np.stack([np.clip(x * gain * t, 0, 255) for t in tint], axis=1).astype(np.uint8).reshape(256, 1, 3)
        az, el = rng.uniform(0, 2 * math.pi), math.radians(rng.uniform(30, 85))
        ap["light"] = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
        ap["amb"] = float(rng.uniform(0.50, 0.85))
        ap["key"] = 1.0 - ap["amb"]
        base = rng.uniform(55, 160)
        ap["floor"] = tuple(int(np.clip(base + d, 0, 255)) for d in rng.uniform(-22, 22, 3))
        ap["floor_kind"] = _FLOOR_KINDS[int(rng.integers(0, len(_FLOOR_KINDS)))]
        ap["grid"] = None if rng.random() < 0.35 else tuple(int(np.clip(c * rng.uniform(1.1, 1.35), 0, 255))
                                                            for c in ap["floor"])
        top = rng.uniform(120, 245) + rng.uniform(-25, 25, 3)
        ap["sky"] = (tuple(int(np.clip(c, 0, 255)) for c in top),
                     tuple(int(np.clip(c * rng.uniform(0.65, 1.0), 0, 255)) for c in top))
        ap["pad"] = _shade_color(rng, (200, 150, 40), hue=6, val=(0.8, 1.1))
        for o in gates:                                              # every gate its own shade of its colour
            ap["colors"][id(o)] = _shade_color(rng, ap["colors"].get(id(o), o.color))
    world._appearance = (key, ap)
    return ap


def _dr_background(img, v, hy_c, ap):
    """Plain look with domain randomisation: a background gradient of this run's colours above the horizon, its floor
    (colour + texture) below, the floor grid in its colour (or none)."""
    H, W = img.shape[:2]
    if hy_c > 0:
        a, b = np.array(ap["sky"][0], np.float32), np.array(ap["sky"][1], np.float32)
        t = np.linspace(0.0, 1.0, hy_c, dtype=np.float32)[:, None, None]
        img[:hy_c] = (a * (1 - t) + b * t).astype(np.uint8)
    if hy_c < H:
        floor = None
        if ap["floor_kind"] != "plain":
            fkey = ("drtex", ap["floor_kind"], ap["floor"])
            tex = _LOOK_CACHE.get(fkey)
            if tex is None:
                tex = _LOOK_CACHE[fkey] = _tint_field(_floor_field(ap["floor_kind"]), ap["floor"])
            h2, w2 = (H - hy_c + 1) // 2, (W + 1) // 2
            floor = _warp_floor(v, hy_c, w2, h2, tex)
        if floor is None:
            _fill_rows(img, hy_c, H, ap["floor"])
        else:
            img[hy_c:] = cv2.resize(floor, (W, floor.shape[0] * 2), interpolation=cv2.INTER_LINEAR)[:H - hy_c]
    if ap["grid"] is not None:
        _draw_segments(img, v, _GRID_SEGS, ap["grid"])


def _corrupt(rng, img, prev):
    """One H.264-style broken frame: a run of grey / smeared macroblocks (a lost slice), a torn lower part (rows
    smeared down from where the data stopped) or a noise burst."""
    H, W = img.shape[:2]
    kind = ("blocks", "tear", "noise")[int(rng.integers(0, 3))]
    if kind == "blocks":
        bh, bw = (H + 15) // 16, (W + 15) // 16
        b0 = int(rng.integers(0, bh * bw))
        run = int(rng.integers(bw, bw * max(2, bh // 3)))            # one to a third of the frame's block rows
        m = np.zeros(bh * bw, bool)
        m[b0:b0 + run] = True
        mask = np.kron(m.reshape(bh, bw), np.ones((16, 16), bool))[:H, :W]
        if prev is not None and prev.shape == img.shape and rng.random() < 0.5:
            dx, dy = (int(d) for d in rng.integers(-24, 25, 2))     # stale blocks moved by a wrong motion vector
            img[mask] = np.roll(prev, (dy, dx), axis=(0, 1))[mask]
        elif rng.random() < 0.5:                                      # decoder's grey for missing blocks
            img[mask] = (int(rng.integers(110, 145)),) * 3
        else:                                                         # ...or the all-zero-YUV green
            img[mask] = (int(rng.integers(0, 50)), int(rng.integers(120, 165)), int(rng.integers(0, 50)))
    elif kind == "tear":
        r0 = int(rng.integers(H // 4, H - 8))
        img[r0:] = img[r0 - 1:r0]                                     # the last good row smeared down
    else:
        n = rng.normal(0.0, rng.uniform(15, 40), (H, W, 1)).astype(np.float32)
        img[:] = np.clip(img.astype(np.float32) + n, 0, 255).astype(np.uint8)
    return kind


def _vision_stress(world, img):
    """SIM_VISION_DROP_PCT / SIM_VISION_CORRUPT_PCT: lose (repeat the last frame) or corrupt that % of the vision's
    frames. Own generator from the world's seed (physics, wind and detections unchanged); counts in world.stress."""
    drop, bad = float(config.SIM_VISION_DROP_PCT), float(config.SIM_VISION_CORRUPT_PCT)
    if drop <= 0 and bad <= 0:
        return img
    st = world.__dict__.get("stress")
    if st is None:
        st = world.stress = {"frames": 0, "dropped": 0, "corrupted": 0, "last": None,
                             "rng": np.random.default_rng([abs(int(getattr(world, "seed", 0))), 4242])}
    rng = st["rng"]
    st["frames"] += 1
    r = rng.random() * 100.0
    last = st["last"]
    if r < drop and last is not None:
        st["dropped"] += 1
        return last.copy()
    st["last"] = img.copy()
    if drop <= r < drop + bad:
        _corrupt(rng, img, last)
        st["corrupted"] += 1
    return img


# ============================================================ the world
class SimWorld:
    def __init__(self, objects=None, seed=0, wind=True, battery=95.0):
        self.rng = np.random.default_rng(seed)
        self.seed = seed                 # domain randomisation / frame stress draw their own numbers from it
        self.objects = objects or []
        self.cam = Camera()
        self.t = 0.0
        self.v_full = None           # cm/s at rc 100 (None = config.RC_MAX_SPEED_CMS; live sim = real Tello 2 m/s)

        self.pos = np.array([0.0, 0.0, 0.0])
        self.vel = np.zeros(3)
        self.yaw = 0.0
        self.yaw_rate = 0.0
        self.pitch = 0.0
        self.roll = 0.0
        self.flying = False
        self.motors = False
        self.battery = battery
        self.busy = ""
        self._busy_until = 0.0
        self._flip_dir = None
        self.flight_time = 0.0
        self.temp = 55.0
        self.decals = []                 # textured panels: {"quad": (4,3) TL TR BR BL, "n": facing, "tex": BGR}
        self.floor_decals = []           # textured floor patches (drawn under everything, like the home pad)
        self.brand_boxes = []            # visual-only boxes (tag poles): [(corners(8,3), BGR)]

        self.rc = (0, 0, 0, 0)
        self.rc_time = -1e9
        self._rc_hist = deque()              # (t, rc) for SIM_RC_LAG_S

        wmag = config.SIM_WIND_CMS if wind else 0.0
        ang = self.rng.uniform(0, 2 * math.pi)
        self.wind_const = np.array([math.cos(ang), math.sin(ang), 0]) * wmag * self.rng.uniform(0.3, 1.0)
        self.gust = np.zeros(3)
        self.wind_on = wind

        self.events = []                 # (t, kind, detail)
        self.contacts = []               # dicts
        self.gate_passes = []
        self._in_contact = set()
        self._gate_side = {}
        self.max_speed_seen = 0.0
        self.crashed = False

        self.history = deque(maxlen=200)     # (t, pos, yaw, pitch) for video latency
        self.vel_telemetry = "ok"            # "ok" | "dead" (vgx/vgy always 0, like many real Tellos indoors)
        self.realistic_ids = False           # True: like ByteTrack, re-entering objects get a NEW id
        self._vis_last = {}
        self._id_off = {}
        self.pads = []                       # Tello EDU mission pads on the floor: [(id 1-8, x, y)]
        self._go = None                      # pad-relative 'go': (target xyz, speed, land after)

    # ------------------------------------------------ mission pads
    def pad_below(self):
        """(id, dx, dy) of the mission pad the downward camera sees (0.3-1.2 m up, within ~0.5 m), else None."""
        if not self.flying or not 30 <= self.pos[2] <= 120:
            return None
        best = None
        for pid, px, py in self.pads:
            d = math.hypot(self.pos[0] - px, self.pos[1] - py)
            if d < 50 and (best is None or d < best[0]):
                best = (d, pid, self.pos[0] - px, self.pos[1] - py)
        return None if best is None else best[1:]

    def go_rel(self, fwd, right, up, speed):
        """SDK 'go' relative to the drone (body frame, cm) - the Tello flies it on its own position hold."""
        if not self.flying or self.busy:
            self.events.append((self.t, "error", "go: busy / not flying"))
            self.sdk_fail = getattr(self, "sdk_fail", 0) + 1
            return False
        f, r = _yaw_vecs(self.yaw)
        tgt = self.pos + f * float(fwd) + r * float(right) + np.array([0.0, 0.0, float(up)])
        err = self.rng.normal(0, config.SIM_GO_ERR_FRAC, 3) * np.array([1, 1, 0.3]) * float(np.hypot(fwd, right))
        self._go = (tgt + err, float(speed), False)
        self.busy = "go"
        self._busy_until = self.t + 30
        self.events.append((self.t, "go", f"rel ({fwd:.0f},{right:.0f},{up:.0f}) @{speed:.0f}"))
        return True

    def turn_rel(self, deg):
        """SDK 'cw' / 'ccw' (+ = clockwise / right)."""
        if not self.flying or self.busy:
            self.sdk_fail = getattr(self, "sdk_fail", 0) + 1
            return False
        self._turn_to = _wrap(self.yaw + float(deg))
        self.busy = "turn"
        self._busy_until = self.t + 10
        self.events.append((self.t, "turn", f"{deg:+.0f}"))
        return True

    def stop_move(self):
        if self.busy in ("go", "turn"):
            self.busy, self._go = "", None
            self.vel[:] = 0.0
            self.sdk_fail = getattr(self, "sdk_fail", 0) + 1

    def go_pad(self, x, y, z, speed, mid, then_land=False):
        """SDK 'go x y z speed mN': fly to (x, y, z) relative to pad N (must be in view)."""
        seen = self.pad_below()
        if seen is None or seen[0] != mid or self.busy:
            self.events.append((self.t, "error", f"go m{mid}: pad not in view"))
            return False
        px, py = next((p[1], p[2]) for p in self.pads if p[0] == mid)
        self._go = (np.array([px + x, py + y, float(z)]), float(speed), then_land)
        self.busy = "go"
        self._busy_until = self.t + 30
        self.events.append((self.t, "go", f"m{mid} ({x},{y},{z})"))
        return True

    # ------------------------------------------------ simulator-only: battery swap / full reset
    def swap_battery(self):
        """Fresh battery (landed only, like the real thing)."""
        if self.flying or self.motors or self.busy:
            self.events.append((self.t, "error", "battery swap: land first"))
            return False
        self.battery = 100.0
        self.events.append((self.t, "battery", "swapped - 100%"))
        return True

    def reset_drone(self):
        """TRUE RESET: motors off, back on the home pad facing forward, fresh battery, cool, nothing crashed."""
        self.pos[:] = 0.0
        self.vel[:] = 0.0
        self.yaw = self.yaw_rate = self.pitch = self.roll = 0.0
        self.flying = self.motors = False
        self.busy, self._busy_until, self._flip_dir, self._go = "", 0.0, None, None
        self.battery, self.temp, self.flight_time = 100.0, 55.0, 0.0
        self.crashed = False
        self.rc, self.rc_time = (0, 0, 0, 0), -1e9
        self._rc_hist.clear()
        self.contacts.clear()
        self._in_contact.clear()
        self.gate_passes.clear()
        self._gate_side.clear()
        self.history.clear()
        self.events.append((self.t, "reset", "drone back on the pad, battery 100%"))
        return True

    # ------------------------------------------------ commands
    def set_rc(self, lr, fb, ud, yaw):
        self.rc = tuple(int(np.clip(v, -100, 100)) for v in (lr, fb, ud, yaw))
        self.rc_time = self.t

    def takeoff(self):
        if self.flying or self.busy:
            return False
        if self.battery < 10:
            self.events.append((self.t, "error", "battery too low for takeoff"))
            return False
        self.motors = True
        self.busy = "takeoff"
        self._busy_until = self.t + 2.5
        self.events.append((self.t, "takeoff", ""))
        return True

    def land(self):
        if not self.motors:
            return False
        self.busy = "land"
        self._busy_until = self.t + 30
        self.events.append((self.t, "land", ""))
        return True

    def emergency(self):
        self.motors = False
        self.flying = False
        self.busy = ""
        self.events.append((self.t, "emergency", f"alt={self.pos[2]:.0f}"))

    def flip(self, d):
        if not self.flying or self.busy:
            return False
        if self.battery < config.FLIP_MIN_BATTERY:
            self.events.append((self.t, "error", "flip refused: battery < 50%"))
            return False
        self.busy = "flip"
        self._flip_dir = d
        self._busy_until = self.t + 1.2
        self.events.append((self.t, "flip", d))
        return True

    # ------------------------------------------------ physics
    def step(self, dt):
        self.t += dt
        t = self.t
        fwd, right = _yaw_vecs(self.yaw)

        rc = self.rc if (t - self.rc_time) <= config.RC_STALE_S else (0, 0, 0, 0)
        if config.SIM_RC_LAG_S > 0:                     # emulate the real Tello's stick lag
            hist = self._rc_hist
            hist.append((self.rc_time, self.rc))
            while len(hist) > 1 and hist[1][0] <= t - config.SIM_RC_LAG_S:
                hist.popleft()
            rt, r = hist[0]
            rc = r if rt <= t - config.SIM_RC_LAG_S and (t - config.SIM_RC_LAG_S - rt) <= config.RC_STALE_S \
                else (0, 0, 0, 0)
        lr, fb, ud, yw = rc

        if self.busy and t >= self._busy_until and self.busy != "land":
            if self.busy == "takeoff":
                self.flying = True
            self.busy = ""
        if self.busy:
            lr = fb = yw = 0
            ud = 0

        if self.motors:
            vf = self.v_full or config.RC_MAX_SPEED_CMS
            sport = getattr(self, "sport", False)              # Tello Fast mode: more stick speed, ~25 deg tilt
            if sport:
                vf = config.SPORT_RC_FULL_CMS
            if getattr(self, "real_model", False):         # behave like the measured real Tello
                dz = config.REAL_RC_DEADBAND
                fb = math.copysign(max(0.0, abs(fb) - dz) * 100.0 / (100 - dz), fb)
                lr = math.copysign(max(0.0, abs(lr) - dz) * 100.0 / (100 - dz), lr)
            v_cmd = fwd * fb / 100 * vf + right * lr / 100 * vf
            if getattr(self, "real_model", False):
                sp = float(np.linalg.norm(v_cmd[:2]))
                cap = config.SPORT_MAX_CMS if sport else config.TELLO_MAX_CMS
                if sp > cap:
                    v_cmd = v_cmd * (cap / sp)
            v_cmd[2] = ud / 100 * config.RC_MAX_VZ_CMS
            yaw_cmd = yw / 100 * config.RC_MAX_YAW_DPS

            if self.busy == "takeoff":
                v_cmd[:] = 0
                v_cmd[2] = 60.0 if self.pos[2] < 80 else 0.0
            elif self.busy == "land":
                v_cmd[:] = 0
                v_cmd[2] = -60.0
            elif self.busy == "go" and self._go is not None:
                tgt, spd, then_land = self._go
                err = tgt - self.pos
                dist = float(np.linalg.norm(err))
                if dist < 3.0:
                    v_cmd[:] = 0
                    self.busy, self._go = "", None
                    self.sdk_ok = getattr(self, "sdk_ok", 0) + 1
                    self.events.append((self.t, "go", "arrived"))
                    if then_land:
                        self.land()
                else:
                    v_cmd = err / dist * min(spd, 2.0 * dist)
            elif self.busy == "turn":
                v_cmd[:] = 0
                e = (self._turn_to - self.yaw + 180) % 360 - 180
                if abs(e) < 1.5:
                    self.busy = ""
                    yaw_cmd = 0.0
                    self.sdk_ok = getattr(self, "sdk_ok", 0) + 1
                    self.events.append((self.t, "turn", "done"))
                else:
                    yaw_cmd = math.copysign(min(config.SIM_TURN_DPS, 4.0 * abs(e)), e)
            elif self.busy == "flip":
                dirs = {"f": fwd, "b": -fwd, "r": right, "l": -right}
                v_cmd = dirs.get(self._flip_dir, fwd) * 40.0
                v_cmd[2] = -20.0

            alpha = 1 - math.exp(-dt / config.SIM_TAU_S)
            old_v = self.vel.copy()
            self.vel += (v_cmd - self.vel) * alpha

            if self.wind_on and self.flying:
                self.gust += (-self.gust * 0.5 + self.rng.normal(0, 8.0, 3) * np.array([1, 1, 0.2])) * dt
                drift = (self.wind_const + self.gust) * 0.6
            else:
                drift = np.zeros(3)

            self.yaw_rate += (yaw_cmd - self.yaw_rate) * (1 - math.exp(-dt / 0.15))
            self.yaw = _wrap(self.yaw + self.yaw_rate * dt)

            acc = (self.vel - old_v) / max(dt, 1e-6)
            a_f, a_r = acc @ fwd, acc @ right
            v_f, v_r = self.vel @ fwd, self.vel @ right
            # tilt limit like the real Tello: ~9 deg in SDK mode, ~25 deg in Fast (SPORT) mode (idealised model: 35)
            tilt = (config.SPORT_MAX_TILT_DEG if sport else config.TELLO_SDK_MAX_TILT_DEG) \
                if getattr(self, "real_model", False) else 35.0
            self.pitch = float(np.clip(-(math.degrees(math.atan2(a_f, G_CMS2)) + v_f * 0.06), -tilt, tilt))
            self.roll = float(np.clip(math.degrees(math.atan2(a_r, G_CMS2)) + v_r * 0.06, -tilt, tilt))

            self.pos += (self.vel + drift) * dt
            if self.flying and self.pos[2] < 10 and self.busy != "land":
                self.pos[2] = 10
                self.vel[2] = max(self.vel[2], 0)
            if self.busy == "land" and self.pos[2] <= 0:
                self.pos[2] = 0
                self.vel[:] = 0
                self.flying = False
                self.motors = False
                self.busy = ""
                self.events.append((t, "landed", ""))
            self.battery -= config.SIM_BATTERY_DRAIN_PER_S * dt
            self.flight_time += dt
            self.temp = min(self.temp + 0.02 * dt, 85)
        else:
            # unpowered: fall
            self.yaw_rate = 0
            if self.pos[2] > 0:
                self.vel[2] -= G_CMS2 * dt
                self.vel[:2] *= 0.98
                self.pos += self.vel * dt
                if self.pos[2] <= 0:
                    impact = abs(self.vel[2])
                    self.pos[2] = 0
                    self.events.append((t, "impact", f"{impact:.0f}cm/s"))
                    if impact > 150:
                        self.crashed = True
                    self.vel[:] = 0
            else:
                self.vel[:] = 0
            self.pitch = self.roll = 0

        self.max_speed_seen = max(self.max_speed_seen, float(np.linalg.norm(self.vel[:2])))
        self._collisions(t)
        self._gates(t)
        self.history.append((t, self.pos.copy(), self.yaw, self.pitch))

    @staticmethod
    def _obj_boxes(obj, t):
        """(overall lo, hi), [per-prim (lo, hi)] of an object - cached for static objects (same key as its prims)."""
        if obj.path is None:
            key = (tuple(obj.pos), obj.yaw, obj.color)
            c = getattr(obj, "_boxes", None)
            if c is not None and c[0] == key:
                return c[1]
        boxes = [_aabb(corners) for corners, _ in obj.prims(t)]
        if boxes:
            lo = np.min([b[0] for b in boxes], axis=0)
            hi = np.max([b[1] for b in boxes], axis=0)
        else:
            lo = hi = np.full(3, 1e9)
        out = ((lo, hi), boxes)
        if obj.path is None:
            obj._boxes = (key, out)
        return out

    def _collisions(self, t):
        R = config.SIM_DRONE_RADIUS_CM
        for idx, obj in enumerate(self.objects):
            (lo_all, hi_all), boxes = self._obj_boxes(obj, t)
            # broad phase: nowhere near this object -> no prim can touch (the per-prim checks of every gate / rope
            # every physics step held the GIL and starved the live station's main loop on big courses)
            if (self.pos < lo_all - R).any() or (self.pos > hi_all + R).any():
                if self._in_contact and any(k[0] == idx for k in self._in_contact):
                    self._in_contact = {k for k in self._in_contact if k[0] != idx}
                continue
            hit = False
            for k, (lo, hi) in enumerate(boxes):
                closest = np.clip(self.pos, lo, hi)
                diff = self.pos - closest
                dist = float(np.linalg.norm(diff))
                if dist < R:
                    hit = True
                    n = diff / dist if dist > 1e-6 else -self.vel / (np.linalg.norm(self.vel) + 1e-6)
                    v_in = float(-(self.vel @ n))
                    key = (idx, k)
                    if key not in self._in_contact:
                        self._in_contact.add(key)
                        rec = {"t": round(t, 2), "object": obj.name, "cls": obj.cls,
                               "kind": obj.kind, "speed": round(max(v_in, 0.0), 1)}
                        self.contacts.append(rec)
                        self.events.append((t, "contact", f"{obj.name} @ {rec['speed']}cm/s"))
                    # push out & kill inward velocity
                    self.pos = closest + n * R
                    if v_in > 0:
                        self.vel += n * v_in
                    if self.busy == "land" and n[2] > 0.7:
                        # touched down on top of something (chair/table): a Tello just lands there
                        self.vel[:] = 0
                        self.flying = False
                        self.motors = False
                        self.busy = ""
                        self.events.append((t, "landed", f"on top of {obj.name}"))
                else:
                    self._in_contact.discard((idx, k))

    def _gates(self, t):
        for idx, obj in enumerate(self.objects):
            if obj.kind != "gate":
                continue
            fwd, right = _yaw_vecs(obj.yaw)
            oh = getattr(obj, "opening_h", None) or obj.opening
            c = obj.at(t) + [0, 0, obj.bar + oh / 2]
            rel = self.pos - c
            side = float(rel @ fwd)
            prev = self._gate_side.get(idx)
            self._gate_side[idx] = side
            if prev is not None and (prev < 0) != (side < 0):
                lat = abs(float(rel @ right))
                vert = abs(rel[2])
                if getattr(obj, "shape", "square") == "ring":
                    inside = math.hypot(lat, vert) < obj.opening / 2
                else:
                    inside = lat < obj.opening / 2 and vert < oh / 2
                if inside:
                    self.gate_passes.append({"t": round(t, 2), "gate": obj.name,
                                             "lat": round(lat, 1), "vert": round(vert, 1),
                                             "dir": 1 if side > 0 else -1})   # +1 = along the gate's facing
                    self.events.append((t, "gate_pass", obj.name))

    # ------------------------------------------------ outputs
    def tello_state(self):
        s = config.VEL_SCALE_TO_CMS
        if config.VEL_FRAME == "body":
            fwd, right = _yaw_vecs(self.yaw)
            vx, vy = self.vel @ fwd, self.vel @ right
        else:
            vx, vy = self.vel[0], self.vel[1]
        if self.vel_telemetry == "dead":
            vx = vy = 0.0
        pad = self.pad_below()
        return DroneState(
            pad_id=pad[0] if pad else -1, pad_x=round(pad[1]) if pad else 0, pad_y=round(pad[2]) if pad else 0,
            pad_z=round(self.pos[2]) if pad else 0,
            battery=max(0, int(self.battery)),
            height=int(round(self.pos[2] / 10.0) * 10),     # Tello 'h' is coarse
            tof=int(self.pos[2] + 10 + self.rng.normal(0, 1)),
            baro=round(self.pos[2] / 100 + 100.0, 2),
            pitch=int(round(self.pitch)), roll=int(round(self.roll)),
            yaw=int(round(config.YAW_SIGN * self.yaw)),
            vgx=int(round(config.VEL_SIGN_X * vx / s)), vgy=int(round(config.VEL_SIGN_Y * vy / s)),
            vgz=int(round(-self.vel[2] / s)),
            templ=int(self.temp), temph=int(self.temp + 2),
            flight_time=int(self.flight_time),
            is_flying=self.flying, busy=self.busy, link_age=0.0, wifi_snr=90,
        )

    def delayed_pose(self, latency=config.SIM_VIDEO_LATENCY_S):
        target = self.t - latency
        for rec in reversed(self.history):
            if rec[0] <= target:
                return rec
        if self.history:
            return self.history[0]
        return (self.t, self.pos.copy(), self.yaw, self.pitch)

    def ground_truth_detections(self, latency=config.SIM_VIDEO_LATENCY_S, noise=True, dropout=None):
        dropout = config.SIM_DET_DROPOUT if dropout is None else dropout
        t, pos, yaw, pitch = self.delayed_pose(latency)
        cam_pos = pos
        out = []
        W, H = self.cam.w, self.cam.h
        projected = []
        for idx, obj in enumerate(self.objects):
            pts = self.cam.to_cam(obj.bbox_corners(self.t), cam_pos, yaw)
            front = pts[pts[:, 0] > NEAR]
            if len(front) < 2:
                continue
            uv = self.cam.project(front, pitch)
            x1, y1 = uv.min(axis=0)
            x2, y2 = uv.max(axis=0)
            projected.append((float(front[:, 0].min()), idx, obj, x1, y1, x2, y2))
        projected.sort(key=lambda p: p[0])               # nearest first
        occluders = []
        for depth, idx, obj, x1, y1, x2, y2 in projected:
            full = max((x2 - x1) * (y2 - y1), 1)
            cx1, cy1, cx2, cy2 = max(x1, 0), max(y1, 0), min(x2, W), min(y2, H)
            if cx2 <= cx1 or cy2 <= cy1:
                continue
            area = (cx2 - cx1) * (cy2 - cy1)
            vis = area / full
            # hidden behind nearer solid objects (people / furniture; gates are mostly hole)
            hidden = sum(max(0.0, min(cx2, ox2) - max(cx1, ox1)) * max(0.0, min(cy2, oy2) - max(cy1, oy1))
                         for ox1, oy1, ox2, oy2 in occluders) / area
            if obj.kind != "gate":
                occluders.append((cx1, cy1, cx2, cy2))
            if obj.cls == "billboard":                         # scenery: hides things behind it, never a target
                continue
            if vis < 0.30 or (cy2 - cy1) < 10 or hidden > 0.6:
                continue
            if noise:
                if self.rng.random() < dropout:
                    continue
                j = 0.015 * max(cx2 - cx1, cy2 - cy1)
                cx1, cy1, cx2, cy2 = (v + self.rng.normal(0, j) for v in (cx1, cy1, cx2, cy2))
            tid = idx + 1
            if self.realistic_ids:
                if self.t - self._vis_last.get(idx, self.t) > 1.0:
                    self._id_off[idx] = self._id_off.get(idx, 0) + 100
                self._vis_last[idx] = self.t
                tid += self._id_off.get(idx, 0)
            out.append(Detection(cls=obj.cls, conf=float(self.rng.uniform(0.6, 0.95)) if noise else 0.9,
                                 box=(float(cx1), float(cy1), float(cx2), float(cy2)), track_id=tid))
        return out

    # ------------------------------------------------ render
    def render(self, latency=config.SIM_VIDEO_LATENCY_S, branded=None):
        """What the Tello's own camera sees (video latency ago) - this is what the vision runs on. The HORUS
        SKYWORKS branding is a DISPLAY layer: left out of the vision's frames (branded=None ->
        config.SIM_BRANDING_VISION), drawn in what the operator sees (render_display / render_chase)."""
        t, pos, yaw, pitch = self.delayed_pose(latency)
        return self.render_pose(pos, yaw, pitch, branded)

    def render_pose(self, pos, yaw, pitch, branded=None):
        """The drone camera at an explicit pose (the display copy of a vision frame uses the same pose). Plain look
        unless SIM_LOOK_VISION / SIM_CAM_FX_VISION (A/B tests of the hall look / camera effects in the vision)."""
        branded = config.SIM_BRANDING_VISION if branded is None else branded
        img = self._render_view(_View(self.cam, pos, yaw, pitch), branded=branded, look=config.SIM_LOOK_VISION)
        if config.SIM_CAM_FX_VISION:
            img = cam_fx(self, img, "vision")
        return _vision_stress(self, img)                      # dropped / corrupted frames (stress tests, default off)

    def render_display(self, pos, yaw, pitch):
        """What the OPERATOR sees of the drone camera: the vision's frame at the same pose, with every display layer
        on - the HORUS SKYWORKS branding, the racing-hall look (SIM_LOOK) and camera realism (SIM_CAM_FX)."""
        s = config.SIM_DISPLAY_SCALE
        gpu = self._gpu(_View(self.cam, pos, yaw, pitch))
        if gpu is not None:
            img = gpu
        elif s < 1.0:
            # rendered smaller and scaled up: the hall look at full size cost the live loop ~15 ms a frame
            W, H = self.cam.w, self.cam.h
            key = (int(W * s) // 2 * 2, int(H * s) // 2 * 2)
            cam = self.__dict__.get("_disp_cam")
            if cam is None or (cam.w, cam.h) != key:
                cam = self._disp_cam = Camera(*key)
            img = self._render_view(_View(cam, pos, yaw, pitch), branded=True, look=config.SIM_LOOK)
            img = cv2.resize(img, (W, H), interpolation=cv2.INTER_LINEAR)
        else:
            img = self._render_view(_View(self.cam, pos, yaw, pitch), branded=True, look=config.SIM_LOOK)
        if config.SIM_CAM_FX:
            img = cam_fx(self, img, "fpv")
        return display_grade(img)

    def _gpu(self, v, extra=()):
        """The GPU view (tello_core/gl_render.py) for the operator, or None -> the software renderer. Any OpenGL
        trouble switches it off for the session (logged once), the old view carries on."""
        if not (config.SIM_GPU and config.SIM_LOOK):
            return None
        try:
            from . import gl_render
            r = gl_render.get()
            return r.render(self, v, extra) if r is not None else None
        except Exception as e:
            config.SIM_GPU = False
            print(f"[sim] GPU view off ({e}) - software view")
            return None

    def display_differs(self):
        """True when render_display() draws something the vision's frame doesn't (else the station shows the vision
        frame as it is and saves a render)."""
        branding = bool(self.decals or self.floor_decals or self.brand_boxes) and not config.SIM_BRANDING_VISION
        look = config.SIM_LOOK and not config.SIM_LOOK_VISION
        fx = config.SIM_CAM_FX and not config.SIM_CAM_FX_VISION
        return branding or look or fx or config.SIM_DISPLAY_GRADE

    def render_chase(self, view=None, cam=None):
        """THIRD-PERSON view for the operator (display only - the vision always uses render()): a chase camera
        behind and above the drone, with a Tello model built to the real specs (98 x 92.5 x 41 mm, 3-inch props,
        prop guards) pitching / rolling with the simulated attitude. view: (x, y, z, yaw, tilt_deg) of the chase
        camera (ChaseCam smooths it); default = straight behind."""
        if view is None:
            fwd, _ = _yaw_vecs(self.yaw)
            p = self.pos - fwd * config.SIM_CHASE_BACK_CM + np.array([0, 0, config.SIM_CHASE_UP_CM])
            view = (p[0], p[1], p[2], self.yaw, config.SIM_CHASE_TILT_DEG)
        x, y, z, yaw, tilt = view
        vv = _View(cam or self.cam, np.array([x, y, z], float), yaw, 0.0, tilt)
        model = tello_model(self.pos, self.yaw, self.pitch, self.roll, self.t, spinning=self.motors)
        img = self._gpu(vv, model)
        if img is None:
            img = self._render_view(vv, extra=model, look=config.SIM_LOOK)
        if config.SIM_CAM_FX:                                  # a broadcast-style camera: no shake blur, no grain
            img = cam_fx(self, img, "chase", motion=False, noise=False)
        return display_grade(img)

    def _render_view(self, v, extra=(), branded=True, look=False):
        pos, yaw, pitch = v.pos, v.yaw, v.pitch
        cam = v
        W, H = v.cam.w, v.cam.h
        img = np.empty((H, W, 3), np.uint8)
        hy = int(v.cam.cy + v.cam.fy * (math.tan(math.radians(pitch)) - math.tan(math.radians(v.tilt))))
        hy_c = int(np.clip(hy, 0, H))
        ap = _appearance(self)                                 # domain randomisation / dark blue gates (None: off)
        if look:                                               # racing hall (display layer)
            drone = None
            if extra:                                          # chase view: a soft shadow replaces the model's hard one
                drone, extra = (self.pos, self.yaw), extra[:-1]
            _look_background(self, img, v, hy_c, drone)
        elif ap is not None and "sky" in ap:
            _dr_background(img, cam, hy_c, ap)
        else:
            # sky gradient + floor
            if hy_c > 0:
                img[:hy_c] = cv2.resize(_sky_column(hy_c), (W, hy_c), interpolation=cv2.INTER_NEAREST)  # = broadcast, faster
            _fill_rows(img, hy_c, H, (95, 110, 105))
            # floor grid (all 82 lines transformed / clipped / projected at once - same result as one by one)
            _draw_segments(img, cam, _GRID_SEGS, (120, 140, 130))
        # home pad
        pad = cam.to_cam(np.array([[-20, -20, 0], [20, -20, 0], [20, 20, 0], [-20, 20, 0]], float), pos, yaw)
        poly = _clip_near(list(pad))
        if len(poly) >= 3:
            uv = cam.project(np.array(poly), pitch).astype(np.int32)
            cv2.fillPoly(img, [uv], ap["pad"] if ap is not None and "pad" in ap else (200, 150, 40), cv2.LINE_AA)
        floor_decals = list(self.floor_decals) if branded else []
        if look:
            floor_decals += _hall(self)["decals"]              # chequered start / finish line under gate 1
        for d in floor_decals:                                 # textured floor patches (logo start pad)
            cq = cam.to_cam(d["quad"])
            if (cq[:, 0] >= NEAR).all():
                _draw_texture(img, d["tex"], np.clip(cam.project(cq), -4 * W, 5 * W).astype(np.int32))
            else:                                              # partly behind the camera: plain navy patch
                poly = _clip_near(list(cq))
                if len(poly) >= 3:
                    cv2.fillPoly(img, [np.clip(cam.project(np.array(poly)), -4 * W, 5 * W).astype(np.int32)],
                                 d.get("color", (32, 17, 1)), cv2.LINE_AA)

        # objects (painter's algorithm over faces)
        faces = []
        light = np.array([0.4, -0.3, 0.85])
        amb, key = 0.70, 0.30
        if ap is not None and "light" in ap:
            light, amb, key = ap["light"], ap["amb"], ap["key"]
        recol = ap["colors"] if ap is not None else {}
        prims = [(obj.cls, corners, recol[id(obj)] if id(obj) in recol and color == obj.color else color)
                 for obj in self.objects for corners, color in obj.prims(self.t)
                 if not (look and obj.cls == "wall")]           # hall look: the hall walls stand in for room walls
        if branded:
            prims += [("brand", corners, color) for corners, color in self.brand_boxes]
        if look:
            prims += _hall(self)["truss"]                      # where the hanging gates' ropes end
        if extra:                                              # drone model: many small boxes, vectorised
            faces += _model_faces(v, extra, light, look)
        if prims:
            faces += _scene_faces(v, prims, light, look, amb, key)
        if branded:
            faces += self._decal_faces(v)                      # textured panels (HORUS SKYWORKS branding)
            if look:
                faces += self._decal_faces(v, _hall(self).get("banners", []))   # arena banners on the hall walls
        faces.sort(key=lambda f: -f[0])
        for face in faces:
            _, poly, color, uv = face[:4]
            if uv is None:
                uv = cam.project(np.array(poly), pitch)
            textured = len(face) > 4 and face[4] is not None
            if not textured and (uv.min() < -4 * W or uv.max() > 5 * W):
                uv = _clip_rect(uv, -4 * W, 5 * W)              # a face right by the camera keeps its true shape
                if len(uv) < 3:
                    continue
            uv = np.minimum(np.maximum(uv, -4 * W), 5 * W).astype(np.int32)    # = np.clip, less overhead per face
            if textured:
                _draw_texture(img, face[4], uv)
                continue
            cv2.fillPoly(img, [uv], color, cv2.LINE_AA)
            if look and config.SIM_DISPLAY_GRADE:              # display: a faint crease, not a cartoon outline
                edge = tuple(int(c * 0.9) for c in color)
            else:
                edge = tuple(int(c * 0.72) for c in color) if look else tuple(max(0, c - 40) for c in color)
            cv2.polylines(img, [uv], True, edge, 1, cv2.LINE_AA)
        for m in getattr(self, "fiducials", []):               # ArUco markers on the walls (fiducial localization)
            self._draw_marker(img, m, v)
        if not self.motors and self.pos[2] <= 0 and self.t > 0.5 and self.crashed:
            cv2.putText(img, "CRASHED", (W // 2 - 120, H // 2), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 4)
        if ap is not None and "lut" in ap:                     # this run's brightness + colour temperature
            img = cv2.LUT(img, ap["lut"])
        return img

    def _decal_faces(self, v, decals=None):
        """Painter's-list entries for the textured panels facing the camera: (depth, None, colour, uv, texture)."""
        out = []
        for d in (self.decals if decals is None else decals):
            q = d["quad"]
            if float((q.mean(axis=0) - v.pos) @ d["n"]) >= 0:   # seen from behind
                continue
            cq = v.to_cam(q)
            if (cq[:, 0] < NEAR * 2).any():                     # (partly) behind the camera: skip
                continue
            out.append((float(cq[:, 0].mean()), None, (32, 17, 1), v.project(cq), d["tex"]))
        return out

    def _draw_marker(self, img, m, v):
        from .fiducials import marker_axes, marker_image
        pos = v.pos
        cache = self.__dict__.setdefault("_marker_imgs", {})
        if m["id"] not in cache:
            cache[m["id"]] = cv2.cvtColor(marker_image(m["id"], 120), cv2.COLOR_GRAY2BGR)
        mk = cache[m["id"]]
        xa, ya, za = marker_axes(m["yaw"])
        c = np.array([m["x"], m["y"], m["z"]], float)
        if (pos - c) @ za <= 0:                                  # seen from behind the wall
            return
        h = m["size"] * 1.5 / 2                                  # printed sheet incl. the white quiet zone
        world = np.array([c - h * xa + h * ya, c + h * xa + h * ya, c + h * xa - h * ya, c - h * xa - h * ya])
        cp = v.to_cam(world)
        if (cp[:, 0] < NEAR * 4).any():
            return
        uv = v.project(cp).astype(np.float32)
        H, W = img.shape[:2]
        if uv[:, 0].max() < 0 or uv[:, 0].min() > W or uv[:, 1].max() < 0 or uv[:, 1].min() > H:
            return
        s = mk.shape[0] - 1
        Hm = cv2.getPerspectiveTransform(np.float32([[0, 0], [s, 0], [s, s], [0, s]]), uv)
        warped = cv2.warpPerspective(mk, Hm, (W, H), flags=cv2.INTER_LINEAR)
        mask = cv2.warpPerspective(np.full(mk.shape[:2], 255, np.uint8), Hm, (W, H)) > 128
        img[mask] = warped[mask]

    def render_depth(self, scale=0.25, latency=config.SIM_VIDEO_LATENCY_S):
        """GROUND-TRUTH depth image (cm along the camera's forward axis) at `scale` x the camera resolution:
        floor plane + every visible object face (per-pixel plane intersection, nearest wins). For training and
        checking obstacle avoidance and the monocular depth network. Sky = 0 (no return)."""
        t, pos, yaw, pitch = self.delayed_pose(latency)
        cam = self.cam
        W, H = int(cam.w * scale), int(cam.h * scale)
        fx, fy, cx, cy = cam.fx * scale, cam.fy * scale, cam.cx * scale, cam.cy * scale
        shift = fy * math.tan(math.radians(pitch))
        u = (np.arange(W, dtype=np.float32) + 0.5)[None, :]
        v = (np.arange(H, dtype=np.float32) + 0.5)[:, None]
        rx = np.broadcast_to((u - cx) / fx, (H, W))           # ray per unit forward: right, up
        ry = np.broadcast_to((cy + shift - v) / fy, (H, W))
        depth = np.zeros((H, W), np.float32)
        cam_z = float(pos[2])
        floor = ry < -1e-4
        depth[floor] = cam_z / -ry[floor]                     # forward distance where the ray meets z = 0
        depth[depth > 3000] = 0
        for obj in self.objects:
            for corners, _ in obj.prims(self.t):
                cpts = cam.to_cam(corners, pos, yaw)          # (fwd, right, up)
                center = cpts.mean(axis=0)
                for f in _FACES:
                    fp = cpts[list(f)]
                    n = np.cross(fp[1] - fp[0], fp[3] - fp[0])
                    nn = np.linalg.norm(n)
                    if nn < 1e-6:
                        continue
                    n = n / nn
                    if (fp.mean(axis=0) - center) @ n < 0:
                        n = -n
                    if fp.mean(axis=0) @ n >= 0:              # back face (seen from the camera at the origin)
                        continue
                    poly = _clip_near(list(fp))
                    if len(poly) < 3:
                        continue
                    pa = np.array(poly)
                    uv = np.stack([cx + fx * pa[:, 1] / pa[:, 0], cy - fy * pa[:, 2] / pa[:, 0] + shift], axis=1)
                    uv = np.clip(uv, -4 * W, 5 * W).astype(np.int32)
                    x1, y1 = max(0, uv[:, 0].min()), max(0, uv[:, 1].min())
                    x2, y2 = min(W, uv[:, 0].max() + 1), min(H, uv[:, 1].max() + 1)
                    if x2 <= x1 or y2 <= y1:
                        continue
                    mask = np.zeros((y2 - y1, x2 - x1), np.uint8)
                    cv2.fillPoly(mask, [uv - (x1, y1)], 1)
                    m = mask.astype(bool)
                    # plane n . p = d, ray p = s * (1, rx, ry)  ->  s = d / (n . (1, rx, ry))
                    d = float(n @ fp[0])
                    den = n[0] + n[1] * rx[y1:y2, x1:x2] + n[2] * ry[y1:y2, x1:x2]
                    with np.errstate(divide="ignore", invalid="ignore"):
                        s = np.where(np.abs(den) > 1e-6, d / den, 0)
                    sub = depth[y1:y2, x1:x2]
                    take = m & (s > NEAR) & ((sub == 0) | (s < sub))
                    sub[take] = s[take]
        return depth

    def summary(self):
        return {
            "t": round(self.t, 1),
            "pos": [round(float(v), 1) for v in self.pos],
            "contacts": self.contacts,
            "gate_passes": self.gate_passes,
            "battery": round(self.battery, 1),
            "crashed": self.crashed,
            "flying": self.flying,
            "max_speed": round(self.max_speed_seen, 1),
        }


def _aabb(corners):
    return corners.min(axis=0), corners.max(axis=0)


def _wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def _clip_segment(cpts):
    a, b = cpts
    if a[0] < NEAR and b[0] < NEAR:
        return None
    if a[0] < NEAR:
        a = a + (b - a) * (NEAR - a[0]) / (b[0] - a[0])
    elif b[0] < NEAR:
        b = b + (a - b) * (NEAR - b[0]) / (a[0] - b[0])
    return np.array([a, b])


# ============================================================ scenario builders
def scene_lockon(rng):
    """Three objects on stands at different spots; returns (objects, target_name)."""
    objs = []
    # tables / stands (furniture, not selectable by YOLO class names we use)
    spots = []
    for i in range(3):
        ang = rng.uniform(-6, 6) + (i - 1) * 17           # all three start inside the 70deg FOV
        dist = rng.uniform(170, 380)
        x, y = dist * math.cos(math.radians(ang)), dist * math.sin(math.radians(ang))
        spots.append((x, y))
    classes = [("bottle", (7, 7, 23), (40, 140, 40)),
               ("teddy bear", (20, 22, 30), (60, 110, 170)),
               ("sports ball", (22, 22, 22), (40, 40, 200))]
    rng.shuffle(classes)
    for i, ((x, y), (cls, (d, w, h), col)) in enumerate(zip(spots, classes)):
        stand_h = rng.uniform(55, 95)
        objs.append(SimObject(f"stand{i}", "pedestal", (x, y, 0), (16, 16, stand_h), (90, 90, 100)))
        objs.append(SimObject(f"{cls}", cls, (x, y, stand_h), (d, w, h), col))
    target = classes[int(rng.integers(0, 3))][0]
    return objs, target


def person_path(kind, rng, speed=None):
    speed = speed or rng.uniform(40, 90)
    x0 = rng.uniform(260, 320)
    y0 = rng.uniform(-40, 40)
    walk_start = 6.0

    if kind == "line":
        ang = math.radians(rng.uniform(-35, 35))

        def p(t):
            s = max(0.0, t - walk_start) * speed
            return x0 + s * math.cos(ang), y0 + s * math.sin(ang), math.degrees(ang)
    elif kind == "turn":
        def p(t):
            s = max(0.0, t - walk_start) * speed
            if s < 250:
                return x0 + s, y0, 0.0
            s2 = s - 250
            return x0 + 250, y0 + s2, 90.0
    elif kind == "circle":
        r = rng.uniform(150, 250)

        def p(t):
            th = max(0.0, t - walk_start) * speed / r
            return x0 + r * math.sin(th), y0 + r * (1 - math.cos(th)), math.degrees(th)
    elif kind == "toward":
        def p(t):
            s = max(0.0, t - walk_start) * speed * 0.7
            s = min(s, 220)
            return x0 - s, y0, 180.0
    else:  # stopgo
        def p(t):
            tt = max(0.0, t - walk_start)
            cyc = tt % 8.0
            n = tt // 8.0
            s = n * 4 * speed + min(cyc, 4.0) * speed
            return x0 + s, y0, 0.0
    return p


def wander_path(rng, box=((150, 950), (-550, 550)), speed=None):
    """A person strolling between random spots in `box` (cm), pausing now and then - loops forever."""
    speed = speed or rng.uniform(30, 80)
    pts = [(rng.uniform(*box[0]), rng.uniform(*box[1])) for _ in range(int(rng.integers(3, 6)))]
    pauses = [rng.uniform(0, 3) for _ in pts]
    legs, t_acc = [], 0.0
    for i in range(len(pts)):
        a, b = pts[i], pts[(i + 1) % len(pts)]
        d = math.hypot(b[0] - a[0], b[1] - a[1])
        legs.append((t_acc, a, b, d / speed, pauses[i]))
        t_acc += d / speed + pauses[i]
    period = t_acc

    def p(t):
        tt = t % period
        for t0, a, b, dur, pause in legs:
            if tt < t0 + pause:
                ang = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
                return a[0], a[1], ang
            if tt < t0 + pause + dur:
                u = (tt - t0 - pause) / dur
                ang = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
                return a[0] + u * (b[0] - a[0]), a[1] + u * (b[1] - a[1]), ang
        return pts[0][0], pts[0][1], 0.0
    return p


def scene_crowd(rng, n=None):
    """Practice crowd: n people (config.SIM_CROWD) with different shirts and heights wandering round the area -
    for picking, switching (Z / X / D-pad), following and tagging among many."""
    n = config.SIM_CROWD if n is None else n
    objs = []
    for i in range(n):
        shirt = SHIRTS[i % len(SHIRTS)] if i < len(SHIRTS) else tuple(int(v) for v in rng.integers(30, 230, 3))
        h = float(rng.uniform(155, 192))
        objs.append(SimObject(f"walker{i + 1}", "person", (0, 0, 0), (28, 45, h), shirt, kind="person",
                              path=wander_path(rng)))
    return objs


def scene_follow(rng, kind="line", distractor=True):
    path = person_path(kind, rng)
    shirt = tuple(int(v) for v in rng.integers(40, 220, 3))
    objs = [SimObject("operator", "person", (0, 0, 0), (28, 45, 172), shirt, kind="person", path=path)]
    if distractor:
        objs.append(SimObject("bystander", "person", (rng.uniform(250, 500), rng.choice([-1, 1]) * rng.uniform(200, 320), 0),
                              (28, 45, 165), (200, 200, 200), kind="person"))
    for i in range(3):
        objs.append(SimObject(f"chair{i}", "chair", (rng.uniform(200, 900), rng.uniform(-400, 400), 0),
                              (45, 45, 90), (60, 80, 120)))
    return objs


SHIRTS = [(40, 40, 200), (40, 170, 40), (200, 90, 30), (30, 200, 230), (180, 40, 170), (230, 230, 230),
          (30, 30, 30), (0, 120, 255)]


def scene_people(rng, n=4, behind_first=True, movers=1):
    """n people with clearly different shirts spread around the drone (some behind it).
    `movers` of them walk back and forth so they leave and re-enter the camera view."""
    shirts = [SHIRTS[i] for i in rng.permutation(len(SHIRTS))[:n]]
    base = rng.uniform(0, 360)
    objs = []
    for i in range(n):
        ang = base + i * 360.0 / n + rng.uniform(-15, 15)
        if behind_first and i == 0:
            ang = 180 + rng.uniform(-30, 30)
        dist = rng.uniform(260, 420)
        x, y = dist * math.cos(math.radians(ang)), dist * math.sin(math.radians(ang))
        path = None
        if i >= n - movers:
            a0, span, speed = math.radians(ang), math.radians(rng.uniform(70, 110)), rng.uniform(0.15, 0.25)

            def path(t, a0=a0, span=span, speed=speed, dist=dist):
                a = a0 + span * math.sin(speed * t)
                return dist * math.cos(a), dist * math.sin(a), math.degrees(a)
        objs.append(SimObject(f"person{i + 1}", "person", (x, y, 0), (28, 45, rng.uniform(160, 185)),
                              shirts[i], kind="person", path=path))
    return objs


def rand_gate_color(rng):
    """Any colour a race organiser might pick: saturated hues, plus white and black gates."""
    r = rng.random()
    if r < 0.10:
        return (235, 235, 235)
    if r < 0.17:
        return (28, 28, 28)
    hsv = np.uint8([[[rng.uniform(0, 180), rng.uniform(190, 255), rng.uniform(170, 255)]]])
    return tuple(int(v) for v in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])


def _place(points, yaws, rng, start_back=180.0, start_jitter=20.0):
    """Course points in their own frame -> world frame where the drone starts at the origin facing +x,
    `start_back` cm before gate 1 on its axis (with some heading / offset jitter)."""
    p0 = np.array(points[0][:2], float)
    y0 = math.radians(yaws[0] + rng.uniform(-start_jitter, start_jitter))
    s = p0 - start_back * np.array([math.cos(y0), math.sin(y0)]) + rng.uniform(-30, 30, 2)
    c, si = math.cos(-y0), math.sin(-y0)
    out = []
    for (x, y, z), yaw in zip(points, yaws):
        d = np.array([x, y]) - s
        out.append(((c * d[0] - si * d[1], si * d[0] + c * d[1], z), _wrap(yaw - math.degrees(y0))))
    return out


def scene_race(rng, layout="random", n=None):
    """Race courses for the gate brain. Every gate gets a random colour.
      line   - 3 gates roughly in a row (the original easy course)
      slalom - 5 gates zig-zagging left/right, different heights, angled
      random - UNKNOWN course: 5-7 gates, each leg turns up to +-70 deg, heights 30-110 cm
      loop   - 5 gates around an oval (laps)"""
    pts, yaws = [], []
    if layout == "line":
        n = n or 3
        x = y = 0.0
        for i in range(n):
            x += rng.uniform(260, 340)
            y += rng.uniform(-60, 60)
            pts.append((x, y, rng.uniform(40, 90)))
            yaws.append(float(rng.uniform(-10, 10)))
        placed = list(zip(pts, yaws))
    elif layout == "slalom":
        n = n or 5
        x = 0.0
        side = rng.choice([-1, 1])
        for i in range(n):
            x += rng.uniform(280, 340)
            pts.append((x, side * rng.uniform(80, 140), rng.uniform(35, 110)))
            side = -side
        for i in range(n):
            a = np.array(pts[i][:2]) - (np.array(pts[i - 1][:2]) if i else np.array([0.0, 0.0]))
            b = (np.array(pts[i + 1][:2]) - np.array(pts[i][:2])) if i + 1 < n else a
            d = a / np.linalg.norm(a) + b / np.linalg.norm(b)
            yaws.append(math.degrees(math.atan2(d[1], d[0])) + rng.uniform(-8, 8))
        placed = list(zip(pts, yaws))
    elif layout == "loop":
        n = n or 5
        k = max(1.0, n / 5.0)                          # more gates -> bigger loop (same ~4 m between gates)
        a, b = k * rng.uniform(380, 460), k * rng.uniform(240, 300)
        th0 = rng.uniform(0, 2 * math.pi)
        for i in range(n):
            th = th0 + 2 * math.pi * i / n
            pts.append((a * math.cos(th), b * math.sin(th), rng.uniform(40, 100)))
            yaws.append(math.degrees(math.atan2(b * math.cos(th), -a * math.sin(th))) + rng.uniform(-8, 8))
        placed = _place(pts, yaws, rng)
    elif layout == "ladder":
        # A2RL "ladder": gates in a row climbing then descending - precise height changes between gates
        bottoms = [20, 65, 110, 65, 20][: n or 5]
        x = 0.0
        for z in bottoms:
            x += rng.uniform(270, 330)
            pts.append((x, rng.uniform(-30, 30), z))
            yaws.append(float(rng.uniform(-6, 6)))
        placed = list(zip(pts, yaws))
    elif layout == "splits":
        # A2RL "split-S", Tello style (no loops): out through a HIGH gate, then a diving 180 deg turn back through
        # a LOW gate beside it, then home through a mid gate
        d, side = rng.uniform(320, 380), rng.choice([-1.0, 1.0])
        w = side * rng.uniform(230, 270)            # room for a Tello's turn (it can't loop like a race quad)
        pts = [(d, rng.uniform(-20, 20), 100.0), (d + rng.uniform(40, 80), w, 20.0),
               (rng.uniform(-60, 0), w + side * rng.uniform(-20, 20), 55.0)]
        yaws = [float(rng.uniform(-5, 5)), 180.0 + float(rng.uniform(-5, 5)), 180.0 + float(rng.uniform(-8, 8))]
        placed = list(zip(pts, yaws))
    else:  # random unknown course
        n = n or int(rng.integers(5, 8))
        for _ in range(50):
            pos, head = np.array([0.0, 0.0]), 0.0
            pts, yaws = [], []
            for i in range(n):
                head += rng.uniform(-25, 25) if i == 0 else rng.uniform(-70, 70)
                pos = pos + rng.uniform(270, 420) * np.array([math.cos(math.radians(head)), math.sin(math.radians(head))])
                pts.append((pos[0], pos[1], rng.uniform(30, 110)))
                yaws.append(head + rng.uniform(-20, 20))
            far = all(np.linalg.norm(np.array(pts[i][:2]) - np.array(pts[j][:2])) > 220
                      for i in range(n) for j in range(i))
            clear_start = all(np.linalg.norm(np.array(p[:2])) > 150 for p in pts)
            if far and clear_start:
                break
        placed = list(zip(pts, yaws))
    objs = []
    for i, ((x, y, z), yaw) in enumerate(placed):
        objs.append(SimObject(f"gate{i + 1}", "gate", (x, y, z), (10, 80, 80), rand_gate_color(rng),
                              kind="gate", yaw=float(yaw)))
    return objs


def scene_distractors(rng, course):
    """Things that look a bit like gates: tall door frames, coloured boxes, a big poster frame."""
    objs = []
    for k in range(3):
        ang = rng.uniform(0, 2 * math.pi)
        d = rng.uniform(500, 900)
        objs.append(SimObject(f"box{k}", "box", (d * math.cos(ang), d * math.sin(ang), 0),
                              (rng.uniform(40, 90), rng.uniform(40, 90), rng.uniform(60, 160)), rand_gate_color(rng)))
    door = SimObject("door", "frame", (rng.uniform(400, 800), rng.choice([-1, 1]) * rng.uniform(350, 600), 0),
                     (10, 90, 210), rand_gate_color(rng), kind="gate", yaw=float(rng.uniform(0, 360)),
                     opening=80, bar=12)
    door.opening_h = 190
    objs.append(door)
    return objs


# ============================================================ HORUS SKYWORKS branding (simulator only)
_BRAND_TEX = {}


def _brand_tex(kind):
    """Textures made from the company's own logo file (assets/horus_logo.png) - never a drawn imitation.
    None if the logo file isn't there."""
    if kind in _BRAND_TEX:
        return _BRAND_TEX[kind]
    from . import brand
    # NO coloured border on boards / tags: a bright rectangle round a darker inside is exactly what a gate looks like to
    # the any-colour gate finder (a gold-bordered board cost 14 gates in an apex race). The start pad (on the floor,
    # never in a gate's way) keeps its gold edge.
    W, H, lw, border = {"billboard": (640, 372, 600, 0), "tag": (160, 96, 156, 0), "pad": (300, 300, 270, 8),
                        "strip": (480, 80, 300, 0)}[kind]
    lg = brand.logo(lw)
    tex = None
    if lg is not None and lg.shape[0] > H - 4:                 # gate strip: fit the logo to the bar's height
        k = (H - 4) / lg.shape[0]
        lg = cv2.resize(lg, (max(1, int(lg.shape[1] * k)), H - 4), interpolation=cv2.INTER_AREA)
    if lg is not None:
        tex = np.full((H, W, 3), brand.NAVY, np.uint8)
        if border:
            cv2.rectangle(tex, (border // 2, border // 2), (W - 1 - border // 2, H - 1 - border // 2), brand.GOLD,
                          border)
        h, w = lg.shape[:2]
        y0, x0 = (H - h) // 2, (W - w) // 2
        tex[y0:y0 + h, x0:x0 + w] = lg
    _BRAND_TEX[kind] = tex
    return tex


def _quad(center, n, w, h):
    """TL TR BR BL corners of a w x h upright panel at `center`, facing direction n (seen from the n side)."""
    n = np.asarray(n, float)
    look = -n                                                  # the viewer looks against the panel's facing
    right = np.array([-look[1], look[0], 0.0])                 # same 'right' as the camera (x fwd, y right)
    right /= max(np.linalg.norm(right), 1e-9)
    up = np.array([0.0, 0.0, 1.0])
    c = np.asarray(center, float)
    return np.array([c - right * w / 2 + up * h / 2, c + right * w / 2 + up * h / 2,
                     c + right * w / 2 - up * h / 2, c - right * w / 2 - up * h / 2])


def add_branding(world, billboards=True, gate_tags=None, pad=True):
    """HORUS SKYWORKS in the simulator: logo billboards round the course (on the room walls if there are any, else
    free-standing on legs, solid like real boards), logo tags on the gates' ropes / poles above the top corners
    (off the frame, so the gate's outline - what the vision fits - is unchanged), and a logo start pad.
    Display only for the detector of people / objects (billboards are never lock-on targets)."""
    if world.__dict__.get("_branded"):
        return world
    world._branded = True
    gate_tags = config.SIM_GATE_LOGOS if gate_tags is None else gate_tags
    bb, tag, padt = _brand_tex("billboard"), _brand_tex("tag"), _brand_tex("pad")
    if bb is None:                                             # no logo file: nothing (never an imitation)
        return world
    world.objects = list(world.objects)                        # never grow the caller's own object list
    walls = [o for o in world.objects if o.cls == "wall"]
    others = [o for o in world.objects if o.cls not in ("wall", "billboard")]
    xs = [float(o.pos[0]) for o in others] + [0.0]
    ys = [float(o.pos[1]) for o in others] + [0.0]
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    BW, BH, BZ = 300.0, 174.0, 110.0                           # board 3.0 x 1.74 m, bottom edge 1.1 m up
    # All of this is a DISPLAY layer: the drone's vision gets frames without it (SIM_BRANDING_VISION = False). Tested:
    # up close the logo's lettering ("O", "R" have holes) and the falcon's round shapes read as gates / rings, so in
    # the vision's frames they would cost gates - in the operator's views they cost nothing.
    if billboards and config.SIM_BILLBOARDS and walls:
        for wobj in walls:                                     # flat on each arena wall's inner face
            wx, wy = float(wobj.pos[0]), float(wobj.pos[1])
            d, wdt, hh = wobj.size
            n = np.array([cx - wx, 0.0, 0.0]) if d < wdt else np.array([0.0, cy - wy, 0.0])
            n /= max(np.linalg.norm(n), 1e-9)
            top = min(BZ + BH, hh - 5)
            h = min(BH, top - 60)
            c = np.array([wx, wy, top - h / 2]) + n * (min(d, wdt) / 2 + 0.8)
            world.decals.append({"quad": _quad(c, n, h / BH * BW, h), "n": n, "tex": bb})
    elif billboards and config.SIM_BILLBOARDS and not getattr(world, "no_billboards", False) \
            and not (config.SIM_LOOK and config.SIM_HALL_BANNERS):          # (the hall's wall banners do this job)
        # free-standing boards 3.5 m outside the course (not on ladder courses: seen through the stack)
        m = 350.0
        spots = [((max(xs) + m, cy), (-1.0, 0.0)), ((min(xs) - m, cy), (1.0, 0.0)),
                 ((cx, max(ys) + m), (0.0, -1.0)), ((cx, min(ys) - m), (0.0, 1.0))]
        for k, ((x, y), (nx, ny)) in enumerate(spots):
            n = np.array([nx, ny, 0.0])
            along_x = ny != 0                                  # board spans x when it faces +-y
            d, w = (BW, 6.0) if along_x else (6.0, BW)
            # scenery only (no collision / depth / detection): never in the way of a course - even a virtual one
            world.brand_boxes.append((box_corners((x, y, BZ), d, w, BH, 0), (60, 40, 20)))
            for s in (-1, 1):                                  # two legs
                lx, ly = (x + s * BW * 0.4, y) if along_x else (x, y + s * BW * 0.4)
                world.brand_boxes.append((box_corners((lx, ly, 0), 8.0, 8.0, BZ, 0), (80, 80, 80)))
            world.decals.append({"quad": _quad(np.array([x, y, BZ + BH / 2]) + n * 3.8, n, BW * 0.98, BH * 0.98),
                                 "n": n, "tex": bb})
    if gate_tags:
        # logo DECALS painted on each gate's own top bar, front and back (no tags on poles sticking out of the gate:
        # on stacked ladders they poked out at every level). Rings keep a small tag above the ring.
        strip = _brand_tex("strip")
        for g in [o for o in world.objects if o.kind == "gate"]:
            fwd, right = _yaw_vecs(g.yaw)
            up = np.array([0.0, 0.0, 1.0])
            p = np.array(g.pos, float)
            if getattr(g, "shape", "square") == "ring":
                th = 15.6
                sp = p + up * (g.bar + g.opening + g.bar + 25 + th / 2)
                for sgn in (1, -1):
                    n = fwd * sgn
                    world.decals.append({"quad": _quad(sp + n * 0.8, n, 26.0, th), "n": n, "tex": tag})
                continue
            if strip is None:
                continue
            oh = getattr(g, "opening_h", None) or g.opening
            sp = p + up * (g.bar + oh + g.bar / 2)                 # middle of the top bar
            h = 0.8 * g.bar
            w = min(g.opening + 2 * g.bar - 4, h * 6.0)
            for sgn in (1, -1):
                n = fwd * sgn
                world.decals.append({"quad": _quad(sp + n * (g.bar / 2 + 0.6), n, w, h), "n": n, "tex": strip})
    if pad and padt is not None:                               # logo start pad round the take-off point
        s = 45.0
        world.floor_decals.append({"quad": np.array([[s, -s, 0.4], [s, s, 0.4], [-s, s, 0.4], [-s, -s, 0.4]]),
                                   "tex": padt})
    if pad and config.SIM_FLOOR_LOGO and math.hypot(cx, cy) > 260:   # big logo painted on the floor mid-course
        L, Wd = 186.0, 320.0                                   # 3.2 m wide, reads from the start (top toward +x)
        world.floor_decals.append({"quad": np.array([[cx + L / 2, cy - Wd / 2, 0.3], [cx + L / 2, cy + Wd / 2, 0.3],
                                                     [cx - L / 2, cy + Wd / 2, 0.3], [cx - L / 2, cy - Wd / 2, 0.3]]),
                                   "tex": bb})
    return world




def scene_gates(rng, n=3):
    objs = []
    x, y = 0.0, 0.0
    for i in range(n):
        x += rng.uniform(260, 340)
        y += rng.uniform(-60, 60)
        z = rng.uniform(40, 90)
        objs.append(SimObject(f"gate{i + 1}", "gate", (x, y, z), (10, 80, 80), (0, 120, 255),
                              kind="gate", yaw=float(rng.uniform(-10, 10))))
    return objs


def scene_race_demo(rng, n=None):
    """Race demo world: a loop of solid ORANGE square gates (AI Grand Prix look) HANGING from the ceiling at
    different heights (opening centres 0.8-1.9 m), starting just in front of gate 1. Lap 1 learns the course,
    lap 2 is faster."""
    gates = scene_race(rng, "loop", n or config.RACE_DEMO_GATES)
    for g in gates:
        g.hanging = True
        g.color = config.AR_GATE_COLOR              # solid orange frames
        # frame = the gate profile the vision assumes (outer size): a thicker frame makes every pose ~20 % short
        g.bar = (config.GATE_OUTER_CM - g.opening) / 2 if config.GATE_OUTER_CM else g.opening * 0.25
        centre = float(rng.uniform(80, 190))
        g.pos = (g.pos[0], g.pos[1], centre - g.bar - g.opening / 2)
    return gates


def scene_playground(rng):
    """Mixed scene for interactive --sim flying: people, objects, gates."""
    objs = scene_follow(rng, "circle", distractor=True) + scene_crowd(rng)
    lock, _ = scene_lockon(rng)
    for o in lock:
        o.pos = (o.pos[0], o.pos[1] - 400, o.pos[2])
    gates = scene_race(rng, "random", 5)              # unknown course, random colours
    for i, g in enumerate(gates):
        g.pos = (g.pos[0], g.pos[1] + 450, g.pos[2])
        if i % 2 == 0:                                # AI-GP style: wide banner frame around the opening
            g.bar = g.opening * 0.45
    return objs + lock + gates
