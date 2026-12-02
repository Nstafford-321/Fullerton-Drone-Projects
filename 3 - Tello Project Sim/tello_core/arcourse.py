"""Virtual (AR) race course for REAL flight: gates that exist only on screen.

Press VIRTUAL COURSE (race tab) or K: a loop of gates is placed in the air around where the drone is now
(odometry frame, the drone's current heading = 'forward'), drawn onto the live camera picture with the same
pinhole model as the simulator, and you fly it MANUALLY. Each gate counts when the drone crosses its plane
inside the opening (PASS) - crossing the plane outside it is a MISS. Lap timer, best lap, next-gate arrow.

ROOM (11-04): with AR_ROOM_CM set (the classroom tape-measured once, station ROOM button) the course is placed
in the ROOM, not 'around you': the take-off spot is the start line (AR_START_BACK_CM in front of the back wall,
facing down the room), every layout is scaled + centred so each gate frame and its fly-through runway stays
AR_WALL_MARGIN_CM inside the walls, and the random course is generated inside the room. The gates are fixed in
the take-off frame - nothing may move that frame during a virtual race (no loop-closure / map nudges: the racer
gets the virtual course as a known, fixed map). Only the mission pads (real landmarks on the floor) may correct
odometry, which keeps the course where it is in the room.
"""

import math
import time

import cv2
import numpy as np

from . import config

LAYOUTS = {
    # (forward cm, right cm, centre height cm, heading of the gate's fly-through axis in deg, rel. to start)
    "oval": [(250, 0, 110, 0), (450, 150, 140, 90), (250, 300, 100, 180), (0, 150, 130, 270)],
}
# (11-04 clean-up: three courses the real Tello can fly - the tight slalom (1.8 m apart) was missed 3/4 with the
# Tello's 0.5 s stick lag; ladder, split-S, big oval and grand prix 12 went with it)


def _ellipse(n, a, b, heights=(90, 130, 170, 110, 150), phase=0.6):
    """n gates on an ellipse that starts at the drone and heads forward, turning right; heights vary."""
    out = []
    for i in range(n):
        th = 2 * math.pi * (i + phase) / n
        f, r = a * math.sin(th), b - b * math.cos(th)
        axis = math.degrees(math.atan2(b * math.sin(th), a * math.cos(th)))
        out.append((f, r, heights[i % len(heights)], axis))
    return out


def _random_course(n=10, rng=None):
    """Unknown-style course: legs of 3-4 m turning up to +-50 deg, heights 70-170 cm, gates >= 2.2 m apart."""
    rng = rng or np.random.default_rng()
    for _ in range(60):
        p, head, out = np.zeros(2), 0.0, []
        for i in range(n):
            head += rng.uniform(-15, 15) if i == 0 else rng.uniform(-50, 50)
            p = p + rng.uniform(300, 400) * np.array([math.cos(math.radians(head)), math.sin(math.radians(head))])
            out.append((float(p[0]), float(p[1]), float(rng.uniform(70, 170)), head))
        if all(math.hypot(out[i][0] - out[j][0], out[i][1] - out[j][1]) > 220 for i in range(n) for j in range(i)):
            return out
    return out


LAYOUTS["big oval"] = _ellipse(8, 450, 260)   # in a room: an ellipse sized to the room, 4-8 gates (room_oval)


def room_oval(rect, outer, k=1.0):
    """The big oval sized to the room: the largest ellipse whose gates + runways fit inside the walls, with as many
    gates (4-8) as keep about AR_LOOP_GAP_CM between them. k = room tightness (room_k)."""
    x0, x1, y0, y1 = rect
    m = _margin(k)
    e = max(config.AR_RUNWAY_CM * k, outer / 2, config.AR_TURN_ROOM_CM * k * k)
    a = max(60.0, (x1 - x0 - 2 * m - 2 * e) / 2)
    b = max(60.0, (y1 - y0 - 2 * m - 2 * e) / 2)       # (the ellipse spans 2a ahead, 2b across)
    perim = math.pi * (3 * (a + b) - math.sqrt((3 * a + b) * (a + 3 * b)))
    n = int(max(4, min(8, perim // config.AR_LOOP_GAP_CM)))
    return _ellipse(n, a, b, phase=0.0 if n == 4 else 0.5)    # (4 gates: a diamond - the widest spacing)
LAYOUTS["random"] = None             # generated fresh every build / restart (inside the room when one is set)
# point-to-point layouts (a run ends at the LAST gate - there is no way back round to gate 1); the rest are loops
OPEN_LAYOUTS = {"random"}


def is_open(layout):
    return layout in OPEN_LAYOUTS


def room_rect():
    """The room's floor in the TAKE-OFF frame (x forward = down the room, y right; origin = take-off spot):
    (x_min, x_max, y_min, y_max) cm - or None when no room is set (the old free 'around you' placement)."""
    room = config.AR_ROOM_CM
    if not room:
        return None
    length, width = float(room[0]), float(room[1])
    back = float(config.AR_START_BACK_CM)
    side = width / 2 if config.AR_START_SIDE_CM is None else float(config.AR_START_SIDE_CM)
    return (-back, length - back, -side, width - side)


def room_pads():
    """Where the 4 mission pads go on the floor (take-off frame): right under the 4 gates of the room oval -> {pad id:
    (x, y)} cm, or {} (no room / pads off). The same spots whatever course is flown, so they are laid once."""
    rect = room_rect()
    if rect is None or not config.AR_PADS:
        return {}
    k = room_k(rect)
    if k is None:
        return {}
    big = _big_oval(rect, room_opening(rect) * 1.45, k)
    if not big:
        return {}
    return {j + 1: (round(big[i][0]), round(big[i][1])) for j, i in enumerate(_pad_idx(len(big)))}


def _pad_idx(n):
    """Which of the big oval's n gates sit over the 4 pads (spread round the loop)."""
    return sorted({int(round(k * n / 4)) % n for k in range(4)})


def _big_oval(rect, outer, k=1.0):
    """The big oval fitted in the room (or None)."""
    spec, _ = fit_layout(room_oval(rect, outer, k), rect, outer, k)
    return spec


def _margin(k):
    return max(config.AR_MIN_WALL_MARGIN_CM, config.AR_WALL_MARGIN_CM * k)


def room_opening(rect):
    """Virtual gate opening for this room: smaller gates in a small room (a classroom corner / a bedroom)."""
    small = min(rect[1] - rect[0], rect[3] - rect[2]) < config.AR_SMALL_ROOM_CM
    return float(config.AR_SMALL_GATE_CM if small else config.AR_GATE_OPENING_CM)


_K = {}


def room_k(rect):
    """Room TIGHTNESS: 1.0 = the full wall margin / runway / hairpin room round every gate; a smaller room gets them
    shrunk step by step (down to 0.35) until the 4-gate oval fits - so even a ~3 x 3 m room gets a course (flown slowly,
    see ARCourse.level_cap). None = not even then."""
    key = (tuple(rect), config.AR_GATE_OPENING_CM, config.AR_SMALL_GATE_CM, config.AR_WALL_MARGIN_CM,
           config.AR_TURN_ROOM_CM, config.AR_RUNWAY_CM, config.AR_MIN_SCALE)
    if key not in _K:
        outer = room_opening(rect) * 1.45
        best, best_gap = None, -1.0
        for k in (1.0, 0.85, 0.7, 0.55, 0.45, 0.35):
            big = _big_oval(rect, outer, k)
            if not big:
                continue
            gap = min(math.hypot(p[0] - q[0], p[1] - q[1]) for p, q in zip(big, big[1:] + big[:1]))
            if gap > best_gap * 1.1:                       # the widest gate spacing (bigger margins on a near-tie)
                best, best_gap = k, gap
        _K[key] = best
    return _K[key]


def _tangents(pts, closed):
    """Fly-through axis at each point: the direction from the previous point to the next one."""
    n, out = len(pts), []
    for i in range(n):
        a = pts[(i - 1) % n] if (closed or i > 0) else (0.0, 0.0)
        b = pts[(i + 1) % n] if (closed or i < n - 1) else (2 * pts[i][0] - a[0], 2 * pts[i][1] - a[1])
        out.append(math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])))
    return out


def random_pad_course(rect, pads, outer, rng=None, k=1.0):
    """Random point-to-point course that flies over EVERY mission pad (so drift is fixed all the way round): the pads
    in a random order with sensible turns, a random extra gate between two pads that are far apart."""
    import itertools
    rng = rng or np.random.default_rng()
    x0, x1, y0, y1 = rect
    e = _margin(k) + max(outer / 2, config.AR_RUNWAY_CM * k, config.AR_TURN_ROOM_CM * k)
    spots = list(pads.items())
    orders, worst = [], []
    for perm in itertools.permutations(spots):
        pts = [(0.0, 0.0)] + [p for _, p in perm]
        mx = 0.0
        for i in range(1, len(pts) - 1):
            h1 = math.atan2(pts[i][1] - pts[i - 1][1], pts[i][0] - pts[i - 1][0])
            h2 = math.atan2(pts[i + 1][1] - pts[i][1], pts[i + 1][0] - pts[i][0])
            mx = max(mx, abs((math.degrees(h2 - h1) + 180) % 360 - 180))
        worst.append((mx, perm))
        if mx <= config.AR_RANDOM_MAX_TURN_DEG:            # (11-13 sim: a 144 deg near-U-turn at a gate = a miss)
            orders.append(perm)
    perm = orders[int(rng.integers(len(orders)))] if orders else min(worst, key=lambda w: w[0])[1]
    pts, kinds = [], []
    for i, (_mid, p) in enumerate(perm):
        if i > 0:
            q = pts[-1]
            d = math.hypot(p[0] - q[0], p[1] - q[1])
            if d > 1.5 * config.AR_RANDOM_LEG_CM[0]:      # far apart: a random gate off to one side between them
                mx, my = (p[0] + q[0]) / 2, (p[1] + q[1]) / 2
                nx, ny = -(p[1] - q[1]) / d, (p[0] - q[0]) / d
                off = rng.uniform(60, 140) * rng.choice((-1, 1))
                cx = min(x1 - e, max(x0 + e, mx + off * nx))
                cy = min(y1 - e, max(y0 + e, my + off * ny))
                pts.append((cx, cy))
                kinds.append("extra")
        pts.append((float(p[0]), float(p[1])))
        kinds.append("pad")
    axes = _tangents([(0.0, 0.0)] + pts, closed=False)[1:]
    zlo, zhi = config.AR_GATE_Z_CM
    return [(x, y, float(config.AR_PAD_GATE_Z_CM) if k == "pad" else float(rng.uniform(zlo, zhi)), a)
            for (x, y), k, a in zip(pts, kinds, axes)]


def pad_text(pads):
    """'m1: 3.6 m ahead, 1.2 m left' lines for the setup card / log."""
    out = []
    for mid, (x, y) in sorted(pads.items()):
        side = "" if abs(y) < 5 else f", {abs(y) / 100:.1f} m {'right' if y > 0 else 'left'}"
        out.append(f"m{mid}: {x / 100:.1f} m {'ahead' if x >= 0 else 'behind'}{side}")
    return out


def _reach(axis_deg, outer, k=1.0):
    """How far a gate's footprint reaches from its centre along x and y: the frame across the axis (outer / 2) and
    the fly-through runway along it (the drone needs room to line up before the gate and to get out after it)."""
    a = math.radians(axis_deg)
    run = config.AR_RUNWAY_CM * k
    turn = config.AR_TURN_ROOM_CM * k * k                  # the racer swings out this far lining up for a hairpin
                                                           # (a small room is flown slowly: far less swing)
    return (max(turn, abs(math.sin(a)) * outer / 2 + abs(math.cos(a)) * run),
            max(turn, abs(math.cos(a)) * outer / 2 + abs(math.sin(a)) * run))


def fit_layout(spec, rect, outer, k=1.0):
    """Scale (<= 1, >= AR_MIN_SCALE) and shift a layout [(x, y, z, axis)] so every gate footprint is inside the room
    minus the wall margin. -> (fitted spec, scale), or (None, needed scale) when the room is too small for it.
    k < 1: a small room - smaller margins and a smaller minimum scale (flown slowly)."""
    x0, x1, y0, y1 = rect
    m = _margin(k)
    X = np.array([s[0] for s in spec], float)
    Y = np.array([s[1] for s in spec], float)
    E = np.array([_reach(s[3], outer, k) for s in spec], float)

    def span(s):
        return (float((s * X + E[:, 0]).max() - (s * X - E[:, 0]).min()),
                float((s * Y + E[:, 1]).max() - (s * Y - E[:, 1]).min()))
    room_x, room_y = x1 - x0 - 2 * m, y1 - y0 - 2 * m
    lo, hi = 0.0, 1.0
    if span(1.0)[0] <= room_x and span(1.0)[1] <= room_y:
        lo = 1.0
    else:
        for _ in range(30):                               # largest scale that fits (span grows with the scale)
            mid = (lo + hi) / 2
            sx, sy = span(mid)
            lo, hi = (mid, hi) if (sx <= room_x and sy <= room_y) else (lo, mid)
    s = lo
    sx, sy = span(s)
    min_s = config.AR_MIN_SCALE if k >= 1.0 else config.AR_SMALL_MIN_SCALE
    if s < min_s or sx > room_x + 1e-6 or sy > room_y + 1e-6:
        return None, s
    # centre the footprint in the room
    fx0, fy0 = float((s * X - E[:, 0]).min()), float((s * Y - E[:, 1]).min())
    tx = x0 + m + (room_x - sx) / 2 - fx0
    ty = y0 + m + (room_y - sy) / 2 - fy0
    return [(s * x + tx, s * y + ty, z, ax) for (x, y, z, ax) in spec], s


def random_in_room(rect, outer, n=None, rng=None, k=1.0):
    """A fresh point-to-point course generated INSIDE the room: legs of AR_RANDOM_LEG_CM, turns up to AR_RANDOM_TURN_DEG
    (steered back to the middle near a wall), gates >= AR_RANDOM_GAP_CM apart. The first gate is ahead of the
    take-off spot. As many gates as fit, up to n (>= 4) - None if the room is too small."""
    rng = rng or np.random.default_rng()
    n = n or config.AR_RANDOM_GATES
    x0, x1, y0, y1 = rect
    e = _margin(k) + max(outer / 2, config.AR_RUNWAY_CM * k, config.AR_TURN_ROOM_CM * k)
    lo, hi = np.array([x0 + e, y0 + e]), np.array([x1 - e, y1 - e])
    if (hi - lo).min() < 120:
        return None
    mid = (lo + hi) / 2
    leg_lo, leg_hi = config.AR_RANDOM_LEG_CM
    gap = config.AR_RANDOM_GAP_CM
    best = []
    for _ in range(300):
        p, head, out = np.zeros(2), 0.0, []
        for i in range(n):
            placed = False
            for _try in range(30):
                if i == 0:
                    turn = rng.uniform(-20, 20)
                else:
                    tmax = config.AR_RANDOM_TURN_DEG
                    turn = rng.uniform(-tmax, tmax)
                    to_mid = math.degrees(math.atan2(mid[1] - p[1], mid[0] - p[0]))
                    if _try >= 15:                        # stuck near a wall: turn toward the middle of the room
                        turn = 0.4 * turn + 0.6 * max(-tmax, min(tmax, (to_mid - head + 180) % 360 - 180))
                h2 = head + turn
                q = p + rng.uniform(leg_lo, leg_hi) * np.array([math.cos(math.radians(h2)),
                                                                math.sin(math.radians(h2))])
                if not (lo <= q).all() or not (q <= hi).all():
                    continue
                if any(math.hypot(q[0] - o[0], q[1] - o[1]) < gap for o in out):
                    continue
                out.append((float(q[0]), float(q[1]), float(rng.uniform(*config.AR_GATE_Z_CM)), h2))
                p, head, placed = q, h2, True
                break
            if not placed:
                break
        if len(out) > len(best):
            best = out
        if len(best) >= n:
            break
    return best if len(best) >= 4 else None


class ARGate:
    def __init__(self, gid, pos, axis_deg, opening):
        self.gid = gid
        self.pos = np.asarray(pos, float)                   # world (odometry) centre, cm
        self.axis = math.radians(axis_deg)                  # fly-through direction
        self.opening = opening

    def frame_pts(self, size):
        """Square outline (4 corners) of half-size `size`, perpendicular to the axis."""
        a = self.axis
        r = np.array([-math.sin(a), math.cos(a), 0.0])        # gate's own 'right'
        u = np.array([0.0, 0.0, 1.0])
        h = size / 2
        return [self.pos + s1 * h * r + s2 * h * u for s1, s2 in ((-1, 1), (1, 1), (1, -1), (-1, -1))]

    def shape_pts(self, size, style):
        """Outline in the gate plane: square = 4 corners, hoop = 28-point circle of diameter `size`."""
        if style != "hoop":
            return self.frame_pts(size)
        a = self.axis
        r = np.array([-math.sin(a), math.cos(a), 0.0])
        u = np.array([0.0, 0.0, 1.0])
        return [self.pos + (size / 2) * (math.cos(t) * r + math.sin(t) * u)
                for t in np.linspace(0, 2 * math.pi, 28, endpoint=False)]

    def side(self, p):
        """Signed distance of point p from the gate plane along the fly-through axis (cm)."""
        return (p[0] - self.pos[0]) * math.cos(self.axis) + (p[1] - self.pos[1]) * math.sin(self.axis)

    def offset(self, p):
        """(lateral, vertical) offset of p from the gate centre in the gate plane (cm)."""
        lat = -(p[0] - self.pos[0]) * math.sin(self.axis) + (p[1] - self.pos[1]) * math.cos(self.axis)
        return lat, p[2] - self.pos[2]


class ARCourse:
    def __init__(self, log=print, layout="oval", opening=None, scale=1.0):
        self.log = log
        self.layout = layout
        self.opening = opening
        self.scale = scale
        self.gates = []
        self.active = False
        self.room = None               # room floor (x0, x1, y0, y1) in the take-off frame, when AR_ROOM_CM is set
        self.fit_scale = 1.0
        self.start_pose = None        # (x, y, z, heading) where the course was built = the start line
        self.target_laps = config.AR_LAPS
        from .celebrate import Celebrate
        self.fx = Celebrate()          # confetti / fireworks
        self._fx_q = []                # effects requested by update(), drawn by draw()
        self.reset_run()

    def reset_run(self):
        self.next = 0
        self.lap = 0
        self.lap_t0 = None
        self.laps = []
        self.passes = 0
        self.misses = 0
        self.finished = False
        self.flash = None              # (text, colour, until)
        self._prev_side = None

    def build(self, odom, height):
        """Place the layout: in the ROOM (take-off frame, fitted inside the walls) when a room is set, else relative
        to the drone's current position and heading. -> True when a course was built."""
        # same opening the gate detector / racer assumes (--gate-size / --gate-profile), so the autonomous racer
        # measures the virtual gates at the right distance
        from .detection import gate_opening
        op = self.opening or config.AR_GATE_OPENING_CM or gate_opening()[0]
        self.room = room_rect()
        if self.room is not None and not self.opening:
            op = room_opening(self.room)                  # small room: smaller virtual gates
        outer = op * 1.45
        self.gates = []
        self.level_cap = 5
        if self.room is not None:
            self.k = room_k(self.room)
            spec = self._room_spec(outer) if self.k is not None else None
            if spec is None:
                self.active = False
                self.log(f"[AR] the room ({config.AR_ROOM_CM[0] / 100:.1f} x {config.AR_ROOM_CM[1] / 100:.1f} m) is "
                         f"too small for a virtual course - set the real room size (ROOM)")
                return False
            for i, (x, y, z, ax) in enumerate(spec):
                self.gates.append(ARGate(i + 1, (x, y, z), ax, op))
            g1 = self.gates[0]
            back = g1.pos[:2] - 150.0 * np.array([math.cos(g1.axis), math.sin(g1.axis)])
            self.start_pose = (float(back[0]), float(back[1]), float(g1.pos[2]), math.degrees(g1.axis))
            # gates close together -> fly them slower (a small room: the Tello's stick lag needs the room)
            gaps = [float(np.linalg.norm(a.pos[:2] - b.pos[:2])) for a, b in zip(self.gates, self.gates[1:])]
            gmin = min(gaps) if gaps else 999.0
            self.level_cap = 2 if gmin < 110 else 3 if gmin < 150 else 4 if gmin < 260 else 5
            where = (f"in the {config.AR_ROOM_CM[0] / 100:.1f} x {config.AR_ROOM_CM[1] / 100:.1f} m room"
                     + (f" (scaled to {self.fit_scale:.0%})" if self.fit_scale < 0.999 else "")
                     + (f", gates {op:.0f} cm, {gmin / 100:.1f} m apart - speed level {self.level_cap} max"
                        if self.level_cap < 5 else ""))
        else:
            h = math.radians(odom.heading)
            fwd = np.array([math.cos(h), math.sin(h)])
            right = np.array([-math.sin(h), math.cos(h)])
            base = np.array([odom.x, odom.y])
            self.start_pose = (float(odom.x), float(odom.y), float(height), float(odom.heading))
            spec = LAYOUTS[self.layout] if LAYOUTS[self.layout] is not None else _random_course(10)
            for i, (f, r, z, ax) in enumerate(spec):
                xy = base + self.scale * (f * fwd + r * right)
                self.gates.append(ARGate(i + 1, (xy[0], xy[1], z), odom.heading + ax, op))
            where = "around you"
        self.active = True
        self.reset_run()
        self.log(f"[AR] virtual course '{self.layout}' built: {len(self.gates)} gates {where} - fly through "
                 f"gate 1 to start the lap timer (K = off)")
        if self.room is not None and min(config.AR_ROOM_CM) < config.AR_RACE_MIN_ROOM_CM:
            self.log(f"[AR] WARNING: a room under {config.AR_RACE_MIN_ROOM_CM / 100:.0f} x "
                     f"{config.AR_RACE_MIN_ROOM_CM / 100:.0f} m is too tight to RACE the Tello reliably (simulator: it "
                     f"drifts past the walls) - fly it MANUAL / SLOW, or find 4 x 4 m of clear floor")
        pads = room_pads() if self.room is not None else {}
        if pads and not getattr(self, "_pads_told", False):
            self._pads_told = True
            self.log("[AR] mission pads on the floor (from the take-off spot, facing down the room): "
                     + "; ".join(pad_text(pads)))
        return True

    def _room_spec(self, outer):
        """The layout fitted into the room (take-off frame) with the gate heights kept in AR_GATE_Z_CM. A layout too
        big even at AR_MIN_SCALE falls back to the 4-gate oval; None if not even that fits."""
        zlo, zhi = config.AR_GATE_Z_CM
        self.fit_scale = 1.0
        k = self.k
        pads = room_pads()
        if pads:                                          # MISSION PADS: every course flies over all 4 pads
            big = _big_oval(self.room, outer, k)
            idx = _pad_idx(len(big))
            pz = float(config.AR_PAD_GATE_Z_CM)
            if self.layout == "random":
                return random_pad_course(self.room, pads, outer, k=k)
            if self.layout == "oval":                     # the 4 pad gates, flown round the loop
                pts = [(big[i][0], big[i][1]) for i in idx]
                return [(x, y, pz, a) for (x, y), a in zip(pts, _tangents(pts, closed=True))]
            return [(x, y, pz if i in idx else min(zhi, max(zlo, z)), a)   # big oval: pads under 4 of its gates
                    for i, (x, y, z, a) in enumerate(big)]
        if LAYOUTS.get(self.layout, ()) is None:          # random: generated inside the room
            spec = random_in_room(self.room, outer, k=k)
            if spec is not None:
                return spec
            self.log("[AR] no random course fits this room - flying the oval")
            self.layout = "oval"
        for name in dict.fromkeys([self.layout, "oval"]):
            base = room_oval(self.room, outer, k) if name == "big oval" else LAYOUTS[name]
            spec, s = fit_layout(base, self.room, outer, k)
            if spec is not None:
                if name != self.layout:
                    self.log(f"[AR] '{self.layout}' doesn't fit this room (needs {s:.0%} scale) - flying the {name}")
                    self.layout = name
                self.fit_scale = s
                if name == "oval" and config.AR_PADS:     # each gate right above its mission pad, in the pad's view
                    return [(x, y, float(config.AR_PAD_GATE_Z_CM), ax) for (x, y, z, ax) in spec]
                return [(x, y, min(zhi, max(zlo, z)), ax) for (x, y, z, ax) in spec]
        return None

    def room_corners(self):
        """The room's 4 floor corners (take-off frame) for the map, or [] (no room set / course off)."""
        r = getattr(self, "room", None)
        if r is None or not self.active:
            return []
        x0, x1, y0, y1 = r
        return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]

    @property
    def is_open(self):
        return is_open(self.layout)

    def race_format(self):
        """(laps, max_gates) for the racer: loops -> target laps; point-to-point -> every gate once."""
        if self.is_open:
            return 0, len(self.gates)
        return (self.target_laps or config.GATE_LAPS), None

    def reach_cm(self):
        """Farthest gate from the take-off point (odometry origin) - the race geofence must include the course."""
        return max((float(np.hypot(g.pos[0], g.pos[1])) for g in self.gates), default=0.0)

    def stop(self):
        if self.active:
            self.log(f"[AR] virtual course off - laps {self._laps_txt()}")
        self.active = False

    def _laps_txt(self):
        return ", ".join(f"{t:.1f}s" for t in self.laps) or "-"

    # ------------------------------------------------ flying
    def update(self, odom, height, t=None):
        """Call every tick with the drone's position. Returns an event string or None."""
        if not self.active or not self.gates or self.finished:
            return None
        t = time.time() if t is None else t
        p = np.array([odom.x, odom.y, height])
        g = self.gates[self.next]
        s = g.side(p)
        prev = self._prev_side
        self._prev_side = s
        if prev is None or not (prev < 0 <= s):
            return None
        lat, vert = g.offset(p)
        m = config.AR_PASS_MARGIN_CM                           # odometry drift + coarse height reading
        if config.AR_GATE_STYLE == "hoop":
            inside = math.hypot(lat, vert) < g.opening / 2 + m
        else:
            inside = abs(lat) < g.opening / 2 + m and abs(vert) < g.opening / 2 + m
        if abs(lat) > 2.5 * g.opening:
            return None                                   # crossed the (infinite) plane far away: not this gate
        if not inside:
            self.misses += 1
            self.flash = (f"MISSED GATE {g.gid}", (0, 0, 255), t + 1.2)
            self.log(f"[AR] missed gate {g.gid} ({lat:+.0f}, {vert:+.0f} cm off)")
            ev = "miss"
        else:
            self.passes += 1
            self.log(f"[AR] gate {g.gid} ({lat:+.0f}, {vert:+.0f} cm off centre)")
            if config.FX_PER_GATE:                 # (finish / lap effects only by default: it covered the gates)
                self._fx_q.append(("confetti", f"GATE {g.gid}!"))
            ev = "pass"
        if self.is_open:
            # point-to-point: the clock starts at gate 1 and stops at the LAST gate (one run = one 'lap')
            if g.gid == 1:
                self.lap_t0 = t
            elif g.gid == len(self.gates) and self.lap_t0 is not None:
                lt = t - self.lap_t0
                self.laps.append(lt)
                self.finished = True
                self.log(f"[AR] RUN COMPLETE: {lt:.2f}s ({self.passes} gates, misses {self.misses})")
                self._fx_q.append(("fireworks", f"FINISH  {lt:.1f}s"))
                self.flash = None
                self.next = 0
                self._prev_side = None
                return "finish"
            self.next = (self.next + 1) % len(self.gates)
            self._prev_side = None
            return ev
        if g.gid == 1:
            if self.lap_t0 is not None:
                lt = t - self.lap_t0
                self.laps.append(lt)
                best = min(self.laps)
                self.log(f"[AR] lap {len(self.laps)}: {lt:.2f}s (best {best:.2f}s, misses {self.misses})")
                if self.target_laps and len(self.laps) >= self.target_laps:
                    self.finished = True
                    total = sum(self.laps)
                    self.log(f"[AR] RACE COMPLETE: {len(self.laps)} laps in {total:.1f}s (best {best:.2f}s, "
                             f"misses {self.misses})")
                    self._fx_q.append(("fireworks", f"RACE COMPLETE  {total:.1f}s"))
                    self.flash = None
                    self.next = 0
                    self._prev_side = None
                    return "finish"
                self._fx_q.append(("confetti", f"LAP {len(self.laps)}  {lt:.1f}s"))
            self.lap_t0 = t
        self.next = (self.next + 1) % len(self.gates)
        self._prev_side = None
        return ev

    # ------------------------------------------------ drawing
    def draw(self, img, odom, height, pitch=0.0, t=None):
        for kind, text in self._fx_q:
            (self.fx.fireworks if kind == "fireworks" else self.fx.confetti)(img.shape, text=text)
        self._fx_q = []
        if not self.active or not self.gates:
            self.fx.draw(img)
            return img
        t = time.time() if t is None else t
        H, W = img.shape[:2]
        fx = (W / 2) / math.tan(math.radians(config.HFOV_DEG / 2))
        fy = (H / 2) / math.tan(math.radians(config.VFOV_DEG / 2))
        hd = math.radians(odom.heading)
        fwd = np.array([math.cos(hd), math.sin(hd), 0.0])
        right = np.array([-math.sin(hd), math.cos(hd), 0.0])
        pos = np.array([odom.x, odom.y, height])
        shift = fy * math.tan(math.radians(pitch + config.CAM_TILT_ACTIVE_DEG))   # (+ the camera's own ~14 deg tilt)
        # ROLL: the camera is fixed to the body - banking (right side down = + roll, up to ~9 deg on the Tello) turns
        # the picture, and gates drawn level slid up to ~75 px at the picture's edges
        rl = math.radians(getattr(odom, "roll", 0.0) or 0.0) * config.AR_ROLL_SIGN if config.AR_USE_ROLL else 0.0
        cr, sr = math.cos(rl), math.sin(rl)

        def cam_of(P):
            rel = P - pos
            r, u = float(rel @ right), float(rel[2])
            return float(rel @ fwd), r * cr - u * sr, u * cr + r * sr

        def proj(P):
            f, r, u = cam_of(P)
            if f < 15:
                return None
            return (int(W / 2 + fx * r / f), int(H / 2 - fy * u / f + shift)), f

        near = 20.0

        def proj_poly(pts):
            """Polygon -> pixels, CLIPPED at the near plane (a gate the drone is flying through used to warp into a
            huge wrong shape or vanish as soon as one corner went behind the camera)."""
            cam = [cam_of(P) for P in pts]
            out = []
            for i, a in enumerate(cam):
                b = cam[(i + 1) % len(cam)]
                if a[0] >= near:
                    out.append(a)
                if (a[0] >= near) != (b[0] >= near):              # the edge crosses the near plane: cut it there
                    k = (near - a[0]) / (b[0] - a[0])
                    out.append(tuple(a[j] + k * (b[j] - a[j]) for j in range(3)))
            if len(out) < 3:
                return None
            uv = np.array([(W / 2 + fx * r / f, H / 2 - fy * u / f + shift) for f, r, u in out])
            return np.clip(uv, -4 * W, 5 * W).astype(np.int32)

        def blend(poly, col, alpha, hole=None):
            """Fill a polygon (minus an optional hole) with `col` at `alpha`, only inside its own box (fast)."""
            if poly is None or len(poly) < 3:
                return
            x1, y1 = max(0, int(poly[:, 0].min())), max(0, int(poly[:, 1].min()))
            x2, y2 = min(W, int(poly[:, 0].max()) + 1), min(H, int(poly[:, 1].max()) + 1)
            if x2 <= x1 or y2 <= y1:
                return
            mask = np.zeros((y2 - y1, x2 - x1), np.uint8)
            cv2.fillPoly(mask, [poly - (x1, y1)], 255)
            if hole is not None and len(hole) >= 3:
                cv2.fillPoly(mask, [hole - (x1, y1)], 0)
            roi = img[y1:y2, x1:x2]
            solid = np.empty_like(roi)
            solid[:] = tuple(int(c) for c in col)
            mixed = cv2.addWeighted(roi, 1.0 - alpha, solid, alpha, 0.0)     # SIMD, then a masked copy
            cv2.copyTo(mixed, mask, roi)

        style = config.AR_GATE_STYLE
        # ---- the RACING LINE on the floor (through the gates in order): the virtual world under the drone - and the
        # floor is what the eye uses to judge whether things stay put
        if config.AR_FLOOR_LINE and len(self.gates) > 1:
            path = [g.pos for g in self.gates] + ([self.gates[0].pos] if not self.is_open else [])
            for a, b in zip(path[:-1], path[1:]):
                L = float(np.linalg.norm(b[:2] - a[:2]))
                for s in np.arange(0.0, L, 35.0):
                    q = a[:2] + (b[:2] - a[:2]) * (s / max(L, 1e-6))
                    p = proj(np.array([q[0], q[1], 0.0]))
                    if p is not None and 0 <= p[0][0] < W and 0 <= p[0][1] < H and p[1] > 60:
                        r = max(1, min(7, int(fx * 4.0 / p[1])))
                        cv2.circle(img, p[0], r, (230, 200, 60), -1, cv2.LINE_AA)
        # far gates first so near ones are drawn on top. SOLID 3D gates: orange AI-GP square frames (or hoops) with
        # depth, standing on two posts with a shadow on the floor - anchored to the room, not floating in the picture
        order = sorted(self.gates, key=lambda g: -np.linalg.norm(g.pos - pos))
        for g in order:
            is_next = g.gid - 1 == self.next and not self.finished
            outer = g.opening * (1.45 if style != "hoop" else 1.3)
            d = float(np.linalg.norm(g.pos - pos))
            shade = max(0.5, min(1.0, 1.35 - d / 1000))          # far gates a little darker (aerial perspective)
            base = np.array(config.AR_GATE_COLOR, np.float32) * shade
            ax = np.array([math.cos(g.axis), math.sin(g.axis), 0.0])
            gr = np.array([-math.sin(g.axis), math.cos(g.axis), 0.0])
            half = outer / 2
            bottom = g.pos[2] - half
            # floor shadow: a soft dark band under the gate
            sh = [np.array([g.pos[0], g.pos[1], 0.0]) + s1 * (half + 10) * gr + s2 * 18 * ax
                  for s1, s2 in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            blend(proj_poly(sh), (0, 0, 0), 0.28)
            # two posts down to the floor (+ feet)
            if bottom > 5:
                for s1 in (-1, 1):
                    top = g.pos + s1 * (half - 6) * gr + np.array([0.0, 0.0, -half])
                    foot = np.array([top[0], top[1], 0.0])
                    a_, b_ = proj(top), proj(foot)
                    if a_ is not None and b_ is not None:
                        w_ = max(1, int(fx * 5.0 / max(a_[1], 1.0)))
                        cv2.line(img, a_[0], b_[0], tuple(int(c) for c in base * 0.55), w_, cv2.LINE_AA)
                        fa = proj_poly([foot + 14 * gr + 14 * ax, foot - 14 * gr + 14 * ax,
                                        foot - 14 * gr - 14 * ax, foot + 14 * gr - 14 * ax])
                        blend(fa, base * 0.4, 0.8)
            # 3D frame: back face (darker), then the front face (lit), the opening see-through
            depth = config.AR_GATE_DEPTH_CM / 2
            cam_side = 1.0 if float((pos - g.pos) @ ax) >= 0 else -1.0  # which side of the gate the camera is on
            front, back = g.pos + cam_side * depth * ax, g.pos - cam_side * depth * ax
            for centre, k, a_ in ((back, 0.55, 0.85), (front, 1.0, 0.9)):
                gg = ARGate(g.gid, centre, math.degrees(g.axis), g.opening)
                o = proj_poly(gg.shape_pts(outer, style))
                n = proj_poly(gg.shape_pts(g.opening, style))
                blend(o, base * k, a_, n)
                if k == 1.0 and o is not None:
                    edge = (0, 255, 255) if is_next else (40, 90, 160)
                    cv2.polylines(img, [o], True, edge, 4 if is_next else 1, cv2.LINE_AA)
                    if n is not None:
                        cv2.polylines(img, [n], True, edge, 3 if is_next else 1, cv2.LINE_AA)
                        if is_next:                               # the opening glows: fly HERE
                            blend(n, (0, 255, 255), 0.10)
            c = proj(g.pos + np.array([0.0, 0.0, half + 14]))
            if c is not None and abs(c[0][0]) < 20000:
                label = f"{g.gid}  {d / 100:.1f}m"
                sc = 0.75 if is_next else 0.55
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, sc, 2)
                org = (min(W - tw - 4, max(4, c[0][0] - tw // 2)), max(th + 160, c[0][1] - 6))   # (below the panel)
                cv2.putText(img, label, org, cv2.FONT_HERSHEY_SIMPLEX, sc, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(img, label, org, cv2.FONT_HERSHEY_SIMPLEX, sc,
                            (0, 255, 255) if is_next else (255, 210, 140), 2, cv2.LINE_AA)
        # arrow to the next gate when it is off-screen / behind
        g = self.gates[self.next]
        rel = g.pos - pos
        brg = math.degrees(math.atan2(rel @ right, rel @ fwd))
        if abs(brg) > config.HFOV_DEG / 2:
            x = W - 70 if brg > 0 else 70
            cv2.arrowedLine(img, (x - 40 if brg > 0 else x + 40, H // 2), (x, H // 2),
                            (0, 255, 255), 6, cv2.LINE_AA, tipLength=0.5)
            cv2.putText(img, f"GATE {g.gid}", (x - 60 if brg > 0 else x - 10, H // 2 + 35), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 255, 255), 2, cv2.LINE_AA)
        # lap panel
        cur = (t - self.lap_t0) if self.lap_t0 is not None else 0.0
        best = min(self.laps) if self.laps else None
        txt = (f"VIRTUAL COURSE  lap {len(self.laps) + (1 if self.lap_t0 else 0)}  {cur:5.1f}s"
               f"  best {best:.1f}s" if best else f"VIRTUAL COURSE  lap {len(self.laps) + (1 if self.lap_t0 else 0)}  {cur:5.1f}s")
        txt += f"  gates {self.passes}  miss {self.misses}"
        if self.target_laps:
            txt += f"  [{min(len(self.laps), self.target_laps)}/{self.target_laps} laps]"
        if self.finished:
            txt = f"FINISHED  {len(self.laps)} laps  {sum(self.laps):.1f}s  best {min(self.laps):.1f}s  - RESTART (Y)"
        (tw, _), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        x0 = W // 2 - tw // 2
        cv2.rectangle(img, (x0 - 8, 118), (x0 + tw + 8, 146), (0, 0, 0), -1)
        cv2.putText(img, txt, (x0, 139), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
        if self.flash and t < self.flash[2]:
            (tw, _), _ = cv2.getTextSize(self.flash[0], cv2.FONT_HERSHEY_SIMPLEX, 1.2, 3)
            cv2.putText(img, self.flash[0], (W // 2 - tw // 2, H // 3), cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                        self.flash[1], 3, cv2.LINE_AA)
        self.fx.draw(img)
        return img

    def detections(self, odom, height, pitch=0.0):
        """The virtual gates as if the gate detector had SEEN them (opening corners TL TR BR BL in detector
        pixels) - lets the autonomous racer (RACE GATES) fly the virtual course with its normal code."""
        from .types import Detection
        if not self.active:
            return []
        W, H = config.FRAME_W, config.FRAME_H
        fx = (W / 2) / math.tan(math.radians(config.HFOV_DEG / 2))
        fy = (H / 2) / math.tan(math.radians(config.VFOV_DEG / 2))
        hd = math.radians(odom.heading)
        fwd = np.array([math.cos(hd), math.sin(hd), 0.0])
        right = np.array([-math.sin(hd), math.cos(hd), 0.0])
        pos = np.array([odom.x, odom.y, height])
        shift = fy * math.tan(math.radians(pitch + config.CAM_TILT_ACTIVE_DEG))   # (+ the camera's own ~14 deg tilt)
        out = []
        from .detection import gate_opening
        rop = gate_opening()[0]                                # the size the racer's PnP assumes -> right range
        for g in self.gates:
            uv = []
            for P in g.frame_pts(rop):
                rel = P - pos
                f = rel @ fwd
                if f < 30 or f > config.AR_SEE_CM:
                    break
                uv.append((W / 2 + fx * (rel @ right) / f, H / 2 - fy * rel[2] / f + shift))
            if len(uv) != 4:
                continue
            uv = np.array(uv)
            if uv[:, 0].min() < 2 or uv[:, 1].min() < 2 or uv[:, 0].max() > W - 2 or uv[:, 1].max() > H - 2:
                continue                                   # a real detector can't see a clipped gate either
            # facing away / edge-on: the opening collapses
            if (uv[:, 0].max() - uv[:, 0].min()) < 0.2 * (uv[:, 1].max() - uv[:, 1].min()):
                continue
            x1, y1 = uv.min(axis=0)
            x2, y2 = uv.max(axis=0)
            out.append(Detection("gate", 1.0, (float(x1), float(y1), float(x2), float(y2)), track_id=g.gid,
                                 keypoints=uv))
        out.sort(key=lambda d: -(d.w * d.h))
        return out

    def map_points(self):
        """Gate centres for the minimap / ground station."""
        return [(g.gid, g.pos[0], g.pos[1], g.gid - 1 == self.next) for g in self.gates] if self.active else []
