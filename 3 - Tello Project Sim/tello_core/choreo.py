"""Autonomous CHOREOGRAPHY shows (SHOWS tab) - the celebration at the end of a race.

Two shows:
  1  VICTORY        ~20 s  360, a back flip (only with >= 50 % battery), 360 the other way, land - flown BY ITSELF
                           after a FINISHED race (RACE_VICTORY_SHOW)
  2  GRAND FINALE   ~97 s  rising helix, figure 8, star, square backwards, 4 flips, land

Paths are flown with PURE PURSUIT (chase a point a little ahead on the path at constant speed - smooth curves, no
stop-start at every waypoint), closed-loop on the drone's own odometry. Flips: settle-hover first, >= 50 % battery and
>= 80 cm height or the flip is skipped (never forced). Sticks / H / PALM / CANCEL stop a show (hover).
"""

import math

import numpy as np

from . import config
from .controllers import PID, Brain, clamp
from .types import BrainOutput

SETTLE = ("hover", 0.8)       # the Tello flips reliably only from a steady hover

ROUTINES = {
    # 11-05 race-only: two shows - the VICTORY lap the racer flies by itself after a FINISHED race, and one full show
    1: ("VICTORY", [("climb", 130), ("spin", 360), ("climb", 140), SETTLE, ("flip", "b"), ("climb", 130),
                    ("spin", -360), ("home",), ("hover", 0.5), ("land",)]),
    2: ("GRAND FINALE", [("climb", 100), ("helix", 100, 170), ("home",), SETTLE, ("flip", "f"), ("climb", 130),
                         ("fig8", 1), ("climb", 140), SETTLE, ("flip", "b"), ("climb", 130), ("star",), ("home",),
                         ("climb", 140), SETTLE, ("flip", "l"), ("climb", 130), ("square", "reverse"), ("home",),
                         ("spin", -360), ("climb", 140), SETTLE, ("flip", "r"), ("home",), ("hover", 1.0),
                         ("land",)]),
}

FLIP_NAMES = {"f": "forward", "b": "back", "l": "left", "r": "right"}


# ---------------------------------------------------------------- patterns (show frame: x forward, y right, cm)
def fig8_points(r, laps=1, n=48):
    """Figure 8 (lemniscate of Gerono), starting and ending at the origin."""
    pts = []
    for _ in range(laps):
        for k in range(1, n + 1):
            t = 2 * math.pi * k / n
            pts.append((r * math.sin(t), r * math.sin(t) * math.cos(t)))
    return pts


def square_points(side):
    """Square: forward, right, back, left - back to the origin."""
    return [(side, 0.0), (side, side), (0.0, side), (0.0, 0.0)]


def zigzag_points(kind):
    """Slalom 4 m out (left-right weave, ends on the centre line) - 'back' is the SAME path flown in reverse."""
    out = [(100.0, 60.0), (200.0, -60.0), (300.0, 60.0), (400.0, 0.0)]
    if kind == "out":
        return out
    return out[-2::-1] + [(0.0, 0.0)]


def star_points(r):
    """Five-point star (pentagram) through the origin: centre r ahead, every 2nd vertex - 5 legs back to the start."""
    cx = r
    return [(cx + r * math.cos(math.radians(180 + 144 * k)), r * math.sin(math.radians(180 + 144 * k)))
            for k in range(1, 6)]


def circle_points(r, laps=1, n=40):
    """Circle round a centre r ahead, starting and ending at the origin (clockwise seen from above)."""
    return [(r - r * math.cos(2 * math.pi * k / n), r * math.sin(2 * math.pi * k / n))
            for k in range(1, int(n * laps) + 1)]


def densify(pts, step=8.0):
    """Polyline resampled every `step` cm (for pure pursuit)."""
    out = [pts[0]]
    for a, b in zip(pts, pts[1:]):
        d = math.dist(a, b)
        for k in range(1, max(1, int(d / step)) + 1):
            u = k / max(1, int(d / step))
            out.append((a[0] + u * (b[0] - a[0]), a[1] + u * (b[1] - a[1])))
    return out


class ShowBrain(Brain):
    name = "SHOW"
    allows_flips = True
    help = [("SHOW 1-2 buttons (F9 / F10; in the SHOWS tab keys 1-2)", "VICTORY / GRAND FINALE"),
            ("H / PALM / CANCEL / sticks", "stop (hover)")]

    def __init__(self, log=print):
        super().__init__(log)
        self.pid_ud = PID(1.2, 0.05, 0.05, 50)
        self.reset()

    def reset(self):
        self.show = None
        self.steps = []
        self.i = 0
        self.step_t0 = None
        self.origin = None                 # (x, y, heading) where the show started
        self.path = []                     # densified world path of the current step
        self.k = 0                         # progress index on it
        self.spin_turned = 0.0
        self.last_h = None
        self.z = 120.0
        self.flip_sent = False
        self._center = None

    def abort(self):
        if self.show:
            self.log(f"[show] {ROUTINES[self.show][0]} stopped - hovering")
        self.reset()

    def start(self, n, ctx):
        if n not in ROUTINES:
            return False
        if not ctx.flying:
            self.log("[show] take off first")
            return False
        self.reset()
        self.show = n
        self.steps = list(ROUTINES[n][1])
        self.origin = (ctx.odom.x, ctx.odom.y, ctx.odom.heading)
        self.log(f"[show] SHOW {n}: {ROUTINES[n][0]}")
        return True

    # ---- frame helpers
    def _to_world(self, fx, fy):
        ox, oy, oh = self.origin
        h = math.radians(oh)
        s = config.SHOW_SCALE
        return (ox + s * (fx * math.cos(h) - fy * math.sin(h)), oy + s * (fx * math.sin(h) + fy * math.cos(h)))

    def _next_step(self, ctx):
        self.i += 1
        self.step_t0 = ctx.t
        self.path, self.k = [], 0
        self.spin_turned, self.last_h = 0.0, None
        self.flip_sent = False
        self._center = None

    def _pursue(self, ctx, nose):
        """Pure pursuit along self.path. nose: 'path' (face travel), 'reverse' (fly backwards), 'hold', 'center'
        (face self._center - orbits). Returns (lr, fb, yaw) or None when the end is reached."""
        o = ctx.odom
        p = self.path
        lo, hi = self.k, min(len(p), self.k + 40)                  # progress only moves forward
        d2 = [(p[j][0] - o.x) ** 2 + (p[j][1] - o.y) ** 2 for j in range(lo, hi)]
        self.k = lo + int(np.argmin(d2))
        remaining = (len(p) - 1 - self.k) * 8.0
        end = p[-1]
        if remaining < 12 and math.hypot(end[0] - o.x, end[1] - o.y) < config.SHOW_WP_CM:
            return None
        look = int(config.SHOW_LOOKAHEAD_CM / 8.0)
        cx, cy = p[min(len(p) - 1, self.k + look)]
        ex, ey = cx - o.x, cy - o.y
        d = math.hypot(ex, ey)
        v = config.SHOW_SPEED_CMS * clamp(0.35 + remaining / 90.0, 0.35, 1.0)    # ease into the end point only
        vx, vy = v * ex / max(d, 1e-6), v * ey / max(d, 1e-6)
        h = math.radians(o.heading)
        k = 100.0 / config.RC_MAX_SPEED_CMS
        fb = (vx * math.cos(h) + vy * math.sin(h)) * k
        lr = (-vx * math.sin(h) + vy * math.cos(h)) * k
        yaw = 0.0
        if nose == "center" and self._center is not None:
            want = math.degrees(math.atan2(self._center[1] - o.y, self._center[0] - o.x))
            yaw = clamp(1.4 * ((want - o.heading + 180) % 360 - 180), -60, 60)
        elif nose in ("path", "reverse") and d > 10:
            want = math.degrees(math.atan2(ey, ex)) + (180.0 if nose == "reverse" else 0.0)
            yaw = clamp(1.2 * ((want - o.heading + 180) % 360 - 180), -60, 60)
        return lr, fb, yaw

    def update(self, ctx):
        out = BrainOutput()
        if not self.show:
            out.status, out.color = "SHOW READY - SHOW 1 VICTORY / SHOW 2 GRAND FINALE", (255, 255, 255)
            return out
        if not ctx.flying:
            self.reset()
            return out
        if self.step_t0 is None:
            self.step_t0 = ctx.t
        st = ctx.state
        cam_h = st.tof if st.tof and 10 < st.tof < 400 else st.height
        if self.i >= len(self.steps):
            self.log(f"[show] {ROUTINES[self.show][0]} done - hovering at the start point (land when ready)")
            self.reset()
            out.status = "SHOW DONE - hovering"
            return out
        step = self.steps[self.i]
        kind = step[0]
        name = ROUTINES[self.show][0]
        lr = fb = yaw = 0.0
        if kind == "climb":
            self.z = float(step[1])
            if abs(self.z - cam_h) < 12 or ctx.t - self.step_t0 > 6:
                self._next_step(ctx)
        elif kind == "hover":
            if ctx.t - self.step_t0 > step[1]:
                self._next_step(ctx)
        elif kind == "land":                                  # the show ends on the ground
            self.log(f"[show] {name} complete - landing")
            out.action = "land"
            self.reset()
            out.status = f"SHOW {name}: LANDING"
            return out
        elif kind == "flip":
            # sent exactly once (a 'first 0.05 s of the step' window used to miss at the live station's frame rate)
            if not self.flip_sent:
                self.flip_sent = True
                self.step_t0 = ctx.t
                if st.battery < config.FLIP_MIN_BATTERY or cam_h < config.FLIP_MIN_HEIGHT_CM:
                    self.log(f"[show] flip skipped (battery {st.battery:.0f}% - needs {config.FLIP_MIN_BATTERY}%, "
                             f"height {cam_h:.0f} cm - needs {config.FLIP_MIN_HEIGHT_CM})")
                    self._next_step(ctx)
                else:
                    self.log(f"[show] FLIP {FLIP_NAMES.get(step[1], step[1])}")
                    out.action = f"flip:{step[1]}"
            elif ctx.t - self.step_t0 > config.SHOW_FLIP_S:
                self._next_step(ctx)
        elif kind == "spin":                                  # (+ = right / clockwise, - = left)
            yaw = math.copysign(config.SHOW_SPIN_RC, step[1])
            if self.last_h is not None:
                self.spin_turned += abs((ctx.odom.heading - self.last_h + 180) % 360 - 180)
            self.last_h = ctx.odom.heading
            if self.spin_turned >= abs(step[1]) - 4:
                yaw = 0.0
                self._next_step(ctx)
        elif kind in ("fig8", "square", "home", "zigzag", "star", "orbit", "helix"):
            if not self.path:
                nose = "path"
                if kind == "fig8":
                    pts = fig8_points(config.SHOW_FIG8_R_CM, step[1])
                elif kind == "zigzag":
                    pts = zigzag_points(step[1])
                elif kind == "star":
                    pts = star_points(config.SHOW_STAR_R_CM)
                elif kind == "orbit":
                    pts, nose = circle_points(config.SHOW_ORBIT_R_CM, step[1]), "center"
                    self._center = self._to_world(config.SHOW_ORBIT_R_CM, 0.0)
                elif kind == "helix":                        # a circle while climbing step[1] -> step[2]
                    pts = circle_points(config.SHOW_ORBIT_R_CM, 1.5)
                elif kind == "square":
                    side = step[2] if len(step) > 2 else config.SHOW_SQUARE_CM
                    pts = square_points(side)
                    if step[1] == "reverse":
                        pts = [p for p in reversed(pts[:-1])] + [(0.0, 0.0)]
                        nose = "reverse"
                else:
                    pts, nose = [(0.0, 0.0)], "hold"
                o = ctx.odom
                self.path = densify([(o.x, o.y)] + [self._to_world(*q) for q in pts])
                self.k = 0
                self._nose = nose
                length = 8.0 * len(self.path)
                self._timeout = max(config.SHOW_STEP_TIMEOUT_S, 2.5 * length / config.SHOW_SPEED_CMS)
            if kind == "helix":                              # height rises with progress round the helix
                u = self.k / max(len(self.path) - 1, 1)
                self.z = step[1] + u * (step[2] - step[1])
            r = self._pursue(ctx, self._nose)
            if r is None:
                if kind == "home":                          # back at the start: face the start heading again
                    err = (self.origin[2] - ctx.odom.heading + 180) % 360 - 180
                    if abs(err) > 6:
                        yaw = clamp(1.2 * err, -50, 50)
                    else:
                        self._next_step(ctx)
                else:
                    self._next_step(ctx)
            else:
                lr, fb, yaw = r
            if ctx.t - self.step_t0 > getattr(self, "_timeout", config.SHOW_STEP_TIMEOUT_S):
                self.log(f"[show] step '{kind}' timed out - next step")
                self._next_step(ctx)
        ud = clamp(self.pid_ud(self.z - cam_h, ctx.dt), -50, 50) if kind != "flip" else 0.0
        out.rc = (lr, fb, ud, yaw)
        out.status = f"SHOW {self.show} {name}: {kind.upper()} ({self.i + 1}/{len(self.steps)})"
        out.color = (255, 120, 255)
        return out
