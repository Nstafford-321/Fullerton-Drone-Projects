"""Flight 'brains' - pure decision/control logic, no I/O.

Each brain gets a TickCtx every loop and returns a BrainOutput (rc + optional
action). The same brains run in the headless simulator, the interactive
simulator and on the real drone.
"""

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import config
from .detection import (GatePose, elevation_deg, estimate_distance, gate_opening, gate_pose, level, order_quad,
                        project_cam, px_to_deg_x, px_to_deg_y)
from .flight_modes import StickProcessor
from .types import BrainOutput, Detection, DroneState, Gesture

W, H = config.FRAME_W, config.FRAME_H
CX, CY = W / 2, H / 2

GREEN, YELLOW, ORANGE, RED, CYAN, WHITE, MAGENTA = (
    (0, 255, 0), (0, 255, 255), (0, 165, 255), (0, 0, 255), (255, 255, 0), (255, 255, 255), (255, 0, 255))


@dataclass
class TickCtx:
    t: float
    dt: float
    state: DroneState
    dets: list
    odom: object
    flying: bool
    sticks: dict = field(default_factory=dict)
    gate_dets: list = field(default_factory=list)
    hands: list = field(default_factory=list)
    dets_fresh: bool = True
    frame: object = None             # BGR camera frame (for appearance re-identification)
    det_period: float = 1 / 15       # seconds between detector results (slow laptop -> larger)
    people: object = None            # PeopleCounter shared by every brain
    gate_pitch: float = None         # pitch when the gate detections' frame was CAPTURED (video latency ago)
    gate_odom: tuple = None          # (x, y, heading, cam_h) of the drone when that frame was CAPTURED
    cam_h: float = None              # FUSED camera height above the floor (ToF + baro), None = use the raw readings
    real: bool = False               # flying the real Tello (stick lag, dm/s velocity telemetry)
    est: object = None               # Kalman state estimator (estimator.py) - shadow mode: fed, not flown on yet

    @property
    def hold_s(self):
        """How long the last detection box stays usable between detector results."""
        return max(config.DET_HOLD_MIN_S, config.DET_HOLD_FRAMES * self.det_period)


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def _rc_lag(ctx):
    """Seconds between a stick command and the drone acting on it: the real Tello's measured lag, or the
    simulator's emulated one (SIM_RC_LAG_S, 0 = instant)."""
    return config.REAL_RC_LAG_S if getattr(ctx, "real", False) else config.SIM_RC_LAG_S


def _real_like(ctx):
    """The real Tello - or the simulator emulating its stick lag (then it gets the real-drone allowances too)."""
    return getattr(ctx, "real", False) or config.SIM_RC_LAG_S > 0


GATE_BAR_GUESS = 10.0                   # cm - frame bar thickness assumed when judging if a gate stands on the floor


def _same_level(a, b):
    """Two gate positions at the same HEIGHT (stacked ladders: gates right on top of one another share x / y -
    only the height tells them apart; the height sensor doesn't drift). Missing heights count as the same."""
    if len(a) < 3 or len(b) < 3:
        return True
    return abs(float(a[2]) - float(b[2])) < config.GATE_STACK_DZ_CM


def _near3(a, b, tol):
    """Same gate: within `tol` cm on the floor plan AND at the same level."""
    return float(np.linalg.norm(np.asarray(a)[:2] - np.asarray(b)[:2])) < tol and _same_level(a, b)


def _cam_h(ctx):
    """Camera height above the floor (cm), or None. Tello 'h' is relative to the takeoff spot and drifts: real race
    2026-10-22 it read -20 while the ToF said 95 -> the racer, comparing it with gate heights placed from the FUSED
    height, climbed flat out into the top bar of a 55 cm gate. Use the station's fused height whenever it has one."""
    # (real Tello only: the simulator's 'h' is exact, and its fused height - ToF reading a ladder's lower bars -
    # cost ladder mix 4/6 vs 6/6)
    if config.GATE_FUSED_HEIGHT and getattr(ctx, "real", False) and getattr(ctx, "cam_h", None) is not None \
            and ctx.cam_h > 0:
        return float(ctx.cam_h)
    h = ctx.state.height or ctx.state.tof
    return float(h) if h and h > 0 else None


class PID:
    def __init__(self, kp, ki=0.0, kd=0.0, lim=100.0, i_lim=None):
        self.kp, self.ki, self.kd, self.lim = kp, ki, kd, lim
        self.i_lim = i_lim if i_lim is not None else lim * 0.5
        self.reset()

    def reset(self):
        self.i = 0.0
        self.prev = None

    def __call__(self, err, dt):
        dt = max(dt, 1e-3)
        self.i = clamp(self.i + err * dt * self.ki, -self.i_lim, self.i_lim)
        d = 0.0 if self.prev is None else (err - self.prev) / dt
        self.prev = err
        return clamp(self.kp * err + self.i + self.kd * d, -self.lim, self.lim)


class Ema:
    def __init__(self, a=0.3):
        self.a = a
        self.v = None

    def __call__(self, x):
        if x is None:
            return self.v
        self.v = x if self.v is None else self.v + self.a * (x - self.v)
        return self.v

    def reset(self):
        self.v = None


class Brain:
    name = "BRAIN"
    autonomous = True
    help = []

    @property
    def expects_contact(self):
        """True while the brain is deliberately pushing into something (touch)."""
        return False

    @property
    def committed(self):
        """True during a short blind manoeuvre that is safer to finish than to freeze mid-way
        (e.g. flying through a gate). Soft safety pauses wait for it; KILL/LAND/H do not."""
        return False

    def __init__(self, log=print):
        self.log = log

    def reset(self):
        pass

    def abort(self):
        """Operator pressed H (hover/abort)."""
        self.reset()

    def on_override(self):
        """Operator grabbed the sticks: stop autonomous motion, hover when released."""
        self.reset()

    def on_gesture(self, g, ctx):
        pass

    def next_hint(self):
        """What the operator will most likely want NEXT, as 'gesture / key / pad' - shown under the last command."""
        return "PALM / H / Share = abort"

    def update(self, ctx) -> BrainOutput:
        return BrainOutput()


# hints per brain state: (gesture, key, PS4) for the likely next command
_HINTS = {   # (key | PS4) for the likely next command
    "GATE-RUN": {
        "IDLE": "Cross / 0 = START RACE | K = virtual gates",
        "PAUSED": "resume / H = stop",
        "DONE": "L = land | Cross = race again",
    },
}


def brain_hint(brain):
    """Next-command hint for the current brain (None if nothing useful)."""
    h = _HINTS.get(brain.name, {}).get(getattr(brain, "state", None))
    if h:
        return h
    if brain.name == "MANUAL":
        return "K = virtual gates | PS = next mode"
    if brain.name == "GATE-RUN":
        return "H = abort"
    return brain.next_hint()


# ====================================================================== GATES (autonomous racing)
class Course:
    """Gate map learned while racing (odometry frame). Lap 1 discovers the gates in the order they are
    flown; when the first gate is reached again the loop is closed and later laps already know where
    the next gate is - they turn toward it before it is even in view (known map + vision correction)."""

    def __init__(self):
        self.gates = []          # [{"pos": np.array([x, y, z]), "heading": deg, "id": aruco id or None}]
        self.order = []          # indices in flying order
        self.closed = False
        self.correction = None   # set when the loop closes: odometry drift over lap 1 (x, y, 0) cm
        self.fixed = False       # a GIVEN map (the virtual course): never moved, never used to correct odometry

    @classmethod
    def known(cls, gates):
        """A course given up front [(pos, axis deg, id)] - the virtual gates, exactly where they are drawn."""
        c = cls()
        for pos, hd, gid in gates:
            c.gates.append({"pos": np.asarray(pos, float).copy(), "heading": float(hd), "id": gid})
        c.order = list(range(len(c.gates)))
        c.closed = c.fixed = bool(c.gates)
        return c

    def match(self, pos, gid=None, tol=None):
        tol = tol or config.GATE_MATCH_CM
        if gid is not None and gid >= 0:
            for i, g in enumerate(self.gates):
                if g["id"] == gid:
                    return i
        best, bd = None, tol
        for i, g in enumerate(self.gates):
            d = float(np.linalg.norm(g["pos"][:2] - pos[:2]))
            if d < bd and _same_level(g["pos"], pos):
                best, bd = i, d
        return best

    def register(self, pos, heading, gid=None, travelled=None, allow_close=True):
        """A gate was just flown through. Returns (index, closed_lap_now). travelled: odometry distance flown so
        far (cm) - the loop-closing search radius grows with the lap's length (drift grows with distance)."""
        self.correction = None
        pos = np.asarray(pos, float)
        if self.fixed:                                        # given map: just which gate it was (no learning)
            i = self.match(pos, gid, tol=config.GATE_MATCH_CM * 2)
            if i is None:                                     # nearest gate of the map
                i = int(np.argmin([np.linalg.norm(g["pos"][:2] - pos[:2]) for g in self.gates]))
            flown = getattr(self, "_flown", 0)
            self._flown = flown + 1
            return i, i == self.order[0] and flown > 0       # back at gate 1 = a lap (the first pass only starts it)
        if travelled is not None and not self.gates:
            self.t0_travelled = travelled                     # distance flown when gate 1 was mapped
        self.travelled = travelled
        i = self.match(pos, gid)
        if i is None and not self.closed and len(self.order) >= 3 and allow_close:
            i = self._loop_start(pos, heading)
        # a loop needs >= 3 gates (re-flying gate 1 after 2 gates is getting lost, not a lap)
        closing = not self.closed and i is not None and len(self.order) >= 3 and i == self.order[0]
        if i is None:
            self.gates.append({"pos": pos.copy(), "heading": heading, "id": gid})
            i = len(self.gates) - 1
        elif closing:
            self._close_loop(pos)
        else:
            g = self.gates[i]
            g["pos"] = 0.7 * g["pos"] + 0.3 * pos
        lap = False
        if closing:
            self.closed = True
            lap = True
        elif self.closed and self.order and i == self.order[0]:
            lap = True
        if not self.closed:
            self.order.append(i)
        return i, lap

    def _loop_start(self, pos, heading):
        """Back at the first gate? Position alone isn't enough: at race speed a 40 m lap drifts more than the old
        fixed 2.5 m (live: the loop never closed -> laps stayed 0/2, the race never ended). So the radius grows
        with the distance flown since gate 1 (GATE_LOOP_CLOSE_FRAC), and the drift-free cues must agree: the
        gate faces the same way (IMU heading) and hangs at the same height (height sensor, no drift)."""
        g0 = self.gates[self.order[0]]
        lap = (self.travelled or 0.0) - getattr(self, "t0_travelled", 0.0) if self.travelled is not None else 0.0
        radius = max(config.GATE_LOOP_CLOSE_CM, config.GATE_LOOP_CLOSE_FRAC * lap)
        d = float(np.linalg.norm(g0["pos"][:2] - pos[:2]))
        dh = abs((heading - g0["heading"] + 180) % 360 - 180)
        dz = abs(float(g0["pos"][2]) - float(pos[2])) if len(pos) > 2 else 0.0
        if d < config.GATE_LOOP_CLOSE_CM and dh < 35 and dz < config.GATE_LOOP_CLOSE_DZ_CM:
            return self.order[0]                              # close, same way, same height (oval 8: the last gate,
                                                              # 80 cm higher, closed the loop a gate early)
        if d < radius and dh < 30 and dz < config.GATE_LOOP_CLOSE_DZ_CM:
            # nearest-fit check: no OTHER lap-1 gate explains this sighting better (same heading + height, nearer)
            for gi in self.order[1:]:
                g = self.gates[gi]
                if (float(np.linalg.norm(g["pos"][:2] - pos[:2])) < d
                        and abs((heading - g["heading"] + 180) % 360 - 180) < 30
                        and abs(float(g["pos"][2]) - float(pos[2])) < config.GATE_LOOP_CLOSE_DZ_CM):
                    return None
            return self.order[0]
        return None

    def _close_loop(self, pos):
        """Loop closure (as in SLAM): the first gate was mapped with ~no drift, so where odometry puts it now is
        off by the drift of the whole lap. Spread that back over the lap's gates (mapped progressively later =
        more drift) and hand it to the brain to correct odometry."""
        e = np.zeros(3)
        e[:2] = self.gates[self.order[0]]["pos"][:2] - pos[:2]
        n = len(self.order)
        for k, gi in enumerate(self.order[1:], start=1):
            self.gates[gi]["pos"] = self.gates[gi]["pos"] + e * (k / n)
        self.correction = e

    def next_after(self, i):
        if not self.closed or i not in self.order:
            return None
        return self.order[(self.order.index(i) + 1) % len(self.order)]


class GateBrain(Brain):
    """Autonomous gate racer.

    Each gate's 3D pose comes from the 4 corners of its opening (PnP), so the drone knows not just where
    the gate is but which way it faces. Approach = fly along the gate's centre line: yaw keeps the gate in
    view, sideways velocity pulls the drone onto the line, forward speed ramps up with alignment and
    brakes to commit speed; inside GATE_COMMIT_DIST_CM it commits and flies through blind (the gate
    leaves the camera view in the last ~1 m). Then it searches for the next gate - toward gates it has
    already seen, or the learned course on lap 2+.
    """
    name = "GATE-RUN"
    help = [
        ("THUMB UP (hold)", "START race"),
        ("PEACE (V)", "speed +"),
        ("ROCK", "speed -"),
        ("FIST", "PAUSE"),
        ("OPEN PALM", "ABORT (hover)"),
        ("THUMB DOWN (hold)", "LAND"),
    ]

    @property
    def committed(self):
        return self.state == "COMMIT"

    @property
    def geofence_cm(self):
        return config.GATE_GEOFENCE_CM          # race courses are bigger than the default 15 m fence

    def __init__(self, log=print, max_gates=None, laps=None):
        super().__init__(log)
        self.pid_yaw = PID(config.GATE_PID_YAW_KP, 0.0, config.GATE_PID_YAW_KD, 60)
        self.pid_ud = PID(config.GATE_PID_UD_KP, 0.05, 0.05, 45)
        self.max_gates = max_gates
        self.laps = config.GATE_LAPS if laps is None else laps
        self.speed = config.GATE_SPEED_LEVEL
        self.course = Course()
        self.reset()

    def reset(self):
        self.state = "IDLE"
        self.passes = 0
        self.lap = 0
        self.lap_t0 = None
        self.lap_times = []
        self.t_state = 0.0
        self.t_start = None
        self.commit_s = 0.0
        self.commit_v = (0.0, 0.0)
        self.commit_dist = 0.0
        self.commit_travel = 0.0
        self.target_world = None     # world position of the gate we're going for
        self.target_id = None
        self.target_pose = None
        self.last_seen = -1e9
        self.last_gate = None        # course index of the gate just passed
        self.passed_world = []       # (pos, t) gates passed this lap (never re-target them)
        self.passed_meta = []        # (pos, axis heading, distance flown) - drift-free "already flown" check
        self._ctx_now = None
        self.stack = None            # ladder manoeuvre in progress: {"wps", "i", "head", "below", "t0", "same"}
        self.expect_w = None         # the next gate is expected HERE (the one below in a stack)
        self.seen = []               # gates seen but not yet flown (search hints): {"pos", "hits", "near"}
        self.search_dir = 1
        self.sweep = 0
        self.explore_i = 0
        self.scan_done = False
        self.clean_streak = 0
        self.verify_until = None
        self.last_passed_w = None
        self.recoveries = 0
        self.lessons = []                    # this race's mistakes, with the situation (racedirector -> lessons.jsonl)
        self.commit_log = []                 # per commit: line error at the start + the speed it really reached
        self._entry_lock = None              # (gate, entry point) being flown to - kept until reached
        self._detour_for, self._detour_done = None, set()
        self.pending_land = False
        self.split_t = None
        self.pid_yaw.reset()
        self.pid_ud.reset()

    def abort(self):
        self.state = "IDLE"

    @property
    def eff_level(self):
        return int(clamp(self.speed, 1, min(getattr(self, "level_cap", 5), len(config.GATE_SPEEDS_CMS))))

    @property
    def size_k(self):
        """The gates' size next to the 60 cm ones every racing number was tuned on (AI-GP 150 cm: 2.5, small: 1). A
        2.5x wider opening leaves 2.5x the room to be off the line; holding AI-GP gates to the 12 cm small-gate
        tolerance made it creep up to every gate and commit from 80 cm."""
        if not config.GATE_SIZE_SCALE:
            return 1.0
        return clamp(gate_opening()[0] / config.GATE_SIZE_REF_CM, 1.0, 2.5)

    @property
    def lat_tol(self):
        return config.GATE_LAT_TOL_CM * self.size_k ** config.GATE_SIZE_TOL_EXP

    @property
    def vert_tol(self):
        return config.GATE_VERT_TOL_CM * self.size_k ** config.GATE_SIZE_TOL_EXP

    @property
    def commit_cm(self):
        """Commit (fly blind) from here: the opening leaves the picture further out on a bigger gate."""
        return config.GATE_COMMIT_DIST_CM * self.size_k ** config.GATE_SIZE_COMMIT_EXP

    @property
    def v_cruise(self):
        v = config.GATE_SPEEDS_CMS[self.eff_level - 1][0]
        v = min(v * self.size_k ** config.GATE_SIZE_SPEED_EXP, max(v, config.TELLO_MAX_CMS))
        ctx = getattr(self, "_ctx_now", None)
        if config.GATE_CM_PER_LOOK and ctx is not None:
            # at most GATE_CM_PER_LOOK between two looks: a slow loop (live sim 9-14 Hz: ladders 2/6, the stack's top
            # skipped) gets a slower approach, a fast one (30 Hz: 210 cm/s allowed) the full level speed
            v = min(v, config.GATE_CM_PER_LOOK / max(float(ctx.det_period), 1 / 60))
        return v

    @property
    def v_commit(self):
        v = config.GATE_SPEEDS_CMS[self.eff_level - 1][1]
        return min(v * self.size_k ** config.GATE_SIZE_SPEED_EXP, max(v, config.TELLO_MAX_CMS))

    def set_speed(self, delta):
        top = min(getattr(self, "level_cap", 5), len(config.GATE_SPEEDS_CMS))
        self.speed = int(clamp(self.speed + delta, 1, top))
        self.log(f"[gates] speed level {self.speed} (cruise {self.v_cruise:.0f} cm/s, commit {self.v_commit:.0f})")

    def on_gesture(self, g, ctx):
        if g == Gesture.THUMBS_UP and ctx.flying:
            self.start(ctx)
        elif g == Gesture.THUMBS_UP:
            self.log("[gates] take off first (T)")
        elif g == Gesture.PEACE:
            self.set_speed(+1)
        elif g == Gesture.ROCK:
            self.set_speed(-1)
        elif g == Gesture.FIST and self.state in ("SEARCH", "APPROACH"):
            self.state = "PAUSED"
        elif g == Gesture.FIST and self.state == "PAUSED":
            self.state, self.t_state = "SEARCH", ctx.t
        elif g == Gesture.OPEN_PALM:
            self.state = "IDLE"
        elif g == Gesture.THUMBS_DOWN:
            self.pending_land = True

    def start(self, ctx):
        speed, course = self.speed, self.course
        self.reset()
        self.speed = speed
        # race format from the course being flown (virtual course / simulator course library): laps or one run
        fmt = self.format_source() if getattr(self, "format_source", None) else None
        if fmt is not None:
            self.laps, self.max_gates = fmt
        # course brief (ladder rules: which gate is right below the last one, which way it is flown) - or None
        # (GATE_USE_BRIEF False = race it like a real unknown course: no ladder rules, the stacks found by camera)
        self.brief = self.brief_source() if (getattr(self, "brief_source", None) and config.GATE_USE_BRIEF) else None
        # a learned course is only valid within the same flight (odometry restarts at every takeoff)
        same_flight = getattr(self, "course_epoch", None) == ctx.odom.epoch
        virtual = self.virtual_source() if getattr(self, "virtual_source", None) else None
        if virtual:
            self.course = Course.known(virtual)           # virtual race: the exact, fixed gate map
            self.last_gate = self.course.order[-1]        # -> the map's 'next gate' is gate 1 from the start
        else:                                             # (a learned map of a VIRTUAL course is never reused)
            self.course = course if (course.gates and same_flight and not course.fixed) else Course()
        self.course_epoch = ctx.odom.epoch
        self._demo_landed = False
        self.state, self.t_state, self.t_start = "SEARCH", ctx.t, ctx.t
        if getattr(self, "precise", None) is not None:
            self.precise.reset()                              # (a fresh race: first gate, lap 1 speed)
        self.log(f"[gates] race started (speed {self.speed}, "
                 + ('virtual course ' + str(len(self.course.gates)) + ' gates (fixed map)' if self.course.fixed else
                    'known course ' + str(len(self.course.gates)) + ' gates' if self.course.closed else
                    'learning course') + ")")

    # ------------------------------------------------ geometry helpers
    def _world(self, ctx, pose):
        """Level camera-frame point -> odometry world (x fwd of takeoff, y right, z up from the floor). Placed from
        where the drone WAS when the frame was captured (ctx.gate_odom): the video is 0.12-0.15 s old, and at
        140 cm/s / 60 deg/s yaw the current pose put a gate 20-50 cm off - more than the 12 cm line tolerance."""
        go = ctx.gate_odom if config.GATE_LATENCY_POSE else None
        x0, y0, hd, cam_h = go if go is not None else (ctx.odom.x, ctx.odom.y, ctx.odom.heading,
                                                        _cam_h(ctx) or ctx.state.height)
        h = math.radians(hd)
        f, r = pose.center[2], pose.center[0]
        return np.array([x0 + f * math.cos(h) - r * math.sin(h),
                         y0 + f * math.sin(h) + r * math.cos(h),
                         cam_h - pose.center[1]])

    def _axis_heading(self, ctx, pose):
        go = ctx.gate_odom if config.GATE_LATENCY_POSE else None
        return ((go[2] if go is not None else ctx.odom.heading) + pose.psi + 180) % 360 - 180

    def _rel(self, ctx, world):
        """World point -> (forward, right) relative to the drone, plus bearing (deg)."""
        h = math.radians(ctx.odom.heading)
        dx, dy = world[0] - ctx.odom.x, world[1] - ctx.odom.y
        f = dx * math.cos(h) + dy * math.sin(h)
        r = -dx * math.sin(h) + dy * math.cos(h)
        return f, r, math.degrees(math.atan2(r, f))

    def _clear_behind(self, ctx, dist=220.0):
        """No known gate (passed this lap / mapped) behind us within `dist` - safe to back up a little."""
        known = [p for p, _ in self.passed_world] + [g["pos"] for g in self.course.gates]
        for g in known:
            f, r, _ = self._rel(ctx, g)
            if -dist < f < 40 and abs(r) < 150:              # behind or right beside us
                return False
        return True

    def _holding_target(self, ctx):
        """Target gate not seen right now but we stay on it: 'coast' (a short dropout - keep flying it),
        'back' (close and lost - its corners are probably off-screen: back off to see it), or None."""
        if self.state != "APPROACH" or self.target_world is None or self.target_pose is None:
            return None
        lost = ctx.t - self.last_seen
        if lost < config.GATE_COAST_S:
            return "coast"
        if lost < config.GATE_REACQUIRE_S:
            p = self._predicted_pose(ctx)
            if p.along < 300:
                # close up the gate slides off the picture edge - but we know where it is: keep flying it from
                # memory while that says we're near the line (backing off here was the stop-and-reverse in front
                # of the gate); only a clearly-off memory backs off to look again
                m = config.GATE_MEMORY_FLY_CM
                if p.along > 25 and abs(p.lateral) < m and abs(p.vertical) < m and abs(p.psi) < 35:
                    return "coast"
                return "back"
        return None

    def _to_entry_rc(self, ctx):
        """Target gate lost up close (its corners off the picture): fly back to its ENTRY point on the axis - where it
        is seen whole - looking at it all the way. Backing straight off along our own nose (the old way) left the drone
        beside a slalom gate that it had come at from the side, looking past it, or stuck still when a flown gate was
        behind it. Moves away from the gate's plane first, sideways onto the axis only once clear of the frame.
        None = no usable memory (already past its plane)."""
        tw, hd = self.target_world, getattr(self, "target_heading", None)
        if tw is None or hd is None:
            return None
        th = math.radians(hd)
        a, side = np.array([math.cos(th), math.sin(th)]), np.array([-math.sin(th), math.cos(th)])
        rel = np.array([ctx.odom.x, ctx.odom.y]) - tw[:2]
        s, lat = float(rel @ a), float(rel @ side)
        if s > -10:
            return None
        clear = clamp((-s - 40.0) / 60.0, 0.0, 1.0)            # near the plane: back away before sliding sideways
        v_s = clamp(1.2 * (-config.GATE_ENTRY_CM - s), -60.0, 60.0)
        v_l = clamp(-1.2 * lat, -60.0, 60.0) * clear
        v = v_s * a + v_l * side
        h = math.radians(ctx.odom.heading)
        vf = float(v[0] * math.cos(h) + v[1] * math.sin(h))
        vr = float(-v[0] * math.sin(h) + v[1] * math.cos(h))
        p = self._predicted_pose(ctx)
        ud = self.pid_ud(-p.vertical, ctx.dt)
        hgt = _cam_h(ctx) or ctx.state.height
        if (hgt <= config.MIN_ALTITUDE_CM and ud < 0) or (hgt >= config.MAX_ALTITUDE_CM - 20 and ud > 0):
            ud = 0
        lr, fb = self._to_rc(vf, vr)
        return lr, fb, ud, self.pid_yaw(p.bearing, ctx.dt)

    def _predicted_pose(self, ctx):
        """The target gate from memory (world position + axis heading) as seen from where we are NOW."""
        f, r, _ = self._rel(ctx, self.target_world)
        cam_h = _cam_h(ctx) or ctx.state.height
        psi = math.radians((getattr(self, "target_heading", ctx.odom.heading) - ctx.odom.heading + 180) % 360 - 180)
        return GatePose(np.array([r, cam_h - self.target_world[2], f]), np.array([math.sin(psi), 0.0, math.cos(psi)]),
                        self.target_pose.err, self.target_pose.source)

    def _recently_passed(self, world, t, heading=None, dist=None):
        # point-to-point race (no laps): a gate flown once is done for good - never fly it again (it used to
        # turn back to an old gate after GATE_REPASS_S and fly the course backwards)
        # lap 1 of a loop race: the ONLY gate that may be flown again is gate 1 (that closes the loop) - re-flying
        # any other gate means flying the course backwards (live: lost gate 8, turned round, raced the loop in
        # reverse, the loop never closed and the race never ended)
        p2p = not self.laps and self.max_gates
        lap1 = bool(self.laps) and not self.course.closed
        few = len(self.course.order) < 3                       # gate 1 may close the loop only after >= 3 gates
        if config.GATE_SKIP_STACK_PARTNER and self.passed_world and self._brief_next() is None:
            # the gate right above / below the one just flown is the same STACK, not the next gate (10-28 real course,
            # 2-high noodle stacks: after the bottom gate it flew at the top one - "can't get closer to the remembered
            # spot" - and lost 40 s). Only without a ladder brief (a ladder course says when to fly the stack).
            p, pt = self.passed_world[-1]
            w = np.asarray(world, float)
            if (len(w) > 2 and len(p) > 2 and t - pt < config.GATE_STACK_PARTNER_S
                    and float(np.linalg.norm(w[:2] - p[:2])) < 80 and 40 < abs(float(w[2] - p[2])) < 170):
                return True
        for k, (p, pt) in enumerate(self.passed_world):
            if _near3(world, p, 1.4 * config.GATE_MATCH_CM):
                if p2p or (lap1 and (k > 0 or few)) or t - pt < config.GATE_REPASS_S:
                    return True
        # after a long search odometry has drifted past that radius (split-S: re-flew gate 1 backwards after hunting
        # for gate 2). Drift-free cues decide: same height (height sensor) + same axis (IMU), radius grows with the
        # distance flown since (like the loop closure), capped
        if (p2p or lap1) and heading is not None:
            trav = getattr(self, "_trav_now", None)
            for k, (p, hd, tv) in enumerate(getattr(self, "passed_meta", [])):
                if lap1 and k == 0:
                    continue                                  # gate 1 closes the loop
                r = max(1.4 * config.GATE_MATCH_CM, 0.5 * (dist or 0.0))      # oblique far sightings are ~1.5 m off
                if trav is not None and tv is not None:
                    r = max(r, config.GATE_LOOP_CLOSE_FRAC * 1.2 * (trav - tv))
                r = min(config.GATE_PASSED_MAX_R_CM, r)
                same_axis = abs((heading - hd + 90) % 180 - 90) < 25
                if (np.linalg.norm(world[:2] - p[:2]) < r and same_axis
                        and abs(float(world[2]) - float(p[2])) < config.GATE_LOOP_CLOSE_DZ_CM):
                    return True
        return False

    def _poses(self, ctx):
        out = []
        # level the gate with the pitch the frame was TAKEN at: speeding up / braking swings the pitch 10-15 deg
        # within the ~0.15 s video delay, and the current pitch then puts a gate 2 m away ~40 cm too high / low
        pitch = ctx.gate_pitch if ctx.gate_pitch is not None else ctx.state.pitch
        want = None
        if self.course.fixed:                             # virtual course: the gates IN ORDER - only the next one
            i = self.course.next_after(self.last_gate) if self.last_gate is not None else self.course.order[0]
            want = self.course.gates[i]["id"] if i is not None else None
        for g in ctx.gate_dets:
            if g.conf < 0.5 or (want is not None and g.track_id != want):
                continue
            p = gate_pose(g, pitch)
            if p is None or p.center[2] < 20:
                continue
            if p.source == "pnp":
                q = order_quad(g.keypoints)
                side = float(np.mean(np.linalg.norm(q - np.roll(q, 1, axis=0), axis=1)))
                if getattr(p, "fit4", p.err) > config.GATE_MAX_FIT_ERR * side:
                    continue      # opening doesn't fit the gate's shape in perspective: a door / poster, not a gate
            w = self._world(ctx, p)
            half = gate_opening()[1] / 2 if gate_opening()[1] else gate_opening()[0] / 2
            if w[2] - half < -config.GATE_FLOOR_MARGIN_CM or w[2] + half > config.MAX_ALTITUDE_CM + 150:
                continue          # would sit under the floor / through the ceiling: floor lines, not a gate
            out.append((g, p, w))
        return out

    def _choose(self, ctx, poses):
        """Which visible gate to race for: the one we're already on, else the expected next one on a known
        course, else the nearest one ahead that we haven't just flown through."""
        t = ctx.t
        nxt = self.course.next_after(self.last_gate) if self.last_gate is not None else None
        if (self.expect_w is not None and self.target_world is None
                and t - getattr(self, "expect_t", t) > config.GATE_EXPECT_TIMEOUT_S):
            self.log("[gates] ladder: expected gate not found there - searching normally")
            self.expect_w = None
        if self.expect_w is not None and self.target_world is None:
            # ladder: the next gate is the one right BELOW the last (we flew round / turned to face it) - only
            # that one, never the gate we just came out of above it
            near = [(g, p, w) for g, p, w in poses
                    if _near3(w, self.expect_w, 1.6 * config.GATE_MATCH_CM) and p.along > 30
                    and not self._recently_passed(w, t)]
            return min(near, key=lambda c: float(np.linalg.norm(c[2] - self.expect_w))) if near else None
        if self.target_world is not None:
            cur = None
            for g, p, w in poses:
                same_id = self.target_id is not None and g.track_id == self.target_id
                if same_id or _near3(w, self.target_world, config.GATE_MATCH_CM):
                    cur = (g, p, w)
                    break
            if cur is not None and self.expect_w is None:
                up = self._top_of(cur, self._candidates(poses, t))
                if up is not cur:
                    self.log(f"[gates] ladder: a gate right above it - entering the TOP one first")
                    return up
                top = self._stack_top_missing(cur, self._candidates(poses, t))
                if top is not None:
                    self.log(f"[gates] ladder: the stack goes higher than what's in view - looking up at {top[2]:.0f}cm")
                    self.expect_w, self.expect_t = top, t
                    self.target_world = self.target_id = self.target_pose = None
                    return None
            if cur is not None:
                # unknown course, still far from it: a clearly CLOSER gate (e.g. the real next one, missed by the
                # detector when we picked this one) takes over
                if nxt is None and cur[1].along > 250:
                    alt = self._brief_filter([c for c in self._candidates(poses, t) if c[0] is not cur[0]], poses)
                    if alt:
                        a = min(alt, key=lambda c: self._path_cost(c[1]))
                        if self._path_cost(a[1]) < 0.6 * self._path_cost(cur[1]):
                            self.log(f"[gates] closer gate at {a[1].dist:.0f}cm - switching to it")
                            return a
                return cur
            if self._holding_target(ctx):
                return None           # lost it for a moment / too close to see it: don't jump to another gate
        if nxt is not None:
            exp = self.course.gates[nxt]
            for g, p, w in poses:
                if (exp["id"] is not None and g.track_id == exp["id"]) or \
                        _near3(w, exp["pos"], config.GATE_MATCH_CM * 1.6):
                    return g, p, w
            return None
        if self.last_gate is not None and config.GATE_SEQUENTIAL_IDS:
            lg = self.course.gates[self.last_gate]
            if lg["id"] is not None:
                for g, p, w in poses:
                    if g.track_id == lg["id"] + 1:
                        return g, p, w
        cands = self._candidates(poses, t)
        if not cands:
            return None
        pool = self._brief_filter(cands, poses)
        if not pool:
            return None
        best = self._top_of(min(pool, key=lambda gpw: self._path_cost(gpw[1])), cands)
        if self.passes > 0 and config.GATE_NEARER_MEMORY_FIRST:
            # a REMEMBERED unflown gate clearly nearer than everything in view comes first (tight slalom: gate 2 is
            # 47 deg off to the side right after gate 1 - out of the picture - while gate 3 sits dead ahead on gate
            # 1's line; the racer took gate 3 and skipped gate 2). Turn to it instead.
            ns = self._nearest_seen(ctx)
            if ns is not None and not _near3(ns["pos"], best[2], max(150.0, 0.3 * best[1].dist)):
                d_ns = math.hypot(ns["pos"][0] - ctx.odom.x, ns["pos"][1] - ctx.odom.y)
                if d_ns < config.GATE_NEARER_FRAC * best[1].dist:
                    return None
        top = self._stack_top_missing(best, cands)
        if top is not None:
            self.expect_w, self.expect_t = top, t      # the stack's real top is higher: look up there first
            self.log(f"[gates] ladder: the stack goes higher than what's in view - looking up at {top[2]:.0f}cm")
            return None
        # unknown course: the next gate is normally the NEAREST one - but a nearer gate may be just outside
        # the camera's 70 deg view. Take a visible gate straight away only if it is clearly close, or it IS
        # the nearest gate we remember seeing; otherwise look around (sweep) / fly to the remembered one first.
        if self.passes > 0 and not self.scan_done and getattr(self, "sweep", 0) < 2 \
                and best[1].dist > config.GATE_NEAR_SURE_CM:
            ns = self._nearest_seen(ctx)
            if ns is not None and _near3(ns["pos"], best[2], max(150.0, 0.3 * best[1].dist)):
                # ...but a far gate BEHIND the way we just flew is only taken after a full look round: in a split-S
                # the real next gate is close beside us (low, ~100 deg off) and the one behind is the home gate
                _, _, brg_pass = self._rel(ctx, best[2])
                rel = (ctx.odom.heading + brg_pass - getattr(self, "search_heading", ctx.odom.heading) + 180) % 360 - 180
                if abs(rel) <= config.GATE_BEHIND_DEG:
                    return best
            return None
        return best

    def _brief_next(self):
        brief = getattr(self, "brief", None)
        return brief[self.passes % len(brief)] if brief else None

    @staticmethod
    def _in_stack(c, cands):
        """Is this gate part of a ladder (another gate right above or below it)?"""
        return any(o is not c and float(np.linalg.norm(o[2][:2] - c[2][:2])) < 80
                   and 40 < abs(float(o[2][2] - c[2][2])) < 170 for o in cands)

    def _brief_filter(self, cands, allp=None):
        """The brief says whether the next gate is a ladder or a single gate: prefer candidates of that kind (the
        finish gate beside the route must not be taken for the next stack). Stack membership is judged against
        EVERY gate in view (allp) - a stack whose other gates were just flown is still a stack."""
        nb = self._brief_next()
        if nb is None:
            return cands
        want_stack = nb.get("levels", 1) >= 2
        ref = allp if allp is not None else cands
        pool = [c for c in cands if self._in_stack(c, ref) == want_stack]
        if pool or self.scan_done:
            return pool or cands
        return []                       # wrong kind in view: keep looking round first

    def _stack_top_missing(self, gpw, cands):
        """Brief says the next gate is the TOP of an L-high stack, but fewer than L-1 openings are in view under the
        chosen one: the real top is still above (out of the picture). Its expected spot, or None."""
        nb = self._brief_next()
        if nb is None or gpw is None or nb.get("levels", 1) < 2 or nb.get("level") != nb.get("levels"):
            return None
        w = gpw[2]
        stack = sorted([c[2] for c in cands if float(np.linalg.norm(c[2][:2] - w[:2])) < 80
                        and 40 < float(w[2] - c[2][2]) < 60 + 120 * nb["levels"]] + [w], key=lambda p: p[2])
        low = stack[0]
        half = (gate_opening()[1] or gate_opening()[0]) / 2
        if low[2] - half - 2 * GATE_BAR_GUESS > config.GATE_STACK_FLOOR_CM:
            return None                     # the bottom isn't in view either: can't tell - take what we see
        pitch = config.GATE_STACK_PITCH_CM
        if len(stack) > 1:                  # measured level spacing (a missed middle opening = 2 levels apart)
            d = float(stack[1][2] - stack[0][2])
            pitch = d / max(1, round(d / config.GATE_STACK_PITCH_CM))
        top_z = low[2] + (nb["levels"] - 1) * pitch
        if top_z < w[2] + 40 or top_z > config.MAX_ALTITUDE_CM - 30:
            return None
        return np.array([w[0], w[1], top_z])

    @staticmethod
    def _top_of(gpw, cands):
        """Ladder rule: a stack of gates is entered through the TOP - climb from the chosen gate to the highest one
        directly above it (same floor spot, 40-170 cm higher each step)."""
        if not config.GATE_LADDER_TOP_FIRST or gpw is None:
            return gpw
        best, moved = gpw, True
        while moved:
            moved = False
            for c in cands:
                if c is best:
                    continue
                if (float(np.linalg.norm(c[2][:2] - best[2][:2])) < 80
                        and 40 < float(c[2][2] - best[2][2]) < 170):
                    best, moved = c, True
                    break
        return best

    def _closing_too_early(self, w):
        """Lap 1 of a loop: flying gate 1 again (closing the loop) only after a full look round - an unknown gate 5
        out to the left was skipped because gate 1, far off to the right, came into view first."""
        # (a look both ways - the +-70 deg sweep - is enough: a full 360 spin before every lap-1 closure cost ~25 s)
        if not (self.laps and not self.course.closed and self.passed_world) or self.scan_done \
                or getattr(self, "sweep", 0) >= 2:
            return False
        return _near3(w, self.passed_world[0][0], 1.4 * config.GATE_MATCH_CM)

    def _candidates(self, poses, t):
        ctx = self._ctx_now
        return [(g, p, w) for g, p, w in poses if not self._closing_too_early(w)
                and not self._recently_passed(w, t, self._axis_heading(ctx, p) if p.source == "pnp" and ctx else None,
                                              p.dist)
                and abs(p.bearing) < 40 and p.along > 30]

    @staticmethod
    def _path_cost(p):
        """How soon we can fly through it: path to its entry point on the centre line + the run-in (nearest
        gate first, but a gate seen far off its axis pays for the detour onto it)."""
        entry = config.GATE_ENTRY_CM
        return math.hypot(p.along - entry, p.lateral) + entry

    def _nearest_seen(self, ctx, exclude=None):
        """Nearest remembered gate worth flying to: seen several times, or once from close up (a single
        far look can be a mis-detection). exclude: a gate's position (e.g. the one being flown)."""
        live = [s for s in self.seen if not self._recently_passed(s["pos"], ctx.t)
                and (s["hits"] >= 3 or s["near"] < 300)
                and (exclude is None or not _near3(s["pos"], exclude, 150))]
        nb = self._brief_next()
        if nb is not None and live and config.GATE_BRIEF_MEMORY:
            # the brief says ladder or single gate next: remembered gates of the other kind don't count (it flew to
            # the remembered FINISH gate and stared at it while the next stack was in plain view)
            want = nb.get("levels", 1) >= 2

            def stacked(s):
                return any(o is not s and float(np.linalg.norm(o["pos"][:2] - s["pos"][:2])) < 80
                           and 40 < abs(float(o["pos"][2] - s["pos"][2])) < 170 for o in self.seen)
            kind = [s for s in live if stacked(s) == want]
            live = kind or live
        if not live:
            return None
        return min(live, key=lambda s: np.hypot(s["pos"][0] - ctx.odom.x, s["pos"][1] - ctx.odom.y))

    def _remember_seen(self, ctx, poses, chosen_w):
        for g, p, w in poses:
            if chosen_w is not None and _near3(w, chosen_w, config.GATE_MATCH_CM):
                continue
            if self._recently_passed(w, ctx.t) or self.course.match(w) is not None and self.course.closed:
                continue
            tol = max(config.GATE_MATCH_CM, 0.25 * p.dist)          # far sightings are less precise
            # the gate's axis (front / back ambiguous): averaged as a doubled angle so 10 deg and 190 deg agree
            ax = None
            if p.source == "pnp" and abs(p.psi) < 60:
                a2 = math.radians(2 * self._axis_heading(ctx, p))
                ax = np.array([math.cos(a2), math.sin(a2)])
            for s in self.seen:
                if _near3(s["pos"], w, tol):
                    k = 0.2 if p.dist > 300 else 0.5                 # trust close looks more
                    s["pos"] = (1 - k) * s["pos"] + k * w
                    s["hits"] += 1
                    s["near"] = min(s["near"], p.dist)
                    if ax is not None:
                        s["ax2"] = ax if s.get("ax2") is None else (1 - k) * s["ax2"] + k * ax
                    break
            else:
                self.seen.append({"pos": w.copy(), "hits": 1, "near": p.dist, "ax2": ax})

    def _correct_odometry(self, ctx, g, p, w):
        """Re-seeing a mapped gate tells us where WE are: pull odometry toward the map (kills drift)."""
        if not self.course.closed or self.course.fixed or p.source != "pnp" or p.err > 3.0:
            return                                        # (virtual course: its gates ARE the frame - never nudge)
        # PnP is trusted for POSITION only in its good band (MonoRace: 2-5 m; AI-GP qualifier teams: < 65 deg view)
        if not (config.GATE_FIX_MIN_CM <= p.dist <= config.GATE_FIX_MAX_CM) or p.view_deg > config.GATE_FIX_MAX_VIEW_DEG:
            return
        i = self.course.match(w, g.track_id, tol=config.GATE_MATCH_CM * 1.5)
        if i is None:
            return
        if self._feed_estimator(ctx, self.course.gates[i]["pos"], p) and config.EST_FLY:
            return                                        # flying on the estimate: the filter made the correction
        e = self.course.gates[i]["pos"] - w
        ctx.odom.nudge(0.15 * e[0], 0.15 * e[1])

    def _feed_estimator(self, ctx, gate_pos, p):
        """PLAN_440 Phase B: a mapped gate seen again -> a gate update for the Kalman estimator. Delayed measurement:
        judged at the pose the frame was taken (the estimate now, moved back by what odometry flew since then)."""
        est = getattr(ctx, "est", None)
        if est is None or len(gate_pos) < 3:
            return False
        go = ctx.gate_odom if config.GATE_LATENCY_POSE else None
        hd, ref = ctx.odom.heading, None
        if go is not None:
            hd = go[2]
            ref = np.array([est.pos[0] + go[0] - ctx.odom.x, est.pos[1] + go[1] - ctx.odom.y, go[3]])
        seen = (p.center[2], p.center[0], -p.center[1])            # camera (right, down, fwd) -> (fwd, right, up)
        sigma = max(config.EST_GATE_SIGMA, config.EST_GATE_SIGMA_FRAC * p.dist)   # far looks are less precise
        return est.update_gate(gate_pos, seen, hd, ref_pos=ref, sigma=sigma)

    def _to_rc(self, v_fwd, v_right):
        k = 100.0 / config.RC_MAX_SPEED_CMS
        return clamp(v_right * k, -100, 100), clamp(v_fwd * k, -100, 100)

    # ------------------------------------------------ main loop
    def _race_overlay(self, ctx, out):
        lap_now = (ctx.t - self.lap_t0) if self.lap_t0 is not None else None
        out.overlay["gates_passed"] = self.passes
        out.overlay["race"] = {
            "state": self.state, "lap": self.lap, "laps": self.laps, "passes": self.passes,
            "gates": len(self.course.gates), "closed": self.course.closed, "speed": self.speed,
            "lap_time": lap_now, "last": self.lap_times[-1] if self.lap_times else None,
            "best": min(self.lap_times) if self.lap_times else None,
            "total": (ctx.t - self.t_start) if self.t_start is not None and self.state not in ("IDLE", "DONE") else None,
        }
        pg = self._predicted_gate(ctx)
        if pg is not None:
            out.overlay["predicted_gate"] = pg

    def _predicted_gate(self, ctx):
        """PLAN_440 Phase B (from the Webots FPV view): where the NEXT mapped gate should appear in the camera, from
        the estimate - {'center' px, 'half' px, 'gate' no., 'locked'}. LOCKED = the gate being flown at right now
        (seen this moment) IS that mapped gate. None until the loop is closed (no map yet) or when it's behind."""
        if not self.course.closed or self.last_gate is None:
            return None
        i = self.course.next_after(self.last_gate)
        if i is None:
            return None
        gpos = self.course.gates[i]["pos"]
        est = getattr(ctx, "est", None)
        x, y = (float(est.pos[0]), float(est.pos[1])) if est is not None else (ctx.odom.x, ctx.odom.y)
        h = math.radians(ctx.odom.heading)
        dx, dy = float(gpos[0]) - x, float(gpos[1]) - y
        f, r = dx * math.cos(h) + dy * math.sin(h), -dx * math.sin(h) + dy * math.cos(h)
        up = (float(gpos[2]) - (_cam_h(ctx) or ctx.state.height)) if len(gpos) > 2 else 0.0
        if f < 60:
            return None
        cam = level(np.array([r, -up, f]), ctx.state.pitch, inverse=True)   # level frame -> the tilted camera
        uv = project_cam([cam])
        if uv is None:
            return None
        from .detection import K_CAM
        seen = self.target_world is not None and ctx.t - self.last_seen < 0.3
        locked = bool(seen and _near3(self.target_world, gpos, config.GATE_MATCH_CM * 1.5))
        return {"center": (float(uv[0][0]), float(uv[0][1])), "half": float(K_CAM[0, 0] * config.GATE_OUTER_CM / 2 / f),
                "gate": i + 1, "locked": locked}

    def update(self, ctx):
        out = self._update(ctx)
        if self.state in ("APPROACH", "SEARCH", "STACK") and out.rc is not None and config.GATE_FRAME_GUARD_CM > 0:
            g0 = getattr(self, "guard_t", -9.0)
            out.rc = self._frame_guard(ctx, out.rc)
            # watchdog: the guard holding us (almost) still for 3 s is a deadlock, not safety -> back off, retry
            if getattr(self, "guard_t", -9.0) != g0 and ctx.odom.speed < 15:
                self.guard_hold = getattr(self, "guard_hold", 0.0) + ctx.dt
                if self.guard_hold > 3.0:
                    self.guard_hold = 0.0
                    if self._plan_detour(ctx):
                        return out
                    return self._recover(ctx, out, "frame guard held us still")
            else:
                self.guard_hold = 0.0
        return out

    def _frame_guard(self, ctx, rc):
        """Don't fly into the frame of a gate we already know (hairpins: the next gate is back beside the one
        just flown, and the sideways run-in used to clip its post). Each known gate's two side posts: the
        velocity toward a post is limited so the drone can't get closer than GATE_FRAME_GUARD_CM."""
        if not self.course.gates:
            return rc
        lr, fb, ud, yaw = rc
        k = config.RC_MAX_SPEED_CMS / 100.0
        h = math.radians(ctx.odom.heading)
        vf, vr = fb * k, lr * k
        v = np.array([vf * math.cos(h) - vr * math.sin(h), vf * math.sin(h) + vr * math.cos(h)])
        here = np.array([ctx.odom.x, ctx.odom.y])
        cam_h = _cam_h(ctx) or ctx.state.height
        vz = ud / 100.0 * config.RC_MAX_VZ_CMS
        tgt = self.target_world
        half = config.GATE_OPENING_CM / 2 + 8
        clear, look = config.GATE_FRAME_GUARD_CM, 0.5
        open_ok = config.GATE_OPENING_CM / 2 - 14             # inside this (centre +-) = through the opening
        outer = config.GATE_OPENING_CM / 2 + 45               # frame + margin
        changed = False
        tgt_head = getattr(self, "target_heading", None)
        for g in self.course.gates:
            c = g["pos"][:2]
            if tgt is not None and np.linalg.norm(c - tgt[:2]) < 1.4 * config.GATE_MATCH_CM:
                continue                                      # the gate we are flying through
            # ...or its MAP copy, a lap of drift away (closing the loop: gate 1's mapped spot can be 1.5-2.5 m off
            # the gate we see - guarding it held the drone still, lined up, 1.5 m in front of gate 1, for good)
            if (tgt is not None and tgt_head is not None and np.linalg.norm(c - tgt[:2]) < 3.0 * config.GATE_MATCH_CM
                    and abs((g.get("heading", 0.0) - tgt_head + 180) % 360 - 180) < 30):
                continue
            if np.linalg.norm(c - here) > 250:
                continue
            hg = math.radians(g.get("heading", 0.0))
            n = np.array([math.cos(hg), math.sin(hg)])        # gate axis (plane normal)
            side = np.array([-math.sin(hg), math.cos(hg)])
            # 1) the whole frame: about to cross its plane through the FRAME (post / top / bottom bar), not
            #    the opening -> stop moving into the plane
            s = float((here - c) @ n)
            vn = float(v @ n)
            if s * vn < 0:                                    # heading toward the plane
                tc = min(look * 2, abs(s) / max(abs(vn), 1e-3))
                lat = float((here + v * tc - c) @ side)
                dz = cam_h + vz * tc - float(g["pos"][2])
                in_frame = abs(lat) < outer and abs(dz) < outer
                in_open = abs(lat) < open_ok and abs(dz) < open_ok
                if in_frame and not in_open:
                    allow = max(0.0, (abs(s) - clear) / look)
                    if abs(vn) > allow:
                        removed = abs(vn) - allow
                        v = v - (vn - math.copysign(allow, vn)) * n
                        # slide AROUND the frame (off its nearer side) instead of only stopping in front of it - a
                        # straight line home through a gate's frame used to stop dead, retry, stop again (split-S)
                        lat_now = float((here - c) @ side)
                        v = v + side * math.copysign(min(removed, 60.0), lat_now if abs(lat_now) > 1 else 1.0)
                        changed = True
                        self.guard_block = (c.copy(), n.copy(), side.copy(), lat_now, s, float(g["pos"][2]))
            # 2) INSIDE the gate's plane (in its opening): don't drift up / down / sideways into its bars
            if abs(s) < clear + 10:
                lat_now = float((here - c) @ side)
                dz_now = cam_h - float(g["pos"][2])
                edge = config.GATE_OPENING_CM / 2 + 15        # the opening + the bar zone around it
                if abs(lat_now) < edge and abs(dz_now) < edge:
                    if abs(dz_now + vz * look) > open_ok and vz * dz_now > 0:
                        vz = math.copysign(max(0.0, (open_ok - abs(dz_now)) / look), vz)
                        changed = True
                    vl = float(v @ side)
                    if abs(lat_now + vl * look) > open_ok and vl * lat_now > 0:
                        v = v - (vl - math.copysign(max(0.0, (open_ok - abs(lat_now)) / look), vl)) * side
                        changed = True
            # 3) the side posts from any direction (sliding past them sideways)
            for post in (c + half * side, c - half * side):
                d = post - here
                dist = float(np.linalg.norm(d))
                if dist < 1e-3:
                    continue
                u = d / dist
                vc = float(v @ u)                             # closing speed toward the post
                allow = max(0.0, (dist - clear) / look)
                if vc > allow:
                    v = v - (vc - allow) * u
                    changed = True
        if not changed:
            return rc
        self.guard_t = ctx.t                                  # FlightCore: not "blocked" - we are holding back
        vf = v[0] * math.cos(h) + v[1] * math.sin(h)
        vr = -v[0] * math.sin(h) + v[1] * math.cos(h)
        return (clamp(vr / k, -100, 100), clamp(vf / k, -100, 100), clamp(vz / config.RC_MAX_VZ_CMS * 100, -100, 100),
                yaw)

    def _update(self, ctx):
        out = BrainOutput()
        t = ctx.t
        self._ctx_now = ctx
        self._trav_now = getattr(ctx.odom, "travelled", None)
        self._race_overlay(ctx, out)
        if self.pending_land:
            self.reset()
            out.action = "land"
            return out
        if self.state == "DONE" and config.DEMO_AUTO_LAND and ctx.flying and not getattr(self, "_demo_landed", False):
            self._demo_landed = True
            out.action = "land"                                   # hands-free demo: land when the race is over
            return out
        if self.state in ("IDLE", "PAUSED", "DONE"):
            n = len(ctx.gate_dets)
            msg = {"IDLE": f"GATES READY - {n} visible - THUMB UP / 0 to race (speed {self.speed})",
                   "PAUSED": "RACE PAUSED - FIST to resume",
                   "DONE": f"RACE DONE - {self.passes} gates" + (f", best lap {min(self.lap_times):.1f}s"
                                                                  if self.lap_times else "")}[self.state]
            out.status, out.color = msg, WHITE if self.state == "IDLE" else YELLOW
            if ctx.gate_dets:
                out.target = ctx.gate_dets[0]
            return out
        if config.RACE_PRECISE:                                   # 11-17: race by SDK moves (precise.py)
            if getattr(self, "precise", None) is None:
                from .precise import PreciseRace
                self.precise = PreciseRace(self)
            out = self.precise.update(ctx, out)
            out.color = YELLOW if self.state == "COMMIT" else WHITE
            return out

        if self.state == "COMMIT":
            return self._commit_tick(ctx, out)
        if self.state == "STACK":
            return self._stack_tick(ctx, out)
        if self.state == "SEARCH" and self.expect_w is not None and config.GATE_CROSSED_EXPECTED \
                and self._crossed_expected(ctx):
            return out
        if self.state == "RECOVER":
            if t - self.t_state < config.GATE_RECOVER_BACK_S:
                out.rc = (0, -30, 10 if ctx.state.height < config.MAX_ALTITUDE_CM - 40 else 0, 0)
                out.status, out.color = "RECOVER - backing off", ORANGE
                return out
            self.state, self.t_state = "APPROACH", t          # same target_world -> re-approach it
            self.last_seen = t
            self.pid_yaw.reset()

        poses = self._poses(ctx)
        # race start from take-off height: a first gate close ahead and up high has its top bar above the camera's
        # view (never fully detected -> the racer heads for gate 2). Climb to race height first, then choose.
        if (self.passes == 0 and self.target_world is None and not self.course.closed and self.t_start is not None
                and t - self.t_start < config.GATE_START_CLIMB_S
                and (_cam_h(ctx) or ctx.state.height) < config.GATE_START_HEIGHT_CM - 10
                and not any(p.dist < 300 for _, p, _ in poses)):
            out.rc = (0, 0, 60, 0)
            out.status, out.color = "RACE START - climbing to race height", YELLOW
            return out
        # did the last 'pass' really go through? the same gate still AHEAD of us right after -> missed
        if (self.verify_until is not None and t < self.verify_until and self.last_passed_w is not None):
            for g, p, w in poses:
                if _near3(w, self.last_passed_w, 70) and p.along > 45 and p.source == "pnp":
                    self._unpass(ctx)
                    break
        chosen = self._choose(ctx, poses)
        self._remember_seen(ctx, poses, chosen[2] if chosen else None)
        if chosen is None:
            hold = self._holding_target(ctx)
            if hold == "coast":
                # detector dropout: keep flying the remembered gate, seen from where we are now
                p = self._predicted_pose(ctx)
                out.target_dist = p.dist
                out.overlay["gate_pose"] = p
                return self._approach(ctx, p, out)
            if hold == "back" and config.GATE_LOST_TO_ENTRY:
                rc = self._to_entry_rc(ctx)
                if rc is not None:
                    out.rc = rc
                    out.status, out.color = f"GATE {self.passes + 1} too close - to its entry point to see it", ORANGE
                    return out
            if hold == "back":
                # too close to see all of it (corners off-screen): back off slowly, looking where it is
                p = self._predicted_pose(ctx)
                ud = self.pid_ud(-p.vertical, ctx.dt)
                h = _cam_h(ctx) or ctx.state.height
                if (h <= config.MIN_ALTITUDE_CM and ud < 0) or (h >= config.MAX_ALTITUDE_CM - 20 and ud > 0):
                    ud = 0
                back = -20 if self._clear_behind(ctx) else 0      # reversing is blind: not into a known gate
                out.rc = (0, back, ud, self.pid_yaw(p.bearing, ctx.dt))
                out.status, out.color = f"GATE {self.passes + 1} too close - backing up to see it", ORANGE
                return out
            return self._no_gate(ctx, out)

        g, p, w = chosen
        prev = self.target_pose
        if (prev is not None and p.source == "pnp" and prev.source == "pnp" and t - self.last_seen < 0.5
                and np.linalg.norm(p.center - prev.center) < 0.3 * p.dist + 30):
            # smooth the gate pose over frames (far looks are noisy, close looks are good). Our own motion
            # between frames is small next to the noise at range, and close up the blend favours new data.
            k = clamp(1.0 - (p.dist - 120) / 500, 0.35, 1.0)
            ka = clamp(1.0 - (p.dist - 120) / 350, 0.2, 1.0)
            # the gate can't really turn 25+ deg between two frames: that's the face-on mirror ambiguity on noisy
            # corners (real race 10-22: psi -18 / +29 on alternate frames at 1.1 m -> yaw +-60, never lined up)
            cosj = float(np.dot(p.axis, prev.axis)) / max(np.linalg.norm(p.axis) * np.linalg.norm(prev.axis), 1e-9)
            if cosj < math.cos(math.radians(config.GATE_AXIS_JUMP_DEG)):
                ka = min(ka, config.GATE_AXIS_JUMP_K)
            p = GatePose(prev.center + k * (p.center - prev.center), prev.axis + ka * (p.axis - prev.axis),
                         p.err, "pnp")
        self._correct_odometry(ctx, g, p, w)
        if self.target_world is None or not _near3(w, self.target_world, config.GATE_MATCH_CM):
            self.below_votes = 0                              # new target: count afresh
        if p.dist < 400 and any(c is not None and float(np.linalg.norm(c[2][:2] - w[:2])) < 80
                                and 40 < float(w[2] - c[2][2]) < 130 and c[1].source == "pnp" for c in poses):
            self.below_votes = getattr(self, "below_votes", 0) + 1          # a gate right below it, this frame
        if self.state != "APPROACH":
            self.log(f"[gates] gate {self.passes + 1} acquired at {p.dist:.0f}cm ({p.source})")
        self.state = "APPROACH"
        self.local_scan = False
        self.target_world, self.target_id, self.target_pose, self.last_seen = w, g.track_id, p, t
        self.target_heading = self._axis_heading(ctx, p)
        out.target, out.target_dist = g, p.dist
        out.overlay["gate_pose"] = p
        return self._approach(ctx, p, out)

    def _gate_stacked(self, w):
        """Is the gate at `w` part of a ladder (another known gate right above / below it)?"""
        others = [s["pos"] for s in self.seen] + [g["pos"] for g in self.course.gates]
        return any(float(np.linalg.norm(np.asarray(o)[:2] - np.asarray(w)[:2])) < 80
                   and 40 < abs(float(o[2]) - float(w[2])) < 170 for o in others)

    def _detour(self, ctx, hint):
        """Flying to a remembered spot: does the straight line cross ANOTHER mapped gate's frame (lap 2 legs flown
        from memory - slalom: 'TO GATE 3 (map)' went straight through gate 2's frame)? -> a waypoint beside that
        frame (outer half-width + GATE_DETOUR_MARGIN_CM, on the side the line crosses), at the target's height.
        None = clear (or passing well over / under the frame)."""
        if not config.GATE_MAP_DETOUR or hint is None or not self.course.gates:
            return None
        p0 = np.array([ctx.odom.x, ctx.odom.y], float)
        p1 = np.asarray(hint[:2], float)
        seg = p1 - p0
        if float(np.linalg.norm(seg)) < 80:
            return None
        outer = config.GATE_OUTER_CM or 1.33 * config.GATE_OPENING_CM
        half = outer / 2 + config.GATE_DETOUR_MARGIN_CM
        cam_h = _cam_h(ctx) or ctx.state.height or 0.0
        tkey = (round(float(p1[0]) / 50), round(float(p1[1]) / 50))
        if getattr(self, "_detour_for", None) != tkey:      # a new leg: nothing rounded yet
            self._detour_for, self._detour_done = tkey, set()
        best = None
        for g in self.course.gates:
            c = np.asarray(g["pos"][:2], float)
            gkey = (round(float(c[0])), round(float(c[1])))
            if gkey in self._detour_done or np.linalg.norm(c - p1) < 80 or np.linalg.norm(c - p0) < 50:
                continue                                    # rounded already / the target itself / the gate we're at
            top = float(g["pos"][2]) + outer / 2 + 30
            bottom = float(g["pos"][2]) - outer / 2 - 30
            if (cam_h > top and float(hint[2]) > top) or (cam_h < bottom and float(hint[2]) < bottom):
                continue                                    # well over / under it
            a = math.radians(g.get("heading", 0.0))
            s = np.array([-math.sin(a), math.cos(a)])       # along the gate's frame (across its opening)
            den = seg[0] * s[1] - seg[1] * s[0]
            if abs(den) < 1e-6:
                continue                                    # flying parallel to its frame
            d = c - p0
            u = (d[0] * s[1] - d[1] * s[0]) / den           # where on our line we'd cross its plane (0..1)
            v = (d[0] * seg[1] - d[1] * seg[0]) / den       # ...and how far from its centre along the frame
            if 0.0 < u < 1.0 and abs(v) < half and (best is None or u < best[0]):
                best = (u, c, s, v, gkey, np.array([math.cos(a), math.sin(a)]))
        if best is None:
            return None
        _, c, s, v, gkey, n = best
        # beside the frame AND back on our side of its plane: a waypoint ON the plane line was reached by a path that
        # clipped the frame's edge on an angled approach (aigp procedural seed 2: 7 touches on gate 2)
        side_of_plane = 1.0 if float(np.dot(p0 - c, n)) >= 0 else -1.0
        wp = c + s * (1.0 if v >= 0 else -1.0) * (half + 20) + n * side_of_plane * config.GATE_DETOUR_BACK_CM
        if float(np.linalg.norm(wp - p0)) < 70:
            # at the waypoint: that frame is rounded (split-s seed 6 circled 40 cm from it trying to face it, 300 s)
            self._detour_done.add(gkey)
            return self._detour(ctx, hint)
        return np.array([wp[0], wp[1], float(hint[2])])

    def _lead_pose(self, ctx, p, lag):
        """The gate as it will look when a stick command sent NOW takes effect (Smith-style lead): our measured
        velocity and turn rate carried forward by the stick lag. Steering on the current view with the real Tello's
        lag overshot every correction (simulator with the lag emulated: 0/6 courses, frames clipped)."""
        h = math.radians(ctx.odom.heading)
        vx, vy = float(getattr(ctx.odom, "vx", 0.0)), float(getattr(ctx.odom, "vy", 0.0))
        v_f = vx * math.cos(h) + vy * math.sin(h)
        v_r = -vx * math.sin(h) + vy * math.cos(h)
        prev = getattr(self, "_lead_hd", None)
        rate = getattr(self, "_lead_rate", 0.0)
        if prev is not None and 0 < ctx.t - prev[0] < 0.5:
            d = (ctx.odom.heading - prev[1] + 180) % 360 - 180
            rate = 0.6 * rate + 0.4 * d / (ctx.t - prev[0])
        self._lead_hd, self._lead_rate = (ctx.t, ctx.odom.heading), rate
        a = math.radians(clamp(rate * lag, -35.0, 35.0))
        up = -config.VEL_SCALE_TO_CMS * float(getattr(ctx.state, "vgz", 0.0) or 0.0)   # vgz: + = down
        c = np.array(p.center, float)
        c[0] -= v_r * lag
        c[2] -= v_f * lag
        c[1] += up * lag                                                       # climbing: the gate drops in view
        ca, sa = math.cos(a), math.sin(a)
        rot = np.array([[ca, 0.0, -sa], [0.0, 1.0, 0.0], [sa, 0.0, ca]])     # we turn right -> it moves left
        q = GatePose(rot @ c, rot @ np.array(p.axis, float), p.err, p.source)
        q.fit4 = getattr(p, "fit4", None)
        return q

    def _approach(self, ctx, p, out):
        lag = _rc_lag(ctx)
        self._along_now = p.along                    # the commit's distance is measured from where we ARE
        if config.GATE_LAG_LEAD and lag > 0 and p.source in ("pnp", "box"):
            p = self._lead_pose(ctx, p, lag)
        along, lat, vert, psi = p.along, p.lateral, p.vertical, p.psi
        # yaw: look at the gate while far; turn onto its axis as we get close (gate must stay in view)
        w = clamp((220 - along) / 160, 0.0, 1.0) if p.source == "pnp" else 0.0
        yaw_err = (1 - w) * p.bearing + w * psi
        if abs(p.bearing) > 24:
            yaw_err = p.bearing
        yaw = self.pid_yaw(yaw_err, ctx.dt)
        ud = self._climb(ctx, vert, along)
        aligned = abs(lat) < self.lat_tol and abs(vert) < self.vert_tol and abs(psi) < 18
        if aligned:
            self.aligned_t = ctx.t
        # braking hard at speed swings the pitch, and one frame's gate height can jump 20+ cm: lined up a moment
        # ago and still nearly lined up counts (one noisy frame used to stop the drone dead in front of the gate)
        near = abs(lat) < 1.5 * self.lat_tol and abs(vert) < 1.8 * self.vert_tol and abs(psi) < 18
        held = near and ctx.t - getattr(self, "aligned_t", -9.0) < config.GATE_ALIGN_HOLD_S
        # the commit keeps correcting height + sideways on the way through, so a slightly-off line is fine to commit
        # on (within GATE_COMMIT_SLOP x the tolerance) - waiting to be perfect is what made it hesitate at the gate
        slop = config.GATE_COMMIT_SLOP
        close_enough = abs(lat) < slop * self.lat_tol and abs(vert) < slop * self.vert_tol \
            and abs(psi) < 18
        if _real_like(ctx) and config.GATE_REAL_VERT_STRICT:
            # real drone (0.5 s stick lag): the HEIGHT must be right and SETTLED before the blind commit - 10-28 real
            # gates: committed 13 cm high while still diving at full stick, the lag carried it into the frame
            v_ok = abs(vert) < self.vert_tol and abs(ud) <= config.GATE_COMMIT_MAX_UD
            # ...and SIDEWAYS: a guarded Tello is ~20 cm wide - a 55 cm gate leaves ~17 cm each side, and the lag adds
            # drift (10-28: commits 11-12 cm off centre crashed into the pole, 3-9 cm passed clean)
            v_ok = v_ok and abs(lat) < config.GATE_REAL_LAT_TOL_CM * self.size_k ** config.GATE_SIZE_TOL_EXP
            aligned, held, close_enough = aligned and v_ok, held and v_ok, close_enough and v_ok
        if p.source == "pnp" and along < self.commit_cm and (aligned or held or close_enough):
            self._commit(ctx, p)
            return self._commit_tick(ctx, out)
        # sideways: get onto the centre line FAST (the quad is holonomic) but able to brake onto it without
        # overshoot; gentle once close.  forward: as fast as lets us be lined up exactly when we reach the commit
        # point (time-to-align), and able to brake to commit speed.  (the old law crawled ~45 cm/s whenever the
        # next gate was well off to the side - most of every lap)
        # (big gates only: on the 60 cm gates the curve cost grand prix 12 / slalom / ladder mixes - lab 39/48 vs 45/48)
        if config.GATE_APEX_PURSUIT and p.source == "pnp" and self.size_k >= config.GATE_APEX_MIN_K:
            rc = self._apex_rc(ctx, p, ud, yaw)
            if rc is not None:
                out.rc = rc
                out.status, out.color = f"GATE {self.passes + 1}  {along:.0f}cm  lat{lat:+.0f} - apex line", YELLOW
                return out
        room = along - self.commit_cm
        cap = min(self.v_cruise, config.TELLO_MAX_CMS)
        lat_a = abs(lat)
        # far poses are noisy (the side offset can swing metres between frames at 5-6 m): full sideways speed
        # only once the pose is good, gentle beyond GATE_FAST_LAT_FAR_CM (and before the course is known)
        near_k = clamp((self.fast_lat_far - p.dist) / 150.0, 0.0, 1.0)
        cap_lat = config.GATE_LAT_MAX_CMS + max(0.0, cap - config.GATE_LAT_MAX_CMS) * near_k
        v_lat_mag = min(config.GATE_LAT_GAIN * lat_a, math.sqrt(2 * config.GATE_LAT_BRAKE_CMS2 * lat_a), cap_lat)
        if along < self.commit_cm * 1.5:
            v_lat_mag = min(v_lat_mag, config.GATE_LAT_MAX_CMS)
        v_lat = -math.copysign(v_lat_mag, lat)
        # time to be lined up well enough to COMMIT (the commit corrects the rest on the way through - planning to
        # be within half the tolerance slowed every approach with a few cm of error)
        t_fix = 1.6 * max(lat_a - 0.9 * self.lat_tol, 0.0) / max(v_lat_mag, 1.0) \
            + max(abs(vert) - 0.9 * self.vert_tol, 0.0) / config.GATE_CLIMB_CMS \
            + max(0.0, abs(psi) - 12) / 40.0
        v_al = cap if t_fix < 1e-3 else max(room / t_fix, 0.25 * self.v_commit)
        v_al = min(v_al, cap, math.sqrt(max(0.0, 2 * config.GATE_BRAKE_CMS2 * max(room, 0.0))) + self.v_commit)
        if math.hypot(v_al, v_lat) > cap:                     # total speed <= cruise; sideways has priority
            v_al = min(v_al, math.sqrt(max(cap * cap - v_lat * v_lat, 0.0)))
        if along < self.commit_cm * 1.2 and not (aligned or held or close_enough):
            # close and not lined up yet. The old rule stopped dead (or reversed) until lined up - the hesitation in
            # front of every gate at a new height. Now it keeps rolling at a reduced speed while the climb / sideways
            # controllers finish the job; only a GROSS miss this close backs off.
            off = max(abs(lat) / self.lat_tol, abs(vert) / self.vert_tol)
            if off > config.GATE_GROSS_OFF and along < self.commit_cm * 0.7:
                v_al = -25.0
            else:
                v_al = min(v_al, self.v_commit * clamp(1.6 - 0.35 * off, 0.45, 1.0))
        if p.source != "pnp":
            v_lat = 0.0
            v_al = min(v_al, self.v_commit)
        vec = v_al * p.axis + v_lat * p.right                 # desired velocity in the level camera frame
        lr, fb = self._to_rc(vec[2], vec[0])
        out.rc = (lr, fb, ud, yaw)
        out.status = (f"GATE {self.passes + 1}  {along:.0f}cm  lat{lat:+.0f} v{vert:+.0f} psi{psi:+.0f}"
                      if p.source == "pnp" else f"GATE {self.passes + 1} (box only) {p.dist:.0f}cm")
        out.color = GREEN if aligned else YELLOW
        return out

    def _apex_rc(self, ctx, p, ud, yaw):
        """Far off the gate's centre line (AI-GP chicane: 7 m sideways, 6 m out): curve ONTO the line at cruise speed -
        pure pursuit of a point a lookahead ahead of us on the gate axis (never closer to the gate than 1.3 x the
        commit distance), so the drone arrives on the line, already pointing through, without stopping. The old
        law crawled sideways at 45 cm/s for 15 s per leg. None = near the line (the normal approach law takes it)."""
        k = self.size_k
        if (abs(p.lateral) < config.GATE_APEX_LAT_CM * k ** config.GATE_SIZE_TOL_EXP
                or p.along < 1.5 * self.commit_cm or p.dist > self.fast_lat_far + 150):
            return None
        ld = config.GATE_APEX_LOOKAHEAD_CM * math.sqrt(k)
        a_t = max(p.along - ld, 1.3 * self.commit_cm)
        tgt = p.center - a_t * p.axis
        d = np.array([tgt[0], tgt[2]])                          # (right, forward) in the level camera frame
        n = float(np.linalg.norm(d))
        if n < 1.0:
            return None
        d /= n
        ax = np.array([p.axis[0], p.axis[2]])
        sin_a = abs(float(d[0] * ax[1] - d[1] * ax[0]))         # still to turn onto the axis
        cap = min(self.v_cruise, config.TELLO_MAX_CMS)
        v = min(cap, math.sqrt(2 * config.GATE_BRAKE_CMS2 * max(n + a_t - self.commit_cm, 0.0)) + self.v_commit,
                math.sqrt(config.GATE_APEX_ACC_CMS2 * max(n, ld) / max(2 * sin_a, 1e-3)))
        lr, fb = self._to_rc(v * d[1], v * d[0])
        return lr, fb, ud, yaw

    @property
    def fast_lat_far(self):
        return config.GATE_FAST_LAT_FAR_CM * self.size_k ** config.GATE_SIZE_FAR_EXP

    def _climb(self, ctx, vert, along):
        """Vertical stick onto the gate's centre height: PID, plus a feed-forward that spreads the height change
        over the time left before the gate - a gate 50 cm higher than the last one is matched BEFORE the commit
        point (the PID alone climbed ~20 cm/s, arrived low and the racer stopped in front of the gate to wait)."""
        ud = self.pid_ud(-vert, ctx.dt)
        v = max(ctx.odom.forward_speed(), 30.0)
        t_left = max(along - 1.1 * self.commit_cm, 0.0) / v       # level BY the commit point
        vz = clamp(-vert / max(t_left, 0.45), -config.GATE_CLIMB_CMS, config.GATE_CLIMB_CMS)
        ff = vz / config.RC_MAX_VZ_CMS * 100.0
        if ff * ud >= 0 and abs(ff) > abs(ud):
            ud = ff
        ud = clamp(ud, -80, 80)
        h = _cam_h(ctx) or ctx.state.height
        if (h <= config.MIN_ALTITUDE_CM and ud < 0) or (h >= config.MAX_ALTITUDE_CM - 20 and ud > 0):
            ud = 0
        return ud

    def _commit_correction(self, ctx):
        """While flying through blind: keep pulling onto the gate's centre line (sideways) and centre height, from
        odometry + the height sensor (the gate is out of view). Returns (lr, ud) rc corrections."""
        tw = self.target_world
        if tw is None or not config.GATE_COMMIT_CORRECT:
            return 0.0, 0.0
        hg = math.radians(getattr(self, "commit_heading", ctx.odom.heading))
        side = np.array([-math.sin(hg), math.cos(hg)])
        lat = float((np.array([ctx.odom.x, ctx.odom.y]) - tw[:2]) @ side)
        dz = (_cam_h(ctx) or ctx.state.height) - float(tw[2])
        lag = _rc_lag(ctx)
        v_lat = 0.0
        if config.GATE_LAG_LEAD and lag > 0:
            # where we'll be when these sticks act: the descent / drift already under way carries on for the lag
            # (emulated 0.3 s lag: still sinking from the approach, it went under gate 5's opening onto the bar)
            v = np.array([float(getattr(ctx.odom, "vx", 0.0)), float(getattr(ctx.odom, "vy", 0.0))])
            v_lat = float(v @ side)
            lat += v_lat * lag
            dz += -float(getattr(ctx.state, "vgz", 0.0) or 0.0) * config.VEL_SCALE_TO_CMS * lag
        # aligned within the tolerance at commit: a big height error now is a sensor glitch (ToF reading the bottom
        # bar, baro drift), not the truth - never climb / dive hard inside a 55 cm opening on it
        dz = clamp(dz, -config.GATE_COMMIT_DZ_MAX_CM, config.GATE_COMMIT_DZ_MAX_CM)
        # (with stick lag: brake the sideways slide already under way too - lag 0.3, slalom seed 5 slid 29 cm/s past
        # the centre line at the commit and clipped gate 3 16 cm off)
        v_side = clamp(-1.6 * lat - config.GATE_COMMIT_LAT_KD * v_lat, -40.0, 40.0)
        lr = v_side * math.cos(hg - math.radians(ctx.odom.heading)) * 100.0 / config.RC_MAX_SPEED_CMS
        # (and the climb / descent still under way - lag 0.3, grand prix 12 seed 9: still sinking toward a low gate
        # at the commit, it caught the bottom bar 22 cm under the centre)
        v_up = (-float(getattr(ctx.state, "vgz", 0.0) or 0.0) * config.VEL_SCALE_TO_CMS
                if (config.GATE_LAG_LEAD and lag > 0) else 0.0)
        if config.GATE_COMMIT_VERT_DOWN_ONLY:
            v_up = min(v_up, 0.0)                     # only a SINK is braked (ladders need their climbs)
        if v_up and self._gate_stacked(tw):
            v_up = 0.0                                # a LADDER gate: its climbs / dives are the manoeuvre - no brake
        ud = clamp(-2.0 * dz - config.GATE_COMMIT_VERT_KD * v_up, -config.GATE_CLIMB_CMS, config.GATE_CLIMB_CMS) \
            / config.RC_MAX_VZ_CMS * 100.0
        return lr, ud

    def _commit(self, ctx, p):
        extra = config.GATE_COMMIT_EXTRA_CM
        if self.target_world is not None:
            # next gate close behind this one (tight slalom, 1.8 m spacing): overshoot less, so there's room to curve
            # onto its line instead of flying past it
            # (slalom-like only: same level and well off to the side of our line - not the gate above / below in a
            # ladder (that manoeuvre needs the full overshoot) nor one straight on (grand prix: 6/6 -> 4/6 with it))
            hd = math.radians(ctx.odom.heading)
            u = np.array([math.cos(hd), math.sin(hd)])
            close = [s for s in self.seen if not _near3(s["pos"], self.target_world, 120)
                     and float(np.linalg.norm(s["pos"][:2] - self.target_world[:2])) < config.GATE_TIGHT_NEXT_CM
                     and abs(float(s["pos"][2] - self.target_world[2])) < config.GATE_STACK_DZ_CM
                     and abs(u[0] * float(s["pos"][1] - self.target_world[1])
                             - u[1] * float(s["pos"][0] - self.target_world[0])) > 100]
            if close:
                extra = config.GATE_COMMIT_EXTRA_TIGHT_CM
        if config.GATE_FINISH_RUNOUT_K and self._final_gate_next():
            # the FINISH gate: the race director lands as soon as it counts - right behind a big frame the landing
            # drift came down onto its bottom bar (AI-GP procedural: 4 of 6 runs touched the last gate while landing,
            # ~1 m past it). Run out clear of the frame first (nothing comes after it to curve for).
            outer = config.GATE_OUTER_CM or 1.33 * config.GATE_OPENING_CM
            extra = max(extra, config.GATE_FINISH_RUNOUT_K * outer)
        along_now = getattr(self, "_along_now", None)
        along_now = p.along if along_now is None else along_now
        self._along_now = None
        self.commit_dist = along_now + extra
        vec = self.v_commit * p.axis + clamp(-config.GATE_LAT_GAIN * p.lateral, -25, 25) * p.right
        self.commit_v = self._to_rc(vec[2], vec[0])
        q = max(abs(p.lateral) / self.lat_tol, abs(p.vertical) / self.vert_tol)
        if _real_like(ctx) and self.commit_v[1] > 0 and q <= config.REAL_PUNCH_MAX_Q:
            # PUNCH it: real race 10-22, fb 75 from a near-hover reached only 33-50 cm/s after 1.5 s (lag + slow spin-
            # up) - committed gates get full forward stick on the real Tello (it saturates ~140 cm/s anyway)
            self.commit_v = (self.commit_v[0], max(self.commit_v[1], config.REAL_COMMIT_MIN_RC))
        self.commit_lr_axis = self._to_rc(0.0, self.v_commit * p.axis[0])[0]   # crab along a slanted axis
        self.commit_s = 1.6 * self.commit_dist / max(self.v_commit, 1.0) + _rc_lag(ctx) \
            + (config.REAL_COMMIT_EXTRA_S if getattr(ctx, "real", False) else 0.0)
        self.commit_travel = 0.0
        self.state, self.t_state = "COMMIT", ctx.t
        self.commit_heading = self._axis_heading(ctx, p)
        self.commit_quality = max(abs(p.lateral) / self.lat_tol, abs(p.vertical) / self.vert_tol)
        self.commit_plane = along_now
        self.commit_log = getattr(self, "commit_log", [])
        self.commit_log.append({"gate": self.passes + 1, "lat": round(p.lateral), "vert": round(p.vertical),
                                "v_peak": 0.0})
        self.log(f"[gates] COMMIT gate {self.passes + 1}: {self.commit_dist:.0f}cm at {self.v_commit:.0f}cm/s "
                 f"(lat {p.lateral:+.0f} vert {p.vertical:+.0f} psi {p.psi:+.0f})")

    def _final_gate_next(self):
        """Is the gate being committed through the race's LAST one (point to point: the max_gates-th; a loop: gate 1
        of the known course on the last lap)?"""
        if self.max_gates and self.passes + 1 >= self.max_gates:
            return True
        c = self.course
        if self.laps and c.closed and c.order and self.lap + 1 >= self.laps and self.target_world is not None:
            return c.match(self.target_world) == c.order[0]
        return False

    def _commit_tick(self, ctx, out):
        el = ctx.t - self.t_state
        self.commit_travel += max(0.0, ctx.odom.forward_speed()) * ctx.dt
        if getattr(self, "commit_log", None):
            c = self.commit_log[-1]
            c["v_peak"] = max(c["v_peak"], float(getattr(ctx.odom, "speed", 0.0) or 0.0))
        lr, fb = self.commit_v
        yaw = 0.0
        # racing line: once through the gate plane, start turning toward the next mapped gate
        nxt = self.course.next_after(self.course.match(self.target_world)) \
            if (self.course.closed and self.target_world is not None) else None
        # (real drone: + the distance covered during the stick lag - 10-28 real gates: the exit turn started 15 cm past
        # the plane, landed 0.5 s later with the drone still in the frame, the guards clipped it and it fell)
        clear = 15.0 + (_rc_lag(ctx) * self.v_commit if _real_like(ctx) and config.GATE_EXIT_LAG_CLEAR else 0.0)
        through = self.commit_travel > getattr(self, "commit_plane", 0) + clear
        if nxt is not None and through:
            _, _, brg = self._rel(ctx, self.course.gates[nxt]["pos"])
            yaw = clamp(1.2 * brg, -45, 45)
        elif through and not self.course.closed:
            # unknown course: already turn toward the next gate we saw on the way in, so it is in view
            # (not cut off at the image edge) when the search starts - a sharp turn costs no extra time
            ns = self._nearest_seen(ctx, exclude=self.target_world)
            if ns is not None:
                _, _, brg = self._rel(ctx, ns["pos"])
                yaw = clamp(1.2 * brg, -45, 45)
        ud = 0.0
        if not through and config.GATE_COMMIT_CORRECT:
            c_lr, ud = self._commit_correction(ctx)
            lr = clamp(getattr(self, "commit_lr_axis", 0.0) + c_lr, -60, 60)
            if config.GATE_COMMIT_YAW_HOLD and _rc_lag(ctx) > 0:
                # hold the gate's heading through it: with stick lag the turn that lined us up carries on into the
                # commit (lag 0.3, grand prix 12 seed 6: +5 deg -> 15 cm sideways onto gate 5's side frame)
                dh = (getattr(self, "commit_heading", ctx.odom.heading) - ctx.odom.heading + 180) % 360 - 180
                yaw = clamp(config.GATE_COMMIT_YAW_HOLD * dh, -30, 30)
        out.rc = (lr, fb, ud, yaw)
        out.status, out.color = f"COMMIT THROUGH GATE {self.passes + 1}", MAGENTA
        # clipped the frame? (A2RL 2026: the AI lost the final by clipping a gate and not recovering)
        # Real Tello: the sticks act ~0.6-0.9 s late and velocity comes in 10 cm/s steps - race 2026-10-22 called
        # EVERY commit "stalled" 0.75 s in, before the drone had even tilted, backed off, slowed a level, repeated
        lag = _rc_lag(ctx)
        grace = config.REAL_STALL_GRACE_S if getattr(ctx, "real", False) else lag
        slow = 0.25 * self.v_commit
        if _real_like(ctx):
            slow = min(slow, config.REAL_STALL_CMS)
        if el > 0.45 + grace and ctx.odom.measured and ctx.odom.speed < slow:
            self.stall_t = getattr(self, "stall_t", 0.0) + ctx.dt
        else:
            self.stall_t = 0.0
        if self.stall_t > 0.3:
            self.stall_t = 0.0
            return self._recover(ctx, out, "stalled in the gate (clipped the frame?)")
        done_dist = self.commit_travel >= self.commit_dist
        if not done_dist and el >= self.commit_s and lag > 0 and ctx.odom.measured \
                and self.commit_travel < 0.6 * getattr(self, "commit_plane", 0.0):
            # timed out well short of the gate plane: it was NOT flown (counting it = a missed gate = DQ)
            return self._recover(ctx, out, f"commit timed out {self.commit_travel:.0f} cm in - not through yet")
        if done_dist or el >= self.commit_s:
            self._passed(ctx)
        return out

    def on_blocked(self, ctx):
        """FlightCore's blocked-motion guard fired mid-race: back off and re-approach the same gate (RECOVER)."""
        if self.state == "STACK":                    # pressed against a frame mid-manoeuvre: drop it, back off, look
            self.stack = None
            self.expect_w = None
        if self.state in ("APPROACH", "SEARCH", "COMMIT", "STACK"):
            self._recover(ctx, BrainOutput(), "commanded motion but not moving")

    def _lesson(self, ctx, kind, why=""):
        """Remember a mistake with the situation it happened in (TRAINING_PLAN phase 2)."""
        p = self.target_pose
        t0 = getattr(self, "t_start", None)
        self.lessons = getattr(self, "lessons", [])
        self.lessons.append({
            "t": round(ctx.t - t0, 2) if t0 is not None else None, "kind": kind, "why": why,
            "gate": self.passes + 1, "state": self.state, "speed": self.speed,
            "dist": round(p.dist) if p is not None else None,
            "lat": round(p.lateral) if p is not None else None,
            "vert": round(p.vertical) if p is not None else None,
            "psi": round(p.psi) if p is not None else None,
            "v": round(float(getattr(ctx.odom, "speed", 0.0) or 0.0)),
            "travel": round(getattr(self, "commit_travel", 0.0)) if self.state == "COMMIT" else None,
            "real": bool(getattr(ctx, "real", False)), "lag": round(_rc_lag(ctx), 2),
            # where it happened (odometry frame) - the 3D map marks it
            "x": round(float(ctx.odom.x)), "y": round(float(ctx.odom.y)),
            "z": round(float(_cam_h(ctx) or ctx.state.height or 0.0))})

    def _recover(self, ctx, out, why):
        """Clip / miss: back off, slow down a level, and fly the SAME gate again."""
        self.log(f"[gates] RECOVER: {why} - backing off and retrying gate {self.passes + 1}")
        self.recoveries = getattr(self, "recoveries", 0) + 1
        kind = ("stall" if why.startswith("stalled") else "blocked" if why.startswith("commanded motion")
                else "timeout" if why.startswith("commit timed out") else "recover")
        self._lesson(ctx, kind, why)
        # (real Tello: never below REAL_MIN_SPEED_LEVEL - at level 1 a 35 cm/s commit is mostly stick dead band and
        # lag; the 10-22 race crawled at 10-15 cm/s and still "stalled")
        floor = config.REAL_MIN_SPEED_LEVEL if _real_like(ctx) else 1
        if config.GATE_ADAPTIVE_SPEED and self.speed > floor:
            self.set_speed(-1)
        self.state, self.t_state = "RECOVER", ctx.t
        out.rc = (0, -30, 10, 0)
        out.status, out.color = "RECOVER - backing off", ORANGE
        return out

    def _unpass(self, ctx):
        """The gate we just 'passed' is still in front of us: we went around / bounced off it. Undo + retry."""
        w = self.last_passed_w
        self.passes = max(0, self.passes - 1)
        self.passed_world = [(p, pt) for p, pt in self.passed_world if not _near3(p, w, 70)]
        if not self.course.closed and self.course.order and self.course.order[-1] == self.last_gate:
            self.course.order.pop()
        self.target_world, self.verify_until = w.copy(), None
        self.last_gate = self.course.order[-1] if self.course.order else None
        self.log(f"[gates] MISSED gate {self.passes + 1} (still ahead) - retrying")
        self._lesson(ctx, "missed", "went around / bounced off it")
        if config.GATE_ADAPTIVE_SPEED and self.speed > 1:
            self.set_speed(-1)
        self.state, self.t_state = "APPROACH", ctx.t

    def _passed(self, ctx):
        t = ctx.t
        self.passes += 1
        w = self.target_world if self.target_world is not None else np.array([ctx.odom.x, ctx.odom.y, 0.0])
        self.last_passed_w = w.copy()
        self.verify_until = t + config.GATE_VERIFY_S
        gid = self.target_id if (self.target_id is not None and 0 <= self.target_id < 1000) else None
        idx, lap = self.course.register(w, getattr(self, "commit_heading", ctx.odom.heading), gid,
                                        travelled=getattr(ctx.odom, "travelled", None),
                                        allow_close=not self._gate1_ahead(ctx))
        corr = self.course.correction
        if corr is not None:
            # loop closed: put ourselves (and everything remembered) back onto the map
            ctx.odom.nudge(corr[0], corr[1])
            w = w + corr
            self.last_passed_w = w.copy()
            self.passed_world = [(p + corr, pt) for p, pt in self.passed_world]
            for s in self.seen:
                s["pos"] = s["pos"] + corr
            self.log(f"[gates] loop closed - {math.hypot(corr[0], corr[1]):.0f}cm odometry drift corrected")
        self.passed_world.append((w.copy(), t))
        if not hasattr(self, "passed_meta") or (lap and self.course.closed):
            self.passed_meta = []
        self.passed_meta.append((w.copy(), getattr(self, "commit_heading", ctx.odom.heading),
                                 getattr(ctx.odom, "travelled", None)))
        here = np.array([ctx.odom.x, ctx.odom.y])
        # forget anything remembered around the gate we just flew through (long-range sightings of it
        # can be ~1 m off and would otherwise look like another gate right next to us)
        fk = config.GATE_PASS_FORGET_K
        self.seen = [s for s in self.seen                  # (a gate ABOVE / BELOW in a stack is kept)
                     if not _near3(s["pos"], w, 150)
                     and not (np.linalg.norm(s["pos"][:2] - here) < 120 and _same_level(s["pos"], w))
                     and not (fk and _near3(s["pos"], w, fk * s["near"]))]
        self.hint_watch = 0.0
        split = t - self.split_t if self.split_t is not None else None
        self.split_t = t
        if lap:
            lt = t - self.lap_t0 if self.lap_t0 is not None else None
            self.lap += 1
            if lt is not None:
                self.lap_times.append(lt)
            self.passed_world = [(w.copy(), t)]
            self.log(f"[gates] LAP {self.lap} " + (f"{lt:.2f}s" if lt else "") +
                     f"  ({len(self.course.gates)} gates mapped)")
        if self.lap_t0 is None or lap:
            self.lap_t0 = t
        self.log(f"[gates] gate {self.passes} done (course gate {idx + 1})" + (f" split {split:.2f}s" if split else ""))
        self.last_gate = idx
        self.target_world = self.target_id = self.target_pose = None
        self.pid_yaw.reset()
        self.search_heading = ctx.odom.heading
        self.sweep = 0
        self.scan_done = False
        self.explore_i = 0
        # speed vs reliability (time only counts if every gate is passed): clean pass -> faster
        if config.GATE_ADAPTIVE_SPEED and getattr(self, "commit_quality", 9) < 0.5 \
                and self.speed < config.GATE_MAX_AUTO_LEVEL:
            self.clean_streak = getattr(self, "clean_streak", 0) + 1
            if self.clean_streak >= 2:
                self.clean_streak = 0
                self.set_speed(+1)
        else:
            self.clean_streak = 0
        done = (self.max_gates and self.passes >= self.max_gates) or (self.laps and self.lap >= self.laps)
        self.state, self.t_state = ("DONE" if done else "SEARCH"), t
        self.expect_w = None
        if not done:
            self._plan_stack(ctx, w)                           # ladder: next gate right below this one?
        if done:
            self.log(f"[gates] race finished: {self.passes} gates" +
                     (f", laps {', '.join(f'{x:.2f}' for x in self.lap_times)}s" if self.lap_times else ""))

    # ------------------------------------------------ stacked ladders
    def _plan_stack(self, ctx, w):
        """Just flew a gate with another one RIGHT BELOW it that comes next (course brief, or - no brief - a gate
        remembered right under it): plan the way down to it.
          zigzag (next flown the opposite way): drop to its level and U-turn on the far side, facing it
          helix  (next flown the SAME way): circle round the OUTSIDE of the stack, dropping a level, back to the
                 near side, facing it"""
        self.expect_w = None
        brief = getattr(self, "brief", None)
        below, same = False, False
        if brief:
            k = (self.passes - 1) % len(brief)
            if brief[k].get("below") and k + 1 < len(brief):
                below, same = True, brief[k + 1]["dir"] == brief[k]["dir"]
        under = [s["pos"] for s in self.seen
                 if float(np.linalg.norm(s["pos"][:2] - w[:2])) < 80 and 40 < float(w[2] - s["pos"][2]) < 130]
        if (not below and brief is None and config.GATE_LADDER_TOP_FIRST
                and getattr(self, "below_votes", 0) >= config.GATE_LADDER_VOTES):
            # no brief: only a gate seen RIGHT BELOW the target in the same frames, again and again, makes it a
            # ladder (a stale far sighting of the gate itself, 40 cm off in height, once sent it on a phantom U-turn)
            # no brief: the ladder style the course uses (set it for the race - the camera can't tell which way the
            # lower gate must be flown): "zigzag" = U-turn back through it, "helix" = round the outside, same way
            below, same = True, config.LADDER_STYLE_UNKNOWN == "helix"
        if not below:
            return False
        # ONE level down: a remembered sighting is used only if it sits about one level below (the highest one
        # under us can be two levels down when the next one wasn't seen - 70 cm off)
        bw = w - np.array([0.0, 0.0, config.GATE_STACK_PITCH_CM])
        one = [p for p in under if abs(float(p[2] - bw[2])) < 30]
        if one:
            bw = max(one, key=lambda p: p[2]).copy()
            bw[:2] = w[:2]                                     # same floor spot as the gate we just flew (exact)
        h = math.radians(getattr(self, "commit_heading", ctx.odom.heading))
        a = np.array([math.cos(h), math.sin(h), 0.0])
        side = np.array([-math.sin(h), math.cos(h), 0.0])
        # circle on the side with fewer known gates near it
        crowd = [sum(1 for g in self.course.gates if np.linalg.norm(g["pos"][:2] - (bw + s * 200 * side)[:2]) < 220)
                 for s in (1, -1)]
        sd = side * (1 if crowd[0] <= crowd[1] else -1)
        mid = np.array([0.0, 0.0, 0.5 * (w[2] + bw[2])])
        if same:
            r = config.GATE_STACK_CIRCLE_CM
            wps = [bw + a * 110 + sd * r + (mid - [0, 0, bw[2]]), bw + sd * (r + 15),
                   bw - a * config.GATE_STACK_ENTRY_CM]
            for p in wps[1:]:
                p[2] = bw[2]
            head = math.degrees(h)
        else:
            e = bw + a * config.GATE_STACK_ENTRY_CM
            wps = [e]
            head = math.degrees(h) + 180.0
        self.stack = {"wps": wps, "i": 0, "head": (head + 180) % 360 - 180, "below": bw, "t0": ctx.t, "same": same}
        self.state, self.t_state = "STACK", ctx.t
        self.log(f"[gates] LADDER: gate {self.passes + 1} is right below - "
                 + ("circling the outside of the stack, same direction" if same else "U-turn down, back through it"))
        return True

    def _crossed_expected(self, ctx):
        """Flew through the EXPECTED gate (ladder: the one below) while still looking for it - e.g. hunting for it up
        close - count it (it used to go uncounted: the racer then fought the frame guard there, back and forth)."""
        hd = getattr(self, "expect_head", None)
        if hd is None:
            return False
        e = self.expect_w
        a = np.array([math.cos(math.radians(hd)), math.sin(math.radians(hd))])
        side = np.array([-a[1], a[0]])
        rel = np.array([ctx.odom.x - e[0], ctx.odom.y - e[1]])
        s = float(rel @ a)
        prev, self._exp_side = getattr(self, "_exp_side", None), s
        if prev is None or not (prev < 0 <= s):
            return False
        half = (gate_opening()[1] or gate_opening()[0]) / 2 + 20
        if abs(float(rel @ side)) > half or abs((_cam_h(ctx) or ctx.state.height) - float(e[2])) > half:
            return False
        self.log(f"[gates] flew through gate {self.passes + 1} while looking for it - counted")
        self.target_world, self.target_id, self.commit_heading = e.copy(), None, hd
        self.expect_head = None
        self._passed(ctx)
        return True

    def _plan_detour(self, ctx):
        """The frame guard keeps stopping us at a gate's frame on the way to the target: fly AROUND that gate -
        beside its frame on our side, then past its plane - and face the target again (split-S home leg: the line
        to the home gate ran through the low gate's frame; backing off and retrying the same line looped forever)."""
        gbk = getattr(self, "guard_block", None)
        if gbk is None or self.target_world is None:
            return False
        c, n, side, lat_now, s, gz = gbk
        tw = self.target_world
        sgn = 1.0 if lat_now >= 0 else -1.0
        r = config.GATE_OPENING_CM / 2 + 10 + config.GATE_DETOUR_CLEAR_CM
        z = float(tw[2])
        w1 = np.array([*(c + side * sgn * r + n * math.copysign(60.0, s)), z])
        w2 = np.array([*(c + side * sgn * r - n * math.copysign(90.0, s)), z])
        head = math.degrees(math.atan2(tw[1] - w2[1], tw[0] - w2[0]))
        self.stack = {"wps": [w1, w2], "i": 0, "head": head, "below": tw.copy(), "t0": ctx.t, "same": None}
        self.state, self.t_state = "STACK", ctx.t
        self.guard_block = None
        self.target_world = self.target_id = self.target_pose = None
        self.log(f"[gates] DETOUR round a gate's frame to reach gate {self.passes + 1}")
        return True

    def _stack_tick(self, ctx, out):
        st = self.stack
        cam_h = _cam_h(ctx) or ctx.state.height
        if st is None or ctx.t - st["t0"] > config.GATE_STACK_TIMEOUT_S:
            self.stack, self.state, self.t_state = None, "SEARCH", ctx.t
            return self._no_gate(ctx, out)
        if st["i"] < len(st["wps"]):
            wp = st["wps"][st["i"]]
            f, r, brg = self._rel(ctx, wp)
            dist = math.hypot(f, r)
            if dist < 40 and abs(cam_h - wp[2]) < 30:
                st["i"] += 1
            v = min(self.v_cruise, 0.9 * dist + 25)          # holonomic: fly at it while the nose turns to it
            lr, fb = self._to_rc(v * math.cos(math.radians(brg)), v * math.sin(math.radians(brg)))
            ud = clamp((wp[2] - cam_h) * 1.4, -config.GATE_CLIMB_CMS, config.GATE_CLIMB_CMS) / config.RC_MAX_VZ_CMS * 100
            out.rc = (lr, fb, ud, clamp(1.6 * brg, -60, 60) if abs(brg) > 3 else 0.0)
            what = "DETOUR round a frame" if st["same"] is None else \
                ("LADDER: circling the stack" if st["same"] else "LADDER: U-turn down")
            out.status = f"{what} to gate {self.passes + 1} ({st['i'] + 1}/{len(st['wps'])})"
        else:
            err = (st["head"] - ctx.odom.heading + 180) % 360 - 180
            ud = clamp((st["below"][2] - cam_h) * 1.4, -config.GATE_CLIMB_CMS, config.GATE_CLIMB_CMS) \
                / config.RC_MAX_VZ_CMS * 100
            out.rc = (0, 0, ud, clamp(1.6 * err, -60, 60))
            out.status = f"LADDER: facing gate {self.passes + 1}"
            if abs(err) < 12:
                self.expect_w, self.expect_t = st["below"], ctx.t
                self.expect_head = st["head"]                  # its fly-through direction (crossing check)
                self._exp_side = None
                self.stack = None
                self.state, self.t_state = "SEARCH", ctx.t
                self.search_heading, self.sweep = ctx.odom.heading, 0
        out.color = MAGENTA
        return out

    def _vantage(self, ctx):
        """Next lookout point when a full look round found no gate: around the gate just flown (its frame: forward
        along its axis, sideways), at mid height. A split-S's next gate sits beside the last one facing back - seen
        EDGE-ON from where we turned, so no amount of spinning there finds it. Arrived -> look round again."""
        pts = config.GATE_EXPLORE_POINTS
        i = getattr(self, "explore_i", 0)
        if i >= len(pts) or self.last_passed_w is None:
            return None
        hg = math.radians(self.course.gates[self.last_gate]["heading"] if self.last_gate is not None
                          else ctx.odom.heading)
        f, s = pts[i]
        p = self.last_passed_w + np.array([f * math.cos(hg) - s * math.sin(hg), f * math.sin(hg) + s * math.cos(hg), 0.0])
        p[2] = config.GATE_EXPLORE_HEIGHT_CM
        if math.hypot(p[0] - ctx.odom.x, p[1] - ctx.odom.y) < 50:
            self.explore_i = i + 1
            self.sweep, self.spin_acc, self.spin_last = 2, 0.0, ctx.odom.heading
            self.log(f"[gates] lookout {i + 1}: looking round for gate {self.passes + 1}")
            return None
        return p

    def _gate1_ahead(self, ctx):
        """Loop not closed yet and a gate just like GATE 1 (same height, same axis) is still in view AHEAD: the gate
        we're flying through now can't be gate 1 (grand prix: the last gate sits 3.6 m before gate 1, same way, and
        the drift-sized closing radius took it for gate 1 - a lap early)."""
        c = self.course
        if c.closed or len(c.order) < 3:
            return False
        g0 = c.gates[c.order[0]]
        here = self.target_world if self.target_world is not None else np.array([ctx.odom.x, ctx.odom.y, 0.0])
        d_here = float(np.linalg.norm(here[:2] - g0["pos"][:2]))
        for g, p, w2 in self._poses(ctx):
            if p.along < 120 or p.source != "pnp":
                continue
            ax = self._axis_heading(ctx, p)
            # only a BETTER gate-1 candidate vetoes: nearer gate 1's mapped spot than the gate flown now (a parallel
            # gate across the loop at a similar height used to block the real closure - laps never counted)
            if (_same_level(w2, g0["pos"]) and abs((ax - g0["heading"] + 90) % 180 - 90) < 30
                    and float(np.linalg.norm(w2[:2] - g0["pos"][:2])) < 0.7 * d_here):
                return True
        return False

    def _no_gate(self, ctx, out):
        t = ctx.t
        if self.state == "APPROACH" and self.target_pose is not None and t - self.last_seen < 0.6:
            p = self.target_pose
            aligned = abs(p.lateral) < self.lat_tol * 1.3 and abs(p.vertical) < self.vert_tol * 1.3
            if p.source == "pnp" and p.along < self.commit_cm * 1.7 and aligned:
                self._commit(ctx, p)                          # gate slid out of view just before commit
                return self._commit_tick(ctx, out)
        if self.state == "APPROACH" and t - self.last_seen < 1.0:
            out.status, out.color = "GATE LOST - holding", ORANGE
            return out
        if self.state == "APPROACH" and config.GATE_LOST_REMEMBER and self.target_world is not None:
            # the gate we were flying is the best-known one there is (tracked frame after frame) but it was kept OUT
            # of the search memory - the search then flew to an older, ~60 cm-off sighting of it, found nothing there,
            # forgot it and took the gate after it (slalom). Hand it to the search memory.
            tw = self.target_world
            ax = None
            if getattr(self, "target_heading", None) is not None:
                a2 = math.radians(2 * self.target_heading)
                ax = np.array([math.cos(a2), math.sin(a2)])
            near = self.target_pose.dist if self.target_pose is not None else 300.0
            self.seen = [s for s in self.seen if not _near3(s["pos"], tw, config.GATE_MATCH_CM)]
            self.seen.append({"pos": tw.copy(), "hits": 4, "near": near, "ax2": ax})
        if self.state == "APPROACH" and config.GATE_ADAPTIVE_SPEED and self.speed > 1:
            self.set_speed(-1)                                # lost a gate mid-approach -> back off a level
        if self.state != "SEARCH":
            self.state, self.t_state = "SEARCH", t
            self.search_heading = ctx.odom.heading
            self.sweep = 0
        el = t - self.t_state
        if el > config.GATE_SEARCH_TIMEOUT_S:
            self.state = "DONE"
            self.log(f"[gates] no gate found for {el:.0f}s - race over ({self.passes} gates)")
            return out
        # where to look: next gate on a known course, else a gate we saw earlier, else spin
        hint, ns, stop_cm, to_entry = None, None, 160.0, False
        nxt = self.course.next_after(self.last_gate) if self.last_gate is not None else None
        if self.expect_w is not None:
            hint, stop_cm = self.expect_w, 110.0              # ladder: the gate below - look straight at it
            # not in view although we face it: probably TOO CLOSE (a manoeuvre's odometry drift left us ~70 cm off a
            # gate near the floor - its frame overflows the picture). Back off along our facing to widen the view.
            f_, r_, b_ = self._rel(ctx, hint)
            if (abs(b_) < 25 and math.hypot(f_, r_) < config.GATE_EXPECT_BACKOFF_CM
                    and t - getattr(self, "expect_t", t) > 1.0 and self._clear_behind(ctx, 150.0)):
                cam_h = _cam_h(ctx) or ctx.state.height
                out.rc = (0, -22, clamp(0.8 * (hint[2] - cam_h), -30, 30), clamp(1.4 * b_, -30, 30))
                out.status, out.color = f"GATE {self.passes + 1}: backing off to see it", ORANGE
                return out
        elif nxt is not None and not getattr(self, "local_scan", False):
            g = self.course.gates[nxt]
            hint = g["pos"]
            # racing line on a known course: head for an entry point ~1.3 m BEFORE the gate on its axis,
            # so the drone arrives already lined up (corridor idea from Splat-Nav / time-optimal racing)
            hr = math.radians(g.get("heading", 0.0))
            ent = config.GATE_ENTRY_CM
            if self.course.fixed and self.last_gate is not None:
                # virtual course, gates close together (11-13 real, 4 x 4 m room, 1.7 m apart): the 1.2 m entry point
                # sat right back at the gate just flown - it doubled back, then turned: 5 s dead time per gate
                prev = self.course.gates[self.last_gate]["pos"]
                ent = min(ent, config.GATE_ENTRY_GAP_FRAC * float(np.hypot(*(g["pos"][:2] - prev[:2]))))
            entry = g["pos"] - np.array([math.cos(hr), math.sin(hr), 0.0]) * ent
            if np.hypot(entry[0] - ctx.odom.x, entry[1] - ctx.odom.y) > 60:
                hint, stop_cm, to_entry = entry, 0.0, True    # all the way to the entry (it used to stop 1.6 m short)
            else:
                # at the entry, looking at where the map has it, nothing for 2.5 s: odometry has drifted (the
                # gate is off to one side) -> look around here, then back to the map
                _, _, brg0 = self._rel(ctx, hint)
                self.map_watch = getattr(self, "map_watch", 0.0) + ctx.dt if abs(brg0) < 15 else 0.0
                if self.map_watch > 2.5:
                    self.map_watch = 0.0
                    self.local_scan, self.local_scan_t = True, t
                    self.search_heading, self.sweep = ctx.odom.heading, 0
                    self.log(f"[gates] gate {self.passes + 1} not where the map says - looking around here")
                    hint = None
        elif not getattr(self, "local_scan", False):
            ns = self._nearest_seen(ctx)
            if ns is not None:
                hint = ns["pos"]                            # nearest remembered gate (else: sweep)
                # only seen from far away = position uncertain: stop short and LOOK instead of flying
                # past the real gate (which then sits beside us, out of view)
                stop_cm = max(160.0, 0.3 * ns["near"])
                # its axis is known: go to an ENTRY point on the axis (nearer side) first, so we end up facing it -
                # flying at its centre can leave us beside it looking at its edge (split-S: the next gate is
                # back beside the last one), where no detector sees it
                ax2 = ns.get("ax2")
                gkey = (round(float(ns["pos"][0]) / 50), round(float(ns["pos"][1]) / 50))
                lock = getattr(self, "_entry_lock", None)
                here_ = np.array([ctx.odom.x, ctx.odom.y])
                if (config.GATE_ENTRY_LOCK and lock is not None and lock[0] == gkey
                        and np.hypot(*(lock[1][:2] - here_)) > 50):
                    # heading for this gate's entry already: KEEP going there until reached (the edge-on test below
                    # changes as we move - split-s seed 6 flipped gate <-> entry every second and never got closer)
                    hint, stop_cm, to_entry = lock[1], 0.0, True
                elif config.GATE_SEEN_ENTRY and ax2 is not None and np.hypot(*ax2) > 0.5 and ns["hits"] >= 4:
                    a = 0.5 * math.atan2(ax2[1], ax2[0])
                    here = np.array([ctx.odom.x, ctx.odom.y])
                    d = ns["pos"][:2] - here
                    # only when it would be seen EDGE-ON from here (> 50 deg off its axis); otherwise fly at it
                    view = abs((math.degrees(math.atan2(d[1], d[0]) - a) + 90) % 180 - 90)
                    if view > 50 and ns["near"] < config.GATE_SEEN_ENTRY_NEAR_CM:   # reliable memory, edge-on
                        u = np.array([math.cos(a), math.sin(a), 0.0]) * config.GATE_ENTRY_CM
                        fw = config.GATE_SEEN_ENTRY_FLOW if self.last_passed_w is not None else 0.0
                        hl = math.radians(self.course.gates[self.last_gate]["heading"] if self.last_gate is not None
                                          else ctx.odom.heading)
                        hv = np.array([math.cos(hl), math.sin(hl)])
                        # nearer entry, but with the course's FLOW: one AHEAD of the gate just flown wins a near tie
                        # (split-S: right after gate 1 both entries of the low gate beside it are ~3 m away - the
                        # one behind meant flying back past its frame and through it the wrong way)
                        entry = min((ns["pos"] + u, ns["pos"] - u),
                                    key=lambda e: np.hypot(*(e[:2] - here))
                                    - fw * float(np.dot(e[:2] - (self.last_passed_w[:2] if fw else here), hv)))
                        if np.hypot(*(entry[:2] - here)) > 50:
                            hint, stop_cm, to_entry = entry, 0.0, True
                            self._entry_lock = (gkey, np.array(entry, float))
            elif (self.laps and not self.course.closed and len(self.course.gates) >= 3 and self.course.order
                  and (self.scan_done or getattr(self, "sweep", 0) >= 2)):   # (after a look both ways)
                # loop race, nothing else in view: the next gate is most likely GATE 1 (closing the loop) - we
                # know where it is and which way we flew it: go to its entry point and look
                g0 = self.course.gates[self.course.order[0]]
                hr = math.radians(g0.get("heading", 0.0))
                entry = g0["pos"] - np.array([math.cos(hr), math.sin(hr), 0.0]) * config.GATE_ENTRY_CM
                if np.hypot(entry[0] - ctx.odom.x, entry[1] - ctx.odom.y) > 60:
                    hint, stop_cm, to_entry = entry, 0.0, True
                else:
                    hint = g0["pos"]
                    # at the entry, looking where gate 1 should be, nothing for 2.5 s: odometry has drifted over
                    # the lap (it is beside us) -> look around here
                    self.loop_watch = getattr(self, "loop_watch", 0.0) + ctx.dt
                    if self.loop_watch > 2.5:
                        self.loop_watch = 0.0
                        self.local_scan, self.local_scan_t = True, t
                        self.search_heading, self.sweep = ctx.odom.heading, 0
                        self.log("[gates] gate 1 not where the map says - looking around here")
                        hint = None
        exploring = False
        if hint is None and getattr(self, "sweep", 0) >= 3 and config.GATE_EXPLORE and self.passes > 0:
            vp = self._vantage(ctx)                         # looked all round, nothing: look from somewhere else
            if vp is not None:
                hint, stop_cm, to_entry, exploring = vp, 0.0, True, True
        ud = 0.0
        if ns is not None and not to_entry:
            # looking straight at a remembered gate for 2 s and nothing there -> it was a bad sighting
            _, _, brg0 = self._rel(ctx, hint)
            self.hint_watch = getattr(self, "hint_watch", 0.0) + ctx.dt if abs(brg0) < 15 else 0.0
            if self.hint_watch > 2.5:
                # nothing there - but after a few metres of drift the remembered spot is ~1 m off and the real
                # gate is usually right beside us, out of view: LOOK AROUND here before flying anywhere else
                self.seen = [s for s in self.seen if np.linalg.norm(s["pos"][:2] - ns["pos"][:2]) > 120]
                self.hint_watch = 0.0
                self.local_scan = True
                self.local_scan_t = t
                self.search_heading = ctx.odom.heading
                if config.GATE_SCAN_FROM_EXIT and self.last_gate is not None:
                    # look either side of the way the course was going (the gate just flown), not of where the bad
                    # sighting turned us: a phantom 40 deg off to the right left the real next gate (100 deg left
                    # of gate 4's exit) outside the +-70 deg look, and the loop closed on gate 1 without it
                    self.search_heading = self.course.gates[self.last_gate].get("heading", ctx.odom.heading)
                self.sweep = 0
                self.log("[gates] nothing where a gate was remembered - looking around here")
                hint = None
        if hint is not None and config.GATE_HINT_STALL_S:
            # NO PROGRESS toward a remembered spot (a frame in the way, or the map drifted onto another gate - live
            # grand prix 12, lap 2: gate 1's entry 'remembered' behind gate 12's frame, pushed against it for 30 s):
            # stop trusting it for a while and look round here with the camera
            if t < getattr(self, "hint_block_until", -1.0):
                hint = None
            else:
                # progress = the drone really MOVING: judged by the hint's distance the watchdog reset every time the
                # hint flipped between a gate and its entry point (split-s seed 6: flipped each second, turned on the
                # spot between the two for 2+ minutes and never got closer to either)
                here = np.array([ctx.odom.x, ctx.odom.y], float)
                pw = getattr(self, "_hint_prog", None)
                if config.GATE_HINT_BY_MOVE:
                    fresh = pw is None or len(pw) != 2 or float(np.linalg.norm(here - pw[0])) > config.GATE_HINT_MOVE_CM
                    if fresh:
                        self._hint_prog = (here, t)
                    stalled = not fresh and t - pw[1] > config.GATE_HINT_STALL_S
                else:                                       # (the old watch: distance to the hint shrinking)
                    d_now = float(np.hypot(hint[0] - ctx.odom.x, hint[1] - ctx.odom.y))
                    facing = abs(self._rel(ctx, hint)[2]) < 30
                    stalled = False
                    if pw is None or len(pw) != 3 or float(np.hypot(*(pw[0][:2] - np.asarray(hint)[:2]))) > 50:
                        self._hint_prog = (np.array(hint, float), d_now, t)
                    elif d_now < pw[1] - 20 or not facing:
                        self._hint_prog = (pw[0], d_now, t)
                    elif t - pw[2] > config.GATE_HINT_STALL_S:
                        stalled = True
                if stalled:
                    self.log("[gates] can't get closer to the remembered spot (blocked / map drift) - looking around")
                    self.hint_block_until, self._hint_prog = t + config.GATE_HINT_BLOCK_S, None
                    self.local_scan, self.local_scan_t = True, t
                    self.search_heading, self.sweep = ctx.odom.heading, 0
                    hint = None
        if hint is None:
            self._hint_prog = None                          # (the next remembered leg starts its watch afresh)
        detour = self._detour(ctx, hint) if hint is not None else None
        if detour is not None:                              # another gate's frame on the straight line: round it
            hint, stop_cm = detour, 0.0
        if hint is not None:
            f, r, brg = self._rel(ctx, hint)
            fixed = self.course.fixed                       # virtual course: the next gate is EXACTLY where the map says
            ycap = config.GATE_MAP_YAW_RC if fixed else config.GATE_SEARCH_YAW
            yaw = clamp(1.4 * brg, -ycap, ycap) if abs(brg) > 3 else 0.0
            dist = math.hypot(f, r)
            fb = 0.0
            if fixed:
                # 11-13 real (4 x 4 m room): after each gate it COASTED ~1.1 m on the commit's speed (stick at 0) into the
                # room guard, then turned on the spot at 30 % yaw - ~5 s per gate. Known map: turn hard, keep moving
                # toward the gate while it is within 60 deg, and BRAKE the coast when it is further round.
                h_ = math.radians(ctx.odom.heading)
                vf = ctx.odom.vx * math.cos(h_) + ctx.odom.vy * math.sin(h_)
                if abs(brg) < 60 and dist > stop_cm:
                    v = min(self.v_cruise, 0.6 * (dist - stop_cm + 40)) * math.cos(math.radians(brg))
                    fb = self._to_rc(max(0.0, v), 0)[1]
                elif vf > config.GATE_BRAKE_FROM_CMS:
                    fb = self._to_rc(-min(60.0, 0.8 * vf), 0)[1]
            elif abs(brg) < 20 and dist > stop_cm:
                fb = self._to_rc(min(self.v_cruise, 0.5 * (dist - stop_cm + 40)), 0)[1]
            cam_h = _cam_h(ctx) or ctx.state.height
            # far away: hold a mid SURVEY height (low AND high gates stay in the picture - descending early to a far
            # gate's height hid a high gate in between at the top edge, and it was flown under, oval 8); match the
            # target's height only in the last few metres
            # (a ladder's EXPECTED gate - e.g. the stack's top, up high - is flown to at its own height: clamping it to
            # the survey band kept the top out of view and the racer took the middle gate)
            nb_ = self._brief_next()
            ladder_next = nb_ is not None and nb_.get("levels", 1) >= 2       # stacks: fly their real heights
            z_t = float(hint[2]) if (dist < config.GATE_SURVEY_NEAR_CM or self.expect_w is not None
                                     or ladder_next) else \
                clamp(float(hint[2]), config.GATE_SURVEY_LO_CM, config.GATE_SURVEY_HI_CM)
            ud = clamp(0.8 * (z_t - cam_h), -30, 30)
            self.search_dir = 1 if brg >= 0 else -1
            out.rc = (0, fb, ud, yaw)
            out.status = (f"EXPLORING for gate {self.passes + 1} (lookout {self.explore_i + 1}) {dist:.0f}cm" if exploring
                          else f"TO GATE {self.passes + 1} - round a gate in the way {dist:.0f}cm" if detour is not None
                          else f"TO GATE {self.passes + 1} ({'entry' if to_entry else 'map'}) {dist:.0f}cm brg{brg:+.0f}")
        else:
            # unknown course: the next gate is usually roughly ahead - sweep +-60 deg, then spin
            rel = (ctx.odom.heading - getattr(self, "search_heading", ctx.odom.heading) + 180) % 360 - 180
            sweep = getattr(self, "sweep", 0)
            if sweep == 0 and rel > 70:
                self.sweep = sweep = 1
            elif sweep == 1 and rel < -70:
                self.sweep = sweep = 2
                self.spin_acc, self.spin_last = 0.0, ctx.odom.heading
                # looked both ways (sweep >= 2) is enough to take a gate / close a lap - the vision (edge checks +
                # learned model) finds gates in that sweep: no full 360 first any more. scan_done (the full spin) is
                # still what lets a LADDER brief settle for the wrong kind of gate (the next stack is often behind us)
                self.local_scan = False
            elif sweep == 2:
                self.spin_acc += abs((ctx.odom.heading - self.spin_last + 180) % 360 - 180)
                self.spin_last = ctx.odom.heading
                if self.spin_acc >= 330:
                    self.sweep = sweep = 3
                    self.scan_done = True                   # seen everything round us: take the nearest seen
            yaw = {0: 1, 1: -1}.get(sweep, self.search_dir) * (config.GATE_SPIN_YAW if sweep >= 2
                                                                  else config.GATE_SEARCH_YAW)
            # looking around where a remembered gate wasn't: it may be too CLOSE to fit in the picture - back off
            # a little while turning (only if no known gate is behind us)
            back = -25 if (getattr(self, "local_scan", False) and t - getattr(self, "local_scan_t", -9.0) < 2.5
                           and self._clear_behind(ctx)) else 0
            ud = 0.0
            band = config.GATE_SWEEP_BAND_CM
            if band and self.passes > 0 and not (config.GATE_SWEEP_BAND_NO_BRIEF and getattr(self, "brief", None)):
                # look round from a MID height: out of a high gate (155 cm) a low next gate 1.8 m away sits ~30 deg
                # below the camera's view - the sweep looked straight over it and the racer flew on to a far gate
                # across its frame (grand prix 12: gate 11 skipped)
                cam_h = _cam_h(ctx) or ctx.state.height
                ud = clamp(0.8 * (clamp(cam_h, band[0], band[1]) - cam_h), -30, 30)
            out.rc = (0, back, ud, yaw)
            out.status = f"SEARCHING FOR GATE {self.passes + 1}  {el:.0f}s" + ("" if sweep == 2 else " (sweep)")
        out.color = ORANGE
        return out


# ====================================================================== MANUAL
class ManualBrain(Brain):
    name = "MANUAL"
    autonomous = False
    help = [
        ("W / S", "climb / descend (throttle - left stick, Mode 2)"),
        ("A / D", "yaw left / right"),
        ("UP / DOWN arrow", "pitch forward / back (right stick)"),
        ("LEFT / RIGHT arrow", "roll left / right"),
        ("1 / 2 / 3", "ANGLE / HORIZON / ACRO*"),
        ("F", "flip (horizon: full stick, acro: any)"),
        ("B", "air-brake (kill acro momentum)"),
    ]

    def __init__(self, log=print, mode="ANGLE"):
        super().__init__(log)
        self.sp = StickProcessor(mode)
        self.flip_req = False
        self.last_flip = -10.0

    def abort(self):
        self.sp.air_brake()

    def update(self, ctx):
        out = BrainOutput()
        rc = self.sp.process(ctx.sticks, ctx.dt)
        out.rc = rc if ctx.flying else (0, 0, 0, 0)
        if not ctx.flying:
            self.sp.air_brake()
        if self.flip_req:
            self.flip_req = False
            d = self.sp.flip_direction(ctx.sticks)
            if d is None:
                self.log(f"[manual] flip not allowed in {self.sp.mode}"
                         + (" (needs full stick)" if self.sp.mode == "HORIZON" else ""))
            elif ctx.state.battery < config.FLIP_MIN_BATTERY:
                self.log(f"[manual] flip refused: battery {ctx.state.battery}% < {config.FLIP_MIN_BATTERY}%")
            elif ctx.t - self.last_flip > 2.0 and ctx.flying:
                self.last_flip = ctx.t
                out.action = f"flip:{d}"
        mom = f" mom({self.sp.mom_lr:+.0f},{self.sp.mom_fb:+.0f})" if self.sp.mode == "ACRO" else ""
        out.status = f"MANUAL {self.sp.mode}{'*' if self.sp.mode == 'ACRO' else ''}{mom}"
        out.color = {"ANGLE": GREEN, "HORIZON": YELLOW, "ACRO": RED}[self.sp.mode]
        return out


# ====================================================================== RETURN TO HOME
class ReturnHome:
    """Fly back to the take-off point (dead reckoning) and LAND.

    10-08 fix: it used to land only inside 40 cm, slowing to rc 12 near home - on the real Tello that is ~7 after
    the speed scaling, below the stick dead-band, so it stalled ~45 cm out, never landed and drifted. Now:
      FLY   - face home, fly at up to 45 cm/s (never below a speed the Tello actually flies)
      FINAL - inside 1.2 m: no more turning, slide straight onto home (sideways + forward), min stick that moves
      LAND  - within RTH_LAND_RADIUS_CM, or no progress for 3 s, or FINAL took > 8 s, or a mission pad is below
              (precision pad landing)."""

    def __init__(self, log=print, path=None):
        self.log = log
        self.pid_yaw = PID(1.2, 0.0, 0.05, 50)
        self.done = False
        self.phase = "FLY"
        self.home_act = "land"
        self.t_final = None
        self.best = (1e9, 0.0)                  # (closest distance, time it was reached)
        self.path = list(path or [])            # A* waypoints round mapped obstacles (last one = home)
        if self.path and math.hypot(*self.path[-1]) < 30:
            self.path = self.path[:-1]           # home itself is handled by FINAL

    @staticmethod
    def _cruise(dist):
        """Return speed: RTH_SPEED_CMS far out, easing down over the last ~3 m (never below what the Tello flies)."""
        return clamp(0.35 * dist, config.RTH_MIN_SPEED_CMS, config.RTH_SPEED_CMS)

    def _arrive(self, act, why):
        """Home: land straight away, or (RTH_CONFIRM_LAND) hover and ask first."""
        self.home_act = act
        if config.RTH_CONFIRM_LAND:
            self.phase = "HOME"
            self.log(f"[rth] home ({why}) - hovering: LAND HERE? (L / LAND / prompt)")
            return (0, 0, 0, 0), None, "RTH: HOME - LAND HERE?"
        self.done = True
        return (0, 0, 0, 0), act, f"RTH: landing ({why})"

    def update(self, ctx):
        o = ctx.odom
        dist, brg = o.distance, o.home_bearing_rel
        t = ctx.t
        while self.path and math.hypot(self.path[0][0] - o.x, self.path[0][1] - o.y) < 35:
            self.path.pop(0)                     # waypoint reached
        if self.phase == "HOME":                 # arrived: hover and ASK before landing (L / LAND HERE / prompt)
            if not config.RTH_CONFIRM_LAND:
                self.done = True
                return (0, 0, 0, 0), self.home_act, "RTH: landing"
            return (0, 0, 0, 0), None, f"RTH: HOME ({dist:.0f} cm) - LAND HERE? (L = land, sticks = take over)"
        if self.path and self.phase == "FLY":    # detour: fly to the next waypoint the same way as to home
            wx, wy = self.path[0]
            wd = math.hypot(wx - o.x, wy - o.y)
            wb = (math.degrees(math.atan2(wy - o.y, wx - o.x)) - o.heading + 180) % 360 - 180
            yaw = self.pid_yaw(wb, ctx.dt)
            v = self._cruise(wd) * max(0.0, math.cos(math.radians(wb))) if abs(wb) <= 50 else 0.0
            k = 100.0 / config.RC_MAX_SPEED_CMS
            return ((0, v * k, 0, yaw), None, f"RTH: round obstacle - waypoint {wd:.0f}cm ({len(self.path)} left)")
        if getattr(ctx.state, "pad_id", -1) >= 1 and dist < 150:
            return self._arrive("padland", f"mission pad m{ctx.state.pad_id} below")
        if dist < self.best[0] - 10:
            self.best = (dist, t)
        k = 100.0 / config.RC_MAX_SPEED_CMS
        vmin = config.RTH_MIN_SPEED_CMS
        if self.phase == "FLY":
            if dist <= config.RTH_FINAL_CM:
                self.phase, self.t_final = "FINAL", t
                self.log(f"[rth] {dist:.0f} cm from home - final approach")
            else:
                # fly home at a real speed (it used to crawl at <= 45 cm/s - slower still once the live station's
                # uncertainty slow-down hit it, so it "turned round and went nowhere"); turn and fly together
                yaw = self.pid_yaw(brg, ctx.dt)
                v = self._cruise(dist) * max(0.0, math.cos(math.radians(brg))) if abs(brg) <= 50 else 0.0
                return (0, v * k, 0, yaw), None, f"RTH: {dist:.0f}cm brg {brg:+.0f}  ({v:.0f} cm/s)"
        # FINAL: slide onto home without turning (a turn here just swings the drone around the point)
        stalled = t - self.best[1] > 3.0
        if dist < config.RTH_LAND_RADIUS_CM or stalled or t - self.t_final > 8.0:
            why = "home" if dist < config.RTH_LAND_RADIUS_CM else ("no more progress" if stalled else "timeout")
            return self._arrive("land", f"{why}, {dist:.0f} cm from home")
        b = math.radians(brg)
        v = clamp(0.6 * dist, vmin, 30.0)
        return (v * math.sin(b) * k, v * math.cos(b) * k, 0, 0), None, f"RTH: final {dist:.0f}cm"