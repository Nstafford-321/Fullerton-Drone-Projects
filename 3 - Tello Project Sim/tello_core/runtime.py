"""FlightCore (per-tick logic shared by live + headless sim) and LiveSession (window, keys, web, logs)."""

import argparse
import math
import json
import os
import threading
import time
from collections import deque

import numpy as np
from dataclasses import dataclass

import cv2

from . import config, learning, osd, ui
from .recorder import DataRecorder
from .arcourse import LAYOUTS, ARCourse
from .controllers import ManualBrain, ReturnHome, TickCtx, brain_hint
from .detection import NullDetector, SimDetector, YoloDetector, draw_detections, make_gate_detector, resolve_model
from .drone import make_drone
from .gestures import GestureFilter, draw_hands, make_gesture_source
from .odometry import Odometry
from .safety import SafetyMonitor
from .types import BrainOutput, Gesture

VIRTUAL_GESTURE_KEYS = {
    "4": Gesture.POINT, "5": Gesture.PEACE, "6": Gesture.THREE, "7": Gesture.THUMBS_UP,
    "8": Gesture.FIST, "9": Gesture.OPEN_PALM, "0": Gesture.THUMBS_DOWN, "-": Gesture.ROCK,
}

SAFETY_HELP = [
    ("SPACE", "EMERGENCY MOTOR KILL (drone drops!)"),
    ("L", "LAND (controlled)"),
    ("H", "HOVER / abort autonomy"),
    ("T", "TAKEOFF"),
    ("R", "RETURN TO HOME + land"),
    ("P", "precision LAND on the mission pad below"),
    ("Q / ESC", "land (if flying) and QUIT"),
    ("Ctrl+C (terminal)", "land and quit"),
    ("M / TAB", "next autonomy mode"),
    ("I", "toggle this help"),
]
VIRTUAL_HELP = [("4 5 6 7", "POINT  PEACE  THREE  THUMB-UP"), ("8 9 0 -", "FIST  PALM  THUMB-DOWN  ROCK")]

# master app: number keys are commands (work from any mode, switch mode as needed) - race-only (11-05): 0 RACE, . CANCEL
MASTER_KEYS = {
    "0": ("gates", "RACE: start the gate run"),
    ".": ("cancel", "CANCEL everything -> hover"),
}
MASTER_HELP = [(k, v[1]) for k, v in MASTER_KEYS.items()] + [
    ("ENTER", "GO (start the race)"), ("+ / -", "speed mode SLOW / NORMAL / FAST"),
    ("*", "next mode"), ("/ or N", "REC training data on/off"),
    ("V / F5-F7 (MANUAL: 1/2/3)", "flight mode ANGLE/HORIZON/ACRO"),
    ("F9 / F10", "SHOW 1 VICTORY / SHOW 2 GRAND FINALE"), ("K / Y", "virtual gates on-off / restart"),
    ("O", "obstacle avoidance mode"), ("U", "simulator view: drone cam / 3rd person / both"),
    ("WASD + arrows", "manual override any time")]


SIM_RANDOM_COURSES = ["aigp procedural"]          # NEW RANDOM COURSE: a new unknown AI-GP layout (new seed)


def _install_playground(world, seed, log=print):
    """The SIMULATOR playground (people to follow, objects to lock on, gates, 4 mission pads) back in place of a race
    course - same clean-up as courselib.install, so the station can go race -> playground without a restart."""
    from . import sim
    world.objects = sim.scene_playground(np.random.default_rng(seed))
    world.race_format, world.race_brief, world.course_name = None, None, "playground"
    world.no_billboards = False
    world.decals, world.floor_decals, world.brand_boxes = [], [], []
    world.__dict__.pop("_branded", None)
    for o in world.objects:
        o.__dict__.pop("_cache", None)
    world._gate_side.clear()
    world.gate_passes.clear()
    world.pads = [(1, 0.0, 0.0), (2, 250.0, 0.0), (3, 250.0, 250.0), (4, 0.0, 250.0)]
    world.reset_drone()
    if config.SIM_BRANDING:
        sim.add_branding(world)
    log("SIM COURSE: playground - people, objects, gates, mission pads")
    return world


@dataclass
class TickResult:
    state: object
    out: BrainOutput
    rc: tuple
    status: str
    color: tuple
    warnings: list
    paused: bool


def _deadband_comp(v, dz=None):
    """Lift a small autopilot stick past the real Tello's dead band (measured ~12-15 %): rc 3..100 -> dz..100,
    so gentle corrections actually move the drone instead of being ignored. Tiny values (|v| < 3) stay 0."""
    dz = config.REAL_RC_DEADBAND if dz is None else dz
    if abs(v) < 3:
        return 0
    return int(round(math.copysign(dz + abs(v) * (100 - dz) / 100.0, v)))


def _room_file():
    from . import paths
    return os.path.join(paths.learning(), "room.json")


def _save_room(room):
    try:
        os.makedirs(os.path.dirname(_room_file()), exist_ok=True)
        with open(_room_file(), "w", encoding="utf-8") as fh:
            json.dump({"room_cm": list(room)}, fh)
    except OSError:
        pass


def _load_room(log=print):
    """The virtual race's ROOM size picked last time (11-16: every launch fell back to a default bigger than the lab)."""
    try:
        with open(_room_file(), encoding="utf-8") as fh:
            r = json.load(fh).get("room_cm")
        if r and len(r) == 2:
            config.AR_ROOM_CM = (float(r[0]), float(r[1]))
    except (OSError, ValueError):
        pass
    log(f"[AR] virtual race room {config.AR_ROOM_CM[0] / 100:.1f} x {config.AR_ROOM_CM[1] / 100:.1f} m "
        f"(ROOM button to change - the course is built inside it)")


class FlightCore:
    def __init__(self, drone, brains, active, log=print):
        self.drone = drone
        self.brains = brains
        self.order = list(brains)
        self.active = active
        self.log = log
        self.odom = Odometry()
        self.est = None                                   # Kalman state estimator, shadow mode (_est_step)
        self.est_stats, self._est_flying, self._est_t, self._est_origin = None, False, 0.0, None
        self.safety = SafetyMonitor(log)
        self._vel_warned = False
        self.gfilter = GestureFilter()
        self.rth = None
        self.rc = (0, 0, 0, 0)
        self.last_cmd = "-"
        self.quit = False
        self.paused = False
        self._was_flying = False
        self._ctx = None
        self.state = None
        self._override = False
        self.notice = ("", 0.0)          # short on-screen message (e.g. why takeoff was refused)
        self.speed_mode = config.SPEED_MODE if config.SPEED_MODE in config.SPEED_MODES else "NORMAL"
        from .flight_modes import StickProcessor
        self._override_sp = StickProcessor("HORIZON")    # 80% authority
        self.ar = ARCourse(log)                          # virtual race course (K / race tab)
        self.ar_return = None                            # RESTART: flying back to the course start line
        self.pose_hist = deque(maxlen=120)               # (t, x, y, heading, cam_h, pitch) for latency-matched AR
        if not getattr(drone, "is_sim", False):
            _load_room(log)                              # the ROOM size picked last time (DATA/Learning/room.json)
        # the real Tello's camera looks ~14 deg down (detection.cam_pitch); the simulator's camera is level
        config.CAM_TILT_ACTIVE_DEG = 0.0 if getattr(drone, "is_sim", False) else config.CAM_TILT_DEG
        from .seenlog import SeenLog
        self.seen = SeenLog(log)                       # every object it sees, tracked + logged (seenlog.py)
        from .latency import VideoLatency
        self.vlat =VideoLatency(config.SIM_VIDEO_LATENCY_S if getattr(drone, "is_sim", False)
                                 else config.VIDEO_LATENCY_S + config.AR_EXTRA_LAG_S)
        self.pitch_hist = deque(maxlen=60)               # (tick t, pitch) - gate poses use the frame's pitch
        self.odom_hist = deque(maxlen=60)                # (tick t, x, y, heading, cam_h) - ...and the frame's pose
        self._gate_dets_ref = None
        self._gate_frame_t = None
        self.obstacle = None                             # corridor clearances {centre, left, right} (cm)
        self.obstacle_t = 0.0                            # wall-clock time of that depth frame
        self.obstacle_src = None                         # "sim" / "net" once depth sensing runs
        self.obst_mem = None                             # remembered obstacle points [x, y, t] (room frame)
        from .mapping import OccupancyGrid, PointCloud
        self.map = OccupancyGrid()                       # camera-only pseudo-LiDAR map of the room
        self.cloud = PointCloud()                        # ...and the room in 3D (GROUND CONTROL's cloud view)
        self._h_off = None                               # height fusion: ToF - barometer height offset
        self._h_est = None
        self.lag_est = learning.LagEstimator()           # stick lag, learned every flight (learning.py)
        self.size_est = learning.GateSizeEstimator()     # the gates' real size, from motion
        if config.LAG_LEARN and not getattr(drone, "is_sim", False):
            learning.apply_learned(log)                  # real Tello: lead by what past flights measured
            learning.apply_racer_learned(log)            # ...and the settings its past mistakes taught it
            learning.apply_gate_size(log)                # ...and the gate size the last flights measured
        for b in brains.values():                        # racer: laps / one run from the course being flown
            if type(b).__name__ == "GateBrain":
                b.format_source = self._race_format
                b.brief_source = self._race_brief
                b.virtual_source = self._race_virtual
                # precise racer: how many SDK moves the drone finished 'ok' / had refused (a refused move is never a pass)
                b.sdk_counts = lambda: (getattr(self.drone, "sdk_ok", 0) or 0, getattr(self.drone, "sdk_fail", 0) or 0)
        from .racedirector import RaceDirector
        self.director = RaceDirector(self, log)          # countdown -> takeoff -> race -> land -> saved time

    def _spatial_tick(self, t, st, dets):
        """Spatial map: every gate flown (at once), remembered gates + anonymous people pins (about once a second)."""
        from .controllers import GateBrain
        from .detection import estimate_distance, px_to_deg_x
        sdb, fl = self.spatial, self.spatial.flight
        gb = next((b for b in self.brains.values() if isinstance(b, GateBrain)), None)
        if gb is not None and gb.passes > getattr(self, "_sp_passes", 0) and gb.last_passed_w is not None:
            sdb.log_gate(fl, gb.last_passed_w, getattr(gb, "commit_heading", None), passed=True)
        if gb is not None:
            self._sp_passes = gb.passes
        if t - getattr(self, "_sp_t", 0.0) < 1.0:
            return
        self._sp_t = t
        if gb is not None:
            for s in gb.seen:
                if s["hits"] >= 3:
                    sdb.log_gate(fl, s["pos"], None)

    def _race_format(self):
        """(laps, max_gates) of the course being raced, or None (keep the racer's own setting): the virtual course
        knows its layout; a simulator course from the library carries its format."""
        if self.ar.active and self.ar.gates:
            return self.ar.race_format()
        fmt = getattr(getattr(self.drone, "world", None), "race_format", None)
        if not fmt and not getattr(self.drone, "is_sim", False):
            if config.PRACTICE_GATES or self.__dict__.get("practice_run"):   # practice: this many gates, land, verdict
                return (0, int(config.PRACTICE_GATES or config.PRACTICE_BUTTON_GATES))
            return (config.REAL_RACE_LAPS, None)      # real gates: lap after lap until the pilot stops it (0)
        return tuple(fmt) if fmt else None

    def _race_virtual(self):
        """The virtual course's gates [(pos, axis deg, id)] while racing it, else None. The racer takes them as a
        known, FIXED map: they define the frame, so nothing may 'correct' odometry against them (11-04: a loop closure
        against the previous layout's gates moved odometry 6.4 m and every virtual gate jumped with it)."""
        if self.ar.active and self.ar.gates:
            return [(g.pos.copy(), math.degrees(g.axis), g.gid) for g in self.ar.gates]
        return None

    def _race_brief(self):
        """Course brief (stacked-ladder rules per gate) of the simulator course being raced, or None."""
        if self.ar.active and self.ar.gates:
            return None
        return getattr(getattr(self.drone, "world", None), "race_brief", None)

    def _fuse_height(self, st):
        """Height above the take-off floor from TWO sensors: the downward ToF (precise, but it reads the TOP of a
        table / box when flying over one) and the barometer-based height "h" (10 cm steps, no jumps). The ToF is
        used while it agrees with h + learned offset; a sudden disagreement (> 25 cm) = something under the drone
        -> fly on h + offset until the ToF agrees again."""
        baro = float(st.height or 0.0)
        tof = float(st.tof or 0.0)
        tof_ok = 10 < tof < 400
        if not tof_ok:
            return baro + (self._h_off or 0.0)
        if self._h_off is None:
            self._h_off = tof - baro
        pred = baro + self._h_off
        if abs(tof - pred) < config.HEIGHT_TOF_JUMP_CM:
            self._h_off += 0.05 * ((tof - baro) - self._h_off)   # slowly follow barometer drift
            return tof
        return pred                                       # object below: ignore the ToF jump

    def _venue_path(self):
        """Where this venue's 3D map lives: the real room, or one per simulator course."""
        w = getattr(self.drone, "world", None)
        if getattr(self.drone, "is_sim", False):
            name = "sim_" + "".join(ch if ch.isalnum() else "_" for ch in str(getattr(w, "course_name", None) or "scene"))
        else:
            name = "real"
        from . import paths
        return os.path.join(paths.maps(), f"venue_{name}.npz")

    def _cloud_takeoff(self, st, PointCloud):
        """Take-off: keep building the venue's 3D map if this flight's frame matches it (the map's frame is the
        take-off spot + heading: same pad, heading within CLOUD_SAME_YAW_DEG), else start a fresh one. The map is
        display / learning only - the racer never steers by an old map."""
        yaw = float(st.yaw or 0.0)
        if not getattr(self.drone, "realtime", True):     # headless labs / tests: a fresh map, nothing on disk
            self.cloud, self._cloud_yaw = PointCloud(), yaw
            return
        key = self._venue_path()
        if config.CLOUD_PERSIST and getattr(self, "_cloud_key", None) != key:
            pc, y0 = PointCloud.load_npz(key) if os.path.exists(key) else (None, None)
            if pc is not None:
                self.cloud, self._cloud_yaw = pc, y0
            else:
                self.cloud, self._cloud_yaw = PointCloud(), None
            self._cloud_key = key
        y0 = getattr(self, "_cloud_yaw", None)
        same = (config.CLOUD_PERSIST and y0 is not None and len(self.cloud)
                and abs((yaw - y0 + 180) % 360 - 180) <= config.CLOUD_SAME_YAW_DEG)
        if same:
            self.log(f"[map] 3D map: carrying on with this venue's ({len(self.cloud)} voxels)")
        else:
            self.cloud, self._cloud_yaw = PointCloud(), yaw

    def _gate_dataset(self, ctx, t):
        """REAL gate pictures for training a gate detector later (TRAINING_PLAN phase 3): while racing, the camera
        frame + every gate the finder outlined, GATE_DATASET_HZ, into logs/gate_dataset/<session>/; then each
        outcome (gate passed / stall / missed / crash) is appended to index.jsonl, so the frames of the last few
        seconds get a label: what the drone found there really was a gate it flew, or not."""
        from .controllers import GateBrain
        b = self.brain
        ar = getattr(self, "ar", None)
        if not isinstance(b, GateBrain) or ctx.frame is None or (ar is not None and ar.active):
            return                  # (virtual race: those 'gates' aren't in the picture - 11-04 recorded 390 such frames)
        ds = getattr(self, "_ds", None)
        if ds is None:
            from . import paths
            ds = self._ds = {"dir": os.path.join(paths.learning(), "Gate Pictures", time.strftime("%Y-%m-%d %H-%M-%S")),
                             "t": -9.0, "n": 0, "passes": b.passes, "lessons": 0}
        events = []
        if b.passes > ds["passes"]:
            events.append({"outcome": "passed", "gate": b.passes})
        ds["passes"] = b.passes
        les = getattr(b, "lessons", []) or []
        for les_ in les[ds["lessons"]:]:
            events.append({"outcome": les_.get("kind"), "gate": les_.get("gate")})
        ds["lessons"] = len(les)
        rows = []
        if ctx.gate_dets and t - ds["t"] >= 1.0 / config.GATE_DATASET_HZ and ds["n"] < config.GATE_DATASET_MAX:
            ds["t"] = t
            os.makedirs(ds["dir"], exist_ok=True)
            name = f"f{ds['n']:05d}.jpg"
            if cv2.imwrite(os.path.join(ds["dir"], name), ctx.frame, [cv2.IMWRITE_JPEG_QUALITY, 90]):
                ds["n"] += 1
                gates = [{"box": [round(float(v), 1) for v in g.box], "conf": round(float(g.conf), 2),
                          "track": g.track_id,
                          "quad": (np.asarray(g.keypoints, float).round(1).tolist() if g.keypoints is not None
                                   else None),
                          "target": g.track_id == b.target_id} for g in ctx.gate_dets]
                rows.append({"t": round(t, 3), "file": name, "state": b.state, "gate": b.passes + 1,
                             "gates": gates})
        rows += [dict(e, t=round(t, 3)) for e in events]
        if rows:
            try:
                os.makedirs(ds["dir"], exist_ok=True)
                with open(os.path.join(ds["dir"], "index.jsonl"), "a", encoding="utf-8") as f:
                    for r in rows:
                        f.write(json.dumps(r) + "\n")
            except OSError:
                pass

    def _cam_height(self, st):
        """Fused camera height (cm) - computed once per tick in tick(); falls back to the raw readings."""
        if self._h_est is not None:
            return self._h_est
        if st.tof and 10 < st.tof < 400:
            return float(st.tof)
        return float(st.height or st.tof or 0.0)

    def _go_follow(self, st, t):
        """Controller Cross (X): landed -> take off; racing -> GO."""
        from .controllers import GateBrain
        if not st.is_flying:
            self.handle("takeoff", t)
            return
        if self._ctx is not None and isinstance(self.brain, GateBrain):
            self.handle("go", t)

    def _avoid(self, rc, flying, st):
        """OBSTACLE AVOIDANCE on every forward command, from the corridor clearances (tello_core/depth.py):
        slow down from AVOID_SLOW_CM, stop (and ease back) inside AVOID_STOP_CM, and in AVOID mode slide toward
        the more open side. Off in race / ICONIP (gate frames are close on purpose) and during a TOUCH / RAM
        strike (contact is the point). Returns (rc, warning or None)."""
        mode = config.OBSTACLE_AVOID
        # VIRTUAL gates aren't there - the room's real things are what it can hit: always avoid, by GOING ROUND
        # (user 11-04: in the virtual race it braked / stopped for obstacles and got confused; it also hit one)
        virtual = getattr(self, "ar", None) is not None and self.ar.active and config.AR_GO_AROUND
        if virtual:
            mode = "avoid"
        protected = (self.active in config.OBST_MODES or self.rth is not None or self.ar_return is not None
                     or virtual)
        if mode == "off" or not flying or not protected or self.brain.expects_contact:
            return rc, None
        clear = self.obstacle
        lr, fb, ud, yaw = rc
        if clear is None or time.time() - self.obstacle_t > config.AVOID_STALE_S:
            if mode in ("brake", "avoid") and self.obstacle_src and fb > 40:
                return (lr, 40, ud, yaw), "OBSTACLE SENSING LATE - speed capped"
            return rc, None
        clear, block_l, block_r = self._with_memory(clear)
        if mode in ("brake", "avoid"):                        # side guard: never slide into something beside us
            if lr < 0 and block_l:
                lr = 8.0
            elif lr > 0 and block_r:
                lr = -8.0
        c = clear["centre"]
        stop, slow = config.AVOID_STOP_CM, config.AVOID_SLOW_CM
        room = getattr(self.ar, "room", None) if virtual else None
        if room is not None:
            # virtual race in a known ROOM: the walls are the room guard's job (it knows exactly where they are). A depth
            # reading about as far as the wall ahead IS that wall - a small room's walls are always within the 2.35 m
            # slow zone and would have braked the whole race. Only something clearly in FRONT of the wall counts,
            # and the zones are shorter (the course is flown slowly in there anyway).
            if c >= config.AR_WALL_DEPTH_FRAC * self._wall_ahead(room):
                return (lr, fb, ud, yaw), None
            stop, slow = min(stop, config.AR_AVOID_STOP_CM), min(slow, config.AR_AVOID_SLOW_CM)
        if c >= slow:
            return (lr, fb, ud, yaw), None
        warn = f"OBSTACLE {c / 100:.1f} m AHEAD"
        if mode == "warn" or fb <= 0:
            return rc, warn
        if c <= stop and virtual:
            fb = -12 if c < 0.5 * stop else 0                # virtual race: hold, and GO ROUND (below) - no stop
            warn += " - going round"
        elif c <= stop:
            fb = -12 if c < 0.75 * stop else 0               # too close: ease back a little
            warn += " - STOPPED"
        else:
            fb = min(fb, max(12.0, 100.0 * (c - stop) / (slow - stop)))
            warn += " - braking"
        steer = mode == "avoid" and (not isinstance(self.brain, ManualBrain) or config.OBST_MANUAL_STEER)
        if steer and self.obst_mem is not None and len(self.obst_mem):
            # local planner (vector-field-histogram style): fly the CLEAR direction closest to the wanted one
            v = self._vfh(rc)
            if v is not None:
                return v
        if steer:
            l, r = clear["left"], clear["right"]
            side = 1.0 if r > l else -1.0
            best = max(l, r)
            if (best > c + 40 or virtual) and not (block_r if side > 0 else block_l):   # slide to the open side
                k = 1.0 if (virtual and c <= stop) else min(1.0, (slow - c) / (slow - stop))
                lr = lr + side * config.AVOID_STEER_RC * k
                warn += f" - going {'right' if side > 0 else 'left'}"
            elif c <= stop and not isinstance(self.brain, ManualBrain):
                yaw = side * 30                               # boxed in: turn toward the more open side
                warn += " - turning"
        return (lr, fb, ud, yaw), warn

    def _wall_ahead(self, room):
        """Distance (cm) from the drone straight ahead (its heading) to the room's wall."""
        x0, x1, y0, y1 = room
        h = math.radians(self.odom.heading)
        dx, dy = math.cos(h), math.sin(h)
        ts = []
        for p, d, lo, hi in ((self.odom.x, dx, x0, x1), (self.odom.y, dy, y0, y1)):
            if abs(d) > 1e-6:
                ts.append(((hi if d > 0 else lo) - p) / d)
        return max(0.0, min(ts)) if ts else 1e9

    def _room_guard(self, rc, flying):
        """Virtual race in a ROOM: the walls are real even if the gates aren't. The velocity TOWARD each wall is capped
        so the drone can always stop AR_ROOM_GUARD_CM short of it - where the stick lag carries it first, then braking
        (v <= sqrt(2 a d)). Past the line it is pushed back. Motion along the wall is left alone: it slides, it never
        stops dead. Sticks (manual) are not touched. -> (rc, warning or '')."""
        rr = self.ar.room if (self.ar.active and config.AR_ROOM_GUARD) else None
        if config.RACE_PRECISE and type(self.brain).__name__ == "GateBrain":
            rr = None           # precise racer: hovers with rc 0 between SDK moves planned inside the room - no nudges
        if (rr is None or not flying or getattr(self, "_override", False)
                or (isinstance(self.brain, ManualBrain) and not self.brain.autonomous)):
            return rc, ""
        lr, fb, ud, yw = rc
        k = config.RC_MAX_SPEED_CMS / 100.0
        h = math.radians(self.odom.heading)
        c, s = math.cos(h), math.sin(h)
        v = [fb * k * c - lr * k * s, fb * k * s + lr * k * c]          # commanded velocity, room frame
        lag = config.SIM_RC_LAG_S if getattr(self.drone, "is_sim", False) else config.REAL_RC_LAG_S
        here = (self.odom.x + self.odom.vx * lag, self.odom.y + self.odom.vy * lag)   # where the lag carries it
        g, a = config.AR_ROOM_GUARD_CM, config.AR_ROOM_BRAKE_CMS2
        hit = None
        for ax, lo, hi in ((0, rr[0], rr[1]), (1, rr[2], rr[3])):
            for wall, sign in ((hi, 1.0), (lo, -1.0)):
                d = sign * (wall - here[ax]) - g                           # room left before the guard line
                vmax = math.sqrt(2 * a * d) if d > 0 else -min(40.0, -2.0 * d)   # past it: back off
                if sign * v[ax] > vmax:
                    v[ax] = sign * vmax
                    hit = hit or ("front" if (ax, sign) == (0, 1.0) else "back" if ax == 0 else
                                  "right" if sign > 0 else "left")
        if hit is None:
            return rc, ""
        vf, vr = v[0] * c + v[1] * s, -v[0] * s + v[1] * c
        return (vr / k, vf / k, ud, yw), f"ROOM WALL ({hit}) - sliding along it"

    def feed_obstacles(self, clear, pts, t_frame, src, scan=None, cloud=None):
        """New depth result: corridor clearances + obstacle points (forward, right) -> kept in ROOM coordinates
        for OBST_MEMORY_S on a 10 cm grid, so obstacles that leave the camera's view still count. `scan`
        (bearings, ranges, hits) also goes into the persistent occupancy MAP, `cloud` (forward, right, up) into the
        3D point cloud."""
        self.obstacle, self.obstacle_t, self.obstacle_src = clear, t_frame, src
        if cloud is not None and config.CLOUD_ON and self.state is not None and self.state.is_flying:
            self.cloud.add(self.odom.x, self.odom.y, self.odom.heading, *cloud)
        if scan is not None and config.MAP_ON and self.state is not None and self.state.is_flying:
            if config.MAP_SCAN_MATCH:                     # SLAM-style drift correction against the map so far
                corr = self.map.match(self.odom.x, self.odom.y, self.odom.heading, *scan)
                if corr is not None:
                    k = config.MAP_MATCH_GAIN
                    self.odom.nudge(k * corr[0], k * corr[1])
                    self.map_corrections = getattr(self, "map_corrections", 0) + 1
            self.map.update_scan(self.odom.x, self.odom.y, self.odom.heading, *scan)
        now = time.time()
        if pts is not None and len(pts[0]):
            f, r = pts
            h = math.radians(self.odom.heading)
            wx = self.odom.x + f * math.cos(h) - r * math.sin(h)
            wy = self.odom.y + f * math.sin(h) + r * math.cos(h)
            cells = np.unique(np.stack([np.round(wx / 10), np.round(wy / 10)], axis=1), axis=0) * 10.0
            new = np.column_stack([cells, np.full(len(cells), now)])
            self.obst_mem = new if self.obst_mem is None else np.vstack([self.obst_mem, new])
        if self.obst_mem is not None:
            m = self.obst_mem
            m = m[now - m[:, 2] < config.OBST_MEMORY_S]
            self.obst_mem = m[-6000:]

    def add_obstacle_points(self, xy):
        """World points (x, y) of things known to be there (the seen log's objects that stay put) -> the avoidance
        memory, refreshed while they are remembered."""
        if xy is None or not len(xy):
            return
        new = np.column_stack([np.asarray(xy, float), np.full(len(xy), time.time())])
        self.obst_mem = new if self.obst_mem is None else np.vstack([self.obst_mem, new])[-6000:]

    def _vfh(self, rc):
        """Pick a travel direction (body frame, -90..+90 deg) that is clear for AVOID_SLOW_CM and closest to the
        commanded one; speed scales with how clear it is. Uses live + remembered obstacle points, so obstacles
        beside / behind the camera's view count too. Returns (rc, warning) or None (nothing near)."""
        lr, fb, ud, yaw = rc
        want = math.atan2(lr, fb)                            # 0 = straight ahead, + = right
        vmag = math.hypot(lr, fb)
        if vmag < 5:
            return None
        m = self.obst_mem
        h = math.radians(self.odom.heading)
        dx, dy = m[:, 0] - self.odom.x, m[:, 1] - self.odom.y
        f = dx * math.cos(h) + dy * math.sin(h)
        r = -dx * math.sin(h) + dy * math.cos(h)
        near = np.hypot(f, r) < config.AVOID_SLOW_CM + 60
        if not near.any():
            return None
        f, r = f[near], r[near]
        half = config.OBST_CORRIDOR_CM / 2 + 10
        stop, slow = config.AVOID_STOP_CM, config.AVOID_SLOW_CM
        best = None
        for deg in range(-90, 91, 10):
            a = math.radians(deg)
            along = f * math.cos(a) + r * math.sin(a)
            lat = -f * math.sin(a) + r * math.cos(a)
            hit = (np.abs(lat) < half) & (along > -10)
            clr = float(along[hit].min()) if hit.any() else 9999.0
            score = (clr >= slow, -abs(a - want) if clr >= slow else clr)
            if best is None or score > best[0]:
                best = (score, a, clr)
        _, a, clr = best
        if abs(a - want) < 0.05 and clr >= slow:
            return None                                       # the wanted direction is clear: leave it alone
        if clr <= stop:
            return (0.0, -12.0, ud, yaw), f"OBSTACLE - boxed in ({clr:.0f} cm) - backing off"
        k = max(0.25, min(1.0, (clr - stop) / (slow - stop)))
        sp = vmag * k
        warn = f"OBSTACLE - steering {math.degrees(a):+.0f} deg ({clr / 100:.1f} m clear)"
        return (sp * math.sin(a), sp * math.cos(a), ud, yaw), warn

    def feed_fiducials(self, fixes, t=None):
        """Absolute position fixes from ArUco markers at known spots -> Kalman update of the odometry."""
        seen = self.__dict__.setdefault("_fid_seen", set())
        for mid, (x, y), sigma, rng in fixes:
            before = self.odom.sigma
            if self.est is not None:
                self.est.update_position(x, y, sigma, "marker")
            if self.odom.fix(x, y, sigma, f"marker {mid}", t):
                if mid not in seen:
                    seen.add(mid)
                    self.log(f"[fiducial] marker {mid} at {rng / 100:.1f} m - position fixed "
                             f"(uncertainty {before:.0f} -> {self.odom.sigma:.0f} cm)")
            else:
                self.fid_rejected = getattr(self, "fid_rejected", 0) + 1

    def _with_memory(self, clear):
        """Combine the live corridors with remembered obstacles; also: is something right BESIDE us?"""
        m = self.obst_mem
        if m is None or not len(m):
            return clear, False, False
        h = math.radians(self.odom.heading)
        dx, dy = m[:, 0] - self.odom.x, m[:, 1] - self.odom.y
        f = dx * math.cos(h) + dy * math.sin(h)
        r = -dx * math.sin(h) + dy * math.cos(h)
        half, side = config.OBST_CORRIDOR_CM / 2, config.OBST_SIDE_CM
        out = dict(clear)
        for name, lo, hi in (("centre", -half, half), ("left", -half - side, -half), ("right", half, half + side)):
            sel = (r >= lo) & (r < hi) & (f > 0)
            if sel.any():
                out[name] = min(out[name], float(np.percentile(f[sel], 5)) if sel.sum() > 3 else float(f[sel].min()))
        beside = np.abs(f) < config.OBST_BESIDE_CM
        block_l = bool((beside & (r < 0) & (r > -(half + 35))).any())
        block_r = bool((beside & (r > 0) & (r < half + 35)).any())
        return out, block_l, block_r

    def _odom_at(self, t):
        """(x, y, heading, cam_h) at time t (tick clock), interpolated from odom_hist (heading wrapped)."""
        h = self.odom_hist
        if not h:
            return None
        if t >= h[-1][0]:
            return h[-1][1:]
        if t <= h[0][0]:
            return h[0][1:]
        for a, b in zip(reversed(list(h)[:-1]), reversed(list(h))):
            if a[0] <= t <= b[0]:
                k = (t - a[0]) / max(b[0] - a[0], 1e-6)
                dh = (b[3] - a[3] + 180) % 360 - 180
                return (a[1] + k * (b[1] - a[1]), a[2] + k * (b[2] - a[2]), (a[3] + k * dh + 180) % 360 - 180,
                        a[4] + k * (b[4] - a[4]))
        return h[-1][1:]

    def _pitch_at(self, t):
        """Pitch at time t (tick clock), interpolated from pitch_hist."""
        h = self.pitch_hist
        if not h:
            return None
        if t <= h[0][0]:
            return h[0][1]
        for (ta, pa), (tb, pb) in zip(reversed(list(h)[:-1]), reversed(list(h))):
            if ta <= t <= tb:
                return pa + (t - ta) / max(tb - ta, 1e-6) * (pb - pa)
        return h[-1][1]

    def _display_offset(self, dt):
        """Position fixes (mission pad / marker) move odometry in ONE step - right as the drone flies through the
        gate above the pad, when that gate fills the picture, so the virtual gate visibly jumped. The racer takes the
        fix at once; the PICTURE eases into it over AR_FIX_BLEND_S (a jump not explained by the velocity is held as an
        offset that fades out)."""
        o = self.odom
        last = getattr(self, "_disp_last", None)
        off = getattr(self, "_disp_off", (0.0, 0.0))
        if last is not None and dt > 0:
            jx = o.x - (last[0] + o.vx * dt)
            jy = o.y - (last[1] + o.vy * dt)
            if math.hypot(jx, jy) > config.AR_FIX_JUMP_CM:
                off = (off[0] - jx, off[1] - jy)
        k = math.exp(-dt / max(config.AR_FIX_BLEND_S, 1e-3)) if dt > 0 else 1.0
        off = (off[0] * k, off[1] * k)
        self._disp_last, self._disp_off = (o.x, o.y), off
        return off

    def pose_at(self, t):
        """Drone pose at wall-clock time t (interpolated from the history): the video on screen is ~0.15 s old,
        so virtual gates drawn with the CURRENT pose swim across the picture when turning / accelerating."""
        from types import SimpleNamespace
        h = self.pose_hist
        if not h:
            st = self.state
            return self.odom, (self._cam_height(st) if st else 0.0), (st.pitch if st else 0.0)
        if t <= h[0][0]:
            r = h[0]
        elif t >= h[-1][0]:
            r = h[-1]
        else:
            r = h[-1]
            for a, b in zip(reversed(list(h)[:-1]), reversed(list(h))):
                if a[0] <= t <= b[0]:
                    u = (t - a[0]) / max(b[0] - a[0], 1e-6)
                    dh = (b[3] - a[3] + 180) % 360 - 180
                    r = (t, a[1] + u * (b[1] - a[1]), a[2] + u * (b[2] - a[2]), a[3] + u * dh,
                         a[4] + u * (b[4] - a[4]), a[5] + u * (b[5] - a[5]),
                         a[6] + u * (b[6] - a[6]) if len(a) > 6 else 0.0)
                    break
        return SimpleNamespace(x=r[1], y=r[2], heading=r[3], roll=r[6] if len(r) > 6 else 0.0), r[4], r[5]

    def _ar_restarted(self):
        """Course ready again: the racer (if it was flying it) starts a fresh race."""
        from .controllers import GateBrain
        if isinstance(self.brain, GateBrain) and self._ctx is not None:
            self.brain.reset()
            self.brain.start(self._ctx)

    def _ar_return_rc(self, st):
        """Back to the start line: turn toward it, fly there (<= 45 cm/s), match height, face gate 1."""
        sx, sy, sz, sh = self.ar.start_pose
        o = self.odom
        dx, dy = sx - o.x, sy - o.y
        dist = math.hypot(dx, dy)
        dz = sz - self._cam_height(st)
        if dist > 30:
            brg = math.degrees(math.atan2(dy, dx))
            yaw_err = (brg - o.heading + 180) % 360 - 180
            fb = 0.0 if abs(yaw_err) > 25 else min(45.0, 0.6 * dist) * math.cos(math.radians(yaw_err))
            k = 100.0 / config.RC_MAX_SPEED_CMS
            return (0, fb * k, max(-40, min(40, 1.2 * dz)), max(-50, min(50, 1.4 * yaw_err))), False
        yaw_err = (sh - o.heading + 180) % 360 - 180
        lr = fb = 0.0
        h = math.radians(o.heading)                       # small position hold while turning to face gate 1
        fb = (dx * math.cos(h) + dy * math.sin(h)) * 0.8
        lr = (-dx * math.sin(h) + dy * math.cos(h)) * 0.8
        done = abs(yaw_err) < 6 and abs(dz) < 15 and dist < 30
        return (lr, fb, max(-40, min(40, 1.2 * dz)), max(-50, min(50, 1.4 * yaw_err))), done

    @property
    def brain(self):
        return self.brains[self.active]

    def manual(self):
        for b in self.brains.values():
            if isinstance(b, ManualBrain):
                return b
        return None

    race_splits = ()

    def _track_splits(self, t):
        """Per-gate SPLIT times of the race on now (display only - race card + race bar): [(gate no, split s)]."""
        d = self.director
        if d.phase not in ("RACING", "LANDING", "RESULT"):
            return
        from .controllers import GateBrain
        _, gb = self._brain_of(GateBrain)
        n = getattr(gb, "passes", 0) if gb is not None else 0
        if d.phase == "RACING" and getattr(d, "race_t0", None) != getattr(self, "_split_t0", None):
            self._split_t0, self.race_splits, self._split_n = d.race_t0, [], n
            self._split_last = d.race_t0 if d.race_t0 is not None else t
        if d.phase != "RACING" or not isinstance(self.race_splits, list):
            return
        if n > self._split_n:                             # gate(s) cleared since the last tick
            for k in range(self._split_n + 1, n + 1):
                self.race_splits.append((k, round(t - self._split_last, 2)))
            self._split_n, self._split_last = n, t
        elif n < self._split_n:                           # racer reset mid-race: start counting again
            self._split_n = n

    def _tell(self, msg, secs=3.5):
        """A refused / no-op command says why ON SCREEN (the clean FLIGHT HUB hides the log): log + notice pill."""
        self.log(msg)
        if config.UI_REFUSAL_NOTICES:
            self.notice = (msg, time.time() + secs)

    def _showcase_tick(self, t, st):
        """SHOWCASE (hands-free show): after each race has landed and its result card has been up a few seconds, load
        the next course and start the next countdown - round and round, fully autonomous."""
        d = self.director
        if d.phase != "RESULT" or st.is_flying or st.busy:
            return
        if t - getattr(d, "result_t", t) < config.SHOWCASE_PAUSE_S:
            return
        courses = list(config.SHOWCASE)
        cur = getattr(self.drone.world, "course_name", None)
        nxt = courses[(courses.index(cur) + 1) % len(courses)] if cur in courses else courses[0]
        d.phase = "IDLE"
        self._sim_course(nxt, st)
        if st.battery < 40:                               # simulator: fresh battery between showcase races
            self.drone.swap_battery()
        self.log(f"[showcase] next course: {nxt}")
        self.handle("race:go", t)

    def _race_no_go(self, st):
        """REAL drone, before the countdown: the reason it must not race, or None. (10-27: it sat at 97 C - too hot to
        take off - and nothing stopped a RACE GO.) The simulator always races."""
        if getattr(self.drone, "is_sim", False):
            return None
        if st.link_age >= config.LINK_LOST_S:
            return "no link to the Tello"
        if st.battery < config.RACE_MIN_BATTERY:
            return f"battery {st.battery:.0f}% (race needs {config.RACE_MIN_BATTERY}%+) - swap it"
        if st.temph >= config.TEMP_WARN_C:
            from .units import temp
            return f"Tello too hot ({temp(st.temph)}) - power it off 10 min to cool"
        va = getattr(self.drone, "video_age", lambda: 0.0)()
        if not st.is_flying and va > config.RACE_MAX_VIDEO_AGE_S:
            return "no camera picture - the racer would be blind (VIDEO / restart the Tello)"
        return None

    def _sim_course(self, arg, st):
        """SIMULATOR COURSE: swap the simulator's real (physical) gates for another library course - the same
        layouts as the virtual courses, stacked ladders, ICONIP, random unknown courses, or the playground. The drone
        goes back on the start pad; asked while flying it LANDS first and the course loads once it is down.
        Never touches a real drone."""
        from . import courselib
        if not getattr(self.drone, "is_sim", False) or getattr(self.drone, "world", None) is None:
            self.notice = ("SIM COURSE is a simulator button (real gates are moved by hand)", time.time() + 4)
            return
        names = courselib.NAMES + ["playground"]          # + the SIMULATOR playground (people, objects, pads)
        cur = getattr(self.drone.world, "course_name", None) or config.SIM_COURSE or config.SIM_SCENE
        i = names.index(cur) if cur in names else len(names) - 1
        pick = getattr(self, "sim_course_pick", None)
        if arg in ("next", "prev") and pick in names:   # < / > step from the course SHOWN (pressing > twice went
            i = names.index(pick)                        # to the same course: it stepped from the loaded one)
        if arg in ("next", "prev", "nextload"):
            name = names[(i + (-1 if arg == "prev" else 1)) % len(names)]
        elif arg == "random":                            # NEW RANDOM COURSE: an unknown layout, new every time
            import random
            name = random.choice([n for n in SIM_RANDOM_COURSES if n in courselib.LIBRARY])
        elif arg in names or arg in courselib.LIBRARY:   # (by name: any course, also those not in the menus)
            name = arg
        else:
            return
        self.sim_course_pick = name                      # what the station shows before LOAD
        if arg in ("next", "prev"):
            return
        if st.is_flying or st.busy:                      # flying: land first, the course loads once it is down
            self.sim_course_pending = name
            if st.is_flying and "land" not in str(st.busy):
                self.handle("land")
            self.notice = (f"LANDING - then loading {name.upper()}", time.time() + 6)
            self.log(f"SIM COURSE: {name} loads after landing")
            return
        self.sim_course_pending = None
        self.ar.stop()
        self.rth = self.ar_return = None
        for b in self.brains.values():
            b.reset()
        self.drone.set_rc(0, 0, 0, 0)
        seed = int(time.time() * 1000) % 100000
        with getattr(self.drone, "_lock"):
            if name == "playground":
                _install_playground(self.drone.world, seed, self.log)
            else:
                courselib.install(self.drone.world, name, seed=seed, log=self.log)
        from .detection import apply_gate_profile
        self.log(f"[gates] profile -> {apply_gate_profile(courselib.profile_for(name))} (course {name}), "
                 f"race fence {courselib.fit_fence(self.drone.world) / 100:.0f} m")
        self.drone._frame = None
        config.SIM_COURSE = None if name == "playground" else name
        self.safety.reset()
        self._was_flying = False
        self.odom.reset(0.0)                             # back on the start pad: the maps start again from here
        from .mapping import OccupancyGrid
        self.map = OccupancyGrid()
        self.obst_mem = None
        if self.director.phase == "RESULT":              # the result card belonged to the course before
            self.director.dismiss()
        desc = "people, objects, gates, pads - every mode" if name == "playground" else courselib.LIBRARY[name][1]
        self.last_cmd = f"SIM COURSE: {name.upper()}"
        self.notice = (f"SIM COURSE: {name} - {desc}", time.time() + 5)
        if getattr(self, "showcase_go", False):          # SHOWCASE started while another course was up
            self.showcase_go = False
            self.handle("race:go", time.time())

    def _sim_command(self, cmd, st):
        """Simulator-only buttons: SWAP BATTERY (landed) and RESET SIM (true reset, any time). A real drone's
        battery is swapped by hand - these never do anything on a real Tello."""
        if not getattr(self.drone, "is_sim", False):
            msg = "SWAP BATTERY / RESET are simulator buttons - on the real Tello: land, power off, swap by hand"
            self.log(msg)
            self.notice = (msg, time.time() + 5)
            return
        if cmd == "sim:battery":
            if st.is_flying or st.busy:
                self.notice = ("SWAP BATTERY: land first (or RESET SIM)", time.time() + 4)
                return
            self.drone.swap_battery()
            self.safety.reset()
            self.last_cmd = "BATTERY SWAPPED"
            self.log("[sim] battery swapped - 100%")
            self.notice = ("BATTERY SWAPPED - 100%", time.time() + 3)
            return
        # RESET SIM: everything back to the start - motors off on the pad, fresh battery, autonomy stopped
        self.rth = None
        for b in self.brains.values():
            b.reset()
        self.drone.set_rc(0, 0, 0, 0)
        self.drone.reset_sim()
        self.safety.reset()
        self._was_flying = False
        self.obst_mem = None
        from .mapping import OccupancyGrid
        self.map = OccupancyGrid()
        self.last_cmd = "SIM RESET"
        self.log("[sim] RESET - drone back on the pad, motors off, battery 100%")
        self.notice = ("SIM RESET - on the pad, battery 100%", time.time() + 3)

    # ------------------------------------------------ commands
    def handle(self, cmd, t=0.0):
        if not cmd:
            return
        st = self.state or self.drone.get_state()
        if cmd in ("sim:battery", "sim:reset"):
            self._sim_command(cmd, st)
            return
        if cmd.startswith("simcourse:"):
            self._sim_course(cmd.split(":", 1)[1], st)
            return
        director = getattr(self, "director", None)
        if director is not None and cmd in ("kill", "land", "hover", "rth", "do:cancel"):
            # any safety command ends the run (saved DNF); KILL in the air = a crash (counted before it lands)
            director.cancel(f"pilot pressed {cmd.upper()}", crashed=cmd == "kill" and bool(st.is_flying))
        if cmd in ("takeoff", "race:go", "race:virtual") and getattr(self, "sim_course_pending", None):
            self.log(f"SIM COURSE: {self.sim_course_pending} not loaded ({cmd} first)")
            self.sim_course_pending = None
            self.showcase_go = False
        if cmd in ("race:go", "race:virtual", "race:practice"):
            # PRACTICE (real gates, hub button): a short run - PRACTICE_BUTTON_GATES gates, land, the verdict card
            self.practice_run = cmd == "race:practice"
            cmd = "race:go" if cmd == "race:practice" else cmd
        if cmd in ("race:go", "race:virtual"):
            # RACE HEARTBEAT: 3-2-1-GO -> take off -> autonomous laps -> land -> time saved to the leaderboard
            if director is not None:
                if director.active:
                    director.cancel("restarted")
                why = self._race_no_go(st)
                if why:
                    self.notice = (f"NO GO - {why}", time.time() + 6)
                    self.log(f"[race] NO GO: {why}")
                    return
                director.start(t, virtual=cmd == "race:virtual")
                self.last_cmd = "RACE: COUNTDOWN"
            return
        if cmd == "race:dismiss":
            if director is not None:
                director.dismiss()
            return
        if cmd == "kill":
            self.drone.emergency()
            self.rth = None
            self.brain.reset()
            self.last_cmd = "EMERGENCY KILL"
            self.log("!!! EMERGENCY MOTOR KILL !!!")
        elif cmd == "land":
            self.rth = None
            self.brain.reset()
            if getattr(st, "busy", "") in ("sdk", "go", "turn") and hasattr(self.drone, "stop_move"):
                self.drone.stop_move()                     # (a LAND queued behind a precise move would wait for it)
            self.drone.set_rc(0, 0, 0, 0)
            self.drone.land()
            self.last_cmd = "LAND"
            self.log("LAND commanded")
        elif cmd == "takeoff":
            if st.is_flying or st.busy:
                if st.is_flying and not st.busy:
                    self._tell("TAKEOFF: already flying")
                return
            reason = None
            if st.battery < config.MIN_TAKEOFF_BATTERY:
                reason = f"TAKEOFF REFUSED: battery {st.battery}% < {config.MIN_TAKEOFF_BATTERY}%" + \
                         (" - press SWAP BATTERY (F8)" if getattr(self.drone, "is_sim", False) else "")
            elif st.temph >= config.TEMP_LAND_C:
                from .units import temp
                reason = f"TAKEOFF REFUSED: drone too hot ({temp(st.temph)}) - power off a few minutes to cool"
            elif st.link_age > config.LINK_LOST_S:
                reason = "TAKEOFF REFUSED: no telemetry from drone"
            if reason:
                self.log(reason)
                self.notice = (reason, time.time() + 5)
                return
            self.drone.takeoff()
            self.last_cmd = "TAKEOFF"
            self.log("TAKEOFF commanded")
        elif cmd.startswith("move:") or cmd.startswith("turn:"):
            # PRECISE racer: one SDK move / turn, flown by the Tello's own position hold (drone.move_rel / turn)
            if not st.is_flying or self.paused:          # (link lost / video stall / geofence: no new moves)
                if self.paused:
                    self.log(f"[precise] move held - safety pause ({cmd})")
                    if hasattr(self.drone, "sdk_fail") and not getattr(self.drone, "is_sim", False):
                        self.drone.sdk_fail = getattr(self.drone, "sdk_fail", 0) + 1
                return
            try:
                if cmd.startswith("move:"):
                    f, r, u, s = (float(v) for v in cmd[5:].split(","))
                    self.drone.move_rel(f, r, u, s)
                else:
                    self.drone.turn(float(cmd[5:]))
            except (ValueError, AttributeError) as e:
                self.log(f"[precise] bad move '{cmd}': {e}")
        elif cmd == "precise:hit":
            # the precise racer HIT something: stop the move, the race is a CRASHED DNF (not 'pilot pressed HOVER' -
            # that would have been saved as FINISHED and fed the leaderboard / learning)
            if getattr(st, "busy", "") in ("sdk", "go", "turn") and hasattr(self.drone, "stop_move"):
                self.drone.stop_move()
            if getattr(self, "director", None) is not None:
                self.director.cancel("hit a gate / obstacle", crashed=True)
            self.brain.abort()
            self.last_cmd = "HIT - STOPPED"
        elif cmd == "hover":
            self.rth = None
            if getattr(st, "busy", "") in ("sdk", "go", "turn") and hasattr(self.drone, "stop_move"):
                self.drone.stop_move()                     # a precise move under way: stop it NOW (never a land)
            self.brain.abort()
            m = self.manual()
            if m:
                m.sp.air_brake()
            self.last_cmd = "HOVER / ABORT"
            self.log("HOVER - autonomy aborted")
        elif cmd == "rth:stay":                           # home, but don't land: just hover there
            self.rth = None
            self.last_cmd = "HOVER AT HOME"
            self.log("RTH: staying in the air at home (land with L when ready)")
        elif cmd == "rth":
            if st.is_flying:
                path = None
                here = (self.odom.x, self.odom.y)
                if config.MAP_ON and self.map.scans and self.map.obstacle_on_line(here, (0.0, 0.0)):
                    path = self.map.plan(here, (0.0, 0.0))     # mapped obstacle in the way: go round it
                self.rth = ReturnHome(self.log, path=path)
                self.brain.abort()
                self.last_cmd = "RETURN HOME"
                self.log(f"RTH: {self.odom.distance:.0f}cm to home (dead reckoning)"
                         + (f" - planned round mapped obstacles, {len(path)} waypoint(s)" if path else ""))
            else:
                self._tell("RETURN HOME: not flying")
        elif cmd == "flip":
            m = self.manual()
            if m and self.brain is m:
                if st.is_flying:
                    m.flip_req = True
                    self.last_cmd = "FLIP"
                else:
                    self._tell("FLIP: take off first")
            else:
                self._tell("FLIP only in MANUAL mode (F1)")
        elif cmd.startswith("flip:"):
            self._flip(cmd.split(":", 1)[1], st, t)
        elif cmd == "go":
            self._do("go")
        elif cmd.startswith("speed:"):
            self.set_speed_mode(cmd.split(":", 1)[1])
        elif cmd.startswith("pad:"):
            self._pad(cmd.split(":", 1)[1])
        elif cmd == "ar" or cmd.startswith("ar:"):
            # VIRTUAL race gates (drawn on the live video): ar = on / off, ar:manual = you fly them,
            # ar:auto = the racer flies them (it 'sees' the virtual gates), ar:next = other layout
            from .controllers import GateBrain
            sub = cmd.split(":", 1)[1] if ":" in cmd else "toggle"
            if sub == "style":
                config.AR_GATE_STYLE = "hoop" if config.AR_GATE_STYLE == "square" else "square"
                self.last_cmd = f"VIRTUAL GATES: {config.AR_GATE_STYLE.upper()}"
                return
            if sub in ("laps+", "laps-"):
                self.ar.target_laps = max(0, min(20, self.ar.target_laps + (1 if sub == "laps+" else -1)))
                return
            if sub == "room":                              # ROOM: the classroom size the course must fit inside
                from .arcourse import pad_text, room_pads
                opts = [tuple(p) for p in config.AR_ROOM_PRESETS]
                cur = tuple(config.AR_ROOM_CM) if config.AR_ROOM_CM else None
                config.AR_ROOM_CM = opts[(opts.index(cur) + 1) % len(opts)] if cur in opts else opts[0]
                _save_room(config.AR_ROOM_CM)              # remembered for the next launch (11-16: it wasn't)
                L, W = config.AR_ROOM_CM
                pads = pad_text(room_pads())
                self.last_cmd = f"ROOM {L / 100:.1f} x {W / 100:.1f} m"
                self.notice = (f"ROOM {L / 100:.1f} x {W / 100:.1f} m - take off {config.AR_START_BACK_CM / 100:.1f} m "
                               f"from the back wall, facing down the room"
                               + (" | PADS " + "  ".join(pads) if pads else ""), time.time() + 10)
                self.log(f"[AR] room set to {L / 100:.1f} x {W / 100:.1f} m" + ("; pads " + "; ".join(pads) if pads else ""))
                if self.ar.active and st.is_flying:
                    if isinstance(self.brain, GateBrain):
                        self.brain.reset()
                    self.ar.build(self.odom, self._cam_height(st))
                return
            if sub in ("next", "prev", "random"):
                names = list(LAYOUTS)
                if sub == "random":                        # NEW RANDOM: an unknown 10-gate layout, new every build
                    self.ar.layout = next(n for n in names if LAYOUTS[n] is None)
                else:
                    self.ar.layout = names[(names.index(self.ar.layout) + (1 if sub == "next" else -1)) % len(names)]
                if self.ar.active:
                    self.brain.reset()
                    self.ar.build(self.odom, self._cam_height(st))
                    self.last_cmd = f"VIRTUAL COURSE: {self.ar.layout.upper()}"
                else:
                    self.last_cmd = f"VIRTUAL LAYOUT: {self.ar.layout.upper()}"
                    self.notice = (f"VIRTUAL LAYOUT {self.ar.layout.upper()} - GATES ON (K) builds it in front of "
                                   f"the drone" + ("" if st.is_flying else " (take off first)"), time.time() + 4)
                return
            if sub in ("restart", "here"):
                if not self.ar.active or not st.is_flying:
                    self.notice = ("VIRTUAL GATES are off - take off, then GATES ON (K)" if not self.ar.active else
                                   "VIRTUAL GATES: take off first", time.time() + 4)
                    return
                if isinstance(self.brain, GateBrain):
                    self.brain.reset()                     # racer stops and forgets its lap
                if sub == "here":                          # BUILD HERE: new course around where the drone is now
                    self.ar.build(self.odom, self._cam_height(st))
                    self._ar_restarted()
                    self.last_cmd = "VIRTUAL COURSE BUILT HERE"
                    return
                # RESTART: fly back to the start line (where the course was built), face gate 1, laps reset
                self.ar.reset_run()
                self.ar_return = {"auto": isinstance(self.brain, GateBrain), "t0": t}
                self.rth = None
                self.last_cmd = "VIRTUAL RACE RESTART"
                self.log("[AR] RESTART - flying back to the start line")
                return
            if sub == "toggle" and self.ar.active:
                if isinstance(self.brain, GateBrain):
                    self.brain.abort()                     # racing virtual gates that just vanished -> hover
                self.ar.stop()
                self.last_cmd = "VIRTUAL GATES OFF"
                return
            if not st.is_flying:
                self.notice = ("VIRTUAL GATES: take off first, in open space", time.time() + 4)
                self.log(self.notice[0])
                return
            if not self.ar.active:
                self.ar.build(self.odom, self._cam_height(st))
            self.last_cmd = "VIRTUAL GATES ON"
            if sub == "manual":
                name, _ = self._brain_of(ManualBrain)
                if name:
                    self._activate(name)                   # sticks / keyboard / PS4
                self.last_cmd = "VIRTUAL GATES - MANUAL"
            elif sub == "auto":
                name, gb = self._brain_of(GateBrain)
                if gb is not None:
                    self._activate(name)
                    gb.reset()
                    gb.start(self._ctx)                    # same racer as real gates
                self.last_cmd = "VIRTUAL GATES - AUTO RACE"
        elif cmd.startswith("gateprof:"):
            from .detection import apply_gate_profile
            lab = apply_gate_profile(cmd.split(":", 1)[1])
            if self.ar.active and st.is_flying:            # virtual gates take the new size too
                self.ar.build(self.odom, self._cam_height(st))
            self.last_cmd = f"GATES {lab}"
            self.log(f"[gates] profile -> {lab}")
            w = getattr(self.drone, "world", None)
            from . import courselib
            if getattr(self.drone, "is_sim", False) and getattr(w, "course_name", None) in courselib.LIBRARY:
                # simulator: the physical gates are built at the profile's size - rebuild them, or the vision expects
                # 150 cm gates while the course still has 60 cm ones (every distance wrong, the race fails)
                if st.is_flying or st.busy:                # (no forced landing: rebuilt once it is down)
                    self.sim_course_pending = w.course_name
                    self.notice = (f"GATES {lab} - the simulator gates change size after landing", time.time() + 5)
                else:
                    self._sim_course(w.course_name, st)
                    self.notice = (f"GATES {lab} - simulator gates rebuilt at the new size", time.time() + 4)
            else:
                self.notice = (f"GATES {lab}", time.time() + 3)
        elif cmd == "padbtn:cross":
            # Cross: landed = TAKEOFF; flying = GO / FOLLOW the locked target (person -> follow them,
            # object -> fly to it and stop ~1 m away, no contact); race / course = start
            self._go_follow(st, t)
        elif cmd.startswith("padbtn:"):
            # controller face buttons: MANUAL = flip / flight mode; any other mode = lock-on actions
            # (Square TAG · Triangle TOUCH · R2+Square RAM - RAM is still refused on people by lock-on)
            b = cmd.split(":", 1)[1]
            if isinstance(self.brain, ManualBrain) and b in ("square", "triangle"):
                self.handle("flip" if b == "square" else "flightmode:NEXT", t)
            elif not st.is_flying:
                self._tell("take off first (Cross / E)")
            else:
                act = {"square": "TAG", "triangle": "TOUCH", "ram": "RAM"}[b]
                self._do(f"act:{act}")
                self.last_cmd = f"{act} (controller)"
        elif cmd.startswith("flightmode:"):
            m = self.manual()
            if m:
                mode = cmd.split(":", 1)[1]
                m.sp.cycle() if mode == "NEXT" else m.sp.set_mode(mode)
                self.last_cmd = f"FLIGHT MODE {m.sp.mode}"
                self.log(f"flight mode -> {m.sp.mode}")
        elif cmd == "airbrake":
            m = self.manual()
            if m and st.is_flying:
                m.sp.air_brake()
                self.last_cmd = "AIR BRAKE"
            else:
                self._tell("AIR BRAKE: " + ("not flying" if m else "no manual flight in this app"))
        elif cmd.startswith("brain:"):
            name = cmd.split(":", 1)[1]
            if name == "NEXT":
                name = self.order[(self.order.index(self.active) + 1) % len(self.order)]
            elif name.isdigit():
                i = int(name)
                name = self.order[i] if i < len(self.order) else self.active
            if name in self.brains and name != self.active:
                self.brain.reset()
                self.active = name
                self.brain.reset()
                self.rth = None
                self.last_cmd = f"MODE {name}"
                self.log(f"autonomy mode -> {name}")
        elif cmd.startswith("gesture:"):
            try:
                g = Gesture(cmd.split(":", 1)[1])
            except ValueError:
                return
            self._gesture(g, virtual=True)
        elif cmd == "resethome":
            self.odom.reset(st.yaw)
            self.last_cmd = "HOME RESET"
            self._tell("HOME point reset to here")
        elif cmd == "padland":
            # precision landing on the mission pad below: the Tello centres itself over it, then lands
            if not st.is_flying or st.busy:
                if not st.is_flying:
                    self._tell("PAD LAND: not flying")
                return
            if st.pad_id < 1:
                self.notice = ("PAD LAND: no mission pad below (fly over one, 0.3-1.2 m up)", time.time() + 4)
                self.log(self.notice[0])
                return
            self.rth = None
            self.brain.reset()
            self.drone.set_rc(0, 0, 0, 0)
            self.drone.pad_go(0, 0, config.PAD_LAND_HEIGHT_CM, 30, st.pad_id, then_land=True)
            self.last_cmd = f"PAD LAND m{st.pad_id}"
            self.log(f"precision landing on mission pad m{st.pad_id}")
        elif cmd.startswith("show:"):
            # choreography: SHOW 1 / 2 / 3 (swarm station sends it to every selected drone at the same moment)
            from .choreo import ShowBrain
            name, sb = self._brain_of(ShowBrain)
            if sb is None or self._ctx is None:
                return
            arg = cmd.split(":", 1)[1]
            if arg == "stop":
                sb.abort()
                return
            self.rth = None
            self._activate(name)
            if sb.start(int(arg), self._ctx):
                self.last_cmd = f"SHOW {arg}"
        elif cmd.startswith("do:"):
            self._do(cmd[3:])
        elif cmd.startswith("dist:"):
            step = 50 if cmd.endswith("+") else -50
            config.FOLLOW_DISTANCE_CM = int(max(config.FOLLOW_MIN_DISTANCE_CM + 30,
                                                min(800, config.FOLLOW_DISTANCE_CM + step)))
            self.last_cmd = f"FOLLOW DIST {config.FOLLOW_DISTANCE_CM}cm"
            self.log(f"follow distance -> {config.FOLLOW_DISTANCE_CM} cm")
        elif cmd == "quit":
            self.quit = True

    def set_speed_mode(self, m):
        names = list(config.SPEED_MODES)
        i = names.index(self.speed_mode)
        if m in ("NEXT", "+", "UP"):
            m = names[min(i + 1, len(names) - 1)] if m != "NEXT" else names[(i + 1) % len(names)]
        elif m in ("-", "DOWN"):
            m = names[max(i - 1, 0)]
        if m in config.SPEED_MODES:
            setter = getattr(self.drone, "set_sport", None)
            if m == "SPORT":
                why = setter(True) if setter else "this drone has no SPORT"
                if why:                                   # real Tello without a passed fast-mode probe: refuse
                    self.log(f"SPORT refused: {why}")
                    self.notice = (f"SPORT refused - {why}", time.time() + 6)
                    return
            elif self.speed_mode == "SPORT" and setter:
                setter(False)
            self.speed_mode = m
            self.last_cmd = f"SPEED {m}"
            self.log(f"speed mode -> {m} (autonomy max {config.SPEED_MODES[m]['cap']}%, "
                     f"manual {int(config.SPEED_MODES[m]['manual'] * 100)}%)")

    def _est_step(self, st, t, dt, flying):
        """PLAN_440 Phase A: the Kalman estimator in SHADOW mode - fed every tick, logged beside the odometry (and,
        in the simulator, both measured against the true position). Nothing flies on it yet."""
        if not config.EST_SHADOW:
            return
        from .estimator import Estimator, stick_velocity
        o, sim = self.odom, getattr(self.drone, "is_sim", False)
        if self.est is None:
            self.est = Estimator()
        e = self.est
        e.lag_s = config.SIM_RC_LAG_S if sim else config.REAL_RC_LAG_S
        e.tau_s = config.SIM_TAU_S if sim else config.ODOM_CMD_TAU_S
        h = float(self._h_est if self._h_est is not None else st.height)
        w = getattr(self.drone, "world", None)
        if not flying or o.calibrating:                   # held at the odometry's home until the flight really starts
            if self._est_flying:
                self._est_summary()                       # landed: how it did this flight
            e.reset(o.x, o.y, h)
            self._est_flying, self._est_t = False, t
            self._est_origin = (w.pos.copy(), w.yaw) if w is not None else None
            return
        if not self._est_flying:
            self.est_stats = {"n": 0, "est": 0.0, "odom": 0.0, "est_max": 0.0, "odom_max": 0.0}
            self._est_flying, self._est_t = True, t
        e.command(t, stick_velocity(self.rc, o.heading, getattr(self.drone, "v_full", config.RC_MAX_SPEED_CMS),
                                    getattr(self.drone, "real_model", True)))
        e.predict(t, dt)
        if o.measured:                                    # the Tello's own velocity, when it really reports motion
            e.update_velocity(o.vx, o.vy)
        e.update_height(h)
        if config.EST_FLY:                                # Phase C: the racer flies on the estimate
            o.on_nudge = self._est_shift                  # map corrections (loop closure, scan match) move it too
            o.x, o.y = float(e.pos[0]), float(e.pos[1])
        else:
            o.on_nudge = None
        truth = self._est_truth(w)
        if truth is not None:
            s = self.est_stats
            de = math.hypot(e.pos[0] - truth[0], e.pos[1] - truth[1])
            do = math.hypot(o.x - truth[0], o.y - truth[1])
            s["n"] += 1
            s["est"] += de
            s["odom"] += do
            s["est_max"], s["odom_max"] = max(s["est_max"], de), max(s["odom_max"], do)
        if t - self._est_t >= config.EST_LOG_S:
            self._est_t = t
            line = (f"[est] est ({e.pos[0]:.0f}, {e.pos[1]:.0f}) +-{e.sigma:.0f} cm  v {math.hypot(*e.vel[:2]):.0f} cm/s"
                    f" | odom ({o.x:.0f}, {o.y:.0f})")
            if truth is not None:
                line += f" | truth ({truth[0]:.0f}, {truth[1]:.0f}): est off {de:.0f}, odom off {do:.0f} cm"
            self.log(line)

    def _est_shift(self, dx, dy):
        if self.est is not None:
            self.est.s[0] += dx
            self.est.s[1] += dy

    def _est_truth(self, w):
        """Simulator only: the true position in the odometry frame (x along the take-off heading, y right)."""
        org = self._est_origin
        if w is None or org is None:
            return None
        from .sim import _yaw_vecs
        fwd, right = _yaw_vecs(org[1])
        d = w.pos - org[0]
        return float(d @ fwd), float(d @ right)

    def _est_summary(self):
        s, e = self.est_stats, self.est
        if s is not None and e is not None:
            s["counts"] = dict(e.counts)                  # (the estimator resets on the ground - keep them here)
        kinds = ", ".join(f"{k} {n}" for k, n in sorted(e.counts.items())) if e is not None else ""
        if s and s["n"]:
            self.log(f"[est] flight: estimator off by avg {s['est'] / s['n']:.0f} / worst {s['est_max']:.0f} cm, "
                     f"odometry avg {s['odom'] / s['n']:.0f} / worst {s['odom_max']:.0f} cm ({kinds})")
        elif kinds:
            self.log(f"[est] flight: {kinds}")

    def _pad_anchor(self, st):
        """Mission pads as absolute landmarks: the first time the drone is centred over a pad, its odometry
        position is remembered; every later time it's centred over it, odometry is pulled back there (kills
        dead-reckoning drift). Only near the pad centre, so the pad's own axis convention doesn't matter."""
        if not st.is_flying or st.pad_id < 1:
            return
        off = math.hypot(st.pad_x, st.pad_y)                  # how far off the pad's centre (cm)
        known = config.PAD_MAP
        if not known and self.ar.active:                      # virtual race room: the pads under the course's gates
            from .arcourse import room_pads
            known = room_pads()
        # virtual race over KNOWN pads: any sighting counts, weighted by how far off-centre it is (only centred ones
        # used to: once drift passed 20 cm the drone flew past every pad and never re-anchored)
        wide = self.ar.active and st.pad_id in known
        if off > (config.AR_PAD_CAPTURE_CM if wide else config.PAD_ANCHOR_CM):
            return
        pads = self.__dict__.setdefault("pad_map", {})
        here = (self.odom.x, self.odom.y)
        if st.pad_id in known:                                # pad at a KNOWN spot = absolute fiducial fix
            px, py = known[st.pad_id]
            sig = max(8.0, off) if wide else 8.0
            if self.est is not None:
                self.est.update_position(px, py, sig, "pad")
            if self.odom.fix(px, py, sig, f"pad m{st.pad_id}") and st.pad_id not in pads:
                pads[st.pad_id] = (px, py)
                self.log(f"[pads] mission pad m{st.pad_id} (known spot) - position fixed")
            return
        if st.pad_id not in pads:
            pads[st.pad_id] = here
            self.log(f"[pads] mission pad m{st.pad_id} mapped at ({here[0]:.0f}, {here[1]:.0f}) cm")
            return
        px, py = pads[st.pad_id]
        if self.est is not None:
            self.est.update_position(px, py, 15.0, "pad")
        self.odom.fix(px, py, 15.0, f"pad m{st.pad_id}")       # revisit: pull back to where it was first seen

    def _apply_speed_mode(self, rc, autonomous):
        sm = config.SPEED_MODES[self.speed_mode]
        for b in self.brains.values():
            if isinstance(b, ManualBrain):
                b.sp.speed_scale = sm["manual"]
            if type(b).__name__ == "GateBrain" or hasattr(b, "level_cap"):
                # (11-13 real: 'hasattr' was never true for the racer - the speed mode's and the small room's caps
                # were silently skipped, and it committed at 94 cm/s through gates 1.7 m apart)
                b.level_cap = sm["gate_max"]
                if self.ar.active and getattr(self.ar, "room", None) is not None:   # small room: gates close together
                    b.level_cap = min(b.level_cap, getattr(self.ar, "level_cap", 5))
        self._override_sp.speed_scale = sm["manual"]
        if not autonomous:
            return rc
        cap = sm["cap"]
        lr, fb, ud, yw = rc
        return (max(-cap, min(cap, lr)), max(-cap, min(cap, fb)), ud, yw)

    def _flip(self, d, st, t):
        """Explicit-direction flip (touch buttons / D-pad / keys) - any manual flight mode, with checks."""
        if d not in ("f", "b", "l", "r"):
            return
        reason = None
        if not (isinstance(self.brain, ManualBrain) or getattr(self.brain, "allows_flips", False)):
            reason = "flips only in MANUAL mode (or a SHOW)"
        elif not st.is_flying:
            reason = "not flying"
        elif st.busy:                                    # (real log: "not flying" shown mid-air during a flip)
            reason = f"busy ({st.busy}) - wait for it to finish"
        elif st.battery < config.FLIP_MIN_BATTERY:
            reason = f"battery {st.battery}% < {config.FLIP_MIN_BATTERY}% (Tello refuses flips)"
        elif st.tof and st.tof < config.FLIP_MIN_HEIGHT_CM:
            reason = f"too low ({st.tof}cm) - climb to {config.FLIP_MIN_HEIGHT_CM}cm"
        elif time.time() - getattr(self, "_last_flip", 0.0) < 2.0:
            return
        if reason:
            self.log(f"flip refused: {reason}")
            self.notice = (f"FLIP REFUSED: {reason}", time.time() + 3)
            return
        self._last_flip = time.time()
        self.drone.flip(d)
        self.last_cmd = f"FLIP {d.upper()}"
        self.log(f"FLIP {d}")

    def _pad(self, d):
        """D-pad / arrow buttons - meaning depends on the active mode."""
        from .controllers import GateBrain
        b = self.brain
        if isinstance(b, ManualBrain):
            self.handle("flip:" + {"up": "f", "down": "b", "left": "l", "right": "r"}[d])
        elif isinstance(b, GateBrain):
            if d in ("up", "down"):
                self._pilot_race_speed(b, +1 if d == "up" else -1)

    def _pilot_race_speed(self, gb, delta):
        """SPEED - / + from the pilot (buttons, D-pad, J): this race, and - UI_SPEED_SETS_BASE - the level the next
        RACE GO starts at (the race director starts every race at the base level, so a level picked while landed was
        thrown away at GO)."""
        gb.set_speed(delta)
        if config.UI_SPEED_SETS_BASE:
            config.GATE_SPEED_LEVEL = gb.speed
        self.last_cmd = f"RACE SPEED {gb.speed}"
        self.notice = (f"RACE SPEED {gb.speed} / {min(getattr(gb, 'level_cap', 5), len(config.GATE_SPEEDS_CMS))}"
                       + ("  (races start here)" if config.UI_SPEED_SETS_BASE else ""), time.time() + 2.5)

    def _brain_of(self, cls):
        for name, b in self.brains.items():
            if isinstance(b, cls):
                return name, b
        return None, None

    def _activate(self, name):
        """Switch to a brain WITHOUT resetting it if it's already the active one."""
        if name != self.active:
            self.brain.reset()
            self.active = name
            self.brain.reset()
            self.rth = None
            self.log(f"mode -> {name}")

    def _do(self, what):
        """Mission command from the number keys (master) - switches mode as needed."""
        from .controllers import GateBrain
        ctx = self._ctx
        if ctx is None:
            return
        self.last_cmd = f"{what.upper()} (key)"
        if what == "cancel":
            self.rth = None
            self.brain.reset()
            if hasattr(self.brain, "cancel"):
                self.brain.cancel()
            m = self.manual()
            if m:
                m.sp.air_brake()
            self.log("CANCEL - all autonomy stopped, hovering, lock released")
            return
        if what == "go":
            if isinstance(self.brain, GateBrain):
                # every race start goes through the race director: (countdown, take-off,) race, LAND, time saved
                self.handle("race:virtual" if self.ar.active else "race:go", ctx.t)
            return
        if what in ("speed+", "speed-"):
            name, b = self._brain_of(GateBrain)
            if b is not None:
                self._pilot_race_speed(b, +1 if what == "speed+" else -1)
            return
        if what == "gates":
            name, b = self._brain_of(GateBrain)
            if b is None:
                return
            self._activate(name)
            self.handle("race:virtual" if self.ar.active else "race:go", ctx.t)   # via the race director
        self.log(f"COMMAND {what.upper()} -> {self.active}")

    def gesture_from(self, g, src):
        """A confirmed gesture from a secondary source (e.g. the laptop ground-station camera)."""
        self._gesture(g, src=src)

    def _gesture(self, g, virtual=False, src=None):
        ctx = self._ctx
        if ctx is None:
            return
        src = src or ("key" if virtual else "hand")
        if (config.GESTURE_SET == "essential" and not virtual and g != Gesture.NONE
                and g.value not in config.GESTURES_ESSENTIAL):
            return                                         # trimmed set: that one lives on a button / key now
        if g.value == config.GESTURE_TAKEOFF and not ctx.flying and config.GESTURE_TAKEOFF_ENABLED:
            self.log(f"TAKEOFF gesture ({g.value}) [{src}]")
            self.handle("takeoff")
            self.last_cmd = f"TAKEOFF ({src})"
            return
        if self.rth and g in (Gesture.OPEN_PALM, Gesture.FIST):
            self.rth = None
            self.log("RTH cancelled by gesture")
        if isinstance(self.brain, ManualBrain):
            if g == Gesture.THUMBS_DOWN:
                self.handle("land")
            elif g in (Gesture.OPEN_PALM, Gesture.FIST):
                self.handle("hover")
        else:
            self.brain.on_gesture(g, ctx)
        self.last_cmd = f"{g.value} ({src})"
        self.log(f"GESTURE {g.value} [{src}] -> {self.active}")

    # ------------------------------------------------ tick
    def tick(self, t, dt, dets=(), dets_fresh=True, gate_dets=(), hands=(), g_raw=Gesture.NONE,
             g_t=None, g_new=False, sticks=None, video_age=0.0, frame=None, det_period=1 / 15):
        st = self.drone.get_state()
        self.state = st
        flying = st.is_flying
        if flying and not self._was_flying:
            self.odom.reset(st.yaw)
            if config.TAKEOFF_CAL and (config.TAKEOFF_CAL_SIM or not getattr(self.drone, "is_sim", False)):
                self.odom.start_cal(t)                     # hold still a moment: lock home + heading properly
            self.safety.reset()
            from .mapping import OccupancyGrid, PointCloud
            self.map = OccupancyGrid()                    # new home point -> new map (same frame as odometry)
            self._cloud_takeoff(st, PointCloud)           # the 3D map: carry on building this venue's, or start fresh
            self.obst_mem = None
            self.log("airborne - home point set")
            if getattr(self, "spatial", None) is not None:   # spatial map: a new flight (new odometry frame)
                w = getattr(self.drone, "world", None)
                self.spatial.start_flight(sim=getattr(self.drone, "is_sim", False),
                                          course=(f"virtual: {self.ar.layout}" if self.ar.active else
                                                  getattr(w, "course_name", None) or ("sim" if w is not None else "real")))
                for m in (getattr(self, "fiducial_map", None) or {}).values():
                    self.spatial.log_marker(self.spatial.flight, "fiducial", m["id"], m["x"], m["y"],
                                            m.get("z", 0.0), m.get("yaw", 0.0))
                self._sp_passes, self._sp_t = 0, 0.0
        if flying and not self._was_flying:
            self.takeoff_wall = time.time()                   # (the WHAT I LEARNED card counts from here)
            self.flight_kind = None
        if flying:                                            # what this flight was, for the card
            k = {"GATE-RUN": "race", "SHOW": "show", "LOCK-ON": "lock-on", "FOLLOW-ME": "follow"}
            self.flight_kind = k.get(self.active, self.flight_kind or "fly")
        if (not flying and self._was_flying and config.CLOUD_SAVE_PLY and len(self.cloud) > 200
                and getattr(self.drone, "realtime", True)):
            try:                                          # the flight's 3D cloud -> DATA/3D Maps/*.ply + the venue's
                from . import paths
                d = paths.maps()
                os.makedirs(d, exist_ok=True)
                p = self.cloud.save_ply(os.path.join(d, time.strftime("cloud_%Y%m%d_%H%M%S.ply")))
                if config.CLOUD_PERSIST:
                    self.cloud.save_npz(self._venue_path(), getattr(self, "_cloud_yaw", None))
                if p:
                    self.log(f"[map] 3D point cloud saved: {p} ({len(self.cloud.points())} points)")
            except OSError as e:
                self.log(f"[map] point cloud not saved ({e})")
        if not flying and self._was_flying and config.SEEN_ON and getattr(self.drone, "realtime", True):
            try:                                          # the flight's SEEN LOG -> DATA/Learning/Seen/<flight>/
                self.seen.save(self.log)
            except Exception as e:  # never stop a landing over a log
                self.log(f"[seen] log not saved ({type(e).__name__}: {e})")
            from .seenlog import SeenLog
            self.seen = SeenLog(self.log)
        if config.LAG_LEARN:
            # learn the stick lag: what we SENT last tick vs how the drone tilts (saved at every landing)
            if not flying and self._was_flying and getattr(self.drone, "realtime", True):   # (not headless labs)
                learning.save_learned("sim" if getattr(self.drone, "is_sim", False) else "real", self.lag_est,
                                      self.log)
                self.lag_est = learning.LagEstimator()
                if not getattr(self.drone, "is_sim", False):
                    learning.save_gate_size(self.size_est, self.log)
                self.size_est = learning.GateSizeEstimator()
            self.lag_est.update(t, self.rc, st.pitch, st.roll, flying, bool(st.busy))
        self._was_flying = flying
        pend = getattr(self, "sim_course_pending", None)
        if pend and not flying and not st.busy:          # LAND + LOAD: down now -> the picked course
            self._sim_course(pend, st)
        self.odom.update(st, dt, self.rc)
        self._h_est = self._fuse_height(st) if flying else None
        try:
            self._est_step(st, t, dt, flying)
        except Exception as ex:                           # shadow only: it must never stop a flight
            config.EST_SHADOW = False
            self.log(f"[est] estimator stopped ({type(ex).__name__}: {ex}) - flying on as before")
        if not flying:
            self._h_off = None                            # re-learn the offset on the next take-off
        now_w = time.time()
        roll = 0.0 if getattr(self.drone, "is_sim", False) else float(st.roll or 0.0)   # (the sim camera doesn't bank)
        dx_, dy_ = self._display_offset(dt)
        # the drawn gates' HEIGHT reference, smoothed: the fused height jumps when ToF / barometer swap (11-13 real:
        # 83 rejected height readings) and every jump bobbed the virtual gates up and down
        h_now = float(self._cam_height(st) or 0.0)
        hd = getattr(self, "_disp_h", None)
        if hd is None or not flying or abs(h_now - hd) > 80 or dt <= 0:
            hd = h_now
        else:
            hd += (1.0 - math.exp(-dt / config.AR_HEIGHT_SMOOTH_S)) * (h_now - hd)
        self._disp_h = hd
        self.pose_hist.append((now_w, self.odom.x + dx_, self.odom.y + dy_, self.odom.heading, hd, st.pitch, roll))
        if config.AR_LATENCY_LIVE and self.ar.active:
            self.vlat.feed_yaw(now_w, self.odom.heading)
        self._pad_anchor(st)
        if self.ar.active and flying and self.ar_return is None:
            if self.ar.update(self.odom, self._cam_height(st), t) == "finish":
                from .controllers import GateBrain
                if isinstance(self.brain, GateBrain):
                    self.brain.abort()                     # laps done -> the racer hovers (fireworks!)
                self.last_cmd = "VIRTUAL RACE COMPLETE"
        if self.odom.vel_live is False and not self._vel_warned:
            self._vel_warned = True
            self.log("[odom] Tello velocity telemetry reads 0 while moving -> using commanded velocity; "
                     "obstacle guard off (keep the area clear)")
        sticks = sticks or {"roll": 0.0, "pitch": 0.0, "throttle": 0.0, "yaw": 0.0}
        # pitch history on THIS clock (sim time in the simulator) -> the pitch at the gate frame's capture time
        self.pitch_hist.append((t, float(st.pitch)))
        if gate_dets is not self._gate_dets_ref:              # new detections this tick
            self._gate_dets_ref = gate_dets
            virtual = self.ar.active and type(self.brain).__name__ == "GateBrain"   # AR gates: made from the
            lat = 0.0 if virtual else (config.SIM_VIDEO_LATENCY_S if self.drone.is_sim else config.VIDEO_LATENCY_S)
            self._gate_frame_t = t - lat                                           # current pose = no delay
        gate_pitch = self._pitch_at(self._gate_frame_t) if self._gate_frame_t is not None else None
        # drone pose on THIS clock too: gate sightings are placed from where the drone was at the frame's capture
        self.odom_hist.append((t, self.odom.x, self.odom.y, self.odom.heading, self._cam_height(st) or st.height))
        gate_odom = self._odom_at(self._gate_frame_t) if self._gate_frame_t is not None else None
        ctx = TickCtx(t=t, dt=dt, state=st, dets=list(dets), odom=self.odom, flying=flying,
                      sticks=sticks, gate_dets=list(gate_dets), hands=list(hands), dets_fresh=dets_fresh,
                      frame=frame, det_period=max(1 / 60, min(det_period, 1.0)),
                      gate_pitch=gate_pitch, gate_odom=gate_odom,
                      cam_h=self._h_est, real=not getattr(self.drone, "is_sim", False),
                      est=self.est if config.EST_SHADOW and self._est_flying else None)
        self._ctx = ctx
        if g_new:
            fired = self.gfilter.update(g_t if g_t is not None else t, g_raw)
            if fired is not None:
                self._gesture(fired)

        err = getattr(self.drone, "last_error", None)
        if err is not None and err is not getattr(self, "_shown_err", None):
            self._shown_err = err                         # the drone refused a command: say so on screen
            self.notice = (err[0], time.time() + 8)
        d_ov = self.director.update(t, st, ctx) if getattr(self, "director", None) is not None else None
        if config.SHOWCASE and getattr(self.drone, "is_sim", False):
            self._showcase_tick(t, st)
        out = self.brain.update(ctx)
        b = self.brain
        tp = getattr(b, "target_pose", None)
        if (config.SIZE_LEARN and flying and tp is not None and tp.source == "pnp"
                and getattr(b, "last_seen", None) == t and getattr(b, "state", "") == "APPROACH"):
            # how big are these gates really? (vision distance vs real motion on straight runs - learning.py)
            self.size_est.update(t, b.target_id, tp.dist, tp.bearing, self.odom.x, self.odom.y, self.odom.heading,
                                 config.GATE_OPENING_CM)
            live = self.size_est.live_size(config.GATE_OPENING_CM) if config.SIZE_LEARN_LIVE else None
            if live is not None:                          # clearly not the assumed size: switch now, mid-flight
                learning.set_gate_size(live, self.log, " (measured this flight)")
        if config.GATE_DATASET and flying and not getattr(self.drone, "is_sim", False):
            self._gate_dataset(ctx, t)
        if flying and getattr(self, "spatial", None) is not None and self.spatial.flight is not None:
            self._spatial_tick(t, st, dets)
        if d_ov:
            self._track_splits(t)
            d_ov["splits"] = self.race_splits
            out.overlay["race_director"] = d_ov
            if d_ov["phase"] == "COUNTDOWN":
                out.status, out.color = f"RACE STARTS IN {d_ov['count']}", (0, 255, 255)
            elif d_ov["phase"] == "TAKEOFF":
                out.status, out.color = "RACE - TAKING OFF", (0, 255, 255)
        if out.action:
            if out.action.startswith("flip:"):
                if flying:
                    self.drone.flip(out.action.split(":")[1])
                    self.log(f"FLIP {out.action.split(':')[1]}")
            else:
                self.handle(out.action, t)
        rc, status, color = out.rc, out.status, out.color

        if self.rth is not None:
            if max(abs(v) for v in sticks.values()) > 0.3:
                self.rth = None
                self.log("RTH cancelled by stick input")
            else:
                rc, act, status = self.rth.update(ctx)
                color = (0, 200, 255)
                if act:
                    self.rth = None
                    self.handle(act, t)                     # land, or padland over a mission pad
                elif getattr(self.rth, "phase", "") == "HOME":   # arrived: ask before landing
                    out.overlay["prompt"] = [("LAND HERE", self.rth.home_act), ("STAY HOVERING", "rth:stay")]

        if self.ar_return is not None:
            if max(abs(v) for v in sticks.values()) > 0.3 or not flying or not self.ar.active:
                self.ar_return = None
                self.log("[AR] return to start cancelled")
            else:
                rc, done = self._ar_return_rc(st)
                status, color = "VIRTUAL RACE - RETURNING TO START LINE", (0, 200, 255)
                if done:
                    auto = self.ar_return["auto"]
                    self.ar_return = None
                    self.ar.reset_run()
                    self.log("[AR] at the start line - GO! (fly through gate 1)")
                    if auto:
                        self._ar_restarted()

        # ---- TAKE-OFF CALIBRATION: hold still TAKEOFF_CAL_S right after take-off - home heading, velocity bias and
        # floor offset from the whole hover, home locked there (any stick input skips it: the pilot always wins)
        if self.odom.calibrating:
            if max(abs(v) for v in sticks.values()) > 0.15 or not flying:
                self.odom.cancel_cal()
                self.log("[cal] take-off calibration skipped (sticks moved) - home = where it took off")
            elif self.odom.cal_sample(st, t):
                r = self.odom.cal_result or {}
                self.log(f"[cal] home locked: heading from {r.get('samples', 0)} readings (spread "
                         f"{r.get('yaw_spread', 0)} deg), velocity bias {r.get('vel_bias')}"
                         + (" removed" if r.get("bias_used") else "") +
                         (f", floor offset {r['floor_off']:.0f} cm" if r.get("floor_off") is not None else ""))
            else:
                left = max(0.0, config.TAKEOFF_CAL_S - (t - self.odom.cal["t0"]))
                rc = (0, 0, 0, 0)
                status, color = f"CALIBRATING - holding still {left:.1f} s (home + heading lock)", (255, 255, 0)

        # ---- keyboard / gamepad / phone sticks ALWAYS win, in every mode
        manual = isinstance(self.brain, ManualBrain) and not self.brain.autonomous     # (MAP ROOM's AUTO SCAN: not)
        if not manual and max(abs(v) for v in sticks.values()) > 0.15:
            if not self._override:
                self._override = True
                self.rth = None
                if getattr(st, "busy", "") in ("sdk", "go", "turn") and hasattr(self.drone, "stop_move"):
                    self.drone.stop_move()                 # sticks win over a precise move too
                self.brain.on_override()
                if t - getattr(self, "_override_log_t", -99.0) > 10.0:     # (real logs: 30 lines in a minute)
                    self._override_log_t = t
                    self.log("MANUAL OVERRIDE - sticks have control (autonomy stopped)")
            rc = self._override_sp.process(sticks, dt)
            status, color = "MANUAL OVERRIDE (release sticks to hover)", (0, 165, 255)
        elif self._override and max(abs(v) for v in sticks.values()) <= 0.05:
            self._override = False
        rc, obst_warn = self._avoid(rc, flying, st)
        rc, wall_warn = self._room_guard(rc, flying)
        obst_warn = obst_warn or wall_warn
        # ACT on position uncertainty (the AIGP-3385 lesson): autopilots that steer on the position estimate
        # slow down as it gets unsure, instead of flying confidently to the wrong place
        # (RTH is NOT slowed: getting home matters more than getting home precisely - slowed to 40 % through the
        # real Tello's stick dead band it crawled ~10 cm/s and "went nowhere")
        pos_brain = (self.ar_return is not None
                     or (not self._override and self.active in config.POS_DEPENDENT_MODES))
        if pos_brain and flying and self.odom.sigma > config.POS_SIGMA_SLOW_CM:
            k = max(config.POS_SLOW_MIN, config.POS_SIGMA_SLOW_CM / self.odom.sigma)
            rc = (rc[0] * k, rc[1] * k, rc[2], rc[3])
            obst_warn = obst_warn or f"POSITION UNSURE +-{self.odom.sigma:.0f} cm - slowing ({int(k * 100)} %)"
        autonomous = ((self.brain.autonomous and not self._override) or self.rth is not None
                      or (self.ar_return is not None and not self._override))
        # blocked-motion guard: what we ACTUALLY sent last tick asked for motion, yet we're not
        # moving -> probably pressed against an obstacle
        held = t - getattr(self.brain, "guard_t", -9.0) < 0.6       # the racer's own frame guard is holding it back
        real = not getattr(self.drone, "is_sim", False)
        # (real Tello: more stick needed + its stick lag on top - slow approaches false-fired every 1.2 s on 10-22)
        b_rc = config.REAL_BLOCKED_CMD_RC if real else config.BLOCKED_CMD_RC
        b_time = config.BLOCKED_TIME_S + (config.REAL_STALL_GRACE_S if real else config.SIM_RC_LAG_S)
        if (autonomous and flying and not st.busy and self.odom.measured
                and not self.brain.expects_contact and not held
                and max(abs(self.rc[0]), abs(self.rc[1])) >= b_rc
                and self.odom.speed < config.BLOCKED_SPEED_CMS):
            self._blocked_t = getattr(self, "_blocked_t", 0.0) + dt
            if self._blocked_t >= b_time:
                if hasattr(self.brain, "on_blocked") and self.rth is None and not self._override:
                    # racing: back off and re-approach the same gate - a race isn't cancelled by one bump
                    self.log("[SAFETY] commanded motion but not moving - backing off (race continues)")
                    self.brain.on_blocked(ctx)
                else:
                    self.log("[SAFETY] commanded motion but not moving - obstacle? -> HOVER")
                    self.handle("hover", t)
                rc = (0, 0, 0, 0)
                self._blocked_t = 0.0
        else:
            self._blocked_t = 0.0
        fence = getattr(self.brain, "geofence_cm", None)
        if self.ar.active and self.ar.gates:              # the virtual course IS the venue: it must fit in the fence
            fence = max(fence or config.GEOFENCE_RADIUS_CM, self.ar.reach_cm() + config.AR_FENCE_MARGIN_CM)
        warns, forced, pause = self.safety.evaluate(st, self.odom, flying, video_age, autonomous, fence)
        if obst_warn:
            warns = [obst_warn] + list(warns)
        if forced:
            self.handle(forced, t)
        if self.rth is not None and st.link_age <= config.LINK_LOST_S:
            pause = False                                     # RTH IS the answer to the geofence / video stall
        self.paused = pause and autonomous and not self.brain.committed
        if self.paused:
            rc = (0, 0, 0, 0)
            status = "PAUSED (safety) - " + status
        rc = self._apply_speed_mode(rc, autonomous)
        if not flying or st.busy:
            rc = (0, 0, 0, 0)
        rc = self.safety.limit_rc(rc, st)
        rc = tuple(int(round(max(-100, min(100, v)))) for v in rc)
        # Autonomy is tuned (and simulated) with rc 100 = RC_MAX_SPEED_CMS. A real Tello in SDK mode flies
        # ~TELLO_RC_FULL_CMS at rc 100, so autonomous horizontal commands are scaled down to keep the same
        # real speeds; manual sticks go out unscaled (full stick = the drone's full SDK speed).
        k = config.RC_MAX_SPEED_CMS / getattr(self.drone, "v_full", config.RC_MAX_SPEED_CMS)
        # SPORT (Tello Fast mode, ~25 deg tilt) only ever for the pilot's own sticks - the autopilots are tuned for
        # SDK speeds and would overshoot everything at 3x the speed per stick
        self.drone.sport_now = self.speed_mode == "SPORT" and not autonomous and flying
        if autonomous:
            sent = (int(round(rc[0] * k)), int(round(rc[1] * k)), rc[2], rc[3])
            if getattr(self.drone, "real_model", False):
                sent = (_deadband_comp(sent[0]), _deadband_comp(sent[1]), sent[2], sent[3])
            self.rc = rc
        else:
            sent = rc
            self.rc = (rc[0] / k, rc[1] / k, rc[2], rc[3])        # odometry: in autonomy (tuned) units
        self.drone.set_rc(*sent)
        return TickResult(st, out, rc, status, color, warns, self.paused)


# ====================================================================== LIVE
def _message_box(title, text):
    """A Windows message box (the desktop app runs without a console); no-op elsewhere / headless."""
    if os.environ.get("HORUS_APP") != "1":
        return
    try:
        import ctypes
        ctypes.windll.user32.MessageBoxW(None, text, title, 0x30)        # MB_ICONWARNING
    except Exception:
        pass


def base_parser(desc):
    p = argparse.ArgumentParser(description=desc)
    p.add_argument("--sim", action="store_true", help="fly the built-in simulator instead of the Tello")
    p.add_argument("--webcam-cam", type=int, default=None, metavar="IDX",
                   help="simulated drone, but use this webcam as its camera (tests real YOLO/gestures)")
    p.add_argument("--gestures", choices=["webcam", "drone", "none"], default=None,
                   help="where to read hand gestures from")
    p.add_argument("--port", type=int, default=config.WEB_PORT)
    p.add_argument("--record", action="store_true", help="save OSD video to logs/")
    p.add_argument("--plain", action="store_true", help="plain terminal output (no live dashboard)")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--no-detect", action="store_true", help="disable object detection (faster)")
    p.add_argument("--autoquit", type=float, default=0, help=argparse.SUPPRESS)
    p.add_argument("--snapshot", default=None, help=argparse.SUPPRESS)
    p.add_argument("--script", default=None, help=argparse.SUPPRESS)   # "t:cmd,t:cmd" for smoke tests
    return p


class LiveSession:
    def __init__(self, app, brains, active, args, detectors=None, gestures=None, gate_brains=(),
                 station=False, master_keys=False):
        """detectors: {brain_name: 'det' | 'pose' | 'none'}
        gestures:  {brain_name: 'webcam' | 'drone' | 'none'}  (overridden by --gestures)
        station:   split screen - laptop camera on the right half, its gestures also command
        master_keys: number keys 1-9,0 are mission commands (see MASTER_KEYS)"""
        self.station = station
        self.master_keys = master_keys
        self.app = app
        self.brains = brains
        self.active = active
        self.args = args
        self.detector_kind = detectors or {}
        self.gesture_map = gestures or {}
        self.gesture_kind = "none"
        self.gate_brains = set(gate_brains)
        self.win = f"{app} - FLIGHT HUB"
        self.station_win = f"{app} - GROUND CONTROL"
        self.show_help = False
        self._pending = []
        self._was_airborne = False
        from .hud import default_state
        self.hub = default_state()                       # FLIGHT HUB: action bar / map / details / edges
        self.sections = dict(ui.SEC_DEFAULT)             # GROUND CONTROL sections open / closed
        self.course_page = False                         # FLIGHT HUB course picker open (simulator)
        self._hub_saved = None                           # CLEAN VIEW: the panels to bring back
        self.headless = False                            # True: no OpenCV windows, no browser (tools/ui_monkey.py)
        self.station_gestures = config.STATION_GESTURES_ON   # G toggles laptop-camera gestures
        self._load_view()

    # ------------------------------------------------ the view remembered between sessions
    VIEW_EVENTS = ("ui:map", "ui:actions", "ui:details", "ui:edges", "ui:info", "ui:clean", "ui:hudstyle", "ui:view")

    def _load_view(self):
        """FLIGHT HUB panels / EDGES, HUD look, simulator view, GROUND CONTROL sections as they were left last time."""
        if not config.UI_REMEMBER_VIEW:
            return
        import json
        try:
            with open(config.UI_PREFS_FILE, encoding="utf-8") as f:
                p = json.load(f)
        except (OSError, ValueError):
            return
        if not isinstance(p, dict):
            return
        for k, v in (p.get("hub") or {}).items():
            if k in self.hub and isinstance(v, bool):
                self.hub[k] = v
        for k, v in (p.get("sections") or {}).items():
            if k in self.sections and isinstance(v, bool):
                self.sections[k] = v
        if p.get("hud_style") in ("clean", "classic"):
            config.HUD_STYLE = p["hud_style"]
        if p.get("sim_view") in ("FPV", "CHASE", "SPLIT"):
            config.SIM_VIEW = p["sim_view"]
        if p.get("cloud_view") in ("BIG", "CORNER", "OFF"):
            config.STATION_CLOUD_VIEW = p["cloud_view"]
        if p.get("cloud_colour") in ("CAMERA", "HEIGHT"):
            config.STATION_CLOUD_COLOUR = p["cloud_colour"]
        if isinstance(p.get("advanced"), bool):
            config.STATION_ADVANCED = p["advanced"]
        if isinstance(p.get("rail"), bool):
            config.STATION_RAIL = p["rail"]
        if isinstance(p.get("humans"), bool) and isinstance(p.get("objects"), bool) and (p["humans"] or p["objects"]):
            config.DETECT_HUMANS, config.DETECT_OBJECTS = p["humans"], p["objects"]

    def _save_view(self):
        if not config.UI_REMEMBER_VIEW:
            return
        import json
        p = {"hub": dict(self.hub), "sections": dict(self.sections), "hud_style": config.HUD_STYLE,
             "sim_view": config.SIM_VIEW, "cloud_view": config.STATION_CLOUD_VIEW,
             "cloud_colour": config.STATION_CLOUD_COLOUR, "advanced": config.STATION_ADVANCED,
             "humans": config.DETECT_HUMANS, "objects": config.DETECT_OBJECTS, "rail": config.STATION_RAIL}
        try:
            d = os.path.dirname(config.UI_PREFS_FILE)
            if d:
                os.makedirs(d, exist_ok=True)
            with open(config.UI_PREFS_FILE, "w", encoding="utf-8") as f:
                json.dump(p, f)
        except OSError:
            pass                                         # (a read-only folder never stops the station)

    def _log(self, msg):
        self.readout.event(msg)

    def run(self):
        from .readout import FlightLog, Readout
        from .inputs import GamepadSticks, InputMux, KeyboardSticks
        self.readout = Readout(self.app, plain=self.args.plain)
        self.readout.flightlog = FlightLog(self.app, kind="sim" if getattr(self.args, "sim", False) else "real")
        log = self._log
        self.readout.start()
        for b in self.brains.values():
            b.log = log
        log(f"{self.app} starting  (log: {self.readout.flightlog.csv_path})")
        if config.DIGEST_AFTER_LANDING and not self.headless:  # tidy DATA by its rules (old / used raw files)
            import threading
            from . import digest
            threading.Thread(target=digest.trim, kwargs=dict(current=os.path.dirname(self.readout.flightlog.csv_path),
                                                            log=log), daemon=True, name="trim").start()
        if config.TUNED_INFO:
            ti = config.TUNED_INFO
            log(f"[tuned] using auto-tuned race settings from {ti['date']} (sim reward {ti['score']}): "
                f"{ti['applied']}  - USE_TUNED_PARAMS = False in config.py to disable")

        try:
            drone = make_drone(self.args, log=log)
            drone.connect()
        except Exception as e:
            self.readout.stop()
            msg = (f"Could not connect to the Tello:\n{e}\n\n- Drone switched on (light blinking)?\n- Laptop on its "
                   "TELLO-xxxxxx Wi-Fi - or, after SWARM setup, on the swarm Wi-Fi?\n- Only one HORUS SKYWORKS open?")
            print(f"\n[ERROR] {msg}")
            _message_box("HORUS SKYWORKS - no drone", msg)          # (the desktop app has no console to read)
            return
        drone.start_video()

        self.drone = drone
        self.detectors = detectors = {}
        det_for = self._det_for

        for name in self.brains:
            det_for(name)
        gate_det = make_gate_detector()
        fidloc = None                                       # (not "fid": that name is the video frame id below)
        if config.FIDUCIALS_ON:                             # ArUco markers at known spots -> absolute position fixes
            from .fiducials import FiducialLocalizer, load_map
            fmap = load_map()
            if drone.is_sim and getattr(getattr(drone, "world", None), "fiducials", None):
                fmap = {m["id"]: m for m in drone.world.fiducials}
            if fmap:
                fidloc = FiducialLocalizer(fmap)
                log(f"[fiducial] {len(fmap)} marker(s) known: ids {sorted(fmap)}")
        last_fid_t = 0.0
        depth = None
        if config.OBSTACLE_AVOID != "off":                  # one-camera depth -> obstacle avoidance
            from .depth import DepthWorker
            depth = DepthWorker(drone, log).start()
        last_depth_sub, last_depth_t = 0.0, 0.0
        recorder = DataRecorder(log)

        gsrcs = {}

        def want_kind(name):
            if not config.GESTURES_ON:
                return "none"            # master switch OFF: no hand reading at all (drone camera included)
            kind = self.args.gestures or self.gesture_map.get(name, "none")
            if kind == "drone" and drone.is_sim and self.args.webcam_cam is None:
                kind = "webcam"          # sim people have no hands - use YOUR hands on the webcam
            if kind == "webcam" and self.station:
                kind = "none"            # the ground-station panel already owns the laptop camera
            return kind

        def gsrc_for(name):
            kind = want_kind(name)
            if kind != self.gesture_kind or kind not in gsrcs:
                for k in list(gsrcs):    # release the webcam / CPU of the old source
                    gsrcs.pop(k).stop()
                src = make_gesture_source(kind, log=log)
                src.start()
                gsrcs[kind] = src
                self.gesture_kind = kind
            return gsrcs[kind]

        gsrc = gsrc_for(self.active)
        kb = KeyboardSticks(self.app)
        kb.start()
        pad = GamepadSticks(log)
        pad.start()
        web = None
        mux = InputMux(kb if kb.ok else None, pad, web)

        core = FlightCore(drone, self.brains, self.active, log)
        if config.SPATIAL_DB:                               # spatial map (gates / people pins / markers) in SQLite
            try:
                from .spatialdb import SpatialDB
                core.spatial = SpatialDB()
            except Exception as e:                          # a locked / broken DB file must never stop a flight
                log(f"[map] spatial map off: {e}")
        core.fiducial_map = fidloc.markers if fidloc is not None else {}
        # what the event handler / drawing share with this loop (the headless UI harness sets the same attributes)
        self.recorder, self.pad, self.gate_det, self.depth = recorder, pad, gate_det, depth
        drone_win = ui.TouchWindow(self.win, config.DRONE_WIN_SIZE)
        station_win = ui.TouchWindow(self.station_win, config.STATION_WIN_SIZE) if self.station else None

        # ground station: the laptop webcam is opened ONLY while laptop gestures are on (G / station button) -
        # the laptop is the ground control station, not a camera
        station_src, station_filter = None, GestureFilter(hold=0.8, long_hold=1.4)
        self.station_gestures = config.STATION_GESTURES_ON   # G toggles laptop-camera gestures
        last_sseq = -1

        writer = None
        if self.args.record:
            os.makedirs(config.LOG_DIR, exist_ok=True)
            path = self.readout.flightlog.csv_path.replace(".csv", ".mp4")
            writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 20, (config.FRAME_W, config.FRAME_H))
            log(f"recording OSD video -> {path}")

        last_t = time.time()
        last_fid = -1
        last_gseq = -1
        last_det_fid = -1
        fps = {"loop": 0.0, "vid": 0.0, "det": 0.0, "hand": 0.0}
        vid_last = time.time()
        gate_dets = []
        self._print_controls(log)
        t_start = time.time()
        self._welcome_until = t_start + 20.0                   # quick-keys card on the FLIGHT HUB for newcomers
        script = []
        if self.args.script:
            for item in self.args.script.split(","):
                ts, c = item.split(":", 1)
                script.append((float(ts), c))
        disp = shown = None
        try:
            while not core.quit:
                now = time.time()
                while script and now - t_start >= script[0][0]:
                    core.handle(script.pop(0)[1], now)
                if self.args.autoquit and now - t_start > self.args.autoquit:
                    if self.args.snapshot and disp is not None:
                        cv2.imwrite(self.args.snapshot, shown)
                        if getattr(self, "_station_canvas", None) is not None:
                            cv2.imwrite(self.args.snapshot.replace(".png", "_station.png"), self._station_canvas)
                    core.handle("quit", now)
                    continue
                dt = max(1e-3, min(now - last_t, 0.2))
                last_t = now
                fps["loop"] = 0.9 * fps["loop"] + 0.1 / dt
                if now - getattr(self, "_perf_t", now - 1.0) >= 15.0:      # loop rate in the log (a slow loop =
                    self._perf_t = now                                       # a late racer in the real-time sim)
                    log(f"[perf] loop {fps['loop']:.0f} Hz  video {fps['vid']:.0f}  detect {fps['det']:.0f}")
                elif not hasattr(self, "_perf_t"):
                    self._perf_t = now

                frame, fid = drone.get_frame()
                if frame is None:
                    frame = _blank("WAITING FOR VIDEO...")
                new_frame = fid != last_fid
                det = det_for(core.active)
                if want_kind(core.active) != self.gesture_kind:
                    gsrc = gsrc_for(core.active)
                    last_gseq = -1
                if new_frame:
                    last_fid = fid
                    fps["vid"] = 0.9 * fps["vid"] + 0.1 / max(now - vid_last, 1e-3)
                    vid_last = now
                    self._frame_wall = now                    # when the frame on screen arrived (AR is drawn for it)
                    if config.AR_LATENCY_LIVE and core.ar.active:
                        core.vlat.feed_frame(frame, now)      # picture pan -> measured video latency
                    if now - getattr(self, "_det_sub_t", 0.0) >= 1.0 / config.OBJECT_DET_HZ:
                        self._det_sub_t = now                 # object detector at OBJECT_DET_HZ: the race vision first
                        self._det_frame = frame
                        det.submit(frame, fid)
                    gate_dets = self._detect_gates(core, frame, gate_dets)
                    if gsrc.name == "drone":
                        gsrc.submit(frame, self._roi(core))
                dets, det_fid = det.latest()
                self._obj_dets = dets
                if config.SEEN_ON and det_fid != getattr(self, "_seen_fid", None) and core.state is not None \
                        and core.state.is_flying:
                    self._seen_fid = det_fid                   # SEEN LOG: track + place every object (seenlog.py)
                    try:                                       # (a log must never stop a flight)
                        core.seen.update(now, dets, getattr(self, "_det_frame", None), core.odom,
                                         core._cam_height(core.state), core.state.pitch)
                        if now - getattr(self, "_seen_obst_t", 0.0) > 1.0:
                            self._seen_obst_t = now            # things that stay put -> the avoidance memory
                            core.add_obstacle_points(core.seen.obstacle_points(core.seen.static_obstacles(now)))
                    except Exception as ex:
                        config.SEEN_ON = False
                        log(f"[seen] object log stopped ({type(ex).__name__}: {ex}) - flying on")
                if core.active == "LOCK-ON" and not (config.DETECT_HUMANS and config.DETECT_OBJECTS):
                    # LOCK-ON's HUMANS / OBJECTS switches: keep only the kinds wanted
                    dets = [d for d in dets if (config.DETECT_HUMANS if d.cls == "person" else config.DETECT_OBJECTS)]
                if fidloc is not None and new_frame and now - last_fid_t >= 1.0 / config.FIDUCIAL_HZ:
                    last_fid_t = now
                    fixes = fidloc.locate(frame)
                    if fixes and core.state is not None and core.state.is_flying:
                        core.feed_fiducials(fixes, now)
                depth = self.depth                              # (the OBSTACLES button can start it mid-flight)
                if depth is not None and core.state is not None:
                    if new_frame and now - last_depth_sub >= 1.0 / config.DEPTH_HZ:
                        last_depth_sub = now
                        o = core.odom                           # pose of this frame: motion stereo (DEPTH_STEREO)
                        depth.submit(frame, core._cam_height(core.state), core.state.pitch,
                                     pose=(o.x, o.y, o.z, o.heading))
                    d_img, d_clear, d_t, d_pts = depth.latest()
                    if d_clear is not None and d_t != last_depth_t:
                        last_depth_t = d_t
                        core.feed_obstacles(d_clear, d_pts, d_t, depth.source, getattr(depth, "scan", None),
                                            getattr(depth, "cloud", None))
                        core.depth_img = d_img
                    fps["depth"] = depth.fps
                dets_fresh = det_fid != last_det_fid
                last_det_fid = det_fid
                fps["det"] = getattr(det, "fps", 0.0)
                g_raw, hands, preview, g_t, g_seq = gsrc.latest()
                g_new = g_seq != last_gseq
                last_gseq = g_seq
                fps["hand"] = gsrc.fps

                want_cam = self.station and self.station_gestures and config.GESTURES_ON
                if want_cam and station_src is None:            # turned ON: open the webcam now
                    from .gestures import WebcamGestureSource
                    station_src = WebcamGestureSource(log=log)
                    station_src.start()
                    station_filter.reset()
                elif not want_cam and station_src is not None:  # turned OFF: release the webcam
                    station_src.stop()
                    station_src = None
                    log("[gestures] laptop webcam released")
                station_img, s_raw = None, Gesture.NONE
                if station_src is not None:
                    s_raw, _, _, s_t, s_seq = station_src.latest()
                    station_img = station_src.latest_frame()
                    if s_seq != last_sseq:
                        last_sseq = s_seq
                        fired = station_filter.update(s_t or now, s_raw if self.station_gestures else Gesture.NONE)
                        if fired is not None:
                            core.gesture_from(fired, "laptop")

                touch = drone_win.pop_commands() + (station_win.pop_commands() if station_win else [])
                touch, self._pending = touch + self._pending, []
                for ev in touch + pad.pop_events() + (web.pop_events() if web else []):
                    self._ui_event(core, ev, now)
                sticks = mux.update(dt)

                det_period = 1 / fps["det"] if fps["det"] > 0.5 else 1 / 15
                res = core.tick(now, dt, dets, dets_fresh, gate_dets, hands, g_raw, g_t if g_t else now, g_new,
                                sticks, drone.video_age(), frame=frame, det_period=det_period)
                if core.notice[0] and now < core.notice[1]:
                    res.warnings.insert(0, core.notice[0])

                self.recorder.record(now, frame, dets, gate_dets, res.state, core.active, res.status, res.rc)
                if self._was_airborne and not res.state.is_flying and not res.state.busy:
                    self._report_async(log, core)             # just landed -> report, learn, trim, card
                    self._pf_ticked = set()                   # next flight: the pilot's checklist again
                self._was_airborne = res.state.is_flying
                # ---------------- draw
                info = self._osd_info(core, res, fps, mux, preview, web, g_raw)
                canvas, buttons, disp = self._draw_hub(core, res, frame, dets, gate_dets, hands, info, now)
                drone_win.show(canvas, buttons)
                shown = canvas
                # GROUND CONTROL redrawn at STATION_HZ, not every tick (it cost ~5 ms a tick: with the hub + vision the
                # live simulator ran slower than real time and the racer reacted late); clicks still read every tick
                st_due = now - getattr(self, "_station_t", 0.0) >= 1.0 / max(config.STATION_HZ, 1)
                if station_win is not None and st_due:
                    self._station_t = now
                    scan, sbtn = ui.station_view(station_img, core, res,
                                                 s_raw if self.station_gestures else Gesture.NONE,
                                                 station_filter.progress(now), self.station_gestures,
                                                 pad.name if pad.connected else None, self.recorder.on, fps,
                                                 self.sections)
                    station_win.show(scan, sbtn)
                    self._station_canvas = scan
                self._controls_window(core)
                self._cloud_window(core)
                self._preflight_window(core, drone, res, fps, pad, now)
                if writer is not None:
                    writer.write(disp)
                self.readout.update(info)
                self.readout.flightlog.row(now, core.active, res.status, res.state, core.odom, res.rc,
                                           g_raw, res.out.target, res.out.target_dist, res.warnings)

                key = cv2.waitKeyEx(1)
                if key != -1:
                    self._key(core, key, now)
                if not drone_win.visible():
                    log("window closed -> quit")
                    core.handle("quit")
                spare = 1 / 40 - (time.time() - now)
                if spare > 0:
                    time.sleep(spare)
        except KeyboardInterrupt:
            log("Ctrl+C -> landing")
        finally:
            # closing must really close (10-27: the drone stopped answering, cleanup hung, and the unseen app kept the
            # drone's port - the next start said "already open"): whatever is still running after EXIT_HARD_S ends
            # (the landing below gets its 8 s first)
            def _hard_exit():
                log(f"[exit] still closing after {config.EXIT_HARD_S:.0f} s - ending now")
                os._exit(10 if os.environ.get("HORUS_APP") == "1" else 0)   # 10: the desktop app shows the menu
            hard = threading.Timer(config.EXIT_HARD_S, _hard_exit)
            hard.daemon = True
            hard.start()
            st = drone.get_state()
            if st.is_flying or st.busy:
                log("landing before exit...")
                drone.land()
                t0 = time.time()
                while time.time() - t0 < 8:
                    s2 = drone.get_state()
                    if not s2.is_flying and not s2.busy:
                        break
                    time.sleep(0.1)
            recorder.stop()
            if getattr(core, "spatial", None) is not None:
                core.spatial.close()
            for d in detectors.values():
                d.stop()
            for s in gsrcs.values():
                s.stop()
            if station_src is not None:
                station_src.stop()
            drone.close()
            if writer is not None:
                writer.release()
            cv2.destroyAllWindows()
            self.readout.stop()
            self.readout.flightlog.close()
            print(f"\nLogs: {self.readout.flightlog.csv_path}\n      {self.readout.flightlog.ev_path}")
            try:
                from .flight_report import build_report
                reps = build_report(self.readout.flightlog.csv_path, self.readout.flightlog.ev_path)
                if reps:
                    print(f"Flight reports ({len(reps)}): {reps[-1]}\n  -> python flight_logs.py")
            except Exception as e:
                print(f"(flight report failed: {e})")
            hard.cancel()                                  # closed in time: tello_master.py ends the process itself

    # ------------------------------------------------ one event / one frame (shared with the headless UI harness)
    def _ui_event(self, core, ev, now):
        """One tap / key / PS4 / phone event: the station's own buttons here, everything else to the FlightCore."""
        log = core.log
        if ev == "flightmode":
            ev = "flightmode:NEXT"
        if ev == "rec":
            self.recorder.toggle()
        elif ev == "ui:flightlog":
            self._open_flight_log(log)
        elif ev in ("ui:humans", "ui:objects"):    # LOCK-ON: look for people / objects (either can be off)
            k = "DETECT_HUMANS" if ev == "ui:humans" else "DETECT_OBJECTS"
            setattr(config, k, not getattr(config, k))
            if not (config.DETECT_HUMANS or config.DETECT_OBJECTS):       # never both off: then it sees nothing
                setattr(config, "DETECT_OBJECTS" if k == "DETECT_HUMANS" else "DETECT_HUMANS", True)
            core.log(f"[detect] LOCK-ON looks for: {'people ' if config.DETECT_HUMANS else ''}"
                     f"{'objects' if config.DETECT_OBJECTS else ''}")
            self._save_view()
        elif ev == "ui:advanced":              # GROUND CONTROL MORE: show / hide the manual picks
            config.STATION_ADVANCED = not config.STATION_ADVANCED
            self._save_view()
        elif ev == "ui:rail":                  # GROUND CONTROL: side panel shown / hidden (map edge to edge)
            config.STATION_RAIL = not config.STATION_RAIL
            self._save_view()
        elif ev == "ui:detauto":               # back to AUTO detection (gate finder + fast objects): nothing to pick
            if config.OBJECT_DETECTOR != "fast":
                self._pending.append("objdet:fast")
            if config.GATE_DETECTOR != "auto":
                self._pending.append("gatedet:auto")
            core.log("[detect] AUTO - finds gates (any colour / thickness) and objects by itself")
        elif ev.startswith("objdet:"):         # station: switch the LOCK-ON object detector live
            config.OBJECT_DETECTOR = ev.split(":", 1)[1]
            old = self.detectors.pop("det", None)
            if old is not None:
                old.stop()
            core.log(f"[detect] object detector -> {config.OBJECT_DETECTOR}")
            for name in self.brains:
                self._det_for(name)
        elif ev.startswith("gatedet:"):        # station: switch the gate detector live
            config.GATE_DETECTOR = ev.split(":", 1)[1]
            self.gate_det = make_gate_detector()
            self._ego_last = None
            core.log(f"[gates] detector -> {config.GATE_DETECTOR} ({type(self.gate_det).__name__})")
        elif ev == "ui:controls":              # CONTROLS menu window (also key I)
            self.controls_open = not getattr(self, "controls_open", False)
            self._welcome_until = 0.0
        elif ev == "ui:preflight":             # PREFLIGHT CHECKLIST window
            self.preflight_open = not getattr(self, "preflight_open", False)
            if self.preflight_open:
                self._pf_start(self.drone)
        elif ev == "ui:view":                  # simulator display: FPV -> 3RD PERSON -> SPLIT
            if self.drone.is_sim:
                order = ["FPV", "CHASE", "SPLIT"]
                config.SIM_VIEW = order[(order.index(config.SIM_VIEW) + 1) % len(order)]
                core.log({"FPV": "[view] drone camera (FPV)",
                          "CHASE": "[view] 3RD PERSON chase camera (drone camera top-right)",
                          "SPLIT": "[view] drone camera + 3rd person top-right"}[config.SIM_VIEW])
            else:
                core.log("[view] 3rd person is a simulator view (the real Tello has one camera)")
        elif ev == "ui:cloud":                 # GROUND CONTROL 3D map: BIG -> CORNER -> OFF
            order = ["BIG", "CORNER", "OFF"]
            config.STATION_CLOUD_VIEW = order[(order.index(config.STATION_CLOUD_VIEW) + 1) % len(order)] \
                if config.STATION_CLOUD_VIEW in order else "BIG"
            core.log(f"[map] 3D map view -> {config.STATION_CLOUD_VIEW}")
            self._save_view()
        elif ev == "ui:cloudwin":              # the big 3D MAP window (mouse turn / zoom) open / closed
            self.cloud_open = not getattr(self, "cloud_open", False)
        elif ev == "ui:cloudcol":              # 3D map colours: what the camera saw / height
            config.STATION_CLOUD_COLOUR = "HEIGHT" if config.STATION_CLOUD_COLOUR == "CAMERA" else "CAMERA"
            self._save_view()
        elif ev == "ui:data":                  # OPEN DATA: the DATA folder (flights, race results, 3D maps, scans)
            from . import paths
            d = os.path.abspath(paths.data())
            os.makedirs(d, exist_ok=True)
            try:
                os.startfile(d)
            except (AttributeError, OSError) as e:
                core.log(f"[data] your data is in {d} ({e})")
        elif ev == "ui:cloudsave":             # save the 3D map now (.ply for MeshLab / CloudCompare / Blender)
            from . import paths
            d = paths.maps()
            os.makedirs(d, exist_ok=True)
            p = core.cloud.save_ply(os.path.join(d, time.strftime("cloud_%Y%m%d_%H%M%S.ply")))
            core.log(f"[map] 3D map saved: {p}" if p else "[map] nothing in the 3D map yet - fly first")
        elif ev == "ui:cloudclear":            # start this venue's 3D map from scratch
            from .mapping import PointCloud
            core.cloud, core._cloud_yaw = PointCloud(), (core.state.yaw if core.state is not None else None)
            try:
                os.remove(core._venue_path())
            except OSError:
                pass
            core.log("[map] 3D map cleared - it builds again from this flight")
        elif ev == "ui:avoid":                 # obstacle avoidance: AVOID -> BRAKE -> WARN -> OFF
            order = ["avoid", "brake", "warn", "off"]
            config.OBSTACLE_AVOID = order[(order.index(config.OBSTACLE_AVOID) + 1) % len(order)]
            if config.OBSTACLE_AVOID != "off" and self.depth is None and not self.headless:
                from .depth import DepthWorker
                self.depth = DepthWorker(self.drone, log).start()
            core.log(f"[depth] obstacle avoidance -> {config.OBSTACLE_AVOID.upper()}")
        elif ev in ("ui:map", "ui:actions", "ui:details", "ui:edges", "ui:info"):   # FLIGHT HUB panels / views
            k = ev.split(":", 1)[1]
            self.hub[k] = not self.hub.get(k)
            self._hub_saved = None
        elif ev.startswith("ui:bigmap:"):              # ONE WINDOW: a map card fills the view / back to the camera
            k = ev.split(":", 2)[2]
            self.hub["bigmap"] = None if k == "off" else k
            self.hub["more"] = False
        elif ev.startswith("ui:bigview:"):             # the enlarged 3D map's camera
            from .hud import big_view_cmd
            big_view_cmd(ev.split(":", 2)[2])
        elif ev == "ui:hubmore":                       # ONE WINDOW: Ground Control's extras over the view
            self.hub["more"] = not self.hub.get("more")
        elif ev == "ui:clean":                         # CLEAN VIEW: every panel off - again: all back as they were
            keys = ("map", "actions", "info", "details", "edges")
            if any(self.hub.get(k) for k in ("map", "actions", "info", "details")):
                self._hub_saved = {k: self.hub.get(k) for k in keys}
                self.hub.update({k: False for k in keys})
                core.notice = ("CLEAN VIEW - tap SHOW ALL (or a VIEW chip) to bring the panels back", time.time() + 4)
            else:
                self.hub.update(getattr(self, "_hub_saved", None) or {"map": True, "actions": True, "info": True})
                self._hub_saved = None
        elif ev.startswith("ui:sec:"):                 # GROUND CONTROL: open / close a section
            k = ev.split(":", 2)[2]
            self.sections[k] = not self.sections.get(k, False)
            if self.sections[k]:                       # accordion: the others make room
                ui.fit_sections(self.sections, k, bool(getattr(self.drone, "is_sim", False)))
        elif ev == "ui:courses":                       # FLIGHT HUB course picker (simulator courses)
            if not getattr(self.drone, "is_sim", False):
                core.notice = ("COURSES: simulator courses - real gates are set up by hand", time.time() + 4)
            else:
                self.course_page = not self.course_page
        elif ev == "ui:showcase":                      # hands-free SHOWCASE: every showcase course in a row
            self._toggle_showcase(core, now)
        elif ev.startswith("simcourse:"):
            if ev not in ("simcourse:next", "simcourse:prev"):
                self.course_page = False               # picked: the picker closes, the course loads (or after landing)
            if ev.endswith("+go"):                     # NEW RANDOM + GO: a course nobody has seen, raced at once
                if getattr(self.drone, "is_sim", False):
                    core.showcase_go = True            # (GO as soon as it is loaded - after landing when flying)
                ev = ev[:-3]
            core.handle(ev, now)
        elif ev == "ui:hudstyle":
            config.HUD_STYLE = "classic" if config.HUD_STYLE == "clean" else "clean"
        elif ev == "ui:showdet":
            config.SHOW_DETECTIONS = not config.SHOW_DETECTIONS
        elif ev == "ui:manualgates":
            config.MANUAL_DETECT_GATES = not config.MANUAL_DETECT_GATES
        elif ev == "ui:gestures_all":
            config.GESTURES_ON = not config.GESTURES_ON
            core.gfilter.reset()
            core.log(f"GESTURES {'ON' if config.GESTURES_ON else 'OFF (camera ignores hands)'}")
        elif ev == "ui:gestures":
            self.station_gestures = not self.station_gestures
            core.log(f"laptop-camera gestures {'ON' if self.station_gestures else 'OFF'}")
        elif ev == "kill":
            self.pad.rumble(1.0, 1.0, 600)
            core.handle(ev, now)
        else:
            core.handle(ev, now)
        if ev in self.VIEW_EVENTS or ev.startswith("ui:sec:"):
            self._save_view()                          # remembered for the next start

    def _toggle_showcase(self, core, now):
        """SHOWCASE on: race course after course, hands-free (lands, saves the time, loads the next one); off: the
        race in progress finishes and the station stays on that course."""
        if not getattr(self.drone, "is_sim", False):
            core.notice = ("SHOWCASE runs the simulator courses (simulator only)", time.time() + 4)
            return
        if config.SHOWCASE:
            config.SHOWCASE = None
            core.showcase_go = False
            core.log("[showcase] off - this race finishes, then the station stays here")
            core.notice = ("SHOWCASE OFF - the current race still finishes", time.time() + 4)
            return
        from .launcher import SHOWCASE_COURSES
        config.SHOWCASE = list(SHOWCASE_COURSES)
        core.log(f"[showcase] on: {', '.join(SHOWCASE_COURSES)}")
        core.notice = ("SHOWCASE ON - race, land, time, next course... (SHOWCASE again = stop)", time.time() + 5)
        if not core.director.active:                   # start now (a race in progress: the next course follows it)
            core.director.dismiss()
            cur = getattr(getattr(self.drone, "world", None), "course_name", None)
            if cur in SHOWCASE_COURSES:
                core.handle("race:go", now)
            else:                                      # first showcase course: loads now, or after landing - then GO
                core.showcase_go = True
                core.handle(f"simcourse:{SHOWCASE_COURSES[0]}", now)

    def _det_for(self, name):
        """The person / object detector a mode uses (started once, shared between modes that use the same one)."""
        drone, detectors, log = self.drone, self.detectors, self._log
        kind = "none" if self.args.no_detect else self.detector_kind.get(name, "none")
        if drone.is_sim and self.args.webcam_cam is None:
            kind = ("sim-pose" if kind == "pose" else "sim") if kind != "none" else "none"
        if kind not in detectors:
            if kind in ("sim", "sim-pose"):
                detectors[kind] = SimDetector(drone, persons_only=kind == "sim-pose")
            elif kind == "pose":
                detectors[kind] = YoloDetector(resolve_model(config.YOLO_POSE_CANDIDATES, config.YOLO_POSE_MODEL), classes=[0], log=log)
            elif kind == "det":
                cands = config.OBJECT_MODELS.get(config.OBJECT_DETECTOR, config.YOLO_MODEL_CANDIDATES)
                path = resolve_model(cands, None) or resolve_model(config.YOLO_MODEL_CANDIDATES, config.YOLO_MODEL)
                detectors[kind] = YoloDetector(path, log=log)
            else:
                detectors[kind] = NullDetector()
            detectors[kind].start()
        return detectors[kind]

    def _detect_gates(self, core, frame, gate_dets):
        """Gate detections for a NEW camera frame: the virtual gates while racing them, the gate detector in the gate
        modes (and MANUAL when MANUAL_DETECT_GATES), nothing otherwise."""
        if core.ar.active and type(core.brain).__name__ == "GateBrain":
            st_ = core.state                    # racing the VIRTUAL gates: they are what it "sees"
            return core.ar.detections(core.odom, core._cam_height(st_), st_.pitch) if st_ else []
        if core.active in self.gate_brains or (isinstance(core.brain, ManualBrain) and config.MANUAL_DETECT_GATES):
            st_ = core.state
            if st_ is not None:                  # ByteTrack ego-motion: the drone's turn since last frame
                from .detection import feed_ego
                hd, pt = core.odom.heading, float(st_.pitch)
                last = getattr(self, "_ego_last", None)
                if last is not None:
                    feed_ego(self.gate_det, (hd - last[0] + 180) % 360 - 180, -(pt - last[1]))
                self._ego_last = (hd, pt)
            gd = self._depth_vet(self.gate_det.detect(frame), st_, frame, core)
            if config.SEEN_ON and gd:                    # an outline ON a TV / laptop / picture is not a gate
                try:
                    if getattr(self, "_not_gate_classes", None) is None:
                        from .seenlog import learned_not_gate_classes
                        self._not_gate_classes = learned_not_gate_classes(core.log)    # + what past flights taught
                    gd = core.seen.not_gates(gd, getattr(self, "_obj_dets", []), frame, self._not_gate_classes)
                except Exception as ex:                  # never lose a real gate over the look-alike check
                    config.SEEN_ON = False
                    core.log(f"[seen] look-alike check stopped ({type(ex).__name__}: {ex})")
            return gd
        return [] if gate_dets else gate_dets

    def _depth_vet(self, dets, st, frame=None, core=None):
        """Drop 'gates' the depth says can't be flown through: the opening must be a HOLE (what's seen through it lies
        behind the frame) - a TV, picture, window or poster on a wall is a flat square at the frame's own depth.
        No depth / can't tell -> kept (the vision decides alone)."""
        depth = self.depth
        if not config.GATE_DEPTH_VET or depth is None or not dets or st is None:
            return dets
        from .detection import gate_pose
        keep = []
        for d in dets:
            q = getattr(d, "keypoints", None)
            try:
                p = gate_pose(d, float(st.pitch)) if q is not None else None
                chk = depth.gate_check(q, p.dist, float(st.pitch), getattr(d, "outer", None)) if p else None
            except Exception:  # a depth hiccup must never cost a real gate
                chk = None
            # reject only a CLEARLY solid 'opening' (little of it behind the frame): the real drone's depth comes from a
            # network - blurry on thin noodle frames - and wrongly dropping a real gate would cost the race
            hole = chk.get("hole") if chk is not None else None
            if hole is not None and hole < config.GATE_DEPTH_VET_MAX_HOLE:
                if config.SEEN_ON and core is not None:          # what fooled the edge finder -> learned next flight
                    core.seen.record_lookalike(d, getattr(self, "_obj_dets", []), frame)
                if time.time() - getattr(self, "_vet_log_t", 0.0) > 5.0:
                    self._vet_log_t = time.time()
                    self._log(f"[gates] not a gate (no see-through - flat square: TV / picture / wall?) "
                              f"hole {chk.get('hole')}")
                continue
            keep.append(d)
        return keep

    def _draw_hub(self, core, res, frame, dets, gate_dets, hands, info, now):
        """The FLIGHT HUB window for this frame -> (canvas, buttons, camera picture for the video file / phone)."""
        drone = self.drone
        # simulator: show the branded copy of the vision's frame (same pose; the vision never sees the logos)
        dsp = drone.display_frame() if hasattr(drone, "display_frame") else None
        disp = (dsp if dsp is not None and dsp.shape == frame.shape else frame).copy()
        sel = res.out.overlay.get("selected_id")
        hl = res.out.target.track_id if res.out.target is not None else None
        clean = config.HUD_STYLE == "clean"
        if config.SHOW_DETECTIONS and not clean:            # clean hub draws its own mode-aware overlays
            draw_detections(disp, dets, highlight_id=hl, selected_id=sel)
        if gate_dets and config.SHOW_DETECTIONS and not clean:
            osd.gate_tags(disp, gate_dets, core.brain, res)
        if hands:
            draw_hands(disp, hands)
        if core.ar.active:
            # gates drawn for the pose the VIDEO frame shows: the frame's ARRIVAL time minus the video latency -
            # measured live from the picture's pan vs the telemetry yaw (latency.py), the configured guess until then
            lat = (core.vlat.estimate(now) if config.AR_LATENCY_LIVE else
                   (config.SIM_VIDEO_LATENCY_S if drone.is_sim else config.VIDEO_LATENCY_S) + config.AR_EXTRA_LAG_S)
            t_frame = getattr(self, "_frame_wall", now)
            pose, h_, p_ = core.pose_at(t_frame - lat)
            core.ar.draw(disp, pose, h_, p_)
            if core.vlat.value is not None and not getattr(self, "_lat_told", False):
                self._lat_told = True
                core.log(f"[AR] video latency measured: {core.vlat.value * 1000:.0f} ms (match {core.vlat.quality:.2f})"
                         " - virtual gates drawn for it")
        else:
            self._celebrate_real(core, res, disp)
        if drone.is_sim and config.SIM_VIEW != "FPV":
            disp = self._sim_view(drone, disp)         # 3rd person (display only - vision uses the FPV)
        info["rec"] = self.recorder.on
        if clean:
            from . import hud
            if res.out.overlay.get("prompt") or res.out.overlay.get("race_director"):
                self._welcome_until = 0.0                # a question / the race is on: card goes
            if now < getattr(self, "_welcome_until", 0.0):
                self._welcome_card(disp, drone.is_sim)
            phase = core.director.phase
            if phase != getattr(self, "_hub_phase", phase) and phase in ("COUNTDOWN", "RESULT"):
                self.course_page = False                 # a race starts / its card comes up: the picker gives way
            self._hub_phase = phase
            edges_img = None
            if self.hub.get("edges"):
                from .edgeview import render as edge_render
                # the racer's own gates (target in gold) over this view's edges + turned-down shapes
                edges_img = edge_render(frame, list(gate_dets) if gate_dets else None,      # (None: its own finder's)
                                        getattr(core.brain, "target_id", None), float(res.state.pitch or 0.0),
                                        getattr(core, "depth_img", None) if config.EDGES_DEPTH else None)
            canvas, buttons = hud.flight_hub(disp, core, res, info, self.recorder.on,
                                             dict(self.hub, courses=self.course_page), dets, gate_dets, edges_img)
            disp = cv2.resize(canvas[:, :hud.FPV_W], (config.FRAME_W, config.FRAME_H))   # video / web
        else:
            osd.draw(disp, info, touch_ui=True)
            if now < getattr(self, "_welcome_until", 0.0):
                self._welcome_card(disp, drone.is_sim)   # newcomers: the essential keys (any key hides it)
            canvas, buttons = ui.drone_view(disp, core, res, self.recorder.on)
        return canvas, buttons, disp

    # ------------------------------------------------ helpers
    def _report_async(self, log, core=None):
        import threading
        fl = self.readout.flightlog

        def work():
            _report()
            if core is not None and config.DIGEST_AFTER_LANDING:
                try:                                        # learned at landing already -> trim the used raw files
                    from . import digest
                    freed, _ = digest.trim(current=os.path.dirname(fl.csv_path), log=log)
                    since = getattr(core, "takeoff_wall", None) or time.time() - 600
                    lines = digest.card(getattr(core, "flight_kind", None) or "fly", since,
                                        bool(getattr(self.drone, "is_sim", False)),
                                        extra=getattr(core, "card_extra", None), freed=freed)
                    core.card_extra = None
                    core.learned_card = (lines, time.time() + config.LEARNED_CARD_S)
                    log("[learn] WHAT I LEARNED: " + " | ".join(lines[:-1]))
                except Exception as e:
                    log(f"[learn] after-landing digest failed: {e}")

        def _report():
            try:
                fl.flush()
                from .flight_report import build_report
                reps = build_report(fl.csv_path, fl.ev_path)
                if reps:
                    self._last_report = reps[-1]
                    log(f"[log] flight report ready: {reps[-1]}  (FLIGHT LOG button)")
            except Exception as e:
                log(f"[log] report failed: {e}")
            if config.REPLAY_AFTER_FLIGHT and not getattr(self.drone, "is_sim", False):
                try:                                        # real flights: the race diagnosis (tools/replay_flight.py)
                    import importlib.util
                    p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools",
                                     "replay_flight.py")
                    spec = importlib.util.spec_from_file_location("replay_flight", p)
                    mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(mod)
                    txt, _ = mod.report(fl.csv_path)
                    flags = [ln.strip()[2:] for ln in txt.splitlines() if ln.strip().startswith("! ")]
                    log(f"[log] race diagnosis: {mod.out_paths(fl.csv_path)[0]}" +
                        (f" - {len(flags)} thing(s) flagged, first: {flags[0]}" if flags else " - nothing flagged"))
                except Exception as e:
                    log(f"[log] race diagnosis failed: {e}")
        threading.Thread(target=work, daemon=True, name="flight-report").start()

    def _open_flight_log(self, log):
        import webbrowser
        from .flight_report import latest_report
        p = getattr(self, "_last_report", None) or latest_report()
        if p is None:
            log("[log] no flight report yet - it is built after the first landing")
            return
        if self.headless:
            log(f"[log] (headless) would open {p}")
            return
        webbrowser.open("file:///" + os.path.abspath(p).replace("\\", "/"))
        log(f"[log] opened {p}")

    def _roi(self, core):
        trk = getattr(core.brain, "trk", None)
        if trk is not None and trk.det is not None and trk.det.cls == "person":
            x1, y1, x2, y2 = trk.det.box
            w, h = x2 - x1, y2 - y1
            return (x1 - 0.6 * w, y1 - 0.35 * h, x2 + 0.6 * w, y1 + 0.75 * h)
        return None

    def _key(self, core, key, now):
        self._welcome_until = 0.0                       # any key: they've started - hide the welcome card
        fkeys = {0x700000: "brain:0", 0x710000: "brain:1", 0x720000: "brain:2", 0x730000: "brain:3",
                 0x740000: "flightmode:ANGLE", 0x750000: "flightmode:HORIZON", 0x760000: "flightmode:ACRO",
                 0x780000: "show:1", 0x790000: "show:2",                       # F9 / F10: VICTORY / GRAND FINALE
                 0x770000: "sim:battery"}                                                        # F8 swap battery (sim)
        if key in fkeys:
            core.handle(fkeys[key], now)
            return
        if self.master_keys:
            ch = chr(key & 0xFF).lower() if 32 <= (key & 0xFF) < 127 else ""
            if isinstance(core.brain, ManualBrain) and ch in ("1", "2", "3"):
                # MANUAL tab: 1 / 2 / 3 = ANGLE / HORIZON / ACRO (the mission shortcuts used to swallow them)
                core.handle("flightmode:" + {"1": "ANGLE", "2": "HORIZON", "3": "ACRO"}[ch], now)
                return
            if getattr(core.brain, "name", "") == "SHOW" and ch in ("1", "2"):
                core.handle("show:" + ch, now)                 # SHOWS tab: 1 / 2 = SHOW 1 / 2
                return
            if ch in MASTER_KEYS:
                core.handle("do:" + MASTER_KEYS[ch][0], now)
                return
            if ch == "v":
                core.handle("flightmode:NEXT", now)
                return
            if ch == "g":
                config.GESTURES_ON = not config.GESTURES_ON
                core.gfilter.reset()
                core.log(f"GESTURES {'ON' if config.GESTURES_ON else 'OFF (camera ignores hands)'}")
                return
            if ch in ("+", "="):
                core.handle("speed:+", now)
                return
            if ch == "-":
                core.handle("speed:-", now)
                return
            if ch == "*":
                core.handle("brain:NEXT", now)
                return
            if ch == "/":
                self._pending.append("rec")
                return
            if ch in ("[", "]"):
                core.handle("dist:" + ("+" if ch == "]" else "-"), now)
                return
        k = key & 0xFF
        if k == 32:
            core.handle("kill", now)
            return
        if k == 13:
            core.handle("go", now)                      # ENTER = GO (follow / lock+go / start race)
            return
        if k == 8:
            core.handle("sim:reset", now)               # BACKSPACE = RESET SIM (simulator only)
            return
        if 32 <= k < 127 and chr(k).lower() == "n":
            self._pending.append("rec")                 # N = start / stop training-data recording
            return
        if 32 <= k < 127 and chr(k).lower() == "j" and not isinstance(core.brain, ManualBrain):
            core.handle("pad:up", now)                  # J = lock-on action TOUCH/RAM/TAG (follow: dist +)
            return
        if k == 27:
            core.handle("quit", now)
            return
        if k == 9:
            core.handle("brain:NEXT", now)
            return
        ch = chr(k).lower() if 32 <= k < 127 else ""
        cmd = {"l": "land", "t": "takeoff", "h": "hover", "r": "rth", "q": "quit", "m": "brain:NEXT", "p": "padland",
               "k": "ar", "y": "ar:restart",
               # keyboard = PS4 parity (no controller needed): Z / X = D-pad left / right (previous / next target),
               # E = Cross (GO / FOLLOW the locked target; takes off when landed)
               "z": "pad:left", "x": "pad:right", "e": "padbtn:cross",
               "1": "flightmode:ANGLE", "2": "flightmode:HORIZON", "3": "flightmode:ACRO",
               "f": "flip", "b": "airbrake", "c": "resethome"}.get(ch)
        if ch == "o":
            self._pending.append("ui:avoid")              # O = obstacle avoidance AVOID -> BRAKE -> WARN -> OFF
        elif ch == "u":
            self._pending.append("ui:view")               # U = simulator view FPV -> 3RD PERSON -> SPLIT
        elif ch == ";":
            self._pending.append("ui:details")            # ; = full telemetry (details) on / off
        elif ch == "'":
            self._pending.append("ui:edges")              # ' = EDGES view (what the gate vision sees)
        elif ch == ",":
            self._pending.append("ui:map")                # , = hub map on / off
        elif ch == ".":
            self._pending.append("ui:cloudwin")           # . = the 3D MAP window open / closed
        elif ch in ("i", "?"):
            self.show_help = not self.show_help
            self.controls_open = self.show_help              # + the full CONTROLS menu window
            self._welcome_until = 0.0                        # they found it - drop the welcome card
        elif ch in VIRTUAL_GESTURE_KEYS:
            core.handle(f"gesture:{VIRTUAL_GESTURE_KEYS[ch].value}", now)
        elif cmd:
            core.handle(cmd, now)

    def _help_sections(self, core):
        secs = [("SAFETY / KEYS", SAFETY_HELP)]
        b = core.brain
        if self.master_keys:
            secs.append(("COMMAND KEYS", MASTER_HELP))
            if not isinstance(b, ManualBrain):
                secs.append((f"{b.name} HAND GESTURES", b.help))
            return secs
        if isinstance(b, ManualBrain):
            secs.append(("MANUAL FLIGHT", b.help))
        else:
            secs.append((f"{b.name} HAND GESTURES", b.help))
            secs.append(("NO HANDS? NUMBER KEYS = GESTURES", VIRTUAL_HELP))
        if len(core.brains) > 1:
            secs.append(("MODES (M/TAB or F1-F4)", [(f"F{i + 1}", n) for i, n in enumerate(core.order)]))
        return secs

    def _welcome_card(self, img, is_sim):
        """First 20 s of a session: the essential keys over the camera view, for people trying it out."""
        from . import brand
        from .osd import panel, text
        H, W = img.shape[:2]
        x1, x2, y2 = W // 2 - 340, W // 2 + 340, H - 64
        lines = [("WELCOME TO THE HORUS SKYWORKS FLIGHT HUB", brand.GOLD, 0.62, 2),
                 ("T  take off      L  land      SPACE  EMERGENCY KILL", (255, 255, 255), 0.55, 1),
                 ("W/S climb   A/D turn   arrows fly (Mode 2)      H  hover", (255, 255, 255), 0.55, 1),
                 ("I  =  CONTROLS menu (every key, PS4, hand signs)", (255, 255, 255), 0.55, 1),
                 ("press RUN PREFLIGHT CHECKLIST before flying", (120, 220, 120), 0.55, 1)]
        if is_sim:
            lines.append(("RACE GO = autonomous race    SIM COURSE (right) = pick one / NEW RANDOM + GO",
                          (120, 220, 255), 0.5, 1))
            lines.append(("simulator:  F8 swap battery   BACKSPACE reset   U 3rd person   ' EDGES", (200, 200, 120),
                          0.5, 1))
        half = max(340, max(cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, sc, th)[0][0] for s, _, sc, th in lines) // 2
                   + 24)
        x1, x2 = max(4, W // 2 - half), min(W - 4, W // 2 + half)
        y1 = y2 - 30 * len(lines) - 22
        if config.UI_STYLE == "refined":                   # centred glass card - clear of the map cards below
            hgt = y2 - y1
            y1 = 96                                        # upper third: the gate being lined up stays in view
            y2 = y1 + hgt
        panel(img, x1, y1, x2, y2, 0.72)
        if config.UI_STYLE != "refined":
            cv2.rectangle(img, (x1, y1), (x2, y2), brand.GOLD, 1, cv2.LINE_AA)
        for i, (s, c, sc, th) in enumerate(lines):
            text(img, s, (W // 2, y1 + 32 + 30 * i), sc, c, th, anchor="c")

    def _pf_start(self, drone):
        """(Re)start the slow preflight checks (Wi-Fi security) in the background."""
        from . import preflight
        self._pf_slow = preflight.SlowChecks()
        self._pf_slow.start(bool(getattr(drone, "is_sim", False)))
        self._pf_ran = time.strftime("%H:%M:%S")

    def _preflight_window(self, core, drone, res, fps, pad, now):
        """PREFLIGHT CHECKLIST window: live safety readings + the pilot's checks; TAKE OFF unlocks when all GO."""
        from . import brand, preflight
        win = getattr(self, "_pf_win", None)
        if not getattr(self, "preflight_open", False):
            if win is not None:
                win.close()
                self._pf_win = None
            return
        if win is None:
            win = self._pf_win = ui.TouchWindow(f"{brand.COMPANY} - PREFLIGHT CHECKLIST", (1180, 820),
                                                headless=self.headless)
            if getattr(self, "_pf_slow", None) is None:
                self._pf_start(drone)
        elif not win.visible():                               # closed with the window's X
            self.preflight_open, self._pf_win = False, None
            return
        ticked = self.__dict__.setdefault("_pf_ticked", set())
        for c in win.pop_commands():
            if c == "pf:close":
                self.preflight_open = False
            elif c.startswith("pf:tick:"):
                ticked ^= {c[len("pf:tick:"):]}
            elif c == "pf:rerun":
                self._pf_start(drone)
            elif c in ("takeoff", "sim:battery", "sim:reset"):
                core.handle(c, now)
                if c == "takeoff":
                    self.preflight_open = False                 # cleared and flying: get it out of the way
        if not self.preflight_open:
            return
        st = res.state
        rows = preflight.evaluate(
            st, is_sim=bool(getattr(drone, "is_sim", False)), flying=st.is_flying, fps_vid=fps.get("vid", 0.0),
            video_age=drone.video_age(), pad_connected=bool(getattr(pad, "connected", False)),
            pad_name=getattr(pad, "name", "") or "", speed_mode=core.speed_mode, obstacle_mode=config.OBSTACLE_AVOID,
            gate_detector=config.GATE_DETECTOR, object_detector=config.OBJECT_DETECTOR, vel_live=core.odom.vel_live,
            wifi=self._pf_slow.result() if getattr(self, "_pf_slow", None) else None)
        canvas, buttons = preflight.page(rows, ticked, preflight.verdict(rows, ticked),
                                         is_sim=bool(getattr(drone, "is_sim", False)), flying=st.is_flying,
                                         ran_at_text=getattr(self, "_pf_ran", ""))
        win.show(canvas, buttons)

    def _cloud_window(self, core):
        """The 3D MAP window (VIEW: 3D WINDOW): the room's point cloud large, turned / zoomed with the mouse."""
        from . import brand
        win = getattr(self, "_cloud_win", None)
        if not getattr(self, "cloud_open", False):
            if win is not None:
                win.close()
                self._cloud_win = None
            return
        if win is None:
            win = self._cloud_win = ui.CloudWindow(f"{brand.COMPANY} - 3D MAP", ui.CLOUD_WIN, headless=self.headless)
        elif not win.visible():                               # closed with the window's X
            self.cloud_open = False
            self._cloud_win = None
            return
        for c in win.pop_commands():
            self._pending.append(c)                           # (COLOURS / SAVE 3D / CLOSE: the station handles them)
        now = time.time()
        # (a full redraw is ~40 ms: while flying a lighter one 3x a second - the racer's loop comes first; on the
        # ground the full detail 8x a second to look round the room)
        flying = core.state is not None and core.state.is_flying
        hz, pts = (config.CLOUD_WIN_HZ_FLYING, 30000) if flying else (config.CLOUD_WIN_HZ, 60000)
        if now - getattr(self, "_cloud_win_t", 0.0) >= 1.0 / hz:
            self._cloud_win_t = now
            canvas, buttons = ui.cloud_page(core, win.view, max_pts=pts)
            win.show(canvas, buttons)

    def _controls_window(self, core):
        """The CONTROLS menu as a third window while the station keeps flying (key I / ? / CONTROLS buttons)."""
        from . import brand, controls
        win = getattr(self, "_ctl_win", None)
        if not getattr(self, "controls_open", False):
            if win is not None:
                win.close()
                self._ctl_win = None
            return
        if win is None:
            win = self._ctl_win = ui.TouchWindow(f"{brand.COMPANY} - CONTROLS", (controls.W, controls.H),
                                                 headless=self.headless)
            self._ctl_tab = getattr(self, "_ctl_tab", 0)
        elif not win.visible():                               # closed with the window's X
            self.controls_open = self.show_help = False
            self._ctl_win = None
            return
        for c in win.pop_commands():
            if c == "ctl:close":
                self.controls_open = self.show_help = False
            elif c.startswith("ctl:tab:"):
                self._ctl_tab = int(c.split(":")[2])
        if self.controls_open:
            canvas, buttons = controls.page(self._ctl_tab, self._help_sections(core))
            win.show(canvas, buttons)

    def _sim_view(self, drone, fpv):
        """Simulator display: CHASE = 3rd-person chase camera full screen with the drone camera (and its
        detections) top-right; SPLIT = the drone camera full screen with the 3rd person top-right."""
        w = getattr(drone, "world", None)
        if w is None:
            return fpv
        from .sim import ChaseCam
        chase_cam = self.__dict__.setdefault("_chase_cam", ChaseCam())
        n = self._chase_n = getattr(self, "_chase_n", 0) + 1
        try:
            pose = chase_cam.update(w)
            # SPLIT shows the 3rd person only as a small inset: re-render it every SIM_SPLIT_EVERY frames (rendering
            # the world twice a frame took the live loop from 32 to 21 Hz - and the racer reacts per loop)
            last = getattr(self, "_chase_img", None)
            if config.SIM_VIEW == "SPLIT" and last is not None and n % config.SIM_SPLIT_EVERY:
                chase = last
            else:
                chase = self._chase_img = w.render_chase(pose)
        except Exception as e:                                # display only: never take the station down
            self.__dict__.setdefault("_chase_err", None) or print(f"[view] 3rd person render failed: {e!r}")
            self._chase_err = True
            return fpv
        H, W = fpv.shape[:2]
        if chase.shape[:2] != (H, W):
            chase = cv2.resize(chase, (W, H))
        big, small, label = (chase, fpv, "DRONE CAM") if config.SIM_VIEW == "CHASE" else (fpv, chase, "3RD PERSON")
        out = big.copy()
        sw, sh = W * 3 // 10, H * 3 // 10
        x0, y0 = W - sw - 14, 64
        out[y0:y0 + sh, x0:x0 + sw] = cv2.resize(small, (sw, sh), interpolation=cv2.INTER_AREA)
        cv2.rectangle(out, (x0 - 2, y0 - 2), (x0 + sw + 1, y0 + sh + 1), (76, 162, 212), 2)     # brand gold
        ui.text(out, label, (x0 + 6, y0 + sh - 8), 0.45, (255, 255, 255), 1)
        if config.SIM_VIEW == "CHASE":
            ui.text(out, "3RD PERSON  (U: view)", (14, H - 14), 0.5, (255, 255, 255), 1)
        return out

    def _celebrate_real(self, core, res, disp):
        """Confetti when a REAL gate / ring is passed, fireworks when the race / circuit is complete."""
        from .celebrate import Celebrate
        fx = self.__dict__.setdefault("_fx", Celebrate())
        ov = res.out.overlay
        n, done = None, False
        if "gates_passed" in ov:                                # gate racer
            n = ov["gates_passed"]
            done = getattr(core.brain, "state", "") == "DONE"
        elif "course" in ov:                                    # ICONIP course
            n = ov["course"]["gates"]
            done = ov["course"]["state"] in ("HOME", "DONE") and n >= ov["course"]["of"]
        if n is not None:
            last = self.__dict__.get("_fx_n")
            if last is not None and n > last and config.FX_PER_GATE:   # (off: it covered the gates on screen)
                fx.confetti(disp.shape, text=f"GATE {n}!")
            if done and not self.__dict__.get("_fx_done"):
                fx.fireworks(disp.shape, text="COURSE COMPLETE!")
            self._fx_n, self._fx_done = n, done
        fx.draw(disp)

    def _osd_info(self, core, res, fps, mux, preview, web, g_raw):
        m = core.manual()
        extra = ""
        if "gates_passed" in res.out.overlay:
            extra = f"GATES {res.out.overlay['gates_passed']}"
        elif "candidates" in res.out.overlay:
            extra = f"OBJ {res.out.overlay['candidates']}"
        return {
            "app": f"{self.app} / {core.active}", "status": res.status, "status_color": res.color,
            "state": res.state, "odom": core.odom, "rc": res.rc, "warnings": res.warnings,
            "flight_mode": m.sp.mode if m else "-", "input": mux.active, "paused": res.paused,
            "speed_mode": core.speed_mode,
            "target": res.out.target, "target_dist": res.out.target_dist,
            "gesture_raw": g_raw, "gesture_prog": core.gfilter.progress(time.time()),
            "gesture_src": self.gesture_kind, "gesture_preview": preview, "last_cmd": core.last_cmd,
            "fps": fps, "sim": core.drone.is_sim, "web_url": (web.urls[0] if web and web.urls else None),
            "pad": self._pad_chip(mux),
            "show_help": self.show_help, "help_sections": self._help_sections(core), "extra": extra,
            "next_hint": ("OK sign / T / Cross = TAKEOFF" if not res.state.is_flying and not res.state.busy
                          else f"fly through the YELLOW gate {core.ar.next + 1} | Y = restart | K = off" if core.ar.active
                          else brain_hint(core.brain)),
        }

    @staticmethod
    def _pad_chip(mux):
        """(name, battery) of the connected game controller for the hub chip, or None."""
        pad = (getattr(mux, "sources", None) or {}).get("pad")
        if pad is None or not getattr(pad, "connected", False):
            return None
        name = getattr(pad, "name", "") or "controller"
        short = "PS4" if ("PS4" in name or "DualShock" in name or "Wireless Controller" in name) else (
            "PS5" if "DualSense" in name else ("XBOX" if "Xbox" in name or "XInput" in name else "PAD"))
        return short, pad.power() if hasattr(pad, "power") else None

    @staticmethod
    def _web_telem(core, res):
        st, o = res.state, core.odom
        m = core.manual()
        return {"status": res.status, "bat": st.battery, "h": st.height, "spd": round(o.speed),
                "home": round(o.distance / 100, 1), "brg": round(o.home_bearing_rel),
                "fm": m.sp.mode if m else "-", "flying": st.is_flying, "warnings": res.warnings,
                "brain": core.active, "rc": res.rc}

    def _print_controls(self, log):
        log("=" * 60)
        log("EMERGENCY: SPACE = motor kill | L = land | H = hover/abort | Q = land+quit")
        log("Click the OSD window so it has keyboard focus.  I = full help on screen.")
        log("=" * 60)


def _blank(msg):
    import numpy as np
    img = np.zeros((config.FRAME_H, config.FRAME_W, 3), np.uint8)
    cv2.putText(img, msg, (config.FRAME_W // 2 - 200, config.FRAME_H // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                (0, 200, 255), 2)
    return img
