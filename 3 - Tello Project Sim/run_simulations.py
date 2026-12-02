"""Headless batch simulation of every mission before a live flight.

Runs the SAME FlightCore + brains the real apps use against the simulator,
with a scripted 'operator' making noisy hand gestures, wind, detection
dropouts, video latency and coarse telemetry. Prints a pass/fail table.

    python run_simulations.py                 # all scenarios, 10 runs each
    python run_simulations.py -n 25           # more runs
    python run_simulations.py -s lockon gates # only some scenarios
    python run_simulations.py --video         # also save an OSD video of run #0 per scenario
"""

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime

import cv2
import numpy as np

from tello_core import config, osd, sim
from tello_core.controllers import GateBrain, ManualBrain
from tello_core.detection import draw_detections, make_gate_detector
from tello_core.drone import SimDrone
from tello_core.runtime import FlightCore
from tello_core.types import Gesture

config.GESTURE_SET = "all"     # scripted operators below use the full gesture set (POINT / PEACE to select ...)
config.GESTURES_ON = True      # ...and gestures switched on

DT = 1 / float(os.environ.get("SIM_TICK_HZ", 30))   # control loop rate (SIM_TICK_HZ=12: like a slow live station)
SUBSTEPS = max(3, round(3 * 30 * DT))               # (physics stays ~90 Hz whatever the loop rate)
REPORT_DIR = "sim_reports"


# ====================================================================== operator
class Operator:
    """Scripted human. hold() schedules a gesture; the per-frame output is noisy."""

    def __init__(self, rng, noise=True):
        self.rng = rng
        self.noise = noise
        self.holds = []          # (t0, t1, gesture)
        self.cmds = []           # (t, cmd)
        self.sticks = []         # (t0, t1, dict)

    def hold(self, g, t0, dur):
        self.holds.append((t0, t0 + dur, g))
        return t0 + dur

    def cmd(self, c, t):
        self.cmds.append((t, c))

    def stick(self, t0, t1, **ax):
        self.sticks.append((t0, t1, ax))

    def gesture(self, t):
        g = Gesture.NONE
        for t0, t1, gg in self.holds:
            if t0 <= t < t1:
                g = gg
        if not self.noise:
            return g
        r = self.rng.random()
        if g != Gesture.NONE:
            if r < 0.08:
                return Gesture.NONE
            if r < 0.12:
                return list(Gesture)[int(self.rng.integers(1, 11))]
        elif r < 0.02:
            return list(Gesture)[int(self.rng.integers(1, 11))]      # 1-frame spurious detection
        return g

    def pop_cmds(self, t):
        out = [c for (tt, c) in self.cmds if tt <= t]
        self.cmds = [(tt, c) for (tt, c) in self.cmds if tt > t]
        return out

    def axes(self, t):
        ax = {"roll": 0.0, "pitch": 0.0, "throttle": 0.0, "yaw": 0.0}
        for t0, t1, a in self.sticks:
            if t0 <= t < t1:
                ax.update(a)
        return ax


# ====================================================================== episode runner
class Episode:
    def __init__(self, objects, brains, active, seed, video=None, gates=False, battery=95.0, quiet=True,
                 det_every=2, gate_kind=None):
        self.world = sim.SimWorld(objects, seed=seed, battery=battery)
        if gates and config.SIM_BRANDING:            # the logos are a display layer (vision frames leave them out);
            sim.add_branding(self.world)             # SIM_BRANDING_VISION=True turns this into a signage robustness test
        self.det_every = det_every           # detector runs every N ticks (2 = 15 Hz, 8 = ~4 Hz slow laptop)
        self.events = []
        self.drone = SimDrone(self.world, realtime=False, log=lambda m: None)
        self.core = FlightCore(self.drone, brains, active, log=self._log)
        self.core.director.learn = False     # every scenario run starts the same (no learning from earlier runs)
        self.core.speed_mode = "FAST"        # scenarios are validated at full speed; SLOW/NORMAL have their own
        for b in brains.values():
            b.log = self._log
        self.rng = np.random.default_rng(seed + 1000)
        self.op = Operator(self.rng)
        self.gates = gates
        self.gate_det = make_gate_detector(gate_kind) if gates else None
        self.video = video
        self.writer = None
        self.t = 0.0
        self.dets = []
        self.gate_dets = []
        self.hooks = []          # fn(ep, res) called each tick
        self.res = None
        self.frames = False      # True: render camera frames every detection tick (appearance re-ID)
        self.frame = None
        self.depth = False       # True: obstacle avoidance gets simulator ground-truth depth
        self.fid = None          # FiducialLocalizer: markers drawn in the world give absolute position fixes
        self.depth_every = 5     # 30 Hz ticks / 5 = 6 Hz, like the depth network on the laptop

    def _log(self, msg):
        self.events.append((round(self.world.t, 2), msg))

    def run(self, until, stop=None):
        tick = 0
        while self.world.t < until:
            for _ in range(SUBSTEPS):
                self.drone.advance(DT / SUBSTEPS)
            t = self.world.t
            fresh = tick % self.det_every == 0
            if fresh:
                self.dets = self.world.ground_truth_detections()
                if self.gates or self.frames:
                    self.frame = self.world.render()
                if self.gates:
                    _, _, yaw_, pitch_ = self.world.delayed_pose()        # ByteTrack ego-motion (what the IMU gives)
                    last = getattr(self, "_ego_last", None)
                    if last is not None:
                        from tello_core.detection import feed_ego
                        feed_ego(self.gate_det, (yaw_ - last[0] + 180) % 360 - 180, -(pitch_ - last[1]))
                    self._ego_last = (yaw_, pitch_)
                    self.gate_dets = self.gate_det.detect(self.frame)
            if self.fid is not None and tick % self.det_every == 0:   # fiducial markers on the walls
                if self.frame is None or not (self.gates or self.frames):
                    self.frame = self.world.render()
                fx = self.fid.locate(self.frame)
                if fx and self.world.flying:
                    self.core.feed_fiducials(fx, t)
            if self.depth and tick % self.depth_every == 0:     # obstacle sensing from ground-truth depth
                from tello_core.depth import corridors, obstacle_points
                from tello_core.mapping import scan_from_depth
                d = self.world.render_depth(scale=0.25)
                ch, pt = float(self.world.pos[2]), float(self.world.pitch)
                self.core.feed_obstacles(corridors(d, ch, pt), obstacle_points(d, ch, pt), time.time(), "sim",
                                         scan_from_depth(d, ch, pt))
            for c in self.op.pop_cmds(t):
                self.core.handle(c, t)
            g = self.op.gesture(t)
            self.res = self.core.tick(t, DT, self.dets, fresh, self.gate_dets, [], g, t, True,
                                      self.op.axes(t), 0.0, frame=self.frame if self.frames else None,
                                      det_period=self.det_every * DT)
            for h in self.hooks:
                h(self, self.res)
            if self.video is not None and tick % 2 == 0:
                self._frame(t)
            tick += 1
            if stop is not None and stop(self):
                break
        return self

    def _frame(self, t):
        img = self.world.render(branded=True)        # the recorded video is for people: logos in
        tgt = self.res.out.target
        draw_detections(img, self.gate_dets if self.gates else self.dets,
                        highlight_id=tgt.track_id if tgt is not None else None,
                        selected_id=self.res.out.overlay.get("selected_id"))
        info = {"app": f"SIM / {self.core.active}", "status": self.res.status, "status_color": self.res.color,
                "state": self.res.state, "odom": self.core.odom, "rc": self.res.rc, "warnings": self.res.warnings,
                "flight_mode": (self.core.manual().sp.mode if self.core.manual() else "-"), "input": "script",
                "paused": self.res.paused, "target": tgt, "target_dist": self.res.out.target_dist,
                "gesture_raw": self.op.gesture(t), "gesture_prog": self.core.gfilter.progress(t),
                "gesture_src": "script", "last_cmd": self.core.last_cmd, "fps": {"sim": 30}, "sim": True}
        osd.draw(img, info)
        if self.writer is None:
            self.writer = cv2.VideoWriter(self.video, cv2.VideoWriter_fourcc(*"mp4v"), 15,
                                          (config.FRAME_W, config.FRAME_H))
        self.writer.write(img)

    def close(self):
        if self.writer is not None:
            self.writer.release()

    def drone_pos(self):
        return self.world.pos.copy()


def wait_flying(ep):
    return ep.world.flying and not ep.world.busy


# ====================================================================== scenarios














def _follow_metrics(person_idx=0):
    m = {"n": 0, "inview": 0, "dist": [], "min_dist": 1e9, "correct": 0}

    def hook(ep, res):
        if not ep.world.flying:
            return
        b = ep.core.brain
        if getattr(b, "mode", "") not in ("FOLLOW", "ORBIT", "SPOTLIGHT") or ep.core.paused:
            return
        m["n"] += 1
        p = ep.world.objects[person_idx].at(ep.world.t)
        d = float(np.linalg.norm(ep.world.pos[:2] - p[:2]))
        m["dist"].append(d)
        m["min_dist"] = min(m["min_dist"], d)
        if res.out.target is not None:
            m["inview"] += 1
            if res.out.target.track_id == person_idx + 1:
                m["correct"] += 1
    return m, hook




def _walk_away(obj, start_t, origin, speed=60.0):
    """Turn a standing SimObject into someone walking away from `origin` (the drone) from start_t."""
    p0 = np.array(obj.pos[:2], float)
    d = p0 - np.asarray(origin[:2], float)
    d /= max(np.linalg.norm(d), 1e-6)
    head = math.degrees(math.atan2(d[1], d[0]))
    obj.path = lambda t: (*(p0 + d * speed * max(0.0, t - start_t)), head)












def sc_race(seed, layout, video=None, n=None, laps=1, det=None, distract=False, color_change=False,
            fixed_color=None, speed=None, max_s=150, opening=None):
    """Gate race on a course the brain has never seen, gates of random colours (unless fixed_color).
    Gates must be passed IN ORDER, without touching them. opening=(w, h): rectangular gates."""
    rng = np.random.default_rng(seed)
    if layout == "demo":                                  # AI-GP style: solid orange hanging square gates, loop
        gates = sim.scene_race_demo(rng, n)
    else:
        gates = sim.scene_race(rng, layout, n)
    if fixed_color is not None:
        for g in gates:
            g.color = fixed_color
    if opening is not None:
        for g in gates:
            g.opening, g.opening_h = opening
    objs = gates + (sim.scene_distractors(rng, gates) if distract else [])
    loop = layout in ("loop", "demo")
    gb = GateBrain(laps=laps if loop else 0, max_gates=None if loop else len(gates))
    if speed:
        gb.speed = speed
    # the operator sets the race geofence to the venue: course extent + 5 m (long random courses reach > 30 m)
    fence_saved = config.GATE_GEOFENCE_CM
    config.GATE_GEOFENCE_CM = max(fence_saved, max(float(np.hypot(g.pos[0], g.pos[1])) for g in gates) + 500)
    ep = Episode(objs, {"GATE-RUN": gb}, "GATE-RUN", seed, video, gates=True, gate_kind=det)
    gb.log = ep._log
    state = {"recolored": False}
    if color_change:
        def recolor(e, r):
            if gb.lap >= 1 and not state["recolored"]:
                state["recolored"] = True
                for g in gates:
                    g.color = sim.rand_gate_color(e.rng)
                e._log("[sim] ALL GATES CHANGED COLOUR")
        ep.hooks.append(recolor)
    ep.op.cmd("takeoff", 0.5)
    ep.op.hold(Gesture.THUMBS_UP, 4.0, 1.6)
    ep.run(max_s, stop=lambda e: gb.state == "DONE")
    t_end = ep.world.t
    laps_done, lap_times, speed_end = gb.lap, list(gb.lap_times), gb.speed      # landing resets the brain
    ep.op.cmd("land", ep.world.t + 0.5)
    ep.run(ep.world.t + 8, stop=lambda e: not e.world.motors)
    ep.close()
    config.GATE_GEOFENCE_CM = fence_saved
    w = ep.world
    names = [g.name for g in gates]
    expected = names * laps + ([names[0]] if loop else [])
    seq = [p["gate"] for p in w.gate_passes if p["gate"].startswith("gate")]
    k = 0
    for s in seq:
        if k < len(expected) and s == expected[k]:
            k += 1
    hits = [c for c in w.contacts if c["kind"] == "gate" and c["t"] < t_end]
    out = {"gates": len(names), "in_order": k, "need": len(expected), "passes": len(seq), "gate_hits": len(hits),
           "laps": laps_done, "lap_times": [round(x, 1) for x in lap_times],
           "max_off": max([max(p["lat"], p["vert"]) for p in w.gate_passes], default=None),
           "time": round(t_end - 4.0, 1), "speed_end": speed_end, "recolored": state["recolored"]}
    # a loop must really be LEARNED: closed after lap 1 and the laps counted (not just flown as a long line)
    laps_ok = laps_done >= laps if loop else True
    return k == len(expected) and not hits and laps_ok, out, ep


def sc_lib(seed, name, video=None, max_s=240, laps=None):
    """A SIMULATOR COURSE LIBRARY course (tello_core.courselib), raced from the ground with the race director:
    countdown, take-off, race, land. Pass = every gate in order, each flown the way the course brief says
    (stacked ladders: top first, helix / zigzag directions), no gate touched."""
    from tello_core import courselib
    gb = GateBrain()
    ep = Episode([], {"MANUAL": ManualBrain(), "GATE-RUN": gb}, "MANUAL", seed, video, gates=True)
    courselib.install(ep.world, name, seed, log=lambda m: None)
    # the vision races with the course's own gate profile (AI-GP courses: 150 / 270 cm), like the live station;
    # the previous gate sizes are put back afterwards
    with courselib.using_profile(courselib.profile_for(name)):
        if laps is not None and ep.world.race_format[0]:
            ep.world.race_format = (laps, None)
        ep.core.director.path = os.path.join(config.LOG_DIR, "sim_race_results.jsonl")
        gb.log = ep._log
        fence = config.GATE_GEOFENCE_CM
        config.GATE_GEOFENCE_CM = max(fence, max(float(np.hypot(o.pos[0], o.pos[1])) for o in ep.world.objects) + 500)
        ep.op.cmd("race:go", 1.0)
        try:
            ep.run(max_s, stop=lambda e: e.core.director.phase == "RESULT" and not e.world.motors)
        finally:
            config.GATE_GEOFENCE_CM = fence
    ep.close()
    w = ep.world
    gates = [o for o in w.objects if o.kind == "gate"]
    names = [g.name for g in gates]
    brief = getattr(w, "race_brief", None)
    laps_n, _ = w.race_format
    expected = names * max(1, laps_n) + ([names[0]] if laps_n else [])
    want_dir = {g.name: (brief[i]["dir"] if brief else None) for i, g in enumerate(gates)}
    k, wrong_dir = 0, 0
    for p in w.gate_passes:
        if k < len(expected) and p["gate"] == expected[k]:
            if want_dir.get(p["gate"]) is not None and p.get("dir") != want_dir[p["gate"]]:
                wrong_dir += 1
            k += 1
    hits = [c for c in w.contacts if c["kind"] == "gate"]
    res = ep.core.director.result or {}
    out = {"course": name, "in_order": k, "need": len(expected), "wrong_dir": wrong_dir, "gate_hits": len(hits),
           "status": res.get("status"), "total": res.get("total"), "laps": res.get("laps"), "time": round(w.t, 1),
           "landed": not w.motors}
    return k == len(expected) and not wrong_dir and not hits and out["landed"], out, ep


def sc_ar(seed, layout="big oval", video=None, laps=2, max_s=400, pads=True):
    """VIRTUAL gates (key K): the racer flies the AR course using the virtual detections it is fed in real
    flight - same code path as the live app. Pass = every virtual gate in order for `laps` laps, no misses."""
    from tello_core.arcourse import LAYOUTS, is_open
    if is_open(layout):
        laps = 1                                          # point-to-point: one run, gate 1 -> last gate
    ep = None
    gb = GateBrain(laps=laps, max_gates=None)
    ep = Episode([], {"GATE-RUN": gb}, "GATE-RUN", seed, video, gates=True)
    gb.log = ep._log
    core = ep.core
    core.ar.layout = layout
    core.ar.target_laps = laps
    core.ar.log = ep._log

    class _ARDet:                                         # the 'detector' sees the virtual gates
        def detect(self, frame):
            st = core.state
            return core.ar.detections(core.odom, core._cam_height(st), st.pitch) if st else []

    ep.gate_det = _ARDet()
    from tello_core.arcourse import room_pads             # the classroom's mission pads, laid where the app says
    ep.world.pads = [(m, float(x), float(y)) for m, (x, y) in room_pads().items()] if pads else []
    ep.op.cmd("takeoff", 0.5)
    ep.op.cmd("ar:auto", 4.0)
    room = []                                             # the drone must stay inside the room's walls

    def _in_room(e, r):
        rr = core.ar.room
        if rr is not None and e.world.flying:
            x, y = float(e.world.pos[0]), float(e.world.pos[1])
            room.append(max(rr[0] - x, x - rr[1], rr[2] - y, y - rr[3]))      # > 0 = through a wall
    ep.hooks.append(_in_room)
    ep.run(max_s, stop=lambda e: gb.state == "DONE" or len(core.ar.laps) >= laps)
    ar = core.ar
    n = len(ar.gates) or (len(LAYOUTS[layout]) if LAYOUTS[layout] is not None else 10)
    out = {"gates": n, "passes": ar.passes, "misses": ar.misses, "laps": [round(x, 1) for x in ar.laps],
           "contacts": len(ep.world.contacts), "time": round(ep.world.t, 1),
           "wall_cm": round(max(room), 0) if room else None}
    ep.close()
    inside = not room or max(room) < 0
    return ar.passes >= n * laps and ar.misses == 0 and not ep.world.contacts and inside, out, ep


class GotoBrain:
    """Test pilot for obstacle avoidance: fly to a goal point at `speed` cm/s, nose on the goal, 1.1 m up.
    It knows nothing about obstacles - the avoidance layer (FlightCore._avoid) must get it through."""
    name = "GOTO"
    autonomous = True
    expects_contact = False
    committed = False

    def __init__(self, goal=(900.0, 0.0), speed=70.0):
        from tello_core.controllers import PID
        self.goal, self.speed = goal, speed
        self.pid_ud = PID(1.2, 0.05, 0.05, 50)
        self.log = print

    def reset(self):
        pass

    abort = on_override = reset

    def on_gesture(self, g, ctx):
        pass

    def update(self, ctx):
        from tello_core.types import BrainOutput
        o = ctx.odom
        dx, dy = self.goal[0] - o.x, self.goal[1] - o.y
        brg = (math.degrees(math.atan2(dy, dx)) - o.heading + 180) % 360 - 180
        fb = (self.speed * 100 / config.RC_MAX_SPEED_CMS) if abs(brg) < 35 else 0.0
        h = ctx.state.tof or ctx.state.height
        out = BrainOutput()
        out.rc = (0, fb if math.hypot(dx, dy) > 40 else 0, float(np.clip(self.pid_ud(110 - h, ctx.dt), -40, 40)),
                  float(np.clip(1.2 * brg, -45, 45)))
        out.status = f"GOTO {math.hypot(dx, dy):.0f} cm"
        return out


def obstacle_course(rng, n=7, goal_x=900):
    """Pillars and boxes between the start and the goal; at least 2 right on the direct line."""
    objs = []
    for k in range(n):
        on_line = k < 2
        x = rng.uniform(220, goal_x - 180) if not on_line else (330 + 280 * k + rng.uniform(-30, 30))
        y = rng.uniform(-25, 25) if on_line else rng.uniform(-170, 170)
        if rng.random() < 0.5:
            size = (40.0, 40.0, 260.0)                                     # pillar
        else:
            size = (float(rng.uniform(50, 80)), float(rng.uniform(60, 110)), float(rng.uniform(150, 220)))   # box / shelf
        objs.append(sim.SimObject(f"obst{k}", "obstacle", (x, y, 0), size, sim.rand_gate_color(rng), kind="box"))
    return objs


def sc_obstacles(seed, video=None, speed=70.0):
    """OBSTACLE AVOIDANCE: an obstacle-blind pilot flies 9 m to a goal through pillars / boxes (2 on the direct line).
    Avoidance (AVOID mode, 6 Hz depth like the network) must get it there with NO contact."""
    rng = np.random.default_rng(seed)
    gb = GotoBrain(speed=speed)
    saved = config.OBSTACLE_AVOID
    config.OBSTACLE_AVOID = "avoid"
    try:
        ep = Episode(obstacle_course(rng), {"GOTO": gb}, "GOTO", seed, video)
        ep.depth = True
        gb.log = ep._log
        ep.op.cmd("takeoff", 0.5)
        ep.run(80, stop=lambda e: e.world.pos[0] > 860)
        ep.close()
    finally:
        config.OBSTACLE_AVOID = saved
    w = ep.world
    out = {"reached": bool(w.pos[0] > 860), "contacts": len(w.contacts), "time": round(w.t, 1),
           "end_x": round(float(w.pos[0])), "end_y": round(float(w.pos[1]))}
    return out["reached"] and not w.contacts, out, ep


def _answer_land_here(ep, res):
    """Episode hook = the pilot: when return-home arrives and asks LAND HERE / STAY HOVERING, tap LAND HERE."""
    prompt = res.out.overlay.get("prompt") if res is not None else None
    if prompt and any(lab == "LAND HERE" for lab, _ in prompt):
        ep.core.handle(dict(prompt)["LAND HERE"], ep.world.t)


def sc_map(seed, video=None):
    """MAPPING (pseudo-LiDAR from depth): fly the obstacle course, then RTH. Pass = the map caught most of the
    obstacles' visible outline (recall), its walls are real (precision), and RTH came home with NO contact."""
    rng = np.random.default_rng(seed)
    obst = obstacle_course(rng)
    gb = GotoBrain(speed=60.0)
    saved = config.OBSTACLE_AVOID
    config.OBSTACLE_AVOID = "avoid"
    try:
        ep = Episode(obst, {"GOTO": gb}, "GOTO", seed, video)
        ep.depth = True
        ep.op.cmd("takeoff", 0.5)
        ep.run(80, stop=lambda e: e.world.pos[0] > 860)
        t_rth = ep.world.t + 0.5
        ep.op.cmd("rth", t_rth)
        ep.hooks.append(_answer_land_here)                 # RTH asks before landing: the pilot taps LAND HERE
        ep.run(t_rth + 90, stop=lambda e: e.world.t > t_rth + 1 and not e.world.motors)
        ep.close()
    finally:
        config.OBSTACLE_AVOID = saved
    g = ep.core.map
    occ = g.occupied()
    # ground truth: cells on the obstacles' outline, in the map frame (odometry ~ world here, small drift)
    gt = np.zeros_like(occ)
    for o in obst:
        x, y = o.pos[0], o.pos[1]
        dx, dy = o.size[0] / 2, o.size[1] / 2
        for px in np.arange(x - dx, x + dx + 1, 5):
            for py in (y - dy, y + dy):
                i, j = g.cell(px, py)
                gt[i, j] = True
        for py in np.arange(y - dy, y + dy + 1, 5):
            for px in (x - dx, x + dx):
                i, j = g.cell(px, py)
                gt[i, j] = True
    seen = cv2.dilate(g.known().astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    gt_seen = gt & seen                                    # only outline the camera could have seen
    near_occ = cv2.dilate(occ.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0     # 20 cm tolerance
    near_gt = cv2.dilate(gt.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    recall = float((gt_seen & near_occ).sum() / max(gt_seen.sum(), 1))
    precision = float((occ & near_gt).sum() / max(occ.sum(), 1))
    planned = any("planned round" in m for _, m in ep.events)
    w = ep.world
    out = {"recall": round(recall, 2), "precision": round(precision, 2), "occupied_cells": int(occ.sum()),
           "rth_planned": planned, "landed": not w.motors, "home_err": round(float(np.hypot(*w.pos[:2]))),
           "contacts": len(w.contacts)}
    return recall > 0.6 and precision > 0.6 and not w.motors and not w.contacts, out, ep


def fiducial_room(L=1000, W=800, z=120, size=20, every=200):
    """Markers on the 4 walls of an L x W room centred ahead of the take-off point (ids 20+), facing inward."""
    ms, k = [], 20
    x0, y0 = -150, -W / 2
    for x in np.arange(x0 + every / 2, x0 + L, every):                 # far and near walls
        ms.append({"id": k, "x": float(x), "y": y0, "z": z, "yaw": 90.0, "size": size}); k += 1
        ms.append({"id": k, "x": float(x), "y": y0 + W, "z": z, "yaw": -90.0, "size": size}); k += 1
    for y in np.arange(y0 + every / 2, y0 + W, every):
        ms.append({"id": k, "x": x0 + L, "y": float(y), "z": z, "yaw": 180.0, "size": size}); k += 1
        ms.append({"id": k, "x": float(x0), "y": float(y), "z": z, "yaw": 0.0, "size": size}); k += 1
    return [m for m in ms if m["id"] < 50]


def sc_fiducial(seed, video=None, use=True):
    """FIDUCIAL LOCALIZATION: 4 laps of a 3.75 m square (~60 m) in a room with ArUco markers on the walls.
    Pass = position error stays small (mean < 25 cm, final < 35 cm) - without markers it drifts ~5-15 %."""
    from tello_core import choreo
    from tello_core.choreo import ShowBrain
    from tello_core.fiducials import FiducialLocalizer
    choreo.ROUTINES[99] = ("LAPS", [("climb", 120)] + [("square", "forward")] * 4)
    saved = config.SHOW_SCALE
    config.SHOW_SCALE = 2.5
    try:
        sb = ShowBrain()
        ep = Episode([], {"MANUAL": ManualBrain(), "SHOW": sb}, "MANUAL", seed, video, battery=95)
        ep.world.fiducials = fiducial_room()
        if use:
            ep.fid = FiducialLocalizer({m["id"]: m for m in ep.world.fiducials})
        errs = []
        ep.hooks.append(lambda e, r: errs.append(float(np.hypot(e.core.odom.x - e.world.pos[0],
                                                                e.core.odom.y - e.world.pos[1]))) if e.world.flying else None)
        ep.op.cmd("takeoff", 0.5)
        ep.op.cmd("show:99", 4.0)
        ep.run(170, stop=lambda e: e.world.t > 6 and sb.show is None)
        ep.close()
    finally:
        config.SHOW_SCALE = saved
        choreo.ROUTINES.pop(99, None)
    out = {"mean_err_cm": round(float(np.mean(errs)), 1), "max_err_cm": round(float(np.max(errs)), 1),
           "final_err_cm": round(errs[-1], 1), "fixes": ep.core.odom.fixes, "sigma_end": round(ep.core.odom.sigma),
           "rejected": getattr(ep.core, "fid_rejected", 0), "time": round(ep.world.t, 1)}
    return out["mean_err_cm"] < 25 and out["final_err_cm"] < 35, out, ep


def sc_show(seed, n, video=None):
    """AUTONOMOUS SHOW n (1-6) at real Tello speed limits: every step completes (no timeouts), every flip is sent,
    ends near the start point (or landed when the show lands), no contacts."""
    from tello_core import choreo
    from tello_core.choreo import ShowBrain
    sb = ShowBrain()
    ep = Episode([], {"MANUAL": ManualBrain(), "SHOW": sb}, "MANUAL", seed, video, battery=95)
    ep.world.real_model = True
    logs = []
    sb.log = lambda m: logs.append(m)
    ep.op.cmd("takeoff", 0.5)
    ep.op.cmd(f"show:{n}", 4.0)
    ep.run(240, stop=lambda e: e.world.t > 6 and sb.show is None and not e.world.busy)
    ep.close()
    w = ep.world
    steps = choreo.ROUTINES[n][1]
    want_flips = sum(1 for s in steps if s[0] == "flip")
    lands = any(s[0] == "land" for s in steps)
    flips = sum(1 for _, k, *_ in w.events if k == "flip")
    timeouts = sum("timed out" in m for m in logs)
    home = round(float(np.hypot(*w.pos[:2])))
    out = {"show": choreo.ROUTINES[n][0], "time": round(w.t, 1), "flips": f"{flips}/{want_flips}",
           "timeouts": timeouts, "home_err": home, "landed": not w.motors, "contacts": len(w.contacts),
           "odom_err": round(float(np.hypot(ep.core.odom.x - w.pos[0], ep.core.odom.y - w.pos[1]))),
           "track_err": round(float(np.hypot(ep.core.odom.x, ep.core.odom.y)))}
    # home_err (true position) includes unseen wind drift (dm/s velocity telemetry) - markers / pads remove it; the
    # show itself is judged on track_err (where it thinks it ended vs the start point)
    ok = (flips == want_flips and timeouts == 0 and out["track_err"] < 35 and home < 60 + 4.0 * w.t and not w.contacts
          and (not w.motors) == lands
          and any("complete" in m or "done" in m for m in logs))
    return ok, out, ep


def sc_brake(seed, video=None):
    """BRAKE: full forward stick (MANUAL) straight at a wall / shelf 3.5-5 m away - must stop without touching it."""
    rng = np.random.default_rng(seed)
    d = float(rng.uniform(350, 500))
    wall = sim.SimObject("shelf", "obstacle", (d, 0, 0), (30, 300, 220), (90, 90, 120), kind="box")
    saved = config.OBSTACLE_AVOID
    config.OBSTACLE_AVOID = "brake"
    try:
        ep = Episode([wall], {"MANUAL": ManualBrain(mode="HORIZON")}, "MANUAL", seed, video)
        ep.depth = True
        ep.op.cmd("takeoff", 0.5)
        ep.op.stick(4.0, 14.0, pitch=1.0)
        ep.run(15)
        ep.close()
    finally:
        config.OBSTACLE_AVOID = saved
    w = ep.world
    gap = d - 15 - float(w.pos[0])
    out = {"wall_cm": round(d), "stopped_gap_cm": round(gap), "contacts": len(w.contacts)}
    return not w.contacts and gap > 20, out, ep


def sc_gates(seed, video=None):
    return sc_race(seed, "line", video)




def sc_pads(seed, video=None):
    """Tello EDU mission pads: take off from pad 1, fly (with drifting odometry) to pad 2, come back over pad 1
    (odometry gets re-anchored), then P = precision landing on pad 2 - must touch down near its centre."""
    rng = np.random.default_rng(seed)
    ep = Episode([], {"MANUAL": ManualBrain()}, "MANUAL", seed)
    p2 = (float(rng.uniform(180, 260)), float(rng.uniform(-60, 60)))
    ep.world.pads = [(1, 0.0, 0.0), (2, *p2)]
    log = []
    ep.hooks.append(lambda e, r: log.append((e.world.t, e.core.odom.x - e.world.pos[0], e.core.odom.y - e.world.pos[1])))
    ep.op.cmd("takeoff", 0.5)
    ep.run(5)
    target = {"p": p2}

    def pilot(t):                                    # flies by eye toward the target pad, stops over it
        w = ep.world
        dx, dy = target["p"][0] - w.pos[0], target["p"][1] - w.pos[1]
        d = math.hypot(dx, dy)
        err = (math.degrees(math.atan2(dy, dx)) - w.yaw + 180) % 360 - 180
        if d < 12:
            return {"roll": 0.0, "pitch": 0.0, "throttle": 0.0, "yaw": 0.0}
        return {"roll": 0.0, "throttle": 0.0, "yaw": float(np.clip(err / 40, -0.6, 0.6)),
                "pitch": float(np.clip(d / 120, 0.15, 0.6)) if abs(err) < 15 else 0.0}
    ep.op.axes = pilot
    ep.run(30, stop=lambda e: math.hypot(e.world.pos[0] - p2[0], e.world.pos[1] - p2[1]) < 12 and e.world.t > 8)
    target["p"] = (0.0, 0.0)                          # back over pad 1 (re-anchors odometry) ...
    ep.run(ep.world.t + 25, stop=lambda e: math.hypot(*e.world.pos[:2]) < 12)
    target["p"] = (p2[0] + 25, p2[1] - 20)            # ... and to pad 2 again, deliberately a bit off-centre
    ep.run(ep.world.t + 25, stop=lambda e: math.hypot(e.world.pos[0] - p2[0] - 25, e.world.pos[1] - p2[1] + 20) < 12)
    ep.op.axes = lambda t: {"roll": 0.0, "pitch": 0.0, "throttle": 0.0, "yaw": 0.0}
    ep.run(ep.world.t + 1.0)
    seen_pad2 = ep.core.state.pad_id
    ep.op.cmd("padland", ep.world.t + 0.5)
    ep.run(ep.world.t + 20, stop=lambda e: not e.world.motors)
    landed = not ep.world.motors
    err = math.hypot(ep.world.pos[0] - p2[0], ep.world.pos[1] - p2[1])
    out = {"pad_seen_before_land": seen_pad2, "landed": landed, "land_err_cm": round(err, 1),
           "pads_mapped": sorted(getattr(ep.core, "pad_map", {}).keys())}
    return landed and err < 10 and seen_pad2 == 2, out, ep


def sc_rect(seed, video=None):
    """Rectangular gates (100 wide x 70 tall opening, 120 x 90 frame) - run with --gate-size 100x70."""
    keys = ("GATE_OPENING_CM", "GATE_OPENING_H_CM", "GATE_OUTER_CM", "GATE_OUTER_H_CM")
    saved = [getattr(config, k) for k in keys]
    for k, v in zip(keys, (100, 70, 120, 90)):
        setattr(config, k, v)
    try:
        return sc_race(seed, "slalom", video, opening=(100, 70))
    finally:
        for k, v in zip(keys, saved):
            setattr(config, k, v)


# ---------------------------------------------------------------------- safety scenarios
def sc_safety(seed, video=None):
    """Several safety behaviours in one; returns per-check results."""
    checks = {}

    # 1) takeoff refused on low battery; critical battery mid-flight forces landing
    ep = Episode([], {"MANUAL": ManualBrain()}, "MANUAL", seed, battery=config.MIN_TAKEOFF_BATTERY - 3)
    ep.op.cmd("takeoff", 0.5)
    ep.run(3)
    checks["low_battery_takeoff_refused"] = not ep.world.motors
    ep = Episode([], {"MANUAL": ManualBrain()}, "MANUAL", seed, battery=60)
    ep.op.cmd("takeoff", 0.5)
    ep.run(10)
    ep.world.battery = config.CRITICAL_BATTERY_LAND - 0.5        # battery sags mid-flight
    ep.run(40, stop=lambda e: not e.world.motors)
    checks["low_battery_autoland"] = not ep.world.motors and any("auto land" in m for _, m in ep.events)

    # 2) emergency kill drops motors immediately
    ep = Episode([], {"MANUAL": ManualBrain()}, "MANUAL", seed)
    ep.op.cmd("takeoff", 0.5)
    ep.op.cmd("kill", 5.0)
    ep.run(7)
    checks["kill_cuts_motors"] = not ep.world.motors

    # 3) RTH returns near home (dead reckoning, wind not in odometry)
    ep = Episode([], {"MANUAL": ManualBrain()}, "MANUAL", seed)
    ep.op.cmd("takeoff", 0.5)
    ep.op.stick(4, 8, pitch=0.8)
    ep.op.stick(8, 9.5, yaw=0.8)
    ep.op.stick(9.5, 12, pitch=0.8, roll=0.4)
    ep.op.cmd("rth", 13)
    ep.hooks.append(_answer_land_here)                     # RTH asks before landing: the pilot taps LAND HERE
    ep.run(45, stop=lambda e: e.world.t > 14 and not e.world.motors)
    err = float(np.linalg.norm(ep.world.pos[:2]))
    checks["rth_lands_near_home"] = (not ep.world.motors) and err < 100
    checks["rth_error_cm"] = round(err)

    passed = all(v for k, v in checks.items() if not k.endswith("_cm"))
    return passed, checks, ep


def sc_fpv(seed, video=None):
    checks = {}
    for mode in ("ANGLE", "HORIZON", "ACRO"):
        lim = config.FPV_RATES[mode][3]                      # rate ceiling of the mode (HORIZON 90 since 10-07)
        mb = ManualBrain(mode=mode)
        ep = Episode([], {"MANUAL": mb}, "MANUAL", seed, battery=90)
        ep.op.cmd("takeoff", 0.5)
        ep.op.stick(4, 7, pitch=1.0, roll=1.0, yaw=1.0, throttle=1.0)
        peak = {"v": 0}
        ep.hooks.append(lambda e, r: peak.__setitem__("v", max(peak["v"], *[abs(x) for x in r.rc])))
        ep.run(7)
        checks[f"{mode}_rc_limit"] = peak["v"] <= lim and peak["v"] >= lim - 5
        ep.run(8.5)
        coast = float(np.linalg.norm(ep.world.vel[:2]))
        if mode == "ACRO":
            checks["ACRO_momentum_coasts"] = coast > 30
            ep.op.cmd("airbrake", ep.world.t)
            ep.run(ep.world.t + 1.5)
            checks["ACRO_airbrake_stops"] = float(np.linalg.norm(ep.world.vel[:2])) < 15
        else:
            checks[f"{mode}_stops_on_release"] = coast < 15

    # flips
    mb = ManualBrain(mode="ANGLE")
    ep = Episode([], {"MANUAL": mb}, "MANUAL", seed, battery=90)
    ep.op.cmd("takeoff", 0.5)
    ep.op.cmd("flip", 4.0)
    ep.run(6)
    checks["ANGLE_flip_refused"] = not any(k == "flip" for _, k, _ in ep.world.events)
    ep.op.cmd("flightmode:HORIZON", 6.2)
    ep.op.stick(6.5, 7.5, roll=1.0)
    ep.op.cmd("flip", 7.0)
    ep.run(9)
    checks["HORIZON_flip_full_stick"] = any(k == "flip" and d == "r" for _, k, d in ep.world.events)

    mb = ManualBrain(mode="ACRO")
    ep = Episode([], {"MANUAL": mb}, "MANUAL", seed, battery=45)
    ep.op.cmd("takeoff", 0.5)
    ep.op.cmd("flip", 4.0)
    ep.run(6)
    checks["flip_refused_low_battery"] = not any(k == "flip" for _, k, _ in ep.world.events)
    return all(checks.values()), checks, ep








SCENARIOS = {
    "gates":("Gates - 3 in a row, random colours", sc_gates),
    "gates_fixed": ("Gates - orange, fixed-colour detector",
                    lambda s, v=None: sc_race(s, "line", v, det="color", fixed_color=(0, 120, 255))),
    "slalom": ("Gates - 5 gate slalom", lambda s, v=None: sc_race(s, "slalom", v)),
    "aigp": ("Gates - UNKNOWN course 5-7 gates", lambda s, v=None: sc_race(s, "random", v)),
    "aigp_distract": ("Gates - unknown + look-alikes", lambda s, v=None: sc_race(s, "random", v, distract=True)),
    "loop": ("Gates - 5 gate loop, 2 laps, recolour", lambda s, v=None: sc_race(s, "loop", v, laps=2, color_change=True)),
    "rect": ("Gates - rectangular 100x70 slalom", sc_rect),
    "slalom9": ("Gates - 9 gate slalom", lambda s, v=None: sc_race(s, "slalom", v, n=9, max_s=260)),
    "aigp_long": ("Gates - UNKNOWN course 10-12 gates",
                  lambda s, v=None: sc_race(s, "random", v, n=10 + s % 3, max_s=320)),
    "loop10": ("Gates - 10 gate loop, 2 laps", lambda s, v=None: sc_race(s, "loop", v, n=10, laps=2, max_s=420)),
    # APEX: maximum speed level 5, several laps - the target is every gate, in order, zero clips
    "apex_loop": ("APEX - 5-gate loop x3 laps, speed 5", lambda s, v=None: sc_race(s, "loop", v, laps=3, speed=5,
                                                                                   max_s=300)),
    "apex_aigp": ("APEX - AI-GP orange hanging loop, 8 gates x3, speed 5",
                  lambda s, v=None: sc_race(s, "demo", v, n=8, laps=3, speed=5, max_s=420)),
    "apex_unknown": ("APEX - unknown 5-7 gates, speed 5", lambda s, v=None: sc_race(s, "random", v, speed=5)),
    "apex_slalom": ("APEX - 9-gate slalom, speed 5", lambda s, v=None: sc_race(s, "slalom", v, n=9, speed=5,
                                                                               max_s=260)),
    "apex_loop10": ("APEX - 10-gate loop x2, speed 5", lambda s, v=None: sc_race(s, "loop", v, n=10, laps=2, speed=5,
                                                                                 max_s=420)),
    "obstacles": ("OBSTACLE AVOID - 9 m through pillars / boxes", sc_obstacles),
    "brake": ("OBSTACLE BRAKE - full stick at a wall", sc_brake),
    "map": ("MAPPING - pseudo-LiDAR map + RTH round obstacles", sc_map),
    "fiducial": ("FIDUCIAL localization - ArUco on the walls, 60 m of laps", sc_fiducial),
    **{f"show{k}": (f"SHOW {k} autonomous", (lambda k: lambda s, v=None: sc_show(s, k, v))(k)) for k in range(1, 3)},
    "ladder": ("Gates - A2RL ladder (climb / descend)", lambda s, v=None: sc_race(s, "ladder", v, max_s=200)),
    "splits": ("Gates - A2RL split-S (dive + 180 turn)", lambda s, v=None: sc_race(s, "splits", v, max_s=200)),
    "ar_oval8": ("VIRTUAL gates - big oval, 2 laps", lambda s, v=None: sc_ar(s, "big oval", v)),
    "ar_random": ("VIRTUAL gates - random, point to point", lambda s, v=None: sc_ar(s, "random", v, max_s=600)),
    "pads": ("Mission pads - map + precision land", sc_pads),
    "safety": ("Safety checks (battery, KILL, RTH)", sc_safety),
    "fpv": ("FPV modes/flips", sc_fpv),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", "--runs", type=int, default=10)
    ap.add_argument("-s", "--scenarios", nargs="*", default=list(SCENARIOS))
    ap.add_argument("--video", action="store_true", help="save an OSD video of run 0 for each scenario")
    ap.add_argument("--seed", type=int, default=100)
    args = ap.parse_args()

    os.makedirs(REPORT_DIR, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    try:
        from rich.console import Console
        from rich.table import Table
        con = Console()
    except Exception:
        con = None

    report = {"time": stamp, "runs": args.runs, "scenarios": {}}
    summary = []
    t_all = time.time()
    for key in args.scenarios:
        title, fn = SCENARIOS[key]
        runs = 1 if key in ("safety", "fpv") else args.runs
        results = []
        t0 = time.time()
        for i in range(runs):
            seed = args.seed + i
            video = os.path.join(REPORT_DIR, f"{key}_{stamp}.mp4") if (args.video and i == 0) else None
            try:
                ok, metrics, ep = fn(seed, video) if video else fn(seed)
                fails = [m for _, m in ep.events if "fail" in m.lower()]
            except Exception as e:
                import traceback
                traceback.print_exc()
                ok, metrics = False, {"exception": repr(e)}
            results.append({"seed": seed, "pass": bool(ok), **metrics})
            mark = "PASS" if ok else "FAIL"
            line = f"  {key:14} run {i + 1:2d}/{runs}  {mark}  " + " ".join(
                f"{k}={v}" for k, v in metrics.items() if k not in ("target",))
            if con:
                con.print(("[green]" if ok else "[red]") + line.replace("[", "\\["))
            else:
                print(line)
        n_pass = sum(r["pass"] for r in results)
        report["scenarios"][key] = {"title": title, "passed": n_pass, "runs": runs, "results": results,
                                    "seconds": round(time.time() - t0, 1)}
        summary.append((key, title, n_pass, runs, results))

    path = os.path.join(REPORT_DIR, f"report_{stamp}.json")
    with open(path, "w") as f:
        json.dump(report, f, indent=1, default=str)

    if con:
        tb = Table(title=f"SIMULATION SUMMARY ({time.time() - t_all:.0f}s)")
        tb.add_column("scenario")
        tb.add_column("pass", justify="right")
        tb.add_column("key metrics (mean)")
        for key, title, n_pass, runs, results in summary:
            nums = {}
            for r in results:
                for k, v in r.items():
                    if isinstance(v, (int, float)) and not isinstance(v, bool) and k != "seed":
                        nums.setdefault(k, []).append(v)
            km = "  ".join(f"{k}={np.mean(v):.0f}" for k, v in list(nums.items())[:5])
            style = "green" if n_pass == runs else ("yellow" if n_pass >= 0.8 * runs else "red")
            tb.add_row(title, f"[{style}]{n_pass}/{runs}[/{style}]", km)
        con.print(tb)
    else:
        for key, title, n_pass, runs, _ in summary:
            print(f"{title:30} {n_pass}/{runs}")
    print(f"\nreport: {path}")
    all_ok = all(n == r for _, _, n, r, _ in summary)
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
