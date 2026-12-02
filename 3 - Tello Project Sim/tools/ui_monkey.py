"""UI MONKEY - clicks round the REAL control station headless, at random, while the simulator drone flies.

The station is tello_master's (every mode, FLIGHT HUB + GROUND CONTROL, the CONTROLS / PREFLIGHT windows when they are
open), built from the same LiveSession / FlightCore code the live app runs - only the OpenCV windows are swapped for
headless ones and the simulator is stepped by hand (time.time() follows the simulator clock while it runs, so the
station's timers - KILL double tap, notices, result card - behave as they would live).

Each step: ONE random thing a person could do - tap any button that is on screen (either window, enabled or not), press
a key, or push the sticks for a moment - then the simulator runs on for 0.03 - 1.5 s. After every step:
  * no exception, both windows render at their size, KILL + LAND are on the FLIGHT HUB rail (KILL always enabled)
  * nothing stuck: the race director's COUNTDOWN / TAKEOFF / LANDING / RESULT end on time, LAND lands, KILL cuts the
    motors at once
  * frame time (drawing both windows) is recorded
At the end of each seed the CLOSING FLOW runs through the buttons: land, OK the result card, RACE GATES tab, pick a
course, RACE GO -> the race ends -> result card -> OK -> idle. Buttons that never changed anything a person can see are
listed as DEAD, ones that sometimes did nothing as SILENT.

    python tools/ui_monkey.py --seeds 1-8 --steps 600
    python tools/ui_monkey.py --seeds 3 --steps 2000 --course "aigp chicane" --start MANUAL --verbose
"""

import argparse
import collections
import contextlib
import copy
import os
import shutil
import sys
import tempfile
import time
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from tello_core import config, ui  # noqa: E402
from tello_core.types import Gesture  # noqa: E402

DT = 1 / 30
SUBSTEPS = 3

# keys a person might press (q / ESC = quit are left out: the monkey keeps the station running)
KEYS = {"T": ord("t"), "L": ord("l"), "H": ord("h"), "R": ord("r"), "P": ord("p"), "K": ord("k"), "Y": ord("y"),
        "M": ord("m"), "TAB": 9, "U": ord("u"), "O": ord("o"), ";": ord(";"), "'": ord("'"), ",": ord(","),
        "I": ord("i"), "ENTER": 13, "BACKSPACE": 8, "F8": 0x770000, "F1": 0x700000, "F2": 0x710000, "F3": 0x720000,
        "F4": 0x730000, "F9": 0x780000, "F10": 0x790000, "+": ord("+"), "-": ord("-"), "*": ord("*"), "/": ord("/"),
        "[": ord("["), "]": ord("]"), "J": ord("j"), "Z": ord("z"), "X": ord("x"), "E": ord("e"), "G": ord("g"),
        "V": ord("v"), "C": ord("c"), "B": ord("b"), "F": ord("f"), "N": ord("n"), "SPACE": 32,
        **{str(d): ord(str(d)) for d in range(10)}, ".": ord(".")}
KEY_WEIGHT = {"SPACE": 0.15, "N": 0.3, "/": 0.3, "BACKSPACE": 0.5}
CMD_WEIGHT = {"kill": 0.2, "ui:fullscreen": 0.2, "rec": 0.3, "ui:flightlog": 0.2, "sim:reset": 0.5}


class _Pad:                                 # no PS4 controller
    connected, name = False, ""

    def rumble(self, *a):
        pass

    def pop_events(self):
        return []


class _Mux:
    active = "monkey"


def config_snapshot():
    return {k: copy.deepcopy(v) for k, v in vars(config).items() if k.isupper()}


def config_restore(snap):
    for k, v in snap.items():
        setattr(config, k, v)


class HeadlessStation:
    """tello_master's control station on the simulator, no windows, stepped by hand. Use as a context manager (config,
    the clock and the temp folder are restored / removed on exit)."""

    def __init__(self, seed=1, course="oval", start="GATE-RUN", log_to=None):
        self.seed, self.course, self.start = seed, course, start
        self.lines = []                     # station log
        self.log_to = log_to

    # ------------------------------------------------ setup / teardown
    def __enter__(self):
        import argparse as _ap

        import tello_master
        from tello_core.drone import make_drone
        from tello_core.runtime import FlightCore, LiveSession
        self._cfg = config_snapshot()
        self.tmp = tempfile.mkdtemp(prefix="ui_monkey_")
        config.DATASET_DIR = os.path.join(self.tmp, "datasets")       # REC writes here, not into the project
        config.UI_PREFS_FILE = os.path.join(self.tmp, "ui_prefs.json")  # the person's saved view is never touched
        config.SIM_COURSE = None if self.course == "playground" else self.course   # playground = the SIMULATOR
        config.SIM_SCENE = "playground"                                            # menu entry (people, objects)
        config.SHOWCASE = None
        args = _ap.Namespace(sim=True, webcam_cam=None, gestures=None, web=False, plain=True, record=False,
                             seed=self.seed, no_detect=False, autoquit=0, snapshot=None, script=None)
        self.drone = make_drone(args, log=self._log)                  # the live station's simulator drone...
        self.world = self.drone.world                                 # ...stepped by hand (no physics thread)
        self._real_time = time.time
        t0 = self._real_time()
        time.time = lambda: t0 + self.world.t                         # station clock = simulator clock
        sess = self.sess = LiveSession(tello_master.APP, tello_master.make_brains(), self.start, args, station=True,
                                       **tello_master.SESSION_KW)
        sess.headless = True
        sess._log = self._log
        sess.drone, sess.detectors = self.drone, {}
        from tello_core.detection import make_gate_detector
        from tello_core.recorder import DataRecorder
        sess.recorder, sess.pad, sess.gate_det, sess.depth = DataRecorder(self._log), _Pad(), make_gate_detector(), None
        for b in sess.brains.values():
            b.log = self._log
        core = self.core = FlightCore(self.drone, sess.brains, self.start, self._log)
        core.director.path = os.path.join(self.tmp, "race_results.jsonl")   # never the real leaderboard
        sess._welcome_until = time.time() + 20.0
        self.hub = ui.TouchWindow(sess.win, config.DRONE_WIN_SIZE, headless=True)
        self.station = ui.TouchWindow(sess.station_win, config.STATION_WIN_SIZE, headless=True)
        self.fps = {"loop": 30.0, "vid": 30.0, "det": 30.0, "hand": 0.0}
        self.last_fid, self.last_det_fid, self.gate_dets = -1, -1, []
        self.res = None
        self.handled = []                   # every command FlightCore.handle() got: (sim t, cmd)
        real_handle = core.handle

        def handle(cmd, t=0.0):
            self.handled.append((self.world.t, cmd))
            return real_handle(cmd, t)
        core.handle = handle
        self.tick(render=True)
        return self

    def __exit__(self, *exc):
        time.time = self._real_time
        try:
            self.sess.recorder.stop()
        finally:
            config_restore(self._cfg)
            shutil.rmtree(self.tmp, ignore_errors=True)
        return False

    def _log(self, msg):
        self.lines.append((round(self.world.t, 2) if hasattr(self, "world") else 0.0, str(msg)))
        if self.log_to:
            self.log_to(f"[{self.lines[-1][0]:7.2f}] {msg}")

    # ------------------------------------------------ one tick of the live loop
    def tick(self, sticks=None, render=True):
        """Physics, vision, queued taps -> events, FlightCore tick, and (render=True) both windows drawn."""
        sess, core, drone = self.sess, self.core, self.drone
        for _ in range(SUBSTEPS):
            drone.advance(DT / SUBSTEPS)
        now = time.time()
        frame, fid = drone.get_frame()
        det = sess._det_for(core.active)
        if fid != self.last_fid:
            self.last_fid = fid
            det.submit(frame, fid)
            self.gate_dets = sess._detect_gates(core, frame, self.gate_dets)
        dets, det_fid = det.latest()
        fresh = det_fid != self.last_det_fid
        self.last_det_fid = det_fid
        touch = self.hub.pop_commands() + self.station.pop_commands()
        touch, sess._pending = touch + sess._pending, []
        for ev in touch:
            self.on_event(ev, lambda e=ev: sess._ui_event(core, e, now))
        sticks = sticks or {"roll": 0.0, "pitch": 0.0, "throttle": 0.0, "yaw": 0.0}
        res = self.res = core.tick(now, DT, dets, fresh, self.gate_dets, [], Gesture.NONE, now, False, sticks, 0.0,
                                   frame=frame, det_period=1 / 15)
        if core.notice[0] and now < core.notice[1]:
            res.warnings.insert(0, core.notice[0])
        sess.recorder.record(now, frame, dets, self.gate_dets, res.state, core.active, res.status, res.rc)
        if not render:
            return None
        t0 = time.perf_counter()
        info = sess._osd_info(core, res, self.fps, _Mux(), None, None, Gesture.NONE)
        canvas, buttons, _ = sess._draw_hub(core, res, frame, dets, self.gate_dets, [], info, now)
        self.hub.show(canvas, buttons)
        scan, sbtn = ui.station_view(None, core, res, Gesture.NONE, (Gesture.NONE, 0.0), sess.station_gestures, None,
                                     sess.recorder.on, self.fps, sess.sections)
        self.station.show(scan, sbtn)
        sess._controls_window(core)
        sess._preflight_window(core, drone, res, self.fps, sess.pad, now)
        return time.perf_counter() - t0

    def on_event(self, ev, run):            # hook: the monkey measures what each event changed
        run()

    # ------------------------------------------------ what is on screen
    def windows(self):
        out = [("hub", self.hub), ("station", self.station)]
        for name, attr in (("controls", "_ctl_win"), ("preflight", "_pf_win")):
            w = getattr(self.sess, attr, None)
            if w is not None:
                out.append((name, w))
        return out

    def visible_buttons(self):
        return [(name, b) for name, w in self.windows() for b in w.buttons]

    def find(self, cmd, window=None, enabled=True):
        for name, b in self.visible_buttons():
            if b.cmd == cmd and (window is None or name == window) and (b.enabled or not enabled):
                return name, b
        return None

    def tap(self, window, b, rng=None, double=False):
        w = dict(self.windows())[window]
        x1, y1, x2, y2 = b.rect
        if rng is None:
            x, y = (x1 + x2) // 2, (y1 + y2) // 2
        else:
            x, y = int(rng.integers(x1 + 1, max(x1 + 2, x2))), int(rng.integers(y1 + 1, max(y1 + 2, y2)))
        w.click(x, y)
        if double:
            w.click(x, y)

    def press(self, code):
        self.sess._key(self.core, code, time.time())

    def run(self, seconds, sticks=None, render_every=8, until=None):
        """Simulator on for `seconds` (renders every few ticks + the last one); stops early when until(self)."""
        n = max(1, int(round(seconds / DT)))
        worst = 0.0
        for i in range(n):
            ft = self.tick(sticks, render=(i == n - 1 or i % render_every == 0))
            worst = max(worst, ft or 0.0)
            if until is not None and until(self):
                if i != n - 1:
                    worst = max(worst, self.tick(render=True) or 0.0)
                break
        return worst


# ====================================================================== the monkey
def fingerprint(hs):
    """Everything a person could SEE change (logs excluded - the clean FLIGHT HUB does not show the log)."""
    c, s, w = hs.core, hs.sess, hs.world
    b = c.brain
    m = c.manual()
    return (c.active, c.speed_mode, c.last_cmd, c.notice[0], c.director.phase, c.ar.active, c.ar.layout,
            c.ar.target_laps, c.ar.next, c.rth is not None, c.ar_return is not None, getattr(c, "sim_course_pick", None),
            getattr(w, "course_name", None), tuple(sorted(s.hub.items())), tuple(sorted(s.sections.items())),
            bool(getattr(s, "controls_open", False)), bool(getattr(s, "preflight_open", False)),
            getattr(s, "_ctl_tab", 0), frozenset(getattr(s, "_pf_ticked", ())), s.recorder.on, s.station_gestures,
            s.show_help, s.__dict__.get("course_page"),
            config.HUD_STYLE, config.SHOW_DETECTIONS, config.MANUAL_DETECT_GATES, config.OBSTACLE_AVOID, config.SIM_VIEW,
            config.GESTURES_ON, config.AR_GATE_STYLE, config.GATE_PROFILE, config.GATE_DETECTOR, config.OBJECT_DETECTOR,
            bool(config.SHOWCASE),
            getattr(b, "state", None), getattr(b, "mode", None), getattr(b, "speed", None), getattr(b, "action", None),
            getattr(b, "show", None), getattr(b, "circuit", None), m.sp.mode if m else None,
            w.flying, w.motors, w.busy, round(w.battery), hs.hub.fullscreen, hs.station.fullscreen,
            tuple(sorted((k, v > time.time()) for k, v in hs.hub.armed.items())),
            tuple(sorted((k, v > time.time()) for k, v in hs.station.armed.items())))


class Monkey:
    def __init__(self, hs, rng, verbose=False):
        self.hs, self.rng, self.verbose = hs, rng, verbose
        self.stats = collections.defaultdict(lambda: [0, 0, 0, 0])   # cmd -> [n, visible, log only, nothing]
        self.problems = []                  # (kind, detail)
        self.frame_times = []
        self.history = collections.deque(maxlen=25)
        self.phase_t = (hs.core.director.phase, hs.world.t)
        self.land_t = None
        hs.on_event = self._measured

    def _measured(self, ev, run):
        hs = self.hs
        fp0, n0 = fingerprint(hs), len(hs.lines)
        run()
        self._score(ev, fp0, n0)

    def _score(self, key, fp0, n0):
        hs = self.hs
        st = self.stats[key]
        st[0] += 1
        if fingerprint(hs) != fp0:
            st[1] += 1
        elif len(hs.lines) > n0:
            st[2] += 1
        else:
            st[3] += 1

    # ------------------------------------------------ one random action
    def step(self, i):
        hs, rng = self.hs, self.rng
        r = rng.random()
        if r < 0.70:
            vis = hs.visible_buttons()
            wts = np.array([CMD_WEIGHT.get(b.cmd, 1.0) for _, b in vis])
            win, b = vis[int(rng.choice(len(vis), p=wts / wts.sum()))]
            dbl = b.confirm and rng.random() < 0.6
            act = f"tap {win}:{b.cmd}" + (" (double)" if dbl else "") + ("" if b.enabled else " [disabled]")
            hs.tap(win, b, rng, double=dbl)
            sticks = None
        elif r < 0.92:
            names = list(KEYS)
            wts = np.array([KEY_WEIGHT.get(k, 1.0) for k in names])
            k = names[int(rng.choice(len(names), p=wts / wts.sum()))]
            act = f"key {k}"
            fp0, n0, p0 = fingerprint(hs), len(hs.lines), len(hs.sess._pending)
            hs.press(KEYS[k])
            if len(hs.sess._pending) == p0:     # (keys that queue a station event are scored as that event)
                self._score(f"key:{k}", fp0, n0)
            sticks = None
        else:
            sticks = {a: float(rng.uniform(-1, 1)) * (rng.random() < 0.7) for a in ("roll", "pitch", "throttle", "yaw")}
            act = "sticks " + " ".join(f"{a[0]}{v:+.1f}" for a, v in sticks.items())
        self.history.append((round(hs.world.t, 2), act))
        if self.verbose:
            print(f"  {i:5d} t={hs.world.t:7.2f} {act}")
        n_before = len(hs.handled)
        secs = float(rng.choice([DT, 0.1, 0.25, 0.5, 1.0, 1.5], p=[0.25, 0.2, 0.2, 0.15, 0.1, 0.1]))
        if sticks is not None:
            secs = max(secs, 0.5)
        ft = hs.run(secs, sticks=sticks)
        self.frame_times.append(ft)
        self._check(n_before)

    def _problem(self, kind, detail):
        self.problems.append((kind, detail, list(self.history)))
        if self.verbose:
            print(f"  !! {kind}: {detail}")

    def _check(self, n_before):
        hs, w = self.hs, self.hs.world
        d = hs.core.director
        H, W = config.DRONE_WIN_SIZE[1], config.DRONE_WIN_SIZE[0]
        if hs.hub.canvas is None or hs.hub.canvas.shape != (H, W, 3):
            self._problem("render", f"FLIGHT HUB canvas {None if hs.hub.canvas is None else hs.hub.canvas.shape}")
        if hs.station.canvas is None or hs.station.canvas.shape[:2] != config.STATION_WIN_SIZE[::-1]:
            self._problem("render", "GROUND CONTROL canvas wrong size")
        hub_cmds = {b.cmd: b for b in hs.hub.buttons}
        if "kill" not in hub_cmds or not hub_cmds["kill"].enabled:
            self._problem("safety", "KILL missing / disabled on the FLIGHT HUB")
        if "land" not in hub_cmds:
            self._problem("safety", "LAND missing on the FLIGHT HUB")
        st_cmds = {b.cmd for b in hs.station.buttons}
        if "kill" not in st_cmds or "land" not in st_cmds:
            self._problem("safety", "KILL / LAND missing on GROUND CONTROL")
        # no dead ends: from the FLIGHT HUB itself there is always a way to the courses and back to every panel
        if "ui:courses" not in hub_cmds and "ui:hudstyle" not in hub_cmds:
            self._problem("trap", f"no way to the course picker from the FLIGHT HUB (HUD {config.HUD_STYLE})")
        if config.HUD_STYLE == "clean" and "ui:clean" not in hub_cmds and not hs.sess.course_page:
            self._problem("trap", "no CLEAN / SHOW ALL chip on the FLIGHT HUB")
        # commands this step: KILL must have cut the motors, LAND must land
        new = hs.handled[n_before:]
        for t, cmd in new:
            if cmd == "kill" and w.motors:
                self._problem("safety", "KILL handled but the motors still run")
            if cmd in ("land", "padland") and (w.flying or w.motors):
                self.land_t = self.land_t or t
            if cmd in ("takeoff", "race:go", "race:virtual") or cmd.startswith("do:gates") or cmd == "padbtn:cross":
                self.land_t = None
        if self.land_t is not None:
            if not w.motors:
                self.land_t = None
            elif w.t - self.land_t > 15.0 and "takeoff" not in w.busy:
                self._problem("stuck", f"LAND at t={self.land_t:.1f} but still flying at t={w.t:.1f} (busy={w.busy!r})")
                self.land_t = None
        # race director: every phase ends
        if d.phase != self.phase_t[0]:
            self.phase_t = (d.phase, w.t)
        age = w.t - self.phase_t[1]
        limit = {"COUNTDOWN": config.RACE_COUNTDOWN_S + 1.0, "TAKEOFF": 14.0, "LANDING": 35.0,
                 "RESULT": config.RACE_RESULT_SHOW_S + 2.0, "RACING": 900.0}.get(d.phase)
        if limit is not None and age > limit:
            self._problem("stuck", f"race director in {d.phase} for {age:.0f} s")
            self.phase_t = (d.phase, w.t)

    # ------------------------------------------------ the closing flow
    def closing_flow(self, course_cmd=None):
        """Land, OK the card, RACE GATES, defaults for the gate vision, load a course, RACE GO -> race ends -> OK."""
        hs = self.hs
        w, d = hs.world, hs.core.director
        notes = []

        def tap(cmd, window=None, wait=0.3):
            f = hs.find(cmd, window)
            if f is None:
                return False
            hs.tap(*f)
            hs.run(wait)
            return True
        if w.motors:
            tap("land", "hub")
            hs.run(25.0, until=lambda h: not h.world.motors)
        if w.motors:
            return ["could not land"]
        hs.run(1.0)
        if d.phase == "RESULT" and not tap("race:dismiss"):
            notes.append("no OK on the result card")
        for c in ("do:cancel",):
            tap(c, "hub")
        if config.HUD_STYLE != "clean" and not tap("ui:hudstyle", "hub"):
            notes.append("classic FLIGHT HUB has no way back to the clean one")
        if hs.core.active != "GATE-RUN" and not tap("brain:GATE-RUN", "hub"):
            notes.append("no RACE GATES tab")
        # gate vision back to the defaults through the DETECTION section (open it if needed)
        if config.GATE_DETECTOR != "auto" or config.GATE_PROFILE != "small":
            if hs.find("gatedet:auto") is None:          # (clean GROUND CONTROL: in MORE; classic: DETECTION)
                tap("ui:sec:more") or tap("ui:sec:detection")
            if config.GATE_DETECTOR != "auto" and not tap("gatedet:auto"):
                notes.append("no FINDER button")
            if config.GATE_PROFILE != "small" and not tap("gateprof:small"):
                notes.append("no SMALL 60 button")
        if config.SHOWCASE and hs.find("ui:showcase"):
            tap("ui:showcase")
        if hs.core.ar.active:
            tap("ar")
        if w.battery < 60 and not tap("sim:battery"):
            notes.append("no SWAP BATTERY")
        before = w.objects
        if course_cmd:
            hs.core.handle(course_cmd, time.time())
            hs.run(0.3)
        else:                               # SIM COURSE button on the rail -> course picker -> NEW RANDOM COURSE
            if not hs.sess.course_page and not tap("ui:courses", "hub"):
                notes.append("no SIM COURSE button on the rail")
            if not tap("simcourse:random", "hub"):
                notes.append("no NEW RANDOM COURSE in the course picker")
            if hs.sess.course_page:
                notes.append("course picker still open after picking")
        if w.objects is before:
            notes.append(f"no new course loaded ({w.course_name})")
        if not tap("race:go", "hub"):
            return notes + ["no RACE GO on the rail"]
        hs.run(360.0, until=lambda h: h.core.director.phase in ("RESULT", "IDLE") and not h.world.motors,
               render_every=30)                    # (a finished race flies its VICTORY lap before it lands)
        if d.phase != "RESULT":
            b = hs.core.brain
            return notes + [f"race did not end with a result card (phase {d.phase}, {b.name} "
                            f"{getattr(b, 'state', '') or getattr(b, 'show', '')}, course {w.course_name})"]
        res = d.result or {}
        notes.append(f"race {res.get('status')} {res.get('course')} {res.get('total')} s")
        if not (d.result or {}).get("status") == "FINISHED" or not hs.core.race_splits:
            notes.append("no gate splits for a finished race")
        # result card: NEW RANDOM + GO -> races at once -> STOP RACE -> DNF card -> NEXT COURSE -> OK -> idle
        before = w.objects
        if not tap("simcourse:random+go", "hub"):
            return notes + ["no NEW RANDOM + GO on the result card"]
        if w.objects is before:
            notes.append("NEW RANDOM + GO did not load another course")
        if d.phase != "COUNTDOWN":
            return notes + [f"NEW RANDOM + GO did not start a countdown (phase {d.phase})"]
        hs.run(30.0, until=lambda h: h.core.director.phase == "RACING")
        if d.phase != "RACING":
            return notes + [f"second race did not start (phase {d.phase})"]
        hs.run(3.0)
        if not tap("hover", "hub"):
            return notes + ["no STOP RACE / HOVER on the rail"]
        if d.phase not in ("RESULT", "IDLE"):
            return notes + [f"STOP RACE left the director in {d.phase}"]
        tap("land", "hub")
        hs.run(25.0, until=lambda h: not h.world.motors)
        if w.motors:
            return notes + ["could not land after STOP RACE"]
        if d.phase == "RESULT":
            before = w.objects
            if not tap("simcourse:nextload", "hub"):
                return notes + ["no NEXT COURSE on the DNF card"]
            if w.objects is before:
                notes.append("NEXT COURSE did not load another course")
        if d.phase == "RESULT":
            tap("race:dismiss", "hub")
        if d.phase != "IDLE":
            return notes + [f"director in {d.phase} at the end"]
        notes.append("race 2 started + stopped ok")
        return notes


def run_seed(seed, steps, course="oval", start="GATE-RUN", verbose=False, closing=True):
    """One monkey run. Returns a dict of results (crash = the traceback of the first exception, then the run stops)."""
    rng = np.random.default_rng(seed)
    out = {"seed": seed, "course": course, "start": start, "steps": 0, "crash": None, "problems": [], "stats": {}, "frame_times": [], "flow": None,
           "sim_s": 0.0, "wall_s": 0.0}
    t0 = time.perf_counter()
    with HeadlessStation(seed, course=course, start=start) as hs:
        mk = Monkey(hs, rng, verbose=verbose)
        try:
            for i in range(steps):
                mk.step(i)
                out["steps"] = i + 1
            if closing:
                out["flow"] = mk.closing_flow()
        except Exception:
            out["crash"] = (traceback.format_exc(), list(mk.history))
        out["problems"] = mk.problems
        out["stats"] = {k: list(v) for k, v in mk.stats.items()}
        out["frame_times"] = mk.frame_times
        out["sim_s"] = hs.world.t
    out["wall_s"] = time.perf_counter() - t0
    return out


def screens(out_dir, prefix="", seed=1):
    """Screenshots of the station in its main states (both windows, headless) -> out_dir/<prefix><name>.png."""
    import cv2
    os.makedirs(out_dir, exist_ok=True)
    saved = []

    def shot(hs, name, window="hub"):
        w = dict(hs.windows()).get(window)
        if w is None or w.canvas is None:
            return
        p = os.path.join(out_dir, f"{prefix}{name}.png")
        cv2.imwrite(p, w.canvas)
        saved.append(p)

    def tap(hs, cmd, window=None, wait=0.3):
        f = hs.find(cmd, window)
        if f is not None:
            hs.tap(*f)
            hs.run(wait)
        return f is not None
    with HeadlessStation(seed, course="oval", start="GATE-RUN") as hs:
        hs.run(1.0)
        shot(hs, "hub_landed_welcome")
        shot(hs, "station_landed", "station")
        tap(hs, "race:go", "hub")
        hs.run(1.2)
        shot(hs, "hub_countdown")
        hs.run(16.0)
        shot(hs, "hub_racing")
        shot(hs, "station_racing", "station")
        hs.sess.hub["edges"] = True
        hs.run(0.2)
        shot(hs, "hub_edges")
        hs.sess.hub["edges"], hs.sess.hub["details"] = False, True
        hs.run(0.2)
        shot(hs, "hub_details")
        hs.sess.hub["details"], hs.sess.hub["map"], hs.sess.hub["actions"] = False, False, False
        hs.run(0.2)
        shot(hs, "hub_panels_hidden")
        hs.sess.hub["map"] = hs.sess.hub["actions"] = True
        hs.run(240.0, until=lambda h: h.core.director.phase == "RESULT" and not h.world.motors, render_every=60)
        hs.run(0.5)
        shot(hs, "hub_result")
        shot(hs, "station_result", "station")
        tap(hs, "race:dismiss")
        tap(hs, "brain:MANUAL", "hub")
        tap(hs, "takeoff", "hub", wait=4.0)
        hs.core.handle("ar", time.time())
        hs.run(3.0, sticks={"roll": 0.0, "pitch": 0.25, "throttle": 0.0, "yaw": 0.0})
        hs.run(0.5)
        shot(hs, "hub_manual_virtual_gates")
        shot(hs, "station_manual_virtual_gates", "station")
        hs.sess.controls_open = True
        hs.run(0.2)
        shot(hs, "controls_window", "controls")
        hs.sess.controls_open = False
        hs.sess.__dict__["course_page"] = True                 # course picker (once the station has one)
        hs.run(0.2)
        shot(hs, "hub_course_picker")
        hs.sess.__dict__["course_page"] = False
        if hasattr(hs.sess, "_save_view"):                     # (newer station only)
            hs.sess._ui_event(hs.core, "ui:hudstyle", time.time())
            hs.run(0.2)
            shot(hs, "hub_classic")
    return saved


MIX_STARTS = ["GATE-RUN", "MANUAL", "FOLLOW-ME", "GATE-RUN", "LOCK-ON", "SHOW", "MANUAL", "COURSE"]


def _run_job(job):
    seed, steps, course, start, verbose, closing = job
    if course == "mix":                     # every seed a different menu entry: course + starting mode
        from tello_core import courselib
        start = MIX_STARTS[seed % len(MIX_STARTS)]
        course = "playground" if start in ("FOLLOW-ME", "LOCK-ON", "MANUAL") and seed % 2 else \
            courselib.NAMES[seed % len(courselib.NAMES)]
    return run_seed(seed, steps, course, start, verbose=verbose, closing=closing)


def _seeds(s):
    out = []
    for part in str(s).split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def summarize(results, show=8):
    lines = []
    crashes = [r for r in results if r["crash"]]
    steps = sum(r["steps"] for r in results)
    ft = np.array([x for r in results for x in r["frame_times"] if x]) * 1000
    lines.append(f"seeds {len(results)}   steps {steps}   sim {sum(r['sim_s'] for r in results) / 60:.1f} min   "
                 f"wall {sum(r['wall_s'] for r in results):.0f} s")
    if len(ft):
        lines.append(f"frame time (both windows) ms: p50 {np.percentile(ft, 50):.1f}  p95 {np.percentile(ft, 95):.1f}  "
                     f"max {ft.max():.1f}")
    lines.append(f"CRASHES {len(crashes)}")
    sigs = collections.Counter()
    for r in crashes:
        tb = r["crash"][0].strip().splitlines()
        sig = tb[-1] + "  @ " + next((x.strip() for x in reversed(tb) if x.strip().startswith("File")), "?")
        sigs[sig] += 1
    for sig, n in sigs.most_common():
        lines.append(f"  {n}x {sig}")
    for r in crashes[:2]:
        lines.append(f"  --- seed {r['seed']} after step {r['steps']}: last actions "
                     + ", ".join(a for _, a in r["crash"][1][-6:]))
        lines.append("  " + "\n  ".join(r["crash"][0].strip().splitlines()[-8:]))
    probs = collections.Counter((k, d.split(" at t=")[0].split(" for ")[0]) for r in results for k, d, _ in r["problems"])
    lines.append(f"PROBLEMS {sum(probs.values())}")
    for (k, d), n in probs.most_common(show * 2):
        lines.append(f"  {n}x {k}: {d}")
    flows = [(r["seed"], r["flow"]) for r in results if r["flow"] is not None]
    bad = [(s, f) for s, f in flows if any(not x.startswith("race ") for x in f)]
    lines.append(f"CLOSING FLOW ok {len(flows) - len(bad)}/{len(flows)}")
    for s, f in flows:
        lines.append(f"  seed {s}: " + "; ".join(f))
    tot = collections.defaultdict(lambda: [0, 0, 0, 0])
    for r in results:
        for k, v in r["stats"].items():
            for j in range(4):
                tot[k][j] += v[j]
    dead = sorted(k for k, v in tot.items() if v[0] >= 3 and v[1] == 0)
    silent = sorted(((k, v) for k, v in tot.items() if v[3] and v[1]), key=lambda kv: -kv[1][3] / kv[1][0])
    lines.append(f"DEAD (never a visible change, >= 3 uses) {len(dead)}: " + ", ".join(
        f"{k}[{tot[k][0]}{' log' if tot[k][2] else ''}]" for k in dead))
    lines.append(f"SILENT sometimes (no visible change, no log) {len(silent)}: " + ", ".join(
        f"{k} {v[3]}/{v[0]}" for k, v in silent[:40]))
    lines.append(f"distinct events/keys used: {len(tot)}")
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seeds", default="1-4")
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--course", default="oval")
    p.add_argument("--start", default="GATE-RUN")
    p.add_argument("--no-closing", action="store_true")
    p.add_argument("--jobs", type=int, default=1, help="seeds in parallel (shared PC: 4 at most)")
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--screens", default=None, metavar="DIR", help="save screenshots of the main states and stop")
    p.add_argument("--prefix", default="", help="screenshot file name prefix (e.g. before_ / after_)")
    a = p.parse_args(argv)
    if a.screens:
        for f in screens(a.screens, a.prefix):
            print(f)
        return 0
    results = []
    jobs = [(s, a.steps, a.course, a.start, a.verbose, not a.no_closing) for s in _seeds(a.seeds)]

    def report(r):
        ft = [x for x in r["frame_times"] if x]
        print(f"seed {r['seed']} ({r['start']}, {r['course']}): {r['steps']} steps, sim {r['sim_s']:.0f} s, wall {r['wall_s']:.0f} s, "
              f"{'CRASH' if r['crash'] else 'ok'}, problems {len(r['problems'])}, "
              f"frame p95 {np.percentile(ft, 95) * 1000 if ft else 0:.0f} ms, flow {r['flow']}", flush=True)
        results.append(r)
    if a.jobs > 1 and len(jobs) > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(min(a.jobs, len(jobs))) as pool:
            for r in pool.imap_unordered(_run_job, jobs):
                report(r)
        results.sort(key=lambda r: r["seed"])
    else:
        for j in jobs:
            report(_run_job(j))
    print()
    print(summarize(results))
    return 1 if any(r["crash"] for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())
