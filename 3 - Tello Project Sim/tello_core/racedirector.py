"""RACE DIRECTOR - the race heartbeat, one button: COUNTDOWN 3-2-1-GO -> TAKE OFF -> the autonomous racer flies the
laps -> LAND -> the time is SAVED to the leaderboard and the result card stays up.

Works on every course: the simulator's course (gates the drone has never seen), the virtual (AR) course drawn on the
live video, or real gates. Any pilot input (sticks, HOVER, LAND, KILL, RTH) takes over at once and the run is saved
as DNF. Results: DATA/Race Results/race_results.jsonl (one JSON line per run) + race_results.csv (the same as
spreadsheet rows) - leaderboard() ranks them per course.
"""

import json
import os
import time

from . import config, learning

def results_file():
    """DATA/Race Results/race_results.jsonl (+ race_results.csv beside it for Excel)."""
    from . import paths
    return os.path.join(paths.race_results(), "race_results.jsonl")


CSV_FIELDS = ["time", "course", "status", "total", "best_lap", "laps", "gates", "contacts", "gate_hits", "crashed",
              "sim", "speed_mode", "start_level", "speed_level", "recoveries", "lag_s", "commit_v", "line_cm",
              "gate_cm", "why"]


def _append_csv(res, jsonl_path):
    """The same result as one spreadsheet row (race_results.csv next to the .jsonl)."""
    import csv
    p = os.path.splitext(jsonl_path)[0] + ".csv"
    new = not os.path.exists(p)
    with open(p, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(CSV_FIELDS)
        w.writerow([" ".join(f"{x:.2f}" for x in res.get(k) or []) if k == "laps" else res.get(k, "")
                    for k in CSV_FIELDS])


def load_results(path=None):
    path = path or results_file()
    out = []
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        out.append(json.loads(line))
                    except ValueError:
                        pass
    except OSError:
        pass
    return out


def leaderboard(course, n=5, path=None, sim=None):
    """Best finished runs on `course` (fastest total first). sim: None = both, True / False = only that kind."""
    rs = [r for r in load_results(path) if r.get("course") == course and r.get("status") == "FINISHED"
          and (sim is None or bool(r.get("sim")) == sim)]
    rs.sort(key=lambda r: r.get("total", 1e9))
    return rs[:n]


class RaceDirector:
    PHASES = ("IDLE", "COUNTDOWN", "TAKEOFF", "RACING", "LANDING", "RESULT")

    def __init__(self, core, log=print, path=None):
        self.core = core
        self.log = log
        self.path = path or results_file()
        # lessons / learned settings live next to the results (a test's own folder stays its own)
        self.lessons_path = os.path.join(os.path.dirname(path), "lessons.jsonl") if path else None
        self.learned_path = os.path.join(os.path.dirname(path), "learned.json") if path else None
        self.phase = "IDLE"
        self.result = None           # last run's result (shown on the result card)
        self.board = []
        self.t0 = 0.0
        self.virtual = False

    # ------------------------------------------------ control
    @property
    def active(self):
        return self.phase in ("COUNTDOWN", "TAKEOFF", "RACING", "LANDING")

    def start(self, t, virtual=False):
        """3-2-1-GO. virtual: race the virtual course (built around the drone after take-off)."""
        if self.active:
            return
        self.virtual = virtual
        self.phase, self.t0, self.air_t = "COUNTDOWN", t, None
        self.result = None
        self.race_t0 = None
        self.log(f"[race] COUNTDOWN - {'virtual course ' + self.core.ar.layout if virtual else self.course_name()}")

    def cancel(self, why="cancelled", crashed=False):
        """crashed: the run ends in a crash (KILL in the air - saved before the drone even reaches the floor)."""
        if not self.active:
            return
        if self.phase == "LANDING":                    # already finished + saved: just show the result
            self.phase = "RESULT"
            return
        if self.phase == "RACING":
            self._crash_now = crashed
            self._finish("DNF", why)
            self._crash_now = False
        else:
            self.log(f"[race] {why} - race cancelled")
            self.phase = "IDLE"

    def dismiss(self):
        if self.phase == "RESULT":
            self.phase = "IDLE"

    # ------------------------------------------------ helpers
    def course_name(self):
        ar = self.core.ar
        if self.virtual or (ar.active and ar.gates):
            return f"virtual: {ar.layout}"
        w = getattr(self.core.drone, "world", None)
        if w is not None:
            return f"sim: {getattr(w, 'course_name', None) or config.SIM_SCENE}"
        return "real gates"

    def _gate_brain(self):
        from .controllers import GateBrain
        return self.core._brain_of(GateBrain)

    # ------------------------------------------------ per tick
    def update(self, t, st, ctx):
        """Called every FlightCore tick. Returns an overlay dict for the HUD (or None)."""
        if self.phase == "IDLE":
            self._adopt(t, st)
            if self.phase == "IDLE":
                return None
        core = self.core
        if self.phase == "COUNTDOWN" and core._override:
            self.cancel("pilot took over")
            return None
        if self.phase == "COUNTDOWN":
            left = config.RACE_COUNTDOWN_S - (t - self.t0)
            if left <= 0:
                self.go_t = t                          # AI-GP style: the CLOCK starts at GO (take-off is race time)
                if st.is_flying:
                    self._go(t, ctx)
                else:
                    core.handle("takeoff", t)
                    self.phase, self.t0, self.air_t = "TAKEOFF", t, None
            n = max(0, int(left) + 1) if left > 0 else 0
            return {"phase": self.phase, "count": n if left > 0 else "GO", "course": self.course_name()}
        if core._override:                                     # sticks moved: the pilot has it
            self.cancel("pilot took over")
            return self._overlay()
        if self.phase == "TAKEOFF":
            if st.is_flying and not st.busy and not getattr(core.odom, "calibrating", False):   # (after the cal)
                if self.air_t is None:
                    self.air_t = t
                elif t - self.air_t >= config.RACE_SETTLE_S:
                    self._go(t, ctx)
            elif t - self.t0 > 12.0:                           # take-off refused / failed
                self.log("[race] take-off didn't happen - race cancelled")
                self.phase = "IDLE"
            return {"phase": "TAKEOFF", "count": "GO", "course": self.course_name()}
        if self.phase == "RACING":
            name, gb = self._gate_brain()
            ar = core.ar
            done = gb is not None and gb.state == "DONE"
            if self.virtual and ar.active and ar.finished:
                done = True
            if core.active != name and not done:
                self.cancel("pilot took over")
                return self._overlay()
            if gb is not None and gb.state == "IDLE" and not done and t - self.race_t0 > 2.0:
                self.cancel("race stopped")
                return self._overlay()
            if done:
                self._finish("FINISHED", "")
                show = core.brains.get("SHOW")
                won = (self.result or {}).get("status") == "FINISHED"
                if config.RACE_VICTORY_SHOW and won and show is not None and st.is_flying:
                    # the VICTORY lap: 360, a flip (only with >= 50 % battery - the show checks), 360, then it lands
                    core._activate("SHOW")
                    if show.start(1, core._ctx or ctx):
                        self.log("[race] FINISHED - victory lap!")
                        self.phase = "LANDING"
                    else:
                        core.handle("land", t)
                        self.phase = "LANDING"
                elif config.RACE_AUTO_LAND and st.is_flying:
                    core.handle("land", t)
                    self.phase = "LANDING"
            return {"phase": "RACING", "course": self.course_name(), "t": t - self.race_t0}
        if self.phase == "LANDING":
            if not st.is_flying and not st.busy:
                self.phase = "RESULT"
                self.result_t = t
            return self._overlay()
        if self.phase == "RESULT":
            if t - getattr(self, "result_t", t) > config.RACE_RESULT_SHOW_S:
                self.phase = "IDLE"
            return self._overlay()
        return None

    def _adopt(self, t, st):
        """A race started some other way (THUMB UP gesture, PS4 Cross, an old script): take it over, so it still
        LANDS at the end and the time goes on the leaderboard."""
        if not st.is_flying:
            return
        name, gb = self._gate_brain()
        if gb is None or self.core.active != name or gb.t_start is None:
            return
        if gb.state in ("SEARCH", "APPROACH", "COMMIT", "STACK", "RECOVER") and gb.t_start != getattr(self, "_last_t0", None):
            self._last_t0 = gb.t_start
            self.virtual = bool(self.core.ar.active)
            self.result, self.phase, self.race_t0 = None, "RACING", gb.t_start
            self._mark = self._hits_now()
            self.log(f"[race] race on ({self.course_name()}) - it will land and save the time at the end")

    def _go(self, t, ctx):
        """GO: hand the drone to the autonomous racer."""
        core = self.core
        self.air_t = None
        name, gb = self._gate_brain()
        if gb is None:
            self.log("[race] no racer in this app")
            self.phase = "IDLE"
            return
        if self.virtual:
            core.handle("ar:here" if core.ar.active else "ar", t)       # course built around the drone, here
        core._activate(name)
        gb.reset()
        gb.speed = config.GATE_SPEED_LEVEL                 # every race starts at the base level (the adaptive speed
                                                           # had climbed to 5 in the last race and started the next there)
        if config.RACE_LEARN_SPEED and getattr(self, "learn", True):
            gb.speed = self._learned_level(gb.speed)       # ...or where this course's results say it can go
        self.start_level = gb.speed
        gb.start(core._ctx or ctx)
        self._last_t0 = gb.t_start                         # (not "adopted" again)
        self.phase, self.race_t0 = "RACING", t
        self.start_wall = time.time()
        self._mark = self._hits_now()
        self.log(f"[race] GO! ({self.course_name()})")

    def _learned_level(self, base):
        """LEARNING FROM THE LOGS: this course's last run decides where the next one starts - clean finish -> one
        speed level faster (up to RACE_LEARN_MAX_LEVEL), a crash / contact / DNF -> one level back (never below base)."""
        sim = bool(getattr(self.core.drone, "is_sim", False))
        runs = [r for r in load_results(self.path) if r.get("course") == self.course_name()
                and bool(r.get("sim")) == sim and r.get("start_level")]
        if not runs:
            return base
        last = runs[-1]
        lvl = int(last["start_level"])
        clean = last.get("status") == "FINISHED" and not last.get("contacts") and not last.get("crashed")
        new = min(lvl + 1, config.RACE_LEARN_MAX_LEVEL) if clean else lvl - 1
        new = max(base, new)
        self.log(f"[race] learning: last run on this course {'clean' if clean else last.get('status', '?').lower()}"
                 f" at speed {lvl} -> starting at speed {new}")
        return new

    def _hits_now(self):
        """(contacts so far, gate contacts so far, crashed / touched-down count) - simulator: every bump it records +
        the hard-fall flag; real Tello: touchdowns without a LAND (drone.touchdowns)."""
        d = self.core.drone
        w = getattr(d, "world", None)
        if w is not None:
            cs = list(getattr(w, "contacts", []) or [])
            return len(cs), sum(1 for c in cs if c.get("kind") == "gate"), int(bool(getattr(w, "crashed", False)))
        return 0, 0, int(getattr(d, "touchdowns", 0))

    def _hits(self):
        """Since GO: {'contacts', 'gate_hits', 'crashed'}."""
        m0 = getattr(self, "_mark", None) or (0, 0, 0)
        m1 = self._hits_now()
        return {"contacts": max(0, m1[0] - m0[0]), "gate_hits": max(0, m1[1] - m0[1]),
                "crashed": m1[2] > m0[2] or bool(getattr(self, "_crash_now", False))}

    def _finish(self, status, why):
        core = self.core
        _, gb = self._gate_brain()
        ar = core.ar
        virtual = self.virtual and ar.active
        laps = list(ar.laps) if virtual else list(getattr(gb, "lap_times", []) or [])
        t_now = core._ctx.t if core._ctx is not None else 0.0
        total = sum(laps) if (laps and (virtual or getattr(gb, "laps", 0))) else \
            (t_now - self.race_t0 if self.race_t0 is not None else None)
        go_t = getattr(self, "go_t", None)
        if config.RACE_CLOCK_FROM_GO and go_t is not None and total is not None and status == "FINISHED":
            total = t_now - go_t                           # AI-GP: GO -> finish, take-off included
        res = {
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "course": self.course_name(),
            "status": status,
            "why": why,
            "sim": bool(getattr(core.drone, "is_sim", False)),
            "laps": [round(x, 2) for x in laps],
            "total": round(total, 2) if total is not None else None,
            "best_lap": round(min(laps), 2) if laps else None,
            "gates": getattr(gb, "passes", 0) if gb is not None else 0,
            "misses": ar.misses if virtual else None,
            "recoveries": getattr(gb, "recoveries", 0) if gb is not None else 0,
            "speed_mode": core.speed_mode,
            "speed_level": getattr(gb, "speed", None),
            "start_level": getattr(self, "start_level", None),
        }
        res.update(self._hits())                           # contacts / gate hits / crashed - on the card + leaderboard
        continuous_stop = (status == "DNF" and gb is not None and not getattr(gb, "laps", 0)
                           and not getattr(gb, "max_gates", None) and not res["crashed"]
                           and (why or "").startswith("pilot pressed") and "KILL" not in why)
        if continuous_stop and laps:
            # CONTINUOUS race (lap after lap until stopped): stopping after full laps is the finish, not a DNF
            res["status"] = status = "FINISHED"
            res["total"] = round(sum(laps), 2)
            res["why"] = f"stopped after {len(laps)} lap{'s' if len(laps) != 1 else ''}"
        elif continuous_stop and getattr(gb, "passes", 0) > 0:
            # ...a POINT-TO-POINT unknown course (no lap ever closes): GO -> the last gate flown is the time
            last = getattr(core, "_split_last", None)
            go_t = getattr(self, "go_t", None)
            if last is not None and go_t is not None and last > go_t:
                res["status"] = status = "FINISHED"
                res["total"] = round(last - go_t, 2)
                res["why"] = f"stopped after {gb.passes} gate{'s' if gb.passes != 1 else ''} (time to the last one)"
        if res["crashed"] and status == "FINISHED":
            res["status"] = status = "CRASHED"
        # LEARNING FROM MISTAKES (TRAINING_PLAN phase 2): the racer's lessons + bumps + a crash -> lessons.jsonl;
        # on the real Tello recurring ones change the next race's settings (bounded, eased back after clean runs)
        lessons = list(getattr(gb, "lessons", []) or []) if gb is not None else []
        w = getattr(core.drone, "world", None)
        m0 = (getattr(self, "_mark", None) or (0, 0, 0))[0]
        for c in (list(getattr(w, "contacts", []) or [])[m0:] if w is not None else []):
            lessons.append({"t": None, "kind": "contact", "why": f"{c.get('object')} @ {c.get('speed', 0):.0f}cm/s",
                            "gate": None, "state": None})
        if res["crashed"]:
            lessons.append({"t": None, "kind": "crash", "why": why, "gate": getattr(gb, "passes", 0) + 1,
                            "state": getattr(gb, "state", None)})
        # THIS FLIGHT's verdict (practice runs, every run): stick lag measured, speed really reached through the
        # gates, line error at the commits
        est = getattr(getattr(core, "lag_est", None), "estimate", None)
        res["lag_s"] = round(est, 2) if est is not None else None
        cl = list(getattr(gb, "commit_log", []) or []) if gb is not None else []
        res["commit_v"] = round(sum(c["v_peak"] for c in cl) / len(cl)) if cl else None
        res["line_cm"] = max(max(abs(c["lat"]), abs(c["vert"])) for c in cl) if cl else None
        gs = getattr(getattr(core, "size_est", None), "estimate", None)
        res["gate_cm"] = round(gs) if gs is not None else None          # the gates' size as measured by flying
        kinds = {}
        for les in lessons:
            kinds[les["kind"]] = kinds.get(les["kind"], 0) + 1
        res["lessons"] = kinds
        learning.log_lessons(lessons, {"race": res["time"], "course": res["course"], "sim": res["sim"],
                                       "status": status}, path=getattr(self, "lessons_path", None))
        if not res["sim"] and config.LAG_LEARN:
            res["adjust"] = learning.learn_from_race(lessons, res, self.log, path=self.learned_path)
        if kinds:
            self.log("[race] lessons: " + ", ".join(f"{n} x {k}" for k, n in kinds.items()))
        self.result = res
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(res) + "\n")
            _append_csv(res, self.path)
        except OSError as e:
            self.log(f"[race] could not save the result: {e}")
        self.board = leaderboard(res["course"], 5, self.path, sim=res["sim"])
        rank = next((i + 1 for i, r in enumerate(self.board) if r is not res and r.get("time") == res["time"]
                     and r.get("total") == res["total"]), None)
        res["rank"] = rank
        hits = (f"  contacts {res['contacts']} (gates {res['gate_hits']})" if res["contacts"] else "") + \
            ("  CRASHED" if res["crashed"] else "")
        self.log(f"[race] {status}: {res['course']}  total {res['total']}s  laps {res['laps']}{hits}" +
                 (f"  - #{rank} on the leaderboard" if rank else "") + (f" ({why})" if why else ""))
        self.phase = "RESULT"
        self.result_t = t_now

    def _overlay(self):
        return {"phase": self.phase, "result": self.result, "board": self.board, "course": self.course_name()}
