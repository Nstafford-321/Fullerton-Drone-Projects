"""Learning the drone itself, flight by flight (TRAINING_PLAN phase 1).

The 10-22 real race was lost to the Tello's stick lag (it tilts ~0.4-0.5 s after a command over a busy Wi-Fi) that
the racer didn't know about. LagEstimator times every clear stick step against the attitude response, flight after
flight, and logs/learned.json keeps the result per drone kind; the racer leads by it (config.REAL_RC_LAG_S).

  est = LagEstimator(); est.update(t, rc_sent, pitch, roll, flying, busy)   every tick
  est.estimate -> seconds or None;  save_learned(...) / apply_learned(...)
  python -m tello_core.learning logs/horus_skyworks_*.csv                     offline, from flight logs
"""
import csv
import json
import math
import os
import statistics
import sys
import time

from . import config

def learned_path():
    """DATA/Learning/learned.json - stick lag, gate size, learned racer settings."""
    from . import paths
    return os.path.join(paths.learning(), "learned.json")


class LagEstimator:
    """Stick step (fb or lr changes by >= LAG_LEARN_STEP_RC in one tick) -> time until the matching attitude (pitch
    for fb: forward = nose down = negative; roll for lr: right = positive) has moved LAG_LEARN_DEG from where it was.
    Ambiguous cases (an opposite step before the response, no response within 1.5 s, on the ground, a command
    running) are thrown away. The estimate is the median of the samples."""

    AXES = (("fb", 1, "pitch", -1), ("lr", 0, "roll", 1))      # (name, rc index, attitude, response sign)

    def __init__(self):
        self.samples = []
        self._pending = {}
        self._rc_prev = None
        self._t_prev = None

    def update(self, t, rc, pitch, roll, flying=True, busy=False):
        att = {"pitch": float(pitch or 0.0), "roll": float(roll or 0.0)}
        if not flying or busy:
            self._pending.clear()
            self._rc_prev, self._t_prev = None, t
            return
        rc = tuple(float(v) for v in rc[:4])
        for name, i, a, sgn in self.AXES:
            ev = self._pending.get(name)
            if ev is not None:
                if sgn * ev["dir"] * (att[a] - ev["ref"]) >= config.LAG_LEARN_DEG:
                    lag = t - ev["t0"]
                    if config.LAG_LEARN_MIN_S <= lag <= config.LAG_LEARN_MAX_S:
                        self.samples.append(lag)
                        del self.samples[:-config.LAG_LEARN_KEEP]
                    self._pending.pop(name)
                elif t - ev["t0"] > config.LAG_LEARN_MAX_S:
                    self._pending.pop(name)
            if self._rc_prev is not None:
                d = rc[i] - self._rc_prev[i]
                if abs(d) >= config.LAG_LEARN_STEP_RC:
                    old = self._pending.get(name)
                    if old is not None and (d > 0) != (old["dir"] > 0):
                        self._pending.pop(name)               # reversed before it answered: can't tell which
                    elif old is None:
                        # sent at the previous tick: that's when the drone got it
                        self._pending[name] = {"t0": self._t_prev, "dir": 1 if d > 0 else -1, "ref": att[a]}
        self._rc_prev, self._t_prev = rc, t

    @property
    def estimate(self):
        if len(self.samples) < config.LAG_LEARN_MIN_N:
            return None
        return statistics.median(self.samples)


def load_learned(path=None):
    try:
        with open(path or learned_path(), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def save_learned(kind, est, log=print, path=None):
    """Blend this flight's lag into logs/learned.json (older flights weigh by their sample count, capped, so the
    value follows a changed venue / Wi-Fi within a few flights)."""
    lag = est.estimate
    if lag is None:
        return None
    path = path or learned_path()
    data = load_learned(path)
    old = data.get(kind, {})
    n_old = min(int(old.get("n", 0)), config.LAG_LEARN_MEMORY_N)
    n_new = len(est.samples)
    blended = (old.get("lag_s", lag) * n_old + lag * n_new) / max(n_old + n_new, 1)
    data[kind] = {"lag_s": round(blended, 3), "n": n_old + n_new, "flights": int(old.get("flights", 0)) + 1,
                  "last_flight_lag_s": round(lag, 3), "updated": time.strftime("%Y-%m-%dT%H:%M")}
    try:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1)
        os.replace(tmp, path)
    except OSError as e:
        log(f"[learn] could not save {path}: {e}")
        return None
    log(f"[learn] stick lag this flight {lag:.2f} s ({n_new} samples) -> learned {blended:.2f} s")
    return blended


def racer_lead(measured_s):
    """Measured stick->tilt time -> the racer's lead: minus the tilt onset the simulator's model already has,
    bounded."""
    return min(config.LAG_LEARN_LEAD_MAX_S, max(0.0, measured_s - config.LAG_LEARN_ONSET_S))


def apply_learned(log=print, path=None):
    """At start-up (real Tello): fly with the learned lag instead of the default guess."""
    d = load_learned(path).get("real")
    if not config.LAG_LEARN or not d or int(d.get("n", 0)) < config.LAG_LEARN_MIN_N:
        return None
    config.REAL_RC_LAG_S = racer_lead(float(d["lag_s"]))
    log(f"[learn] real Tello stick lag {d['lag_s']:.2f} s (learned over {d.get('flights', 1)} flights) -> racer leads "
        f"{config.REAL_RC_LAG_S:.2f} s")
    return config.REAL_RC_LAG_S


# ---------------------------------------------------------------- gate SIZE from motion (unknown gates)
class GateSizeEstimator:
    """How big are these gates really? Flying straight at a gate, its vision distance (PnP, which assumes
    GATE_OPENING_CM) must shrink exactly as fast as the drone really moves (odometry). If it shrinks only 0.9x as
    fast, the real opening is 1/0.9 x the assumed one. Each straight run of >= SIZE_LEARN_RUN_CM toward the same gate
    gives a sample; the estimate is their median. (Real logs 10-22: the noodle gates' runs came out ~1.0 at 55 cm.)"""

    def __init__(self):
        self.samples = []
        self._seg = None

    def update(self, t, target_id, pnp_dist, bearing, x, y, heading, assumed_cm):
        if target_id is None or pnp_dist is None or abs(bearing) > config.SIZE_LEARN_MAX_BRG:
            self._seg = None
            return
        s = self._seg
        if s is None or s["id"] != target_id or t - s["t"] > 4.0 or s["assumed"] != assumed_cm:
            a = math.radians(heading + bearing)                     # direction to the gate at the start
            self._seg = {"id": target_id, "t": t, "d": pnp_dist, "x": x, "y": y,
                         "dir": (math.cos(a), math.sin(a)), "assumed": assumed_cm}
            return
        dx, dy = x - s["x"], y - s["y"]
        along = dx * s["dir"][0] + dy * s["dir"][1]
        side = abs(-dx * s["dir"][1] + dy * s["dir"][0])
        if along >= config.SIZE_LEARN_RUN_CM:
            if side < 0.3 * along:
                ratio = (s["d"] - pnp_dist) / along
                if 0.5 < ratio < 2.0:
                    self.samples.append(assumed_cm / ratio)
                    del self.samples[:-200]
            self._seg = None

    @property
    def estimate(self):
        if len(self.samples) < config.SIZE_LEARN_MIN_N:
            return None
        return statistics.median(self.samples)

    def live_size(self, assumed_cm):
        """Mid-flight: a size CLEARLY different from the assumed one (> SIZE_LIVE_DIFF) that SIZE_LIVE_MIN_N
        consistent runs agree on (middle half within SIZE_LIVE_SPREAD) - else None. One timed run on a professor's
        course can't wait for the next flight when the gates are, say, 1 m instead of 55 cm."""
        s = sorted(self.samples[-12:])
        if len(s) < config.SIZE_LIVE_MIN_N:
            return None
        med = statistics.median(s)
        q1, q3 = s[len(s) // 4], s[(3 * len(s)) // 4]
        if (q3 - q1) > config.SIZE_LIVE_SPREAD * med or abs(med - assumed_cm) < config.SIZE_LIVE_DIFF * assumed_cm:
            return None
        return min(300.0, max(30.0, med))


def set_gate_size(size, log=print, why=""):
    """Fly with this gate opening from now on (the outer frame scaled with it)."""
    k = size / config.GATE_OPENING_CM
    config.GATE_OPENING_CM = round(size, 1)
    if config.GATE_OUTER_CM:
        config.GATE_OUTER_CM = round(config.GATE_OUTER_CM * k, 1)
    log(f"[learn] gates are ~{size:.0f} cm, not {size / k:.0f} - flying with that size now{why}")


def save_gate_size(est, log=print, path=None):
    """This flight's gate-size estimate -> learned.json 'gate_size' (history of the last flights)."""
    size = est.estimate
    if size is None:
        return None
    path = path or learned_path()
    data = load_learned(path)
    g = data.get("gate_size", {"flights": []})
    g["flights"] = (g.get("flights", []) + [round(size, 1)])[-5:]
    s = sorted(est.samples)
    g["last_n"] = len(s)                                   # how sure this flight was: runs + middle-half spread
    g["last_spread"] = round((s[(3 * len(s)) // 4] - s[len(s) // 4]) / max(size, 1.0), 3)
    data["gate_size"] = g
    try:
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1)
        os.replace(tmp, path)
    except OSError:
        return None
    log(f"[learn] gate opening this flight looks like {size:.0f} cm ({len(est.samples)} straight runs; "
        f"assumed {config.GATE_OPENING_CM:.0f})")
    return size


def apply_gate_size(log=print, path=None):
    """Start-up (real Tello): the last two flights agree on a gate size different from the assumed one -> use it
    (opening + outer frame scaled together)."""
    g = load_learned(path).get("gate_size", {})
    fl = g.get("flights", [])
    if not config.SIZE_LEARN or not fl:
        return None
    if len(fl) >= 2 and abs(fl[-1] - fl[-2]) <= 0.1 * (fl[-1] + fl[-2]) / 2:
        size = (fl[-1] + fl[-2]) / 2                  # two flights agree
    elif g.get("last_n", 0) >= config.SIZE_ONE_FLIGHT_N and g.get("last_spread", 1.0) <= config.SIZE_LIVE_SPREAD:
        size = fl[-1]                                 # ONE confident flight (a practice run before the timed one)
    else:
        return None
    if abs(size - config.GATE_OPENING_CM) < 0.08 * config.GATE_OPENING_CM:
        return None                                   # the assumed size is already right
    size = min(300.0, max(30.0, size))
    set_gate_size(size, log, " (the last flights measured it)")
    return size


# ---------------------------------------------------------------- phase 2: lessons -> targeted settings (real Tello)
# Each rule answers one kind of mistake the logs can tell apart, by a bounded step; clean races relax them again.
#   key: (step, limit)
ADJUSTABLE = {
    "REAL_STALL_GRACE_S": (0.15, 1.2),      # 'stalled' while it hadn't moved yet = called too early (10-22 race)
    "REAL_BLOCKED_CMD_RC": (10, 70),        # 'commanded motion but not moving' on slow approaches = guard too eager
    "REAL_COMMIT_EXTRA_S": (0.4, 2.0),      # commits timing out short of the gate = the real drone is slower
}
_DEFAULTS = {k: getattr(config, k) for k in ADJUSTABLE}
def lessons_path():
    """DATA/Learning/lessons.jsonl - every mistake with its situation."""
    from . import paths
    return os.path.join(paths.learning(), "lessons.jsonl")


def learn_from_race(lessons, result, log=print, path=None):
    """Real-Tello race finished: turn its lessons into the next race's settings (logs/learned.json 'racer_real').
    Returns {key: new value} for what changed."""
    kinds = {}
    for les in lessons:
        kinds.setdefault(les.get("kind"), []).append(les)
    want = {}
    if len([s for s in kinds.get("stall", []) if (s.get("travel") or 0) < 15]) >= 2:
        want["REAL_STALL_GRACE_S"] = 1
    if len(kinds.get("blocked", [])) >= 2:
        want["REAL_BLOCKED_CMD_RC"] = 1
    if len(kinds.get("timeout", [])) >= 2:
        want["REAL_COMMIT_EXTRA_S"] = 1
    clean = result.get("status") == "FINISHED" and not lessons and not result.get("crashed")
    path = path or learned_path()
    data = load_learned(path)
    cur = dict(data.get("racer_real", {}))
    changed = {}
    for k, (step, lim) in ADJUSTABLE.items():
        base = _DEFAULTS[k]
        v = cur.get(k, base)
        if k in want:
            nv = min(lim, v + step) if lim >= base else max(lim, v - step)
        elif clean and v != base:
            nv = base + 0.7 * (v - base)                   # clean run: ease back toward the default
            if abs(nv - base) < 0.2 * abs(step):
                nv = base
        else:
            continue
        nv = round(nv, 3) if isinstance(step, float) else int(round(nv))
        if nv != v:
            cur[k] = nv
            changed[k] = nv
            setattr(config, k, nv)
    if changed:
        data["racer_real"] = cur
        try:
            tmp = f"{path}.{os.getpid()}.tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=1)
            os.replace(tmp, path)
        except OSError as e:
            log(f"[learn] could not save {path}: {e}")
        log("[learn] from this race's mistakes -> next race: " + ", ".join(f"{k} {v}" for k, v in changed.items()))
    return changed


def apply_racer_learned(log=print, path=None):
    cur = load_learned(path).get("racer_real", {})
    for k, v in cur.items():
        if k in ADJUSTABLE:
            setattr(config, k, v)
    if cur:
        log("[learn] racer settings learned from past races: " + ", ".join(f"{k} {v}" for k, v in cur.items()))
    return cur


def log_lessons(lessons, race, path=None):
    """Append this race's lessons to logs/lessons.jsonl (one line each, with the race they came from)."""
    if not lessons:
        return
    path = path or lessons_path()
    try:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            for les in lessons:
                f.write(json.dumps(dict(les, **race)) + "\n")
    except OSError:
        pass


def estimate_csv(path):
    """Run the estimator over a flight log CSV (columns t, flying, busy, pitch, roll, lr, fb)."""
    est = LagEstimator()
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            try:
                est.update(float(r["t"]), (float(r["lr"] or 0), float(r["fb"] or 0), 0, 0),
                           r["pitch"], r["roll"], r["flying"] in ("1", "True"), r.get("busy") not in ("", None, "0"))
            except (KeyError, ValueError):
                continue
    return est


if __name__ == "__main__":
    for p in sys.argv[1:]:
        e = estimate_csv(p)
        s = sorted(e.samples)
        print(f"{os.path.basename(p)}: {len(s)} samples, median "
              f"{(statistics.median(s) if s else float('nan')):.2f} s, "
              f"p25-p75 {s[len(s) // 4] if s else 0:.2f}-{s[3 * len(s) // 4] if s else 0:.2f} s")
