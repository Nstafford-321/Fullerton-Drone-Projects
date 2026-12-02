"""After every landing, by itself: LEARN from the flight, KEEP the distilled result (capped - newer replaces older),
TRIM the raw files once they're used, and show a WHAT I LEARNED card. Nothing to press.

Kept forever: DATA/Learning/learned.json (stick lag, gate size), Race Results, 3D Maps venue_*.npz + room models.
Capped:       lessons.jsonl (newest LESSONS_MAX), Gate Pictures (newest GATE_PICS_MAX - the retraining set),
              per-flight 3D clouds (newest CLOUDS_MAX), flight sessions (newest FLIGHTS_MAX).
Trimmed:      flight sessions older than KEEP_DAYS (their lessons / lag / results were learned at landing),
              sessions where nothing flew, a room scan's photos once its 3D model + panoramas are built (or after
              KEEP_DAYS if it never built), App Logs older than KEEP_DAYS.
It learns settings, rules, maps and training data from each flight - it does not rewrite its own program code.
"""
import glob
import json
import os
import re
import shutil
import time

from . import config, paths

_SESSION = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}-\d{2}-\d{2}")


def _size(p):
    if os.path.isfile(p):
        return os.path.getsize(p)
    return sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(p) for f in fs)


def _inside_data(p):
    root = os.path.abspath(paths.data())
    return os.path.abspath(p).startswith(root + os.sep)


def _writable_retry(func, path, exc):
    """rmtree helper: a read-only file (10-26: 'Access is denied' on old flight_log_people folders) - clear the flag,
    try once more."""
    import stat
    try:
        os.chmod(path, stat.S_IWRITE | stat.S_IREAD)
        func(path)
    except OSError:
        raise exc


def _remove(p, why, freed, log):
    """Delete one file / folder - only ever inside DATA. Failures are counted (freed[2]), not logged one by one."""
    if not _inside_data(p) or not os.path.exists(p):
        return
    try:
        n = _size(p)
        if os.path.isdir(p):
            shutil.rmtree(p, onexc=_writable_retry)
        else:
            try:
                os.remove(p)
            except PermissionError as e:
                _writable_retry(os.remove, p, e)
        freed[0] += n
        freed[1] += 1
    except OSError as e:
        if len(freed) < 3:
            freed.append(0)
        freed[2] += 1
        if freed[2] == 1:
            log(f"[trim] couldn't remove {p}: {e} (more like this are only counted)")


def _age_days(p, now):
    m = _SESSION.match(os.path.basename(p))
    if m:
        try:
            return (now - time.mktime(time.strptime(m.group(0), "%Y-%m-%d %H-%M-%S"))) / 86400.0
        except ValueError:
            pass
    return (now - os.path.getmtime(p)) / 86400.0


def _flew(session):
    ev = os.path.join(session, "flight_log_events.txt")
    try:
        with open(ev, encoding="utf-8", errors="replace") as f:
            return "Takeoff complete" in f.read()
    except OSError:
        return False


def trim(current=None, now=None, log=print):
    """Apply the rules above. current = this session's folder (never touched). Returns (bytes freed, items)."""
    now = now or time.time()
    keep_days = config.KEEP_DAYS
    freed = [0, 0]
    cur = os.path.abspath(current) if current else None
    # flight sessions: too old, nothing flown (after an hour), and the overall cap
    sess = sorted(d for d in glob.glob(os.path.join(paths.flights(), "*")) if os.path.isdir(d)
                  and _SESSION.match(os.path.basename(d)) and os.path.abspath(d) != cur)
    for d in sess:
        age = _age_days(d, now)
        if age > keep_days or (age > 1 / 24 and not _flew(d)):
            _remove(d, "old / empty session", freed, log)
    sess = [d for d in sess if os.path.exists(d)]
    for d in sess[:max(0, len(sess) - config.FLIGHTS_MAX)]:
        _remove(d, "over the session cap", freed, log)
    _remove(os.path.join(paths.flights(), "_empty sessions"), "empty sessions", freed, log)
    # room scans: photos go once the model is built (or after keep_days without one)
    for s in glob.glob(os.path.join(paths.scans(), "*")):
        img = os.path.join(s, "images")
        if os.path.isdir(img) and (os.path.exists(os.path.join(s, "model_3d.ply")) and
                                   glob.glob(os.path.join(s, "panorama *.jpg")) or _age_days(s, now) > keep_days):
            _remove(img, "scan photos used", freed, log)
    # per-flight clouds: newest CLOUDS_MAX (the venue maps + room models stay)
    clouds = sorted(glob.glob(os.path.join(paths.maps(), "cloud_*.ply")), key=os.path.getmtime)
    for p in clouds[:max(0, len(clouds) - config.CLOUDS_MAX)]:
        _remove(p, "old cloud", freed, log)
    # gate pictures: the newest GATE_PICS_MAX (the retraining set)
    pics = sorted(glob.glob(os.path.join(paths.learning(), "Gate Pictures", "**", "*.*"), recursive=True),
                  key=os.path.getmtime)
    for p in pics[:max(0, len(pics) - config.GATE_PICS_MAX)]:
        _remove(p, "gate picture over the cap", freed, log)
    for d in glob.glob(os.path.join(paths.learning(), "Gate Pictures", "*")):
        if os.path.isdir(d) and not os.listdir(d):
            _remove(d, "empty", freed, log)
    # lessons: newest LESSONS_MAX lines
    lp = os.path.join(paths.learning(), "lessons.jsonl")
    try:
        with open(lp, encoding="utf-8") as f:
            lines = f.readlines()
        if len(lines) > config.LESSONS_MAX:
            with open(lp, "w", encoding="utf-8") as f:
                f.writelines(lines[-config.LESSONS_MAX:])
            freed[1] += len(lines) - config.LESSONS_MAX
    except OSError:
        pass
    for p in glob.glob(os.path.join(paths.app_logs(), "*")):
        if os.path.isfile(p) and _age_days(p, now) > keep_days:
            _remove(p, "old app log", freed, log)
    if freed[1]:
        log(f"[trim] {freed[1]} old / used item(s) removed, {freed[0] / 1e6:.0f} MB freed (rules: DATA/README.txt)")
    if len(freed) > 2 and freed[2] > 1:
        log(f"[trim] {freed[2]} item(s) couldn't be removed (in use / protected) - tried again next start")
    return freed[0], freed[1]


def card(kind, since, sim, extra=None, freed=0):
    """The WHAT I LEARNED lines for this flight. kind: race / map / tag / ram / show / fly; since: take-off time."""
    try:
        with open(os.path.join(paths.learning(), "learned.json"), encoding="utf-8") as f:
            L = json.load(f)
    except (OSError, ValueError):
        L = {}
    lines = []
    lag = L.get("sim" if sim else "real", {})
    if lag.get("lag_s"):
        lines.append(f"stick delay {lag['lag_s']:.2f} s (learned over {lag.get('flights', 1)} flights)")
    g = L.get("gate_size", {}).get("flights") or []
    if kind == "race" and g:
        lines.append(f"gates measured ~{g[-1]:.0f} cm by flying")
    n = 0
    stamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(since))
    try:
        with open(os.path.join(paths.learning(), "lessons.jsonl"), encoding="utf-8") as f:
            for ln in f:
                try:
                    race = json.loads(ln).get("race") or ""
                except ValueError:
                    continue
                n += race >= stamp                      # lessons carry their race's start "YYYY-MM-DD HH:MM:SS"
    except OSError:
        pass
    if n:
        lines.append(f"{n} mistake(s) logged -> rules for the next race")
    lines += list(extra or [])
    if freed:
        lines.append(f"used raw files trimmed: {freed / 1e6:.0f} MB freed")
    lines.append("(it learns settings, maps and training data - not its own code)")
    return lines
