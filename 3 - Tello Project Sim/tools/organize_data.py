"""Move the old flat logs/ folder into the plainly named DATA folder (tello_core/paths.py). MOVES only - nothing deleted.

  python tools/organize_data.py            do it
  python tools/organize_data.py --dry      show what would move

  logs/<app>_<YYYYMMDD_HHMMSS>.csv / _events.txt / _detections.csv / _people(.json) / _replay.txt / _raceN.png
  logs/reports/<app>_<stamp>_flightN.html          -> DATA/Flights/<YYYY-MM-DD HH-MM-SS> real|sim/  (flight_log.csv,
                                                      flight_log_events.txt, ..., race_diagnosis.txt, raceN_chart.png,
                                                      report_flightN.html); empty sessions -> DATA/Flights/_empty sessions
  logs/race_results.jsonl, sim_race_results.*      -> DATA/Race Results/  (+ race_results.csv rebuilt for Excel)
  logs/learned.json, lessons.jsonl, gate_dataset/  -> DATA/Learning/  (gate_dataset -> Gate Pictures)
  logs/clouds/                                     -> DATA/3D Maps/
  logs/scans/                                      -> DATA/Room Scans/
  logs/app_*.log, *.err, suite / train logs        -> DATA/App Logs/
  (logs/ keeps the station's own files: ui_prefs.json, spatial_map.sqlite, fast_mode_probe*.json)
"""
import json
import os
import re
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tello_core import paths  # noqa: E402

LOGS = "logs"
SESSION = re.compile(r"^(?P<app>.+?)_(?P<d>\d{8})_(?P<t>\d{6})(?P<suf>(\.csv|_events\.txt|_detections\.csv|"
                     r"_people\.json|_people|_replay\.txt|_race\d+\.png))$")
REPORT = re.compile(r"^(?P<app>.+?)_(?P<d>\d{8})_(?P<t>\d{6})_flight(?P<n>\d+)\.html$")
DRY = "--dry" in sys.argv
moved = []


def mv(src, dst):
    if os.path.abspath(src) == os.path.abspath(dst):
        return
    if os.path.exists(dst):                               # never overwrite: keep both
        root, ext = os.path.splitext(dst)
        k = 2
        while os.path.exists(f"{root} ({k}){ext}"):
            k += 1
        dst = f"{root} ({k}){ext}"
    moved.append((src, dst))
    if not DRY:
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.move(src, dst)


def session_kind(d, t, app):
    """'real' / 'sim' from the session's events file, '' if it can't tell."""
    ev = os.path.join(LOGS, f"{app}_{d}_{t}_events.txt")
    try:
        txt = open(ev, encoding="utf-8", errors="replace").read(20000)
    except OSError:
        return ""
    if "SIM drone connected" in txt or "SIM COURSE" in txt:
        return "sim"
    if "Connected. Battery" in txt or "Connecting to Tello" in txt:
        return "real"
    return ""


def session_dir(d, t, app):
    csv_p = os.path.join(LOGS, f"{app}_{d}_{t}.csv")
    stamp = f"{d[:4]}-{d[4:6]}-{d[6:]} {t[:2]}-{t[2:4]}-{t[4:]}"
    if not os.path.exists(csv_p) or os.path.getsize(csv_p) < 5000:        # nothing flown (an aborted start)
        return os.path.join(paths.flights(), "_empty sessions", stamp)
    kind = session_kind(d, t, app)
    return os.path.join(paths.flights(), f"{stamp} {kind}".strip())


def main():
    if not os.path.isdir(LOGS):
        print("no logs/ folder - nothing to organise")
        return
    sessions = {}
    for name in os.listdir(LOGS):
        m = SESSION.match(name)
        if m:
            key = (m["d"], m["t"], m["app"])
            sessions.setdefault(key, session_dir(*key))
            suf = m["suf"]
            if suf == "_replay.txt":
                new = "race_diagnosis.txt"
            elif suf.startswith("_race"):
                new = f"race{suf[5:-4]}_chart.png"
            else:
                new = "flight_log" + suf
            mv(os.path.join(LOGS, name), os.path.join(sessions[key], new))
    rep = os.path.join(LOGS, "reports")
    if os.path.isdir(rep):
        for name in os.listdir(rep):
            m = REPORT.match(name)
            if m:
                key = (m["d"], m["t"], m["app"])
                d = sessions.get(key) or session_dir(*key)
                mv(os.path.join(rep, name), os.path.join(d, f"report_flight{m['n']}.html"))
    for name in ("race_results.jsonl", "sim_race_results.jsonl", "sim_race_results.csv"):
        if os.path.exists(os.path.join(LOGS, name)):
            mv(os.path.join(LOGS, name), os.path.join(paths.race_results(), name))
    for name in ("learned.json", "lessons.jsonl"):
        if os.path.exists(os.path.join(LOGS, name)):
            mv(os.path.join(LOGS, name), os.path.join(paths.learning(), name))
    for sub, dest in (("gate_dataset", os.path.join(paths.learning(), "Gate Pictures")), ("clouds", paths.maps()),
                      ("scans", paths.scans())):
        src = os.path.join(LOGS, sub)
        if os.path.isdir(src):
            for name in os.listdir(src):
                mv(os.path.join(src, name), os.path.join(dest, name))
    for name in os.listdir(LOGS):
        if re.match(r"^app_\d{8}_\d{6}\.log$", name) or name.endswith((".err",)) or re.match(r"^(suite|train)_.*\.log$",
                                                                                                name):
            mv(os.path.join(LOGS, name), os.path.join(paths.app_logs(), name))
    # Excel copy of every race result so far
    rr = os.path.join(paths.race_results(), "race_results.jsonl")
    if not DRY and os.path.exists(rr) and not os.path.exists(rr[:-6] + ".csv"):
        from tello_core.racedirector import _append_csv, load_results
        for r in load_results(rr):
            _append_csv(r, rr)
    n_sessions = len({os.path.dirname(d) if "_empty" in d else d for d in sessions.values()})
    print(f"{'would move' if DRY else 'moved'} {len(moved)} files / folders into {os.path.abspath(paths.data())} "
          f"({len(sessions)} sessions)")


if __name__ == "__main__":
    main()
