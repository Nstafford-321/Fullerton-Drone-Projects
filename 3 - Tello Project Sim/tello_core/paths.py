"""Where the station keeps the data you'll want to open and share - ONE plainly named folder, DATA (Desktop shortcut
"HORUS DATA", the OPEN DATA button):

  DATA/Flights/<date time>/   everything about one flying session: flight_log.csv (telemetry), flight_log_events.txt,
                              race_diagnosis.txt + raceN_chart.png, report_flightN.html, people pictures
  DATA/Race Results/          race_results.csv (opens in Excel) + race_results.jsonl
  DATA/Learning/              learned.json (stick lag, gate size, settings), lessons.jsonl, Gate Pictures/
  DATA/App Logs/              the app's technical logs

logs/ keeps only the station's own internal files (screen settings, the spatial database).
"""
import os
import time

from . import config


def data(*parts):
    return os.path.join(config.DATA_DIR, *parts)


def flights():
    return data("Flights")


README = """HORUS SKYWORKS - your data
==========================
Flights/        one folder per session, named by date + time, "real" or "sim":
                  report_flight1.html   open in a browser: summary, charts, flight path, events
                  race_diagnosis.txt    what went right / wrong in each race (+ race1_chart.png ...)
                  flight_log.csv        all the telemetry (Excel), flight_log_events.txt the event list
                  _empty sessions/      starts where nothing was flown
Race Results/   race_results.csv - every race (Excel): time, course, laps, gates, contacts, speed ...
Learning/      what the drone learned (stick lag, gate size, mistakes) + real gate pictures
App Logs/       technical logs (for fixing problems)
To share a flight: zip its folder in Flights/.

Kept tidy by itself (after every landing - it learns from the files first, then trims them):
  Kept forever:  Learning/learned.json, Race Results
  Capped:        lessons (newest 2000), Gate Pictures (newest 2000), flight sessions (newest 80)
  Removed:       flight sessions older than 10 days or where nothing flew, app logs older than 10 days
  (numbers: KEEP_DAYS / FLIGHTS_MAX / ... in tello_core/config.py; DIGEST_AFTER_LANDING = False turns it off)
"""


def new_flight_dir(kind=None):
    """DATA/Flights/<YYYY-MM-DD HH-MM-SS> real|sim/ - one folder per session (the tag spots real flights at once)."""
    d = data("Flights", f"{time.strftime('%Y-%m-%d %H-%M-%S')} {kind or ''}".strip())
    os.makedirs(d, exist_ok=True)
    ensure_readme()
    return d


def ensure_readme():
    p = data("README.txt")
    try:
        old = open(p, encoding="utf-8").read() if os.path.exists(p) else ""
    except OSError:
        old = ""
    if old != README:
        try:
            with open(p, "w", encoding="utf-8") as f:
                f.write(README)
        except OSError:
            pass


def race_results():
    return data("Race Results")


def maps():
    return data("3D Maps")


def scans():
    return data("Room Scans")


def learning():
    return data("Learning")


def app_logs():
    return data("App Logs")
