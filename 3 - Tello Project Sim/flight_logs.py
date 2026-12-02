"""Flight logs: list every recorded flight and open its report (telemetry charts, path map, events).

    python flight_logs.py            # list flights, newest first, and open the latest report
    python flight_logs.py 3          # open flight number 3 from the list
    python flight_logs.py --all      # (re)build reports for every session log

Reports are also built automatically after every landing, and the FLIGHT LOG button on the
ground-station window opens the newest one.
"""

import argparse
import glob
import os
import webbrowser

from tello_core import config
from tello_core.flight_report import build_report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pick", nargs="?", type=int, help="flight number from the list to open")
    ap.add_argument("--all", action="store_true", help="rebuild all reports")
    ap.add_argument("--no-open", action="store_true")
    a = ap.parse_args()
    from tello_core import paths
    # every session: DATA/Flights/<date time> real|sim/flight_log.csv (the _empty sessions folder skipped)
    logs = sorted(glob.glob(os.path.join(paths.flights(), "*", "flight_log.csv")), key=os.path.getmtime, reverse=True)
    reports = []
    for csv_path in logs:
        existing = sorted(glob.glob(os.path.join(os.path.dirname(csv_path), "report_flight*.html")))
        if a.all or not existing:
            try:
                existing = build_report(csv_path)
            except Exception as e:
                print(f"  could not read {csv_path}: {e}")
                existing = []
        reports += existing
    reports.sort(key=lambda r: (os.path.basename(os.path.dirname(r)), os.path.basename(r)), reverse=True)  # by date
    if not reports:
        print("no flights recorded yet (DATA/Flights is empty or nothing took off)")
        return
    print("FLIGHTS (newest first)")
    for i, r in enumerate(reports, 1):
        print(f"  {i:3d}  {os.path.basename(os.path.dirname(r))}  {os.path.basename(r)}")
    choice = reports[(a.pick or 1) - 1]
    print("\nopening", choice)
    if not a.no_open:
        webbrowser.open("file:///" + os.path.abspath(choice).replace("\\", "/"))


if __name__ == "__main__":
    main()
