"""Replay + diagnose a REAL flight from its logs - what took hours by hand after the 10-22 race, in seconds.

  python tools/replay_flight.py                      newest session (DATA/Flights/...)
  python tools/replay_flight.py "DATA/Flights/2026-10-22 13-58-45/flight_log.csv"

For every race in the session (RACE GO -> FINISHED / DNF) it reports, and flags what went wrong:
  * stick lag (stick step -> tilt), loop rate
  * commits: speed really reached, and a RECOVER right after one while the drone had hardly moved = a FALSE stall
    (the 10-22 failure: every commit aborted 0.75 s in)
  * the gate's angle flipping sign between frames (psi -18 / +29: the swerving in front of gate 1)
  * height: the Tello's raw 'h' against the ToF (h -20 while the ToF said 95: the top-bar crash)
  * tumbles (roll / pitch past 75 deg), touchdowns without LAND, 'not moving' guard firings
  * the state estimator (PLAN_440): distance from the odometry, its uncertainty, readings taken / turned down
Writes race_diagnosis.txt and race<N>_chart.png (gate distance / sticks vs tilt / speed / height) next to the log
(the session's folder in DATA/Flights), and prints the summary.
"""
import csv
import glob
import math
import os
import re
import statistics
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tello_core import learning  # noqa: E402

PSI_RE = re.compile(r"GATE (\d+)\s+(\d+)cm\s+lat([+-]\d+)\s+v([+-]\d+)\s+psi([+-]\d+)")
EST_RE = re.compile(r"\[est\] est \((-?\d+), (-?\d+)\) \+-(\d+) cm .*\| odom \((-?\d+), (-?\d+)\)")
COUNT_RE = re.compile(r"(gate|velocity|height|pad|marker)( rejected)? (\d+)")


def estimator(ev):
    """PLAN_440 Phase D: how the state estimator did - its distance from the odometry, its own uncertainty, and how
    many measurements it took / turned down (from the [est] lines)."""
    pts = [tuple(int(v) for v in m.groups()) for _, x in ev for m in [EST_RE.search(x)] if m]
    out = {"n": len(pts), "flags": []}
    if pts:
        div = [math.hypot(a - d, b - e) for a, b, _, d, e in pts]
        out["div_med"], out["div_max"] = statistics.median(div), max(div)
        out["sigma_max"] = max(s for _, _, s, _, _ in pts)
        if out["div_max"] > 100:
            out["flags"].append(f"estimator and odometry {out['div_max']:.0f} cm apart at worst (median "
                                f"{out['div_med']:.0f}) - check the speed scale / stick model (EST_* in config)")
    counts = {}
    for _, x in ev:
        if "[est] flight:" in x:
            for kind, rej, n in COUNT_RE.findall(x):
                counts[kind + (" rejected" if rej else "")] = counts.get(kind + (" rejected" if rej else ""), 0) + int(n)
    out["counts"] = counts
    for kind in ("gate", "velocity", "height"):
        ok, bad = counts.get(kind, 0), counts.get(kind + " rejected", 0)
        if ok + bad >= 10 and bad > 0.3 * (ok + bad):
            out["flags"].append(f"estimator turned down {bad} of {ok + bad} {kind} readings - its noise for them "
                                f"(EST_{kind.upper()}_SIGMA) is too tight for the real drone")
    return out


def _f(v, d=0.0):
    try:
        return float(v)
    except (TypeError, ValueError):
        return d


def load(csv_path):
    rows = list(csv.DictReader(open(csv_path, newline="", encoding="utf-8", errors="replace")))
    ev_path = csv_path[:-4] + "_events.txt"
    events = []
    if os.path.exists(ev_path):
        day = re.search(r"(\d{8})_\d{6}", os.path.basename(csv_path))
        if day:                                          # old flat logs: horus_skyworks_<YYYYMMDD_HHMMSS>.csv
            day = day.group(1)
        else:                                            # DATA/Flights/<YYYY-MM-DD HH-MM-SS>/flight_log.csv
            m = re.search(r"(\d{4})-(\d\d)-(\d\d)", os.path.basename(os.path.dirname(os.path.abspath(csv_path))))
            day = "".join(m.groups()) if m else None
        for line in open(ev_path, encoding="utf-8", errors="replace"):
            m = re.match(r"(\d\d):(\d\d):(\d\d)\.(\d+) (.*)", line.rstrip())
            if not m or day is None:
                continue
            ts = datetime.strptime(f"{day} {m.group(1)}:{m.group(2)}:{m.group(3)}", "%Y%m%d %H:%M:%S")
            events.append((ts.timestamp() + float("0." + m.group(4)), m.group(5)))
    return rows, events


def races(events):
    """[(t_go, t_end, end_line)] from the events file."""
    out, go = [], None
    for t, msg in events:
        if "[race] GO!" in msg:
            go = t
        elif go is not None and re.search(r"\[race\] (FINISHED|DNF|CRASHED)", msg):
            out.append((go, t, msg))
            go = None
    if go is not None:
        out.append((go, events[-1][0] if events else go, "(no end in the log)"))
    return out


def analyse(rows, events, t0, t1):
    """Findings for one race window (wall-clock seconds)."""
    win = [r for r in rows if t0 - 3 <= _f(r["t"]) <= t1 + 3]
    ev = [(t, m) for t, m in events if t0 - 3 <= t <= t1 + 3]
    out = {"t0": t0, "t1": t1, "rows": win, "events": ev, "flags": []}
    # commits, and what followed each
    commits = [(t, m) for t, m in ev if "[gates] COMMIT gate" in m]
    recovers = [(t, m) for t, m in ev if "[gates] RECOVER" in m]
    passes = [(t, m) for t, m in ev if re.search(r"gate \d+ done", m)]
    out["n_commits"], out["n_recovers"], out["n_passes"] = len(commits), len(recovers), len(passes)
    false_stalls = []
    for tc, mc in commits:
        rec = next(((t, m) for t, m in recovers if 0 < t - tc < 1.6), None)
        seg = [r for r in win if tc <= _f(r["t"]) <= tc + 1.6]
        moved = 0.0
        if len(seg) > 1:
            moved = math.hypot(_f(seg[-1]["x"]) - _f(seg[0]["x"]), _f(seg[-1]["y"]) - _f(seg[0]["y"]))
        vmax = max((math.hypot(_f(r["vgx"]), _f(r["vgy"])) * 10 for r in seg), default=0.0)
        if rec is not None and moved < 30:
            false_stalls.append((tc, rec[0] - tc, moved, vmax))
    out["false_stalls"] = false_stalls
    if false_stalls:
        out["flags"].append(f"{len(false_stalls)} commit(s) aborted within 1.6 s while the drone had moved < 30 cm "
                            f"(false 'stalled' / not moving yet - stick lag?)")
    blocked = [m for _, m in ev if "commanded motion but not moving" in m]
    if len(blocked) >= 2:
        out["flags"].append(f"'not moving' guard fired {len(blocked)} x (slow approaches read as stopped?)")
    # psi flips
    flips, last = 0, None
    for r in win:
        m = PSI_RE.search(r.get("status", ""))
        if not m:
            continue
        psi = int(m.group(5))
        t = _f(r["t"])
        if last is not None and t - last[0] < 0.4 and abs(psi) > 12 and abs(last[1]) > 12 and psi * last[1] < 0:
            flips += 1
        last = (t, psi)
    out["psi_flips"] = flips
    if flips >= 3:
        out["flags"].append(f"gate angle flipped sign {flips} x between frames (pose ambiguity - swerving)")
    # height: raw h vs ToF while flying
    hv = [(_f(r["h"]), _f(r["tof"])) for r in win if r.get("flying") in ("1", "True") and 15 < _f(r["tof"]) < 400]
    if hv:
        bad = [1 for h, tof in hv if h <= 0 < tof - 40]
        diff = statistics.median(tof - h for h, tof in hv)
        out["h_tof_median_diff"] = diff
        if len(bad) > 0.2 * len(hv):
            out["flags"].append(f"raw height 'h' <= 0 while the ToF reads > 40 cm in {100 * len(bad) // len(hv)} % of "
                                f"the flight (baro drift - use the fused height)")
    # tumbles, touchdowns
    tumble = [r for r in win if r.get("flying") in ("1", "True") and (abs(_f(r["roll"])) > 75 or abs(_f(r["pitch"])) > 75)]
    if tumble:
        out["flags"].append(f"tumbled (roll / pitch > 75 deg) at {_f(tumble[0]['t']) - t0:.1f} s - crash")
    downs = [m for _, m in ev if "touched down without a LAND" in m]
    if downs:
        out["flags"].append(f"{len(downs)} touchdown(s) without LAND")
    perf = [int(m.group(1)) for _, x in ev for m in [re.search(r"\[perf\] loop (\d+) Hz", x)] if m]
    out["loop_hz"] = perf
    if perf and min(perf) < 10:
        out["flags"].append(f"station loop down to {min(perf)} Hz (laptop busy / on battery?)")
    out["est"] = estimator(ev)
    out["flags"] += out["est"]["flags"]
    return out


def plot(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows, t0 = res["rows"], res["t0"]
    t = [_f(r["t"]) - t0 for r in rows]
    fig, ax = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
    d = [_f(r["target_dist"], float("nan")) for r in rows]
    ax[0].plot(t, d, ".", ms=2, label="gate distance (vision) cm")
    for tt, m in res["events"]:
        c = "m" if "COMMIT" in m else "r" if "RECOVER" in m else "g" if re.search(r"gate \d+ done", m) else None
        if c:
            ax[0].axvline(tt - t0, color=c, lw=0.8, alpha=0.7)
    ax[0].set_ylabel("cm"); ax[0].set_title("gate distance | magenta COMMIT, red RECOVER, green gate done")
    ax[1].plot(t, [_f(r["fb"]) for r in rows], label="fb stick")
    ax[1].plot(t, [-3 * _f(r["pitch"]) for r in rows], label="-3 x pitch (tilt)")
    ax[1].set_title("forward stick vs tilt (the gap between them = stick lag)"); ax[1].legend(loc="upper right")
    ax[2].plot(t, [math.hypot(_f(r["vgx"]), _f(r["vgy"])) * 10 for r in rows], label="speed (telemetry) cm/s")
    ax[2].set_title("speed"); ax[2].set_ylabel("cm/s")
    ax[3].plot(t, [_f(r["h"]) for r in rows], label="raw h")
    ax[3].plot(t, [_f(r["tof"]) for r in rows], label="ToF")
    ax[3].set_title("height: raw h vs ToF"); ax[3].legend(loc="upper right"); ax[3].set_xlabel("s from GO")
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def out_paths(csv_path):
    """(diagnosis .txt, chart path pattern with {i}): next to the log - DATA/Flights/<date time>/race_diagnosis.txt +
    raceN_chart.png, or <log>_replay.txt / <log>_raceN.png for old flat logs."""
    if os.path.basename(csv_path) == "flight_log.csv":
        d = os.path.dirname(os.path.abspath(csv_path))
        return os.path.join(d, "race_diagnosis.txt"), os.path.join(d, "race{i}_chart.png")
    return csv_path[:-4] + "_replay.txt", csv_path[:-4] + "_race{i}.png"


def report(csv_path, make_plots=True):
    rows, events = load(csv_path)
    lag = learning.estimate_csv(csv_path)
    lines = [f"FLIGHT REPLAY - {os.path.basename(csv_path)}",
             f"stick lag (stick step -> tilt): " + (f"{lag.estimate:.2f} s from {len(lag.samples)} steps"
                                                     if lag.estimate is not None else "not enough stick steps"), ""]
    rs = races(events)
    if not rs:
        lines.append("no races (RACE GO) in this session")
    results = []
    for i, (t0, t1, end) in enumerate(rs, 1):
        res = analyse(rows, events, t0, t1)
        results.append(res)
        end_txt = re.sub(r"^.*?\[race\] ", "", end)
        lines.append(f"RACE {i}: {t1 - t0:.1f} s  {end_txt}")
        lines.append(f"  commits {res['n_commits']}  gates done {res['n_passes']}  recovers {res['n_recovers']}  "
                     f"angle flips {res['psi_flips']}  loop {res['loop_hz'] or '-'} Hz")
        e = res["est"]
        if e["n"]:
            lines.append(f"  estimator: {e['div_med']:.0f} cm from odometry (worst {e['div_max']:.0f}), sigma up to "
                         f"{e['sigma_max']} cm" + (f", {e['counts']}" if e["counts"] else ""))
        for f in res["flags"]:
            lines.append(f"  ! {f}")
        if not res["flags"]:
            lines.append("  (nothing flagged)")
        if make_plots and res["rows"]:
            p = out_paths(csv_path)[1].format(i=i)
            try:
                plot(res, p)
                lines.append(f"  chart: {p}")
            except Exception as e:                       # matplotlib missing / odd data: the text still counts
                lines.append(f"  (no chart: {e})")
        lines.append("")
    txt = "\n".join(lines)
    with open(out_paths(csv_path)[0], "w", encoding="utf-8") as fh:
        fh.write(txt)
    return txt, results


def newest():
    c = glob.glob(os.path.join("DATA", "Flights", "*", "flight_log.csv"))
    c += [p for p in glob.glob(os.path.join("logs", "horus_skyworks_*.csv")) if not p.endswith("_detections.csv")]
    c = [p for p in c if os.path.getsize(p) > 1000]
    return max(c, key=os.path.getmtime) if c else None


if __name__ == "__main__":
    paths = sys.argv[1:] or [newest()]
    for p in paths:
        if p:
            print(report(p)[0])
