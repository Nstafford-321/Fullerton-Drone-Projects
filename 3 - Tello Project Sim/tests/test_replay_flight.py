"""tools/replay_flight.py finds the 10-22 failure patterns in a flight log by itself."""
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))

import replay_flight  # noqa: E402

COLS = ["t", "app", "status", "flying", "busy", "bat", "h", "tof", "pitch", "roll", "yaw", "vgx", "vgy", "vgz", "temph",
        "x", "y", "home_dist", "home_brg", "lr", "fb", "ud", "yw", "gesture", "target", "target_id", "target_dist",
        "warnings"]


def _write(tmp_path):
    """A 10-22-like race: GO at 12:00:10, a commit aborted 0.75 s later without moving, the gate's angle flipping,
    raw h below zero while the ToF says 95, then a tumble."""
    import datetime
    t0 = datetime.datetime(2026, 10, 22, 12, 0, 10).timestamp()
    p = tmp_path / "horus_skyworks_20261022_120000.csv"
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, COLS)
        w.writeheader()
        for k in range(200):                               # 20 s at 10 Hz
            t = t0 - 2 + k * 0.1
            psi = 25 if k % 2 else -20
            st = f"GATE 1  100cm  lat{'+' if psi > 0 else '-'}40 v+10 psi{psi:+d}" if k < 60 else "COMMIT THROUGH GATE 1"
            w.writerow({c: 0 for c in COLS} | {"t": t, "status": st, "flying": 1, "h": -20, "tof": 95, "x": 50,
                                               "y": 0, "fb": 75 if k >= 60 else 25, "target_dist": 100,
                                               "roll": 179 if k > 180 else 0})
    ev = tmp_path / "horus_skyworks_20261022_120000_events.txt"
    ev.write_text("12:00:10.000 [race] GO! (real gates)\n"
                  "12:00:14.000 [gates] COMMIT gate 1: 102cm at 90cm/s (lat -13 vert +9 psi -5)\n"
                  "12:00:14.750 [gates] RECOVER: stalled in the gate (clipped the frame?) - backing off\n"
                  "12:00:15.000 [SAFETY] commanded motion but not moving - backing off (race continues)\n"
                  "12:00:16.000 [SAFETY] commanded motion but not moving - backing off (race continues)\n"
                  "12:00:27.000 [race] DNF: real gates  total 17s (pilot pressed HOVER)\n", encoding="utf-8")
    return str(p)


def test_replay_flags_the_known_failures(tmp_path):
    txt, res = replay_flight.report(_write(tmp_path), make_plots=False)
    assert len(res) == 1
    flags = " | ".join(res[0]["flags"])
    assert "false 'stalled'" in flags and "not moving' guard" in flags
    assert "flipped sign" in flags and "baro drift" in flags and "tumbled" in flags
    assert os.path.exists(str(tmp_path / "horus_skyworks_20261022_120000_replay.txt"))      # (old flat log naming)


def test_replay_new_layout_names(tmp_path):
    """DATA/Flights/<date time>/flight_log.csv -> race_diagnosis.txt + raceN_chart.png in that folder, date from it."""
    old = _write(tmp_path)
    d = tmp_path / "2026-10-22 12-00-00"
    d.mkdir()
    os.replace(old, d / "flight_log.csv")
    os.replace(old[:-4] + "_events.txt", d / "flight_log_events.txt")
    txt, res = replay_flight.report(str(d / "flight_log.csv"), make_plots=False)
    assert len(res) == 1 and res[0]["flags"]
    assert os.path.exists(str(d / "race_diagnosis.txt"))


def test_estimator_section_flags_a_drifting_filter():
    """PLAN_440 Phase D: the replay reads the [est] lines - distance from the odometry and readings turned down."""
    ev = [(1.0, "[est] est (100, 0) +-20 cm  v 80 cm/s | odom (95, 3)"),
          (3.0, "[est] est (300, 40) +-35 cm  v 90 cm/s | odom (180, 40)"),
          (9.0, "[est] flight: estimator off by avg 20 / worst 40 cm, odometry avg 20 / worst 40 cm "
                "(gate 4, gate rejected 9, height 300, velocity 250)")]
    e = replay_flight.estimator(ev)
    assert e["n"] == 2 and e["div_max"] >= 119 and e["sigma_max"] == 35
    assert e["counts"]["gate rejected"] == 9 and e["counts"]["velocity"] == 250
    assert any("120 cm apart" in f for f in e["flags"])
    assert any("turned down 9 of 13 gate" in f for f in e["flags"])
