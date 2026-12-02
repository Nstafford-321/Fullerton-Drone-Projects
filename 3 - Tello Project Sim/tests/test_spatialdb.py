"""Spatial map (SQLite): gates merge by spot + level, stacks get levels, people pins are anonymous and recent."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tello_core.spatialdb import SpatialDB  # noqa: E402


def test_gates_merge_and_stack_levels(tmp_path):
    db = SpatialDB(str(tmp_path / "m.sqlite"))
    f = db.start_flight(sim=True, course="ladder 2 helix")
    a = db.log_gate(f, np.array([600.0, 0.0, 150.0]), 0.0, passed=True)
    b = db.log_gate(f, np.array([610.0, 5.0, 148.0]), 0.0)          # same gate seen again
    c = db.log_gate(f, np.array([600.0, 0.0, 80.0]), 0.0)           # the one right below it
    assert a == b and c != a
    g = {r["id"]: r for r in db.gates()}
    assert g[a]["level"] == 1 and g[c]["level"] == 0 and g[a]["passes"] == 1 and g[a]["seen"] == 2
    db.commit()
    assert [round(r["z"]) for r in db.last_course("ladder 2 helix")] == [round(g[a]["z"]), 80]
    db.close()


def test_people_pins_are_recent_and_anonymous(tmp_path):
    db = SpatialDB(str(tmp_path / "m.sqlite"))
    f = db.start_flight()
    db.log_person(f, 100, 50, "P1", t=0.0)                          # long ago
    import time
    db.log_person(f, 300, -20, "P2")
    pins = db.recent_people(window_s=30)
    assert pins == [(300.0, -20.0, "P2")]
    cols = [r[1] for r in db.con.execute("PRAGMA table_info(people)")]
    assert set(cols) == {"id", "flight", "t", "x", "y", "label"}     # no image / face / name columns
    db.close()
    _ = time
