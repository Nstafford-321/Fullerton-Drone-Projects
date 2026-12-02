"""SPATIAL MAP (SQLite) - what the drone has found, where, per flight: gates (with stack level + facing), people pins,
ArUco / fiducial markers. Feeds the hub map's pins and keeps course maps between flights.

  logs/spatial_map.sqlite   (local only - the logs folder is never uploaded)

Positions are in that flight's odometry frame (x forward of take-off, y right, z up, cm) - one frame per flight.
PRIVACY: people are stored as anonymous pins (position + 'P3' label + time). No images, no faces, no names.

  db = SpatialDB();  fid = db.start_flight(sim=True, course="oval")
  db.log_gate(fid, pos, heading, passed=True);  db.log_person(fid, x, y, "P2");  db.recent_people()
"""

import os
import sqlite3
import time

from . import config

DB_FILE = os.path.join(config.LOG_DIR, "spatial_map.sqlite")

SCHEMA = """
CREATE TABLE IF NOT EXISTS flights (id INTEGER PRIMARY KEY, started REAL, sim INTEGER, course TEXT, note TEXT);
CREATE TABLE IF NOT EXISTS gates (id INTEGER PRIMARY KEY, flight INTEGER, x REAL, y REAL, z REAL, heading REAL,
    level INTEGER DEFAULT 0, seen INTEGER DEFAULT 1, passes INTEGER DEFAULT 0, first_t REAL, last_t REAL);
CREATE TABLE IF NOT EXISTS people (id INTEGER PRIMARY KEY, flight INTEGER, t REAL, x REAL, y REAL, label TEXT);
CREATE TABLE IF NOT EXISTS markers (id INTEGER PRIMARY KEY, flight INTEGER, kind TEXT, mid INTEGER, x REAL, y REAL,
    z REAL, yaw REAL, t REAL);
CREATE INDEX IF NOT EXISTS gates_f ON gates(flight);
CREATE INDEX IF NOT EXISTS people_f ON people(flight, t);
"""


class SpatialDB:
    MATCH_CM = 90.0                 # a gate logged within this (and the same level) is the same gate
    STACK_DZ = 40.0

    def __init__(self, path=None):
        self.path = path or DB_FILE
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        self.con = sqlite3.connect(self.path, check_same_thread=False)
        self.con.executescript(SCHEMA)
        self.flight = None
        self._dirty = False
        self._t_commit = time.time()
        self._people_cache = []

    # ------------------------------------------------ flights
    def start_flight(self, sim=False, course=None, note=""):
        cur = self.con.execute("INSERT INTO flights (started, sim, course, note) VALUES (?, ?, ?, ?)",
                               (time.time(), int(bool(sim)), course, note))
        self.flight = cur.lastrowid
        self._people_cache = []
        self.con.commit()
        return self.flight

    # ------------------------------------------------ gates
    def log_gate(self, flight, pos, heading=None, passed=False, t=None):
        """Insert a gate or update the same one (same spot, same level). Returns its row id."""
        t = time.time() if t is None else t
        x, y, z = float(pos[0]), float(pos[1]), float(pos[2]) if len(pos) > 2 else 0.0
        rows = self.con.execute("SELECT id, x, y, z, seen, passes FROM gates WHERE flight = ?", (flight,)).fetchall()
        for gid, gx, gy, gz, seen, passes in rows:
            if (gx - x) ** 2 + (gy - y) ** 2 < self.MATCH_CM ** 2 and abs(gz - z) < self.STACK_DZ:
                k = 0.3
                self.con.execute("UPDATE gates SET x=?, y=?, z=?, heading=COALESCE(?, heading), seen=?, passes=?, "
                                 "last_t=? WHERE id=?",
                                 ((1 - k) * gx + k * x, (1 - k) * gy + k * y, (1 - k) * gz + k * z, heading, seen + 1,
                                  passes + (1 if passed else 0), t, gid))
                self._touch()
                self._restack(flight)
                return gid
        cur = self.con.execute("INSERT INTO gates (flight, x, y, z, heading, passes, first_t, last_t) "
                               "VALUES (?, ?, ?, ?, ?, ?, ?, ?)", (flight, x, y, z, heading, int(passed), t, t))
        self._touch()
        self._restack(flight)
        return cur.lastrowid

    def _restack(self, flight):
        """Stack level of every gate: 0 = on its own / bottom of a ladder, 1, 2 ... = levels above it."""
        rows = self.con.execute("SELECT id, x, y, z FROM gates WHERE flight = ?", (flight,)).fetchall()
        for gid, x, y, z in rows:
            lvl = sum(1 for _, x2, y2, z2 in rows if (x2 - x) ** 2 + (y2 - y) ** 2 < 80 ** 2 and z - z2 > self.STACK_DZ)
            self.con.execute("UPDATE gates SET level=? WHERE id=?", (lvl, gid))

    def gates(self, flight=None):
        flight = self.flight if flight is None else flight
        return [dict(zip(("id", "x", "y", "z", "heading", "level", "seen", "passes"), r)) for r in self.con.execute(
            "SELECT id, x, y, z, heading, level, seen, passes FROM gates WHERE flight = ? ORDER BY first_t", (flight,))]

    def last_course(self, course):
        """Gates of the most recent flight on `course` (a course map to start from next time), or []."""
        r = self.con.execute("SELECT f.id FROM flights f WHERE f.course = ? AND EXISTS (SELECT 1 FROM gates g WHERE "
                             "g.flight = f.id) ORDER BY f.started DESC LIMIT 1", (course,)).fetchone()
        return self.gates(r[0]) if r else []

    # ------------------------------------------------ people (anonymous pins)
    def log_person(self, flight, x, y, label, t=None):
        if not config.SPATIAL_DB_PEOPLE:
            return
        t = time.time() if t is None else t
        self.con.execute("INSERT INTO people (flight, t, x, y, label) VALUES (?, ?, ?, ?, ?)",
                         (flight, t, float(x), float(y), str(label)[:12]))
        self._people_cache.append((t, float(x), float(y), str(label)))
        self._people_cache = self._people_cache[-400:]
        self._touch()

    def recent_people(self, window_s=None):
        """Latest pin per label within the last window_s seconds: [(x, y, label)]."""
        window_s = config.SPATIAL_PEOPLE_WINDOW_S if window_s is None else window_s
        now = time.time()
        latest = {}
        for t, x, y, lab in self._people_cache:
            if now - t <= window_s:
                latest[lab] = (x, y, lab)
        return list(latest.values())

    # ------------------------------------------------ markers
    def log_marker(self, flight, kind, mid, x, y, z=0.0, yaw=0.0, t=None):
        t = time.time() if t is None else t
        if self.con.execute("SELECT 1 FROM markers WHERE flight=? AND kind=? AND mid=?", (flight, kind, mid)).fetchone():
            self.con.execute("UPDATE markers SET x=?, y=?, z=?, yaw=?, t=? WHERE flight=? AND kind=? AND mid=?",
                             (x, y, z, yaw, t, flight, kind, mid))
        else:
            self.con.execute("INSERT INTO markers (flight, kind, mid, x, y, z, yaw, t) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                             (flight, kind, mid, x, y, z, yaw, t))
        self._touch()

    # ------------------------------------------------ housekeeping
    def _touch(self):
        self._dirty = True
        if time.time() - self._t_commit > 2.0:
            self.commit()

    def commit(self):
        if self._dirty:
            self.con.commit()
            self._dirty = False
        self._t_commit = time.time()

    def close(self):
        try:
            self.commit()
            self.con.close()
        except sqlite3.Error:
            pass
