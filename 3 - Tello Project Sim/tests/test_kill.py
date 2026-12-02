"""KILL on the FLIGHT HUB (simulator, the real station's own button path): one tap only ARMS it, the second cuts the
motors - the drone falls, the crash is detected, and a race in progress is saved as a crashed DNF (not on the
leaderboard). The real Tello's KILL goes straight onto the socket ('emergency', no queue / lock): tests/test_core.py."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))

from ui_monkey import HeadlessStation  # noqa: E402


def test_hub_kill_button_mid_race_crashes_and_counts():
    with HeadlessStation(2, course="oval", start="GATE-RUN") as hs:
        hs.run(1.0)
        hs.tap(*hs.find("race:go", "hub"))
        hs.run(14.0, until=lambda h: h.world.flying and h.world.pos[2] > 80 and h.core.director.phase == "RACING")
        w = hs.world
        assert w.flying and w.pos[2] > 80, "racer never got airborne"
        win, b = hs.find("kill", "hub")
        assert b.confirm and b.enabled                         # KILL is always there, armed by a first tap
        hs.tap(win, b)
        hs.run(0.1)
        assert w.motors, "one tap must only ARM the kill"
        hs.tap(win, b)
        hs.run(3.0)
        assert not w.motors and w.pos[2] <= 0.5, "second tap must cut the motors and the drone fall"
        assert w.crashed, "a ~1 m fall is a crash"
        r = hs.core.director.result
        assert r is not None and r["status"] == "DNF" and r["crashed"], r
        assert "KILL" in (r.get("why") or "")
