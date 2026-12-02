"""Real Tello down on the floor without a LAND command (real log 2026-10-14, SHOW 2's 360: ToF 10, h <= 0 while the
station still thought it was flying) -> the flight ends, with a reason on screen. A low hover or a command in
progress (takeoff, flip, land) is not a touchdown."""
import os
import sys
import time
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tello_core import config  # noqa: E402
from tello_core.drone import RealDrone  # noqa: E402


def _drone():
    d = object.__new__(RealDrone)
    d._flying, d._busy, d.last_error = True, "", None
    d.tello = SimpleNamespace(is_flying=True)
    d.log = lambda m: None
    return d


def _feed(d, samples, dt):
    for tof, h in samples:
        d._touchdown_check(tof, h)
        time.sleep(dt)


def test_touchdown_without_land_ends_the_flight():
    d = _drone()
    _feed(d, [(10, -120)] * 9, config.TOUCHDOWN_S / 6)
    assert not d._flying and not d.tello.is_flying
    assert d.last_error is not None and "DOWN" in d.last_error[0]


def test_low_hover_and_commands_are_not_touchdowns():
    d = _drone()
    _feed(d, [(10, -120), (40, 30)] * 5, config.TOUCHDOWN_S / 4)    # ToF flickers: never TOUCHDOWN_S in a row
    assert d._flying
    d._busy = "takeoff"                                               # still on the floor during a takeoff
    _feed(d, [(10, 0)] * 9, config.TOUCHDOWN_S / 6)
    assert d._flying and d.last_error is None


def test_takeoff_ok_but_never_climbed_is_not_flying(monkeypatch):
    """10-27 evening, real log: take-off answered 'ok' but h stayed 0 and the ToF gave no reading (6553) - too hot.
    The station believed it was flying for 40 s; every LAND got 'error'."""
    monkeypatch.setattr(config, "TAKEOFF_VERIFY_S", 0.3)
    monkeypatch.setattr(config, "TOUCHDOWN_DETECT", False)          # only the take-off check here
    d = _drone()
    d._takeoff_t = time.time()
    _feed(d, [(6553, 0)] * 8, 0.05)
    assert not d._flying and "TAKE-OFF DIDN'T HAPPEN" in d.last_error[0]


def test_late_reply_is_not_taken_for_the_next_commands_answer():
    """10-28: 'wifi?' answered '90' after its time-out; the next TAKEOFF read '90' as its reply -> 'takeoff failed'."""
    d = _drone()
    stale = {"responses": [b"90"]}
    d.tello = SimpleNamespace(is_flying=True, get_own_udp_object=lambda: stale)
    d._drain_replies()
    assert stale["responses"] == []


def test_takeoff_refusal_names_the_likely_cause(monkeypatch):
    from tello_core.types import DroneState
    d = _drone()
    state = {"temph": 90, "battery": 70}
    d.get_state = lambda: DroneState(**state)
    assert "hot" in d._takeoff_refused_why()                     # 10-28: 88-91 C after three crashes
    state["temph"] = 60
    d.touchdowns = 2
    assert "OFF and ON" in d._takeoff_refused_why()              # after a crash: reset the level sensor
    d.touchdowns = 0
    state["battery"] = 9
    assert "battery" in d._takeoff_refused_why()


def test_land_pressed_twice_queues_one_land():
    import queue
    d = _drone()
    d._cmd_q = queue.Queue()
    d._cmd_q.put("takeoff")
    d.land()
    d.land()                                                          # pressed again while the take-off finishes
    assert list(d._cmd_q.queue) == ["takeoff", "land"]
    d._cmd_q = queue.Queue()
    d._busy = "land"
    d.land()                                                          # already landing
    assert d._cmd_q.empty()


def test_a_real_takeoff_passes_the_check(monkeypatch):
    monkeypatch.setattr(config, "TAKEOFF_VERIFY_S", 0.3)
    d = _drone()
    d._takeoff_t = time.time()
    _feed(d, [(6553, 0), (40, 30), (64, 50), (78, 60)], 0.05)       # the first take-off that evening: climbed
    time.sleep(0.4)
    _feed(d, [(80, 70)], 0.0)
    assert d._flying and d.last_error is None and d._takeoff_t is None
