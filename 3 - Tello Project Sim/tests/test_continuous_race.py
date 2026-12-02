"""Real gates race CONTINUOUSLY until the pilot stops it: stopping after full laps = FINISHED (laps + best lap),
stopping on a point-to-point course after some gates = FINISHED with GO -> last gate as the time; KILL = crash."""
import os
import sys
import tempfile
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tello_core.racedirector import RaceDirector  # noqa: E402


def _director(lap_times, passes):
    gb = SimpleNamespace(lap_times=lap_times, laps=0, max_gates=None, passes=passes, speed=5, recoveries=0)
    core = SimpleNamespace(ar=SimpleNamespace(active=False, gates=[], laps=[], misses=0),
                           drone=SimpleNamespace(is_sim=False), _ctx=SimpleNamespace(t=100.0), speed_mode="FAST",
                           _split_last=80.0, _brain_of=lambda cls: ("GATE-RUN", gb))
    d = RaceDirector(core, log=lambda m: None, path=os.path.join(tempfile.mkdtemp(), "r.jsonl"))
    d._gate_brain = lambda: ("GATE-RUN", gb)
    d.phase, d.race_t0, d.go_t, d.virtual = "RACING", 50.0, 45.0, False
    return d


def test_stop_after_laps_is_a_finish():
    d = _director([20.0, 18.5], 9)
    d.cancel("pilot pressed HOVER")
    assert d.result["status"] == "FINISHED" and d.result["total"] == 38.5 and d.result["best_lap"] == 18.5


def test_stop_on_point_to_point_counts_time_to_the_last_gate():
    d = _director([], 6)
    d.cancel("pilot pressed LAND")
    assert d.result["status"] == "FINISHED" and d.result["total"] == 35.0      # GO 45 s -> last gate 80 s


def test_kill_is_never_a_finish():
    d = _director([20.0], 5)
    d.cancel("pilot pressed KILL", crashed=True)
    assert d.result["status"] == "DNF" and d.result["crashed"]
