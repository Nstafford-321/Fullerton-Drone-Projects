"""Races LEARN from their own results: a clean finish on a course -> the next race there starts one speed level faster
(capped), a crash / contact / DNF -> one back (never below the base level). Race time runs from GO (AI-GP)."""
import json
import os
import sys
import tempfile
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tello_core import config  # noqa: E402
from tello_core.racedirector import RaceDirector  # noqa: E402


def _director(rows):
    path = os.path.join(tempfile.mkdtemp(), "results.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    core = SimpleNamespace(drone=SimpleNamespace(is_sim=True, world=SimpleNamespace(course_name="slalom")),
                           ar=SimpleNamespace(active=False, gates=[]))
    return RaceDirector(core, log=lambda m: None, path=path)


def _run(status="FINISHED", lvl=2, contacts=0, crashed=False):
    return {"course": "sim: slalom", "sim": True, "status": status, "start_level": lvl, "contacts": contacts,
            "crashed": crashed, "total": 30.0}


def test_clean_run_speeds_up_crash_backs_off():
    base = 2                                         # (a base below the cap - races start at config.GATE_SPEED_LEVEL)
    assert _director([])._learned_level(base) == base                                  # nothing learned yet
    assert _director([_run(lvl=base)])._learned_level(base) == base + 1                # clean -> faster
    top = config.RACE_LEARN_MAX_LEVEL
    assert _director([_run(lvl=top)])._learned_level(base) == top                      # capped
    assert _director([_run(lvl=base + 1, contacts=2)])._learned_level(base) == base    # contacts -> back off
    assert _director([_run("DNF", lvl=base, crashed=True)])._learned_level(base) == base   # never below base
