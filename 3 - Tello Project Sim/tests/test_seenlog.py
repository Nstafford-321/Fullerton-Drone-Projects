"""What the drone sees (seenlog.py): objects tracked + placed in the room, things that stay put become obstacles, gate
look-alikes on a TV are thrown out and saved, the log is written after the flight and read back as learning."""
import json
import os
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tello_core import config, paths  # noqa: E402
from tello_core.seenlog import SeenLog, learned_not_gate_classes  # noqa: E402
from tello_core.types import Detection  # noqa: E402


def _chair(tid=7, x=430.0):
    return Detection("chair", 0.8, (x, 300.0, x + 100.0, 460.0), track_id=tid)


def test_a_chair_seen_again_and_again_becomes_an_obstacle_in_the_room():
    sl = SeenLog(log=lambda *a: None)
    odom = SimpleNamespace(x=0.0, y=0.0, heading=0.0)
    frame = np.zeros((720, 960, 3), np.uint8)
    for k in range(12):
        sl.update(k * 0.2, [_chair()], frame, odom, 100)
    obs = sl.static_obstacles(3.0)
    assert len(obs) == 1 and obs[0][3] == "chair"
    x, y, r, _ = obs[0]
    assert 50 < x < 800 and abs(y) < 150 and r >= 20             # ahead of the drone, near the centre line
    assert len(SeenLog.obstacle_points(obs)) == 13
    assert sl.static_obstacles(3.0 + config.SEEN_STATIC_KEEP_S + 1) == []      # forgotten after a while


def test_people_are_logged_but_never_static_obstacles():
    sl = SeenLog(log=lambda *a: None)
    odom = SimpleNamespace(x=0.0, y=0.0, heading=0.0)
    p = Detection("person", 0.9, (400.0, 100.0, 520.0, 600.0), track_id=3)
    for k in range(12):
        sl.update(k * 0.2, [p], None, odom, 100)
    assert sl.static_obstacles(3.0) == [] and "1 person" in sl.summary()


def test_a_gate_outline_on_a_tv_is_not_a_gate_and_is_saved(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", str(tmp_path))
    sl = SeenLog(log=lambda *a: None)
    tv = Detection("tv", 0.8, (300.0, 200.0, 600.0, 420.0), track_id=1)
    fake = Detection("gate", 0.9, (330.0, 220.0, 570.0, 400.0), track_id=2)       # the TV's screen edge
    real = Detection("gate", 0.9, (650.0, 250.0, 800.0, 400.0), track_id=3)
    kept = sl.not_gates([fake, real], [tv], np.zeros((720, 960, 3), np.uint8))
    assert kept == [real] and sl.n_not_gates == 1
    idx = os.path.join(paths.learning(), "Not Gates", sl.start, "index.jsonl")
    rec = json.loads(open(idx, encoding="utf-8").readline())
    assert rec["boxes"][0]["was"] == "tv" and os.path.exists(os.path.join(os.path.dirname(idx), rec["file"]))


def test_seen_log_is_saved_and_look_alikes_are_learned(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", str(tmp_path))
    sl = SeenLog(log=lambda *a: None)
    odom = SimpleNamespace(x=0.0, y=0.0, heading=0.0)
    frame = np.full((720, 960, 3), 90, np.uint8)
    for k in range(6):
        sl.update(k * 0.2, [_chair()], frame, odom, 100)
    d = sl.save()
    rows = [json.loads(x) for x in open(os.path.join(d, "seen.jsonl"), encoding="utf-8")]
    assert rows[0]["class"] == "chair" and rows[0]["snapshot"] and os.path.exists(os.path.join(d, rows[0]["snapshot"]))
    # a class that fooled the edge finder 3+ times in past flights joins the not-a-gate list
    pic = Detection("potted plant", 0.7, (100.0, 100.0, 300.0, 300.0), track_id=9)
    for k in range(3):
        sl._ng_t = 0.0
        sl.record_lookalike(Detection("gate", 0.9, (110.0, 110.0, 290.0, 290.0)), [pic], frame)
    assert "potted plant" in learned_not_gate_classes() and "tv" in learned_not_gate_classes()
