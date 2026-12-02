"""Phase 3 groundwork: real races save gate frames + what happened (passed / stall ...) for detector training."""
import json
import os
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tello_core import config  # noqa: E402
from tello_core.controllers import GateBrain  # noqa: E402
from tello_core.runtime import FlightCore  # noqa: E402
from tello_core.types import Detection  # noqa: E402


def test_frames_and_outcomes_are_logged(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", str(tmp_path))
    core = object.__new__(FlightCore)
    gb = GateBrain(log=lambda m: None)
    gb.state, gb.target_id = "APPROACH", 7
    core.brains, core.active = {"GATE-RUN": gb}, "GATE-RUN"
    frame = np.zeros((72, 96, 3), np.uint8)
    det = Detection("gate", 0.8, (10, 10, 50, 50), track_id=7,
                    keypoints=np.array([[12, 12], [48, 12], [48, 48], [12, 48]], float))
    ctx = SimpleNamespace(frame=frame, gate_dets=[det])
    core._gate_dataset(ctx, 1.0)
    gb.passes = 1                                          # it flew the gate
    core._gate_dataset(ctx, 1.2)                           # (too soon for another frame, but the outcome is logged)
    d = core._ds["dir"]
    rows = [json.loads(x) for x in open(os.path.join(d, "index.jsonl"), encoding="utf-8")]
    assert rows[0]["file"] == "f00000.jpg" and os.path.exists(os.path.join(d, "f00000.jpg"))
    assert rows[0]["gates"][0]["target"] and len(rows[0]["gates"][0]["quad"]) == 4
    assert rows[-1]["outcome"] == "passed" and rows[-1]["gate"] == 1
