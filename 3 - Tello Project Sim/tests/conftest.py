"""Every test writes its flights / race results / maps / lessons into a temporary DATA folder - never the user's
real DATA (flight logs, race results and what the drone learned live there)."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.fixture(autouse=True)
def _isolated_data(tmp_path, monkeypatch):
    from tello_core import config
    monkeypatch.setattr(config, "DATA_DIR", str(tmp_path / "DATA"))
    # the race tests below were written for the STICK racer; the PRECISE racer (SDK moves, 11-17) is tested on its own
    monkeypatch.setattr(config, "RACE_PRECISE", False)
    monkeypatch.setattr(config, "CAM_TILT_ACTIVE_DEG", 0.0)       # (a test with a 'real' drone must not leak the tilt)
