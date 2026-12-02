"""Phase 1 learning: the stick lag is measured from what was sent vs how the drone tilts, blended across flights,
and the real Tello's racer leads by it."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tello_core import config, learning  # noqa: E402


def _fly(est, lag, steps=12, dt=0.05):
    """Alternating fb steps every 2 s; pitch answers `lag` s later (forward = nose down)."""
    t, fb, pitch, sent = 0.0, 0.0, 0.0, []
    for k in range(int(steps * 2 / dt)):
        t = k * dt
        if k % int(2 / dt) == 0:
            fb = 60.0 if fb <= 0 else -40.0
        sent.append((t, fb))
        target = [f for (ts, f) in sent if ts <= t - lag]
        pitch = -0.1 * target[-1] if target else 0.0
        est.update(t, (0, fb, 0, 0), pitch, 0.0, True, False)
    return est


def test_lag_estimator_measures_a_known_lag():
    for lag in (0.2, 0.5):
        est = _fly(learning.LagEstimator(), lag)
        assert est.estimate is not None and abs(est.estimate - lag) <= 0.08     # one tick of resolution


def test_ground_and_commands_are_ignored():
    est = learning.LagEstimator()
    for k in range(200):
        est.update(k * 0.05, (0, 80 if k % 20 < 10 else -80, 0, 0), 0, 0, False, False)   # on the ground
    assert est.samples == []


def test_mistakes_change_the_next_race_and_clean_runs_ease_back(tmp_path):
    path = str(tmp_path / "learned.json")
    keep = {k: getattr(config, k) for k in learning.ADJUSTABLE}
    try:
        stalls = [{"kind": "stall", "travel": 3}, {"kind": "stall", "travel": 0}, {"kind": "blocked"}]
        ch = learning.learn_from_race(stalls, {"status": "DNF"}, log=lambda m: None, path=path)
        base = learning._DEFAULTS["REAL_STALL_GRACE_S"]
        assert ch == {"REAL_STALL_GRACE_S": round(base + 0.15, 3)}            # one blocked isn't a pattern
        assert config.REAL_STALL_GRACE_S == ch["REAL_STALL_GRACE_S"]
        assert learning.load_learned(path)["racer_real"]["REAL_STALL_GRACE_S"] == ch["REAL_STALL_GRACE_S"]
        for _ in range(12):                                                    # many clean races later
            learning.learn_from_race([], {"status": "FINISHED"}, log=lambda m: None, path=path)
        assert config.REAL_STALL_GRACE_S == base
    finally:
        for k, v in keep.items():
            setattr(config, k, v)


def test_practice_run_format(monkeypatch):
    from types import SimpleNamespace
    from tello_core.runtime import FlightCore
    core = object.__new__(FlightCore)
    core.ar = SimpleNamespace(active=False, gates=[])
    core.drone = SimpleNamespace(is_sim=False)
    monkeypatch.setattr(config, "PRACTICE_GATES", 1)
    assert core._race_format() == (0, 1)                   # one gate, then land
    monkeypatch.setattr(config, "PRACTICE_GATES", 0)
    assert core._race_format() == (config.REAL_RACE_LAPS, None)


def test_gate_size_from_motion(tmp_path, monkeypatch):
    """Vision assumes 55 cm, the real gate is 66: its PnP distance shrinks only 55/66 as fast as the drone flies."""
    est = learning.GateSizeEstimator()
    for run in range(4):
        d_true = 400.0
        for k in range(40):                                # straight at it (bearing 0), 5 cm per tick
            x = run * 1000 + k * 5.0
            est.update(run * 10 + k * 0.1, 7 + run, (d_true - k * 5.0) * 55 / 66, 0.0, x, 0.0, 0.0, 55.0)
    assert est.estimate is not None and abs(est.estimate - 66) < 1.5
    path = str(tmp_path / "learned.json")
    old_o, old_out = config.GATE_OPENING_CM, config.GATE_OUTER_CM
    try:
        monkeypatch.setattr(config, "GATE_OPENING_CM", 55.0)
        monkeypatch.setattr(config, "GATE_OUTER_CM", 68.0)
        weak = learning.GateSizeEstimator()
        weak.samples = [66.0, 64.0, 67.0]
        learning.save_gate_size(weak, log=lambda m: None, path=path)
        assert learning.apply_gate_size(log=lambda m: None, path=path) is None     # one unsure flight isn't enough
        learning.save_gate_size(est, log=lambda m: None, path=path)
        assert abs(learning.apply_gate_size(log=lambda m: None, path=path) - 66) < 1.5
        assert abs(config.GATE_OUTER_CM - 68.0 * config.GATE_OPENING_CM / 55.0) < 0.2
        # ONE confident flight (a practice run: many consistent straight runs) is enough for the next start
        p2 = str(tmp_path / "learned2.json")
        monkeypatch.setattr(config, "GATE_OPENING_CM", 55.0)
        sure = learning.GateSizeEstimator()
        sure.samples = [80.0, 82.0, 79.0, 81.0, 80.5, 81.5, 80.0]
        learning.save_gate_size(sure, log=lambda m: None, path=p2)
        assert abs(learning.apply_gate_size(log=lambda m: None, path=p2) - 80.5) < 1.0
    finally:
        config.GATE_OPENING_CM, config.GATE_OUTER_CM = old_o, old_out


def test_lessons_are_logged(tmp_path):
    p = str(tmp_path / "lessons.jsonl")
    learning.log_lessons([{"kind": "missed", "gate": 3}], {"course": "real gates", "sim": False}, path=p)
    rows = open(p, encoding="utf-8").read().splitlines()
    assert len(rows) == 1 and '"missed"' in rows[0] and '"real gates"' in rows[0]


def test_learned_file_blends_and_sets_the_racer_lead(tmp_path):
    path = str(tmp_path / "learned.json")
    old = config.REAL_RC_LAG_S
    try:
        for _ in range(2):
            learning.save_learned("real", _fly(learning.LagEstimator(), 0.5), log=lambda m: None, path=path)
        d = learning.load_learned(path)["real"]
        assert d["flights"] == 2 and abs(d["lag_s"] - 0.5) < 0.08
        lead = learning.apply_learned(log=lambda m: None, path=path)
        assert abs(lead - (d["lag_s"] - config.LAG_LEARN_ONSET_S)) < 1e-9 and config.REAL_RC_LAG_S == lead
    finally:
        config.REAL_RC_LAG_S = old
