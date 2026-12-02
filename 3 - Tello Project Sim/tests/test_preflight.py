"""Tests for the UI preflight checklist (tello_core/preflight.py). Hardware-free: no drone, no netsh.

Run: .venv\\Scripts\\python -m pytest tests/test_preflight.py -q
"""

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from tello_core import config, preflight
from tello_core.types import DroneState

ALL_TICKS = {k for k, _ in preflight.OPERATOR_ITEMS}


def healthy(**kw):
    base = dict(battery=90, temph=55, templ=50, tof=10, height=0, pitch=1, roll=-1, link_age=0.05,
                is_flying=False, wifi_snr=-1)
    base.update(kw)
    return DroneState(**base)


def run(state=None, **kw):
    args = dict(is_sim=True, flying=False, fps_vid=28.0, video_age=0.04, pad_connected=True,
                pad_name="Wireless Controller", speed_mode="SLOW", obstacle_mode="avoid", gate_detector="auto",
                object_detector="fast", vel_live=True, wifi=None)
    args.update(kw)
    return preflight.evaluate(state if state is not None else healthy(), **args)


def row(rows, name):
    return next(r for r in rows if r["name"] == name)


def statuses(rows):
    return [r["status"] for r in rows]


SECURE = {"ssid": "TELLO-RACER1", "auth": "WPA2-Personal", "snr": 85}


# ---------------------------------------------------------------- evaluate()
def test_rows_have_the_contract_shape():
    for r in run() + run(is_sim=False, wifi=SECURE):
        assert set(r) == {"group", "name", "status", "detail"}
        assert r["status"] in ("GO", "WARN", "NO-GO", "INFO")
        assert r["group"] in preflight.GROUPS


def test_healthy_state_has_no_nogo():
    for rows in (run(), run(is_sim=False, wifi=SECURE)):
        assert "NO-GO" not in statuses(rows), [r for r in rows if r["status"] == "NO-GO"]
    real = run(is_sim=False, wifi=SECURE)
    assert row(real, "drone Wi-Fi")["status"] == "GO"
    assert row(real, "Wi-Fi signal")["status"] == "GO"
    assert not any(r["group"] == "NETWORK" for r in run())        # simulator: no radio link to check


def test_low_battery_is_nogo_and_sim_says_swap_battery():
    low = healthy(battery=config.MIN_TAKEOFF_BATTERY - 5)
    sim = row(run(low), "battery")
    assert sim["status"] == "NO-GO" and "SWAP BATTERY" in sim["detail"]
    real = row(run(low, is_sim=False, wifi=SECURE), "battery")
    assert real["status"] == "NO-GO" and "SWAP BATTERY" not in real["detail"]


def test_battery_below_flip_minimum_is_warn():
    r = row(run(healthy(battery=config.FLIP_MIN_BATTERY - 1)), "battery")
    assert r["status"] == "WARN" and "flip" in r["detail"]


def test_temperature_hot_nogo_warm_warn():
    assert row(run(healthy(temph=config.TEMP_LAND_C + 3)), "temperature")["status"] == "NO-GO"
    assert row(run(healthy(temph=config.TEMP_WARN_C + 1)), "temperature")["status"] == "WARN"
    assert row(run(healthy(temph=config.TEMP_WARN_C - 10)), "temperature")["status"] == "GO"
    assert row(run(healthy(temph=85)), "temperature")["status"] == "GO"      # 10-24: normal for a real Tello


def test_hot_is_not_a_mid_screen_banner_and_reads_in_f():
    from types import SimpleNamespace
    from tello_core import units
    from tello_core.safety import SafetyMonitor
    st = SimpleNamespace(link_age=0.05, battery=90, temph=config.TEMP_WARN_C + 1, flight_time=0, height=0)
    warns, _, _ = SafetyMonitor(log=lambda m: None).evaluate(st, None, False, 0.0, False)
    assert not any("HOT" in w for w in warns)                   # hot on the ground: the corner pill, no banner
    st.temph = config.TEMP_LAND_C
    warns, _, _ = SafetyMonitor(log=lambda m: None).evaluate(st, None, False, 0.0, False)
    assert any("TOO HOT" in w for w in warns)
    config.TEMP_UNIT = "F"
    assert units.temp(92) == "198F" and units.temp(None) == "--"


def test_link_lost_is_nogo():
    rows = run(healthy(link_age=config.LINK_LOST_S + 2), is_sim=False, wifi=SECURE)
    assert row(rows, "link")["status"] == "NO-GO"
    assert preflight.verdict(rows, ALL_TICKS)[0] == "NO-GO"


def test_no_video_is_nogo():
    assert row(run(fps_vid=0.0, video_age=99.0), "video")["status"] == "NO-GO"
    assert row(run(fps_vid=25.0, video_age=config.VIDEO_STALL_S + 1), "video")["status"] == "NO-GO"
    assert row(run(fps_vid=10.0), "video")["status"] == "WARN"


def test_tilted_on_the_ground():
    assert row(run(healthy(pitch=12)), "level (IMU)")["status"] == "WARN"
    assert row(run(healthy(roll=-40)), "level (IMU)")["status"] == "NO-GO"


def test_fast_speed_and_obstacles_off_are_warn():
    assert row(run(speed_mode="FAST"), "speed mode")["status"] == "WARN"
    assert row(run(speed_mode="SLOW"), "speed mode")["status"] == "GO"
    assert row(run(obstacle_mode="off"), "obstacles")["status"] == "WARN"
    limits = [r for r in run() if r["name"] in ("ceiling", "geofence", "auto-land")]
    assert len(limits) == 3 and all(r["status"] == "INFO" for r in limits)


def test_network_open_wifi_low_snr_and_checking():
    rows = run(is_sim=False, wifi={"ssid": "TELLO-ABC123", "auth": "Open", "snr": 20})
    wifi = row(rows, "drone Wi-Fi")
    assert wifi["status"] == "WARN" and "python wifi_secure.py --lock" in wifi["detail"]
    assert row(rows, "Wi-Fi signal")["status"] == "WARN"
    checking = run(is_sim=False, wifi=None)
    assert row(checking, "drone Wi-Fi")["status"] == "INFO" and "checking" in row(checking, "drone Wi-Fi")["detail"]


def test_gamepad_missing_is_warn_and_keyboard_always_go():
    rows = run(pad_connected=False, pad_name=None)
    assert row(rows, "gamepad")["status"] == "WARN"
    assert row(rows, "keyboard")["status"] == "GO"
    assert "SPACE" in row(rows, "KILL")["detail"]


def test_already_flying_adds_info_row():
    rows = run(healthy(is_flying=True, tof=120, height=110), flying=True)
    assert any(r["status"] == "INFO" and "already flying - checklist is for before take-off" in r["detail"]
               for r in rows)
    assert not any(r["name"] == "level (IMU)" for r in rows)          # level is a landed-only check


def test_detector_objects_are_accepted():
    class NullDetector:
        fps = 0.0

    class YoloDetector:
        fps = 12.0

    rows = run(gate_detector=None, object_detector=NullDetector())
    assert row(rows, "object detector")["status"] == "WARN"
    assert row(run(object_detector=YoloDetector()), "object detector")["status"] == "GO"


def test_bad_or_missing_telemetry_never_crashes_and_stays_safe():
    from types import SimpleNamespace
    no_snr = SimpleNamespace(battery=80, height=0, tof=10, pitch=0, roll=0, temph=50, link_age=0.05,
                             is_flying=False, busy="")                    # no wifi_snr attribute at all
    assert row(run(no_snr, is_sim=False, wifi=None), "Wi-Fi signal")["status"] == "INFO"
    nones = DroneState(battery=None, tof=None, pitch=None, roll=None, temph=None, height=None, link_age=None,
                       wifi_snr=None)
    rows = run(nones, is_sim=False, wifi=None)                          # unknown link age -> treated as lost
    assert row(rows, "link")["status"] == "NO-GO"
    junk = DroneState(battery="abc", temph=float("nan"), tof="10", pitch="1", roll=0, link_age=0.05, wifi_snr="x")
    assert row(run(junk, is_sim=False, wifi=SECURE), "battery")["status"] == "NO-GO"   # unreadable = not enough
    assert row(run(object()), "link")["status"] == "NO-GO"              # not a state at all
    no_state = preflight.evaluate(None, is_sim=True, flying=False, fps_vid=28.0, video_age=0.04, pad_connected=False,
                                  pad_name=None, speed_mode="SLOW", obstacle_mode="avoid", gate_detector="auto",
                                  object_detector="fast", vel_live=None)
    assert row(no_state, "link")["status"] == "NO-GO"


# ---------------------------------------------------------------- verdict()
def test_verdict_check_until_every_tick_then_go():
    rows = run()
    ticked = set()
    for key, _ in preflight.OPERATOR_ITEMS:
        assert preflight.verdict(rows, ticked)[0] == "CHECK"
        ticked.add(key)
    code, text = preflight.verdict(rows, ticked)
    assert code == "GO" and "CLEARED FOR TAKE-OFF" in text


def test_verdict_go_mentions_warning_count():
    code, text = preflight.verdict(run(speed_mode="FAST", obstacle_mode="off"), ALL_TICKS)
    assert code == "GO" and "2 warnings" in text


def test_verdict_nogo_beats_ticks():
    rows = run(healthy(battery=5))
    code, text = preflight.verdict(rows, ALL_TICKS)
    assert code == "NO-GO" and "battery" in text


# ---------------------------------------------------------------- page()
def _takeoff(buttons):
    return next(b for b in buttons if b.cmd == "takeoff")


def test_page_shape_and_takeoff_only_on_go():
    rows = run()
    for ticked in (set(), {"props"}, ALL_TICKS):
        v = preflight.verdict(rows, ticked)
        canvas, buttons = preflight.page(rows, ticked, v, is_sim=True, flying=False, ran_at_text="checked 12:00:00")
        assert isinstance(canvas, np.ndarray) and canvas.shape == (820, 1180, 3) and canvas.dtype == np.uint8
        assert _takeoff(buttons).enabled == (v[0] == "GO")
        cmds = {b.cmd for b in buttons}
        assert {"pf:rerun", "pf:close", "sim:battery", "sim:reset"} <= cmds
        assert {f"pf:tick:{k}" for k, _ in preflight.OPERATOR_ITEMS} <= cmds
        for b in buttons:
            if b.cmd.startswith("pf:tick:"):
                assert b.active == (b.cmd.split(":", 2)[2] in ticked)
    nogo = run(healthy(temph=99))
    _, buttons = preflight.page(nogo, ALL_TICKS, preflight.verdict(nogo, ALL_TICKS), is_sim=True, flying=False)
    assert not _takeoff(buttons).enabled


def test_page_real_drone_and_flying():
    rows = run(is_sim=False, wifi=SECURE)
    v = preflight.verdict(rows, ALL_TICKS)
    assert v[0] == "GO"
    canvas, buttons = preflight.page(rows, ALL_TICKS, v, is_sim=False, flying=False)
    assert canvas.shape == (820, 1180, 3) and _takeoff(buttons).enabled
    assert not any(b.cmd.startswith("sim:") for b in buttons)          # simulator buttons only in the simulator
    _, buttons = preflight.page(rows, ALL_TICKS, v, is_sim=False, flying=True)
    assert not _takeoff(buttons).enabled                                # never offered while flying


def test_page_survives_many_long_rows():
    rows = run(is_sim=False, wifi=SECURE) + [
        {"group": "EXTRA", "name": f"check {i}", "status": "WARN", "detail": "a long detail " * 12}
        for i in range(12)]
    canvas, _ = preflight.page(rows, set(), preflight.verdict(rows, set()), is_sim=False, flying=False)
    assert canvas.shape == (820, 1180, 3)


# ---------------------------------------------------------------- SlowChecks
def _wait(sc, timeout=3.0):
    t0 = time.time()
    while sc.result() is None and time.time() - t0 < timeout:
        time.sleep(0.01)
    return sc.result()


def test_slowchecks_failing_snr_fn_never_raises():
    def boom():
        raise RuntimeError("drone not answering")

    sc = preflight.SlowChecks(wifi_fn=lambda: ("TELLO-TEST", "WPA2-Personal"))
    sc.start(False, snr_fn=boom)
    res = _wait(sc)
    assert res is not None and "error" in res and res["ssid"] == "TELLO-TEST" and res["snr"] is None
    rows = run(is_sim=False, wifi=res)                                  # the result feeds evaluate() as is
    assert row(rows, "drone Wi-Fi")["status"] == "GO"


def test_slowchecks_failing_wifi_and_snr_values():
    def bad_wifi():
        raise OSError("netsh missing")

    sc = preflight.SlowChecks(wifi_fn=bad_wifi)
    sc.start(False, snr_fn=lambda: "72\r\n")
    res = _wait(sc)
    assert "error" in res and res["snr"] == 72
    assert row(run(is_sim=False, wifi=res), "drone Wi-Fi")["status"] == "WARN"


def test_slowchecks_simulator_is_immediate():
    sc = preflight.SlowChecks(wifi_fn=lambda: (_ for _ in ()).throw(AssertionError("must not run in sim")))
    assert sc.result() is None
    sc.start(True)
    assert sc.result()["ssid"] == "SIMULATOR"
