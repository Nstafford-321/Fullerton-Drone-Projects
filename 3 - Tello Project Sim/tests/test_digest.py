"""After landing: keep the learning, trim the used raw files by the rules, and say what it learned."""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tello_core import config, digest, paths  # noqa: E402


def _w(p, text="x"):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        f.write(text)


def _session(name, flew=True):
    d = os.path.join(paths.flights(), name)
    _w(os.path.join(d, "flight_log.csv"), "t\n1\n")
    _w(os.path.join(d, "flight_log_events.txt"), "Takeoff complete\n" if flew else "starting\n")
    return d


def test_trim_rules(monkeypatch):
    now = time.time()
    day = 86400
    stamp = lambda age: time.strftime("%Y-%m-%d %H-%M-%S", time.localtime(now - age))
    old = _session(stamp(12 * day) + " real")
    recent = _session(stamp(2 * day) + " real")
    empty = _session(stamp(3 * 3600) + " real", flew=False)
    current = _session(stamp(60) + " real", flew=False)          # this session - never touched
    # protected
    _w(os.path.join(paths.learning(), "learned.json"), '{"real": {"lag_s": 0.48}}')
    _w(os.path.join(paths.race_results(), "race_results.csv"), "a,b\n")
    _w(os.path.join(paths.maps(), "venue_real.npz"))
    _w(os.path.join(paths.maps(), "model 2026-10-24 09-14-00.ply"))
    # a built scan (photos go) and an unbuilt recent one (photos stay)
    built = os.path.join(paths.scans(), stamp(day))
    _w(os.path.join(built, "images", "k00000.jpg"))
    _w(os.path.join(built, "model_3d.ply"))
    _w(os.path.join(built, "panorama 1 (93 cm).jpg"))
    unbuilt = os.path.join(paths.scans(), stamp(day + 60))
    _w(os.path.join(unbuilt, "images", "k00000.jpg"))
    # caps
    monkeypatch.setattr(config, "CLOUDS_MAX", 3)
    monkeypatch.setattr(config, "GATE_PICS_MAX", 5)
    monkeypatch.setattr(config, "LESSONS_MAX", 4)
    for k in range(6):
        p = os.path.join(paths.maps(), f"cloud_2026102{k}_000000.ply")
        _w(p)
        os.utime(p, (now - 100 + k, now - 100 + k))
    for k in range(8):
        p = os.path.join(paths.learning(), "Gate Pictures", "2026-10-24 10-00-00", f"g{k}.jpg")
        _w(p)
        os.utime(p, (now - 100 + k, now - 100 + k))
    _w(os.path.join(paths.learning(), "lessons.jsonl"), "".join(json.dumps({"n": k}) + "\n" for k in range(10)))
    freed, n = digest.trim(current=current, now=now, log=lambda m: None)
    assert n > 0
    assert not os.path.exists(old) and not os.path.exists(empty)        # too old / nothing flown
    assert os.path.exists(recent) and os.path.exists(current)
    assert not os.path.exists(os.path.join(built, "images"))             # used for the model -> gone
    assert os.path.exists(os.path.join(built, "model_3d.ply")) and os.path.exists(os.path.join(unbuilt, "images"))
    for keep in ("learned.json",):
        assert os.path.exists(os.path.join(paths.learning(), keep))
    assert os.path.exists(os.path.join(paths.race_results(), "race_results.csv"))
    assert os.path.exists(os.path.join(paths.maps(), "venue_real.npz"))
    assert os.path.exists(os.path.join(paths.maps(), "model 2026-10-24 09-14-00.ply"))
    clouds = sorted(f for f in os.listdir(paths.maps()) if f.startswith("cloud_"))
    assert clouds == ["cloud_20261023_000000.ply", "cloud_20261024_000000.ply", "cloud_20261025_000000.ply"]
    assert len(os.listdir(os.path.join(paths.learning(), "Gate Pictures", "2026-10-24 10-00-00"))) == 5
    lines = open(os.path.join(paths.learning(), "lessons.jsonl"), encoding="utf-8").read().splitlines()
    assert [json.loads(x)["n"] for x in lines] == [6, 7, 8, 9]          # newest kept


def test_flight_kind_recorded_and_card_drawn():
    import numpy as np
    import run_simulations as rs
    from tello_core import hud, sim
    from tello_core.controllers import ManualBrain
    from types import SimpleNamespace
    ep = rs.Episode(sim.scene_race_demo(np.random.default_rng(1)), {"MANUAL": ManualBrain()}, "MANUAL", 1)
    ep.op.cmd("takeoff", 0.5)
    ep.run(6.0)
    assert ep.core.flight_kind == "fly" and ep.core.takeoff_wall > 0
    img = np.zeros((720, 960, 3), np.uint8)
    core = SimpleNamespace(learned_card=(["stick delay 0.48 s", "(not its own code)"], time.time() + 5))
    hud.learned_card(img, core)
    assert img[60:120, 500:950].any()                           # drawn top right
    blank = np.zeros_like(img)
    hud.learned_card(blank, SimpleNamespace(learned_card=(["x"], time.time() - 1)))
    assert not blank.any()                                      # gone after its time


def test_landing_runs_the_digest_and_shows_the_card():
    from types import SimpleNamespace
    from tello_core.runtime import LiveSession
    cur = _session(time.strftime("%Y-%m-%d %H-%M-%S") + " sim")
    old = _session("2020-01-01 10-00-00 sim")
    _w(os.path.join(paths.learning(), "learned.json"), json.dumps({"sim": {"lag_s": 0.11, "flights": 2}}))
    fl = SimpleNamespace(csv_path=os.path.join(cur, "flight_log.csv"), ev_path=os.path.join(cur, "flight_log_events.txt"),
                         flush=lambda: None)
    sess = SimpleNamespace(readout=SimpleNamespace(flightlog=fl), drone=SimpleNamespace(is_sim=True))
    core = SimpleNamespace(takeoff_wall=time.time() - 60, flight_kind="map", card_extra=["room model building"])
    logs = []
    LiveSession._report_async(sess, logs.append, core)
    t0 = time.time()
    while getattr(core, "learned_card", None) is None and time.time() - t0 < 20:
        time.sleep(0.1)
    lines = core.learned_card[0]
    assert any("0.11 s" in ln for ln in lines) and any("room model" in ln for ln in lines)
    assert not os.path.exists(old) and os.path.exists(cur)       # the old session trimmed, this one kept
    assert any("WHAT I LEARNED" in m for m in logs)


def test_read_only_folders_are_removed_too():
    import stat
    d = os.path.join(paths.flights(), "2020-01-01 00-00-00 sim")
    _w(os.path.join(d, "flight_log.csv"))
    ro = os.path.join(d, "flight_log_people")
    os.makedirs(ro)
    os.chmod(ro, stat.S_IREAD)                                   # 10-26: 'Access is denied' on these
    freed, n = digest.trim(log=lambda m: None)
    assert not os.path.exists(d) and n >= 1


class _FakeTello:
    def __init__(self, *replies):
        self.replies, self.sent = list(replies), []

    def send_command_with_return(self, cmd, timeout=7):
        self.sent.append((cmd, timeout))
        r = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(r, Exception):
            raise r
        return r


def test_connect_check_goes_through_djitellopys_own_socket():
    """10-27: the quick check sent from a spare port never heard the Tello (it replies to UDP 8889) -> 'no Tello'
    while connected. It must ask through djitellopy, retry, and give up within ~6 s."""
    from tello_core.drone import RealDrone
    d = object.__new__(RealDrone)
    d.tello = _FakeTello("ok")
    assert d._answers() is True and d.tello.sent == [("command", 2)]
    silent = "Aborting command 'command'. Did not receive a response after 2 seconds"
    d.tello = _FakeTello(silent)
    assert d._answers() is False and len(d.tello.sent) == 3
    d.tello = _FakeTello(OSError("network unreachable"))
    assert d._answers() is False
    d.tello = _FakeTello(silent, "ok")                           # answers on the second try
    assert d._answers() is True


def test_closing_never_waits_on_a_silent_drone():
    """10-27: closing the window with the drone gone quiet hung in djitellopy's streamoff() / end() retries (4 x 7 s
    each) and left the app running unseen. close() must only fire-and-forget and stop the video reader."""
    import threading
    from tello_core.drone import RealDrone

    class Silent:
        background_frame_read = None
        sent = []

        def send_command_without_return(self, c):
            self.sent.append(c)

        def streamoff(self):
            raise AssertionError("blocking streamoff() used")

        def end(self):
            raise AssertionError("blocking end() used")

    d = object.__new__(RealDrone)
    d.tello, d._stop = Silent(), threading.Event()
    t0 = time.time()
    d.close()
    assert time.time() - t0 < 0.5 and "streamoff" in d.tello.sent and d._stop.is_set()


def test_binary_first_reply_means_the_drone_is_there():
    """10-27 evening, FCTello001: the first reply was a binary 0xCC packet -> djitellopy 'response decode error'.
    Only the drone's own address reaches that queue, so it IS there - connect, don't say 'no Tello'."""
    from tello_core.drone import RealDrone
    d = object.__new__(RealDrone)
    d.tello = _FakeTello("response decode error")
    assert d._answers() is True


def test_never_outside_data(tmp_path):
    outside = tmp_path / "elsewhere.txt"
    outside.write_text("keep me")
    freed = [0, 0]
    digest._remove(str(outside), "test", freed, lambda m: None)
    assert outside.exists() and freed == [0, 0]


def test_card_says_what_it_learned():
    _w(os.path.join(paths.learning(), "learned.json"),
       json.dumps({"real": {"lag_s": 0.478, "flights": 8}, "gate_size": {"flights": [57.2]}}))
    since = time.time() - 300
    race = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(since + 30))
    _w(os.path.join(paths.learning(), "lessons.jsonl"),
       json.dumps({"kind": "contact", "race": "2026-01-01 00:00:00"}) + "\n" + json.dumps({"kind": "crash", "race": race})
       + "\n")
    lines = digest.card("race", since, sim=False, extra=["room model building"], freed=380e6)
    text = " | ".join(lines)
    assert "0.48 s" in text and "57 cm" in text and "1 mistake" in text and "380 MB" in text
    assert "not its own code" in lines[-1]
