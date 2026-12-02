"""Battery swap without restarting: on the ground the app keeps knocking ('command'), points the Wi-Fi back at the
TELLO network if Windows wandered off, and restarts the video once the drone talks again - never while flying."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tello_core import config  # noqa: E402
from tello_core.relink import Relink  # noqa: E402


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def make(wifi_now):
    sent, joined, back, clock = [], [], [], Clock()
    r = Relink(send=sent.append, wifi=lambda: wifi_now[0], join=joined.append, on_back=lambda: back.append(1),
               log=lambda m: None, clock=clock)
    return r, sent, joined, back, clock


def test_battery_swap_on_the_ground():
    wifi = ["TELLO-5A1B2C"]
    r, sent, joined, back, clock = make(wifi)
    assert r.remember_wifi() == "TELLO-5A1B2C"
    assert r.step(0.1, False) == "ok"
    wifi[0] = "HomeWiFi"                                        # Tello off -> Windows hops to the home network
    for k in range(12):
        clock.t = k * 1.0
        assert r.step(config.RELINK_AFTER_S + 1 + k, False) == "reconnecting"
    assert sent.count("command") >= 10                          # knocking every second
    assert joined and joined[0] == "TELLO-5A1B2C"               # pointed back at the drone's Wi-Fi
    assert r.step(0.2, False) == "ok" and back == [1]           # it talks again -> video restarted once
    assert r.swaps == 1


def test_never_while_flying_and_not_for_a_blip():
    r, sent, joined, back, clock = make(["TELLO-5A1B2C"])
    r.remember_wifi()
    assert r.step(config.RELINK_AFTER_S + 5, True) == "ok"      # flying: the safety monitor's job
    assert r.step(config.LINK_LOST_S + 0.2, False) == "ok"      # a short blip: nothing yet
    assert not sent and not joined


def test_no_wifi_juggling_when_not_on_a_tello_network():
    r, sent, joined, back, clock = make(["RouterNet"])          # swarm / router mode: leave the Wi-Fi alone
    assert r.remember_wifi() is None
    for k in range(10):
        clock.t = k * 1.0
        r.step(config.RELINK_AFTER_S + 1, False)
    assert sent and not joined
