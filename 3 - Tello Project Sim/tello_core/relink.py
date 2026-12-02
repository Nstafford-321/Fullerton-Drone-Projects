"""Battery swap without restarting the app: when the Tello goes quiet ON THE GROUND (switched off for a new battery,
out of range) the app keeps running and keeps knocking - 'command' every second, the laptop's Wi-Fi pointed back at
the TELLO network if Windows wandered off to another one - and the moment the drone answers, the video comes back.
Never while flying (a Tello that loses the link in the air lands itself; the safety monitor handles that).
"""
import time

from . import config


class Relink:
    """step() once a second from the drone's watchdog thread. status: 'ok' | 'reconnecting'.
    send(cmd): fire-and-forget SDK command; wifi(): (ssid or None) the laptop is on now; join(profile): rejoin it;
    on_back(): called once when the drone talks again (streamon, video, pads)."""

    def __init__(self, send, wifi=None, join=None, on_back=None, log=print, clock=time.monotonic):
        self.send, self.wifi, self.join, self.on_back, self.log, self.clock = send, wifi, join, on_back, log, clock
        self.status = "ok"
        self.home = None                 # the drone's Wi-Fi (SSID) the laptop was on when it connected
        self._knock = self._join_t = -99.0
        self.swaps = 0

    def remember_wifi(self):
        try:
            ssid = self.wifi() if self.wifi else None
        except Exception:
            ssid = None
        from .swarm_wifi import is_drone_ssid
        self.home = ssid if is_drone_ssid(ssid) else None
        return self.home

    def step(self, link_age, flying):
        now = self.clock()
        if link_age <= config.LINK_LOST_S:
            if self.status == "reconnecting":
                self.status = "ok"
                self.swaps += 1
                self.log("[link] the Tello is back - video restarting, ready to fly (fresh home at take-off)")
                if self.on_back:
                    try:
                        self.on_back()
                    except Exception as e:
                        self.log(f"[link] restart after reconnect: {e}")
            return self.status
        if flying or link_age < config.RELINK_AFTER_S:
            return self.status
        if self.status != "reconnecting":
            self.status = "reconnecting"
            self.log("[link] no Tello - waiting for it (battery swap? switch it on) - the app keeps running")
        if now - self._knock >= config.RELINK_KNOCK_S:          # a powered-up Tello only talks after 'command'
            self._knock = now
            try:
                self.send("command")
            except Exception:
                pass
        if self.home and self.join and self.wifi and now - self._join_t >= config.RELINK_WIFI_S:
            self._join_t = now
            try:
                cur = self.wifi()
            except Exception:
                cur = None
            if cur != self.home:                                # Windows hopped to another network meanwhile
                self.log(f"[link] Wi-Fi is on {cur or 'nothing'} - rejoining {self.home}")
                try:
                    self.join(self.home)
                except Exception as e:
                    self.log(f"[link] couldn't rejoin {self.home}: {e}")
        return self.status
