"""Terminal readout (live dashboard with `rich`, or plain lines) + CSV flight log."""

import csv
import os
import sys
import threading
import time
from datetime import datetime

from . import config
from .units import temp as _temp


class FlightLog:
    FIELDS = ["t", "app", "status", "flying", "busy", "bat", "h", "tof", "pitch", "roll", "yaw",
              "vgx", "vgy", "vgz", "temph", "x", "y", "home_dist", "home_brg", "lr", "fb", "ud", "yw",
              "gesture", "target", "target_id", "target_dist", "warnings"]

    def __init__(self, app, kind=None):
        # one folder per session: DATA/Flights/<date time> real|sim/flight_log.csv (+ events, reports, charts ...)
        from . import paths
        base = os.path.join(paths.new_flight_dir(kind), "flight_log")
        self.csv_path = base + ".csv"
        self.ev_path = base + "_events.txt"
        self._f = open(self.csv_path, "w", newline="")
        self._w = csv.writer(self._f)
        self._w.writerow(self.FIELDS)
        self._ev = open(self.ev_path, "w", encoding="utf-8")
        self._lock = threading.Lock()
        self._n = 0

    def row(self, t, app, status, st, odom, rc, gesture, target, tdist, warns):
        with self._lock:
            self._w.writerow([
                round(t, 3), app, status, int(st.is_flying), st.busy, st.battery, st.height, st.tof,
                st.pitch, st.roll, st.yaw, st.vgx, st.vgy, st.vgz, st.temph,
                round(odom.x), round(odom.y), round(odom.distance), round(odom.home_bearing_rel),
                *rc, getattr(gesture, "value", gesture),
                target.cls if target else "", target.track_id if target else "",
                round(tdist) if tdist else "", "|".join(warns)])
            self._n += 1
            if self._n % 30 == 0:
                self._f.flush()

    def flush(self):
        with self._lock:
            self._f.flush()
            self._ev.flush()

    def event(self, msg):
        with self._lock:
            if self._ev.closed:                  # the background flight report can log after the app closed the log
                return
            self._ev.write(f"{datetime.now().strftime('%H:%M:%S.%f')[:-3]} {msg}\n")
            self._ev.flush()

    def close(self):
        with self._lock:
            self._f.close()
            self._ev.close()


class Readout:
    def __init__(self, app, plain=False):
        self.app = app
        self._last = 0.0
        self.rich = None
        self.live = None
        self.flightlog = None
        if not plain:
            try:
                from rich.console import Console
                c = Console()
                if c.is_terminal:
                    self.rich = c
            except Exception:
                pass

    def start(self):
        if self.rich:
            from rich.live import Live
            self.live = Live(self._render({}), console=self.rich, refresh_per_second=4, transient=False)
            self.live.start()

    def event(self, msg, style=None):
        if self.flightlog:
            self.flightlog.event(msg)
        stamp = datetime.now().strftime("%H:%M:%S")
        if self.rich:
            if style is None:
                low = msg.lower()
                style = ("bold red" if any(k in low for k in ("emergency", "safety", "fail", "error", "lost", "kill"))
                         else "yellow" if any(k in low for k in ("land", "takeoff", "gesture", "locked", "abort"))
                         else "cyan")
            self.rich.print(f"[dim]{stamp}[/dim] [{style}]{_esc(msg)}[/{style}]")
        else:
            print(f"{stamp} {msg}", flush=True)

    def update(self, info):
        now = time.time()
        if now - self._last < (0.25 if self.rich else 1.0):
            return
        self._last = now
        if self.live:
            self.live.update(self._render(info))
        elif info:
            st, o = info["state"], info["odom"]
            sys.stdout.write(
                f"\r[{info['status'][:28]:28}] BAT {st.battery:3.0f}% ALT {st.height:4.0f}cm "
                f"HOME {o.distance / 100:4.1f}m SPD {o.speed:4.0f} RC {info['rc']} "
                f"G:{getattr(info.get('gesture_raw'), 'value', '-'):10} {' | '.join(info.get('warnings', []))[:40]}   ")
            sys.stdout.flush()

    def _render(self, info):
        from rich.table import Table
        t = Table(title=f"[bold]{self.app}[/bold]  (Ctrl+C = land & quit)", expand=False, show_header=False,
                  border_style="green")
        t.add_column(style="bold cyan", width=12)
        t.add_column(width=40)
        t.add_column(style="bold cyan", width=12)
        t.add_column(width=34)
        if not info:
            t.add_row("status", "starting...", "", "")
            return t
        st, o = info["state"], info["odom"]
        bat_style = "green" if st.battery > config.LOW_BATTERY_WARN else ("yellow" if st.battery > config.CRITICAL_BATTERY_LAND else "bold red")
        fps = " ".join(f"{k}:{v:.0f}" for k, v in info.get("fps", {}).items())
        tgt = info.get("target")
        td = info.get("target_dist")
        t.add_row("STATUS", f"[bold]{_esc(info['status'])}[/bold]", "BATTERY", f"[{bat_style}]{st.battery:.0f}%[/{bat_style}]  temp {_temp(st.temph)}")
        t.add_row("FLIGHT", f"{'FLYING' if st.is_flying else 'LANDED'} {st.busy}  FM:{info.get('flight_mode', '-')}",
                  "LINK", f"{'OK' if st.link_age < config.LINK_LOST_S else '[red]LOST[/red]'} age {st.link_age:.1f}s snr {st.wifi_snr}")
        t.add_row("ALTITUDE", f"h {st.height:.0f}cm  tof {st.tof:.0f}cm  baro {st.baro}",
                  "ATTITUDE", f"P{st.pitch:+.0f} R{st.roll:+.0f} Y{st.yaw:+.0f}")
        t.add_row("HOME", f"{o.distance / 100:.2f}m  brg {o.home_bearing_rel:+.0f}deg  x{o.x:+.0f} y{o.y:+.0f}",
                  "SPEED", f"{o.speed:.0f}cm/s  vz {-st.vgz * config.VEL_SCALE_TO_CMS:+.0f}")
        t.add_row("RC OUT", str(info.get("rc")), "INPUT", f"{info.get('input', '-')}")
        cand, prog = info.get("gesture_prog", (None, 0))
        t.add_row("GESTURE", f"{getattr(info.get('gesture_raw'), 'value', '-')} (hold {getattr(cand, 'value', '-')} {prog * 100:.0f}%)",
                  "LAST CMD", _esc(str(info.get("last_cmd", "-"))))
        t.add_row("TARGET", f"{tgt.cls} #{tgt.track_id} {td / 100:.2f}m" if tgt and td else (f"{tgt.cls} #{tgt.track_id}" if tgt else "-"),
                  "FPS", fps)
        w = info.get("warnings", [])
        t.add_row("WARNINGS", "[bold red]" + _esc(" | ".join(w)) + "[/bold red]" if w else "[green]none[/green]",
                  "WEB", _esc(info.get("web_url") or "-"))
        return t

    def stop(self):
        if self.live:
            self.live.stop()
        if not self.rich:
            print()


def _esc(s):
    return str(s).replace("[", "\\[")
