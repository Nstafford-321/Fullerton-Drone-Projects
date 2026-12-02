"""Stick inputs: keyboard (held keys via pynput), Xbox-style gamepad (pygame), web/phone.

Discrete commands (takeoff, land, kill...) come from the OpenCV window's
waitKey in runtime.py. pynput is used only for HELD keys (smooth manual
flying) and only while the OSD window is the foreground window, so typing
in another app can never move the drone.
"""

import ctypes
import os
import threading
import time

from . import config

os.environ.setdefault("SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS", "1")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")


def foreground_title():
    try:
        user32 = ctypes.windll.user32
        hwnd = user32.GetForegroundWindow()
        n = user32.GetWindowTextLengthW(hwnd)
        buf = ctypes.create_unicode_buffer(n + 1)
        user32.GetWindowTextW(hwnd, buf, n + 1)
        return buf.value
    except Exception:
        return ""


class KeyboardSticks:
    """Mode 2 (default, config.KEYBOARD_LAYOUT): W/S throttle, A/D yaw (left stick); arrows up/down pitch,
    left/right roll (right stick). Ramped for smoothness."""

    def __init__(self, window_title):
        self.window_title = window_title
        self.held = set()
        self.ok = False
        self._lock = threading.Lock()
        self.axes = {"roll": 0.0, "pitch": 0.0, "throttle": 0.0, "yaw": 0.0}
        self.last_active = 0.0
        self.boost = False

    def start(self):
        try:
            from pynput import keyboard
        except Exception:
            return
        K = keyboard.Key
        names = {K.up: "up", K.down: "down", K.left: "left", K.right: "right",
                 K.shift: "shift", K.shift_l: "shift", K.shift_r: "shift"}

        def norm(k):
            if k in names:
                return names[k]
            ch = getattr(k, "char", None)
            return ch.lower() if ch else None

        def press(k):
            n = norm(k)
            if n:
                with self._lock:
                    self.held.add(n)

        def release(k):
            n = norm(k)
            if n:
                with self._lock:
                    self.held.discard(n)

        lst = keyboard.Listener(on_press=press, on_release=release)
        lst.daemon = True
        lst.start()
        self.ok = True

    def update(self, dt):
        focused = self.window_title in foreground_title()
        with self._lock:
            held = set(self.held) if focused else set()
        if config.KEYBOARD_LAYOUT == "MODE2":
            # Mode 2, like a transmitter: LEFT hand = left stick (W/S throttle, A/D yaw),
            # RIGHT hand = right stick (arrows: up/down pitch, left/right roll)
            target = {
                "throttle": ("w" in held) - ("s" in held),
                "yaw": ("d" in held) - ("a" in held),
                "pitch": ("up" in held) - ("down" in held),
                "roll": ("right" in held) - ("left" in held),
            }
        else:                                          # old layout: WASD pitch/roll, arrows throttle/yaw
            target = {
                "pitch": ("w" in held) - ("s" in held),
                "roll": ("d" in held) - ("a" in held),
                "throttle": ("up" in held) - ("down" in held),
                "yaw": ("right" in held) - ("left" in held),
            }
        self.boost = "shift" in held
        step = config.KEYBOARD_RAMP * dt
        for k, tv in target.items():
            v = self.axes[k]
            if tv == 0:
                v = 0.0 if abs(v) < step * 2 else v - step * 2 * (1 if v > 0 else -1)
            else:
                v = max(-1.0, min(1.0, v + step * tv)) if v * tv >= 0 else tv * step
            self.axes[k] = v
        if any(abs(v) > 0.05 for v in self.axes.values()):
            self.last_active = time.time()
        # 10-08: a held key = FULL stick (the old 70 % cut without SHIFT kept the drone from its max pitch / speed)
        return dict(self.axes)


class GamepadSticks:
    """PS4 DualShock 4 / PS5 DualSense / Xbox / Switch Pro - any controller SDL knows (USB or Bluetooth),
    read through SDL's GameController layer so every brand has the same layout. Mode 2:

      Left stick  yaw / throttle          Right stick  roll / pitch        R2 (hold)  full rates (boost)
      Cross / A     landed: TAKEOFF · flying: GO / FOLLOW the locked target   Circle / B  LAND   L1 + R1  KILL
      D-pad left / right   previous / next target (follow + lock-on, also re-locks while approaching)
      Square / X    MANUAL: flip (right-stick direction) · other modes: TAG     R2 + Square: RAM (objects only)
      Triangle / Y  MANUAL: flight mode · other modes: TOUCH
      R3 (click)    GO  (follow the acquired person / lock + go / start race)
      L3 (click)    CANCEL everything (hover, release)   Share / Back  HOVER / abort   Options / Start  RTH
      PS / Guide    next mode               D-pad: manual = flips F/B/L/R; follow = distance +/- and
                                            switch person; lock-on = select / action; gates = speed +/-
    Pairing a DS4 over Bluetooth: hold SHARE + PS until the light bar flashes, then add it in Windows
    Bluetooth settings (or just plug in the USB cable)."""

    def __init__(self, log=print):
        self.log = log
        self.js = None               # joystick-API fallback
        self.gc = None               # GameController (preferred)
        self.name = ""
        self.axes = {"roll": 0.0, "pitch": 0.0, "throttle": 0.0, "yaw": 0.0}
        self.last_active = 0.0
        self._prev = {}
        self.events = []
        self.boost = False
        self._next_scan = 0.0
        self._mute = {}              # clicked stick -> muted until this time
        self.pg = None

    def start(self):
        try:
            import pygame
            pygame.init()
            pygame.joystick.init()
            self.pg = pygame
            try:
                from pygame._sdl2 import controller as gcmod
                gcmod.init()
                self._gcmod = gcmod
            except Exception:
                self._gcmod = None
            self._scan()
        except Exception as e:
            self.log(f"[input] no gamepad support ({e})")

    def _scan(self):
        pg = self.pg
        if pg is None:
            return
        try:
            pg.event.pump()
            if self._gcmod is not None:
                for i in range(self._gcmod.get_count()):
                    if self._gcmod.is_controller(i):
                        self.gc = self._gcmod.Controller(i)
                        try:
                            self.name = pg.joystick.Joystick(i).get_name() or "controller"
                        except Exception:
                            self.name = getattr(self.gc, "name", "") or "controller"
                        self.log(f"[input] controller connected: {self.name}")
                        self.rumble(0.4, 0.4, 250)
                        return
            if pg.joystick.get_count() > 0:
                self.js = pg.joystick.Joystick(0)
                self.js.init()
                self.name = self.js.get_name()
                self.log(f"[input] gamepad (raw joystick): {self.name}")
        except Exception:
            pass

    @property
    def connected(self):
        return self.gc is not None or self.js is not None

    def power(self):
        """The controller's battery: 'full' / 'medium' / 'low' / 'empty' / 'wired' / 'unknown' (SDL; read every 5 s),
        or None when no controller is connected - for the hub's controller chip."""
        if not self.connected or self.pg is None:
            return None
        now = time.time()
        if now >= getattr(self, "_power_t", 0.0):
            self._power_t = now + 5.0
            try:
                js = self.js or self.pg.joystick.Joystick(0)
                self._power = str(js.get_power_level())
            except Exception:
                self._power = "unknown"
        return getattr(self, "_power", "unknown")

    def rumble(self, low=0.5, high=0.5, ms=200):
        try:
            if self.gc is not None:
                self.gc.rumble(low, high, ms)
            elif self.js is not None:
                self.js.rumble(low, high, ms)
        except Exception:
            pass

    @staticmethod
    def _dz(v, dz=0.08):
        return 0.0 if abs(v) < dz else (v - dz * (1 if v > 0 else -1)) / (1 - dz)

    def update(self, dt):
        now = time.time()
        if not self.connected:
            if now >= self._next_scan:                       # hot-plug: controller paired after start-up
                self._next_scan = now + 2.0
                self._scan()
            return dict(self.axes)
        try:
            self.pg.event.pump()
            if self.gc is not None:
                pg, c = self.pg, self.gc
                ax = lambda a: c.get_axis(a) / 32767.0
                self.axes = {"yaw": self._dz(ax(pg.CONTROLLER_AXIS_LEFTX)), "throttle": -self._dz(ax(pg.CONTROLLER_AXIS_LEFTY)),
                             "roll": self._dz(ax(pg.CONTROLLER_AXIS_RIGHTX)), "pitch": -self._dz(ax(pg.CONTROLLER_AXIS_RIGHTY))}
                self.boost = ax(pg.CONTROLLER_AXIS_TRIGGERRIGHT) > 0.5
                B = {n: c.get_button(getattr(pg, "CONTROLLER_BUTTON_" + n)) for n in
                     ("A", "B", "X", "Y", "BACK", "GUIDE", "START", "LEFTSTICK", "RIGHTSTICK", "LEFTSHOULDER",
                      "RIGHTSHOULDER", "DPAD_UP", "DPAD_DOWN", "DPAD_LEFT", "DPAD_RIGHT")}
                B["L2"] = ax(pg.CONTROLLER_AXIS_TRIGGERLEFT) > 0.6
            else:
                js = self.js
                a = [js.get_axis(i) for i in range(min(4, js.get_numaxes()))] + [0.0] * 4
                self.axes = {"yaw": self._dz(a[0]), "throttle": -self._dz(a[1]), "roll": self._dz(a[2]), "pitch": -self._dz(a[3])}
                raw = {i: js.get_button(i) for i in range(js.get_numbuttons())}
                hat = js.get_hat(0) if js.get_numhats() else (0, 0)
                B = {"A": raw.get(0), "B": raw.get(1), "X": raw.get(2), "Y": raw.get(3), "LEFTSHOULDER": raw.get(4),
                     "RIGHTSHOULDER": raw.get(5), "BACK": raw.get(6), "START": raw.get(7), "LEFTSTICK": raw.get(8),
                     "RIGHTSTICK": raw.get(9), "GUIDE": raw.get(10), "DPAD_UP": hat[1] > 0, "DPAD_DOWN": hat[1] < 0,
                     "DPAD_LEFT": hat[0] < 0, "DPAD_RIGHT": hat[0] > 0}
            pressed = lambda n: B.get(n) and not self._prev.get(n)
            # clicking a stick (R3 = GO, L3 = CANCEL) always nudges it - that nudge used to read as MANUAL
            # OVERRIDE and cancel the lock-on the GO had just started. Mute a clicked stick until 0.6 s after
            # the click is released.
            for btn, keys in (("RIGHTSTICK", ("roll", "pitch")), ("LEFTSTICK", ("yaw", "throttle"))):
                if B.get(btn):
                    self._mute[btn] = now + 0.6
                if now < self._mute.get(btn, 0.0):
                    for k in keys:
                        self.axes[k] = 0.0
            if B.get("LEFTSHOULDER") and B.get("RIGHTSHOULDER") and not (
                    self._prev.get("LEFTSHOULDER") and self._prev.get("RIGHTSHOULDER")):
                self.events.append("kill")
                self.rumble(1.0, 1.0, 600)
            # Square / Triangle: MANUAL = flip / flight mode; every other mode = TAG / TOUCH (R2 + Square = RAM)
            if pressed("X"):
                self.events.append("padbtn:ram" if self.boost else "padbtn:square")
                self.rumble(0.3, 0.3, 120)
            if pressed("Y"):
                self.events.append("padbtn:triangle")
                self.rumble(0.3, 0.3, 120)
            for n, cmd in (("A", "padbtn:cross"), ("B", "land"), ("BACK", "hover"),
                           ("START", "rth"), ("GUIDE", "brain:NEXT"), ("RIGHTSTICK", "go"), ("LEFTSTICK", "do:cancel"),
                           ("DPAD_UP", "pad:up"), ("DPAD_DOWN", "pad:down"), ("DPAD_LEFT", "pad:left"),
                           ("DPAD_RIGHT", "pad:right"), ("L2", "speed:NEXT")):
                if pressed(n):
                    self.events.append(cmd)
            self._prev = B
        except Exception:
            self.gc = self.js = None                         # unplugged -> rescan
            self.log("[input] controller disconnected")
        if any(abs(v) > 0.05 for v in self.axes.values()):
            self.last_active = time.time()
        # 10-08: full stick = full rate (no R2 needed - the 0.8 cut stopped the drone reaching its max tilt);
        # R2 still marks "boost" for anything that wants it
        return dict(self.axes)

    def pop_events(self):
        ev, self.events = self.events, []
        return ev


class InputMux:
    """Most recently active stick source wins."""

    def __init__(self, keyboard=None, gamepad=None, web=None):
        self.sources = {"keys": keyboard, "pad": gamepad, "web": web}
        self.active = "-"

    def update(self, dt):
        best, best_t, best_axes = None, 0.0, None
        for name, src in self.sources.items():
            if src is None:
                continue
            axes = src.update(dt)
            if src.last_active > best_t and time.time() - src.last_active < 0.4:
                best, best_t, best_axes = name, src.last_active, axes
        self.active = best or "-"
        return best_axes or {"roll": 0.0, "pitch": 0.0, "throttle": 0.0, "yaw": 0.0}
