"""FPV-style stick shaping on top of the Tello's (always self-levelling) controller.

The Tello's flight controller cannot be put in a real rate/acro mode over the
SDK. These modes change how the sticks FEEL:

  ANGLE   - 50% rates, soft expo, centred sticks = stop. Beginner / indoor.
  HORIZON - 80% rates, flips allowed at full stick deflection + flip button.
  ACRO*   - 100% rates, no expo, MOMENTUM: sticks accelerate the drone and it
            keeps drifting when you let go (like an acro quad that doesn't
            self-level its velocity). Counter-steer or air-brake (B) to stop.
            Flip button flips any time.  (*emulated)
"""

import math

from . import config

MODES = ["ANGLE", "HORIZON", "ACRO"]
DEADBAND = 0.04


def bf_curve(x, super_rate, expo):
    """Betaflight-style curve normalised so full stick -> 1.0."""
    def raw(v):
        av = abs(v)
        v = v * av ** 3 * expo + v * (1 - expo)
        return v / (1 - min(abs(v), 0.99) * super_rate)
    full = raw(1.0)
    return max(-1.0, min(1.0, raw(x) / full))


def deadband(x, db=DEADBAND):
    if abs(x) < db:
        return 0.0
    return math.copysign((abs(x) - db) / (1 - db), x)


class StickProcessor:
    def __init__(self, mode="ANGLE"):
        self.mode = mode
        self.mom_lr = 0.0
        self.mom_fb = 0.0
        self.speed_scale = 1.0       # global speed mode (SLOW / NORMAL / FAST) multiplies the rate ceiling

    def set_mode(self, mode):
        if mode in MODES:
            self.mode = mode
            self.air_brake()

    def cycle(self):
        self.set_mode(MODES[(MODES.index(self.mode) + 1) % len(MODES)])

    def air_brake(self):
        self.mom_lr = self.mom_fb = 0.0

    @property
    def flips_allowed(self):
        return self.mode in ("HORIZON", "ACRO")

    def process(self, sticks, dt):
        """sticks: dict roll, pitch, throttle, yaw in -1..1 -> rc (lr, fb, ud, yaw)."""
        _, super_rate, expo, max_rc = config.FPV_RATES[self.mode]
        max_rc = max_rc * self.speed_scale
        roll = bf_curve(deadband(sticks.get("roll", 0)), super_rate, expo)
        pitch = bf_curve(deadband(sticks.get("pitch", 0)), super_rate, expo)
        yaw = bf_curve(deadband(sticks.get("yaw", 0)), super_rate, expo)
        thr = deadband(sticks.get("throttle", 0))

        if self.mode == "ACRO":
            k = config.ACRO_ACCEL * 100 * dt
            drag = math.exp(-config.ACRO_DRAG * dt)
            self.mom_lr = max(-max_rc, min(max_rc, (self.mom_lr + roll * k) * drag))
            self.mom_fb = max(-max_rc, min(max_rc, (self.mom_fb + pitch * k) * drag))
            lr, fb = self.mom_lr, self.mom_fb
        else:
            lr, fb = roll * max_rc, pitch * max_rc
        return (int(round(lr)), int(round(fb)), int(round(thr * max_rc)), int(round(yaw * max_rc)))

    def flip_direction(self, sticks):
        """Direction from the right stick, or None if a flip isn't allowed now."""
        if not self.flips_allowed:
            return None
        r, p = sticks.get("roll", 0), sticks.get("pitch", 0)
        if self.mode == "HORIZON" and max(abs(r), abs(p)) < 0.85:
            return None          # horizon: flip only at (near) full deflection
        if abs(r) < 0.3 and abs(p) < 0.3:
            return "f"
        if abs(r) > abs(p):
            return "r" if r > 0 else "l"
        return "f" if p > 0 else "b"
