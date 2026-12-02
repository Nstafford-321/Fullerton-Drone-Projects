"""Dead-reckoning position relative to the takeoff point (no GPS on a Tello).

Integrates the Tello's velocity telemetry (vgx/vgy) or, as a fallback, the
commanded rc velocities. Expect drift of roughly 5-15% of distance flown.
Frame: x forward along the takeoff heading, y to the right, z up (cm).

Many Tellos report vgx/vgy = 0 indoors (poor floor texture for the downward
camera, or the dm/s quantisation hides slow motion). `vel_live` tracks whether
the telemetry is actually reporting motion; when it isn't, odometry integrates
the commanded sticks instead and anything that needs MEASURED motion (the
blocked-motion guard, speed learning) must not trust `speed`.
"""

import math

from . import config


def wrap180(a):
    return (a + 180.0) % 360.0 - 180.0


class Odometry:
    def __init__(self):
        self.vel_live = None          # None = unknown yet, True = telemetry reports motion, False = dead
        self._cmd_motion_s = 0.0
        self.on_nudge = None          # (dx, dy) -> None: the state estimator follows map corrections (config.EST_FLY)
        self.reset(0.0)

    def reset(self, yaw_now):
        self.epoch = getattr(self, "epoch", -1) + 1      # changes on every takeoff (maps tied to it reset)
        self.x = 0.0
        self.y = 0.0
        self.z = 0.0
        self.yaw0 = config.YAW_SIGN * yaw_now
        self.heading = 0.0
        self.speed = 0.0
        self.vx = self.vy = 0.0
        self.travelled = 0.0
        self.max_dist = 0.0
        self.trail = []
        self.var = 4.0                # position variance per axis (cm^2): starts ~2 cm (on the take-off spot)
        self.fixes = 0                # absolute fixes accepted this flight (fiducials, pads, ...)
        self.last_fix = None          # (source, t)
        self.cal = None               # take-off calibration in progress: {"t0", "yaw", "vgx", "vgy", "floor"}
        self.cal_result = getattr(self, "cal_result", None)
        self.vel_bias = (0.0, 0.0)    # vgx / vgy reading while holding still (telemetry units), subtracted
        self.floor_off = None         # ToF - baro height at the hover (cm): floor height when the ToF is out of range

    # ------------------------------------------------ take-off calibration
    @property
    def calibrating(self):
        return self.cal is not None

    def start_cal(self, t):
        """Airborne: hold still for TAKEOFF_CAL_S and lock in the home pose (FlightCore holds the sticks at zero)."""
        self.cal = {"t0": t, "yaw": [], "vgx": [], "vgy": [], "floor": []}

    def cal_sample(self, state, t):
        """One tick of the calibration hover. Returns True when it just finished (finish_cal ran)."""
        c = self.cal
        if c is None:
            return False
        if not state.busy:
            c["yaw"].append(float(state.yaw))
            c["vgx"].append(float(state.vgx))
            c["vgy"].append(float(state.vgy))
            if 20 <= state.tof <= 300:
                c["floor"].append(float(state.tof) - float(state.height))
        if t - c["t0"] >= config.TAKEOFF_CAL_S:
            self.finish_cal()
            return True
        return False

    def cancel_cal(self):
        self.cal = None

    def finish_cal(self):
        """Home pose from the whole hover, not one sample at the take-off instant: the reference heading = circular
        mean of the yaw readings (one noisy reading rotated the whole return path - 3 deg = 30 cm off at 6 m), the
        velocity telemetry's bias while still, the floor offset; home = here."""
        c, self.cal = self.cal, None
        if c is None or not c["yaw"]:
            return None
        s = sum(math.sin(math.radians(y)) for y in c["yaw"])
        co = sum(math.cos(math.radians(y)) for y in c["yaw"])
        yaw_mean = math.degrees(math.atan2(s, co))
        spread = max(abs(wrap180(y - yaw_mean)) for y in c["yaw"])
        self.yaw0 = config.YAW_SIGN * yaw_mean
        n = len(c["vgx"])
        bx, by = sum(c["vgx"]) / n, sum(c["vgy"]) / n
        # a real bias is small and steady (a drifting hover isn't a bias): only then take it out
        if abs(bx) <= config.TAKEOFF_CAL_MAX_BIAS and abs(by) <= config.TAKEOFF_CAL_MAX_BIAS:
            self.vel_bias = (bx, by)
        if c["floor"]:
            fl = sorted(c["floor"])
            self.floor_off = fl[len(fl) // 2]
        self.x = self.y = 0.0                         # home locked at the calibrated hover
        self.trail, self.travelled, self.max_dist, self.var = [], 0.0, 0.0, 4.0
        self.heading = 0.0
        self.cal_result = {"samples": n, "yaw_spread": round(spread, 1), "vel_bias": (round(bx, 2), round(by, 2)),
                           "bias_used": self.vel_bias != (0.0, 0.0), "floor_off": self.floor_off}
        return self.cal_result

    @property
    def sigma(self):
        """1-sigma position uncertainty (cm) - grows with distance flown, shrinks with every absolute fix."""
        return math.sqrt(self.var)

    def fix(self, x, y, sigma_cm, source="fix", t=None, gate_cm=None):
        """ABSOLUTE position measurement (fiducial marker, mission pad, ...): Kalman update per axis.
        sigma_cm = how accurate the measurement is. A fix further than `gate_cm` (default 4 sigma of the combined
        uncertainty) from the estimate is rejected as an outlier (wrong marker id, bad pose). Returns accepted?"""
        R = sigma_cm * sigma_cm
        innov = math.hypot(x - self.x, y - self.y)
        gate = gate_cm if gate_cm is not None else 4.0 * math.sqrt(self.var + R) + 20.0
        if innov > gate:
            return False
        K = self.var / (self.var + R)
        self.x += K * (x - self.x)
        self.y += K * (y - self.y)
        self.var = (1.0 - K) * self.var
        self.fixes += 1
        self.last_fix = (source, t)
        return True

    @property
    def source(self):
        # integrate the commanded motion until the telemetry has PROVEN it reports motion - otherwise the first
        # ~2 s of flight (before 'dead' is detected) would leave the position frozen
        if config.ODOM_SOURCE == "command" or self.vel_live is not True:
            return "command"
        return "state"

    @property
    def measured(self):
        """True if speed/velocity come from real telemetry (safe for obstacle/stall logic)."""
        return config.ODOM_SOURCE == "state" and self.vel_live is True

    def _health(self, state, dt, rc):
        if config.ODOM_SOURCE != "state" or not state.is_flying:
            return
        if state.busy:
            # an SDK move ('go' / 'cw') under way: the sticks aren't driving it - velocity telemetry is the ONLY
            # motion source, and any reading proves it (11-17: the precise racer never moves a stick, so the old
            # proof never came and odometry froze - 66 cm measured for a 398 cm move)
            if abs(state.vgx) + abs(state.vgy) > 0:
                self.vel_live = True
            return
        if abs(state.vgx) + abs(state.vgy) > 0:
            if self.vel_live is not True:
                self.vel_live = True
            self._cmd_motion_s = 0.0
            return
        if self.vel_live is True:
            return
        if max(abs(rc[0]), abs(rc[1])) >= config.VEL_HEALTH_MIN_RC:
            self._cmd_motion_s += dt
            if self._cmd_motion_s >= config.VEL_HEALTH_DEAD_S:
                self.vel_live = False

    def update(self, state, dt, rc=(0, 0, 0, 0)):
        self._health(state, dt, rc)
        self.heading = wrap180(config.YAW_SIGN * state.yaw - self.yaw0)
        h = math.radians(self.heading)
        if self.source == "command" and not (state.busy and self.vel_live is not False):
            lr, fb = rc[0], rc[1]
            vf = fb / 100 * config.RC_MAX_SPEED_CMS if state.is_flying else 0.0
            vr = lr / 100 * config.RC_MAX_SPEED_CMS if state.is_flying else 0.0
            cx = vf * math.cos(h) - vr * math.sin(h)
            cy = vf * math.sin(h) + vr * math.cos(h)
            # the airframe doesn't jump to the commanded speed: it gets there with a ~0.5 s lag (first order) -
            # model it, or every start / stop / turn adds error
            a = 1.0 - math.exp(-dt / max(config.ODOM_CMD_TAU_S, 1e-3))
            vx = self.vx + (cx - self.vx) * a
            vy = self.vy + (cy - self.vy) * a
        else:
            a = config.VEL_SIGN_X * (state.vgx - self.vel_bias[0]) * config.VEL_SCALE_TO_CMS
            b = config.VEL_SIGN_Y * (state.vgy - self.vel_bias[1]) * config.VEL_SCALE_TO_CMS
            if config.VEL_FRAME == "body":
                vx = a * math.cos(h) - b * math.sin(h)
                vy = a * math.sin(h) + b * math.cos(h)
            else:
                # world frame of the IMU -> rotate into takeoff-heading frame
                r0 = math.radians(-self.yaw0)
                vx = a * math.cos(r0) - b * math.sin(r0)
                vy = a * math.sin(r0) + b * math.cos(r0)
        self.vx, self.vy = vx, vy
        self.x += vx * dt
        self.y += vy * dt
        self.z = float(state.height)
        self.speed = math.hypot(vx, vy)
        self.travelled += self.speed * dt
        # uncertainty grows: drift per cm flown (more when integrating commands) + a little per second (hover drift)
        # (drift behaves like a bias, so 1-sigma grows roughly in proportion to distance, not its square root)
        rate = config.ODOM_DRIFT_FRAC_CMD if self.source == "command" else config.ODOM_DRIFT_FRAC
        s = math.sqrt(self.var) + rate * self.speed * dt
        self.var = s * s + config.ODOM_DRIFT_CMS2 * dt * (1 if state.is_flying else 0)
        self.max_dist = max(self.max_dist, self.distance)
        if not self.trail or math.hypot(self.x - self.trail[-1][0], self.y - self.trail[-1][1]) > 10:
            self.trail.append((self.x, self.y))
            self.trail = self.trail[-600:]

    def nudge(self, dx, dy):
        """Shift the position estimate (e.g. a mapped landmark says we've drifted)."""
        self.x += dx
        self.y += dy
        if self.on_nudge is not None:
            self.on_nudge(dx, dy)

    def forward_speed(self):
        """Speed along the nose direction (cm/s, + = forward)."""
        h = math.radians(self.heading)
        return self.vx * math.cos(h) + self.vy * math.sin(h)

    @property
    def pose(self):
        """(x, y, z, heading deg) - the camera pose motion stereo needs with each depth frame (depth.MotionStereo)."""
        return self.x, self.y, self.z, self.heading

    @property
    def distance(self):
        return math.hypot(self.x, self.y)

    @property
    def home_bearing_rel(self):
        """Angle to home relative to where the nose points (deg, + = clockwise/right)."""
        if self.distance < 1:
            return 0.0
        ang = math.degrees(math.atan2(-self.y, -self.x))
        return wrap180(ang - self.heading)
