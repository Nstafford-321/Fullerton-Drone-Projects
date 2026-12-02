"""betaflight_sim - the Air65's flight controller, motors and battery.

Author: Nicholas Stafford, built with Claude Code

Everything that happens ON the drone. The AI pilot on the laptop never sees
any of this directly - it only sends stick positions over the radio link, the
same as a human pilot with a radio.

  Betaflight angle mode   roll/pitch stick -> target tilt (ANGLE_LIMIT at full
                          stick), yaw stick -> yaw rate, throttle -> collective
  rate loop               PID on the gyro, 1 kHz, airmode mixer (Quad-X props-in)
  ESC + motors            DShot idle, RPM ~ throttle x battery voltage, ~15 ms lag
  battery                 1S 300 mAh LiPo, sags under load (no Betaflight
                          sag compensation, like the default config)
  failsafe                no stick packet for FAILSAFE_TIME -> motors stop (drop)
"""
import math

# --- Airframe (must match protos/Air65.proto) ---
ARM = 0.023                     # m, motor offset on X and Y
CT = 7.56e-9                    # N/(rad/s)^2
CQ = 4.5e-11                    # N*m/(rad/s)^2
OMEGA_FULL = 6300.0             # rad/s at full throttle on a 4.2 V cell (~60k RPM loaded)
MOTOR_TAU = 0.015               # s, rotor spin-up/down time constant
YAW_REACTION = -1.0             # frame reaction to rotor torque (Webots applies -Q along the shaft)
MOTORS = [                      # Betaflight Quad-X props-in: (device, x, y, spin) spin +1 = CCW
    ("motor1", -ARM, -ARM, -1),
    ("motor2", ARM, -ARM, 1),
    ("motor3", -ARM, ARM, 1),
    ("motor4", ARM, ARM, -1),
]

# --- Battery: BetaFPV LAVA 1S 300 mAh LiHV, 4.35 V full (BT2.0 lead included in the resistance) ---
CAPACITY_AH = 0.300
FULL_VOLTS = 4.35
CELL_RESISTANCE = 0.06          # ohm
DRIVE_EFFICIENCY = 0.40         # ESC + 0702 motor, electrical -> shaft power
AVIONICS_POWER = 1.0            # W, FC + ELRS receiver + camera + VTX (25-100 mW out)

# --- Betaflight settings (angle mode, like a typical whoop setup) ---
ANGLE_LIMIT = math.radians(45.0)     # tilt at full roll/pitch stick
ANGLE_GAIN = 8.0                     # 1/s, angle error -> rate setpoint
ANGLE_RATE_LIMIT = 12.0              # rad/s
YAW_RATE_MAX = math.radians(300.0)   # rad/s at full yaw stick (linear rates)
RATE_P = (0.012, 0.012, 0.05)        # motor-output fraction per rad/s of error
RATE_I = (0.10, 0.10, 0.25)
RATE_D = (0.00012, 0.00012, 0.0)
I_LIMIT = 0.15
DSHOT_IDLE = 0.055                   # motor output while armed at zero throttle
FAILSAFE_TIME = 0.30                 # s without a stick packet -> drop
RC_SMOOTHING_TAU = 0.012             # s, Betaflight RC smoothing on the setpoints


def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


class Battery:
    def __init__(self):
        self.used_ah = 0.0
        self.volts = FULL_VOLTS
        self.amps = 0.0

    @property
    def percent(self):
        return max(0.0, 100.0 * (1.0 - self.used_ah / CAPACITY_AH))

    def open_circuit(self):
        soc = max(0.0, 1.0 - self.used_ah / CAPACITY_AH)
        # 1S LiHV under light load: 4.35 V full, ~3.95 V at half, falls off below 15%.
        return 3.3 + 0.62 * soc + 0.43 * (1.0 - math.exp(-soc / 0.12)) * (0.6 + 0.4 * soc)

    def update(self, omegas, dt):
        shaft = sum(CQ * abs(w) ** 3 for w in omegas)
        power = shaft / DRIVE_EFFICIENCY + AVIONICS_POWER
        ocv = self.open_circuit()
        self.amps = power / max(ocv, 2.5)
        self.volts = ocv - self.amps * CELL_RESISTANCE
        self.used_ah += self.amps * dt / 3600.0


class FlightController:
    """Betaflight-style angle mode + rate PID + airmode mixer + ESC/motor model."""

    def __init__(self, robot, dt):
        self.dt = dt
        self.motors = []
        for name, _x, _y, _spin in MOTORS:
            m = robot.getDevice(name)
            m.setPosition(float("inf"))
            m.setVelocity(0.0)
            self.motors.append(m)
        self.omega = [0.0] * 4
        self.battery = Battery()
        self.armed = False
        self.failsafe = False
        self.sticks = None              # last received (roll, pitch, yaw, throttle, arm)
        self.last_packet = -1.0
        self.smooth = [0.0, 0.0, 0.0, 0.0]
        self.i_term = [0.0, 0.0, 0.0]
        self.prev_rate = [0.0, 0.0, 0.0]
        self.output = [0.0] * 4

    def receive(self, t, sticks):
        """A stick packet arrived from the radio receiver."""
        self.sticks = sticks
        self.last_packet = t

    def update(self, t, rpy, gyro):
        """One 1 kHz loop. rpy = attitude (roll, pitch, yaw) from the FC's own
        IMU fusion, gyro = body rates (rad/s). Returns rotor speeds (rad/s)."""
        dt = self.dt
        if self.sticks is not None and t - self.last_packet > FAILSAFE_TIME and self.armed:
            self.failsafe = True
            self.armed = False
        if self.sticks is None:
            self.spin([0.0] * 4)
            return self.omega
        roll_s, pitch_s, yaw_s, thr_s, arm_s = self.sticks
        if not self.armed and arm_s and thr_s < 0.05 and not self.failsafe:
            self.armed = True
            self.i_term = [0.0, 0.0, 0.0]
        if self.armed and not arm_s:
            self.armed = False
        if not self.armed:
            self.spin([0.0] * 4)
            return self.omega

        # RC smoothing (Betaflight interpolates the ~50-250 Hz stick packets).
        a = dt / (RC_SMOOTHING_TAU + dt)
        for i, v in enumerate((roll_s, pitch_s, yaw_s, thr_s)):
            self.smooth[i] += a * (v - self.smooth[i])
        roll_s, pitch_s, yaw_s, thr_s = self.smooth

        # Angle mode: sticks are tilt targets (Betaflight roll right / pitch forward = positive).
        roll, pitch, _yaw = rpy
        rate_sp = [
            clamp(ANGLE_GAIN * (roll_s * ANGLE_LIMIT - roll), -ANGLE_RATE_LIMIT, ANGLE_RATE_LIMIT),
            clamp(ANGLE_GAIN * (pitch_s * ANGLE_LIMIT - pitch), -ANGLE_RATE_LIMIT, ANGLE_RATE_LIMIT),
            -yaw_s * YAW_RATE_MAX,           # yaw stick right = nose right = negative about +Z
        ]
        u = [0.0, 0.0, 0.0]
        for k in range(3):
            err = rate_sp[k] - gyro[k]
            if thr_s > 0.05:                 # Betaflight keeps I off on the ground
                self.i_term[k] = clamp(self.i_term[k] + RATE_I[k] * err * dt, -I_LIMIT, I_LIMIT)
            d = -(gyro[k] - self.prev_rate[k]) / dt
            self.prev_rate[k] = gyro[k]
            u[k] = RATE_P[k] * err + self.i_term[k] + RATE_D[k] * d

        # Airmode mixer: torque about +X from left motors, +Y from rear motors,
        # +Z from the CW props (their reaction turns the frame CCW).
        mix = []
        for _name, x, y, spin in MOTORS:
            mix.append(u[0] * (1 if y > 0 else -1) + u[1] * (-1 if x > 0 else 1) + u[2] * (-spin))
        span = max(mix) - min(mix)
        if span > 1.0:                       # not enough authority: scale the PID down
            mix = [m / span for m in mix]
        out = [thr_s + m for m in mix]
        hi, lo = max(out), min(out)
        if hi > 1.0:
            out = [o - (hi - 1.0) for o in out]
        elif lo < 0.0:
            out = [o - lo for o in out]
        self.output = [DSHOT_IDLE + (1.0 - DSHOT_IDLE) * clamp(o, 0.0, 1.0) for o in out]
        # ESC + motor: rotor speed ~ output x supply voltage (RPM per volt = KV).
        top = OMEGA_FULL * self.battery.volts / 4.2
        self.spin([o * top for o in self.output])
        return self.omega

    def spin(self, target):
        a = self.dt / (MOTOR_TAU + self.dt)
        for i, m in enumerate(self.motors):
            self.omega[i] += a * (target[i] - self.omega[i])
            m.setVelocity(MOTORS[i][3] * self.omega[i])
        self.battery.update(self.omega, self.dt)
