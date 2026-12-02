"""STATE ESTIMATOR - one Kalman filter for where the Tello is and how fast it is moving (PLAN_440, Phase A).

State (odometry frame: x forward along the take-off heading, y right, z up; cm and cm/s):

    s = [x, y, z, vx, vy, vz]          P = its 6x6 covariance ("how sure am I")

The heading is NOT estimated: the Tello fuses its own gyro on board and its yaw is good - used as given.

PREDICT  - the Tello gives no raw IMU, so the motion model is the STICKS: the command sent `lag` seconds ago
           (the real Tello reacts ~0.45 s late, learned every flight) reached through a first-order response (tau).
UPDATES  - each one checked first (Mahalanobis distance against a chi-square limit) so a bad reading is rejected:
           velocity  the Tello's own vgx / vgy (whole dm/s - coarse, so a weak measurement)
           height    ToF / fused height
           still     on the ground or in the take-off hover: velocity is zero
           position  an absolute fix: mission pad, printed marker
           gate      where a MAPPED gate appears in the camera (gate PnP) - computed at the pose the frame was taken
                     (the video is 0.2-0.5 s old) and applied now: the delayed-measurement update

Phase A runs it in SHADOW mode: FlightCore feeds it every tick and logs it next to the odometry; nothing flies on it.

Ideas ported (re-written for the Tello, not copied) from Nicholas Stafford's Webots AI Grand Prix project
(controllers/race_controller/ekf.py): one filter instead of separate pieces, chi-square-gated updates, the delayed
gate update with the pose at frame time, zero-velocity updates at rest, altitude updates, the Joseph-form covariance.
Left out (not on a Tello): 500 Hz IMU propagation, attitude + gyro / accelerometer bias states.

Author: Nicholas Stafford (developed with Claude Code). (c) 2026 Nicholas Stafford, all rights reserved.
"""

import collections
import math

import numpy as np

from . import config

CHI2_1, CHI2_2, CHI2_3 = 6.63, 9.21, 11.34          # 99 % limits for 1, 2, 3 numbers


def rot(heading_deg):
    """Body (forward, right, up) -> odometry frame, for a heading in degrees (+ = clockwise / right)."""
    h = math.radians(heading_deg)
    c, s = math.cos(h), math.sin(h)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


class Estimator:
    def __init__(self, lag_s=0.0, tau_s=0.35):
        self.lag_s = lag_s
        self.tau_s = tau_s
        self.reset()

    def reset(self, x=0.0, y=0.0, z=0.0):
        self.s = np.array([x, y, z, 0.0, 0.0, 0.0])
        self.P = np.diag([2.0 ** 2] * 3 + [3.0 ** 2] * 3)
        self._cmds = collections.deque()                  # (t, commanded velocity in the odometry frame)
        self.counts = collections.Counter()               # updates fused / rejected, by kind

    # ------------------------------------------------ what the rest of the code reads
    @property
    def pos(self):
        return self.s[0:3]

    @property
    def vel(self):
        return self.s[3:6]

    @property
    def sigma(self):
        """1-sigma horizontal position uncertainty (cm)."""
        return math.sqrt(max(self.P[0, 0] + self.P[1, 1], 0.0))

    # ------------------------------------------------ predict
    def command(self, t, v_cmd):
        """The velocity just commanded (odometry frame, cm/s); predict() uses it `lag_s` later."""
        self._cmds.append((t, np.asarray(v_cmd, float)))
        while len(self._cmds) > 1 and self._cmds[1][0] <= t - self.lag_s:
            self._cmds.popleft()

    def _lagged_cmd(self, t):
        if not self._cmds or self._cmds[0][0] > t - self.lag_s:
            return np.zeros(3)                            # nothing old enough yet: the drone still holds
        return self._cmds[0][1]

    def predict(self, t, dt):
        if dt <= 0:
            return
        a = 1.0 - math.exp(-dt / max(self.tau_s, 1e-3))
        F = np.eye(6)
        F[0:3, 3:6] = np.eye(3) * dt
        F[3:6, 3:6] = np.eye(3) * (1.0 - a)
        self.s[0:3] += self.s[3:6] * dt
        self.s[3:6] += a * (self._lagged_cmd(t) - self.s[3:6])
        # model error grows with time: gusts, battery sag, a wrong speed gain (white-noise acceleration)
        Q = np.diag([config.EST_Q_POS ** 2 * dt] * 3 + [config.EST_Q_ACC ** 2 * dt] * 3)
        self.P = F @ self.P @ F.T + Q
        # the Tello's speed readings are off by a steady few % (scale, wind): that error ADDS UP like a bias, so the
        # horizontal sigma grows in proportion to distance flown (as in odometry.py) - white noise alone was
        # overconfident (live sim 10-27: 98 cm off while claiming +-31 cm)
        step = config.EST_DRIFT_FRAC * math.hypot(self.s[3], self.s[4]) * dt
        for i in (0, 1):
            self.P[i, i] = (math.sqrt(self.P[i, i]) + step) ** 2

    # ------------------------------------------------ updates
    def _update(self, y, H, R, limit, kind):
        S = H @ self.P @ H.T + R
        if limit is not None and float(y @ np.linalg.solve(S, y)) > limit:
            self.counts[kind + " rejected"] += 1
            return False
        K = self.P @ H.T @ np.linalg.inv(S)
        self.s += K @ y
        I_KH = np.eye(6) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T  # Joseph form: P stays symmetric and positive
        self.counts[kind] += 1
        return True

    @staticmethod
    def _rows(idx):
        H = np.zeros((len(idx), 6))
        for r, c in enumerate(idx):
            H[r, c] = 1.0
        return H

    def update_velocity(self, vx, vy, sigma=None):
        sigma = config.EST_VEL_SIGMA if sigma is None else sigma
        y = np.array([vx, vy]) - self.s[3:5]
        return self._update(y, self._rows([3, 4]), np.eye(2) * sigma ** 2, CHI2_2, "velocity")

    def update_height(self, z, sigma=None):
        sigma = config.EST_HEIGHT_SIGMA if sigma is None else sigma
        return self._update(np.array([z - self.s[2]]), self._rows([2]), np.array([[sigma ** 2]]), CHI2_1, "height")

    def update_still(self, sigma=2.0):
        """On the ground / holding still: velocity is zero (never rejected - we know it)."""
        return self._update(-self.s[3:6], self._rows([3, 4, 5]), np.eye(3) * sigma ** 2, None, "still")

    def update_position(self, x, y, sigma, kind="fix"):
        """An absolute fix (mission pad, printed marker) -> accepted?"""
        r = np.array([x, y]) - self.s[0:2]
        return self._update(r, self._rows([0, 1]), np.eye(2) * sigma ** 2, CHI2_2, kind)

    def _gate_innovation(self, gate_xyz, seen_body, heading_deg, ref_pos, sigma):
        """Where the gate was SEEN (body frame: forward, right, up; cm) minus where the estimate says it should have
        been - at the pose the frame was taken (ref_pos, heading_deg) - and the matching H / noise."""
        Rt = rot(heading_deg).T
        p = self.s[0:3] if ref_pos is None else np.asarray(ref_pos, float)
        y = np.asarray(seen_body, float) - Rt @ (np.asarray(gate_xyz, float) - p)
        H = np.zeros((3, 6))
        H[:, 0:3] = -Rt
        sig = np.broadcast_to(np.asarray(sigma, float), (3,))
        return y, H, np.diag(sig ** 2)

    def gate_distance(self, gate_xyz, seen_body, heading_deg, ref_pos=None, sigma=None):
        """Mahalanobis distance^2 of a sighting to a mapped gate: small = probably this gate (data association)."""
        y, H, R = self._gate_innovation(gate_xyz, seen_body, heading_deg, ref_pos, sigma or config.EST_GATE_SIGMA)
        return float(y @ np.linalg.solve(H @ self.P @ H.T + R, y))

    def update_gate(self, gate_xyz, seen_body, heading_deg, ref_pos=None, sigma=None):
        """Fuse one sighting of a mapped gate (delayed: ref_pos = the estimate when the frame was taken)."""
        y, H, R = self._gate_innovation(gate_xyz, seen_body, heading_deg, ref_pos, sigma or config.EST_GATE_SIGMA)
        return self._update(y, H, R, CHI2_3, "gate")


def stick_velocity(rc, heading_deg, v_full, real_model):
    """The velocity the sticks ask for (odometry frame, cm/s) - the Tello's measured response: a dead band and
    ~140 cm/s top speed on the real drone (and in the live simulator, which copies it)."""
    lr, fb, ud = rc[0], rc[1], rc[2]
    if real_model:
        dz = config.REAL_RC_DEADBAND
        fb = math.copysign(max(0.0, abs(fb) - dz) * 100.0 / (100 - dz), fb)
        lr = math.copysign(max(0.0, abs(lr) - dz) * 100.0 / (100 - dz), lr)
    v = rot(heading_deg) @ np.array([fb / 100 * v_full, lr / 100 * v_full, ud / 100 * config.RC_MAX_VZ_CMS])
    if real_model:
        sp = math.hypot(v[0], v[1])
        if sp > config.TELLO_MAX_CMS:
            v[0:2] *= config.TELLO_MAX_CMS / sp
    return v
