"""ekf - AI Grand Prix Practice state estimation and mapping.

Author: Nicholas Stafford, built with Claude Code
Copyright (c) 2026 Nicholas Stafford. All rights reserved. Shared for academic review only -
do not copy, modify, redistribute or reuse without written permission.

Visual-inertial Kalman filter with mapping (EKF-SLAM), the way autonomous
racing drones work out where they are, which way they point AND where the gates
really are, without GPS or a compass:
  - the IMU is integrated at the control rate: the gyro gives the attitude, the
    accelerometer gives velocity and position (fast and smooth, but both drift);
  - every gate the camera recognizes corrects them (slow, noisy, drift-free):
    where the gate appears fixes position and attitude, and which way it faces
    (up close) fixes the heading, which nothing else on the drone can see;
  - the gate positions themselves are states too: the drone starts with no map,
    adds each gate the camera finds (add_gate) and keeps refining every gate's
    position from its own sightings.

Error-state Kalman filter, 15 + 3 x (number of gates) error states:
  dp, dv (world), dtheta (attitude error, world frame), accelerometer bias,
  gyro bias, then each gate's position error (world).
  predict  w = gyro - b_g,  R <- R Exp(w dt)
           a = R (accel - b_a) + g,   p += v dt + a dt^2 / 2,   v += a dt
           (gates don't move)
  update   opening seen at c (body) on gate k: c = R^T (L_k + o - p),
           o = the opening's known offset on the gate (a double gate has two);
           facing n_body = R^T n
On the launch pad: position known, velocity zero, gyro reads only its bias
(the gyro calibration a flight controller does when it arms).
Barometer: altitude, trusted when slow; at racing speed the airflow over the
board distorts the pressure, so its noise grows with speed squared.

Data association (which gate is this?) and outlier rejection both use the
Mahalanobis distance of the innovation; widen() lets the drone admit it is lost
(relocalization). Pure numpy, no Webots code.
"""
import numpy as np

GRAVITY = np.array([0.0, 0.0, -9.81])
CHI2_GATE = 16.3        # 3-dof chi-square, 99.9%: a gate sighting farther off than this is rejected
CHI2_3 = CHI2_GATE
CHI2_1 = 10.8           # 1-dof chi-square, 99.9%
CORE = 15               # error states before the gate positions


def skew(v):
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def exp_so3(phi):
    """Rotation matrix for a rotation vector (Rodrigues)."""
    theta = float(np.linalg.norm(phi))
    if theta < 1e-9:
        return np.eye(3) + skew(phi)
    k = skew(phi / theta)
    return np.eye(3) + np.sin(theta) * k + (1.0 - np.cos(theta)) * (k @ k)


class VisualInertialEKF:
    def __init__(self, p0, R0, accel_noise, gyro_noise, accel_bias_walk, gyro_bias_walk,
                 accel_bias_sigma0, gyro_bias_sigma0, gates0=(), gate_sigma=(0.0, 0.0),
                 pos_sigma0=0.05, att_sigma0=0.01):
        """`gates0`: the rough track map, one reference point per physical gate;
        `gate_sigma`: how far off that map may be (horizontal, vertical), m.
        With no map at all, gates are added with add_gate() as the camera finds them."""
        self.p = np.array(p0, dtype=float)
        self.v = np.zeros(3)
        self.R = np.array(R0, dtype=float)        # body -> world
        self.b_a = np.zeros(3)
        self.b_g = np.zeros(3)
        self.L = np.array(gates0, dtype=float).reshape(-1, 3)   # gate positions (the map)
        self.n = CORE + 3 * len(self.L)
        sh, sv = gate_sigma
        self.P = np.diag([pos_sigma0 ** 2] * 3 + [0.05 ** 2] * 3 + [att_sigma0 ** 2] * 3
                         + [accel_bias_sigma0 ** 2] * 3 + [gyro_bias_sigma0 ** 2] * 3
                         + [max(sh, 1e-3) ** 2, max(sh, 1e-3) ** 2, max(sv, 1e-3) ** 2] * len(self.L))
        self.accel_noise = accel_noise            # m/s^2 per sample (includes frame vibration)
        self.gyro_noise = gyro_noise              # rad/s per sample
        self.accel_bias_walk = accel_bias_walk    # m/s^2 / sqrt(s)
        self.gyro_bias_walk = gyro_bias_walk      # rad/s / sqrt(s)
        self.updates = 0            # gate sightings fused
        self.facing_updates = 0     # ... whose facing was also fused
        self.use_facing = True
        self.baro_updates = 0
        self.rejected = 0
        self.steps = 0

    # ---------------------------------------------------------------- predict
    def predict(self, f_body, w_body, dt):
        f = np.asarray(f_body) - self.b_a
        w = np.asarray(w_body) - self.b_g
        Rf = self.R @ f
        a = Rf + GRAVITY
        F = np.eye(CORE)
        F[0:3, 3:6] = np.eye(3) * dt
        F[3:6, 6:9] = -skew(Rf) * dt
        F[3:6, 9:12] = -self.R * dt
        F[6:9, 12:15] = -self.R * dt
        self.p += self.v * dt + 0.5 * a * dt * dt
        self.v += a * dt
        self.R = self.R @ exp_so3(w * dt)
        self.steps += 1
        if self.steps % 500 == 0:                 # keep R a clean rotation
            u, _, vt = np.linalg.svd(self.R)
            self.R = u @ vt
        Q = np.zeros((CORE, CORE))
        Q[3:6, 3:6] = np.eye(3) * (self.accel_noise * dt) ** 2
        Q[6:9, 6:9] = np.eye(3) * (self.gyro_noise * dt) ** 2
        Q[9:12, 9:12] = np.eye(3) * self.accel_bias_walk ** 2 * dt
        Q[12:15, 12:15] = np.eye(3) * self.gyro_bias_walk ** 2 * dt
        # The gates don't move: only the drone part of the covariance propagates.
        P = self.P
        P[:CORE, :CORE] = F @ P[:CORE, :CORE] @ F.T + Q
        if self.n > CORE:
            P[:CORE, CORE:] = F @ P[:CORE, CORE:]
            P[CORE:, :CORE] = P[:CORE, CORE:].T

    # ---------------------------------------------------------------- updates
    def _inject(self, dx):
        self.p += dx[0:3]
        self.v += dx[3:6]
        self.R = exp_so3(dx[6:9]) @ self.R
        self.b_a += dx[9:12]
        self.b_g += dx[12:15]
        if self.n > CORE:
            self.L += dx[CORE:].reshape(-1, 3)

    def _update(self, y, H, noise, gate=None):
        S = H @ self.P @ H.T + noise
        if gate is not None and float(y @ np.linalg.solve(S, y)) > gate:
            self.rejected += 1
            return False
        K = self.P @ H.T @ np.linalg.inv(S)
        self._inject(K @ y)
        I_KH = np.eye(self.n) - K @ H
        P = I_KH @ self.P @ I_KH.T + K @ noise @ K.T     # Joseph form: stays positive
        # Re-symmetrize: with the drone and the gates it just mapped strongly correlated, tiny
        # rounding asymmetries get amplified update after update until the filter blows up.
        self.P = 0.5 * (P + P.T)
        return True

    def add_gate(self, c_body, offset, cov_body):
        """A gate seen for the first time: add it to the map. Its position is
        where the camera saw the opening (c_body, body frame) minus the opening's
        known offset on the gate; its uncertainty combines the camera's and the
        drone's own uncertainty (position and attitude). Returns the gate's index."""
        Rc = self.R @ np.asarray(c_body)
        L = self.p + Rc - np.asarray(offset)
        J = np.zeros((3, self.n))
        J[:, 0:3] = np.eye(3)
        J[:, 6:9] = -skew(Rc)
        cov_world = self.R @ np.asarray(cov_body) @ self.R.T
        P_Lx = J @ self.P
        P_LL = P_Lx @ J.T + cov_world
        n = self.n
        P = np.zeros((n + 3, n + 3))
        P[:n, :n] = self.P
        P[n:, :n] = P_Lx
        P[:n, n:] = P_Lx.T
        P[n:, n:] = P_LL
        self.P = P
        self.L = np.vstack([self.L, L])
        self.n = n + 3
        return len(self.L) - 1

    def gate_center(self, k, offset):
        """Where the map currently puts an opening: gate k's position + the opening's offset."""
        return self.L[k] + np.asarray(offset)

    def gate_innovation(self, k, offset, n_G, c_meas, n_meas, cov_c, sigma_n, ref=None):
        """Innovation, Jacobian and noise of one sighting of the opening at
        `offset` on gate k: center c_meas (body frame, m) and facing n_meas
        (body frame, unit, sign ambiguous). `ref` = (p, R) when the frame was taken."""
        p, R = ref if ref is not None else (self.p, self.R)
        d = self.gate_center(k, offset) - p
        n_G = np.asarray(n_G)
        c_pred = R.T @ d
        n_pred = R.T @ n_G
        n_meas = np.asarray(n_meas)
        if float(n_meas @ n_pred) < 0.0:
            n_meas = -n_meas
        y = np.concatenate([np.asarray(c_meas) - c_pred, n_meas - n_pred])
        H = np.zeros((6, self.n))
        H[0:3, 0:3] = -R.T
        H[0:3, 6:9] = R.T @ skew(d)
        H[0:3, CORE + 3 * k:CORE + 3 * k + 3] = R.T      # the gate's own position
        H[3:6, 6:9] = R.T @ skew(n_G)
        noise = np.zeros((6, 6))
        noise[0:3, 0:3] = cov_c
        noise[3:6, 3:6] = np.eye(3) * (sigma_n if sigma_n is not None else 1.0) ** 2
        return y, H, noise

    def mahalanobis(self, y, H, noise):
        S = H @ self.P @ H.T + noise
        return float(y @ np.linalg.solve(S, y))

    def center_mahalanobis(self, k, offset, n_G, c_meas, n_meas, cov_c, sigma_n, ref=None):
        """Consistency of where the gate appears (3-dof): used to decide which gate it is."""
        y, H, noise = self.gate_innovation(k, offset, n_G, c_meas, n_meas, cov_c, sigma_n, ref)
        return self.mahalanobis(y[0:3], H[0:3], noise[0:3, 0:3])

    def update_gate(self, k, offset, n_G, c_meas, n_meas, cov_c, sigma_n, ref=None):
        """Fuse where the gate appears (refining the drone AND the gate's map
        position), then - separately checked, since a gate seen at a slant gives
        a poor facing - which way it faces."""
        y, H, noise = self.gate_innovation(k, offset, n_G, c_meas, n_meas, cov_c, sigma_n, ref)
        if not self._update(y[0:3], H[0:3], noise[0:3, 0:3], CHI2_3):
            return False
        self.updates += 1
        if self.use_facing and sigma_n is not None:
            y, H, noise = self.gate_innovation(k, offset, n_G, c_meas, n_meas, cov_c, sigma_n, ref)
            if self._update(y[3:6], H[3:6], noise[3:6, 3:6], CHI2_3):
                self.facing_updates += 1
        return True

    def widen(self, pos_sigma, vel_sigma):
        """Admit it may be further off than it thought (relocalization): add uncertainty to
        its position and velocity so that sightings it has been rejecting can pull it back."""
        self.P[0:3, 0:3] += np.eye(3) * pos_sigma ** 2
        self.P[3:6, 3:6] += np.eye(3) * vel_sigma ** 2

    def _rows(self, count, start):
        H = np.zeros((count, self.n))
        H[:, start:start + count] = np.eye(count)
        return H

    def update_position(self, p_meas, cov):
        return self._update(np.asarray(p_meas) - self.p, self._rows(3, 0), cov, CHI2_3)

    def update_altitude(self, z_meas, sigma):
        """Barometer altitude (zeroed on the pad)."""
        H = np.zeros((1, self.n))
        H[0, 2] = 1.0
        if self._update(np.array([z_meas - self.p[2]]), H, np.array([[sigma ** 2]]), CHI2_1):
            self.baro_updates += 1

    def update_zero_velocity(self, sigma=0.02):
        """Sitting on the launch pad: velocity exactly zero (this also calibrates
        the accelerometer bias and levels the attitude before the race)."""
        self._update(-self.v, self._rows(3, 3), np.eye(3) * sigma ** 2)

    def update_gyro_at_rest(self, w_meas):
        """Sitting still the gyro reads only its bias: the arming calibration."""
        self._update(np.asarray(w_meas) - self.b_g, self._rows(3, 12), np.eye(3) * self.gyro_noise ** 2)

    def position_sigma(self):
        return float(np.sqrt(np.trace(self.P[0:3, 0:3])))

    def gate_sigma(self, k):
        return float(np.sqrt(np.trace(self.P[CORE + 3 * k:CORE + 3 * k + 3, CORE + 3 * k:CORE + 3 * k + 3])))
