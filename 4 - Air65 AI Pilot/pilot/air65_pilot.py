"""air65_pilot - the AI pilot that flies a BetaFPV Air65 from a laptop.

Author: Nicholas Stafford, built with Claude Code

The same file runs in the Webots sim and on the real drone (hardware/fly_real.py).
Its only input is the analog FPV picture (goggles' AV-out or a USB 5.8 GHz
receiver); its only output is stick positions (roll, pitch, yaw, throttle) that
an Arduino UNO feeds into the TX12's trainer jack. Betaflight (angle mode) keeps
the drone level. No telemetry, no GPS, no IMU on the laptop - a human pilot with
goggles gets the same. Arming stays on the human's radio.

It does not know the course. Allowed prior knowledge = the race rules: number
of gates, course runs left-handed (counter-clockwise), standard gate size and
colors, start on the pad facing gate 1.

  vision     gate_detector.py (from the AI Grand Prix Practice project, here set up
             for 50 cm whoop gates): gate corners -> PnP -> where the gate is
  estimate   Kalman filter on what the pilot commanded: Betaflight angle mode
             means commanded tilt ~ actual tilt, throttle ~ thrust, so motion can
             be predicted; every gate sighting corrects position/velocity and
             the learned hover throttle (it rises as the battery sags)
  explore    lap 1: after each gate, brake and turn left until the next gate is
             found, map it, fly through it; gate 1 again closes the loop
  race       later laps fly the learned map and get faster at every gate that
             went cleanly (per-gate speed learning)
  land       after the last lap: through gate 1, settle and set down
"""
import math
import os
import sys
from collections import deque

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gate_detector import GateDetector  # noqa: E402

G = 9.81

# --- What the pilot knows about the drone (it set these in Betaflight) ---
ANGLE_LIMIT = math.radians(45.0)     # tilt at full stick (angle mode)
YAW_RATE_MAX = math.radians(300.0)   # yaw rate at full stick
DSHOT_IDLE = 0.055
ATTITUDE_TAU = 0.13                  # s, how fast angle mode reaches a commanded tilt
THRUST_TAU = 0.03                    # s, RC smoothing + motor spin-up
LINK_DELAY = 0.040                   # s, laptop -> Arduino -> trainer PPM -> ELRS -> FC
VIDEO_DELAY = 0.070                  # s, measured once with a stopwatch-on-screen test
HOVER_GUESS = 0.45                   # motor output to hover on a fresh LAVA LiHV pack (learned in flight)
TAKEOFF_CLIMB = 0.5                  # m/s, straight up to gate 1's height before moving forward
SEEN_CLOSE = 1.8                     # m: a gate only counts as flown through if the camera saw it this close
CLEAR_AFTER = 1.3                    # m past a gate before descending (it may stand on a table)
MAX_RETRIES = 3                      # misses of the same gate in a row -> land
DRAG_LIN = 0.30                      # 1/s, rotor drag (rough, from a test flight)
DRAG_QUAD = 0.12                     # 1/m, body drag

# --- Whoop gates (race rules): 50 cm square opening, orange or blue frame ---
GATE_CLASSES = {
    "orange": {"ranges": [((3, 110, 70), (20, 255, 255))], "size": 0.5},
    "blue": {"ranges": [((100, 90, 40), (135, 255, 255))], "size": 0.5},
}
VISION_MAX_RANGE = 8.0               # m, farther sightings are too coarse to use

# --- Flying ---
LAP_SPEEDS = [1.2, 2.0, 2.6]         # m/s: explore lap, first race lap, then +0.4 per clean gate pass
SPEED_STEP = 0.3
SPEED_CAP = 4.5
MAX_TILT = math.radians(32.0)
VEL_GAIN = 3.0                       # 1/s
LAT_GAIN = 2.2                       # 1/s, sideways error -> sideways speed
LOST_AFTER = 2.5                     # s without seeing the gate it is flying to (race laps) -> relocalize
MAP_ERROR = 0.35                     # m, how far one mapped gate can be off relative to the last one
MAP_LEARN = 0.08                     # each close sighting moves the gate on the map this much toward it
Z_GAIN = 2.0
YAW_GAIN = 3.0
YAW_RATE_LIMIT = math.radians(200.0)
SEARCH_YAW_RATE = math.radians(70.0)
SEARCH_ABOVE = 0.5                   # m above the last gate: high enough to see over furniture (a gate on a table)
SPOT_RANGE = 5.5                     # m: while exploring, nearer gates are taken first (farther after 4 s of searching)
PASS_MARGIN = 0.15                   # m past the gate plane = passed
COMMIT_DIST = 0.9                    # m: closer than this the gate fills the view, hold the line
MIN_HEIGHT, MAX_HEIGHT = 0.18, 2.4


def wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def rot(roll, pitch, yaw):
    """Body -> world, R = Rz(yaw) Ry(pitch) Rx(roll) (x fwd, y left, z up)."""
    cr, sr, cp, sp, cy, sy = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])


def output(thr):
    return DSHOT_IDLE + (1.0 - DSHOT_IDLE) * thr


class Gate:
    def __init__(self, number, pos, normal, t):
        self.number = number
        self.pos = np.array(pos, dtype=float)
        self.normal = np.array(normal, dtype=float)  # horizontal, direction of travel
        self.sightings = 1
        self.found_at = t
        self.speed = None                            # learned approach speed
        self.last_seen = t
        self.color = None


class Air65Pilot:
    def __init__(self, cam_width, cam_height, cam_fov, cam_translation, cam_tilt,
                 gate_count=6, laps=3, log=print, trace=False):
        self.detector = GateDetector(cam_width, cam_height, cam_fov, cam_translation, cam_tilt,
                                     classes=GATE_CLASSES)
        self.gate_count = gate_count
        self.laps = laps
        self.log = log
        self.trace = trace
        # Kalman filter: [px, py, pz, vx, vy, vz, hover output, heading]. World frame = where it
        # took off, x pointing the way it faced. Heading is integrated from the yaw commands
        # and corrected by every gate sighting (where the gate is, which way it faces).
        self.x = np.array([0.0, 0.0, 0.02, 0.0, 0.0, 0.0, HOVER_GUESS, 0.0])
        self.P = np.diag([0.01, 0.01, 0.0004, 0.01, 0.01, 0.01, 0.0025, 0.0003])
        self.att = [0.0, 0.0]                         # roll, pitch the drone has reached (model)
        self.thr_f = 0.0                              # throttle the motors have reached (model)
        self.cmds = deque()                           # (time sent, roll, pitch, yaw stick, throttle)
        self.history = deque(maxlen=60)               # (t, p, roll, pitch, yaw) for delayed sightings
        self.last_t = None
        self.mode = "WAIT"
        self.mode_t = 0.0
        self.gates = {}                               # number -> Gate
        self.target = 1
        self.lap = 1
        self.lap_start = None
        self.lap_times = []
        self.candidates = []                          # exploration: (t, world point, normal)
        self.sticks = (0.0, 0.0, 0.0, 0.0, False)
        self.last_det = []
        self.last_frame = None
        self.seen_target = None                       # time the target gate was last matched
        self.pass_errors = []
        self.done = False
        self.status = ""
        self.next_trace = 0.0
        self.frames = 0
        self.frames_with_gate = 0
        self.on_sighting = None                       # debug hook (sim only): fn(t_capture, gate number, rel, distance)
        self.reapproach = False

    @property
    def yaw(self):
        return float(self.x[7])

    # ------------------------------------------------------------ main loop
    def update(self, t, frames):
        """Call ~100 times a second with any new video frames [(arrival time, BGR)].
        Returns the sticks to send: (roll, pitch, yaw, throttle in 0..1, arm)."""
        if self.last_t is None:
            self.last_t = t
        dt = t - self.last_t
        self.last_t = t
        if dt > 0:
            self.predict(t, dt)
        for t_arr, bgr in frames:
            self.vision(t_arr, bgr)
        self.sticks = self.decide(t)
        self.cmds.append((t,) + self.sticks[:4])
        while len(self.cmds) > 2 and self.cmds[1][0] < t - 1.0:
            self.cmds.popleft()
        if self.trace and t >= self.next_trace:
            self.next_trace = t + 0.1
            p, v = self.x[:3], self.x[3:6]
            self.log(f"[trace {t:6.2f}] {self.mode:8s} tgt={self.target} p=({p[0]:5.2f},{p[1]:5.2f},{p[2]:4.2f}) "
                     f"v=({v[0]:5.2f},{v[1]:5.2f},{v[2]:5.2f}) yaw={math.degrees(self.yaw):6.1f} "
                     f"hov={self.x[6]:.3f} sticks=({self.sticks[0]:+.2f},{self.sticks[1]:+.2f},"
                     f"{self.sticks[2]:+.2f},{self.sticks[3]:.2f}) sees="
                     + ",".join(f"{s[0].color[0]}{s[0].distance:.1f}@({s[2][0]:.1f},{s[2][1]:.1f})"
                                for s in self.last_det if hasattr(s[0], "color")))
        return self.sticks

    # ------------------------------------------------------------ prediction
    def command_at(self, t):
        """Sticks the flight controller was acting on at time t (they left the laptop LINK_DELAY earlier)."""
        tc = t - LINK_DELAY
        cmd = None
        for c in self.cmds:
            if c[0] <= tc:
                cmd = c
            else:
                break
        return cmd

    def predict(self, t, dt):
        cmd = self.command_at(t)
        roll_c, pitch_c, yaw_s, thr = (cmd[1], cmd[2], cmd[3], cmd[4]) if cmd else (0.0, 0.0, 0.0, 0.0)
        armed = self.mode not in ("WAIT", "DONE") and cmd is not None
        a = dt / (ATTITUDE_TAU + dt)
        self.att[0] += a * (roll_c * ANGLE_LIMIT - self.att[0])
        self.att[1] += a * (pitch_c * ANGLE_LIMIT - self.att[1])
        yaw_rate = -yaw_s * YAW_RATE_MAX
        self.x[7] = wrap(self.x[7] + yaw_rate * dt)
        R = rot(self.att[0], self.att[1], self.yaw)
        p, v, h = self.x[:3], self.x[3:6], self.x[6]
        self.thr_f += dt / (THRUST_TAU + dt) * (thr - self.thr_f)
        o = output(self.thr_f) if armed else 0.0
        a_t = G * (o / h) ** 2
        speed = np.linalg.norm(v)
        acc = a_t * R[:, 2] - np.array([0.0, 0.0, G]) - (DRAG_LIN + DRAG_QUAD * speed) * v
        on_ground = self.mode in ("WAIT", "ARM", "TAKEOFF") and p[2] <= self.ground_z
        if on_ground:
            # The floor holds it: no sinking through it, no sliding; it only leaves upward.
            p = p.copy()
            p[2] = self.ground_z
            v = np.array([0.0, 0.0, max(v[2], 0.0)])
            acc = np.array([0.0, 0.0, max(acc[2], 0.0)])
        self.x[:3] = p + v * dt + 0.5 * acc * dt * dt
        self.x[3:6] = v + acc * dt
        F = np.eye(8)
        F[0:3, 3:6] = np.eye(3) * dt
        F[3:6, 3:6] -= np.eye(3) * (DRAG_LIN + 2 * DRAG_QUAD * speed) * dt
        F[3:6, 6] = -2.0 * a_t / h * R[:, 2] * dt
        # thrust direction turns with heading: d(R e_z)/d(yaw) = (-y, x, 0)
        F[3:6, 7] = a_t * np.array([-R[1, 2], R[0, 2], 0.0]) * dt
        # Hover throttle drifts slowly (battery sag); a jumpy estimate would
        # imagine lift that isn't there. Heading drifts a few % of the yaw rate.
        q_yaw = (0.01 + 0.05 * abs(yaw_rate)) ** 2
        Q = np.diag([0, 0, 0, 0.6 * self.q_vel, 0.6 * self.q_vel, 0.5 * self.q_vel, 2e-5, q_yaw]) * dt
        self.P = F @ self.P @ F.T + Q
        self.history.append((t, self.x[:3].copy(), self.att[0], self.att[1], self.yaw))

    def state_at(self, t):
        """Position and heading (shifted onto the current estimate) and tilt at an earlier time."""
        best = self.history[-1] if self.history else (t, self.x[:3].copy(), 0.0, 0.0, self.yaw)
        for h in reversed(self.history):
            best = h
            if h[0] <= t:
                break
        now = self.history[-1] if self.history else best
        return (self.x[:3] - (now[1] - best[1]), best[2], best[3],
                wrap(self.yaw - wrap(now[4] - best[4])))

    # ------------------------------------------------------------ vision
    def vision(self, t_arr, bgr):
        t_c = t_arr - VIDEO_DELAY
        try:
            found = self.detector.detect(bgr)
        except cv2.error:
            found = []
        self.frames += 1
        if found:
            self.frames_with_gate += 1
        p_c, roll, pitch, yaw = self.state_at(t_c)
        level = rot(roll, pitch, 0.0)                 # body -> heading-aligned level frame
        Rz = rot(0.0, 0.0, yaw)
        sightings = []
        for d in found:
            if d.distance > VISION_MAX_RANGE:
                continue
            u = level @ d.center_body                 # gate relative to the drone, level frame
            n_l = level @ d.normal_body
            n_l[2] = 0.0
            if np.linalg.norm(n_l) < 0.3:
                continue
            n_l /= np.linalg.norm(n_l)
            if np.dot(n_l, u) < 0:                    # point it the way we'd fly through
                n_l = -n_l
            rel, n = Rz @ u, Rz @ n_l
            sightings.append((d, rel, p_c + rel, n, u, n_l))
        self.last_det = sightings
        self.last_frame = bgr
        if self.mode == "LOST":
            self.relocalize(sightings, p_c, yaw)
            return
        matched = None
        tgt = self.gates.get(self.target)
        if tgt is not None:
            best = None
            for s in sightings:
                err = np.linalg.norm(s[2] - tgt.pos)
                if err < 0.6 + 0.12 * s[0].distance and (best is None or err < best[0]):
                    best = (err, s)
            if best is not None:
                matched = best[1]
                if self.on_sighting:
                    self.on_sighting(t_c, tgt.number, matched[1], matched[0].distance)
                self.fuse(tgt, matched, p_c, yaw)
        if self.mode == "ARM" and not self.gates:
            self.spot(t_arr, sightings)
        elif self.mode == "SEARCH" and abs(self.x[2] - self.search_height()) < 0.12:
            # Only once it is up at search height (seeing over furniture), and near gates
            # first: the next gate is rarely the far side of the room.
            far_ok = self.scan_t is not None and self.last_t - self.scan_t > 4.0
            self.spot(t_arr, [s for s in sightings if s is not matched
                              and (far_ok or s[0].distance < SPOT_RANGE)])

    def position_update(self, gate, s, p_c, yaw, apply=True, gate_nis=25.0):
        """Sighting of `gate` -> position + heading correction (or just its NIS if not apply)."""
        d, u = s[0], s[4]
        dist = d.distance
        los = u / max(np.linalg.norm(u), 1e-6)
        swing = self.attitude_swing()
        s_los, s_perp = 0.03 + 0.07 * dist, 0.03 + (0.05 + 0.5 * swing) * dist
        Rm = s_perp ** 2 * np.eye(3) + (s_los ** 2 - s_perp ** 2) * np.outer(los, los)
        RzT = rot(0.0, 0.0, yaw).T
        u_pred = RzT @ (gate.pos - p_c)
        H = np.zeros((3, 8))
        H[:, 0:3] = -RzT
        H[:, 7] = [u_pred[1], -u_pred[0], 0.0]
        return self.kalman(u - u_pred, H, Rm, gate_nis, apply)

    def fuse(self, gate, s, p_c, yaw):
        d, rel, _w, n = s[:4]
        gate.sightings += 1
        gate.last_seen = self.last_t
        self.seen_target = self.last_t
        dist = d.distance
        self.closest_seen = min(self.closest_seen, dist)
        # Range is the weak direction for a 50 cm gate in a noisy analog picture;
        # sideways/up-down errors come mostly from not knowing the tilt exactly (~3 deg).
        # While the drone is still swinging to a new tilt the model is least sure of it.
        # Compared in the drone's level frame: u = Rz(heading)^T (gate - drone),
        # so the sighting corrects heading as well as position.
        u, n_l = s[4], s[5]
        if self.position_update(gate, s, p_c, yaw) is not None and dist < 2.5:
            # Map learning: after the update, whatever still disagrees is partly the map's fault.
            p_new, _r, _p, yaw_new = self.state_at(self.last_t - VIDEO_DELAY)
            seen_at = p_new + rot(0.0, 0.0, yaw_new) @ u
            gate.pos += MAP_LEARN * (seen_at - gate.pos)
        # Which way the gate faces pins the heading down further - once the map is
        # settled (lap 2 on); on lap 1 the sightings are still teaching the map the facing.
        if 0.9 < dist < 3.0 and abs(math.atan2(u[1], u[0])) < 0.6:
            if self.lap > 1:
                a_meas = math.atan2(n_l[1], n_l[0])
                a_pred = wrap(math.atan2(gate.normal[1], gate.normal[0]) - yaw)
                Hf = np.zeros((1, 8))
                Hf[0, 7] = -1.0
                self.kalman(np.array([wrap(a_meas - a_pred)]), Hf, np.array([[(0.08 + 0.03 * dist) ** 2]]), 9.0)
            elif np.dot(n, gate.normal) > 0.7:
                nn = gate.normal + 0.15 * (n - gate.normal)
                gate.normal = nn / np.linalg.norm(nn)

    def kalman(self, y, H, Rm, gate_nis, apply=True):
        """Kalman update; returns the normalized innovation (None if rejected)."""
        if self.freeze_hover:
            # Sitting on the floor says nothing about hover throttle: decouple it so
            # this update leaves it (and its uncertainty) alone.
            hv = self.P[6, 6]
            self.P[6, :] = 0.0
            self.P[:, 6] = 0.0
            self.P[6, 6] = hv
        S = H @ self.P @ H.T + Rm
        nis = float(y @ np.linalg.solve(S, y))
        if nis > gate_nis:
            return None
        if not apply:
            return nis
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x += K @ y
        self.x[6] = clamp(self.x[6], 0.3, 0.9)
        self.x[7] = wrap(self.x[7])
        self.P = (np.eye(8) - K @ H) @ self.P
        self.P = 0.5 * (self.P + self.P.T)
        return nis

    def relocalize(self, sightings, p_c, yaw):
        """Lost (e.g. a bump spun it): match each sighting against every gate on the map
        of the same color and take the one that fits the widened estimate best."""
        best = None
        for s in sightings:
            for g in self.gates.values():
                if g.color != s[0].color:
                    continue
                nis = self.position_update(g, s, p_c, yaw, apply=False, gate_nis=16.0)
                if nis is not None and (best is None or nis < best[0]):
                    best = (nis, g, s)
        if best is None:
            return
        self.position_update(best[1], best[2], p_c, yaw, gate_nis=16.0)
        self.relocal_fixes += 1
        if self.relocal_fixes >= 3:
            self.log(f"[pilot] {self.last_t:6.2f} s  found itself again from gate {best[1].number}")
            self.set_mode("FLY", self.last_t)

    def lost(self, t):
        self.log(f"[pilot] {t:6.2f} s  lost sight of gate {self.target} - stopping to look around")
        self.P[0:3, 0:3] += np.diag([0.6, 0.6, 0.15]) ** 2
        self.P[3:6, 3:6] += np.eye(3) * 0.3 ** 2
        self.P[7, 7] += 0.5 ** 2
        self.relocal_fixes = 0
        self.set_mode("LOST", t)

    relocal_fixes = 0
    target_t = 0.0
    scan_t = None
    ground_z = 0.03                               # height (world frame) at which it sits on the floor
    freeze_hover = False                          # True while the floor holds it up (don't learn hover throttle)
    q_vel = 1.0                                   # how much to doubt the motion model's speed (process noise scale)
    min_z = MIN_HEIGHT                            # never fly lower than this, except when landing
    liftoff_t = None
    settled_n = 0
    retries = 0
    closest_seen = float("inf")                   # nearest sighting of the target gate on this approach

    def attitude_swing(self):
        """How far (rad) the tilt still has to go to reach the last command."""
        if not self.cmds:
            return 0.0
        c = self.cmds[-1]
        return math.hypot(c[1] * ANGLE_LIMIT - self.att[0], c[2] * ANGLE_LIMIT - self.att[1])

    def spot(self, t, sightings):
        """Exploration: confirm a new gate after a few consistent sightings."""
        for d, rel, w, n, *_ in sightings:
            if any(np.linalg.norm(w - g.pos) < 1.0 for g in self.gates.values()):
                continue
            self.candidates.append((t, w, n, d.distance, d.color))
        self.candidates = [c for c in self.candidates if c[0] > t - 0.6]
        if not self.candidates:
            return
        clusters = []
        for c in self.candidates:
            for cl in clusters:
                if np.linalg.norm(c[1] - np.mean([m[1] for m in cl], axis=0)) < 0.4:
                    cl.append(c)
                    break
            else:
                clusters.append([c])
        rng = lambda cl: float(np.mean([m[3] for m in cl]))
        confirmed = [cl for cl in clusters if len(cl) >= 4]
        if not confirmed:
            return
        close = min(confirmed, key=rng)
        # The next gate is the nearest new one: wait a moment if a nearer one is just appearing.
        if any(2 <= len(cl) < 4 and rng(cl) < rng(close) - 0.5 for cl in clusters):
            return
        if True:
            newest = close[-1]
            pos = np.mean([c[1] for c in close], axis=0)
            nrm = np.mean([c[2] for c in close], axis=0)
            nrm[2] = 0.0
            nrm /= np.linalg.norm(nrm)
            number = 1 if not self.gates else self.target
            self.gates[number] = Gate(number, pos, nrm, t)
            self.gates[number].color = newest[4]
            self.candidates = []
            self.log(f"[pilot] found gate {number} at ({pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f}) "
                     f"{newest[3]:.1f} m away, facing {math.degrees(math.atan2(nrm[1], nrm[0])):.0f} deg")
            if self.mode == "SEARCH":
                self.set_mode("FLY", self.last_t)

    # ------------------------------------------------------------ decisions
    def set_mode(self, mode, t):
        if mode != self.mode:
            self.log(f"[pilot] {t:6.2f} s  {self.mode} -> {mode}" + (f" (gate {self.target})" if mode in ("FLY", "SEARCH") else ""))
        self.mode = mode
        self.mode_t = t
        self.scan_t = None
        if mode == "FLY":
            self.target_t = t
            self.closest_seen = float("inf")

    def decide(self, t):
        p, v, h = self.x[:3], self.x[3:6], self.x[6]
        if self.mode == "WAIT":
            self.set_mode("ARM", t)
        if self.mode == "ARM":
            # Arm on the pad once gate 1 is in the map, throttle at zero.
            if 1 in self.gates and t - self.mode_t > 0.3:
                self.set_mode("TAKEOFF", t)
            return (0.0, 0.0, 0.0, 0.0, 1 in self.gates or t - self.mode_t > 0.1)
        if self.mode == "TAKEOFF":
            g1 = self.gates[1]
            target_z = g1.pos[2]
            if self.liftoff_t is None:
                # Spool up gently until the camera shows it climbing; keep adding throttle
                # if the hover guess was low (a tired battery needs more).
                if p[2] > 0.06 or t - self.mode_t > 3.0:
                    self.liftoff_t = t
                else:
                    lift = G * min(1.1 + 0.25 * (t - self.mode_t), 1.6)
                    ramp = min(1.0, (t - self.mode_t) / 0.4)
                    return (0.0, 0.0, 0.0, self.throttle_for(lift, h) * ramp, True)
            # Straight up to gate 1's height, facing it; only move on once settled there,
            # so gate 1 stays in the picture and the height estimate stays pinned to it.
            v_des = np.array([0.0, 0.0, clamp(1.5 * (target_z - p[2]), -0.4, TAKEOFF_CLIMB)])
            settled = abs(target_z - p[2]) < 0.08 and abs(v[2]) < 0.15
            self.settled_n = self.settled_n + 1 if settled else 0
            if self.settled_n > 20 or t - self.liftoff_t > 4.0:
                self.lap_start = t
                self.set_mode("FLY", t)
            else:
                to_gate = g1.pos - p
                return self.fly_velocity(v_des, math.atan2(to_gate[1], to_gate[0]), h)
        if self.mode == "LAND":
            return self.land(t, p, v, h)
        if self.mode == "LOST":
            if t - self.mode_t > 12.0:
                self.log("[pilot] could not find itself again - landing")
                self.set_mode("LAND", t)
            v_des = np.array([0.0, 0.0, clamp(Z_GAIN * (self.search_height() - p[2]), -0.6, 0.6)])
            return self.fly_velocity(v_des, None, h, yaw_rate=0.7 * SEARCH_YAW_RATE)
        if self.mode == "DONE":
            return (0.0, 0.0, 0.0, 0.0, False)
        if self.mode == "SEARCH":
            hold_z = self.search_height()
            if t - self.mode_t > 8.0:
                self.log("[pilot] could not find the next gate - landing")
                self.set_mode("LAND", t)
                return (0.0, 0.0, 0.0, self.throttle_for(G, h), True)
            v_des = np.array([0.0, 0.0, clamp(Z_GAIN * (hold_z - p[2]), -0.6, 0.6)])
            # Stop and climb looking straight ahead first; turn (course runs left) once up there.
            at_height = abs(p[2] - hold_z) < 0.12
            if at_height and self.scan_t is None:
                self.scan_t = t
            yaw_rate = 0.0
            if self.scan_t is not None and t - self.scan_t > 0.4:
                yaw_rate = SEARCH_YAW_RATE if np.linalg.norm(v[:2]) < 0.6 else 0.3 * SEARCH_YAW_RATE
            return self.fly_velocity(v_des, None, h, yaw_rate=yaw_rate)
        # FLY toward the target gate.
        g = self.gates.get(self.target)
        if g is None:
            self.set_mode("SEARCH", t)
            return self.sticks
        if self.lap > 1 and t - max(self.seen_target or 0.0, self.target_t) > LOST_AFTER:
            self.lost(t)
            return self.sticks
        n = g.normal
        lat_axis = np.array([-n[1], n[0], 0.0])
        r = p - g.pos
        d_al = -float(np.dot(r, n))
        e_lat = float(np.dot(r, lat_axis))
        e_z = float(r[2])
        # Once committed it keeps steering for the center and goes through (a whoop that
        # clips the frame usually bounces on); only a clear miss means going back.
        # It must also have seen the gate up close on this approach: flying over or past a
        # gate it lost sight of early is a miss, not a pass.
        lined_up = abs(e_lat) < 0.45 and abs(e_z) < 0.45
        if d_al < -PASS_MARGIN and lined_up and self.closest_seen < SEEN_CLOSE and not self.reapproach:
            self.gate_passed(t, g, e_lat, e_z)
            return self.sticks
        if not self.reapproach and d_al < -PASS_MARGIN:
            self.retries += 1
            why = "never saw it up close" if lined_up else f"{e_lat:+.2f}, {e_z:+.2f} off"
            if self.retries > MAX_RETRIES:
                self.log(f"[pilot] {t:6.2f} s  missed gate {g.number} {self.retries} times ({why}) - landing")
                self.set_mode("LAND", t)
                return self.sticks
            self.reapproach = True
            self.log(f"[pilot] {t:6.2f} s  missed gate {g.number} ({why}) - going back to try again")
        if self.reapproach:
            goal = g.pos - 1.2 * n
            to = goal - p
            if np.linalg.norm(to) < 0.3:
                self.reapproach = False
            v_des = to / max(np.linalg.norm(to), 1e-6) * min(1.0, 1.5 * np.linalg.norm(to))
            look = math.atan2(n[1], n[0])
            self.status = f"gate {self.target}  re-lining up"
            return self.fly_velocity(v_des, look, h)
        v_gate = g.speed if (g.speed and self.lap > 1) else LAP_SPEEDS[min(self.lap - 1, len(LAP_SPEEDS) - 1)]
        if self.lap == 1:
            v_gate = LAP_SPEEDS[0]
        if d_al > COMMIT_DIST:
            # Slide onto the gate's center line first, then go: the farther off the line
            # (for how close it is), the slower it moves toward the gate.
            v_al = v_gate * clamp((d_al - 0.3) / (3.0 * abs(e_lat) + 0.3), 0.15, 1.0)
            lost = self.seen_target is None or t - self.seen_target > 1.5
            if lost and g.sightings < 3:
                v_al = min(v_al, 0.5)
            unseen = self.seen_target is None or t - self.seen_target > 0.5
            if unseen and d_al < 3.0:                 # flying on the map alone: don't charge in
                v_al = min(v_al, 1.2)
        else:
            # Final stretch (the gate fills the view): full speed only when centered -
            # a duct clipping the frame spins a 25 g whoop like a top.
            off = max(abs(e_lat), abs(e_z))
            v_al = max(v_gate, 0.8) * clamp(1.0 - (off - 0.07) / 0.15, 0.25, 1.0)
        v_lat = -clamp(LAT_GAIN * e_lat, -(0.8 * v_gate + 0.3), 0.8 * v_gate + 0.3)
        z_goal = clamp(g.pos[2], MIN_HEIGHT, MAX_HEIGHT)
        last = self.gates.get(self.passed)
        if last is not None and last is not g and np.linalg.norm((p - last.pos)[:2]) < CLEAR_AFTER:
            # Hold height until clear of the gate just flown through: whatever it stands on
            # (a table, a box) is right below.
            z_goal = max(z_goal, last.pos[2] - 0.1)
        v_z = clamp(-Z_GAIN * (p[2] - z_goal), -1.0, 1.0)
        v_des = v_al * n + v_lat * lat_axis + np.array([0.0, 0.0, v_z])
        to_gate = g.pos - p
        look = math.atan2(to_gate[1], to_gate[0]) if d_al > COMMIT_DIST else math.atan2(n[1], n[0])
        self.status = f"gate {self.target}  {d_al:4.1f} m  off {e_lat:+.2f} / {e_z:+.2f}"
        return self.fly_velocity(v_des, look, h)

    def search_height(self):
        """Heights are only trustworthy relative to gates. Look from a bit above the lowest
        gate mapped (the floor gates): high enough to see over a table, low enough that
        the up-tilted camera still sees floor gates close by."""
        if not self.gates:
            return SEARCH_ABOVE + 0.4
        z = min(g.pos[2] for g in self.gates.values()) + SEARCH_ABOVE
        last = self.gates.get(self.passed)
        # never sink below the gate just flown through (it may stand on furniture)
        return max(z, last.pos[2] - 0.1) if last else z

    def throttle_for(self, a_thrust, h):
        o = h * math.sqrt(max(a_thrust, 0.0) / G)
        return clamp((o - DSHOT_IDLE) / (1.0 - DSHOT_IDLE), 0.0, 1.0)

    def fly_velocity(self, v_des, look, h, yaw_rate=None, landing=False):
        p, v = self.x[:3], self.x[3:6]
        speed = np.linalg.norm(v)
        acc = VEL_GAIN * (v_des - v) + (DRAG_LIN + DRAG_QUAD * speed) * v
        if p[2] < self.min_z and not landing:
            acc[2] = max(acc[2], 3.0 * (self.min_z - p[2]) * 4.0)
        a_h = np.linalg.norm(acc[:2])
        a_max = G * math.tan(MAX_TILT)
        if a_h > a_max:
            acc[:2] *= a_max / a_h
        acc[2] = clamp(acc[2], -4.0, 6.0)
        f = np.array([math.cos(self.yaw), math.sin(self.yaw)])
        left = np.array([-math.sin(self.yaw), math.cos(self.yaw)])
        a_f, a_l = float(acc[:2] @ f), float(acc[:2] @ left)
        up = G + acc[2]
        pitch = math.atan2(a_f, up)
        roll = math.atan2(-a_l, math.hypot(a_f, up))
        thrust = math.sqrt(a_f ** 2 + a_l ** 2 + up ** 2)
        thr = self.throttle_for(thrust, h)
        if yaw_rate is None:
            yaw_rate = clamp(YAW_GAIN * wrap(look - self.yaw), -YAW_RATE_LIMIT, YAW_RATE_LIMIT)
        yaw_stick = clamp(-yaw_rate / YAW_RATE_MAX, -1.0, 1.0)
        return (clamp(roll / ANGLE_LIMIT, -1, 1), clamp(pitch / ANGLE_LIMIT, -1, 1), yaw_stick, thr, True)

    passed = None                                     # number of the last gate flown through

    def gate_passed(self, t, g, e_lat, e_z):
        self.reapproach = False
        self.retries = 0
        self.passed = g.number
        err = math.hypot(e_lat, e_z)
        self.pass_errors.append(err)
        self.log(f"[pilot] {t:6.2f} s  through gate {g.number} (lap {self.lap}), "
                 f"{err * 100:.0f} cm from center by its own estimate")
        if self.lap > 1:                              # per-gate speed learning
            base = g.speed or LAP_SPEEDS[min(self.lap - 1, len(LAP_SPEEDS) - 1)]
            g.speed = min(SPEED_CAP, base + SPEED_STEP) if err < 0.12 else max(1.0, base - SPEED_STEP)
        nxt = g.number % self.gate_count + 1
        if g.number == 1 and self.lap_start is not None and len(self.gates) >= self.gate_count and self.target_lap_done:
            lap_time = t - self.lap_start
            self.lap_times.append(lap_time)
            self.log(f"[pilot] LAP {self.lap} done in {lap_time:.2f} s (its own clock, gate 1 to gate 1)")
            self.lap += 1
            self.lap_start = t
            if self.lap > self.laps:
                self.target = 1
                self.set_mode("LAND", t)
                self.land_from = (g.pos.copy(), g.normal.copy())
                return
        if g.number == 1:
            self.target_lap_done = False
        if g.number == self.gate_count:
            self.target_lap_done = True
        self.target = nxt
        self.seen_target = None
        if nxt in self.gates:
            # Gates on the map are only roughly placed relative to each other: let the
            # camera's first sightings of the next gate count for more.
            self.P[0:2, 0:2] += np.eye(2) * MAP_ERROR ** 2
            self.P[2, 2] += 0.08 ** 2
        self.set_mode("FLY" if nxt in self.gates else "SEARCH", t)

    target_lap_done = False

    def land(self, t, p, v, h):
        pos, n = getattr(self, "land_from", (p.copy(), np.array([math.cos(self.yaw), math.sin(self.yaw), 0.0])))
        spot = pos + 1.3 * n
        spot[2] = p[2]
        to = spot - p
        settle = t - self.mode_t > 1.8 or np.linalg.norm(to[:2]) < 0.2
        if not settle:
            v_des = np.clip(to * 1.5, -1.0, 1.0)
            v_des[2] = 0.0
            return self.fly_velocity(v_des, None, h, yaw_rate=0.0)
        v_des = np.array([0.0, 0.0, -0.35])
        if p[2] < 0.10 or t - self.mode_t > 7.0:
            # Close to the floor: cut the motors (a whoop just drops the last few cm), then disarm.
            if self.cut_t is None:
                self.cut_t = t
            if t - self.cut_t > 0.5:
                self.set_mode("DONE", t)
                self.done = True
                return (0.0, 0.0, 0.0, 0.0, False)
            return (0.0, 0.0, 0.0, 0.0, True)
        return self.fly_velocity(v_des, None, h, yaw_rate=0.0, landing=True)

    cut_t = None

    # ------------------------------------------------------------ debug view
    def view(self, size=(400, 300)):
        """What the pilot sees: the received analog picture + its detections + status."""
        if self.last_frame is None:
            return None
        img = cv2.resize(self.last_frame, size, interpolation=cv2.INTER_AREA)
        k = size[0] / self.last_frame.shape[1]
        for d, _rel, w, *_ in self.last_det:
            pts = (d.corners * k).astype(np.int32).reshape(-1, 1, 2)
            tgt = self.gates.get(self.target)
            is_tgt = tgt is not None and np.linalg.norm(w - tgt.pos) < 0.6 + 0.12 * d.distance
            color = (255, 140, 0) if is_tgt else (0, 255, 0)
            cv2.polylines(img, [pts], True, color, 2)
            x, y = pts[0][0]
            cv2.putText(img, f"{d.distance:.1f}m", (int(x), int(max(10, y - 4))), cv2.FONT_HERSHEY_SIMPLEX,
                        0.4, color, 1, cv2.LINE_AA)
        cv2.putText(img, f"AI {self.mode}  lap {self.lap}/{self.laps}  {self.status}", (6, 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(img, "green = gate  blue = gate it is flying to", (6, size[1] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1, cv2.LINE_AA)
        return img
