"""ground_pilot - fly the Air65 from a camera on the ground (no FPV receiver needed).

Author: Nicholas Stafford, built with Claude Code

A webcam or a phone (as a webcam) on a tripod watches the flying area, at about
the height the drone will hover. The AI finds the whoop by its light-blue ducts,
works out where it is (direction from the pixel, distance from how big it looks)
and holds it on a target - the same way labs fly drones with motion-capture
cameras:
  tracker    color blob -> position in the room, every camera frame
  filter     smooths the position and gets the speed from how it changes (alpha-beta,
             gentler on distance, which is the noisy direction); looks ahead by the
             camera + radio delay
  control    position -> speed -> tilt and throttle (Betaflight angle mode); the
             hover throttle is learned in flight (it rises as the battery sags)
Heading is never seen: the drone starts FACING AWAY from the camera and the AI
never yaws, so "forward" for the drone is "away" for the camera.

World frame = the camera's level frame: origin at the lens, x straight ahead
(level), y to the camera's left, z up.

Missions (relative to where it took off):
  hold   take off to HOVER_HEIGHT and hold the spot, land
  box    hold, a 1 m x 0.4 m rectangle facing the camera, 0.6 m out and back, hold, land
(every target stays well inside the camera's picture - the box is sized for a camera
 ~2.2 m behind the take-off spot at about hover height)
"""
import math

import cv2
import numpy as np

from air65_pilot import ANGLE_LIMIT, DSHOT_IDLE, G, LINK_DELAY, YAW_RATE_MAX, clamp, rot  # noqa: F401

DRONE_WIDTH = 0.085          # m, duct-to-duct seen from behind (calibrated on the pad from a measured distance)
DUCT_HSV = ((90, 45, 40), (110, 255, 255))   # light-blue ducts (OpenCV hue 0-180); real mode samples it from a click
MIN_BLOB = 6                 # px area
TRACK_GATE_PX = 70           # px: with several candidates, the one this close to the prediction
HOVER_GUESS = 0.45           # motor output to hover on a fresh LAVA LiHV pack
HOVER_HEIGHT = 0.7           # m above the take-off spot
REACH = 0.12                 # m, waypoint reached
HOLD_TIME = 1.5              # s at each waypoint
LOST_HOVER = 0.4             # s without a sighting -> level, hover throttle
LOST_LAND = 1.5              # s without a sighting -> land
RANGE_LIMITS = (0.8, 5.0)    # m from the camera: outside this it lands
ALPHA = np.array([0.30, 0.60, 0.60])         # filter: how much each new sighting moves the position (x = distance)
BETA = np.array([0.04, 0.22, 0.22])          # ... and the speed
SPEED_GAIN = np.array([1.0, 1.5, 1.5])       # 1/s, position error -> speed
SPEED_MAX = np.array([0.35, 0.5, 0.35])      # m/s
ACCEL_GAIN = np.array([2.0, 2.5, 3.0])       # 1/s, speed error -> acceleration
MAX_TILT = math.radians(20.0)
HOVER_LEARN = 0.04           # motor output per (m of height error x s)
MISSIONS = {
    "hold": [(0.0, 0.0, HOVER_HEIGHT, 10.0)],
    "box": [(0.0, 0.0, HOVER_HEIGHT, 3.0),
            (0.0, 0.5, HOVER_HEIGHT, HOLD_TIME), (0.0, 0.5, HOVER_HEIGHT + 0.4, HOLD_TIME),
            (0.0, -0.5, HOVER_HEIGHT + 0.4, HOLD_TIME), (0.0, -0.5, HOVER_HEIGHT, HOLD_TIME),
            (0.0, 0.0, HOVER_HEIGHT, HOLD_TIME),
            (0.6, 0.0, HOVER_HEIGHT, HOLD_TIME), (0.0, 0.0, HOVER_HEIGHT, 3.0)],
}


def output(thr):
    return DSHOT_IDLE + (1.0 - DSHOT_IDLE) * thr


def throttle_for(a_thrust, hover_out):
    o = hover_out * math.sqrt(max(a_thrust, 0.0) / G)
    return clamp((o - DSHOT_IDLE) / (1.0 - DSHOT_IDLE), 0.0, 1.0)


class GroundTracker:
    """Finds the whoop in the ground camera's picture and measures where it is."""

    def __init__(self, width, height, fov=None, K=None, dist=None, tilt_down=0.0):
        if K is None:
            f = (width / 2) / math.tan(fov / 2)
            K = np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]])
        self.K, self.dist = np.asarray(K, float), (None if dist is None else np.asarray(dist, float))
        self.f = self.K[0, 0]
        self.width, self.height = width, height
        # optical (x right, y down, z fwd) -> camera body (x fwd, y left, z up) -> level (camera pitched down)
        optical_to_body = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)
        self.R = rot(0.0, tilt_down, 0.0) @ optical_to_body
        self.lo, self.hi = np.array(DUCT_HSV[0], np.uint8), np.array(DUCT_HSV[1], np.uint8)
        self.drone_width = DRONE_WIDTH
        self.kernel = np.ones((5, 5), np.uint8)
        self.last_mask = None

    def sample_color(self, bgr, x, y):
        """Real mode: the user clicked the drone - learn its color from the pixels around the click."""
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        patch = hsv[max(0, y - 6):y + 7, max(0, x - 6):x + 7].reshape(-1, 3).astype(int)
        patch = patch[patch[:, 1] > 40]                      # ignore grey/white bits
        if len(patch) < 5:
            return False
        h, s, v = np.median(patch, axis=0)
        self.lo = np.array([max(0, h - 10), max(30, s - 70), max(40, v - 90)], np.uint8)
        self.hi = np.array([min(179, h + 10), 255, 255], np.uint8)
        return True

    def find(self, bgr, predict_px=None, expect_w=None):
        """Blobs of drone color (nearest the prediction first): [(cx, cy, width_px, area)].
        expect_w: how wide (px) the drone should look right now - caps how much gets merged."""
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.lo, self.hi)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel)
        self.last_mask = mask
        n, _lab, stats, _cent = cv2.connectedComponentsWithStats(mask)
        parts = []
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            if area < 3 or w > 0.4 * self.width:
                continue
            parts.append([float(x), float(y), float(x + w), float(y + h), float(area)])
        # The four ducts often show up as separate pieces: merge pieces that sit within
        # about one drone-width of each other into one drone (but never bigger than it should look).
        parts.sort(key=lambda q: -q[4])
        blobs = []
        cap = 1.5 * expect_w if expect_w else float("inf")
        while parts:
            x0, y0, x1, y1, area = parts.pop(0)
            reach = max(8.0, 0.9 * (x1 - x0))
            merged = True
            while merged:
                merged = False
                for q in list(parts):
                    if max(x1, q[2]) - min(x0, q[0]) > cap or max(y1, q[3]) - min(y0, q[1]) > cap:
                        continue
                    if q[0] < x1 + reach and q[2] > x0 - reach and q[1] < y1 + reach and q[3] > y0 - reach:
                        x0, y0, x1, y1 = min(x0, q[0]), min(y0, q[1]), max(x1, q[2]), max(y1, q[3])
                        area += q[4]
                        parts.remove(q)
                        merged = True
            if area >= MIN_BLOB:
                blobs.append(((x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, area))
        if predict_px is not None:
            blobs.sort(key=lambda b: math.hypot(b[0] - predict_px[0], b[1] - predict_px[1]))
        else:
            blobs.sort(key=lambda b: -b[3])
        return blobs

    def measure(self, blob):
        """Blob -> position in the camera's level frame and its distance."""
        cx, cy, w, _a = blob
        rng = self.f * self.drone_width / max(w, 1.0)
        if self.dist is not None:
            pt = cv2.undistortPoints(np.array([[[cx, cy]]], float), self.K, self.dist).reshape(2)
        else:
            pt = np.array([(cx - self.K[0, 2]) / self.f, (cy - self.K[1, 2]) / self.f])
        ray = np.array([pt[0], pt[1], 1.0])
        ray /= np.linalg.norm(ray)
        return self.R @ (ray * rng), rng

    def project(self, p):
        """Where a point in the level frame shows up in the picture (pixels), or None if behind."""
        o = self.R.T @ p
        if o[2] < 0.2:
            return None
        return (self.K[0, 0] * o[0] / o[2] + self.K[0, 2], self.K[1, 1] * o[1] / o[2] + self.K[1, 2])


class GroundPilot:
    """Position hold and simple missions from a camera on the ground."""

    def __init__(self, tracker, pad_distance, mission="box", log=print, trace=False):
        self.tracker = tracker
        self.pad_distance = pad_distance          # m, tape-measured lens -> drone on the pad
        self.mission = MISSIONS[mission]
        self.mission_name = mission
        self.log, self.trace = log, trace
        self.video_delay = 0.10                   # s, webcam picture delay (set by the runner)
        self.p = np.zeros(3)                      # filtered position at the last sighting's capture time
        self.v = np.zeros(3)
        self.t_meas = None                        # capture time of the last sighting
        self.hover = HOVER_GUESS
        self.start = None
        self.mode, self.mode_t = "WAIT", 0.0
        self.wp, self.wp_reached = 0, None
        self.seen = None
        self.init_hits, self.widths = [], []
        self.last_blob, self.last_frame = None, None
        self.frames = self.track_frames = 0
        self.status = ""
        self.done = False
        self.liftoff_t = None
        self.cut_t = None
        self.next_trace = 0.0
        self.on_sighting = None                   # (sim debug hook, unused here)

    @property
    def x(self):
        """[position now, speed, hover output, heading] - for reports and HUDs."""
        return np.concatenate([self.now(self.last_t if hasattr(self, "last_t") else 0.0), self.v, [self.hover, 0.0]])

    def now(self, t):
        """Best guess of where it is right now: last sighting + speed x (time since + radio delay)."""
        if self.t_meas is None:
            return self.p.copy()
        ahead = clamp(t - self.t_meas + LINK_DELAY, 0.0, 0.5)
        return self.p + self.v * ahead

    def set_mode(self, mode, t):
        if mode != self.mode:
            self.log(f"[pilot] {t:6.2f} s  {self.mode} -> {mode}")
        self.mode, self.mode_t = mode, t

    # -------------------------------------------------------- main loop
    def update(self, t, frames):
        """Call ~100 times a second with new frames [(arrival time, BGR)]; returns sticks
        (roll, pitch, yaw, throttle 0..1, arm) - same as the FPV pilot."""
        self.last_t = t
        for t_arr, bgr in frames:
            self.vision(t_arr, bgr)
        sticks = self.decide(t)
        if self.trace and t >= self.next_trace and self.start is not None:
            self.next_trace = t + 0.1
            q = self.now(t) - self.start
            self.log(f"[trace {t:6.2f}] {self.mode:8s} rel=({q[0]:+.2f},{q[1]:+.2f},{q[2]:+.2f}) "
                     f"v=({self.v[0]:+.2f},{self.v[1]:+.2f},{self.v[2]:+.2f}) hov={self.hover:.3f} "
                     f"sticks=({sticks[0]:+.2f},{sticks[1]:+.2f},{sticks[3]:.2f})")
        return sticks

    # -------------------------------------------------------- seeing
    def vision(self, t_arr, bgr):
        t_c = t_arr - self.video_delay
        self.frames += 1
        self.last_frame = bgr
        guess = self.now(t_c - LINK_DELAY) if self.start is not None else None
        predict = self.tracker.project(guess) if guess is not None else None
        # How big it should look - never assume it's much farther than the mission goes, or a
        # too-far guess would shrink this, merge less, and make the next guess farther still.
        expect_w = (self.tracker.f * self.tracker.drone_width /
                    clamp(float(np.linalg.norm(guess)), 0.5, float(np.linalg.norm(self.start)) + 1.0)
                    if guess is not None else None)
        blobs = self.tracker.find(bgr, predict, expect_w)
        if not blobs:
            return
        blob = blobs[0]
        # One drone-colored blob in the picture = it's the drone; with several, the nearest to the prediction.
        if predict is not None and len(blobs) > 1 and \
                math.hypot(blob[0] - predict[0], blob[1] - predict[1]) > TRACK_GATE_PX:
            return
        self.last_blob = blob
        if self.start is None:
            self.init_hits.append(blob)
            return
        self.widths = (self.widths + [blob[2]])[-5:]
        meas, _rng = self.tracker.measure((blob[0], blob[1], float(np.median(self.widths)), blob[3]))
        dt = clamp(t_c - self.t_meas, 0.01, 0.2) if self.t_meas is not None else 0.033
        pred = self.p + self.v * dt
        r = meas - pred
        self.p = pred + ALPHA * r
        self.v = self.v + BETA * r / dt
        if self.mode in ("WAIT", "ARM") or (self.mode == "TAKEOFF" and self.liftoff_t is None):
            self.v[:] = 0.0                       # on the floor
        self.t_meas = t_c
        self.seen = self.last_t
        self.track_frames += 1

    # -------------------------------------------------------- deciding
    def decide(self, t):
        if self.mode == "WAIT":
            self.set_mode("ARM", t)
        if self.mode == "ARM":
            # On the pad: calibrate the drone's apparent size from the measured distance, then start.
            if len(self.init_hits) >= 8:
                hits = np.array(self.init_hits[-8:])
                cx, cy, w = float(np.median(hits[:, 0])), float(np.median(hits[:, 1])), float(np.median(hits[:, 2]))
                self.tracker.drone_width = self.pad_distance * w / self.tracker.f
                self.p, _ = self.tracker.measure((cx, cy, w, 0.0))
                self.v = np.zeros(3)
                self.t_meas = t - self.video_delay
                self.start = self.p.copy()
                self.widths = [w]
                self.seen = t
                self.log(f"[pilot] found the drone {self.pad_distance:.2f} m away; "
                         f"it looks {w:.1f} px wide -> drone width {self.tracker.drone_width * 100:.1f} cm")
                self.set_mode("TAKEOFF", t)
            return (0.0, 0.0, 0.0, 0.0, True)
        if self.mode == "DONE":
            return (0.0, 0.0, 0.0, 0.0, False)
        p = self.now(t)
        if self.mode == "LAND":
            return self.land(t, p)

        # Safety: lost sight of it, or too close / too far from the camera.
        since = t - (self.seen or t)
        if self.mode in ("TAKEOFF", "MISSION") and (since > LOST_LAND or not RANGE_LIMITS[0] < p[0] < RANGE_LIMITS[1]):
            why = f"lost sight of it for {since:.1f} s" if since > LOST_LAND else f"{p[0]:.1f} m from the camera"
            self.log(f"[pilot] {t:6.2f} s  {why} - landing")
            self.set_mode("LAND", t)
            return self.land(t, p)
        if since > LOST_HOVER:
            self.status = "can't see it - holding level"
            return (0.0, 0.0, 0.0, throttle_for(G, self.hover), True)

        if self.mode == "TAKEOFF":
            if self.liftoff_t is None:
                if p[2] > self.start[2] + 0.06 or t - self.mode_t > 4.0:
                    self.liftoff_t = t
                    # it left the floor at about this throttle: a good first hover guess
                    self.hover = clamp(output(self.sticks_thr) / 1.12, 0.3, 0.7)
                    self.set_mode("MISSION", t)
                    self.wp, self.wp_reached = 0, None
                else:
                    lift = G * min(1.0 + 0.12 * (t - self.mode_t), 1.4)
                    self.sticks_thr = throttle_for(lift, self.hover) * min(1.0, (t - self.mode_t) / 0.5)
                    return (0.0, 0.0, 0.0, self.sticks_thr, True)
        # MISSION: fly to each waypoint and hold it
        target = self.target_now()
        err = target - p
        dist = float(np.linalg.norm(err))
        if dist < REACH and self.wp_reached is None:
            self.wp_reached = t
        if self.wp_reached is not None and t - self.wp_reached > self.mission[self.wp][3]:
            self.wp += 1
            self.wp_reached = None
            if self.wp >= len(self.mission):
                self.log(f"[pilot] {t:6.2f} s  mission '{self.mission_name}' done - landing")
                self.set_mode("LAND", t)
                return self.land(t, p)
            nx, ny, nz, _ = self.mission[self.wp]
            self.log(f"[pilot] {t:6.2f} s  waypoint {self.wp + 1}/{len(self.mission)}: "
                     f"{nx:+.1f} out, {ny:+.1f} left, {nz:.1f} up")
        self.status = f"waypoint {self.wp + 1}/{len(self.mission)}  {dist * 100:3.0f} cm off"
        return self.fly_to(t, err)

    sticks_thr = 0.0

    def fly_to(self, t, err, landing=False):
        """Position error (m) -> sticks. The nose stays pointing away from the camera."""
        v_des = np.clip(SPEED_GAIN * err, -SPEED_MAX, SPEED_MAX)
        if landing:
            v_des[2] = -0.3
        acc = ACCEL_GAIN * (v_des - self.v)
        a_max = G * math.tan(MAX_TILT)
        a_h = math.hypot(acc[0], acc[1])
        if a_h > a_max:
            acc[:2] *= a_max / a_h
        acc[2] = clamp(acc[2], -3.0, 4.0)
        if not landing and self.liftoff_t is not None and t - self.liftoff_t > 0.5:
            self.hover = clamp(self.hover + HOVER_LEARN * err[2] * 0.01, 0.3, 0.75)   # learn hover throttle
        up = G + acc[2]
        pitch = math.atan2(acc[0], up)                 # forward (away from the camera) = pitch forward
        roll = math.atan2(-acc[1], math.hypot(acc[0], up))
        thr = throttle_for(math.sqrt(acc[0] ** 2 + acc[1] ** 2 + up ** 2), self.hover)
        return (clamp(roll / ANGLE_LIMIT, -1, 1), clamp(pitch / ANGLE_LIMIT, -1, 1), 0.0, thr, True)

    def target_now(self):
        if self.start is None or self.mode != "MISSION":
            return None
        wx, wy, wz, _ = self.mission[min(self.wp, len(self.mission) - 1)]
        return self.start + np.array([wx, wy, wz])

    def land(self, t, p):
        """Straight down from where it is, then motors off."""
        floor = self.start[2] if self.start is not None else p[2]
        blind = self.seen is None or t - self.seen > LOST_HOVER
        if p[2] < floor + 0.06 or t - self.mode_t > (2.5 if blind else 6.0):
            if self.cut_t is None:
                self.cut_t = t
            if t - self.cut_t > 0.5:
                self.set_mode("DONE", t)
                self.done = True
                return (0.0, 0.0, 0.0, 0.0, False)
            return (0.0, 0.0, 0.0, 0.0, True)
        if blind:                                       # can't see it: sink gently on slightly less than hover
            return (0.0, 0.0, 0.0, throttle_for(G * 0.85, self.hover), True)
        err = np.array([0.0, 0.0, floor - p[2]])
        return self.fly_to(t, err, landing=True)

    # -------------------------------------------------------- picture for the screen
    def view(self, size=(640, 360)):
        if self.last_frame is None:
            return None
        img = cv2.resize(self.last_frame, size, interpolation=cv2.INTER_AREA)
        k = size[0] / self.last_frame.shape[1]
        if self.last_blob is not None:
            cx, cy, w, _a = self.last_blob
            cv2.circle(img, (int(cx * k), int(cy * k)), max(6, int(w * k * 0.8)), (0, 255, 0), 2)
        tgt = self.target_now()
        if tgt is not None:
            px = self.tracker.project(tgt)
            if px is not None:
                cv2.drawMarker(img, (int(px[0] * k), int(px[1] * k)), (255, 140, 0), cv2.MARKER_CROSS, 18, 2)
        if self.start is not None:
            q = self.now(getattr(self, "last_t", 0.0)) - self.start
            cv2.putText(img, f"{q[0]:+.2f} m out  {q[1]:+.2f} m left  {q[2]:+.2f} m up   hover {self.hover:.2f}",
                        (8, size[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(img, f"AI {self.mode}  {self.status}", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(img, "green = drone it tracks   blue cross = where it should be", (8, 36),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
        return img
