"""air65_sim - Air65 Practice: an AI pilot on a laptop flies a BetaFPV Air65.

Author:  Nicholas Stafford, built with Claude Code
Webots:  R2025a, Python
Files:   air65_sim.py       (this file: the world around the drone - aerodynamics,
                             the radio links, the referee, the HUD and the report)
         betaflight_sim.py  (on the drone: Betaflight angle mode, motors, 1S battery)
         fpv_link.py        (5.8 GHz video to the laptop, trainer-port sticks back)
         ../../pilot/air65_pilot.py  (the AI pilot - the code that will fly the real drone)

The split mirrors the real hardware: the pilot only gets the delayed, noisy
analog picture and only sends sticks. Ground truth is used for the physics
Webots lacks (body and rotor drag) and, like a race timing system, for scoring.

Environment variables (headless testing):
  AIR65_AUTOQUIT=1   quit Webots when the run ends
  AIR65_LAPS=n       laps (overrides --laps in the world)
  AIR65_SEED=n       noise seed (default 7)
  AIR65_TRACE=1      print the pilot's estimate and sticks every 0.1 s
  AIR65_TEST=fc      no AI: scripted sticks to check the flight controller and physics
  AIR65_TIMEOUT=s    give up after this many seconds (default 150)
  AIR65_MISSION=x    ground-camera mode mission: hold or box (overrides --mission)

Modes (controllerArgs): --mode=fpv (default, gate racing from the drone's own camera)
or --mode=groundcam (a phone/webcam on a tripod watches the drone; pilot/ground_pilot.py).
"""
import math
import os
import sys

from controller import Display, Supervisor

try:
    import cv2
    import numpy as np
except ImportError as missing:
    print(f"ERROR: {missing}. Air65 Practice needs numpy and OpenCV - install them with:\n"
          f"    pip install numpy opencv-python\nthen press Reset and Play in Webots.")
    sys.exit(1)

from betaflight_sim import FlightController
from fpv_link import StickLink, VideoLink

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "pilot"))
from air65_pilot import Air65Pilot, rot  # noqa: E402
from ground_pilot import GroundPilot, GroundTracker  # noqa: E402

GROUND_VIDEO_DELAY = 0.10             # s, USB webcam / phone-as-webcam picture delay

AIR_DENSITY = 1.225
DRAG_AREA = (0.0055, 0.0055, 0.009)   # Cd*A (m^2) along body X, Y, Z: ducts make a whoop draggy
ROTOR_DRAG = 0.25                     # 1/s, blade-flapping drag on in-plane speed (x mass)
AERO_PERIOD = 4                       # steps between drag updates (impulse scaled to match)
PILOT_PERIOD = 10                     # ms, the laptop loop runs at 100 Hz
CAMERA_PERIOD = 33                    # ms, ~30 fps analog video
COUNTDOWN = 3.0                       # s before the AI switch on the radio is flipped
WHOOP_RADIUS = 0.045                  # m, duct-to-duct half width
WINDOW = "Air65 - what the AI pilot sees"


def euler_from_quaternion(q):
    x, y, z, w = q
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll, pitch, yaw


class RefGate:
    def __init__(self, node):
        self.node = node
        self.number = node.getField("number").getSFInt32()
        self.size = node.getField("size").getSFFloat()
        bottom = node.getField("bottom").getSFFloat()
        T = np.array(node.getPosition())
        R = np.array(node.getOrientation()).reshape(3, 3)
        self.normal = R[:, 0]
        self.lateral = R[:, 1]
        self.center = T + R[:, 2] * (bottom + self.size / 2)
        self.name = node.getField("name").getSFString()
        self.prev_side = None


class Air65Sim:
    def __init__(self):
        self.robot = Supervisor()
        self.dt_ms = int(self.robot.getBasicTimeStep())
        self.dt = self.dt_ms / 1000.0
        self.seed = int(os.environ.get("AIR65_SEED", "7"))
        self.autoquit = os.environ.get("AIR65_AUTOQUIT") == "1"
        self.test = os.environ.get("AIR65_TEST", "")
        self.timeout = float(os.environ.get("AIR65_TIMEOUT", "150"))
        laps, self.mode, mission = 3, "fpv", "box"
        for a in sys.argv[1:]:
            if a.startswith("--laps="):
                laps = int(a.split("=")[1])
            if a.startswith("--mode="):
                self.mode = a.split("=")[1]
            if a.startswith("--mission="):
                mission = a.split("=")[1]
        mission = os.environ.get("AIR65_MISSION", mission)
        self.laps = int(os.environ.get("AIR65_LAPS", laps))
        self.ground = self.mode == "groundcam"
        self.node = self.robot.getSelf()
        self.mass = self.node.getField("mass").getSFFloat()
        self.camera = self.robot.getDevice("camera")
        self.gyro = self.robot.getDevice("gyro")
        self.gyro.enable(self.dt_ms)
        self.imu = self.robot.getDevice("inertial unit")
        self.imu.enable(self.dt_ms)
        self.display = self.robot.getDevice("vision")
        self.fc = FlightController(self.robot, self.dt)
        self.sticks = StickLink(self.seed)
        trace = os.environ.get("AIR65_TRACE") == "1"
        if self.ground:
            # The phone/webcam on the tripod: its frames arrive through the receiver.
            self.receiver = self.robot.getDevice("receiver")
            self.receiver.enable(self.dt_ms)
            self.video = VideoLink(self.seed, latency=GROUND_VIDEO_DELAY, analog=False)
            cam = self.find_node("GroundCam")
            tilt = math.radians(cam.getField("tilt").getSFFloat())
            R = np.array(cam.getOrientation()).reshape(3, 3)
            yaw = math.atan2(R[1, 0], R[0, 0])
            self.cam_R = rot(0.0, 0.0, yaw)                    # level camera frame -> world
            self.cam_pos = (np.array(cam.getPosition()) + np.array([0, 0, cam.getField("height").getSFFloat()])
                            + self.cam_R @ rot(0.0, tilt, 0.0) @ np.array([0.006, 0.0, 0.0]))
            tracker = GroundTracker(cam.getField("width").getSFInt32(), cam.getField("height_px").getSFInt32(),
                                    fov=cam.getField("fieldOfView").getSFFloat(), tilt_down=tilt)
            pad_distance = float(np.linalg.norm(self.to_cam(np.array(self.node.getPosition()))))   # "tape measure"
            self.pilot = GroundPilot(tracker, pad_distance, mission=mission, log=print, trace=trace)
            self.pilot.video_delay = GROUND_VIDEO_DELAY
            self.hold_err = []                                 # true distance from the target while holding
        else:
            self.camera.enable(CAMERA_PERIOD)
            self.video = VideoLink(self.seed)
            w, h = self.camera.getWidth(), self.camera.getHeight()
            tilt = math.radians(self.node.getField("cameraTilt").getSFFloat())
            self.pilot = Air65Pilot(w, h, self.camera.getFov(), (0.022, 0.0, 0.012), tilt,
                                    gate_count=0, laps=self.laps, log=print, trace=trace)
        self.gates = self.load_gates()
        self.pilot.gate_count = len(self.gates)
        # Debug: compare what the pilot measures with the truth (AIR65_TRACE=1).
        self.origin = np.array(self.node.getPosition())
        self.truth = []            # (t, position, roll, pitch, yaw)
        if os.environ.get("AIR65_TRACE") == "1":
            self.pilot.on_sighting = self.sighting_check
        self.window = False
        # Referee and stats
        self.next_gate = 1
        self.ref_lap = 0
        self.ref_lap_start = None
        self.ref_laps = []
        self.passes = []           # (t, gate, lateral, vertical, clean, pilot's own error)
        self.misses = []
        self.touches = 0
        self.touching = False
        self.top_speed = 0.0
        self.crash_t = None
        self.end_reason = None

    def find_node(self, type_name):
        root = self.robot.getRoot().getField("children")
        return next(root.getMFNode(i) for i in range(root.getCount()) if root.getMFNode(i).getTypeName() == type_name)

    def to_cam(self, p_world):
        """World point -> the ground camera's level frame (what the ground pilot calls its world)."""
        return self.cam_R.T @ (p_world - self.cam_pos)

    def ground_frames(self, t):
        """Frames sent by the tripod camera since the last step -> the (webcam-like) video link."""
        import struct
        while self.receiver.getQueueLength() > 0:
            data = self.receiver.getBytes()
            self.receiver.nextPacket()
            _t_ms, w, h = struct.unpack("<qHH", data[:12])
            img = np.frombuffer(data[12:], np.uint8).reshape(h, w, 4)[:, :, :3].copy()
            self.video.push(t, img)
            dump = os.environ.get("AIR65_DUMP")
            if dump and int(t * 1000) % 500 < 34:
                # debug: frame + where the drone truly is in it (for tuning the tracker)
                px = self.pilot.tracker.project(self.to_cam(np.array(self.node.getPosition())))
                tag = f"_{int(px[0])}_{int(px[1])}" if px else ""
                cv2.imwrite(os.path.join(dump, f"g{int(t * 1000):06d}{tag}.png"), img)

    def load_gates(self):
        root = self.robot.getRoot().getField("children")
        gates = []
        for i in range(root.getCount()):
            n = root.getMFNode(i)
            if n.getTypeName() == "WhoopGate":
                gates.append(RefGate(n))
        gates.sort(key=lambda g: g.number)
        return gates

    # ------------------------------------------------------------ physics Webots lacks
    def aero(self, R, vel):
        v_b = R.T @ vel
        f = np.array([-0.5 * AIR_DENSITY * DRAG_AREA[i] * abs(v_b[i]) * v_b[i] for i in range(3)])
        f[0] -= ROTOR_DRAG * self.mass * v_b[0]
        f[1] -= ROTOR_DRAG * self.mass * v_b[1]
        self.node.addForce((R @ f * AERO_PERIOD).tolist(), False)

    # ------------------------------------------------------------ referee (truth, scoring only)
    def referee(self, t, p):
        for g in self.gates:
            r = p - g.center
            side = float(r @ g.normal)
            lat, vert = float(r @ g.lateral), float(r[2])
            near = abs(lat) < g.size and abs(vert) < g.size
            if g.prev_side is not None and g.prev_side < 0.0 <= side and near:
                inside = abs(lat) < g.size / 2 and abs(vert) < g.size / 2
                clean = abs(lat) < g.size / 2 - WHOOP_RADIUS and abs(vert) < g.size / 2 - WHOOP_RADIUS
                if inside and g.number == self.next_gate:
                    self.gate_pass(t, g, lat, vert, clean, p)
                elif inside:
                    print(f"[ref ] {t:6.2f} s  WRONG GATE: flew through gate {g.number}, expected {self.next_gate}")
                else:
                    print(f"[ref ] {t:6.2f} s  MISS gate {g.number}: {lat:+.2f} m side, {vert:+.2f} m height")
                    self.misses.append((t, g.number))
            g.prev_side = side

    def gate_pass(self, t, g, lat, vert, clean, p):
        est = self.pilot.x[:3]
        print(f"[ref ] {t:6.2f} s  PASS gate {g.number}{'' if clean else ' (touched the frame)'}  "
              f"{lat * 100:+.0f} cm side, {vert * 100:+.0f} cm height")
        self.passes.append((t, g.number, lat, vert, clean))
        if g.number == 1:
            if self.ref_lap_start is not None and self.ref_lap > 0:
                lap_time = t - self.ref_lap_start
                self.ref_laps.append(lap_time)
                print(f"[ref ] LAP {self.ref_lap} {lap_time:.2f} s")
            self.ref_lap += 1
            self.ref_lap_start = t
        self.next_gate = g.number % len(self.gates) + 1

    def sighting_check(self, t_c, number, rel, dist):
        past = [s for s in self.truth if s[0] <= t_c]
        if not past:
            return
        _t, p, roll, pitch, yaw = past[-1]
        g = next(g for g in self.gates if g.number == number)
        true_rel = g.center - p
        err = rel - true_rel
        h = self.pilot.history
        att = next((x for x in reversed(h) if x[0] <= t_c), h[0] if h else None)
        est = f"model roll {math.degrees(att[2]):5.1f} pitch {math.degrees(att[3]):5.1f} yaw {math.degrees(att[4]):6.1f}" if att else ""
        print(f"[see ] {t_c:6.2f} gate {number} {dist:4.1f} m  err ({err[0]:+.2f},{err[1]:+.2f},{err[2]:+.2f})  "
              f"true roll {math.degrees(roll):5.1f} pitch {math.degrees(pitch):5.1f} yaw {math.degrees(yaw):6.1f} | {est}")

    # ------------------------------------------------------------ HUD
    def hud(self, lines, big=None):
        for i, text in enumerate(lines):
            y = 0.02 + i * 0.04
            self.robot.setLabel(10 + i, text, 0.012, y + 0.003, 0.1, 0x000000, 0.2, "Arial")
            self.robot.setLabel(i, text, 0.01, y, 0.1, 0xFFFFFF, 0.0, "Arial")
        self.robot.setLabel(30, big or "", 0.45, 0.35, 0.4, 0xFFD000, 0.0, "Arial")

    def show_view(self):
        img = self.pilot.view((self.display.getWidth(), self.display.getHeight()))
        if img is None:
            return
        bgra = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
        ref = self.display.imageNew(bgra.tobytes(), Display.BGRA, img.shape[1], img.shape[0])
        self.display.imagePaste(ref, 0, 0, False)
        self.display.imageDelete(ref)
        if not self.autoquit:
            if not self.window:
                cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
                try:
                    import ctypes
                    screen_w = ctypes.windll.user32.GetSystemMetrics(0)
                except Exception:
                    screen_w = 1920
                cv2.moveWindow(WINDOW, screen_w - 580, 40)
                cv2.setWindowProperty(WINDOW, cv2.WND_PROP_TOPMOST, 1)
                self.window = True
            cv2.imshow(WINDOW, cv2.resize(img, (560, 420)))
            cv2.waitKey(1)

    # ------------------------------------------------------------ scripted flight-controller test
    def test_sticks(self, t, p):
        """AIR65_TEST=fc: arm, hold 0.6 m on the true height, then roll/pitch/yaw steps."""
        if t < 0.3:
            return (0.0, 0.0, 0.0, 0.0, True)
        thr = max(0.0, min(1.0, 0.45 + 0.8 * (0.6 - p[2]) - 0.3 * self.vz))
        roll = 0.3 if 4.0 < t < 4.6 else (-0.3 if 4.6 < t < 5.2 else 0.0)
        pitch = 0.3 if 6.0 < t < 6.6 else (-0.3 if 6.6 < t < 7.2 else 0.0)
        yaw = 0.5 if 8.0 < t < 9.0 else 0.0
        return (roll, pitch, yaw, thr, t < 11.0)

    # ------------------------------------------------------------ main loop
    def run(self):
        step = 0
        ai_on = False
        next_print = 0.0
        self.vz = 0.0
        print(f"Air65 Practice: {len(self.gates)} gates, {self.laps} laps, seed {self.seed}"
              + (f", TEST {self.test}" if self.test else ""))
        while self.robot.step(self.dt_ms) != -1:
            step += 1
            t = step * self.dt
            p = np.array(self.node.getPosition())
            R = None
            if step % AERO_PERIOD == 0 or step % 10 == 0:
                vel6 = self.node.getVelocity()
                vel = np.array(vel6[:3])
                self.vz = vel[2]
                R = np.array(self.node.getOrientation()).reshape(3, 3)
                if step % AERO_PERIOD == 0:
                    self.aero(R, vel)
                self.top_speed = max(self.top_speed, float(np.linalg.norm(vel)))

            if os.environ.get("AIR65_SNAPSHOT") and step == 50:
                self.snapshot(os.environ["AIR65_SNAPSHOT"], p)
                break

            # Camera -> 5.8 GHz -> laptop (or the tripod camera -> laptop in ground mode)
            if self.ground:
                self.ground_frames(t)
            elif step % CAMERA_PERIOD == 0:
                raw = self.camera.getImage()
                if raw:
                    img = np.frombuffer(raw, np.uint8).reshape(self.camera.getHeight(), self.camera.getWidth(), 4)
                    self.video.push(t, img[:, :, :3].copy())

            # The laptop (AI pilot) at 100 Hz, once the AI switch is flipped
            if step % PILOT_PERIOD == 0:
                frames = self.video.poll(t)
                if self.test == "fc":
                    self.sticks.send(t, self.test_sticks(t, p))
                elif t >= COUNTDOWN:
                    if not ai_on:
                        ai_on = True
                        print(f"[sim ] {t:6.2f} s  AI switch ON - the laptop has the sticks")
                    sticks = self.pilot.update(t, frames)
                    self.sticks.send(t, sticks)
                    if step % (PILOT_PERIOD * 3) == 0:
                        self.show_view()
                else:
                    self.sticks.send(t, (0.0, 0.0, 0.0, 0.0, False))   # human radio: disarmed

            # Radio -> drone, then the flight controller at 1 kHz
            for packet in self.sticks.poll(t):
                self.fc.receive(t, packet)
            rpy = euler_from_quaternion(self.imu.getQuaternion())
            self.fc.update(t, rpy, self.gyro.getValues())
            probe = os.environ.get("AIR65_PROBE")
            if probe and float(probe.split(",")[0]) <= t <= float(probe.split(",")[1]) and step % 2 == 0:
                pts = self.node.getContactPoints(True)
                where = [(round(c.getPoint()[0], 3), round(c.getPoint()[1], 3), round(c.getPoint()[2], 3)) for c in pts]
                g = self.gyro.getValues()
                print(f"[probe {t:7.3f}] p=({p[0]:.3f},{p[1]:.3f},{p[2]:.3f}) gyro=({g[0]:6.1f},{g[1]:6.1f},{g[2]:6.1f}) "
                      f"out={[round(o, 2) for o in self.fc.output]} contacts={where}")
            if self.pilot.on_sighting and step % 5 == 0:
                self.truth.append((t, p, rpy[0], rpy[1], rpy[2]))
                if len(self.truth) > 100:
                    self.truth.pop(0)
                if self.ground and step % 33 == 0:
                    px = self.pilot.tracker.project(self.to_cam(p))
                    if px:
                        print(f"[tpx  {t:6.2f}] true px=({px[0]:.0f},{px[1]:.0f}) cam=({self.to_cam(p)[0]:.2f},"
                              f"{self.to_cam(p)[1]:.2f},{self.to_cam(p)[2]:.2f})")
                if step % 100 == 0:
                    q = p - self.origin
                    print(f"[true {t:6.2f}] p=({q[0]:5.2f},{q[1]:5.2f},{p[2]:4.2f}) rpy=({math.degrees(rpy[0]):5.1f},"
                          f"{math.degrees(rpy[1]):5.1f},{math.degrees(rpy[2]):6.1f}) out={sum(self.fc.output) / 4:.3f} "
                          f"V={self.fc.battery.volts:.2f}")

            if step % 10 == 0:
                if self.ground:
                    tgt = self.pilot.target_now()
                    if tgt is not None and self.pilot.wp_reached is not None:
                        self.hold_err.append(float(np.linalg.norm(self.to_cam(p) - tgt)))
                else:
                    self.referee(t, p)
                self.contacts(t, p)
            if step % 100 == 0:
                self.update_hud(t, p, ai_on)
            if self.test == "fc" and t >= next_print:
                next_print = t + 0.1
                print(f"[fc  ] t={t:5.2f} z={p[2]:.3f} roll={math.degrees(rpy[0]):6.1f} pitch={math.degrees(rpy[1]):6.1f} "
                      f"yaw={math.degrees(rpy[2]):6.1f} out={[round(o, 3) for o in self.fc.output]} "
                      f"V={self.fc.battery.volts:.2f} A={self.fc.battery.amps:.1f}")
            if self.check_end(t, p, rpy, ai_on):
                break
        self.report()

    def snapshot(self, path, p):
        """AIR65_SNAPSHOT=file.jpg: close-up of the drone on its pad (needs rendering on)."""
        root = self.robot.getRoot().getField("children")
        view = next(root.getMFNode(i) for i in range(root.getCount()) if root.getMFNode(i).getTypeName() == "Viewpoint")
        view.getField("follow").setSFString("")
        eye = p + np.array([0.13, -0.15, 0.11])
        d = (p + np.array([0.0, 0.0, 0.004])) - eye
        d /= np.linalg.norm(d)
        yaw, pitch = math.atan2(d[1], d[0]), -math.asin(d[2])
        cy, sy, cp, sp = math.cos(yaw / 2), math.sin(yaw / 2), math.cos(pitch / 2), math.sin(pitch / 2)
        w, x, y, z = cy * cp, -sy * sp, cy * sp, sy * cp            # q = Rz(yaw) * Ry(pitch)
        angle = 2 * math.acos(max(-1.0, min(1.0, w)))
        s = math.sqrt(max(1e-12, 1 - w * w))
        view.getField("orientation").setSFRotation([x / s, y / s, z / s, angle])
        view.getField("position").setSFVec3f(eye.tolist())
        view.getField("near").setSFFloat(0.005)
        for _ in range(20):
            self.robot.step(self.dt_ms)
        self.robot.exportImage(path, 95)
        self.robot.step(self.dt_ms)
        print(f"[sim ] snapshot saved: {path}")
        self.end_reason = "snapshot"

    def contacts(self, t, p):
        if p[2] < 0.05 and not self.pilot.mode in ("FLY", "SEARCH", "MISSION"):
            self.touching = False
            return
        try:
            pts = self.node.getContactPoints(True)
        except Exception:
            return
        touching = len(pts) > 0
        if touching and not self.touching and self.pilot.mode in ("FLY", "SEARCH", "LAND", "MISSION"):
            self.touches += 1
            where = "the floor" if min(cp.getPoint()[2] for cp in pts) < 0.02 else "something"
            print(f"[ref ] {t:6.2f} s  CONTACT with {where} at ({p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f})")
        self.touching = touching

    def check_end(self, t, p, rpy, ai_on):
        if self.test == "fc":
            return t > 13.0 and self.end("test finished")
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, math.cos(rpy[0]) * math.cos(rpy[1])))))
        if ai_on and self.pilot.mode in ("FLY", "SEARCH", "LAND", "MISSION") and p[2] < 0.06 and tilt > 70.0:
            if self.crash_t is None:
                self.crash_t = t
            elif t - self.crash_t > 0.5:
                return self.end(f"CRASH: on its side/back at ({p[0]:.2f}, {p[1]:.2f})")
        else:
            self.crash_t = None
        if self.fc.failsafe:
            return self.end("FAILSAFE: stick packets stopped")
        if self.pilot.done and not self.fc.armed:
            return self.end("landed and disarmed")
        if t > self.timeout:
            return self.end("timeout")
        return False

    def end(self, reason):
        self.end_reason = reason
        return True

    def update_hud(self, t, p, ai_on):
        b = self.fc.battery
        if self.ground:
            q = self.to_cam(p)
            err = self.hold_err[-1] * 100 if self.hold_err else float("nan")
            lines = [
                "Air65 Ground Camera | a tripod camera watches, the AI flies",
                f"AI {self.pilot.mode:8s} {self.pilot.mission_name} mission  {self.pilot.status}  "
                f"{'ARMED' if self.fc.armed else 'disarmed'}",
                f"battery {b.volts:.2f} V  {b.amps:.1f} A  {b.percent:.0f}%   t {t:5.1f} s",
                f"{q[0]:.2f} m from camera, height {p[2]:.2f} m   off target {err:.0f} cm   touches {self.touches}",
            ]
            big = str(int(math.ceil(COUNTDOWN - t))) if not ai_on and t < COUNTDOWN else None
            self.hud(lines, big)
            return
        lines = [
            "Air65 Practice | AI pilot: video in, sticks out",
            f"AI {self.pilot.mode:8s} lap {min(self.pilot.lap, self.laps)}/{self.laps}  next gate {self.next_gate}  "
            f"{'ARMED' if self.fc.armed else 'disarmed'}",
            f"battery {b.volts:.2f} V  {b.amps:.1f} A  {b.percent:.0f}%   t {t:5.1f} s",
            f"height {p[2]:.2f} m   passes {len(self.passes)}  misses {len(self.misses)}  touches {self.touches}",
        ]
        big = None
        if not ai_on and self.test != "fc":
            big = str(int(math.ceil(COUNTDOWN - t))) if t < COUNTDOWN else ""
        self.hud(lines, big)

    def report(self):
        b = self.fc.battery
        pl = self.pilot
        print("=" * 72)
        if self.ground:
            print(f"AIR65 GROUND CAMERA REPORT  ({self.end_reason})")
            print(f"  mission '{pl.mission_name}': reached {min(pl.wp, len(pl.mission))}/{len(pl.mission)} waypoints, "
                  f"contacts {self.touches}")
            if self.hold_err:
                e = np.array(self.hold_err) * 100
                print(f"  true distance from the target while holding: avg {e.mean():.0f} cm, "
                      f"90% within {np.percentile(e, 90):.0f} cm, worst {e.max():.0f} cm")
            if pl.frames:
                print(f"  tracking: {pl.frames} frames, drone found in {100 * pl.track_frames / pl.frames:.0f}%")
            print(f"  battery {b.volts:.2f} V, {b.percent:.0f}% left, learned hover output {pl.x[6]:.3f}")
            print("=" * 72)
            sys.stdout.flush()
            if self.autoquit:
                self.robot.simulationQuit(0 if self.end_reason == "landed and disarmed" else 1)
            else:
                self.robot.simulationSetMode(Supervisor.SIMULATION_MODE_PAUSE)
            self.robot.step(self.dt_ms)
            return
        print(f"AIR65 PRACTICE REPORT  ({self.end_reason})")
        print(f"  laps (referee): {len(self.ref_laps)}  " + "  ".join(f"{x:.2f} s" for x in self.ref_laps))
        print(f"  laps (pilot's own clock): " + "  ".join(f"{x:.2f} s" for x in pl.lap_times))
        clean = sum(1 for x in self.passes if x[4])
        print(f"  gate passes {len(self.passes)} ({clean} clean), misses {len(self.misses)}, contacts {self.touches}")
        if self.passes:
            off = [math.hypot(x[2], x[3]) for x in self.passes]
            print(f"  distance from gate center: avg {np.mean(off) * 100:.0f} cm, worst {max(off) * 100:.0f} cm")
        if pl.frames:
            print(f"  vision: {pl.frames} frames, {100 * pl.frames_with_gate / pl.frames:.0f}% with a gate, "
                  f"{len(pl.gates)} gates mapped")
        print(f"  top speed {self.top_speed:.1f} m/s ({self.top_speed * 2.237:.0f} mph), "
              f"battery {b.volts:.2f} V, {b.percent:.0f}% left, learned hover output {pl.x[6]:.3f}")
        print("=" * 72)
        sys.stdout.flush()
        if self.autoquit:
            self.robot.simulationQuit(0 if self.end_reason == "landed and disarmed" else 1)
        else:
            self.robot.simulationSetMode(Supervisor.SIMULATION_MODE_PAUSE)
        self.robot.step(self.dt_ms)


Air65Sim().run()
