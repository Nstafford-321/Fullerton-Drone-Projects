"""race_controller - AI Grand Prix Practice: autonomous drone racing controller.

Author:  Nicholas Stafford, built with Claude Code
Copyright (c) 2026 Nicholas Stafford. All rights reserved. Shared for academic review only -
do not copy, modify, redistribute or reuse without written permission.
Webots:  R2025a, Python
Files:   race_controller.py  (this file: race logic, learning, guidance, flight control)
         gate_detector.py    (computer vision: finds the gates in the FPV camera image)
         ekf.py              (state estimation: IMU + camera Kalman filter, no GPS)

A 7" race quad (6S 2200 mAh, 1.0 kg) flies an A2RL / DCL / AI-Grand-Prix-style
course on its own WITHOUT KNOWING WHERE THE GATES ARE (only the race rules: gate
count and order, double gate = top then bottom, which one is a helix / Split-S,
standard gate size). It arms on the launch pad, counts down 3-2-1-GO and flies
LAPS laps through 15 gates (17 openings): lap 1 explores - it searches with the
camera, maps each gate it finds and flies through it, until the loop closes on
gate 1; lap 2 is a gentle sighting lap on its own map; then laps that learn -
aim corrections at every gate, a re-optimized apex line, higher speed/braking
limits and slower approaches where it nearly hit - and get faster. Then it
returns to the pad, lands, prints a full RACE REPORT and pauses the simulation.

Autonomy stack (all real-world SI units, Webots ENU frame: X forward, Y left, Z up):
  vision     FPV camera -> gate detector (edges, 4 corners, PnP range) every frame
  estimate   Kalman filter with mapping (EKF-SLAM): gyro + accelerometer integrated at
             500 Hz, corrected by every gate the camera recognizes (matched to its own map,
             which grows as it finds gates) and by the barometer when slow; position,
             velocity, attitude, heading and every gate's position - no GPS, no compass
  explore    lap 1: search (fly on, then scan), spot the nearest new gate, map it, fly through
  learning   lap-to-lap: aim learning (ILC), apex-line search, limit push/back-off,
             per-gate speed learning, commit back to the best setup after a close call;
             run-to-run: skill memory (learned/flight_skills.json) keeps the speed, cornering and
             braking limits it has flown cleanly - about itself, never the course
  guidance   racing line through every gate + speed planner (turn, crest, braking limits)
  velocity   PI loop -> desired acceleration -> thrust vector and attitude
  attitude   geometric (rotation-matrix) controller -> body rate setpoints
  rate       P loop on gyro -> body torques
  mixer      Betaflight Quad-X allocation -> per-motor thrust -> rotor speed
  motors     first-order lag (18 ms) and 23,500 RPM loaded top speed

The controller is a Supervisor only so it can apply the aerodynamics Webots
lacks (body drag, propeller inflow loss) and let the referee read the real gates.
The flight itself uses only what a real drone has - IMU, barometer, camera, the race rules.
Ground truth is used for the aerodynamics and, like a race's timing system,
for scoring (gate passes, lap times, how accurate the vision and estimate were).

Environment variables (used for headless testing):
  RACE_AUTOQUIT=1   quit the simulation when the run ends
  RACE_LAPS=n       race length (overrides --laps in the world file)
  RACE_TEST=hover   take off and hover with a yaw step instead of racing
  RACE_TRACE=1      print a guidance trace every 0.1 s while racing (and exploring)
  RACE_DATASET=dir  save FPV frames + true pose at 10 Hz (to build/score the vision)
  RACE_SNAPSHOT_DIR save 3D-view and FPV snapshots at a few race moments
  RACE_SEED=n       seed for the sensor noise and accelerometer bias (default 7)
  RACE_FRESH=1      ignore the skill memory (repeatable tests; nothing is read or saved)
  RACE_EKF_DEBUG=1  print every fused gate measurement that is more than 30 cm off
"""

from controller import Display, Supervisor
import json
import math
import os
import random
import sys
import time

# Camera vision and the IMU + camera estimate need numpy and OpenCV.
try:
    import cv2
    import numpy as np
except ImportError as missing:
    print(f"ERROR: {missing}. This race needs numpy and OpenCV - install them with:\n"
          f"    pip install numpy opencv-python\n"
          f"then press Reset and Play in Webots.")
    sys.exit(1)

from ekf import CHI2_GATE, VisualInertialEKF
from gate_detector import GateDetector

# --- Airframe: MultiGP Pro Spec 7" ---
MASS = 1.00                     # kg, all-up with a 6S 2200 mAh pack (+100 g over a 1500)
INERTIA = (0.0058, 0.0059, 0.0099)  # kg*m^2 (heavier pack on top)
ARM = 0.104                     # m, motor offset on X and Y
CT = 4.30e-6                    # N/(rad/s)^2, 26 N (2.65 kg) per motor at full speed
CT_INFLOW = 1.65e-4             # thrust lost per (rad/s * m/s) of axial inflow (7043 prop pitch)
CQ = 6.5e-8                     # N*m/(rad/s)^2, rotor drag torque
OMEGA_MAX = 2460.0              # rad/s, loaded 6S top speed (23,500 RPM)
OMEGA_IDLE = 150.0              # rad/s, armed idle
MOTOR_TAU = 0.018               # s, rotor spin-up/down time constant
GRAVITY = 9.81

# Reaction torque on the frame per unit rotor torque. A prop spinning CCW
# (positive about +Z) twists the frame CW (negative about +Z).
YAW_REACTION = -1.0

# Betaflight Quad-X, props-in: (device name, x, y, spin) with spin +1 = CCW from above
MOTORS = [
    ("motor1", -ARM, -ARM, -1),  # rear right, CW
    ("motor2", ARM, -ARM, 1),    # front right, CCW
    ("motor3", -ARM, ARM, 1),    # rear left, CCW
    ("motor4", ARM, ARM, -1),    # front left, CW
]

# --- Battery: 6S 2200 mAh LiPo (sized so a 10-lap race fits) ---
CELLS = 6
CAPACITY_AH = 2.2
PACK_ENERGY = CELLS * 3.7 * CAPACITY_AH * 3600.0   # J (~175.8 kJ)
PACK_RESISTANCE = 0.018         # ohm, whole pack
DRIVE_EFFICIENCY = 0.75         # ESC + motor, electrical -> shaft power
AVIONICS_POWER = 25.0           # W, Jetson Orin NX + FC + HDZero VTX
LOW_BATTERY = 15.0              # %, abort the race and land (pilots land around 15-20%)

# --- Air (sea level, 15 C) ---
AIR_DENSITY = 1.225             # kg/m^3
DRAG_AREA = (0.012, 0.016, 0.020)   # Cd*A in m^2 along body X, Y, Z
DRAG_AREA_FF = 0.014            # average Cd*A used for drag feedforward

# --- Flight limits and gains ---
MAX_RATE = (12.5, 12.5, 6.0)    # rad/s roll, pitch, yaw
ATT_GAIN = (14.0, 14.0, 4.0)    # 1/s
RATE_GAIN = (38.0, 38.0, 18.0)  # 1/s
VEL_GAIN = 6.0                  # 1/s (with CROSS_TRACK_GAIN: position loop damping ratio ~0.8)
VEL_INT_GAIN = 1.0              # 1/s^2
VEL_INT_LIMIT = 2.0             # m/s^2
VEL_INT_WINDOW = 2.0            # m/s, only integrate small tracking errors
MAX_HORIZONTAL_ACCEL = 38.0     # m/s^2 (~3.9G, inside the 4.8G cornering limit)
MAX_CLIMB_ACCEL = 25.0          # m/s^2
VERTICAL_THRUST_HEADROOM = 0.5   # m/s^2 of extra lift allowed while the frame is still rotating
MIN_VERTICAL_ACCEL = 1.0        # m/s^2, never command free fall

# --- Race planning ---
# Lap 1 is a sighting lap on the gate-center line. After every lap the apex line
# is re-optimized and the limits pushed; a close call commits back to the best
# clean setup and keeps pushing in smaller steps, so laps keep getting faster.
def laps_setting(default=6):
    """Race length: `--laps=N` in the robot's controllerArgs (world file); RACE_LAPS overrides it for tests."""
    if os.environ.get("RACE_LAPS"):
        return max(1, int(os.environ["RACE_LAPS"]))
    for arg in sys.argv[1:]:
        if arg.startswith("--laps="):
            return max(1, int(arg.split("=", 1)[1]))
    return max(1, int(os.environ.get("RACE_LAPS", default)))


LAPS = laps_setting()
SIGHTING_LAPS = 1
# The sighting lap starts cautious (narrow 1.5 m A2RL gates in a fast sweeper),
# then the learning pushes toward the caps.
START_LIMITS = {"v_max": 38.0, "turn": 17.0, "brake": 18.0, "crest": 0.4 * 9.81}  # m/s, m/s^2
# First lap on its own freshly explored map (gates still +-1 m): slower, so every gate is seen up
# close and the map settles before it races at START_LIMITS.
SIGHTING_LIMITS = {"v_max": 16.0, "turn": 7.0, "brake": 8.0, "crest": 0.3 * 9.81}
# Skill memory (continual learning across runs): what the drone has learned about ITSELF - the
# speed, cornering and braking limits it has flown cleanly - carries over to the next run. Nothing
# about the course is kept: every run still starts by exploring an unknown course; it just races
# from where its proven limits left off, and a bad run lowers them again. RACE_FRESH=1 ignores it.
SKILLS_FILE = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                            "..", "..", "learned", "flight_skills.json"))
SKILL_CARRY = 0.97              # a new run starts racing just below the best limits flown cleanly before
SKILL_PUSH_MIN = 0.3            # and keeps pushing at least this much (it never stops learning)
SKILL_HISTORY = 30              # runs kept in the file's history
LIMIT_CAPS = {"v_max": 41.6, "turn": 22.0, "brake": 22.0, "crest": 0.4 * 9.81}  # 41.6 m/s = 93 mph spec; braking flip balloons beyond 2.2 g  # 44.7 m/s = 100 mph target
NARROW_GATE_WIDTH = 1.6         # m, openings narrower than this get extra care
NARROW_GATE_ZONE = 6.0          # m around a narrow gate where the plan slows down
NARROW_GATE_SLOWDOWN = 0.9      # speed-plan factor inside that zone
MPH = 2.23694                  # m/s -> mph for display
PUSH_TAPER = 0.75               # each clean lap pushes this much less than the last
PUSH = {"v_max": 1.05, "turn": 1.08, "brake": 1.07, "crest": 1.0}  # dive limit held: climbing into narrow top openings   # per clean lap
BACK_OFF = 0.85                 # after a close call
ACCEL_LIMIT = 22.0              # m/s^2 forward acceleration used in the lap-time estimate
DRONE_RADIUS = 0.22             # m, prop tip to center
APEX_MARGIN_RANGE = (0.45, 0.8) # m kept between the drone center and the gate edge
MARGIN_HEADROOM = 0.10          # m added on top of 1.5x the worst measured line error
AIM_LEARNING_GAIN = 0.6         # fraction of a gate's crossing error corrected next lap
AIM_LEARNING_MAX = 0.6          # m, largest learned aim correction
AIM_EDGE_KEEP = 0.3             # m, an aim point always stays this far inside the opening
AIM_MIN_HEIGHT = 0.6            # m, and at least this high above the ground
HELIX_ENTRY_SCALE = 0.9         # starting speed factor into a helix's top opening
HELIX_ENTRY_ZONE = 15.0         # m, set-up zone before a helix's top opening
HELIX_ENTRY_SPEED = 12.0        # m/s (27 mph) cap inside that zone, scaled by what the gate has learned
SPLIT_S_SPEED = 2.5             # m/s through a Split-S: its half loop is only 2.1 m tall
SPLIT_S_ZONE = 3.0              # m around each Split-S opening where that cap holds (covers the loop)
SPLIT_S_EXIT_ACCEL = 8.0        # m/s^2, gentle speed-up out of the bottom opening (stop the dive first)
SPLIT_S_EXIT_LENGTH = 12.0      # m after the bottom opening that ramp applies to
YAW_SLEW = 6.0                  # rad/s, fastest the racing nose heading may swing (helix needs ~5.4)
GATE_SLOWDOWN_STEP = 0.9        # approach speed factor after a close call at that gate
GATE_SPEED_MIN = 0.7            # lowest learned per-gate speed factor
GATE_SPEED_RECOVER = 1.0        # a gate that bit once stays slower for the rest of the race
CLOSE_CALL = 0.25              # m, closest acceptable center-to-edge clearance (prop tips reach ~0.2 m)
GUIDANCE_LEAD_TIME = 0.08       # s, steer by the line's direction this far ahead
HERMITE_TENSION = 1.0          # spline tangent length / waypoint spacing (1 = near-circular arcs)
PATH_SPACING = 0.25             # m between racing-line samples
CURVATURE_SPAN = 1.5            # m either side used to measure corner radius
PREVIEW_SPACING = 0.6           # m, coarser line used while searching for the apex line
CROSS_TRACK_GAIN = 3.5          # 1/s, pull back onto the racing line
FEEDFORWARD_LIMIT = 25.0        # m/s^2, cap on racing-line acceleration feedforward
# Standard gate (the race rules, matching RaceGate.proto): square 1.5 m opening in a 2.7 m
# frame, bottom edge 0.6 m above the floor (width, height, height of the bottom edge).
GATE_OPENING = (1.5, 1.5, 0.6)
DOUBLE_HELIX_RADIUS = 2.0           # m, helix radius around a double gate's 0.6 m side panel
DOUBLE_LEVEL_HEIGHT = 1.5 + 0.6     # m, opening + middle bar of an A2RL-style double gate
LADDER_STRAIGHT = 1.6              # m flown straight through each ladder / double-gate opening before turning
ARM_TIME = 1.5                  # s, props idle on the pad before the countdown
COUNTDOWN_SECONDS = 3           # 3, 2, 1, GO!
LAUNCH_CLEAR_HEIGHT = 0.45      # m, climb this high before tilting into the race line
LAUNCH_CLIMB_SPEED = 4.0        # m/s
LAUNCH_HORIZONTAL_SPEED = 3.0   # m/s while still close to the pad
BIG_LABEL = 9                   # HUD label id for the countdown
TAKEOFF_ALTITUDE = 1.2          # m
RETURN_ALTITUDE = 5.5           # m, clears every gate on the way home (a double gate stands 4.8 m)
RACE_TIMEOUT = 420.0            # s, abort and return home after this
STUCK_TIME = 1.5                # s nearly motionless mid-race = crashed into an obstacle

CAMERA_PERIOD = 32              # ms, ~31 FPS (a multiple of the 2 ms control step, so every frame's time is known)
CAMERA_WIDTH, CAMERA_HEIGHT = 640, 480   # must match the Camera in MultiGPProSpec7.proto
CAMERA_FOV = 2.0                # rad, horizontal
CAMERA_UPTILT = math.radians(30)  # pitched up 30 deg (sees gates in slow sections too; 45 deg saw fewer)
CAMERA_POSITION = (0.096, 0.0, 0.026)   # m, in the body frame
VISION_VIEW_EVERY = 2           # draw the gate-detection view on every 2nd camera frame (~15 FPS)
CAMERA_WINDOW = "Drone camera - AI Grand Prix Practice"   # always-on-top window, top-right of the screen
CAMERA_WINDOW_SIZE = (560, 420)  # px
BLACKBOX_EVERY = 25             # control steps between flight-recorder rows (25 x 2 ms = 20 rows/s)
BLACKBOX_KEEP = 5               # newest flight logs kept in logs/ (older ones are deleted)
# IMU noise: an ICM-42688-P (common on current flight controllers: accel 70 ug/sqrt(Hz), gyro
# 0.0028 deg/s/sqrt(Hz)) with 10x added for 7" frame vibration, per 500 Hz sample.
ACCEL_NOISE = 0.11              # m/s^2 per sample
ACCEL_BIAS_SIGMA = 0.08         # m/s^2, accelerometer bias (different every power-up)
ACCEL_BIAS_WALK = 0.002         # m/s^2/sqrt(s), slow bias drift
GYRO_NOISE = 0.0055             # rad/s per sample
GYRO_BIAS_SIGMA = 0.01          # rad/s (0.6 deg/s) gyro bias, different every power-up
GYRO_BIAS_WALK = 0.0005         # rad/s/sqrt(s), slow gyro bias drift
# Barometer (on almost every flight controller), zeroed on the pad, read at 50 Hz. At racing speed
# the airflow over the board distorts the pressure: an error ~ speed^2 of unknown size per flight.
BARO_PERIOD_MS = 20
BARO_NOISE = 0.08               # m
BARO_DRIFT_WALK = 0.003         # m/sqrt(s), temperature drift
BARO_SPEED_ERR = 0.001          # m per (m/s)^2, 1 sigma: ~1.6 m at 90 mph
BARO_TRUST_SPEED_ERR = 0.002    # what the filter assumes (2x safety): barely trusted when fast
VISION_MAX_RANGE = float(os.environ.get("RACE_VISION_RANGE", "22"))   # m: farther gates are few pixels
                                # wide and often half-hidden behind nearer ones (the esses line up) - not fused
VISION_FACING_MIN = math.cos(math.radians(35))   # a measured gate must face the way the map says it does
RELOCALIZE_COUNT = 12           # rejected sightings of known gates...
RELOCALIZE_WINDOW = 1.0         # s ...within this long, with no accepted fix, means it is lost...
RELOCALIZE_SIGMA = (1.5, 0.5)   # ...so widen its position (m) and velocity (m/s) uncertainty
MAP_BLEND_DIST = 15.0          # m before a gate where guidance blends toward its newly learned position
# Exploration lap (unknown course): search, spot, map and fly through each gate in turn.
EXPLORE_SPOT_RANGE = 30.0       # m, a new gate can be spotted this far away
EXPLORE_CONFIRM = 4             # camera frames that must agree before a new gate goes on the map
EXPLORE_CAND_TIMEOUT = 1.0      # s, a possible new gate not seen again for this long is forgotten
EXPLORE_KNOWN_RADIUS = 5.0      # m, a sighting this close to a gate already on the map is that gate
                                #    (seen again after its map position drifted), not a new one
EXPLORE_HEIGHT_TOLERANCE = 0.8  # m, a new opening must sit this close to the standard gate height
EXPLORE_WEAVE = math.radians(35)  # nose swings this far either side while searching (wider view)...
EXPLORE_WEAVE_PERIOD = 2.5      # s ...once per this long
EXPLORE_REORDER_MIN = 6.0      # m, still this far from the gate it's heading for: a nearer new gate...
EXPLORE_REORDER_GAP = 3.0       # m ...at least this much nearer is the real next gate
EXPLORE_SPEED = 5.0             # m/s flying to a gate it has just found (slower is worse: with the
                                # camera tilted up for racing, a slow, level drone loses close gates
                                # off the bottom of the picture - tried 2.5 m/s near new gates: 5/21 clean)
EXPLORE_HELIX_SPEED = 3.5       # m/s around a double-gate helix
EXPLORE_SEARCH_SPEED = 4.0      # m/s while looking for the next gate
EXPLORE_SEARCH_RUN = 20.0       # m flown straight on, looking, before stopping to scan
EXPLORE_SCAN_RATE = 0.8         # rad/s, turning in place to look around
EXPLORE_EXIT = 4.0              # m flown straight on after each opening
EXPLORE_PASS_HALF = 1.1         # m from the opening's center (0.75 m half-width + estimate error) = through it
EXPLORE_LINEUP_MIN = 1.5       # m in front of a gate: any closer and it lines up again instead of turning in
EXPLORE_ALTITUDE = 1.4          # m, search height
EXPLORE_MAX_SCANS = 5           # full turns without finding anything -> give up and land
FACING_REFINE_RANGE = 10.0      # m, close enough to measure which way a gate faces well...
FACING_REFINE_GAIN = 0.2        # ...and how much each such sighting turns the mapped facing
FACING_TRUSTED = 5              # close-up sightings before a mapped facing is used to tell gates apart
FACING_FLIP_VOTES = 3           # close-up readings in a row that say a new gate is flown the other way
MAP_BLEND_AFTER = 5.0           # m after it, blending back to the racing line
FACING_MAX_RANGE = 7.0          # m, a gate's facing is fused (heading fix) only this close
AERO_PERIOD = 2                 # control steps between drag/inflow force updates (same impulse)
CONTROL_PERIOD_MS = 2           # ms, 500 Hz flight control
HUD_TOP = 0.66                  # HUD text sits bottom-left, clear of the FPV overlay
HUD_SIZE = 0.1                  # label font size (fraction of the 3D view)
HUD_LINE = 0.065                # vertical spacing between HUD lines
HUD_PERIOD = 0.1                # s


# --- Small vector / matrix helpers (plain Python, no numpy needed) ---
def add(a, b):
    return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]


def sub(a, b):
    return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]


def scale(a, s):
    return [a[0] * s, a[1] * s, a[2] * s]


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a, b):
    return [a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0]]


def norm(a):
    return math.sqrt(dot(a, a))


def unit(a):
    n = norm(a)
    return [a[0] / n, a[1] / n, a[2] / n] if n > 1e-9 else [0.0, 0.0, 0.0]


def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def mat_from_rows9(m):
    """Webots row-major 9-list -> 3x3 list of rows."""
    return [[m[0], m[1], m[2]], [m[3], m[4], m[5]], [m[6], m[7], m[8]]]


def euler_deg(R):
    """Roll, pitch, heading (deg) of a body->world rotation matrix."""
    return [math.degrees(math.atan2(R[2][1], R[2][2])),
            math.degrees(math.asin(clamp(-R[2][0], -1.0, 1.0))),
            math.degrees(math.atan2(R[1][0], R[0][0]))]


def mat_from_quaternion(q):
    x, y, z, w = q
    return [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]


def mat_vec(m, v):
    return [dot(m[0], v), dot(m[1], v), dot(m[2], v)]


def mat_t_vec(m, v):
    return [m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2],
            m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2],
            m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2]]


def column(m, j):
    return [m[0][j], m[1][j], m[2][j]]


def circumradius(a, b, c):
    ab, bc, ca = norm(sub(b, a)), norm(sub(c, b)), norm(sub(a, c))
    area2 = norm(cross(sub(b, a), sub(c, a)))
    if area2 < 1e-6:
        return float("inf")
    return ab * bc * ca / (2.0 * area2)


class Gate:
    """One race opening. A helix ladder node yields one Gate per level."""

    def __init__(self, node, level=None, label=None, helix_side=None, reverse=False):
        self.number = node.getField("number").getSFInt32()
        self.label = label or str(self.number)
        style = node.getField("style").getSFString()
        # A2RL / DCL / AI-GP style: square 1.5 m openings in a 2.7 m frame;
        # a double gate stacks two of them.
        self.width, self.height, bottom = GATE_OPENING
        if style == "double":
            bottom += (max(level or 1, 1) - 1) * DOUBLE_LEVEL_HEIGHT
        self.post_offset = DOUBLE_HELIX_RADIUS   # circles just outside the thick side panel
        self.ladder = style == "double"          # (a stacked double gate)
        rot = mat_from_rows9(node.getOrientation())
        base = node.getPosition()
        # The referee's truth - where the opening really is and which way it faces. Used ONLY
        # for scoring (gate passes, lap times, how good the drone's own map is).
        self.true_center = add(base, mat_vec(rot, [0.0, 0.0, bottom + self.height / 2]))
        self.true_normal = column(rot, 0)
        self.true_lateral = column(rot, 1)
        # Split-S bottom opening: flown the opposite way to the top one.
        self.split_s = reverse
        if reverse:
            self.true_normal, self.true_lateral = scale(self.true_normal, -1.0), scale(self.true_lateral, -1.0)
        # Known from the standard gate design (the race rules), not from the course: how high
        # the opening sits above the gate's foot.
        self.opening_offset = [0.0, 0.0, bottom + self.height / 2]
        # The drone's own knowledge: nothing until its camera finds the gate.
        self.found = False
        self.center = self.normal = self.lateral = None
        self.up = [0.0, 0.0, 1.0]
        self.found_center = None   # where it first saw it (for the report)
        self.facing_checks = 0     # close-up sightings that measured which way it faces
        self.structure = None      # its map index (a double gate's two openings share one)
        # Race rules for a double-gate helix: which way to turn around the side panel.
        self.helix_side = helix_side
        self.orbit_side = None     # set once found: the side vector of that turn
        self.offset = [0.0, 0.0]   # where the racing line crosses the opening (side, up)
        self.margin = APEX_MARGIN_RANGE[1]   # learned clearance kept from the frame
        self.aim = [0.0, 0.0]   # learned aim correction (side, up) that cancels repeatable drift
        # Top opening of a ladder / double-gate helix: set up early and slower.
        self.helix_entry = self.ladder and label is not None and label.endswith("top")
        self.speed_scale = HELIX_ENTRY_SCALE if self.helix_entry else 1.0   # learned: slower after a close call

    def set_found(self, center, normal):
        """The drone's camera found this opening: center (m) and facing (horizontal)."""
        n = unit([normal[0], normal[1], 0.0])
        self.found = True
        self.center = list(center)
        self.normal = n
        self.lateral = cross(self.up, n)
        if self.found_center is None:
            self.found_center = list(center)

    def aim_point(self):
        """Where the racing line is steered so the drone actually crosses at point()."""
        return add(self.point(), add(scale(self.lateral, self.aim[0]), scale(self.up, self.aim[1])))

    def point(self):
        return add(self.center, add(scale(self.lateral, self.offset[0]), scale(self.up, self.offset[1])))

    def offset_bounds(self, margin):
        """How far the crossing point may move inside the opening, keeping the
        drone `margin` from the frame and at least 0.6 m above the ground."""
        # Ladder levels stay centered sideways: the helix wraps the side post.
        side = 0.0 if self.ladder else max(self.width / 2 - margin, 0.0)
        up = max(self.height / 2 - margin, 0.0)
        down = min(up, max(self.center[2] - 0.6, 0.0))
        return (-side, side), (-down, up)

    def clearance(self, p, truth=False):
        """Distance from the drone center to the nearest edge of the opening
        (truth=True: the real gate, for scoring; otherwise the drone's map)."""
        offset = sub(p, self.true_center if truth else self.center)
        up = dot(offset, self.up)
        vertical = self.height / 2 - abs(up)
        return min(self.width / 2 - abs(dot(offset, self.true_lateral if truth else self.lateral)), vertical)

    def signed_distance(self, p, truth=False):
        """Distance before the gate plane (positive = not yet through)."""
        return dot(sub(self.true_center if truth else self.center, p), self.true_normal if truth else self.normal)

    def inside_opening(self, p, truth=False):
        return self.clearance(p, truth) >= 0.0


class Motors:
    """Rotor speed model: thrust -> rad/s, governor clamp, first-order lag."""

    def __init__(self, robot):
        self.devices = []
        for name, _x, _y, _spin in MOTORS:
            motor = robot.getDevice(name)
            motor.setPosition(float("inf"))
            motor.setVelocity(0.0)
            self.devices.append(motor)
        self.omega = [0.0] * 4

    @staticmethod
    def speed_for_thrust(thrust, inflow):
        b = CT_INFLOW * inflow
        disc = b * b + 4.0 * CT * max(thrust, 0.0)
        return clamp((b + math.sqrt(disc)) / (2.0 * CT), OMEGA_IDLE, OMEGA_MAX)

    def command(self, omega_cmd, dt):
        alpha = dt / (MOTOR_TAU + dt)
        for i, motor in enumerate(self.devices):
            self.omega[i] += alpha * (omega_cmd[i] - self.omega[i])
            motor.setVelocity(MOTORS[i][3] * self.omega[i])

    def stop(self):
        self.omega = [0.0] * 4
        for motor in self.devices:
            motor.setVelocity(0.0)


class Battery:
    """6S LiPo: drains by electrical power, voltage sags with current."""

    def __init__(self):
        self.energy = PACK_ENERGY
        self.volts = CELLS * 4.2
        self.amps = 0.0

    @property
    def percent(self):
        return 100.0 * self.energy / PACK_ENERGY

    def update(self, omegas, dt):
        shaft_power = sum(CQ * w ** 3 for w in omegas)
        power = shaft_power / DRIVE_EFFICIENCY + AVIONICS_POWER
        open_circuit = CELLS * (3.3 + 0.9 * max(self.energy, 0.0) / PACK_ENERGY)
        self.amps = power / max(open_circuit, 1.0)
        self.volts = open_circuit - self.amps * PACK_RESISTANCE
        self.energy = max(self.energy - power * dt, 0.0)


class RaceStats:
    """Everything worth knowing after the race, gathered while flying."""

    def __init__(self):
        self.laps = []              # one dict per completed lap
        self.gates = {}             # gate label -> list of passes (dicts)
        self.gate_order = []        # labels in race order
        self.lap_passes = []        # (label, time) for the lap in progress
        self.ladder_top = {}        # ladder number -> time its top was passed
        self.ladder_times = {}      # ladder number -> list of top->bottom times
        self.distance = 0.0
        self.relocalizations = 0    # times the estimate admitted it was lost and re-locked on the gates
        self.lap_distance = 0.0
        self.lap_top_speed = 0.0
        self.lap_max_g = 0.0
        self.max_g = 0.0            # thrust / weight
        self.max_tilt = 0.0         # deg from level
        self.max_rate = 0.0         # rad/s roll/pitch
        self.peak_amps = 0.0
        self.min_volts = 99.0
        self.mah = 0.0
        self.race_amp_seconds = 0.0
        self.race_seconds = 0.0
        self.energy_at_lap_start = None
        self.est_error_sum = 0.0
        self.est_error_count = 0
        self.est_error_max = 0.0
        self.vision_frames = 0          # camera frames processed while racing
        self.vision_frames_hit = 0      # ... with at least one gate found
        self.vision_hits = []           # (gate label, range m, position error m) per matched detection
        self.vision_false = 0           # detections that matched no real gate
        self.vision_ms = []             # detector time per frame
        self.vision_errors = 0          # frames dropped because the vision code failed
        self.next_gate_in_view = 0      # frames where the next gate should be in the picture
        self.next_gate_locked = 0       # ... and the camera found it where predicted
        self.blind_max = 0.0            # s, longest stretch flown on the IMU alone (no gate fused)
        self.map_error_by_lap = []      # (lap, average, worst) map error vs the real gates, m
        self.att_samples = 0            # attitude estimate vs truth:
        self.tilt_err_sum = self.tilt_err_max = 0.0   # roll/pitch error, deg
        self.yaw_err_sum = self.yaw_err_max = 0.0     # heading error, deg
        self.reset_lap_telemetry()

    def reset_lap_telemetry(self):
        """Per-lap counters for the TELEMETRY line printed after each lap."""
        self.lap_peak_amps = 0.0
        self.lap_est_sum = self.lap_est_max = 0.0
        self.lap_est_n = 0
        self.lap_in_view = self.lap_locked = 0
        self.lap_blind_max = 0.0
        self.lap_fixes = 0

    def lap_telemetry(self, lap, lap_time, energy_wh):
        """One line of what happened inside the drone during the lap."""
        avg = self.lap_distance / max(lap_time, 1e-6)
        lock = 100 * self.lap_locked / self.lap_in_view if self.lap_in_view else 0.0
        est = self.lap_est_sum / self.lap_est_n * 100 if self.lap_est_n else 0.0
        line = (f"           TELEMETRY lap {lap}: top {self.lap_top_speed * MPH:.1f} mph, avg {avg * MPH:.1f} mph, "
                f"peak {self.lap_max_g:.1f} g, peak {self.lap_peak_amps:.0f} A, used {energy_wh:.2f} Wh | "
                f"camera fixes {self.lap_fixes}, next gate locked {lock:.0f}% | own position error avg {est:.1f} cm, "
                f"worst {self.lap_est_max * 100:.0f} cm, longest blind {self.lap_blind_max:.1f} s")
        self.reset_lap_telemetry()
        return line

    def attitude(self, R_est, R_true):
        """Score the estimated attitude: tilt error (roll/pitch) and heading error."""
        z_est, z_true = R_est[:, 2], [R_true[i][2] for i in range(3)]
        tilt = math.degrees(math.acos(clamp(sum(a * b for a, b in zip(z_est, z_true)), -1.0, 1.0)))
        yaw = math.degrees(abs(math.atan2(math.sin(math.atan2(R_est[1][0], R_est[0][0]) - math.atan2(R_true[1][0], R_true[0][0])),
                                          math.cos(math.atan2(R_est[1][0], R_est[0][0]) - math.atan2(R_true[1][0], R_true[0][0])))))
        self.att_samples += 1
        self.tilt_err_sum += tilt
        self.tilt_err_max = max(self.tilt_err_max, tilt)
        self.yaw_err_sum += yaw
        self.yaw_err_max = max(self.yaw_err_max, yaw)

    def vision(self, found, matches, false_count, ms):
        self.vision_frames += 1
        self.vision_frames_hit += bool(found)
        self.vision_hits += matches
        self.vision_false += false_count
        self.vision_ms.append(ms)

    def sample(self, dt, speed, rot, rates, omegas, battery, racing):
        self.mah += battery.amps * dt / 3.6
        self.peak_amps = max(self.peak_amps, battery.amps)
        self.min_volts = min(self.min_volts, battery.volts)
        if not racing:
            return
        g_load = sum(CT * w * w for w in omegas) / (MASS * GRAVITY)
        self.distance += speed * dt
        self.lap_distance += speed * dt
        self.lap_top_speed = max(self.lap_top_speed, speed)
        self.lap_max_g = max(self.lap_max_g, g_load)
        self.max_g = max(self.max_g, g_load)
        self.max_tilt = max(self.max_tilt, math.degrees(math.acos(clamp(rot[2][2], -1.0, 1.0))))
        self.max_rate = max(self.max_rate, abs(rates[0]), abs(rates[1]))
        self.race_amp_seconds += battery.amps * dt
        self.race_seconds += dt
        self.lap_peak_amps = max(self.lap_peak_amps, battery.amps)

    def estimate(self, error):
        self.est_error_sum += error
        self.est_error_count += 1
        self.est_error_max = max(self.est_error_max, error)
        self.lap_est_sum += error
        self.lap_est_n += 1
        self.lap_est_max = max(self.lap_est_max, error)

    def gate_pass(self, gate, t, side, up, speed, clean, clearance):
        if gate.label not in self.gates:
            self.gates[gate.label] = []
            self.gate_order.append(gate.label)
        self.gates[gate.label].append({"side": side, "up": up, "speed": speed,
                                       "clean": clean, "clearance": clearance})
        self.lap_passes.append((gate.label, t))
        if gate.ladder and gate.label.endswith("top"):
            self.ladder_top[gate.number] = t
        elif gate.ladder and gate.label.endswith("bottom") and gate.number in self.ladder_top:
            self.ladder_times.setdefault(gate.number, []).append(t - self.ladder_top[gate.number])

    def lap_done(self, lap, lap_time, valid, mode, worst, closest, limits, planned, battery):
        energy_used = (self.energy_at_lap_start - battery.energy) if self.energy_at_lap_start else None
        self.laps.append({"lap": lap, "time": lap_time, "valid": valid, "mode": mode,
                          "avg": self.lap_distance / lap_time, "top": self.lap_top_speed,
                          "g": self.lap_max_g, "worst": worst, "closest": closest,
                          "limits": dict(limits), "planned": planned, "energy": energy_used,
                          "splits": list(self.lap_passes)})
        self.lap_distance = self.lap_top_speed = self.lap_max_g = 0.0
        self.energy_at_lap_start = battery.energy

    def lap_started(self, t, battery):
        self.lap_passes = [("1", t)]
        self.energy_at_lap_start = battery.energy


class RaceController:
    def __init__(self):
        self.robot = Supervisor()
        self.physics_ms = int(self.robot.getBasicTimeStep())
        # Control runs at 500 Hz (as on the A2RL-winning drone); physics stays at 1 ms.
        self.dt_ms = max(CONTROL_PERIOD_MS, self.physics_ms)
        self.dt = self.dt_ms / 1000.0
        self.body = self.robot.getSelf()

        self.gps = self.robot.getDevice("gps")
        self.gps.enable(self.dt_ms)
        self.imu = self.robot.getDevice("inertial unit")
        self.imu.enable(self.dt_ms)
        self.gyro = self.robot.getDevice("gyro")
        self.gyro.enable(self.dt_ms)
        self.accel = self.robot.getDevice("accelerometer")
        self.accel.enable(self.dt_ms)

        self.autoquit = os.environ.get("RACE_AUTOQUIT") == "1"
        self.test_mode = os.environ.get("RACE_TEST", "")
        # RACE_DATASET=<dir>: save FPV frames + true pose (10 Hz) to build and score the gate detector.
        self.dataset_dir = os.environ.get("RACE_DATASET")
        # Vision: the FPV camera runs the gate detector on every frame.
        self.camera = self.robot.getDevice("camera")
        self.camera.enable(CAMERA_PERIOD)
        self.detector = GateDetector(CAMERA_WIDTH, CAMERA_HEIGHT, CAMERA_FOV, CAMERA_POSITION, CAMERA_UPTILT)
        self.vision_view = None if self.autoquit else self.robot.getDevice("vision")
        self.vision_frame = 0
        self.camera_window = False
        self.vision_last = None    # (gate label, range, error, time) of the latest matched detection

        self.motors = Motors(self.robot)
        self.battery = Battery()
        self.vel_integral = [0.0, 0.0, 0.0]
        self.limits = dict(START_LIMITS)
        self.best_setup = None
        self.push_scale = 1.0   # halves after every close call
        self.load_skills()
        self.stats = RaceStats()
        self.rng = random.Random(int(os.environ.get("RACE_SEED", "7")))   # repeatable runs
        # The IMU's accelerometer is imperfect: a bias that differs every power-up, plus noise.
        self.accel_bias = [self.rng.gauss(0.0, ACCEL_BIAS_SIGMA) for _ in range(3)]
        self.gyro_bias = [self.rng.gauss(0.0, GYRO_BIAS_SIGMA) for _ in range(3)]
        self.baro_speed_err = self.rng.gauss(0.0, BARO_SPEED_ERR)
        self.baro_drift = 0.0
        self.ekf = None             # created on the pad once the start position is known
        self.vision_pending = []    # gate measurements waiting one camera frame (pipeline latency)
        self.last_fix = None        # time of the last gate measurement fused
        self.rejected_known = []    # times known gates were seen but rejected (see RELOCALIZE_*)
        self.airborne = False
        self.fixes_since_gate = 0   # camera fixes fused since the last gate pass
        self.vision_now = (0, False)   # gates found in the latest frame, next gate locked
        self.blackbox = None        # flight recorder file (CSV), opened at the start of the run
        self.target = None          # (waypoint on the racing line being steered at, planned speed)
        self.exploring = False      # lap 1 on an unknown course
        self.explore_failed = False
        self.exp = {"next": 0, "mode": "search", "path": None, "path_i": 0, "speed": EXPLORE_SPEED,
                    "run_start": [0.0, 0.0, 0.0], "run_dir": [1.0, 0.0, 0.0], "just_passed": None,
                    "stop_at_end": False, "prev_s": None, "replan_t": -1.0, "cand": None, "scan": None,
                    "scans": 0, "closing": False, "start_t": None, "log": []}
        self.yaw_target = 0.0
        self.race_yaw = None
        self.gates = []

    # ------------------------------------------------------------ world
    def load_gates(self):
        children = self.robot.getRoot().getField("children")
        for i in range(children.getCount()):
            node = children.getMFNode(i)
            if node.getTypeName() != "RaceGate":
                continue
            style = node.getField("style").getSFString()
            maneuver = node.getField("maneuver").getSFString()
            helix = style == "double" and maneuver == "helix"
            number = node.getField("number").getSFInt32()
            if style == "double" and maneuver == "splitS":
                # Split-S: through the top opening, half loop down, back out
                # through the bottom opening the opposite way.
                self.gates.append(Gate(node, 2, f"{number} top"))
                self.gates.append(Gate(node, 1, f"{number} bottom", reverse=True))
            elif helix:
                # Double-gate helix: top opening first, then around the
                # side and down through the bottom one.
                levels = 2
                side = node.getField("helixSide").getSFString()
                for k, level in enumerate(range(levels, 0, -1)):
                    tag = "top" if level == levels else ("bottom" if level == 1 else f"level {level}")
                    self.gates.append(Gate(node, level, f"{number} {tag}", side if k > 0 else None))
            else:
                self.gates.append(Gate(node))
        self.gates.sort(key=lambda g: g.number)   # stable: ladder levels keep their order
        # The world file is read only for the referee (true gates) and the race rules (how many
        # gates, their order, which double gate is a helix or a Split-S). The drone knows NO
        # positions: it finds every gate with its camera on the first lap.
        self.exploring = self.own_map = True   # own_map stays True after exploring: it built the map
        self.planned_lap = None

    def live_center(self, g):
        """Where the drone's map puts this opening right now (learned by the EKF);
        None until the drone has found it."""
        if not g.found:
            return None
        if self.ekf is None or g.structure is None:
            return g.center
        return [float(x) for x in self.ekf.gate_center(g.structure, g.opening_offset)]

    def gate_is_split_top(self, g):
        """True for the top opening of a Split-S double gate (the next opening is its reversed bottom)."""
        i = self.gates.index(g)
        return i + 1 < len(self.gates) and self.gates[i + 1].split_s and self.gates[i + 1].number == g.number

    def commit_map(self, lap):
        """End of a lap: adopt the gate positions learned so far; the next racing
        line is built on them."""
        if self.ekf is None or not all(g.found for g in self.gates):
            return
        moves = []
        for g in self.gates:
            live = self.live_center(g)
            moves.append(norm(sub(live, g.center)))
            g.center = live
        errors = [norm(sub(g.center, g.true_center)) for g in self.gates]
        self.stats.map_error_by_lap.append((lap, sum(errors) / len(errors), max(errors)))
        print(f"           MAP after lap {lap}: gates moved up to {max(moves):.2f} m; "
              f"map now off by {sum(errors) / len(errors) * 100:.0f} cm on average (worst {max(errors) * 100:.0f} cm)")

    # ------------------------------------------------------------ exploration (unknown course)
    @staticmethod
    def resample(points, spacing=0.25):
        """Evenly spaced points along a polyline."""
        out = [list(points[0])]
        carry = 0.0
        for a, b in zip(points, points[1:]):
            seg = norm(sub(b, a))
            s = spacing - carry
            while s <= seg:
                out.append(add(a, scale(sub(b, a), s / seg)))
                s += spacing
            carry = seg - (s - spacing)
        if norm(sub(out[-1], points[-1])) > 0.05:
            out.append(list(points[-1]))
        return out

    @staticmethod
    def hermite(a, ta, b, tb, spacing=0.25):
        span = norm(sub(b, a))
        ta, tb = scale(ta, span), scale(tb, span)
        steps = max(4, int(span / spacing))
        pts = []
        for k in range(steps + 1):
            u = k / steps
            h00, h10 = 2 * u ** 3 - 3 * u ** 2 + 1, u ** 3 - 2 * u ** 2 + u
            h01, h11 = -2 * u ** 3 + 3 * u ** 2, u ** 3 - u ** 2
            pts.append(add(add(scale(a, h00), scale(ta, h10)), add(scale(b, h01), scale(tb, h11))))
        return pts

    def approach_path(self, p, vel, yaw, g):
        """Smooth path from where the drone is, square through the opening it found,
        and a few meters straight on out the other side."""
        c, n = self.live_center(g), g.normal
        vh = [vel[0], vel[1], 0.0]
        d0 = unit(vh) if norm(vh) > 1.0 else [math.cos(yaw), math.sin(yaw), 0.0]
        legs = [(list(p), d0)]
        ahead = dot(sub(c, p), n)
        if ahead < 0.0:   # behind the gate: go around its side first
            side = g.lateral if dot(sub(p, c), g.lateral) > 0 else scale(g.lateral, -1.0)
            legs.append((add(c, scale(side, 3.5)), scale(n, -1.0)))
        if ahead < EXPLORE_LINEUP_MIN:   # beside it or right at it: swing out and line up in front first
            legs.append((sub(c, scale(n, 4.0)), n))
        legs += [(c, n), (add(c, scale(n, EXPLORE_EXIT)), n)]
        pts = []
        for (a, ta), (b, tb) in zip(legs, legs[1:]):
            pts += self.hermite(a, unit(ta), b, unit(tb))[(1 if pts else 0):]
        return self.resample(pts)

    def follow_path(self, p, vel):
        """Pursue the current exploration path; True once its end is reached."""
        e = self.exp
        pts = e["path"]
        i0 = e["path_i"]
        best = min(range(i0, min(i0 + 60, len(pts))), key=lambda i: dot(sub(pts[i], p), sub(pts[i], p)))
        e["path_i"] = best
        look = max(1.2, 0.35 * norm(vel))
        j, acc = best, 0.0
        while j < len(pts) - 1 and acc < look:
            acc += norm(sub(pts[j + 1], pts[j]))
            j += 1
        remaining = (len(pts) - 1 - best) * 0.25
        speed = e["speed"]
        if e["stop_at_end"]:
            speed = min(speed, max(0.6, math.sqrt(2 * 4.0 * remaining)))
        v_des = scale(unit(sub(pts[j], p)), speed)
        self.target = (pts[j], speed)
        k = min(best + 4, len(pts) - 1)
        heading = sub(pts[k], pts[best])
        yaw = math.atan2(heading[1], heading[0]) if math.hypot(heading[0], heading[1]) > 0.3 else None
        done = best >= len(pts) - 3 and norm(sub(pts[-1], p)) < 1.2
        return v_des, yaw, done

    def start_search(self, t, p, yaw):
        """Next gate unknown: fly straight on (looking) along the way the last gate faced."""
        e = self.exp
        e["mode"] = "search"
        last = self.gates[e["next"] - 1] if e["next"] > 0 and self.gates[e["next"] - 1].found else None
        vh = [self.ekf.v[0], self.ekf.v[1], 0.0] if self.ekf is not None else [0.0, 0.0, 0.0]
        # Carry on the way it actually flew through the last gate.
        d = unit(vh) if norm(vh) > 1.0 else (last.normal if last else [math.cos(yaw), math.sin(yaw), 0.0])
        end = add(p, scale(d, EXPLORE_SEARCH_RUN))
        end[2] = EXPLORE_ALTITUDE
        e["path"], e["path_i"] = self.resample([list(p), end]), 0
        e["speed"], e["stop_at_end"] = EXPLORE_SEARCH_SPEED, True
        e["scan"] = None
        e["cand"] = None
        e["run_start"], e["run_dir"], e["run_t"] = list(p), unit([d[0], d[1], 0.0]), t
        e["just_passed"] = last.number if last else None

    def blocked_ahead(self, p, f, skip_number=None):
        """A gate it already knows right in front, along direction f (don't fly into it
        while searching); the gate it just came through doesn't count."""
        for g in self.gates:
            if g.found and g.number != skip_number:
                rel = sub(self.live_center(g), p)
                ahead = dot(rel, f)
                if 0.0 < ahead < 6.0 and math.hypot(rel[0] - ahead * f[0], rel[1] - ahead * f[1]) < 2.5:
                    return True
        return False

    def spot_gates(self, t, sightings):
        """Gates the camera sees that aren't on the map yet: if one is the gate the drone
        is looking for (by the race rules), confirm it over a few frames and map it."""
        e = self.exp
        g = self.gates[e["next"]]
        p = list(self.ekf.p)
        after = None
        if g.found:
            # Already on the map - but a gate it spotted far away may really have been the one
            # after it, with the real one hidden at first (e.g. right out of a helix). Keep
            # watching for a nearer new gate on the way (single gates only).
            i = e["next"]
            after = self.gates[i + 1] if i + 1 < len(self.gates) else None
            if (g.ladder or after is None or after.found or after.ladder
                    or norm(sub(self.live_center(g), p)) < EXPLORE_REORDER_MIN):
                return
        want_top = g.ladder and g.label.endswith("top")
        # Every gate-like thing in view is tracked as a candidate over several frames (in a
        # slalom the nearest gate can drop out every other frame while the ones behind it
        # stay visible). By the race rules the next gate is the nearest new one.
        cands = [c for c in (e["cand"] or []) if t - c["t"] < EXPLORE_CAND_TIMEOUT]
        e["cand"] = cands
        for d, world, nrm, cov in sightings:
            w = [float(x) for x in world]
            if d.distance > EXPLORE_SPOT_RANGE:
                continue
            top = w[2] > 2.5                       # a double gate's upper opening (singles sit ~1.35 m)
            if top != want_top:
                continue
            if abs(w[2] - g.opening_offset[2]) > EXPLORE_HEIGHT_TOLERANCE:
                continue                           # gates stand on the floor: not at that height
            if not want_top and any(o[1][2] > 2.5 and math.hypot(o[1][0] - w[0], o[1][1] - w[1]) < 1.2
                                    for o in sightings):
                continue                           # the lower opening of a double gate, not a single gate
            to_gate = unit([w[0] - p[0], w[1] - p[1], 0.0])
            n = unit([float(nrm[0]), float(nrm[1]), 0.0])
            facing = dot(n, to_gate)
            if abs(facing) < 0.35:
                n = None                           # seen edge-on: it's there, but which way does it face?
            elif facing < 0:
                n = scale(n, -1.0)                 # fly through it away from where the drone is
            base = sub(w, g.opening_offset)
            c = next((c for c in cands if norm(sub(base, c["base"])) < max(1.0, 0.12 * d.distance)), None)
            if c is None:
                c = {"base": base, "normal": None, "count": 0, "facings": 0}
                cands.append(c)
            c["count"] += 1
            c["base"] = add(c["base"], scale(sub(base, c["base"]), 1.0 / c["count"]))
            if n is not None:
                c["normal"] = n if c["normal"] is None else unit(add(c["normal"], n))
                c["facings"] += 1
            c["t"], c["d"], c["cov"] = t, d, cov
        # The nearest candidate seen more than once (a single frame may be a false detection).
        real =[c for c in cands if c["count"] >= 2]
        if not real:
            return
        c = min(real, key=lambda c: c["d"].distance)
        if c["count"] < EXPLORE_CONFIRM or c["facings"] < 2 or t - c["t"] >= 0.1:
            return
        if after is not None:
            to_mapped = sub(self.live_center(g), p)
            if (c["d"].distance > norm(to_mapped) - EXPLORE_REORDER_GAP
                    or dot(sub(c["base"], p), to_mapped) <= 0.0):
                return   # not nearer, or not on the way: the map was right
            self.remap_to_next(t, g, after)
        self.discover(t, g, c)

    def remap_to_next(self, t, g, after):
        """The gate mapped as `g` was really the next one (`after`): it keeps that map
        entry, and `g` is free to be mapped where the camera has just found it."""
        after.structure = g.structure
        after.set_found(self.live_center(g), g.normal)
        after.found_center, after.facing_checks = g.found_center, g.facing_checks
        g.found, g.structure, g.found_center, g.facing_checks = False, None, None, 0
        print(f"[{t:6.2f}s] EXPLORE: a nearer gate showed up - the one it mapped before is gate {after.number}, "
              f"not gate {g.number}")

    def discover(self, t, g, c):
        """Put a newly found gate on the map (both openings of a double gate)."""
        e = self.exp
        k = self.ekf.add_gate(c["d"].center_body, g.opening_offset, c["cov"])
        n = c["normal"]
        openings = [o for o in self.gates if o.number == g.number]
        for o in openings:
            o.structure = k
            o.set_found([float(x) for x in self.ekf.gate_center(k, o.opening_offset)],
                        scale(n, -1.0) if o.split_s else n)
        for o in openings:
            if o.helix_side:
                top = openings[0]
                o.orbit_side = scale(top.lateral, 1.0 if o.helix_side == "left" else -1.0)
        kind = ("double gate (Split-S)" if any(o.split_s for o in openings) else
                "double gate (helix)" if g.ladder else "gate")
        print(f"[{t:6.2f}s] EXPLORE: spotted gate {g.number} ({kind}) {c['d'].distance:4.1f} m away -> mapped at "
              f"x {g.center[0]:6.2f}  y {g.center[1]:6.2f}  z {g.center[2]:4.2f}, facing "
              f"{math.degrees(math.atan2(n[1], n[0])):4.0f} deg")
        e["log"].append((g.number, t))
        e["mode"], e["path"], e["cand"], e["scan"], e["scans"] = "approach", None, None, None, 0

    def passed_opening(self, t, g, p, vel, yaw):
        """Through an opening (by the drone's own estimate): what next?"""
        e = self.exp
        print(f"[{t:6.2f}s] EXPLORE: through {g.label} by its own estimate")
        if e["closing"] and e["next"] == 0:
            self.finish_exploration(t)
            return
        e["next"] = (e["next"] + 1) % len(self.gates)
        if e["next"] == 0:
            e["closing"] = True   # every gate found: next is the start gate again
        ng = self.gates[e["next"]]
        e["prev_s"], e["path"], e["path_i"] = None, None, 0
        if ng.found and ng.number == g.number:   # double gate: helix or Split-S to the bottom opening
            top, bottom = self.live_center(g), self.live_center(ng)
            if ng.split_s:
                pts = [top] + self.split_s(top, bottom, g.normal) + [bottom]
                e["speed"] = SPLIT_S_SPEED
            else:
                pts = [top] + self.orbit(top, bottom, g.normal, ng.orbit_side, ng.post_offset) + [bottom]
                e["speed"] = EXPLORE_HELIX_SPEED
            pts.append(add(bottom, scale(ng.normal, EXPLORE_EXIT)))
            e["path"], e["mode"], e["stop_at_end"] = self.resample(pts), "maneuver", False
        elif ng.found:
            e["mode"] = "approach"
        else:
            self.start_search(t, p, yaw)

    def finish_exploration(self, t):
        e = self.exp
        self.exploring = False
        for g in self.gates:
            g.center = self.live_center(g)
        self.limits = dict(SIGHTING_LIMITS)
        self.planned_lap = self.optimize_apex()
        took = t - (e["start_t"] or 0.0)
        print(f"[{t:6.2f}s] EXPLORATION complete in {took:.1f} s: mapped all {len({g.number for g in self.gates})} gates "
              f"by itself. Racing line built on its own map: {self.line_length:.0f} m, planned {self.planned_lap:.2f} s"
              f" -> now racing and learning")

    def explore_setpoint(self, t, p, vel, yaw_now):
        """Lap 1 on an unknown course: velocity and heading commands."""
        e = self.exp
        if e["start_t"] is None:
            e["start_t"] = t
            self.start_search(t, p, yaw_now)
        g = self.gates[e["next"]]
        if g.found:
            # Through the gate it's heading for? (judged on its own estimate and map)
            c = self.live_center(g)
            s = dot(sub(c, p), g.normal)
            off = sub(p, c)
            crossed = e["prev_s"] is not None and e["prev_s"] > 0 >= s and norm(off) < 4.0
            if crossed and abs(dot(off, g.lateral)) < EXPLORE_PASS_HALF and abs(off[2]) < EXPLORE_PASS_HALF:
                self.passed_opening(t, g, p, vel, yaw_now)
                if not self.exploring:
                    return self.race_setpoint(p, norm(vel))
                g = self.gates[e["next"]]
            else:
                if crossed:
                    # Went by it, not through it: come back round and fly it properly (a gate
                    # only counts if it is flown) instead of carrying on to the next one.
                    print(f"[{t:6.2f}s] EXPLORE: missed {g.label} by its own estimate "
                          f"({dot(off, g.lateral):+.1f} m side, {off[2]:+.1f} m up) - coming back to fly it")
                    e["mode"], e["path"] = "approach", None
                e["prev_s"] = s
            if e["mode"] == "approach" and g.found and (e["path"] is None or (t - e["replan_t"] > 0.3 and
                                                                               norm(sub(self.live_center(g), p)) > 4.0)):
                e["path"], e["path_i"] = self.approach_path(p, vel, yaw_now, g), 0
                e["speed"], e["stop_at_end"], e["replan_t"] = EXPLORE_SPEED, False, t
        if e["mode"] == "maneuver":
            v_des, yaw, done = self.follow_path(p, vel)
            return v_des, self.slew_yaw(yaw), (0.0, 0.0, 0.0)
        if e["mode"] == "scan":
            sc = e["scan"]
            sc["turned"] += EXPLORE_SCAN_RATE * self.dt
            if sc["turned"] >= 2 * math.pi:
                e["scans"] += 1
                if e["scans"] >= EXPLORE_MAX_SCANS:
                    print(f"[{t:6.2f}s] EXPLORE: no gate found after {e['scans']} full scans - giving up")
                    self.explore_failed = True
                self.start_search(t, p, sc["yaw0"] + sc["dir"] * sc["turned"])
            else:
                yaw = sc["yaw0"] + sc["dir"] * sc["turned"]
                self.race_yaw = yaw
                return self.hold_position(sc["hold"], p, 1.5), yaw, (0.0, 0.0, 0.0)
        if e["path"] is None:
            self.start_search(t, p, yaw_now)
        v_des, yaw, done = self.follow_path(p, vel)
        clear = norm(sub(p, e["run_start"])) > EXPLORE_EXIT   # well clear of the gate it came through
        if e["mode"] == "search" and clear and (done or self.blocked_ahead(p, e["run_dir"], e["just_passed"])):
            # Nothing ahead: stop and turn on the spot to look around.
            e["mode"] = "scan"
            e["scan"] = {"yaw0": yaw_now, "turned": 0.0, "dir": self.scan_direction(), "hold": list(p)}
            print(f"[{t:6.2f}s] EXPLORE: no gate ahead - stopping to scan around")
        elif e["mode"] == "search" and yaw is not None:
            # Look left and right while flying on (the next gate is often off to one side).
            yaw += EXPLORE_WEAVE * math.sin(2 * math.pi * (t - e["run_t"]) / EXPLORE_WEAVE_PERIOD)
        return v_des, self.slew_yaw(yaw), (0.0, 0.0, 0.0)

    def refine_facing(self, g, measured, t):
        """Close-up sightings measure which way a gate faces well: blend that into
        the map (both openings of a double gate turn together)."""
        n = unit([float(measured[0]), float(measured[1]), 0.0])
        e = self.exp
        flipped = False
        if (self.exploring and g is self.gates[e["next"]] and not g.ladder and not g.split_s
                and g.facing_checks < 2 * FACING_TRUSTED):
            # First close looks at the gate it is heading for: a facing measured from far off and
            # to one side can be wrong, and so can the way through it chosen from that. Fly it
            # away from where the drone is now, once that is clear (not edge-on, not right at it)
            # on a few readings in a row (one can be noisy).
            rel = sub(self.live_center(g), list(self.ekf.p))
            rel[2] = 0.0
            if norm(rel) > 3.0 and abs(dot(n, unit(rel))) > 0.25:
                if dot(n, rel) < 0:
                    n = scale(n, -1.0)
                label, count = e.get("flip_votes", (None, 0))
                count = (count + 1 if label == g.label else 1) if dot(n, g.normal) < 0 else 0
                e["flip_votes"] = (g.label, count)
                flipped = count >= FACING_FLIP_VOTES
        if not flipped and dot(n, g.normal) < 0:
            n = scale(n, -1.0)
        if flipped:
            e["flip_votes"] = (g.label, 0)
            print(f"[{t:6.2f}s] EXPLORE: gate {g.label} faces the other way up close - "
                  f"flying it from this side")
            e["prev_s"], e["path"] = None, None    # new way through: re-plan the approach
            new = n
        else:
            new = unit(add(scale(g.normal, 1.0 - FACING_REFINE_GAIN), scale(n, FACING_REFINE_GAIN)))
        for o in self.gates:
            if o.number == g.number and o.found:
                flip = -1.0 if o.split_s != g.split_s else 1.0
                o.facing_checks += 1
                o.normal = scale(new, flip)
                o.lateral = cross(o.up, o.normal)
                if o.helix_side:
                    top = [x for x in self.gates if x.number == o.number][0]
                    o.orbit_side = scale(top.lateral, 1.0 if o.helix_side == "left" else -1.0)

    def scan_direction(self):
        """Turn the way the course has been turning (left by default)."""
        found = [g for g in self.gates if g.found]
        if len(found) >= 2:
            a, b = found[-2].normal, found[-1].normal
            z = a[0] * b[1] - a[1] * b[0]
            if abs(z) > 0.05:
                return 1.0 if z > 0 else -1.0
        return 1.0

    def slew_yaw(self, yaw):
        """Swing the nose toward `yaw` at a limited rate (None = keep the current heading)."""
        if self.race_yaw is None:
            self.race_yaw = yaw if yaw is not None else 0.0
        elif yaw is not None:
            turn = math.atan2(math.sin(yaw - self.race_yaw), math.cos(yaw - self.race_yaw))
            self.race_yaw += clamp(turn, -YAW_SLEW * self.dt, YAW_SLEW * self.dt)
        return self.race_yaw

    def map_shift(self, best):
        """How far guidance should shift toward where the map now puts the gates
        it's flying through (the line was built on the map of the last lap)."""
        if self.ekf is None or not self.line_gate_index:
            return [0.0, 0.0, 0.0]
        n = len(self.line)
        shift = [0.0, 0.0, 0.0]
        nxt = self.line_next_gate[best]
        prv = (nxt - 1) % len(self.gates)
        for gi, ahead in ((nxt, True), (prv, False)):
            g = self.gates[gi]
            steps = (self.line_gate_index[gi] - best) % n if ahead else (best - self.line_gate_index[gi]) % n
            dist = steps * self.line_step
            w = 1.0 - dist / (MAP_BLEND_DIST if ahead else MAP_BLEND_AFTER)
            if w > 0.0:
                shift = add(shift, scale(sub(self.live_center(g), g.center), w))
        return shift

    @staticmethod
    def orbit(start, end, forward, side, r):
        """Ladder helix from one level's crossing point (`start`) to the next
        level's (`end`), both flown in direction `forward`, wrapped tightly
        around the ladder's own side post on `side` (`r` = opening middle to
        post): a short straight out through the opening, a U-turn of radius r
        behind the post, a run back past it, a U-turn in front of it, and a
        short straight in through the next opening, descending all the way."""
        lead = LADDER_STRAIGHT
        n = unit([forward[0], forward[1], 0.0])
        s = unit([side[0], side[1], 0.0])
        exit_pt = add(start, scale(n, lead))
        back = 2 * lead                             # exit point back to the next entry point
        arc = math.pi * r
        length = 2 * lead + 2 * arc + back
        steps = max(16, int(length / 0.4))
        pts = []
        for k in range(1, steps):
            d = k * length / steps
            if d < lead:                            # straight out through the opening
                p = add(start, scale(n, d))
            elif d < lead + arc:                    # U-turn behind the post
                phi = (d - lead) / r
                p = add(add(exit_pt, scale(s, r * (1 - math.cos(phi)))), scale(n, r * math.sin(phi)))
            elif d < lead + arc + back:             # run back past the post, outside the ladder
                p = add(exit_pt, add(scale(s, 2 * r), scale(n, -(d - lead - arc))))
            elif d < lead + 2 * arc + back:         # U-turn in front of the post
                phi = (d - lead - arc - back) / r
                p = add(add(exit_pt, scale(s, r * (1 + math.cos(phi)))), scale(n, -back - r * math.sin(phi)))
            else:                                   # straight in through the next opening
                p = add(exit_pt, scale(n, -back + (d - lead - 2 * arc - back)))
            p[2] = start[2] + (end[2] - start[2]) * d / length
            pts.append(p)
        return pts

    @staticmethod
    def split_s(start, end, forward):
        """Split-S from the top opening's crossing point (`start`, flown along
        `forward`) to the bottom opening's (`end`, flown back the other way): a
        short straight out, a half loop down in the vertical plane, and a short
        straight back in. The loop's diameter is the drop between the openings."""
        lead = LADDER_STRAIGHT
        n = unit([forward[0], forward[1], 0.0])
        r = max((start[2] - end[2]) / 2, 0.3)
        arc = math.pi * r
        length = 2 * lead + arc
        # Any sideways/along-track difference between the two crossing points
        # (learned aim) is blended in over the whole maneuver.
        nominal_end = [start[0], start[1], start[2] - 2 * r]
        drift = sub(end, nominal_end)
        steps = max(12, int(length / 0.3))
        pts = []
        for k in range(1, steps):
            d = k * length / steps
            if d < lead:                            # straight out through the top opening
                p = add(start, scale(n, d))
            elif d < lead + arc:                    # half loop down, nose over and back
                phi = (d - lead) / r
                p = add(start, scale(n, lead + r * math.sin(phi)))
                p[2] = start[2] - r * (1 - math.cos(phi))
            else:                                   # straight back in through the bottom opening
                p = add(start, scale(n, lead - (d - lead - arc)))
                p[2] = start[2] - 2 * r
            pts.append(add(p, scale(drift, d / length)))
        return pts

    def build_racing_line(self, store=True):
        """Closed 3D racing line straight through every gate's crossing point,
        rounded between gates, with a speed limit at each sample from corner
        radius, crests, braking and acceleration. Returns the estimated lap time."""
        lim = self.limits
        # Waypoints: every gate's crossing point, flown along the gate normal,
        # plus the ladder orbits. Direction None = take it from the neighbors.
        waypoints = []
        for i, g in enumerate(self.gates):
            c = g.aim_point()
            if g.orbit_side is not None and i > 0:
                prev = self.gates[i - 1]
                post = g.post_offset   # opening middle -> side post / panel
                waypoints += [(p, None) for p in self.orbit(prev.aim_point(), c, g.normal, g.orbit_side, post)]
            elif g.split_s and i > 0:
                waypoints += [(p, None) for p in self.split_s(self.gates[i - 1].aim_point(), c,
                                                              self.gates[i - 1].normal)]
            waypoints.append((c, g.normal))
        count = len(waypoints)
        dirs = [d if d is not None else unit(sub(waypoints[(i + 1) % count][0], waypoints[i - 1][0]))
                for i, (_p, d) in enumerate(waypoints)]
        # Cubic Hermite spline between waypoints: passes through every gate
        # square to it and spreads each turn over the whole run between gates.
        pts = []
        for i in range(count):
            p0, p1 = waypoints[i][0], waypoints[(i + 1) % count][0]
            span_len = norm(sub(p1, p0))
            t0 = scale(dirs[i], HERMITE_TENSION * span_len)
            t1 = scale(dirs[(i + 1) % count], HERMITE_TENSION * span_len)
            steps = max(4, int(span_len / (0.2 if store else 0.5)))
            for k in range(steps):
                u = k / steps
                h00, h10 = 2 * u ** 3 - 3 * u ** 2 + 1, u ** 3 - 2 * u ** 2 + u
                h01, h11 = -2 * u ** 3 + 3 * u ** 2, u ** 3 - u ** 2
                pts.append(add(add(scale(p0, h00), scale(t0, h10)), add(scale(p1, h01), scale(t1, h11))))
        # Resample at exactly PATH_SPACING along the arc length.
        seg = [norm(sub(pts[(i + 1) % len(pts)], pts[i])) for i in range(len(pts))]
        total = sum(seg)
        n = int(total / (PATH_SPACING if store else PREVIEW_SPACING))
        line, k, s0 = [], 0, 0.0
        for m in range(n):
            s = m * total / n
            while s > s0 + seg[k]:
                s0 += seg[k]
                k += 1
            a, b = pts[k], pts[(k + 1) % len(pts)]
            line.append(add(a, scale(sub(b, a), (s - s0) / seg[k])))
        ds = total / n
        span = max(1, round(CURVATURE_SPAN / ds))
        tangent, curvature, speed = [], [], []
        # Speed factor around each gate: narrow openings get a little extra
        # care, and each gate's learned factor slows the approach after close calls.
        zones = [(g.center, g.speed_scale * (NARROW_GATE_SLOWDOWN if g.width < NARROW_GATE_WIDTH else 1.0),
                  (HELIX_ENTRY_ZONE if g.helix_entry else NARROW_GATE_ZONE) ** 2,
                  HELIX_ENTRY_SPEED * g.speed_scale if g.helix_entry else None) for g in self.gates]
        zones = [z for z in zones if z[1] < 0.999 or z[3] is not None]
        split_s_bottoms = [g for g in self.gates if g.split_s]
        split_s_centers = [g.center for g in split_s_bottoms] + \
                          [self.gates[self.gates.index(g) - 1].center for g in split_s_bottoms]
        for i in range(n):
            back, here, ahead = line[i - span], line[i], line[(i + span) % n]
            t_in, t_out = unit(sub(here, back)), unit(sub(ahead, here))
            tangent.append(unit(add(t_in, t_out)))
            curvature.append(scale(sub(t_out, t_in), 1.0 / (span * ds)))
            radius = 1.0 / max(norm(curvature[-1]), 1e-6)
            limit = min(lim["v_max"], math.sqrt(lim["turn"] * radius))
            if any(dot(sub(here, c), sub(here, c)) < SPLIT_S_ZONE ** 2 for c in split_s_centers):
                limit = min(limit, SPLIT_S_SPEED)
            # Narrow gates and gates with recent close calls: go a bit slower near them.
            for c, factor, near2, cap in zones:
                if dot(sub(here, c), sub(here, c)) < near2:
                    limit *= factor
                    if cap is not None:   # arrive at a helix slow and settled
                        limit = min(limit, cap)
                    break
            # Over a crest the quad can only accelerate downward by gravity minus
            # a little thrust, so cap the speed that curve demands.
            if curvature[-1][2] < -1e-6:
                limit = min(limit, math.sqrt(lim["crest"] / -curvature[-1][2]))
            speed.append(limit)
        for _ in range(2):  # braking: every sample must be able to slow down for what's ahead
            for i in range(n - 1, -1, -1):
                speed[i] = min(speed[i], math.sqrt(speed[(i + 1) % n] ** 2 + 2 * lim["brake"] * ds))
        # ...and only plan speeds the quad can actually accelerate to: otherwise on a short straight
        # the plan says "sprint" then "brake", and that pitch flip balloons the quad upward.
        for _ in range(2):
            for i in range(n):
                speed[i] = min(speed[i], math.sqrt(speed[i - 1] ** 2 + 2 * ACCEL_LIMIT * ds))
        # Out of a Split-S the quad first has to stop its dive, so speed comes back gently.
        for g in split_s_bottoms:
            start = min(range(n), key=lambda i: dot(sub(line[i], g.center), sub(line[i], g.center)))
            for k in range(1, int(SPLIT_S_EXIT_LENGTH / ds)):
                i = (start + k) % n
                speed[i] = min(speed[i], math.sqrt(speed[i - 1] ** 2 + 2 * SPLIT_S_EXIT_ACCEL * ds))
        reachable = list(speed)  # acceleration: only for the lap-time estimate
        for _ in range(2):
            for i in range(n):
                reachable[i] = min(reachable[i], math.sqrt(reachable[i - 1] ** 2 + 2 * ACCEL_LIMIT * ds))
        lap_time = sum(ds / max(v, 0.5) for v in reachable)
        if store:
            self.line, self.line_speed = line, speed
            self.line_tangent, self.line_curvature = tangent, curvature
            self.line_step = ds
            self.line_length = total
            self.progress = None
            # Which sample crosses each gate, and the next gate ahead of every sample
            # (guidance blends toward that gate's newly learned position).
            self.line_gate_index = [min(range(n), key=lambda i, a=g.aim_point(): dot(sub(line[i], a), sub(line[i], a)))
                                    for g in self.gates]
            order = sorted(range(len(self.gates)), key=lambda k: self.line_gate_index[k])
            self.line_next_gate = [0] * n
            j = 0
            for i in range(n):
                while j < len(order) and self.line_gate_index[order[j]] < i:
                    j += 1
                self.line_next_gate[i] = order[j] if j < len(order) else order[0]
        return lap_time

    def optimize_apex(self):
        """Find the apex line: move each gate's crossing point inside its opening
        (keeping that gate's learned margin from the frame) to minimize the
        estimated lap time. Coordinate descent, shrinking the step each sweep."""
        best = self.build_racing_line(store=False)
        for step in (0.4, 0.2, 0.1, 0.05):
            improved = True
            while improved:
                improved = False
                for g in self.gates:
                    bounds = g.offset_bounds(g.margin)
                    for axis in (0, 1):
                        lo, hi = bounds[axis]
                        g.offset[axis] = clamp(g.offset[axis], lo, hi)
                        for direction in (1, -1):
                            old = g.offset[axis]
                            g.offset[axis] = clamp(old + direction * step, lo, hi)
                            if g.offset[axis] == old:
                                continue
                            t = self.build_racing_line(store=False)
                            if t < best - 1e-3:
                                best, improved = t, True
                                break
                            g.offset[axis] = old
        return self.build_racing_line()

    def lap_mode(self, lap):
        if lap <= 1:
            return "explore"
        lap -= 1
        return "sighting" if lap <= SIGHTING_LAPS else "attack"

    def load_skills(self):
        """Skill memory from earlier runs: start racing just below the limits it has
        already flown cleanly, and keep pushing from there."""
        self.race_limits = dict(START_LIMITS)   # limits it races at after the sighting lap
        self.skills = None
        if os.environ.get("RACE_FRESH") == "1":
            return
        try:
            with open(SKILLS_FILE, encoding="utf-8") as f:
                self.skills = json.load(f)
            for k in self.race_limits:
                learned = float(self.skills["limits"][k]) * SKILL_CARRY
                self.race_limits[k] = clamp(learned, START_LIMITS[k], LIMIT_CAPS[k])
            self.push_scale = clamp(float(self.skills.get("push_scale", 1.0)), SKILL_PUSH_MIN, 1.0)
        except (OSError, ValueError, KeyError, TypeError):
            self.skills, self.race_limits = None, dict(START_LIMITS)   # none yet (or unreadable): start fresh
            return
        print(f"SKILL MEMORY: run {len(self.skills.get('history', [])) + 1} - racing starts at "
              f"{self.race_limits['v_max'] * MPH:.0f} mph top speed, {self.race_limits['turn'] / GRAVITY:.1f} g corners, "
              f"{self.race_limits['brake'] / GRAVITY:.1f} g braking (learned on earlier runs; the course is still unknown)")

    def save_skills(self, lap_times, lap_valid):
        """End of a run: keep what it proved about its own flying for the next run.
        A clean racing lap saves the limits of its best one; racing laps with no clean
        one lower the saved limits. Returns a line for the race report."""
        if os.environ.get("RACE_FRESH") == "1":
            return "not saved (RACE_FRESH test run)"
        racing_laps = max(0, len(lap_times) - 1 - SIGHTING_LAPS)   # laps after exploring and sighting
        old = self.skills or {}
        if self.best_setup is not None and self.best_setup["limits"] != SIGHTING_LIMITS:
            limits, verdict = dict(self.best_setup["limits"]), "saved its best clean racing limits"
        elif racing_laps and old.get("limits"):
            limits = {k: max(float(v) * BACK_OFF, START_LIMITS[k]) for k, v in old["limits"].items()}
            verdict = "no clean racing lap: lowered the saved limits"
        else:
            return "unchanged (no racing laps this run)"
        valid = [lt for lt, ok in zip(lap_times, lap_valid) if ok]
        history = old.get("history", [])[-(SKILL_HISTORY - 1):] + [{
            "date": time.strftime("%Y-%m-%d %H:%M"), "laps": len(lap_times), "valid_laps": len(valid),
            "best_lap_s": round(self.best_setup["time"], 2) if self.best_setup else None,
            "top_speed_limit_mph": round(limits["v_max"] * MPH, 1)}]
        skills = {"about": "AI Grand Prix Practice skill memory: limits the drone has flown cleanly "
                           "(about itself, not the course). Delete this file to start learning from scratch.",
                  "limits": {k: round(v, 3) for k, v in limits.items()},
                  "push_scale": round(self.push_scale, 3), "history": history}
        try:
            os.makedirs(os.path.dirname(SKILLS_FILE), exist_ok=True)
            with open(SKILLS_FILE, "w", encoding="utf-8") as f:
                json.dump(skills, f, indent=2)
        except OSError as err:
            return f"could not be saved ({err})"
        return f"{verdict} for run {len(history) + 1} ({SKILLS_FILE})"

    def learn(self, lap, lap_time, errors, clearances, contacts, contact_gates=()):
        """After every lap: a clean lap is kept as the best setup if it was the
        fastest, then the limits are pushed and the apex line re-found. A close
        call commits back to the best setup so far and keeps pushing in smaller
        steps, so each lap tends to be faster than the last.
        `errors` maps gate label -> (side, up) crossing error at that gate."""
        tightest = min(clearances, key=clearances.get)
        closest = clearances[tightest]
        clean = contacts == 0 and closest >= CLOSE_CALL
        worst = max(math.hypot(*e) for e in errors.values())
        # Per-gate braking: a close call or contact at a gate means approach it
        # slower next lap; gates that stay clean slowly relax back to full speed.
        for g in self.gates:
            risky = clearances.get(g.label, 1.0) < CLOSE_CALL or g.label in contact_gates
            g.speed_scale = (max(g.speed_scale * GATE_SLOWDOWN_STEP, GATE_SPEED_MIN) if risky
                             else min(g.speed_scale * GATE_SPEED_RECOVER, 1.0))
        # Iterative learning: shift each gate's aim against the repeatable part
        # of where the drone actually crossed, so next lap it lands closer.
        for g in self.gates:
            if g.label in errors:
                for axis in (0, 1):
                    g.aim[axis] = clamp(g.aim[axis] - AIM_LEARNING_GAIN * errors[g.label][axis],
                                        -AIM_LEARNING_MAX, AIM_LEARNING_MAX)
            # Never aim outside the opening or near the ground, however the
            # drone has been drifting there.
            side_room = max(g.width / 2 - AIM_EDGE_KEEP, 0.0)
            g.aim[0] = clamp(g.aim[0], -side_room - g.offset[0], side_room - g.offset[0])
            z = g.point()[2]
            bottom = g.center[2] - g.height / 2 + AIM_EDGE_KEEP
            g.aim[1] = clamp(g.aim[1], max(AIM_MIN_HEIGHT, bottom) - z,
                             g.center[2] + g.height / 2 - AIM_EDGE_KEEP - z)
        margin = clamp(DRONE_RADIUS + 1.5 * worst + MARGIN_HEADROOM, *APEX_MARGIN_RANGE)
        if clean and (self.best_setup is None or lap_time < self.best_setup["time"]):
            self.best_setup = {"time": lap_time, "limits": dict(self.limits),
                               "offsets": [list(g.offset) for g in self.gates],
                               "margins": [g.margin for g in self.gates]}
        if clean and self.limits == SIGHTING_LIMITS:
            # Clean sighting lap on its own map: the map has settled, race from now on.
            for g in self.gates:
                g.margin = margin
            self.limits = dict(self.race_limits)
            self.planned_lap = self.optimize_apex()
            verdict = "clean sighting lap on its own map, now racing speed"
        elif clean:
            # One margin for every gate from the worst error on the lap: tested
            # against per-gate margins, which cut too close once speeds went up.
            for g in self.gates:
                g.margin = margin
            for k in self.limits:
                step = 1.0 + (PUSH[k] - 1.0) * self.push_scale
                self.limits[k] = min(self.limits[k] * step, LIMIT_CAPS[k])
            self.push_scale *= PUSH_TAPER   # big gains early, smaller ones later
            self.planned_lap = self.optimize_apex()
            verdict = "clean, pushing harder"
        else:
            self.push_scale *= 0.5
            if self.best_setup is not None:
                self.limits = dict(self.best_setup["limits"])
                for g, off, m in zip(self.gates, self.best_setup["offsets"], self.best_setup["margins"]):
                    g.offset, g.margin = list(off), max(m, margin)
                self.planned_lap = self.optimize_apex()
                verdict = f"close call, committing back to the best line ({self.best_setup['time']:.2f} s)"
            else:
                for k in self.limits:
                    self.limits[k] = max(self.limits[k] * BACK_OFF, min(START_LIMITS[k], self.limits[k]))
                for g in self.gates:
                    g.margin = margin
                self.planned_lap = self.optimize_apex()
                verdict = "close call, backing off"
        print(f"           LEARN after lap {lap}: {verdict}. Worst line error {worst:.2f} m, "
              f"closest edge {closest:.2f} m (gate {tightest}) -> margin {min(g.margin for g in self.gates):.2f} m")
        print(f"           new limits: top {self.limits['v_max']:.1f} m/s, corner {self.limits['turn']:.1f} m/s^2, "
              f"brake {self.limits['brake']:.1f} m/s^2; apex line planned at {self.planned_lap:.2f} s")

    def predict_gate_in_image(self, gate, p_est, rot):
        """Where the next gate's opening should appear in the camera image, from
        the drone's own state estimate and the track map (None if out of view)."""
        h = 0.75
        center = self.live_center(gate)
        if center is None:   # not found yet: nothing to predict
            return None
        corners = [add(center, add(scale(gate.lateral, sy * h), scale(gate.up, sz * h)))
                   for sy, sz in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
        pixels = self.detector.project([mat_t_vec(rot, sub(q, p_est)) for q in corners])
        if pixels is None:
            return None
        x0, y0 = pixels.min(axis=0)
        x1, y1 = pixels.max(axis=0)
        if x1 < 0 or y1 < 0 or x0 > CAMERA_WIDTH or y0 > CAMERA_HEIGHT:
            return None
        return pixels

    def fuse_gates(self, t, found):
        """Turn this frame's gate detections into EKF measurements: where each gate
        appears (fixes position and attitude) and which way it faces (fixes the
        heading). Which gate is it? The map gate that makes the sighting most
        consistent with the current estimate (Mahalanobis distance). Applied one
        camera frame later, like a real vision pipeline's latency."""
        for args in self.vision_pending:
            if self.ekf.update_gate(*args):
                self.last_fix = t
                self.stats.lap_fixes += 1
                self.fixes_since_gate += 1
        self.vision_pending = []
        ref = (self.ekf.p.copy(), self.ekf.R.copy())     # the state when this frame was taken
        R = ref[1]
        known = [g for g in self.gates if g.found]
        unknown = []   # sightings that match no gate it has found: maybe a new one
        for d in found:
            if d.distance > max(VISION_MAX_RANGE, EXPLORE_SPOT_RANGE):
                continue
            sight = d.center_body - self.detector.t        # camera -> gate, body frame
            sight = sight / np.linalg.norm(sight)
            lateral = 0.01 * d.distance + 0.03             # m: direction is precise...
            along = 0.02 * d.distance + 0.002 * d.distance ** 2 + 0.05   # ...range less so, worse with distance
            cov = np.eye(3) * lateral ** 2 + np.outer(sight, sight) * (along ** 2 - lateral ** 2)
            # Which way the gate faces (from the corners' perspective) fixes the heading, but only
            # up close: farther away a square can look tilted either way (planar pose ambiguity).
            # On a map it built itself, the facings were learned from these same sightings (with the
            # heading it had then), so they must not also correct the heading: that loop lets both
            # drift together. Its heading then comes from where the gates appear.
            sigma_n = 0.05 + 0.01 * d.distance if d.distance < FACING_MAX_RANGE and not self.own_map else None
            best, best_m = None, CHI2_GATE
            for g in known:
                # (A facing first measured from far away can be way off: until it has been
                # checked up close, match on position only.)
                if (abs(float(np.dot(R @ d.normal_body, g.normal))) < VISION_FACING_MIN
                        and (g.facing_checks >= FACING_TRUSTED or not self.exploring)):
                    continue   # outline bent (half-hidden gate) or not this gate
                m = self.ekf.center_mahalanobis(g.structure, g.opening_offset, g.normal, d.center_body,
                                                d.normal_body, cov, sigma_n, ref)
                if m < best_m:
                    best, best_m = g, m
            if best is None:
                world = ref[0] + R @ d.center_body
                near_known = any(norm(sub(list(world), self.live_center(g))) < EXPLORE_KNOWN_RADIUS for g in known)
                if not near_known:
                    unknown.append((d, world, R @ d.normal_body, cov))
                elif d.distance < VISION_MAX_RANGE:
                    self.rejected_known.append(t)   # a gate it knows, but not where it expects it
                continue
            if d.distance > VISION_MAX_RANGE:
                continue   # far: good enough to spot a new gate, too coarse to correct the map
            if self.own_map and d.distance < FACING_REFINE_RANGE:
                self.refine_facing(best, R @ d.normal_body, t)
            if best is not None:
                self.vision_pending.append((best.structure, best.opening_offset, best.normal, d.center_body,
                                            d.normal_body, cov, sigma_n, ref))
                if os.environ.get("RACE_EKF_DEBUG"):
                    truth = np.array(self.debug_truth) + np.array(self.debug_rot) @ d.center_body
                    err = np.linalg.norm(np.array(best.true_center) - truth)
                    if err > 0.3:
                        true_gate = min(self.gates, key=lambda g: np.linalg.norm(np.array(g.true_center) - truth)).label
                        print(f"   EKF meas t={t:6.2f} gate {best.label} (true {true_gate}) range {d.distance:5.1f} m "
                              f"err {err:4.2f} m  est err {np.linalg.norm(self.ekf.p - np.array(self.debug_truth)):4.2f} m")
        # Relocalization: it keeps seeing gates it knows, all rejected, and no fix for a while -
        # it is more lost than its uncertainty says (e.g. after hard braking with nothing in view).
        self.rejected_known = [r for r in self.rejected_known if t - r < RELOCALIZE_WINDOW]
        # (Not while exploring: there a gate seen "in the wrong place" may simply be a new one.)
        if (not self.exploring and len(self.rejected_known) >= RELOCALIZE_COUNT
                and (self.last_fix is None or t - self.last_fix > RELOCALIZE_WINDOW)):
            self.ekf.widen(*RELOCALIZE_SIGMA)
            self.rejected_known = []
            self.stats.relocalizations += 1
            print(f"[{t:6.2f}s] RELOCALIZE: known gates seen where it doesn't expect them - "
                  f"widening its position uncertainty to lock back on")
        if self.exploring and unknown:
            self.spot_gates(t, unknown)

    def run_vision(self, t, p_true, rot_true, p_est, rot, next_gate, racing):
        """Find the gates in the newest FPV frame, feed them to the state estimate,
        and check the next gate shows up where predicted. Truth only scores."""
        image = self.camera.getImage()
        if not image:
            return
        frame = np.frombuffer(image, np.uint8).reshape(CAMERA_HEIGHT, CAMERA_WIDTH, 4)
        bgr = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
        start = time.perf_counter()
        found = self.detector.detect(bgr)
        self.debug_truth, self.debug_rot = p_true, rot_true   # only for RACE_EKF_DEBUG scoring prints
        if self.ekf is not None and self.airborne:
            self.fuse_gates(t, found)
        predicted = self.predict_gate_in_image(next_gate, p_est, rot)
        locked = None
        if predicted is not None:
            # Data association: a detection whose center falls inside the predicted
            # opening (with half a gate of slack) is the next gate.
            quad = predicted.astype(np.float32).reshape(-1, 1, 2)
            slack = 0.5 * math.sqrt(max(cv2.contourArea(quad), 1.0))
            for d in found:
                cx, cy = d.corners.mean(axis=0)
                if cv2.pointPolygonTest(quad, (float(cx), float(cy)), True) > -slack:
                    locked = d
                    break
            if racing:
                self.stats.next_gate_in_view += 1
                self.stats.next_gate_locked += locked is not None
                self.stats.lap_in_view += 1
                self.stats.lap_locked += locked is not None
        self.vision_now = (len(found), locked is not None)   # for the flight recorder
        ms = (time.perf_counter() - start) * 1000
        matches, false_count = [], 0
        for d in found:
            world = add(p_true, mat_vec(rot_true, [float(x) for x in d.center_body]))
            gate = min(self.gates, key=lambda g: norm(sub(g.true_center, world)))
            error = norm(sub(gate.true_center, world))
            if error < max(1.5, 0.25 * d.distance):
                matches.append((gate.label, d.distance, error))
            else:
                false_count += 1
        if racing:
            self.stats.vision(found, matches, false_count, ms)
        if matches:
            self.vision_last = min(matches, key=lambda m: m[1]) + (t,)
        self.vision_frame += 1
        if self.vision_view is not None and self.vision_frame % VISION_VIEW_EVERY == 0:
            self.show_vision(bgr, found, predicted, locked, next_gate)

    def show_vision(self, bgr, found, predicted, locked, next_gate):
        """Perception view, like the debug screens of real AI racers:
        yellow = gate edges (segmentation), green = gate openings found with range,
        red dots = the 4 corners used for PnP, blue = where the next gate is predicted."""
        w, h = self.vision_view.getWidth(), self.vision_view.getHeight()
        k = w / CAMERA_WIDTH
        view = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA)
        if self.detector.last_mask is not None:
            mask = cv2.resize(self.detector.last_mask, (w, h), interpolation=cv2.INTER_NEAREST)
            view[cv2.Canny(mask, 50, 150) > 0] = (0, 230, 255)
        if predicted is not None:
            pts = (predicted * k).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(view, [pts], True, (255, 140, 0), 2)
            x, y = pts[:, 0, :].min(axis=0)
            tag = f"NEXT {next_gate.label}" + (f" LOCKED {locked.distance:.1f} m" if locked else "")
            cv2.putText(view, tag, (int(x), int(max(12, y - 6))), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                        (255, 140, 0), 1, cv2.LINE_AA)
        for d in found:
            pts = (d.corners * k).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(view, [pts], True, (0, 255, 0), 1)
            for c in pts[:, 0, :]:
                cv2.circle(view, (int(c[0]), int(c[1])), 2, (0, 0, 255), -1)
            if d is not locked:
                x, y = pts[2][0]
                cv2.putText(view, f"{d.distance:.0f} m", (int(x) + 2, int(y) + 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 0), 1, cv2.LINE_AA)
        cv2.putText(view, f"VISION  gates found: {len(found)}", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (0, 255, 0), 1, cv2.LINE_AA)
        cv2.putText(view, "yellow edges  green gates  red corners  blue = predicted next gate",
                    (6, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (255, 255, 255), 1, cv2.LINE_AA)
        bgra = cv2.cvtColor(view, cv2.COLOR_BGR2BGRA)
        ref = self.vision_view.imageNew(bgra.tobytes(), Display.BGRA, w, h)
        self.vision_view.imagePaste(ref, 0, 0, False)
        self.vision_view.imageDelete(ref)
        self.show_camera_window(view)

    def show_camera_window(self, view):
        """The same perception view in its own window, pinned on top in the screen's
        top-right corner, so it shows whatever Webots' overlay settings are."""
        if not self.camera_window:
            cv2.namedWindow(CAMERA_WINDOW, cv2.WINDOW_AUTOSIZE)
            try:
                import ctypes
                screen_w = ctypes.windll.user32.GetSystemMetrics(0)
            except Exception:
                screen_w = 1920
            cv2.moveWindow(CAMERA_WINDOW, screen_w - CAMERA_WINDOW_SIZE[0] - 20, 40)
            cv2.setWindowProperty(CAMERA_WINDOW, cv2.WND_PROP_TOPMOST, 1)
            self.camera_window = True
        cv2.imshow(CAMERA_WINDOW, cv2.resize(view, CAMERA_WINDOW_SIZE, interpolation=cv2.INTER_LINEAR))
        cv2.waitKey(1)

    def apply_air_drag(self, rot, vel):
        """Aerodynamics Webots doesn't model: body drag and propeller inflow loss.
        Uses the drone's true attitude and velocity (IMU and GPS readings, before
        any estimate noise). A supervisor call costs ~0.2 ms, so the force is
        applied every AERO_PERIOD steps, scaled up to deliver the same impulse."""
        v_body = mat_t_vec(rot, vel)
        f_body = [-0.5 * AIR_DENSITY * DRAG_AREA[i] * abs(v_body[i]) * v_body[i] for i in range(3)]
        # Prop thrust falls as air flows through the disc along the shaft:
        # dT = -CT_INFLOW * |w| * V_axial per rotor.
        f_body[2] -= CT_INFLOW * sum(self.motors.omega) * v_body[2]
        self.body.addForce(scale(mat_vec(rot, f_body), AERO_PERIOD * self.dt_ms / self.physics_ms), False)

    # ------------------------------------------------------------ control
    def fly(self, v_des, yaw_des, rot, rates, vel, accel_ff=(0.0, 0.0, 0.0)):
        """Velocity setpoint (+ optional acceleration feedforward) -> motor commands."""
        err = sub(v_des, vel)
        if norm(err) < VEL_INT_WINDOW:
            for i in range(3):
                self.vel_integral[i] = clamp(self.vel_integral[i] + VEL_INT_GAIN * err[i] * self.dt,
                                             -VEL_INT_LIMIT, VEL_INT_LIMIT)
        speed = norm(vel)
        drag_ff = scale(vel, 0.5 * AIR_DENSITY * DRAG_AREA_FF * speed / MASS)
        acc = add(add(add(scale(err, VEL_GAIN), self.vel_integral), drag_ff), list(accel_ff))

        horizontal = math.hypot(acc[0], acc[1])
        if horizontal > MAX_HORIZONTAL_ACCEL:
            acc[0] *= MAX_HORIZONTAL_ACCEL / horizontal
            acc[1] *= MAX_HORIZONTAL_ACCEL / horizontal
        acc[2] = clamp(acc[2] + GRAVITY, MIN_VERTICAL_ACCEL, MAX_CLIMB_ACCEL + GRAVITY)

        # Desired attitude: body Z along the acceleration vector, nose on yaw_des.
        z_des = unit(acc)
        x_course = [math.cos(yaw_des), math.sin(yaw_des), 0.0]
        y_des = unit(cross(z_des, x_course))
        x_des = cross(y_des, z_des)
        r_des = [[x_des[i], y_des[i], z_des[i]] for i in range(3)]

        z_body = column(rot, 2)
        collective = MASS * max(dot(acc, z_body), 0.0)
        # While the frame is still rotating toward a new thrust direction, cap
        # thrust so its vertical part can't exceed what altitude hold needs
        # (otherwise the quad balloons upward on every hard brake).
        if z_body[2] > 0.15:
            collective = min(collective, MASS * (acc[2] + VERTICAL_THRUST_HEADROOM) / z_body[2])
        self.debug = (collective, acc[2])

        # Attitude error e_R = 0.5 * vee(Rd^T R - R^T Rd)
        m = [[sum(r_des[k][i] * rot[k][j] - rot[k][i] * r_des[k][j] for k in range(3))
              for j in range(3)] for i in range(3)]
        e_rot = [0.5 * m[2][1], 0.5 * m[0][2], 0.5 * m[1][0]]

        rate_sp = [clamp(-ATT_GAIN[i] * e_rot[i], -MAX_RATE[i], MAX_RATE[i]) for i in range(3)]
        j_omega = [INERTIA[i] * rates[i] for i in range(3)]
        gyro_torque = cross(rates, j_omega)
        torque = [INERTIA[i] * RATE_GAIN[i] * (rate_sp[i] - rates[i]) + gyro_torque[i] for i in range(3)]

        self.mix(collective, torque, dot(vel, z_body))

    def mix(self, collective, torque, inflow):
        k = CQ / CT
        thrust = []
        for _name, x, y, spin in MOTORS:
            thrust.append(collective / 4.0
                          + torque[0] * y / (4 * ARM * ARM)
                          - torque[1] * x / (4 * ARM * ARM)
                          + torque[2] * YAW_REACTION * spin / (4 * k))
        t_max = max(CT * OMEGA_MAX ** 2 - CT_INFLOW * OMEGA_MAX * max(inflow, 0.0), 0.5)
        t_min = CT * OMEGA_IDLE ** 2
        over = max(thrust) - t_max
        if over > 0:
            thrust = [t - over for t in thrust]
        under = t_min - min(thrust)
        if under > 0:
            thrust = [t + under for t in thrust]
        omega = [Motors.speed_for_thrust(clamp(t, t_min, t_max), inflow) for t in thrust]
        self.motors.command(omega, self.dt)

    def hold_position(self, target, p, max_speed, gain=1.6):
        v = scale(sub(target, p), gain)
        s = norm(v)
        return scale(v, max_speed / s) if s > max_speed else v

    # ------------------------------------------------------------ guidance
    def race_setpoint(self, p, speed_now):
        """Follow the racing line: fly along its direction a moment ahead and
        steer back onto it in proportion to the cross-track error."""
        n = len(self.line)
        if self.progress is None:
            window = range(n)
            start = 0
        else:
            window = range(80)
            start = self.progress
        best, best_d = start, float("inf")
        for k in window:
            i = (start + k) % n
            d = dot(sub(self.line[i], p), sub(self.line[i], p))
            if d < best_d:
                best, best_d = i, d
        self.progress = best
        lead = round(clamp(GUIDANCE_LEAD_TIME * speed_now, 0.25, 3.0) / self.line_step)
        i = (best + lead) % n
        j = (i + 4) % n
        tangent = self.line_tangent[i]
        speed = self.line_speed[best]
        # Pull back onto the line sideways/vertically only. An along-track part
        # would jitter the speed command every time the nearest sample steps
        # forward, and the quad would rock back and forth.
        # The line target near a gate follows where the map NOW puts that gate.
        target = add(self.line[best], self.map_shift(best))
        self.target = (target, speed)   # the waypoint being steered at, for the logs
        offset = sub(target, p)
        offset = sub(offset, scale(tangent, dot(offset, tangent)))
        correction = scale(offset, CROSS_TRACK_GAIN)
        v_des = add(scale(tangent, speed), correction)
        # Feedforward: centripetal acceleration for the line's curvature plus
        # the planned speed change (braking / accelerating) along it.
        planned = self.line_speed[i]
        accel_ff = add(scale(self.line_curvature[i], planned * planned),
                       scale(tangent, (self.line_speed[j] ** 2 - planned ** 2) / (2 * 4 * self.line_step)))
        size = norm(accel_ff)
        if size > FEEDFORWARD_LIMIT:
            accel_ff = scale(accel_ff, FEEDFORWARD_LIMIT / size)
        # Nose along the line; while the line points nearly straight up or down
        # (the Split-S dive) its heading is meaningless, so hold the last one.
        # The nose swings at a limited rate: the 180 deg turn-around after a
        # Split-S would otherwise ask the attitude loop for a half-turn at once.
        heading = math.atan2(tangent[1], tangent[0])
        if self.race_yaw is None:
            self.race_yaw = heading
        elif math.hypot(tangent[0], tangent[1]) > 0.3:
            turn = math.atan2(math.sin(heading - self.race_yaw), math.cos(heading - self.race_yaw))
            self.race_yaw += clamp(turn, -YAW_SLEW * self.dt, YAW_SLEW * self.dt)
        return v_des, self.race_yaw, accel_ff

    def hud(self, lines):
        # Big white text with a dark copy just behind it so it reads on grass.
        for i, text in enumerate(lines):
            y = HUD_TOP + HUD_LINE * i
            self.robot.setLabel(20 + i, text, 0.012, y + 0.004, HUD_SIZE, 0x000000, 0.2, "Arial")
            self.robot.setLabel(i, text, 0.01, y, HUD_SIZE, 0xFFFFFF, 0.0, "Arial")

    # ------------------------------------------------------------ main loop
    def run(self):
        self.robot.step(self.dt_ms)
        self.load_gates()
        print(f"AI Grand Prix Practice: {len(self.gates)} gates loaded, {LAPS} laps, "
              f"mass {MASS:.2f} kg, max thrust {4 * CT * OMEGA_MAX ** 2:.0f} N "
              f"(thrust/weight {4 * CT * OMEGA_MAX ** 2 / (MASS * GRAVITY):.1f})")
        print(f"Software: Python {sys.version.split()[0]}, OpenCV {cv2.__version__}, numpy {np.__version__}")
        physical = len({g.number for g in self.gates})
        print("COURSE: UNKNOWN - the drone has no map, no waypoints, no gate positions.")
        print(f"  Race rules it is told: {physical} gates flown in order (17 openings); a double gate is flown top"
              " opening first, then the bottom one;")
        for g in self.gates:
            if g.label.endswith("top"):
                how = "Split-S" if self.gate_is_split_top(g) else "helix"
                print(f"    gate {g.number}: double gate, {how}")
        print("  Lap 1 = EXPLORATION: search for each gate with the camera, map it, fly through it, find the next.")
        print("  Then it builds an apex line on its own map and races, learning and getting faster every lap.")

        phase = "ARMING"
        countdown_shown = None
        go_label_shown = False
        step_count = 0
        stuck_since = None
        phase_start = self.robot.getTime()
        home = self.gps.getValues()
        home_xy = [home[0], home[1]]
        gate_idx = 0
        lap = 0
        lap_start = None
        lap_times = []
        lap_valid = []
        lap_missed = []
        lap_errors = {}
        lap_contact_gates = set()
        lap_clearances = {}
        lap_hits_start = 0
        first_gate_time = None
        finish_time = None
        race_start = None
        prev_s = None
        refly = False      # the referee's current gate was missed: it must be flown again
        prev_s_next = None
        top_speed = 0.0
        hits = 0
        in_contact = False
        last_hud = -1.0
        last_status = 0
        last_state = None
        self.open_blackbox()
        last_contact_check = -1.0
        landed_since = None

        profiling = os.environ.get("RACE_PROFILE")
        if profiling:
            import time
            step_wall = ctrl_wall = 0.0
            mark = time.perf_counter()
        while self.robot.step(self.dt_ms) != -1:
            t = self.robot.getTime()
            if profiling:
                now = time.perf_counter()
                step_wall += now - mark
                if int(t) == 30 and int(t - self.dt) == 29:
                    print(f"PROFILE 30 s sim: webots step {step_wall:.1f} s wall, controller {ctrl_wall:.1f} s wall")
                    import pstats
                    pstats.Stats(PROFILER).sort_stats("tottime").print_stats(12)
            self.battery.update(self.motors.omega, self.dt)

            # Ground truth from the simulator: aerodynamics, scoring and logs only.
            rot_true = mat_from_quaternion(self.imu.getQuaternion())
            rates_true = self.gyro.getValues()
            p_now = self.gps.getValues()
            v_now = self.gps.getSpeedVector()
            step_count += 1
            if step_count % AERO_PERIOD == 0:
                self.apply_air_drag(rot_true, v_now)
            # Visual-inertial estimate from the drone's own sensors: integrate the
            # (biased, noisy) gyro and accelerometer; the camera's gate sightings
            # correct them in run_vision. Flight control uses only this estimate.
            gyro = [w + b + self.rng.gauss(0.0, GYRO_NOISE) for w, b in zip(rates_true, self.gyro_bias)]
            accel = [a + b + self.rng.gauss(0.0, ACCEL_NOISE) for a, b in zip(self.accel.getValues(), self.accel_bias)]
            if self.ekf is None:   # the surveyed launch pad: known start position and heading
                # No map: gates are added as the camera finds them.
                self.ekf = VisualInertialEKF(home, rot_true, ACCEL_NOISE, GYRO_NOISE, ACCEL_BIAS_WALK,
                                             GYRO_BIAS_WALK, ACCEL_BIAS_SIGMA, GYRO_BIAS_SIGMA)
                self.ekf.use_facing = os.environ.get("RACE_EKF_FACING", "1") == "1"
            self.ekf.predict(np.array(accel), np.array(gyro), self.dt)
            self.airborne = phase not in ("ARMING", "COUNTDOWN", "DISARMED", "CRASHED")
            if phase in ("ARMING", "COUNTDOWN"):
                # On the pad: position known, velocity zero, and the gyro reads only its
                # bias (the arming calibration) - this also calibrates the accelerometer.
                self.ekf.update_zero_velocity()
                self.ekf.update_position(np.array(home), np.eye(3) * 0.01 ** 2)
                self.ekf.update_gyro_at_rest(np.array(gyro))
            elif phase == "DISARMED":
                self.ekf.update_zero_velocity()
            if self.airborne and step_count % (BARO_PERIOD_MS // self.dt_ms) == 0:
                dt_b = BARO_PERIOD_MS / 1000.0
                self.baro_drift += self.rng.gauss(0.0, BARO_DRIFT_WALK * math.sqrt(dt_b))
                baro = (p_now[2] - home[2] + self.baro_drift + self.rng.gauss(0.0, BARO_NOISE)
                        + self.baro_speed_err * norm(v_now) ** 2)
                v_est2 = float(self.ekf.v @ self.ekf.v)
                sigma = math.hypot(BARO_NOISE + 0.05, BARO_TRUST_SPEED_ERR * v_est2)
                self.ekf.update_altitude(home[2] + baro, sigma)
            p, vel = [float(x) for x in self.ekf.p], [float(x) for x in self.ekf.v]
            rot = self.ekf.R.tolist()
            rates = [w - b for w, b in zip(gyro, self.ekf.b_g)]
            if phase == "RACE" and step_count % 10 == 0:
                self.stats.attitude(self.ekf.R, rot_true)
            speed = norm(v_now)
            top_speed = max(top_speed, speed) if phase == "RACE" else top_speed
            self.stats.sample(self.dt, speed, rot_true, rates_true, self.motors.omega, self.battery, phase == "RACE")
            est_error = norm(sub(p, p_now))   # the drone's own estimate vs truth (scoring only)
            if phase == "RACE":
                self.stats.estimate(est_error)
                if self.ekf is not None:
                    blind = t - (self.last_fix or race_start)
                    self.stats.blind_max = max(self.stats.blind_max, blind)
                    self.stats.lap_blind_max = max(self.stats.lap_blind_max, blind)
            yaw_now = math.atan2(rot[1][0], rot[0][0])
            if step_count % (CAMERA_PERIOD // self.dt_ms) == 0:
                # A perception failure must never take the flight controller down:
                # like a real racer, drop that frame and keep flying.
                try:
                    heading_for = self.gates[self.exp["next"]] if self.exploring else self.gates[gate_idx]
                    self.run_vision(t, p_now, rot_true, p, rot, heading_for, phase == "RACE")
                except Exception as error:
                    self.stats.vision_errors += 1
                    if self.stats.vision_errors <= 3:
                        print(f"[{t:6.2f}s] VISION frame dropped ({type(error).__name__}: {error}) - still flying")

            if phase == "ARMING":
                self.mix(0.0, [0.0, 0.0, 0.0], 0.0)
                if t - phase_start > ARM_TIME:
                    self.yaw_target = yaw_now
                    if self.test_mode == "hover":
                        phase, phase_start = "TAKEOFF", t
                        print(f"[{t:6.2f}s] Armed. Taking off.")
                    else:
                        phase, phase_start = "COUNTDOWN", t
                        print(f"[{t:6.2f}s] Armed on the launch pad. Race starting in {COUNTDOWN_SECONDS}...")

            elif phase == "COUNTDOWN":
                self.mix(0.0, [0.0, 0.0, 0.0], 0.0)
                remaining = COUNTDOWN_SECONDS - int(t - phase_start)
                if remaining > 0:
                    if remaining != countdown_shown:
                        countdown_shown = remaining
                        print(f"[{t:6.2f}s] {remaining}...")
                        self.robot.setLabel(BIG_LABEL, str(remaining), 0.46, 0.3, 0.5, 0xFFD000, 0.0, "Arial")
                else:
                    phase, phase_start = "RACE", t
                    race_start = t
                    print(f"[{t:6.2f}s] GO! GO! GO! Launching - {LAPS} laps.")
                    self.robot.setLabel(BIG_LABEL, "GO!", 0.4, 0.3, 0.5, 0x00FF60, 0.0, "Arial")

            elif phase == "TAKEOFF":
                target = [home_xy[0], home_xy[1], TAKEOFF_ALTITUDE]
                self.fly(self.hold_position(target, p, 3.0), self.yaw_target, rot, rates, vel)
                if p_now[2] > TAKEOFF_ALTITUDE - 0.15 and t - phase_start > 1.0:
                    phase, phase_start = "HOVER_TEST", t
                    print(f"[{t:6.2f}s] Hover test: yaw step to +90 deg.")

            elif phase == "HOVER_TEST":
                target = [home_xy[0], home_xy[1], TAKEOFF_ALTITUDE]
                yaw_des = self.yaw_target + (math.pi / 2 if t - phase_start > 1.0 else 0.0)
                self.fly(self.hold_position(target, p, 3.0), yaw_des, rot, rates, vel)
                if t - phase_start > 5.0:
                    phase, phase_start = "LAND", t

            elif phase == "RACE":
                if self.exploring:
                    v_des, yaw_des, accel_ff = self.explore_setpoint(t, p, vel, yaw_now)
                else:
                    v_des, yaw_des, accel_ff = self.race_setpoint(p, norm(vel))
                if p[2] < LAUNCH_CLEAR_HEIGHT and t - race_start < 1.0:
                    # Launch: punch straight up off the pad before tilting into
                    # the racing line, so the props never touch the ground.
                    horizontal = math.hypot(v_des[0], v_des[1])
                    if horizontal > LAUNCH_HORIZONTAL_SPEED:
                        v_des[0] *= LAUNCH_HORIZONTAL_SPEED / horizontal
                        v_des[1] *= LAUNCH_HORIZONTAL_SPEED / horizontal
                    v_des[2] = max(v_des[2], LAUNCH_CLIMB_SPEED)
                    accel_ff = (0.0, 0.0, 0.0)
                self.fly(v_des, yaw_des, rot, rates, vel, accel_ff)
                if t - race_start > 0.6 and not go_label_shown:
                    go_label_shown = True
                    self.robot.setLabel(BIG_LABEL, "", 0.4, 0.3, 0.5, 0x00FF60, 0.0, "Arial")
                if os.environ.get("RACE_TRACE") and int(t * 10) != int((t - self.dt) * 10):
                    if self.exploring:   # no racing line yet: show the exploration target instead
                        line_pt, tag = (self.target[0] if self.target else p), self.exp["mode"][:4]
                    else:
                        line_pt, tag = self.line[self.progress], f"{self.progress:4d}"
                    print(f"   trace t={t:5.2f} p=({p_now[0]:5.1f},{p_now[1]:5.1f},{p_now[2]:4.2f}) "
                          f"est=({p[0]:5.1f},{p[1]:5.1f},{p[2]:4.2f}) "
                          f"idx={tag} line=({line_pt[0]:5.1f},{line_pt[1]:5.1f},{line_pt[2]:4.2f}) "
                          f"vdes=({v_des[0]:+5.1f},{v_des[1]:+5.1f},{v_des[2]:+5.1f}) "
                          f"v=({v_now[0]:+5.1f},{v_now[1]:+5.1f},{v_now[2]:+5.1f}) "
                          f"ff=({accel_ff[0]:+5.1f},{accel_ff[1]:+5.1f},{accel_ff[2]:+5.1f}) "
                          f"tilt={math.degrees(math.acos(clamp(rot[2][2], -1, 1))):4.0f}")

                # Referee: gate passes are judged on the real gates and the real position. Gates
                # count in order; a missed gate must be flown again (a run only counts if every
                # gate is passed) - unless the drone carries on through the next one instead.
                nxt = self.gates[(gate_idx + 1) % len(self.gates)]
                s_next = nxt.signed_distance(p_now, truth=True)
                if (lap_start is not None and prev_s_next is not None and prev_s_next > 0 >= s_next
                        and nxt.inside_opening(p_now, truth=True)):
                    skipped = self.gates[gate_idx].label
                    print(f"[{t:6.2f}s] Gate {skipped} SKIPPED - it flew on through gate {nxt.label}")
                    if skipped not in lap_missed:
                        lap_missed.append(skipped)
                    gate_idx = (gate_idx + 1) % len(self.gates)
                    prev_s, refly = prev_s_next, False
                    nxt = self.gates[(gate_idx + 1) % len(self.gates)]
                    s_next = nxt.signed_distance(p_now, truth=True)
                prev_s_next = s_next
                gate = self.gates[gate_idx]
                s_now = gate.signed_distance(p_now, truth=True)
                if prev_s is not None and prev_s > 0 >= s_now and norm(sub(p_now, gate.true_center)) < 4.0:
                    clean = gate.inside_opening(p_now, truth=True)
                    offset = sub(p_now, gate.true_center)
                    print(f"[{t:6.2f}s] Gate {gate.label:>9} ({gate_idx + 1:2d}/{len(self.gates)}) "
                          f"{'PASS' if clean else 'MISS'}  {speed:5.1f} m/s ({speed * MPH:5.1f} mph)"
                          f"  off-center {dot(offset, gate.true_lateral):+.2f} m side, {offset[2]:+.2f} m up")
                    self.stats.gate_pass(gate, t, dot(offset, gate.true_lateral), offset[2], speed, clean,
                                         gate.clearance(p_now, truth=True))
                    if gate.found:
                        believed = sub(p, self.live_center(gate))
                        print(f"           drone's own view: {dot(believed, gate.lateral):+.2f} m side, "
                              f"{believed[2]:+.2f} m up | its position error {norm(sub(p, p_now)) * 100:.0f} cm"
                              f" | {self.fixes_since_gate} camera fixes since the last gate")
                    else:
                        print("           drone's own view: it hadn't found this gate yet")
                    self.fixes_since_gate = 0
                    if not clean:
                        refly = True                      # still this gate: it has to come back for it
                        if lap_start is not None and gate.label not in lap_missed:
                            lap_missed.append(gate.label)
                    else:
                        if refly:
                            refly = False                 # flown again properly: the lap still counts
                            if gate.label in lap_missed:
                                lap_missed.remove(gate.label)
                        if lap_start is not None and gate.found and not self.exploring:
                            # The learning only gets what the drone itself knows: its own estimate
                            # of where it crossed, against where its learned map puts the gate.
                            live = self.live_center(gate)
                            miss = sub(sub(p, live), sub(gate.point(), gate.center))
                            lap_errors[gate.label] = (dot(miss, gate.lateral), dot(miss, gate.up))
                            lap_clearances[gate.label] = gate.clearance(add(gate.center, sub(p, live)))
                        if gate_idx == 0:
                            if first_gate_time is None:
                                first_gate_time = t
                            if lap_start is not None:
                                lap_times.append(t - lap_start)
                                lap += 1
                                # Gates must be flown in order and direction; a missed gate that
                                # isn't flown again invalidates the lap.
                                valid = not lap_missed
                                lap_valid.append(valid)
                                print(f"[{t:6.2f}s] LAP {lap} complete: {lap_times[-1]:.2f} s  [{self.lap_mode(lap)}]"
                                      + ("" if valid else f"  (INVALID - missed gate {lap_missed})"))
                                used = (self.stats.energy_at_lap_start - self.battery.energy) / 3600 \
                                    if self.stats.energy_at_lap_start else 0.0
                                print(self.stats.lap_telemetry(lap, lap_times[-1], used))
                                self.stats.lap_done(lap, lap_times[-1], valid, self.lap_mode(lap),
                                                    max((math.hypot(*e) for e in lap_errors.values()), default=0.0),
                                                    min(lap_clearances.values(), default=1.0), self.limits,
                                                    self.planned_lap or 0.0, self.battery)
                                if lap_errors:   # a racing lap (the exploration lap builds the line instead)
                                    self.commit_map(lap)   # the apex line is rebuilt on the map learned so far
                                    self.learn(lap, lap_times[-1], lap_errors, lap_clearances,
                                               hits - lap_hits_start, lap_contact_gates)
                                lap_missed, lap_errors, lap_clearances = [], {}, {}
                                lap_contact_gates = set()
                                lap_hits_start = hits
                            lap_start = t
                            finish_time = t
                            self.stats.lap_started(t, self.battery)
                            if lap >= LAPS:
                                phase, phase_start = "RETURN", t
                                print(f"[{t:6.2f}s] Race finished. Returning to launch pad.")
                        gate_idx = (gate_idx + 1) % len(self.gates)
                        s_now = self.gates[gate_idx].signed_distance(p_now, truth=True)
                        prev_s_next = None
                prev_s = s_now

                if t - race_start > RACE_TIMEOUT:
                    phase, phase_start = "RETURN", t
                    print(f"[{t:6.2f}s] Race timeout. Returning to launch pad.")
                elif self.battery.percent < LOW_BATTERY:
                    phase, phase_start = "RETURN", t
                    print(f"[{t:6.2f}s] EMERGENCY: Battery low ({self.battery.percent:.1f}%). "
                          f"Returning to land!")
                elif self.explore_failed:
                    phase, phase_start = "RETURN", t
                    print(f"[{t:6.2f}s] Exploration failed (could not find the next gate). Returning to land.")

            elif phase == "RETURN":
                # Brake and climb straight up above the gates first (drifting sideways while
                # still low can clip a frame), then fly home high.
                target = [home_xy[0], home_xy[1], RETURN_ALTITUDE]
                v_des = self.hold_position(target, p, 8.0)
                if p[2] < RETURN_ALTITUDE - 0.5:
                    v_des[0] = v_des[1] = 0.0
                yaw_des = math.atan2(v_des[1], v_des[0]) if math.hypot(v_des[0], v_des[1]) > 1.0 else yaw_now
                self.fly(v_des, yaw_des, rot, rates, vel)
                if norm(sub(target, p)) < 0.3 and norm(vel) < 0.5:
                    phase, phase_start = "LAND", t
                    self.yaw_target = yaw_now
                    print(f"[{t:6.2f}s] Over the pad. Landing.")

            elif phase == "LAND":
                v_des = self.hold_position([home_xy[0], home_xy[1], p[2]], p, 1.0)
                v_des[2] = -1.0 if p[2] > 1.0 else -0.4
                self.fly(v_des, self.yaw_target, rot, rates, vel)
                # Touchdown, as a flight controller detects it: descending is commanded
                # but the estimate says the drone has stopped moving down, near the ground.
                if p[2] < 0.5 and abs(vel[2]) < 0.1 and t - phase_start > 1.0:
                    landed_since = landed_since or t
                    if t - landed_since > 0.3:
                        self.motors.stop()
                        phase = "DISARMED"
                        print(f"[{t:5.1f}s] state=LANDED    - Battery: {self.battery.percent:5.1f}% "
                              f"({self.battery.energy:.0f} J) {self.battery.volts:4.1f} V | alt {p_now[2]:4.2f} m")
                        print(f"[{t:6.2f}s] Landed. Motors disarmed.")
                        self.summary(lap_times, lap_valid, top_speed, hits, race_start, first_gate_time, finish_time, t)
                        if self.autoquit:
                            self.quit_after_flush(0)
                        self.finish("Race complete")
                        break
                else:
                    landed_since = None

            elif phase == "DISARMED":
                self.motors.stop()

            elif phase == "CRASHED":
                self.motors.stop()

            # Crash and gate-contact monitoring while flying.
            launching = phase == "RACE" and t - race_start < 1.0
            scanning = self.exploring and self.exp["mode"] == "scan"   # hovering on purpose to look around
            if phase == "RACE" and speed < 0.5 and not scanning:
                stuck_since = stuck_since if stuck_since is not None else t
            else:
                stuck_since = None
            if phase in ("RACE", "RETURN") and not launching:
                stuck = stuck_since is not None and t - stuck_since > STUCK_TIME
                if column(rot_true, 2)[2] < -0.2 or (p_now[2] < 0.12 and speed > 3.0) or stuck:
                    phase = "CRASHED"
                    self.motors.stop()
                    print(f"[{t:6.2f}s] CRASH{' (stuck on an obstacle)' if stuck else ''} at "
                          f"({p_now[0]:.1f}, {p_now[1]:.1f}, {p_now[2]:.2f}) "
                          f"heading for gate {self.gates[gate_idx].label}.")
                    self.summary(lap_times, lap_valid, top_speed, hits, race_start, first_gate_time, finish_time, t)
                    if self.autoquit:
                        self.quit_after_flush(1)
                    self.finish("Race ended by a crash")
                    break
                elif t - last_contact_check >= 0.01:
                    last_contact_check = t
                    touching = len(self.body.getContactPoints(True)) > 0
                    if touching and not in_contact:
                        hits += 1
                        print(f"[{t:6.2f}s] Contact! (hit #{hits}) near gate {self.gates[gate_idx].label}")
                        lap_contact_gates.update({self.gates[gate_idx].label, self.gates[gate_idx - 1].label})
                    in_contact = touching

            if self.autoquit and t > RACE_TIMEOUT + 40 and phase not in ("DISARMED",):
                print(f"[{t:6.2f}s] Test time limit reached in phase {phase}.")
                self.robot.simulationQuit(2)

            if self.test_mode == "hover" and int(t * 4) != int((t - self.dt) * 4) and t < 9:
                col, acc_z = getattr(self, "debug", (0.0, 0.0))
                true_v = self.body.getVelocity()
                print(f"[{t:6.2f}s] {phase:10} z={p_now[2]:.2f} vz_gps={v_now[2]:+.2f} "
                      f"vz_true={true_v[2]:+.2f} T={col:6.2f}N accz={acc_z:+.2f} "
                      f"w={[round(w) for w in self.motors.omega]} yaw={math.degrees(yaw_now):6.1f} "
                      f"r={rates[2]:+.2f}")

            # State changes, like the lab controllers.
            state = self.flight_state(phase, t, race_start)
            if state != last_state:
                print(f"[{t:6.2f}s] STATE: {last_state or 'START'} -> {state}")
                last_state = state

            # Flight recorder (black box): a CSV row every 50 ms.
            if self.blackbox and step_count % BLACKBOX_EVERY == 0:
                self.record(t, state, lap, gate_idx, p_now, v_now, rot_true, p, vel, rot, speed)

            # Status log once per second, like the lab controllers.
            if int(t + 1e-9) != last_status and self.test_mode != "hover":
                last_status = int(t + 1e-9)
                print(f"[{t:5.1f}s] state={self.flight_state(phase, t, race_start):9} - "
                      f"Battery: {self.battery.percent:5.1f}% "
                      f"({self.battery.energy:.0f} J) {self.battery.volts:4.1f} V {self.battery.amps:5.1f} A"
                      f" | alt {p_now[2]:4.2f} m | {speed * MPH:5.1f} mph"
                      f" | est err {est_error * 100:4.1f} cm"
                      f" | lap {min(lap + 1, LAPS)}/{LAPS} gate {self.gates[gate_idx].label}"
                      + (f" | vision: gate {self.vision_last[0]} at {self.vision_last[1]:4.1f} m"
                         f" (err {self.vision_last[2] * 100:3.0f} cm)"
                         if self.vision_last and t - self.vision_last[3] < 1.0 else " | vision: -"))
                roll, pitch, yaw = euler_deg(rot)
                rpm = sum(self.motors.omega) / 4 * 60 / (2 * math.pi)
                g_load = sum(CT * w * w for w in self.motors.omega) / (MASS * GRAVITY)
                sure = f"+-{self.ekf.position_sigma() * 100:.0f} cm" if self.ekf is not None else "-"
                if self.target and phase == "RACE":
                    (tx, ty, tz), planned = self.target
                    g_next = self.gates[self.exp["next"]] if self.exploring else self.gates[gate_idx]
                    nxt = self.live_center(g_next)
                    where = (f"at x {nxt[0]:7.2f}  y {nxt[1]:7.2f}  z {nxt[2]:5.2f} m" if nxt
                             else "not found yet - searching")
                    doing = f"EXPLORING ({self.exp['mode']})" if self.exploring else "racing"
                    print(f"          {doing}: position x {p[0]:7.2f}  y {p[1]:7.2f}  z {p[2]:5.2f} m (estimated)"
                          f" -> steering at waypoint x {tx:7.2f}  y {ty:7.2f}  z {tz:5.2f} m, planned {planned * MPH:5.1f} mph"
                          f" | next gate {g_next.label} {where}")
                print(f"          drone's own estimate: roll {roll:+6.1f}  pitch {pitch:+6.1f}  heading {yaw:+6.1f} deg"
                      f" | {g_load:3.1f} g | motors {rpm:6.0f} rpm ({100 * rpm / (OMEGA_MAX * 60 / (2 * math.pi)):3.0f}%)"
                      f" | how sure of its position: {sure} | gates in view {self.vision_now[0]}"
                      f"{', next gate LOCKED' if self.vision_now[1] else ''}")
                if self.blackbox:
                    self.blackbox.flush()

            # Every third camera frame (~10 Hz), saved on the step it was taken so pose and image match.
            if self.dataset_dir and phase == "RACE" and step_count % (3 * CAMERA_PERIOD // self.dt_ms) == 0:
                name = f"fpv_{t:07.3f}.png"
                self.robot.getDevice("camera").saveImage(os.path.join(self.dataset_dir, name), 100)
                with open(os.path.join(self.dataset_dir, "poses.csv"), "a") as log:
                    log.write(f"{name},{t:.3f}," + ",".join(f"{x:.4f}" for x in p_now + v_now)
                              + "," + ",".join(f"{x:.6f}" for row in rot_true for x in row) + "\n")
                if not os.path.exists(os.path.join(self.dataset_dir, "gates.csv")):
                    with open(os.path.join(self.dataset_dir, "gates.csv"), "w") as log:
                        for g in self.gates:
                            log.write(f"{g.label}," + ",".join(f"{x:.4f}" for x in g.true_center + g.true_normal
                                                                    + g.true_lateral + g.up)
                                      + f",{g.width},{g.height}\n")

            snapshot_dir = os.environ.get("RACE_SNAPSHOT_DIR")
            if snapshot_dir and any(int(t * 1000) == int(s * 1000) for s in (3.0, 7.0, 8.0, 10.3, 14.5, 15.6, 16.6, 17.6)):
                import time
                with open(os.path.join(snapshot_dir, "speed.txt"), "a") as log:
                    log.write(f"sim {t:.1f} s  wall {time.perf_counter():.1f} s\n")
                self.robot.exportImage(os.path.join(snapshot_dir, f"view_{t:05.1f}.jpg"), 90)
                self.robot.getDevice("camera").saveImage(os.path.join(snapshot_dir, f"fpv_{t:05.1f}.jpg"), 90)

            if profiling:
                mark = time.perf_counter()
                ctrl_wall += mark - now

            if t - last_hud >= HUD_PERIOD:
                last_hud = t
                lap_clock = t - lap_start if lap_start is not None and phase == "RACE" else 0.0
                best = min(lap_times) if lap_times else None
                self.hud([
                    "AI Grand Prix Practice  |  autonomous 7in",
                    f"{self.flight_state(phase, t, race_start)}   lap {min(lap + 1, LAPS)}/{LAPS} ({self.lap_mode(min(lap + 1, LAPS))})"
                    f"   gate {self.gates[gate_idx].label}",
                    f"lap time {lap_clock:5.2f} s   best {best:.2f} s" if best else f"lap time {lap_clock:5.2f} s",
                    f"speed {speed * MPH:5.1f} mph   top {top_speed * MPH:5.1f} mph",
                    f"battery {self.battery.percent:5.1f}%  {self.battery.volts:4.1f} V  {self.battery.amps:5.1f} A",
                ])

    BLACKBOX_COLUMNS = (
        "time_s,state,lap,next_gate,"
        "x_m,y_m,z_m,x_est_m,y_est_m,z_est_m,position_error_cm,how_sure_cm,"
        "vx_ms,vy_ms,vz_ms,vx_est_ms,vy_est_ms,vz_est_ms,speed_mph,"
        "roll_deg,pitch_deg,heading_deg,roll_est_deg,pitch_est_deg,heading_est_deg,"
        "motor1_rpm,motor2_rpm,motor3_rpm,motor4_rpm,thrust_N,g_load,"
        "battery_pct,battery_V,battery_A,gates_in_view,next_gate_locked,"
        "waypoint_x_m,waypoint_y_m,waypoint_z_m,planned_speed_mph,next_gate_x_m,next_gate_y_m,next_gate_z_m")

    def open_blackbox(self):
        """Flight recorder, like a flight controller's blackbox log: one CSV per race in
        the project's logs/ folder (opens in Excel). Only the newest few are kept."""
        if self.autoquit and not os.environ.get("RACE_BLACKBOX"):
            return   # headless test runs don't fill the folder
        folder = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "logs"))
        os.makedirs(folder, exist_ok=True)
        old = sorted(f for f in os.listdir(folder) if f.startswith("flight_") and f.endswith(".csv"))
        for name in old[:max(0, len(old) - (BLACKBOX_KEEP - 1))]:
            os.remove(os.path.join(folder, name))
        path = os.path.join(folder, time.strftime("flight_%Y-%m-%d_%H-%M-%S.csv"))
        self.blackbox = open(path, "w", buffering=1 << 16)
        self.blackbox.write(self.BLACKBOX_COLUMNS + "\n")
        print(f"Flight recorder: {path} ({1000 // (BLACKBOX_EVERY * self.dt_ms)} rows/s; the newest "
              f"{BLACKBOX_KEEP} flights are kept)")

    def record(self, t, state, lap, gate_idx, p_true, v_true, rot_true, p_est, v_est, rot_est, speed):
        rpm = [w * 60 / (2 * math.pi) for w in self.motors.omega]
        thrust = sum(CT * w * w for w in self.motors.omega)
        sure = self.ekf.position_sigma() * 100 if self.ekf is not None else 0.0
        row = ([f"{t:.3f}", state, str(min(lap + 1, LAPS)), self.gates[gate_idx].label]
               + [f"{x:.3f}" for x in list(p_true) + list(p_est)]
               + [f"{norm(sub(p_est, p_true)) * 100:.1f}", f"{sure:.1f}"]
               + [f"{x:.2f}" for x in list(v_true) + list(v_est)] + [f"{speed * MPH:.1f}"]
               + [f"{x:.2f}" for x in euler_deg(rot_true) + euler_deg(rot_est)]
               + [f"{x:.0f}" for x in rpm] + [f"{thrust:.1f}", f"{thrust / (MASS * GRAVITY):.2f}"]
               + [f"{self.battery.percent:.2f}", f"{self.battery.volts:.2f}", f"{self.battery.amps:.1f}",
                  str(self.vision_now[0]), str(int(self.vision_now[1]))])
        if self.target and state in ("LAUNCH", "RACE"):
            (tx, ty, tz), planned = self.target
            row += [f"{tx:.3f}", f"{ty:.3f}", f"{tz:.3f}", f"{planned * MPH:.1f}"]
        else:
            row += ["", "", "", ""]
        nxt = self.live_center(self.gates[gate_idx])
        row += [f"{x:.3f}" for x in nxt] if nxt else ["", "", ""]
        self.blackbox.write(",".join(row) + "\n")

    @staticmethod
    def flight_state(phase, t, race_start):
        """Console name for the flight phase, like the lab controllers' states."""
        if phase == "RACE" and race_start is not None and t - race_start < 1.0:
            return "LAUNCH"
        return {"LAND": "LANDING", "DISARMED": "LANDED"}.get(phase, phase)

    def finish(self, reason):
        """End of the run: motors off, pause the simulation so it doesn't keep
        going, and let the controller exit (like the lab controllers' break)."""
        self.motors.stop()
        if self.blackbox:
            print(f"Flight recorder saved: {self.blackbox.name}")
            self.blackbox.close()
            self.blackbox = None
        print(f"{reason}. Simulation paused - press Reset then Play to race again.")
        sys.stdout.flush()
        self.robot.step(self.dt_ms)
        self.robot.simulationSetMode(Supervisor.SIMULATION_MODE_PAUSE)

    def quit_after_flush(self, code):
        """Headless tests: let the console drain before Webots exits."""
        sys.stdout.flush()
        for _ in range(150):
            self.robot.step(self.dt_ms)
        self.robot.simulationQuit(code)

    def summary(self, lap_times, lap_valid, top_speed, hits, race_start, first_gate_time, finish_time, t):
        s = self.stats
        line = "=" * 92
        print(line)
        print("RACE REPORT  -  AI Grand Prix Practice, autonomous 7in quad")
        print(line)

        # --- Result ---
        valid = [lt for lt, ok in zip(lap_times, lap_valid) if ok]
        print(f"Laps flown: {len(lap_times)}   valid: {len(valid)}   gate contacts: {hits}")
        if first_gate_time is not None and finish_time is not None and finish_time > first_gate_time:
            # MultiGP and A2RL both start the clock at the first gate.
            print(f"Race time (first gate to finish): {finish_time - first_gate_time:.2f} s")
        if race_start is not None:
            print(f"Total flight time (GO to touchdown): {t - race_start:.2f} s")
        if valid:
            best = min(valid)
            best_lap = lap_times.index(best) + 1
            print(f"Best lap: {best:.2f} s (lap {best_lap})", end="")
            if lap_times:
                gain = lap_times[0] - best
                print(f"   improvement over the sighting lap: {gain:.2f} s ({100 * gain / lap_times[0]:.1f}%)")
            else:
                print()

        # --- Lap by lap ---
        if s.laps:
            print("\nLAP BY LAP")
            print(" lap  mode      time    change  planned  avg mph  top mph  max g  worst miss  closest edge"
                  "  limits: top / corner / brake   energy")
            prev = None
            for d in s.laps:
                change = f"{d['time'] - prev:+6.2f}" if prev is not None else "      "
                lim = d["limits"]
                energy = f"{d['energy'] / 3600:5.2f} Wh" if d["energy"] else "    -   "
                print(f" {d['lap']:3d}  {d['mode']:8} {d['time']:6.2f}  {change}  {d['planned']:6.2f}"
                      f"   {d['avg'] * MPH:6.1f}   {d['top'] * MPH:6.1f}   {d['g']:4.1f}"
                      f"     {d['worst']:5.2f} m      {d['closest']:5.2f} m"
                      f"      {lim['v_max'] * MPH:4.0f} mph / {lim['turn'] / GRAVITY:3.1f} g / {lim['brake'] / GRAVITY:3.1f} g"
                      f"  {energy}{'' if d['valid'] else '  INVALID'}")
                prev = d["time"]

            # --- Splits of the best lap ---
            best_d = min((d for d in s.laps if d["valid"]), key=lambda d: d["time"], default=None)
            if best_d and len(best_d["splits"]) > 1:
                print(f"\nSPLITS, best lap (lap {best_d['lap']}): gate-to-gate times")
                parts = []
                for (a, ta), (b, tb) in zip(best_d["splits"], best_d["splits"][1:]):
                    parts.append(f"{a}->{b} {tb - ta:.2f}s")
                for i in range(0, len(parts), 6):
                    print("  " + "   ".join(parts[i:i + 6]))

        # --- Flight envelope ---
        print("\nFLIGHT ENVELOPE (racing only)")
        avg = s.distance / s.race_seconds if s.race_seconds else 0.0
        print(f"  Top speed {top_speed * MPH:.1f} mph ({top_speed:.1f} m/s)   average {avg * MPH:.1f} mph"
              f"   distance flown {s.distance:.0f} m")
        print(f"  Max g-load {s.max_g:.1f} g (thrust/weight; available {4 * CT * OMEGA_MAX ** 2 / (MASS * GRAVITY):.1f} g)"
              f"   max tilt {s.max_tilt:.0f} deg   max roll/pitch rate {s.max_rate:.1f} rad/s"
              f" (limit {MAX_RATE[0]} rad/s)")
        if s.est_error_count and self.ekf is not None:
            print(f"  STATE ESTIMATE (EKF: noisy, biased gyro + accelerometer, fused with camera gate sightings "
                  f"32 ms late; no GPS, no compass) position vs truth: avg {s.est_error_sum / s.est_error_count * 100:.1f} cm,"
                  f" worst {s.est_error_max * 100:.1f} cm")
            print(f"  Gate sightings fused {self.ekf.updates} (facing also used in {self.ekf.facing_updates}), "
                  f"barometer readings fused {self.ekf.baro_updates}, rejected as outliers {self.ekf.rejected}; "
                  f"longest stretch on the IMU alone {s.blind_max:.2f} s; relocalized {s.relocalizations} times")
            if s.att_samples:
                print(f"  Attitude (gyro integrated, corrected by gates; no compass) vs truth: tilt error avg "
                      f"{s.tilt_err_sum / s.att_samples:.2f} deg, worst {s.tilt_err_max:.2f} deg; heading error avg "
                      f"{s.yaw_err_sum / s.att_samples:.2f} deg, worst {s.yaw_err_max:.2f} deg")
            found = [g for g in self.gates if g.found]
            print(f"  TRACK MAP (built from nothing by its own camera): found {len(found)}/{len(self.gates)} openings")
            if found:
                first = [norm(sub(g.found_center, g.true_center)) for g in found]
                learned = [norm(sub(self.live_center(g), g.true_center)) for g in found]
                print(f"    gates off by {sum(first) / len(first) * 100:.0f} cm on average when first spotted "
                      f"(worst {max(first) * 100:.0f} cm) -> {sum(learned) / len(learned) * 100:.0f} cm now "
                      f"(worst {max(learned) * 100:.0f} cm)")
            if s.map_error_by_lap:
                print("    map error after each lap (cm): " + "  ".join(
                    f"L{lap}:{avg * 100:.0f}" for lap, avg, _worst in s.map_error_by_lap))
            print("    WAYPOINTS it discovered (gate openings, m): first spotted  ->  where it learned they are"
                  "    learned vs real gate")
            for g in found:
                first, learned = g.found_center, self.live_center(g)
                print(f"      {g.label:10} {first[0]:8.2f} {first[1]:8.2f} {first[2]:6.2f}  ->  "
                      f"{learned[0]:8.2f} {learned[1]:8.2f} {learned[2]:6.2f}      "
                      f"{norm(sub(learned, g.true_center)) * 100:5.1f} cm off")
            print(f"  Sensor biases learned: accelerometer {np.round(self.ekf.b_a, 3).tolist()} m/s^2 "
                  f"(true {[round(b, 3) for b in self.accel_bias]}), gyro {np.round(np.degrees(self.ekf.b_g), 2).tolist()} deg/s "
                  f"(true {[round(math.degrees(b), 2) for b in self.gyro_bias]})")
        elif s.est_error_count:
            print(f"  State estimate (simulated: truth + drift, 22 ms late, predicted forward) vs truth: "
                  f"avg {s.est_error_sum / s.est_error_count * 100:.1f} cm, worst {s.est_error_max * 100:.1f} cm")
        for number, times in sorted(s.ladder_times.items()):
            split_s = any(g.split_s and g.number == number for g in self.gates)
            how = "Split-S (top -> half loop down -> back through the bottom)" if split_s \
                else "helix (top -> around the side -> bottom)"
            print(f"  Gate {number} {how}: "
                  f"avg {sum(times) / len(times):.2f} s, best {min(times):.2f} s over {len(times)} laps")

        # --- Gates ---
        if s.gates:
            print("\nGATES (all laps)")
            print("  gate        clean   avg mph   avg miss side / up   worst edge clearance")
            for label in s.gate_order:
                passes = s.gates[label]
                clean = sum(1 for p in passes if p["clean"])
                print(f"  {label:10}  {clean:2d}/{len(passes):<2d}   {sum(p['speed'] for p in passes) / len(passes) * MPH:6.1f}"
                      f"     {sum(abs(p['side']) for p in passes) / len(passes):4.2f} / {sum(abs(p['up']) for p in passes) / len(passes):4.2f} m"
                      f"        {min(p['clearance'] for p in passes):5.2f} m")

        # --- Learning ---
        print("\nLEARNING")
        for k, name, unit_scale, unit_name in (("v_max", "top speed", MPH, "mph"), ("turn", "cornering", 1 / GRAVITY, "g"),
                                               ("brake", "braking", 1 / GRAVITY, "g"), ("crest", "dive", 1 / GRAVITY, "g")):
            print(f"  {name:10} {self.race_limits[k] * unit_scale:5.1f} -> {self.limits[k] * unit_scale:5.1f} {unit_name}"
                  f"   (cap {LIMIT_CAPS[k] * unit_scale:.1f})")
        aims = sorted(self.gates, key=lambda g: -math.hypot(*g.aim))[:3]
        print("  largest learned aim corrections: " + ", ".join(
            f"gate {g.label} {g.aim[0]:+.2f} m side / {g.aim[1]:+.2f} m up" for g in aims))
        slowed = [g for g in self.gates if g.speed_scale < 0.999]
        print("  gates it learned to approach slower: " + (", ".join(f"{g.label} x{g.speed_scale:.2f}" for g in slowed) or "none"))
        if self.best_setup:
            print(f"  best clean setup: {self.best_setup['time']:.2f} s lap")
        print("  skill memory (carries over to the next run): " + self.save_skills(lap_times, lap_valid))

        # --- Vision ---
        if s.vision_frames:
            print(f"\nVISION (FPV gate detection: {CAMERA_WIDTH}x{CAMERA_HEIGHT}, {math.degrees(CAMERA_UPTILT):.0f} deg uptilt, "
                  f"edges -> 4 corners -> PnP range; scored against truth)")
            ms = sorted(s.vision_ms)
            print(f"  Frames processed {s.vision_frames}, with a gate in view {s.vision_frames_hit} "
                  f"({100 * s.vision_frames_hit / s.vision_frames:.0f}%)   detections {len(s.vision_hits)}, "
                  f"false {s.vision_false}   detector time median {ms[len(ms) // 2]:.1f} ms"
                  f"   frames dropped on errors {s.vision_errors}")
            if s.next_gate_in_view:
                print(f"  Next-gate prediction (map + state estimate): next gate in the picture in {s.next_gate_in_view} "
                      f"frames, camera locked on it where predicted in {s.next_gate_locked} "
                      f"({100 * s.next_gate_locked / s.next_gate_in_view:.0f}%)")
            for lo, hi in ((0, 5), (5, 10), (10, 20), (20, 40)):
                errs = sorted(e for _g, d, e in s.vision_hits if lo <= d < hi)
                if errs:
                    print(f"  range {lo:2d}-{hi:2d} m: {len(errs):5d} detections, position error median "
                          f"{errs[len(errs) // 2] * 100:5.1f} cm, 90% within {errs[int(0.9 * (len(errs) - 1))] * 100:5.1f} cm")
            per_gate = {}
            for g, d, e in s.vision_hits:
                per_gate.setdefault(g, []).append(d)
            seen = "  ".join(f"{g}:{len(per_gate[g])}" for g in s.gate_order if g in per_gate)
            print(f"  Detections per gate: {seen}")
            never = [g for g in s.gate_order if g not in per_gate]
            if never:
                print(f"  Never detected (camera pointed elsewhere on approach): {', '.join(never)}")

        # --- Battery ---
        used = 100.0 - self.battery.percent
        print(f"\nBATTERY (6S {CAPACITY_AH * 1000:.0f} mAh)")
        print(f"  used {used:.1f}% = {(PACK_ENERGY - self.battery.energy) / 3600:.1f} Wh = {s.mah:.0f} mAh"
              f"   left {self.battery.percent:.1f}% at {self.battery.volts:.1f} V")
        if s.race_seconds:
            print(f"  average race current {s.race_amp_seconds / s.race_seconds:.0f} A   peak {s.peak_amps:.0f} A"
                  f"   lowest voltage {s.min_volts:.1f} V")
        per_lap = [d["energy"] for d in s.laps if d["energy"]]
        if per_lap:
            avg_lap = sum(per_lap) / len(per_lap)
            spare = max(self.battery.energy - PACK_ENERGY * LOW_BATTERY / 100.0, 0.0)
            print(f"  about {avg_lap / PACK_ENERGY * 100:.1f}% per lap -> roughly {spare / avg_lap:.0f} more laps"
                  f" before the {LOW_BATTERY:.0f}% land-now reserve")

        # --- Where to improve ---
        if s.gates:
            print("\nWHERE TO IMPROVE (from this run's data)")
            tight = min(s.gate_order, key=lambda lb: min(p["clearance"] for p in s.gates[lb]))
            loose = max(s.gate_order, key=lambda lb: sum(math.hypot(p["side"], p["up"]) for p in s.gates[lb]) / len(s.gates[lb]))
            slow = min(s.gate_order, key=lambda lb: sum(p["speed"] for p in s.gates[lb]) / len(s.gates[lb]))
            print(f"  Closest call: gate {tight} (min clearance "
                  f"{min(p['clearance'] for p in s.gates[tight]):.2f} m) - first place to look if a lap gets clipped.")
            print(f"  Least precise: gate {loose} - largest average miss; tracking there limits the safety margin"
                  f" for every gate.")
            print(f"  Slowest: gate {slow} ({sum(p['speed'] for p in s.gates[slow]) / len(s.gates[slow]) * MPH:.0f} mph avg)"
                  f" - most lap time to gain from a better line or a wider turn into it.")
            if s.laps:
                worst_now = s.laps[-1]["worst"]
                print(f"  Line error on the last lap {worst_now:.2f} m vs drone radius {DRONE_RADIUS} m: the margin"
                      f" keeps {min(g.margin for g in self.gates):.2f} m from frames; better tracking = tighter apexes.")
        print(line)


if __name__ == "__main__":
    if os.environ.get("RACE_PROFILE"):
        import cProfile
        import pstats
        import time
        PROFILER = cProfile.Profile()
        PROFILER.runcall(RaceController().run)
    else:
        RaceController().run()
