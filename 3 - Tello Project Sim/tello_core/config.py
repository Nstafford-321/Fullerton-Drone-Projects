"""Every tunable number for every app lives here.

Units: distances in cm, speeds in cm/s, angles in degrees, time in seconds.
RC values are the Tello SDK stick range, -100..100.
"""

# ---------------------------------------------------------------- video
FRAME_W, FRAME_H = 960, 720          # Tello native resolution; all pixel math uses this
HFOV_DEG = 70.0                      # Tello: 82.6 deg diagonal, 4:3  -> ~70 x 56 deg
VFOV_DEG = 55.6
VIDEO_STALL_S = 1.0                  # no new frame for this long -> autonomy pauses (hover)
VIDEO_LATENCY_S = 0.15               # camera -> laptop delay; follow predicts the person's position across it

# ---------------------------------------------------------------- detection
# First file/folder that exists is used. *_openvino_model folders are ~1.5x faster on this
# CPU than the .pt files (run `python setup_models.py` once to download + export them).
YOLO_MODEL_CANDIDATES = ["yolo26n_openvino_model", "yolo11n_openvino_model", "yolo26n.pt", "yolo11n.pt", "yolov8n.pt"]
# Benchmarked on a Ryzen 7 7730U @480px: yolo11n-pose OpenVINO 30 ms, yolo26n-pose OpenVINO 40 ms,
# yolov8n-pose PyTorch 41 ms. 11n had the best confidence on small/far people.
YOLO_POSE_CANDIDATES = ["yolo11n-pose_openvino_model", "yolo26n-pose_openvino_model", "yolo11n-pose.pt",
                        "yolo26n-pose.pt", "yolov8n-pose.pt"]
YOLO_MODEL = "yolov8n.pt"            # fallbacks if none of the candidates exist
YOLO_POSE_MODEL = "yolov8n-pose.pt"
YOLO_IMGSZ = 480                     # CPU-friendly; 640 is sharper but ~2x slower
YOLO_CONF = 0.40
HAND_MODEL = "hand_landmarker.task"
DET_HOLD_FRAMES = 2.5                # keep using the last box for this many detector periods...
DET_HOLD_MIN_S = 0.30                # ...but at least this long (slow laptops detect at 4-8 fps)

# ---------------------------------------------------------------- people counting
COUNT_MIN_CONF = 0.45                # weaker person boxes are not counted
COUNT_CONFIRM_FRAMES = 5             # a new track must persist this many detection frames to count
COUNT_REID_DIST = 0.38               # clothing match below this = same person coming back (0 same .. 1 different)
COUNT_HEIGHT_TOL_CM = 22             # ...unless their measured heights differ by more than this

# Real-world sizes used to turn a box height into a distance estimate (cm).
# (height, width). Anything not listed uses DEFAULT_OBJECT_SIZE.
OBJECT_SIZES_CM = {
    "person": (170, 45),
    "bottle": (23, 7),
    "cup": (10, 8),
    "wine glass": (20, 8),
    "sports ball": (22, 22),
    "teddy bear": (30, 22),
    "chair": (90, 45),
    "potted plant": (40, 30),
    "laptop": (24, 33),
    "tv": (55, 95),
    "book": (23, 16),
    "cell phone": (15, 7),
    "backpack": (45, 30),
    "suitcase": (60, 40),
    "vase": (25, 12),
    "clock": (25, 25),
    "umbrella": (90, 90),
    "keyboard": (4, 45),
    "mouse": (4, 6),
    "remote": (18, 5),
    "apple": (8, 8),
    "orange": (8, 8),
    "banana": (6, 18),
    "gate": (60, 60),
}
DEFAULT_OBJECT_SIZE = (30, 30)

# LOCK-ON object detector (ground station OBJECTS buttons). fast = YOLO26n, accurate = YOLO26s (~1.3x the time,
# better on small / far objects), any = YOLOE prompt-free (4585 object names; only OPEN_VOCAB_TARGETS + people are
# kept, so it doesn't chase posters and furniture). People / follow always use the fast pose model.
OBJECT_DETECTOR = "fast"
OBJECT_MODELS = {
    "fast": ["yolo26n_openvino_model", "yolo11n_openvino_model", "yolo26n.pt", "yolo11n.pt"],
    "accurate": ["yolo26s_openvino_model", "yolo26s.pt"],
    "any": ["yoloe-11s-seg-pf.pt"],
}
OPEN_VOCAB_TARGETS = ["balloon", "ball", "beach ball", "soccer ball", "traffic cone", "cone", "box", "cardboard box",
                      "bottle", "cup", "backpack", "drone", "hoop", "ring", "flag", "bucket", "toy", "teddy bear",
                      "pillow", "target", "frisbee", "basketball", "volleyball"]
PERSON_TORSO_CM = 52.0               # shoulder line -> hip line, adult average (pose keypoints)
# The Tello camera is fixed to the body, so pitching to accelerate tilts the picture ~fy*tan(pitch)
# px. +1 means nose-DOWN is reported as NEGATIVE pitch (check: tilt the drone nose-down by hand,
# the OSD 'P' value should go negative). Flip to -1 if your firmware reports it the other way.
PITCH_SIGN = 1.0

# ---------------------------------------------------------------- gestures
GESTURE_HOLD_S = 0.5                 # a gesture must be held this long to count
GESTURE_HOLD_LONG_S = 1.2            # ...and this long for LAND / LOCK (dangerous / committing)
GESTURE_CONFIDENCE = 0.75            # fraction of frames in the hold window that must agree
GESTURE_COOLDOWN_S = 0.8             # after firing, ignore new gestures this long
GESTURE_TAKEOFF_ENABLED = True       # hold the TAKEOFF gesture (default OK sign) while LANDED -> takeoff
GESTURE_TAKEOFF = "OK"               # must be held GESTURE_HOLD_LONG_S; battery / temperature checks still apply
# 10-08: fewer, clearer gestures - everything else is on the buttons / keys / PS4 controller.
# "essential" = PALM stop, THUMB UP lock/start, THUMB DOWN land, FIST pause, BOTH HANDS follow me, OK takeoff
# (+ both ARMS UP = stop, from body pose). "all" = the full old set (POINT, PEACE, THREE, FOUR, ROCK too).
GESTURE_SET = "essential"
GESTURES_ESSENTIAL = ("OPEN_PALM", "THUMBS_UP", "THUMBS_DOWN", "FIST", "TEN", "OK", "ARMS_UP")
GESTURES_ON = False                  # 10-08: MASTER switch for ALL hand / body gestures (drone camera too). OFF = the
                                     # camera never reads hands, nothing can interrupt a flight. G / station button.
STATION_GESTURES_ON = False          # laptop-camera gestures at start-up (needs GESTURES_ON) - the laptop is the GCS
RTH_FINAL_CM = 120                   # return home: stop turning inside this, slide onto the take-off point
RTH_LAND_RADIUS_CM = 50              # ...and land inside this (or when it stops getting closer for 3 s)
RTH_SPEED_CMS = 100                  # return-home cruise (eases down over the last ~3 m)
RTH_CONFIRM_LAND = True              # at home: hover and ask LAND HERE? (L / LAND / prompt) instead of landing
RTH_MIN_SPEED_CMS = 20              # never command slower than this - the real Tello ignores tiny sticks
GESTURE_USE_RECOGNIZER = True        # MediaPipe pre-trained gesture model (sharper FIST/PALM/POINT/THUMBS/PEACE)
GESTURE_RECOGNIZER_MODEL = "gesture_recognizer.task"
GESTURE_MP_MIN_SCORE = 0.55
GESTURE_USER_MODEL = "models/gestures_user.npz"    # your own hands: python gesture_trainer.py --record
GESTURE_USER_MIN_CONF = 0.7
WEBCAM_INDEX = 0

# ---------------------------------------------------------------- safety
MIN_TAKEOFF_BATTERY = 25
LOW_BATTERY_WARN = 25
CRITICAL_BATTERY_LAND = 12
FLIP_MIN_BATTERY = 50                # Tello refuses flips below ~50%
TELLO_LIB_VERBOSE = False            # True = djitellopy logs every command incl. each 'rc' packet (debugging only)
TAKEOFF_CAL = True                   # right after take-off: hold still TAKEOFF_CAL_S - home heading = mean of the yaw
TAKEOFF_CAL_S = 1.5                  # readings, velocity bias + floor offset measured, home locked (sticks skip it;
TAKEOFF_CAL_MAX_BIAS = 1.5
TAKEOFF_CAL_SIM = False              # ...in the simulator too? (A/B: on 24/30 vs off 28/30 - sim sensors have no noise
                                     # to average, and re-zeroing home moved the gates seen during the climb)          # the race starts after it). Bias above this (dm/s) = drifting, not a bias
TOUCHDOWN_DETECT = True            # real Tello: down on the floor without a LAND (ToF <= TOUCHDOWN_TOF_CM, baro h
TOUCHDOWN_TOF_CM = 15                # <= take-off) for TOUCHDOWN_S with no command running -> flight ended, autonomy
TOUCHDOWN_S = 1.5                    # stopped, shown on screen
TAKEOFF_VERIFY_S = 4.0               # take-off 'ok' but height / ToF never rose in this long -> it didn't take off
TOUCHDOWN_TUMBLE_DEG = 75            # ...or roll / pitch beyond this that long (upside down / on its side) = crashed
FLIP_MIN_HEIGHT_CM = 80             # a flip drops ~30-50 cm: need room underneath

# ---------------------------------------------------------------- depth + obstacle avoidance (tello_core/depth.py)
# One camera only (no stereo on a Tello): Depth Anything V2 network on real video, simulator ground truth in sim.
DEPTH_SOURCE = "auto"                # "auto" (sim truth in the simulator, network on the real drone), "net", "sim"
DEPTH_HZ = 6.0                       # depth updates per second (network ~150 ms on this laptop)
OBSTACLE_AVOID = "avoid"             # "off" | "warn" (show only) | "brake" (stop before it) | "avoid" (brake + steer round)
OBST_MODES = ("MANUAL", "FOLLOW-ME", "LOCK-ON", "SHOW", "GOTO")   # protected (race / ICONIP gates are close on purpose)
OBST_MANUAL_STEER = False            # MANUAL: brake only (you steer); True = also slide round it
OBST_CORRIDOR_CM = 60                # flight corridor width: Tello 18 cm + guards + margin
OBST_SIDE_CM = 90                    # width of the left / right escape corridors
OBST_FLOOR_CM = 25                   # points lower than this are floor
OBST_BAND_CM = 45                    # only obstacles within +- this of the drone's height count
OBST_MIN_PIXELS = 6
OBST_VIS_MAX_CM = 600
AVOID_STOP_CM = 80                   # stop (and back off a little) closer than this
AVOID_SLOW_CM = 230                  # start slowing down here
AVOID_STEER_RC = 40                  # max sideways stick while steering round an obstacle
MAP_ON = True                        # camera-only "pseudo-LiDAR" occupancy map (tello_core/mapping.py)
MAP_RES_CM = 10                      # map cell size
MAP_SIZE_CM = 3000                   # 30 x 30 m around the take-off point
MAP_MAX_RANGE_CM = 500               # scan rays are trusted this far
MAP_SCAN_MATCH = False               # EXPERIMENTAL: match each scan to the map and correct odometry drift (SLAM
                                     # idea). Sim 6 runs: home error 180 -> 167 cm but 1 contact -> off until tuned
MAP_MATCH_RANGE_CM = 30              # search +- this around the odometry position
MAP_MATCH_STEP_CM = 5
MAP_MATCH_GAIN = 0.5                 # apply this fraction of a match per scan (smooth)
MAP_MATCH_MIN_CELLS = 40             # need this many mapped obstacle cells before matching
MAP_INFLATE_CM = 35                 # RTH path planning keeps this far from mapped obstacles
OBST_MEMORY_S = 5.0                 # remembered obstacles fade after this (odometry drifts)
OBST_BESIDE_CM = 45                  # a remembered obstacle within this fore / aft of us counts as "beside"
AVOID_STALE_S = 0.8                 # depth older than this -> forward speed capped (sensing lost)

# ---------------------------------------------------------------- choreography shows (tello_core/choreo.py)
SHOW_SPEED_CMS = 50                  # gentle: several drones flying the same pattern side by side
SHOW_SCALE = 1.0                     # multiplies every pattern (0.7 = smaller room)
SHOW_FIG8_R_CM = 100                 # figure 8: 2 m long, 1 m wide
SHOW_SQUARE_CM = 150                 # square side
SHOW_STAR_R_CM = 120                 # five-point star radius
SHOW_ORBIT_R_CM = 100                # orbit / helix radius
SHOW_LOOKAHEAD_CM = 40               # pure pursuit: chase a point this far ahead on the path (smooth curves)
SHOW_SPIN_RC = 50                    # 360 spin rate (stick %)
SHOW_WP_CM = 22                      # waypoint reached within this
SHOW_FLIP_S = 2.5                    # wait this long after a flip command
SHOW_STEP_TIMEOUT_S = 25             # a stuck step is skipped
MAX_ALTITUDE_CM = 300
MIN_ALTITUDE_CM = 30                 # autonomy never commands lower than this
GEOFENCE_RADIUS_CM = 1500            # distance from takeoff point (dead reckoning)
MAX_FLIGHT_TIME_S = 600
# Tello board temperature (the SDK's temph). Real 10-24 flights: 78-85 C at connect, 85-94 C flying = NORMAL for
# this sensor (the old 80 / 90 limits warned all the time and refused a take-off at 93 C); the Tello also protects
# itself. Shown to the pilot in F (TEMP_UNIT).
TEMP_WARN_C = 92
TEMP_LAND_C = 96
TEMP_UNIT = "F"                      # "F" or "C" - display only, all limits stay in C
LINK_LOST_S = 1.5                    # no state packet for this long -> LINK LOST
DIGEST_AFTER_LANDING = True         # after every landing: learn -> keep (capped) -> trim -> WHAT I LEARNED card
KEEP_DAYS = 10                       # raw flight logs / scan photos without a model / app logs older than this go
FLIGHTS_MAX = 80                     # newest flight sessions kept at most
CLOUDS_MAX = 10                      # newest per-flight 3D clouds (venue maps + room models are always kept)
GATE_PICS_MAX = 2000                 # the gate retraining set: newest pictures kept
LESSONS_MAX = 2000                   # lessons.jsonl lines kept (newest)
LEARNED_CARD_S = 20                  # the WHAT I LEARNED card stays this long after landing
RELINK = True                       # on the ground: keep knocking until the Tello is back (battery swap, no restart)
RELINK_AFTER_S = 3.0                 # quiet this long on the ground -> "RECONNECTING"
RELINK_KNOCK_S = 1.0                 # 'command' this often while waiting
RELINK_WIFI_S = 6.0                  # check / rejoin the TELLO Wi-Fi this often while waiting
RC_STALE_S = 0.5                     # rc setpoint older than this -> sender transmits zeros
EXIT_HARD_S = 25.0                   # closing the window: anything still running after this long is ended (never
                                     # an unseen app holding the drone's port)
REAL_RC_LAG_S = 0.3                  # real Tello: extra stick lag beyond the simulator's own response - the racer
                                     # leads by it (learning.py on 4 real logs, 10-14..10-22: stick->tilt 0.49-0.50 s
                                     # vs simulator 0.15-0.23 s; logs/learned.json overrides it once it has data)
                                     # (simulator with that lag emulated: 10/12 with the lead vs 0-2/6 without)
LAG_LEARN = True                     # learn the stick lag every flight (tello_core/learning.py -> logs/learned.json)
LAG_LEARN_STEP_RC = 25               # a stick step this big in one tick starts a measurement...
LAG_LEARN_DEG = 3                    # ...answered when the matching tilt has moved this much
LAG_LEARN_MIN_S = 0.03
LAG_LEARN_MAX_S = 1.5
LAG_LEARN_MIN_N = 5                  # samples needed before an estimate counts
LAG_LEARN_KEEP = 400
LAG_LEARN_MEMORY_N = 60              # older flights' weight cap when blending
LAG_LEARN_ONSET_S = 0.20             # the simulator's own stick->tilt time measured the same way (live sim logs 0.15-0.23)
LAG_LEARN_LEAD_MAX_S = 0.8
SIZE_LEARN = True                    # learn the gates' real size from motion (learning.GateSizeEstimator)
SIZE_LEARN_RUN_CM = 60               # a straight run this long toward one gate = one sample
SIZE_LEARN_MAX_BRG = 15              # ...flown with the gate within this many deg of the nose
SIZE_LEARN_MIN_N = 3                 # samples for a flight's estimate
SIZE_LEARN_LIVE = False              # adopt a CLEARLY different gate size during the flight... OFF: sim, told 40 cm
                                     # for 55 cm gates, it measured 56-59 right, but switching mid-race scrambled
                                     # the gates it had mapped with the old size (unknown random 8 contacts vs 1) -
                                     # one practice flight sets it for the next start instead (apply_gate_size)
SIZE_LIVE_DIFF = 0.15                # ...when it is more than this off the assumed size...
SIZE_LIVE_MIN_N = 4                  # ...and this many straight runs agree...
SIZE_LIVE_SPREAD = 0.15              # ...with their middle half within this share of the size
SIZE_ONE_FLIGHT_N = 6                # next start: ONE flight with this many consistent runs is enough (practice run)
REAL_COMMIT_EXTRA_S = 0.0           # real Tello: extra commit time (learned from commits timing out short)
REAL_STALL_GRACE_S = 0.6           # real Tello: extra time before a commit can be called "stalled"
SIM_RC_LAG_S = 0.0                   # simulator: emulate that stick lag (A/B: LAB_SET="SIM_RC_LAG_S=0.6")
GATE_FUSED_HEIGHT = True             # racer flies on the station's fused height (ToF + baro), not the Tello's raw 'h'
GATE_HINT_BY_MOVE = True             # remembered-spot watchdog: progress = the drone moving (False: hint distance)
GATE_ENTRY_LOCK = False              # flying to a seen gate's entry point: keep going there until reached - OFF: cost
                                     # phys loop 6/6 -> 4/6 (150 s vs 96 s), phys random + unknown loop 1 each; the
                                     # move-based hint watchdog already unsticks split-s seed 6
GATE_HINT_MOVE_CM = 40              # flying to a remembered spot: moving less than this in GATE_HINT_STALL_S = stuck
GATE_MAP_DETOUR = True              # legs flown from memory go ROUND other mapped gates' frames in the way
GATE_DETOUR_BACK_CM = 60             # ...the waypoint this far back on our side of the frame's plane
GATE_DETOUR_MARGIN_CM = 45          # ...this far clear of the frame's edge
GATE_LAG_LEAD = True               # racer steers on the gate as it will look when its sticks act (lag lead)
REAL_STALL_CMS = 12                  # real Tello "stalled in the gate" below this (its velocity comes in 10 cm/s steps)
PRACTICE_GATES = 0                   # real gates: >0 = practice run of this many gates (--practice N), then a verdict
PRACTICE_BUTTON_GATES = 2            # ...the hub's PRACTICE button (real drone): this many gates
REAL_COMMIT_MIN_RC = 0              # real Tello: forward stick through a committed gate never below this (punch)...
REAL_PUNCH_MAX_Q = 0.5               # ...only when lined up within this x the tolerance. OFF (0): lab at the real-
                                     # matched lag 0.3: punch always 45/54, punch when lined up 16/21, never 52/54
                                     # (19/21) - same lap times, but no time left to correct a drift = clipped gates
REAL_MIN_SPEED_LEVEL = 3            # real Tello: a clip / retry never slows the racer below this level
REAL_BLOCKED_CMD_RC = 40             # real Tello: the blocked-motion guard needs this much stick (slow approaches at
                                     # rc 20-30 move < 10 cm/s = telemetry 0 -> false "not moving" every 1.2 s)
RC_SEND_HZ = 20

# ---------------------------------------------------------------- RC <-> physical guesses
# Rough mapping used for feed-forward and for the simulator. Feedback loops
# correct for errors, so these don't need to be exact.
RC_MAX_SPEED_CMS = 120.0             # horizontal speed at rc=100 AS THE AUTONOMY / SIMULATOR ASSUME IT
# What a real Tello actually flies at rc 100 in SDK mode: ~2-2.1 m/s (Ryze caps the text SDK; the 8 m/s /
# 18 mph spec is the app's sport mode over DJI's binary protocol). Autonomous output is scaled by
# RC_MAX_SPEED_CMS / TELLO_RC_FULL_CMS so planned speeds are real speeds; manual sticks get the full 2 m/s.
TELLO_RC_FULL_CMS = 190.0            # MEASURED from 20 real flights (3,340 steady stretches): ~1.9 cm/s per stick %
TELLO_MAX_CMS = 140.0                # ...but it saturates at ~130-145 cm/s indoors (more stick barely adds speed)
REAL_RC_DEADBAND = 12                # sticks below ~12-15 % barely move the real Tello -> small autopilot commands are
                                     # lifted past this (dead-band compensation); the live simulator mimics it too
ODOM_CMD_TAU_S = 0.40                # velocity response lag used when odometry has to integrate commanded speed
ODOM_DRIFT_FRAC = 0.08               # position uncertainty grows ~8 % of distance flown (Tello velocity telemetry)
ODOM_DRIFT_FRAC_CMD = 0.15           # ...15 % when the telemetry is dead and commanded speed is integrated
ODOM_DRIFT_CMS2 = 4.0                # + this many cm^2 of variance per second of flight (hover drift)

# ---------------------------------------------------------------- state estimator (tello_core/estimator.py, PLAN_440)
EST_SHADOW = True                    # run the Kalman filter beside the odometry and log both
EST_FLY = False                      # Phase C: the racer FLIES on the estimate (position from the filter; mapped-gate
                                     # sightings correct it instead of the fixed 15 % odometry nudge) - only if the race
                                     # lab holds (tools/race_lab.py with LAB_SET="EST_FLY=True")
EST_Q_ACC = 40.0                     # motion-model error, cm/s per sqrt(s): gusts, battery sag, speed-gain error
EST_Q_POS = 2.0                      # extra position wander, cm per sqrt(s)
EST_DRIFT_FRAC = 0.06                # horizontal sigma grows this fraction of the distance flown (speed-scale error;
                                     # live sim drifts ~4 %, the real Tello 5-15 % - tune from real logs, Phase D)
EST_VEL_SIGMA = 12.0                 # Tello vgx / vgy (whole dm/s + noise), cm/s
EST_HEIGHT_SIGMA = 5.0               # ToF / fused height, cm
EST_GATE_SIGMA = 15.0                # a mapped gate's position from PnP, cm per axis (at least)...
EST_GATE_SIGMA_FRAC = 0.06           # ...or this fraction of the distance to it, whichever is bigger
EST_LOG_S = 2.0                      # shadow log line every this many seconds of flight

# ---------------------------------------------------------------- fiducial localization (tello_core/fiducials.py)
FIDUCIALS_ON = True                  # ArUco markers at KNOWN spots (fiducials.json) give absolute position fixes
FIDUCIAL_FILE = "fiducials.json"     # [{"id": 20, "x": 400, "y": 0, "z": 120, "yaw": 180, "size": 20}, ...]
FIDUCIAL_DICT = "DICT_4X4_50"        # same family as the ArUco gates; gate markers use ids 1-19, fiducials 20+
FIDUCIAL_MIN_ID = 20
FIDUCIAL_MAX_RANGE_CM = 450          # farther looks are too imprecise for a position fix
FIDUCIAL_HZ = 10.0
POS_DEPENDENT_MODES = ("COURSE",)    # steer on the absolute position (shows are relative patterns: drift only
                                     # shifts the whole dance, so they keep full speed; race / follow use vision)
POS_SIGMA_SLOW_CM = 60               # position uncertainty above this -> position-based autopilots slow down...
POS_SLOW_MIN = 0.4                   # ...to no less than 40 % speed
PAD_MAP = {}                         # Tello EDU mission pads at KNOWN spots, e.g. {1: (0, 0), 2: (300, 0)} (cm,
                                     # take-off frame) -> absolute fixes when the drone is right over one

# ---------------------------------------------------------------- known course (ICONIP 2026)
SIM_COURSE = None                    # simulator course library (tello_core/courselib): "aigp chicane", "aigp procedural"
                                     # or "oval" (overrides SIM_SCENE)
SIM_SCENE = "playground"           # --sim world: "playground", "race" (hanging gates) or "iconip"
RACE_DEMO_GATES = 8                  # race simulator / auto demo: gates in the hanging loop
SHOWCASE = None                      # --showcase: list of simulator courses raced one after another, hands-free
SHOWCASE_PAUSE_S = 8.0               # ...result card shown this long before the next course loads
RACE_COUNTDOWN_S = 3.0              # race director: 3-2-1-GO before take-off
RACE_MIN_BATTERY = 45                # (11-16: hot Tello + 36 % pack sank to the floor 17 s after GO)               # real drone: RACE GO refused below this battery % (NO GO + the reason)...
RACE_MAX_VIDEO_AGE_S = 2.0           # ...or with no camera picture this fresh (also too hot / no link)
RACE_CLOCK_FROM_GO = True            # AI-GP style: race time runs from GO (take-off + calibration included)
RACE_LEARN_SPEED = True              # each race starts where the course's last run says: clean -> +1 speed level
RACE_LEARN_MAX_LEVEL = 5            # ...up to this; crash / contact / DNF -> -1 (never below GATE_SPEED_LEVEL)
RACE_SETTLE_S = 1.0                 # ...airborne this long before the racer gets the drone
RACE_AUTO_LAND = True                # ...lands when the race is finished (then shows the result card)
RACE_VICTORY_SHOW = True             # ...a FINISHED race ends with SHOW 1 VICTORY (360, flip if >= 50 %, 360, land)
RACE_RESULT_SHOW_S = 25.0            # result card + leaderboard stays up this long (any tap dismisses it)
DEMO_AUTO_LAND = False              # --demo: the race lands by itself when it's finished
COURSE_SPEED_CMS = 50                # cruise along the spline (smooth + safe in a 6 x 4 m arena)
COURSE_LOOKAHEAD_CM = 60             # nose points this far ahead along the path
COURSE_XTRACK_GAIN = 0.9             # cm/s of correction per cm off the path
COURSE_MAX_OFF_CM = 90               # further than this off the path -> abort and hover
COURSE_SEARCH_START_CM = 300         # next ring still not seen this close -> stop and sweep height to find it
COURSE_SEARCH_MIN_Z = 50             # height sweep range (cm) - the camera is fixed, the drone must move
COURSE_SEARCH_MAX_Z = 250
COURSE_SURVEY_ALTS = (110, 175)      # before the run: full turn on the start pad at these heights to measure rings
COURSE_SURVEY_YAW = 40               # survey turn rate (stick %)
COURSE_ALIGN_MAX_DEG = 30            # heading error the survey may fix from ONE ring (2+ rings: any angle)
COURSE_ALIGN_LIMIT_DEG = 80           # never more than this: place the drone roughly facing gate 1 (rings 1 + 3 face each other)
COURSE_ALIGN_MIN_DEG = 10            # smaller errors are left to the in-flight ring looks (video lag while spinning)
COURSE_RING_STEER = False            # final approach: steer onto the seen ring centre (A/B: 3/8 vs 8/8 -> OFF)
COURSE_GATE_SPEED_CMS = 50           # through a ring at most this fast, whatever the speed mode
COURSE_GATE_ZONE_CM = 260            # ... ramping down from this far before the ring (full ring speed 1.5 m out)
COURSE_AIM_FIX = True                # end of survey: steady look at gate 1 fixes position drift on the pad
AR_GATE_OPENING_CM = 90              # virtual course (K): drawn gate opening cm (the racer is fed its own size)
AR_GATE_STYLE = "square"             # "square" = solid orange AI Grand Prix frames, "hoop" = rings (station button)
AR_GATE_COLOR = (0, 120, 255)        # BGR orange
CAM_TILT_DEG = -14.0                 # the REAL Tello's picture looks this far DOWN (11-17: level drone 1.85 m up, the
                                     # horizon at row ~188 of 720 in 2,700 frames = 14 deg) - used on the real drone only
CAM_TILT_ACTIVE_DEG = 0.0            # (set at start: CAM_TILT_DEG on the real Tello, 0 in the simulator - level camera)
# ---- PRECISE racing (11-17 rebuild after the 11-16 real session: 0 gates in 14 races with stick control) ----
TELLO_GO_Y_LEFT = True               # Tello SDK 'go x y z': +y is the drone's LEFT
SIM_GO_ERR_FRAC = 0.03               # simulator: a 'go' lands within ~3 % of the distance (the Tello's VPS)
SIM_TURN_DPS = 90.0                  # simulator: 'cw' / 'ccw' turn rate
RACE_PRECISE = True                  # race by SDK moves (precise.py: look, line up, commit through the centre)
PRECISE_COMMIT_SPEEDS = [50, 65, 80, 95]   # commit speed cm/s: lap 1, then one step up per CLEAN lap
PRECISE_APPROACH_SPEED = 50          # to the line-up point
PRECISE_ENTRY_CM = 110               # line-up point this far in front of the gate centre
PRECISE_PAST_CM = 60                 # commit ends this far past the gate plane
PRECISE_OBSTACLE_S = 600             # gates seen / flown stay obstacles for moves this long (the whole race)
PRECISE_CLEAR_CM = 45               # a move never passes closer than this to another known gate's centre (posts)
PRECISE_MAX_REFUSED = 3             # moves in a row not completed -> hover + say why (floor / light)
PRECISE_SETTLE_S = 0.8              # hover this long after every move before looking (video ~0.2 s late)
PRECISE_CMD_WAIT_S = 1.5             # a move that never showed as 'busy' counts as done after this
PRECISE_TURN_MIN_DEG = 4             # smaller turns are skipped
PRECISE_LINED_CM = 15                # virtual: already on the gate's line within this...
PRECISE_LINED_DEG = 12               # ...and facing along it within this -> straight through, no stop
PRECISE_FAR_CM = 900                 # gates seen up to this x size factor are approached in steps (commit from close)
PRECISE_SEE_CM = 450                # real gates further than this are not measured (PnP too coarse)
PRECISE_SAME_CM = 60                 # a sample this far from the last one is another gate
PRECISE_SAMPLES = 5                  # camera frames averaged (median) for one measurement
PRECISE_LOOK_S = 1.6                 # nothing steady in view this long -> turn and look again
PRECISE_SEARCH_STEP_DEG = 35         # search turn step
PRECISE_AXIS_STD_DEG = 10            # PnP's facing trusted when its samples agree within this
PRECISE_AXIS_MIN_DEG = 25            # ...and only used (square on along the axis) when seen this obliquely
PRECISE_NEAR_SLACK_CM = 50           # within entry + this: no line-up stop, commit from here
PRECISE_MAX_LINEUPS = 2              # line-up moves per gate before it commits anyway
PRECISE_ENTRY_REAL_CM = 160          # REAL gates: line up this far out (inside ~110 cm a floor gate leaves the picture)
PRECISE_PAST_REAL_CM = 45            # ...commit to this far past the gate plane
PRECISE_COMMIT_SPEEDS_REAL = [45, 55, 65, 75]   # ...commit speed cm/s, up a step per clean lap
PRECISE_HEIGHT_TOL_CM = 20           # not within this of the gate centre's height -> a line-up move first
PRECISE_COLOUR_CHECK = True          # real gates: only COLOURED frames (noodles) are gates (precise._is_gate_colour)
PRECISE_MIN_FRAME_SAT = 130          # ...frame band saturation (11-16: gates 139-181, screen / door / posters 33-117)
PRECISE_MAX_MOVE_CM = 250            # one SDK move never longer than this (a wrong 'gate' must not fly it into a wall;
                                     # keeps every reply inside the Tello's 15 s no-command auto-land)
PRECISE_MIN_Z_CM = 50                # flight height kept between this and MAX_ALTITUDE_CM - 40
PRECISE_FLOWN_CM = 90                # a gate flown in the last PRECISE_FLOWN_S, this close, is not flown again
PRECISE_FLOWN_S = 45
PRECISE_SEARCH_MAX_DEG = 720         # looked round twice, nothing: stop and hover (no endless spinning)
PRECISE_CRASH_TILT_DEG = 35         # tilt beyond this during a move = it hit something: stop, not a pass
# ---- what the drone SEES (seenlog.py, 11-13): object detection + tracking, a log of every object, learning from it
SEEN_ON = True                       # track + log objects while flying (MANUAL / RACE GATES)
OBJECT_DET_HZ = 6                    # object detector frames per second (the gate vision + depth come first)
SEEN_MIN_CONF = 0.45                 # detections below this are ignored
SEEN_MIN_FRAMES = 3                  # an object must be tracked this many frames to be logged
SEEN_MAX_DIST_CM = 800               # placed in the room only up to this far
SEEN_STATIC_FRAMES = 8               # seen this often + not moving -> an OBSTACLE in the avoidance memory...
SEEN_STATIC_SPREAD_CM = 40           # ...its position wandering less than this...
SEEN_STATIC_KEEP_S = 30              # ...kept this long after it was last seen
NOT_GATE_CLASSES = ["tv", "laptop", "book", "refrigerator", "microwave", "oven", "cell phone", "clock", "keyboard"]
NOT_GATE_OVERLAP = 0.6               # a gate outline this much ON one of those objects is not a gate
AR_GATE_DEPTH_CM = 12                # virtual gate frames drawn 3D, this thick (front face lit, back face darker)
AR_FLOOR_LINE = True                 # the racing line drawn on the floor through the gates (the virtual world)
HEIGHT_TOF_JUMP_CM = 25              # height fusion: ToF disagreeing with barometer height by more = object below
AR_PASS_MARGIN_CM = 25              # a pass also counts this far outside the opening (odometry / height error)
AR_LATENCY_LIVE = True               # MEASURE the video latency in flight (picture pan vs telemetry yaw, latency.py)
LAT_MIN_TURN_DPS = 12                # ...only while it turns at least this much (std of the yaw rate)
LAT_MIN_CORR = 0.75                  # (11-13: 0.6 accepted a wrong 30 ms)
LAT_MIN_S = 0.10                     # ...and only a plausible delay (published Tello: 0.10-0.22 s, more if decoding lags)
LAT_MAX_S = 0.60                  # ...and the picture's pan and the telemetry agree at least this well
AR_HEIGHT_SMOOTH_S = 0.4            # virtual gates drawn with the camera height smoothed this much (no bobbing)
AR_FIX_BLEND_S = 0.35              # a position fix (pad) moves the drawn gates smoothly over this, not in one jump
AR_FIX_JUMP_CM = 4.0                # ...a step bigger than this in one tick (not from the velocity) counts as a fix
AR_USE_ROLL = True                  # virtual gates follow the camera's roll (banking turns the picture)
AR_ROLL_SIGN = 1                     # telemetry roll + = right side down (the stick-lag learner confirms it: lr+ -> roll+)
YAW_SIGN_VIDEO = 1                  # picture pan direction vs heading (checked in the simulator)
AR_EXTRA_LAG_S = 0.05               # virtual gates are drawn for the pose (video latency + this) ago -> they stick
                                     # to the picture instead of swimming when you turn / accelerate
AR_LAPS = 3                          # virtual course: laps to finish (fireworks!), 0 = endless
AR_FENCE_MARGIN_CM = 500             # virtual course: geofence = farthest gate + this (long random courses > 30 m)
AR_SEE_CM = 900                     # virtual gates are 'seen' by the racer up to this far
AR_GO_AROUND = True                  # virtual race: real obstacles always avoided by sliding / turning ROUND them
# ---- the ROOM the virtual race is flown in (11-04: gates were placed 'around you' with no idea of the walls -> some
# sat inside a wall and the racer kept trying to fly into it). Tape-measure the room once: the course is fitted
# INSIDE it. The take-off spot is the start line: AR_START_BACK_CM in front of the back wall, facing down the room.
AR_ROOM_CM = (500, 400)              # floor (length ahead, width) cm; None = old free placement around the drone
                                     # (11-17: 8 x 6 m default was bigger than the lab; the ROOM pick is now saved)
                                     # (11-13 user: a classroom, gates spread out - press ROOM for a smaller room)
AR_ROOM_PRESETS = [(300, 300), (400, 300), (400, 400), (500, 400), (600, 500), (750, 600), (900, 700), (1100, 800),
                   (1400, 1000)]                                                     # station ROOM button cycles
AR_RACE_MIN_ROOM_CM = 400            # an AUTONOMOUS race needs at least 4 x 4 m (simulator: 12/12 at 4 x 4 and 5 x 4 m,
                                     # 3 x 3 / 4 x 3 drifted past the walls) - smaller rooms warn
AR_SMALL_ROOM_CM = 550              # a room narrower than this is SMALL: smaller virtual gates, tighter margins
AR_SMALL_GATE_CM = 60                # ...gate opening there (the racer passes +-8 cm off centre - plenty)
AR_MIN_WALL_MARGIN_CM = 35           # ...the wall margin never below this
AR_SMALL_MIN_SCALE = 0.3             # ...and layouts may shrink this far (then flown at a capped speed level)
AR_START_BACK_CM = 120               # take-off spot this far in front of the back wall...
AR_START_SIDE_CM = None              # ...and this far from the LEFT wall (None = centred across the room)
AR_WALL_MARGIN_CM = 50               # every gate frame + its runway stays this far inside the walls (11-13: 70 + the
                                     # hairpin room below left the course a tight circle in the middle of the room)
AR_RUNWAY_CM = 60                    # room the drone needs before / after a gate along its axis (lining up, exit)
AR_PADS = True                       # room: the 4 oval gates float above Tello EDU mission pads m1-m4 laid on the floor
                                     # (spots shown on the map / in the log) - flying through a gate passes right over
                                     # its pad, which re-fixes odometry: the course can't drift away in the room
AR_PAD_CAPTURE_CM = 60              # ...a pad seen up to this far off its centre still fixes (weighted by the offset)
AR_PAD_GATE_Z_CM = 100              # ...those gates' centre height (the downward camera sees a pad from 0.3-1.2 m)
AR_TURN_ROOM_CM = 40             # ...and room round every gate to swing out lining up for a hairpin
AR_WALL_DEPTH_FRAC = 0.7            # virtual race in a room: a depth reading >= this x the known wall distance ahead
                                     # is the wall (room guard's job), not an obstacle (one-camera depth is ~+-25 %)
AR_AVOID_STOP_CM = 60               # ...and real obstacles in front of the wall: go round from this close...
AR_AVOID_SLOW_CM = 140              # ...slowing from this far (shorter zones than in open space)
AR_ROOM_GUARD = True                # virtual race in a room: speed toward a wall capped so it always stops short
AR_ROOM_GUARD_CM = 45                # ...this far from the wall (stick lag + braking included)
AR_ROOM_BRAKE_CMS2 = 120             # ...braking it can count on (Tello: ~1.2 m/s2 with the stick released)
AR_MIN_SCALE = 0.75                 # a layout shrunk more than this to fit gets too tight to fly -> a smaller one
AR_GATE_Z_CM = (80, 160)             # virtual gate centre heights kept in this band in a room (floor / ceiling)
AR_LOOP_GAP_CM = 250                 # big oval in a room: about this far between gates (sets how many fit, 4-8)
AR_RANDOM_GATES = 8                  # random course in a room: up to this many gates (as many as fit, >= 4)
AR_RANDOM_LEG_CM = (230, 320)        # ...this far apart along the course
AR_RANDOM_GAP_CM = 200               # ...and never nearer than this to any other gate
AR_RANDOM_MAX_TURN_DEG = 110         # random course over the pads: no sharper turn at a gate than this
AR_RANDOM_TURN_DEG = 90             # ...turning up to this much at a gate (a room is short: it has to turn back)
SIM_CROWD = 6                        # simulator playground: extra people wandering round for practice
SIM_ROOM_MARGIN_CM = 400            # simulator: walls this far OUTSIDE the 6 x 4 m ICONIP area -> a 14 x 12 m open
                                     # hall like the AI Grand Prix venue (0 = the real ICONIP arena box)
COURSE_LOOK_AT_GATE_CM = 420         # from this far (along the path) the nose turns to look at the next ring
COURSE_HOME_HEIGHT_CM = 80           # finish: drop to this height (mission-pad range 30-120 cm) to find the start pad
COURSE_HOME_SEARCH_S = 25            # search the spiral this long, then land where we are

# ---------------------------------------------------------------- Tello EDU mission pads
MISSION_PADS = True                  # turn on pad detection at connect (Tello EDU; ignored on a plain Tello)
PAD_ANCHOR_CM = 20                   # drone within this of a pad's centre -> that pad fixes odometry drift
PAD_LAND_HEIGHT_CM = 60              # precision landing: centre over the pad at this height, then land
RC_MAX_VZ_CMS = 90.0                 # vertical speed at rc=100
RC_MAX_YAW_DPS = 110.0               # yaw rate at rc=100

# ---------------------------------------------------------------- odometry
# Tello state vgx/vgy/vgz. Most firmware reports dm/s (x10 -> cm/s). Run
# calibrate_odometry.py once to confirm scale and frame for YOUR drone.
VEL_SCALE_TO_CMS = 10.0
VEL_FRAME = "world"                  # "world" (relative to takeoff heading) or "body"
VEL_SIGN_X = 1.0
VEL_SIGN_Y = 1.0
YAW_SIGN = 1.0                       # +1 if Tello yaw increases when turning clockwise
ODOM_SOURCE = "state"                # "state" (vgx/vgy) or "command" (integrate commanded rc)
# vgx/vgy read 0 on many Tellos indoors. If autonomy commands >= this much stick for this long
# and telemetry still says 0, it is declared dead: odometry switches to commanded velocity and
# the blocked-motion (obstacle) guard is disabled instead of freezing every follow.
VEL_HEALTH_MIN_RC = 30
VEL_HEALTH_DEAD_S = 2.0

# ---------------------------------------------------------------- follow me
FOLLOW_DISTANCE_CM = 280
FOLLOW_MIN_DISTANCE_CM = 150         # hard floor: always back away inside this
FOLLOW_MAX_FB = 100                  # full stick available - keeps up with a jogging partner
FOLLOW_MAX_BACK_FB = 40              # reversing is blind: max backward stick to hold the follow distance
FOLLOW_MAX_BACK_CLOSE_FB = 60        # ...and when someone is inside FOLLOW_MIN_DISTANCE_CM
FOLLOW_DODGE_RC = 30                 # target inside FOLLOW_MIN_DISTANCE_CM and still closing -> step aside too
FOLLOW_MAX_LR = 30
FOLLOW_MAX_UD = 40
FOLLOW_MAX_YAW = 80                  # fast turns when your partner cuts across the view
SEEK_YAW_RC = 35                     # spin speed while seeking
SEEK_TIMEOUT_S = 12.0                # roughly one full turn
REID_MAX_DIST = 0.40                 # clothing-colour match threshold (0 same .. 1 different)
REID_SURE_DIST = 0.25                # re-found match weaker than this -> ACQUIRED (ask) instead of resuming
FOLLOW_TARGET_Y_FRAC = 0.45          # keep person box centre at this height in frame
FOLLOW_MIN_ALT_CM = 120              # fly above typical furniture (tables ~75, chairs ~90)
BLOCKED_CMD_RC = 20                  # autonomy commanding at least this much horizontal rc...
BLOCKED_SPEED_CMS = 4                # ...but measured speed below this...
BLOCKED_TIME_S = 1.2                 # ...for this long -> assume obstacle, hover
FOLLOW_LOST_HOVER_S = 1.0            # hover after target lost this long
FOLLOW_LOST_SEARCH_S = 4.0           # then slow yaw search for this long, then give up
BYSTANDER_CLEAR_CM = 200             # other people closer than this in front -> no forward motion
BYSTANDER_SIDESTEP_RC = 20
BYSTANDER_MEMORY_S = 4.0             # remember where other people were this long after they leave the view
BYSTANDER_LANE_CM = 55               # ...and don't move fast toward one inside this half-width corridor
BYSTANDER_CREEP_RC = 15              # (creep at this speed instead; full stop within 1 m)
ORBIT_SPEED_RC = 25
SEARCH_YAW_RC = 20
FOLLOW_AUTO_SEEK = True              # flying + ready + nobody in view -> spin to look for people
AUTO_SEEK_DELAY_S = 2.5              # nobody in view this long before an automatic seek
AUTO_SEEK_RETRY_S = 8.0              # hover this long between automatic seeks that found nobody
AUTO_SEEK_MAX_TRIES = 3
FOLLOW_CONFIRM_NEW_TARGET = True     # a NEW person found -> ACQUIRED: turn to face them, wait for a command
ACQUIRE_DWELL_FRAMES = 6             # ...once the same person has been the best candidate this many frames
IGNORE_MEMORY_S = 90.0               # "seek new" skips the released person for this long

# ---------------------------------------------------------------- lock-on / touch
LOCK_CRUISE_FB = 100                 # full stick while far away (Tello max; spec ~8 m/s = 18 mph)
LOCK_BRAKE_DECEL_CMS2 = 250          # conservative braking assumption for the stop-distance math
LOCK_BRAKE_LATENCY_S = 0.35          # video + detection + radio delay
LOCK_SLOW_ZONE_CM = 80               # last 80 cm before the final zone are always flown slowly
LOCK_MAX_FB = 22                     # slow-zone max stick
LOCK_SLOW_SPEED_CMS = 35             # slow-zone target speed (measured)
LOCK_CREEP_SPEED_CMS = 14            # touch speed (measured)
LOCK_MIN_FB = 8
LOCK_MAX_UD = 25
LOCK_MAX_YAW = 55                    # 10-08: 35 -> 55, turns onto / tracks the target faster
LOCK_MAX_LR = 22
LOCK_ALIGN_TOL_DEG = 8.0             # must be this centred before moving forward (10-08: 6 -> 8, moves sooner)
LOCK_FINAL_DIST_CM = 45              # switch to blind final creep inside this
LOCK_FINAL_FILL = 0.55               # ...or once the box is this tall a fraction of the frame
LOCK_CREEP_RC = 12                   # final creep speed (gentle touch)
LOCK_CREEP_EXTRA_CM = 10             # creep this much past the estimated surface
LOCK_CREEP_MAX_S = 6.0
LOCK_BACKOFF_RC = 20
LOCK_BACKOFF_SPEED_CMS = 30          # measured back-off speed after the touch
LOCK_BACKOFF_S = 2.0                 # ~60 cm clear of the object before hovering
LOCK_LOST_HOLD_S = 2.5               # target lost while far -> hover this long then unlock
LOCK_ACTION = "TOUCH"                # TOUCH | RAM (objects, full speed) | TAG (people, contact at mid speed)
# Controlled testing with prop guards and everyone's agreement: TOUCH may target a person, as a gentle,
# speed-capped contact on the torso (shoulders..hips from pose keypoints, never the head), then back off.
# Full-speed RAM is never allowed on people. Set False to make people un-selectable for TOUCH.
LOCK_ALLOW_PERSON_TOUCH = True
LOCK_PERSON_APPROACH_CMS = 60        # people: approach speed limit (no fast run-in)
LOCK_PERSON_FINAL_CM = 70            # people: start the gentle creep inside this distance
LOCK_PERSON_TOUCH_SPEED_CMS = 25     # people: contact speed
LOCK_PERSON_TOUCH_EXTRA_CM = 15      # people: creep this far past the estimated torso surface, no more
LOCK_PERSON_TOUCH_MAX_S = 4.0
# RAM (OBJECTS ONLY - never people; controlled test area, prop guards): FULL COMMITMENT (user 10-24) - no braking,
# no stopping to line up: turn onto it, run in at full stick steering as it goes, lock the line inside
# LOCK_RAM_COMMIT_CM and punch through at LOCK_RAM_RC (100 = full, ~190 cm/s real) LOCK_RAM_EXTRA_CM past it.
LOCK_RAM_COMMIT_CM = 150
LOCK_RAM_RC = 100
LOCK_RAM_EXTRA_CM = 60
LOCK_RAM_START_CM = LOCK_RAM_COMMIT_CM   # (old name)
LOCK_RAM_SPEED_CMS = 190             # strike speed it expects (real Tello at full stick) - only for the time-out
# TAG (people): REAL CONTACT at MID speed (user 10-24), aimed at the torso (shoulders-hips keypoints, never the
# head), then straight back off. No torso in view up close (head only / face fills the frame) -> abort, back off.
LOCK_TAG_CONTACT = True              # False = the old no-contact tag (stop inside LOCK_TAG_DIST_CM)
LOCK_TAG_SPEED_CMS = 90              # approach AND contact speed - mid (full stick ~190 cm/s)
LOCK_TAG_COMMIT_CM = 90              # inside this: lock the line, drive on to contact
LOCK_TAG_EXTRA_CM = 15               # this far past the estimated torso surface, no more
LOCK_TAG_DIST_CM = 110               # (no-contact tag) stopping inside this distance of the person = a tag
LOCK_TAG_MIN_CM = 80                 # (no-contact tag) closer than this -> back off immediately
LOCK_TAG_BACKOFF_S = 3.0             # TAG: back off this long after a tag

# ---------------------------------------------------------------- gates / racing
GATE_SHAPE = "square"                # "square" frames, or "circle" rings (ICONIP 2026: GATE_OPENING_CM = diameter)
SMALL_GATE_CM = (60.0, 73.0)       # YOUR gates (the 'small' profile): (inner opening, outer frame) cm - pool-noodle
                                   # (10-28: user "almost 2 feet", the drone measured 64.8 in flight - was 55 / 68)
                                     # PVC gates 2 ft: about (55, 68)
GATE_OPENING_CM = SMALL_GATE_CM[0]   # inner opening of your gate: WIDTH (cm)
GATE_OPENING_H_CM = None             # ...and height if it isn't square (None = square)
GATE_OUTER_CM = SMALL_GATE_CM[1]                  # outer edge of the frame (0 = unknown): enables 8-corner pose. AIGP: 150 / 270
GATE_OUTER_H_CM = None               # ...outer height if not square (None = same shape as the opening)
GATE_HSV_LO = (5, 120, 120)          # orange-ish gate colour (OpenCV HSV) - tune with gate_tuner.py
GATE_HSV_HI = (22, 255, 255)
# "auto"  = colour-agnostic finder: any colour, colours may change (unknown course, AI-Grand-Prix style)
# "color" = one fixed HSV colour (fastest, tune with gate_tuner.py)
# "aruco" = ArUco marker on each gate's top bar (exact pose + gate number)   "both" = aruco + auto
GATE_AUTO_AI = False                 # AUTO also runs the trained gate network (fused) - off: +75 ms/frame on the
                                     # laptop; on once it is retrained on real gate frames (logs/gate_dataset)
GATE_DETECTOR = "auto"               # "auto" = the colour-agnostic finder (any colour / thickness, nothing to pick);
                                     # "all" adds ArUco - NOT default: wall position markers (fiducials) became
                                     # 'gates' (aigp easy 1/3 gates in the sim)
GATE_TRACKER = "iou"                 # gate ids: "iou" (default - won at race speed 5: apex slalom 5/5 vs 3/5) or
                                     # "bytetrack" (Kalman + 2-stage + drone ego-motion: better ids in fast yaw sweeps)
BT_HIGH, BT_LOW, BT_NEW = 0.6, 0.3, 0.6   # ByteTrack score thresholds (gate finder scores 0.55-0.95)
BT_MATCH_IOU = 0.7                   # ...match when IoU >= 1 - this (0.3)
BT_BUFFER = 20                       # ...frames a lost track keeps its id (~1.3 s at 15 Hz)
PERSON_TRACKER = "trackers/drone_botsort.yaml"   # YOLO people / objects: BoT-SORT + camera-motion compensation
                                     # (or "trackers/drone_bytetrack.yaml", or ultralytics' "bytetrack.yaml")
GATE_CONFIRM_FRAMES = 2             # a new gate must be seen this many frames in a row before it's trusted
GATE_SOLID_STD = 10.0                # edge-outline candidate: inside flatter than this (std, 0-255)...
GATE_SOLID_DIFF = 60.0               # ...and this unlike its surroundings (sum of BGR differences) = solid board
GATE_DOOR_ASPECT = 0.55             # gate finder: narrower than this (x the gate's shape) must show perspective...
GATE_DOOR_PERSP_K = 0.25             # ...side heights differing >= this x what a turned square would show, else a door
GATE_DOOR_MIN_PX = 40                # ...only judged when the opening is >= this tall (half-scale px)
GATE_BRIDGE_K = 0.0                  # >0: bridge each gate's corners by this x its own bar thickness (tried: distances
                                     # 15-20 % off) - 0 = the fixed kernels below
GATE_CORNER_BRIDGE_PX = (13, 27, 45)   # gate finder: colour bars broken at bare corner joints (PVC + noodle gates) are
                                     # bridged across gaps up to these many px (half scale) and looked at again; () = off
GATE_BRIDGE_SCORE = 0.8              # bridged candidates' score factor (below a plain pass's view of the same gate)
GATE_BRIDGE_ROBUST_PX = 50          # bridged openings smaller than this (half-scale px, far gates): RANSAC side lines
GATE_TRUNCATED = False             # gate finder: a gate cut off by the picture's bottom edge (close + low) counts,
                                     # full shape from its width (A/B before turning on)
GATE_OUTER_CHECK = False            # (A/B: on 57/60 + 9 hesitations vs off 58/60 + 3 - grand prix 12 lost the
                                     # 8-point pose too often; to tune)             # gate finder: drop an outer-frame quad whose corners are off where the opening +
GATE_AXIS_JUMP_DEG = 25              # racer: a gate's axis jumping more than this between frames = pose noise...
GATE_AXIS_JUMP_K = 0.15              # ...blended in only this much (a real change of view comes through gradually)
GATE_PNP_FRONTAL_PX = 0.0            # gate's left / right edges within this many px (or GATE_PNP_FRONTAL_K x their
GATE_PNP_FRONTAL_K = 0.0             # height) of each other + both PnP mirror branches fit -> take it as face-on
                                     # (OFF: ladder mix 2/6 vs 4/6 with it; GATE_AXIS_JUMP_* handles the real flip)
GATE_OUTER_CHECK_TOL = 0.25         # frame size put them (> this x the opening width) - 4-point pose then
GATE_KEYSTONE_TOL = 0.24           # gate finder: top / bottom edge widths may differ this much (flat floor squares more)
GATE_FLOOR_MARGIN_CM = 15            # racer: a "gate" whose opening would sit below the floor / above the ceiling is
                                     # not a gate (floor grid lines seen through an opening)
GATE_MAX_FIT_ERR = 0.06             # PnP corner error / opening size: real square gates < 5 %, doors / posters ~13 %
GATE_COAST_S = 0.6                   # target gate missed by the detector this long: keep flying it from memory
GATE_MEMORY_FLY_CM = 45              # target out of view up close: keep flying it from memory if within this of the line
GATE_REACQUIRE_S = 3.0              # target lost while close (< 3 m): back off this long to see it again
GATE_LOST_TO_ENTRY = True            # ...backing off = to its entry point on the axis (seen whole), not straight back
GATE_LOST_REMEMBER = True            # target given up: its tracked position goes into the search memory
GATE_PASS_FORGET_K = 0.25            # gate flown: also forget same-height sightings within this x the distance they
                                     # were seen from (a 14 m look at it is ~2 m off - searched for BEHIND us); 0 = off
GATE_LOOP_CLOSE_FRAC = 0.10          # ...or within 10 % of the distance flown since gate 1, if heading + height match
GATE_STACK_DZ_CM = 40                # gates further apart than this in height are different gates (stacked ladders)
GATE_LADDER_VOTES = 3                # no course brief: a gate seen right below the target in >= this many frames = ladder
GATE_LADDER_TOP_FIRST = True        # ladder rule: a gate with another right above it -> enter the TOP one first
GATE_STACK_FLOOR_CM = 45             # a stack's lowest opening this close above the floor = its bottom gate
GATE_EXPECT_TIMEOUT_S = 10.0         # an expected gate (ladder) not found within this -> normal search
GATE_CROSSED_EXPECTED = True         # ladder: flying through the expected gate while still searching counts it
GATE_LATENCY_POSE = False            # place gate sightings from the drone pose at the frame's CAPTURE time
                                     # (off: race lab 9/18 on vs 12/18 off on ladder 3 / grand prix 12 - to revisit)
GATE_NEARER_MEMORY_FIRST = True     # a remembered unflown gate nearer than this x the best visible one comes first
GATE_NEARER_FRAC = 0.7
GATE_TIGHT_NEXT_CM = 300             # next gate this close to the one being committed through -> shorter overshoot
GATE_COMMIT_EXTRA_TIGHT_CM = 35
GATE_FINISH_RUNOUT_K = 0.65          # finish gate: overshoot >= this x the outer frame before the race ends (and the
                                     # director lands) - not down onto a big frame's bottom bar; 0 = off
GATE_BRIEF_MEMORY = True            # remembered gates of the wrong kind (brief: ladder / single next) are ignored
GATE_SURVEY_LO_CM, GATE_SURVEY_HI_CM = 110, 150  # searching / flying to a far gate: hold this height band...
GATE_SURVEY_NEAR_CM = 250            # ...match the target gate's own height only within this distance
GATE_DEPTH_VET_MAX_HOLE = 0.15       # ...dropped only when under this share of the opening is seen BEHIND the frame
GATE_DEPTH_VET = True               # live station: a 'gate' whose opening isn't a hole in the depth (TV, picture, window,
                                     # poster - a flat square) is dropped before the racer sees it
LADDER_STYLE_UNKNOWN = "helix"     # unknown course, a stacked ladder spotted by camera: how to fly the gate BELOW -
                                     # "zigzag" = U-turn and back through it (opposite way), "helix" = circle round the
                                     # outside and through it the SAME way (set it to the race's rule)
GATE_CM_PER_LOOK = 7.0              # approach speed cap: cm flown between two vision updates (30 Hz -> 210 cm/s = no cap;
                                     # a slow loop flies slower instead of blind) - 0 = off
GATE_USE_BRIEF = True             # use a simulator course's brief (ladder rules); False = unknown course, like real gates
GATE_HINT_STALL_S = 5.0            # flying to a remembered gate spot, not 20 cm closer in this long -> blocked / map
GATE_HINT_BLOCK_S = 6.0              # drift: look round with the camera for this long instead (0 = off)
GATE_SWEEP_BAND_NO_BRIEF = False    # ...not on courses with a (ladder) brief - stacks need their real heights
GATE_SWEEP_BAND_CM = None     # looking round for the next gate (after gate 1): move into this height band
                                     # (None = hold the height the last gate left us at)
GATE_STACK_ENTRY_CM = 170           # ladder: end the circle / U-turn this far in front of the next gate (seen whole)
GATE_EXPECT_BACKOFF_CM = 170         # expected gate not in view while facing it and nearer than this: back off to see it
GATE_STACK_CIRCLE_CM = 150         # helix ladder: circle this far out round the stack
GATE_DETOUR_CLEAR_CM = 70            # detour round a blocking gate: this far outside its frame
GATE_STACK_TIMEOUT_S = 25.0         # ladder manoeuvre gives up after this (falls back to searching)
GATE_STACK_PITCH_CM = 70            # assumed level spacing of a stack when the gate below wasn't seen
GATE_PASSED_MAX_R_CM = 300          # "already flown this gate" search radius cap (drift-grown, height + axis must match)
GATE_LOOP_CLOSE_DZ_CM = 30          # ...same height as gate 1 within this (height sensor: no drift)
GATE_LOOP_CLOSE_CM = 250            # back at the first gate within this (odometry drifts ~1 m / lap) -> loop closed
# learned gate detector (YOLO11n-pose, 4 corner keypoints, trained on synthetic renders). With "auto" it
# is fused with the colour-agnostic finder whenever one of these files exists.
# Off by default: 99 % detection and 3x better distance on the synthetic bench, but in full race simulations
# it scored 57/60 vs 58/60 for the finder alone (one run stuck against a frame). Turn on: --gate-detector fused
GATE_USE_LEARNED = False
GATE_YOLO_CANDIDATES = ["models/gate_pose_openvino_model", "models/gate_pose.pt"]
GATE_YOLO_IMGSZ = 320
GATE_YOLO_CONF = 0.45
GATE_ARUCO_MARKER_CM = 10            # printed ArUco DICT_4X4_50 marker side; marker id = gate number
GATE_ARUCO_OFFSET_CM = 37            # marker centre -> opening centre, measured straight down
GATE_SEQUENTIAL_IDS = True           # ArUco gates are numbered in race order (gate 1, 2, 3 ...)
GATE_SPEEDS_CMS = [(40, 35), (60, 45), (85, 55), (110, 70), (150, 90)]   # level 1..5: (cruise, commit)
GATE_SPEED_LEVEL = 5                 # races start here (top level: lab 41/42 at 5 vs 38/42 at 4 - committing fast beats
                                     # hovering in front of gates); SPEED -/+ or PEACE / ROCK change it
REAL_RACE_LAPS = 0                   # REAL gates (unknown course): 0 = lap after lap until the pilot stops it (stopping
                                     # after full laps = FINISHED: laps + best lap saved); N = land after N laps
GATE_LAPS = 3                       # stop after this many laps of a closed course (0 = until aborted)
GATE_COMMIT_DIST_CM = 90             # inside this (and lined up) -> fly through blind
GATE_COMMIT_EXTRA_CM = 40           # keep going this far past the gate plane
GATE_LAT_TOL_CM = 9                  # must be this close to the gate's centre line to commit (55 cm noodle gates: 9 -
GATE_VERT_TOL_CM = 9                 # grand prix 12 5/6 vs 2/6 with 12, fewer frame contacts)
GATE_SIZE_SCALE = True               # bigger gates than the 60 cm ones these numbers were tuned on (AI-GP 150 cm): the
GATE_SIZE_REF_CM = 60.0              # racer scales by k = opening / 60 (1..2.5) - tolerances x k^TOL_EXP, commit
GATE_SIZE_TOL_EXP = 0.75             # distance x k^COMMIT_EXP, cruise + commit speeds x k^SPEED_EXP (<= the Tello's
GATE_SIZE_COMMIT_EXP = 0.5           # top speed). Small gates (k = 1): unchanged
GATE_SIZE_SPEED_EXP = 0.5
GATE_SIZE_FAR_EXP = 1.0              # ...and the full-speed-sideways range (GATE_FAST_LAT_FAR_CM) x k^FAR_EXP: a 150 cm
                                     # gate's pose at 10 m is as good as a 60 cm one's at 4 m; 0 = off
GATE_APEX_PURSUIT = True             # far off the gate's centre line: fly a curve onto it at cruise speed (pure pursuit
GATE_APEX_LAT_CM = 40                # of a point LOOKAHEAD ahead on the axis) instead of crawling sideways; used while
GATE_APEX_LOOKAHEAD_CM = 200         # > LAT_CM (x k^TOL_EXP) off the line; lookahead x k^0.5; the speed keeps the
GATE_APEX_MIN_K = 1.5                # ...only for gates >= this x the 60 cm reference (AI-GP 150 cm: k 2.5)
GATE_APEX_ACC_CMS2 = 150            # curve's sideways acceleration under ACC_CMS2
GATE_LAT_GAIN = 1.2                 # sideways cm/s per cm off the centre line
GATE_LAT_MAX_CMS = 45
GATE_CLIMB_CMS = 70                  # climb / descend speed the racer plans with to match the next gate's height
GATE_COMMIT_SLOP = 1.5               # commit when within this x the tolerances (the commit keeps correcting)
GATE_EXIT_LAG_CLEAR = True           # real drone: turn toward the next gate only once clear of the frame (+ lag x speed)
GATE_SKIP_STACK_PARTNER = True       # the gate right above / below the one just flown is the same stack: skip it...
GATE_STACK_PARTNER_S = 20.0          # ...for this long (no ladder brief = a real course: fly on to the next stack)
GATE_REAL_VERT_STRICT = True         # real drone / stick lag: commit only with the height inside the tolerance (no
GATE_COMMIT_MAX_UD = 30              # slop) and the up/down stick below this (not still climbing / diving hard)...
GATE_REAL_LAT_TOL_CM = 8             # ...and within this of the centre line sideways (55 cm gate, ~20 cm guarded drone)
GATE_COMMIT_CORRECT = True           # flying through blind: keep correcting sideways + height from odometry / ToF
GATE_COMMIT_VERT_KD = 0.6            # (stick lag only) ...and brakes the climb / descent under way - NOT for ladder
                                     # gates (stacked: their climbs are the manoeuvre - braking them: ladder mix 0/3).
                                     # Lag 0.3, 5 courses x 6 seeds: off 24/30, on (ladders excepted) 26/30
                                     # (grand prix 12 2 -> 4, ladder 3 zigzag 5 -> 6, ladder mix 6 -> 5)
GATE_COMMIT_VERT_DOWN_ONLY = False   # ...the descent only? (lab lag 0.3, 4 courses x 8 seeds: none 23/32, both ways
                                     # 24/32 - grand prix 12 3 -> 5, ladder mix 7 -> 5 - descent only 23/32: noise-
                                     # level; both ways kept, it removes the low-gate bottom-bar touches)
GATE_COMMIT_YAW_HOLD = 0.0           # (stick lag only) yaw rc per deg off the gate's heading during the commit -
                                     # OFF: lag 0.3, 6 courses x 6 seeds 33/36 either way (fixed grand prix 12 seed 1,
                                     # cost a slalom run) - worth trying on the real drone (2.0)
GATE_COMMIT_LAT_KD = 0.6           # (stick lag only) the commit's sideways correction also brakes the slide
GATE_COMMIT_DZ_MAX_CM = 15          # ...but a height error beyond this mid-gate is a glitch: correct at most this much
GATE_GROSS_OFF = 2.5                 # this far off (x tolerance) inside 0.7 x commit distance -> back off and retry
GATE_BRAKE_CMS2 = 120               # forward speed is limited so it can slow to commit speed in time
GATE_SEEN_ENTRY = True               # unknown course: reach a remembered gate seen edge-on via an entry point on its axis
                                     # (helps split-S 0/8 -> 3/8 but a phantom memory can send the drone the wrong way
                                     # on ordinary slaloms - off until it can tell the two apart)
GATE_SEEN_ENTRY_NEAR_CM = 600        # ...only if it was once seen from closer than this (far sightings can be phantoms)
GATE_SEEN_ENTRY_FLOW = 0.5           # ...which entry: distance - this x how far it lies AHEAD of the gate just flown
                                     # (split-S: the nearer entry by ~20 cm was the one behind -> through it backwards)
GATE_SCAN_FROM_EXIT = True           # a remembered gate wasn't there: sweep +-70 deg round the last gate's exit heading
GATE_FRAME_GUARD_CM = 35            # keep this far from the side posts of gates already flown (hairpins); 0 = off
GATE_START_HEIGHT_CM = 170          # race start: climb (up to this) until a gate shows up near - a high first gate
                                     # close ahead has its top bar above the camera's +-28 deg view from take-off height
GATE_START_CLIMB_S = 2.5             # ...for at most this long
GATE_FAST_LAT_FAR_CM = 450          # full-speed sideways only within ~3 m of the gate (gentle 45 cm/s at 4.5 m+)
GATE_ALIGN_HOLD_S = 0.35            # lined up this recently (and still nearly) = lined up (pitch-swing noise)
GATE_LAT_BRAKE_CMS2 = 110           # sideways speed is limited so it can stop ON the centre line (no overshoot)
GATE_MATCH_CM = 90                   # two gate sightings closer than this are the same gate
GATE_REPASS_S = 8.0                  # never re-target a gate within this long of flying through it
GATE_EXPLORE = True                  # full look round found nothing -> fly to lookout points and look again
GATE_EXPLORE_POINTS = [(250, 0), (250, -230), (250, 230), (-40, -260), (-40, 260)]   # (fwd, right) of the last gate
GATE_EXPLORE_HEIGHT_CM = 100
GATE_SPIN_YAW = 40                  # full look-round after the +-70 deg sweep found nothing near (rc %)
GATE_BEHIND_DEG = 110                # searching: a far gate more than this off the last flight direction waits for
                                     # the full look-round (split-S: the real next gate is close beside, low)
GATE_SEARCH_YAW = 28
GATE_NEAR_SURE_CM = 320              # unknown course: a visible gate this close is taken without looking around
GATE_SEARCH_TIMEOUT_S = 60.0         # (16 s ended loop races while it was still looking for gate 1)
GATE_GEOFENCE_CM = 3000              # race mode geofence (course area); other modes use GEOFENCE_RADIUS_CM
GATE_MAP_YAW_RC = 70                 # virtual course (exact map): turn to the next gate this hard (search: 30)
GATE_BRAKE_FROM_CMS = 30             # ...and brake the commit's coast when the next gate is > 60 deg round
GATE_ENTRY_GAP_FRAC = 0.45          # virtual course: the entry point at most this fraction of the gap to the last gate
GATE_FIX_MIN_CM = 120               # a mapped gate corrects odometry only when PnP is good: this far...
GATE_FIX_MAX_CM = 450                # ...to this far (MonoRace trusts 2-5 m; too close the corners leave the picture)
GATE_FIX_MAX_VIEW_DEG = 60           # ...and seen within this of straight-on (AI-GP qualifier teams: < 65 deg)
GATE_ENTRY_CM = 130                 # known course: fly to this point before the next gate, on its axis
GATE_RECOVER_BACK_S = 1.4            # clipped a frame -> back off this long, then re-approach the same gate
GATE_VERIFY_S = 1.2                  # after a pass: same gate still ahead within this time -> missed, retry
GATE_ADAPTIVE_SPEED = True           # 2 clean passes in a row -> +1 speed level; losing a gate -> -1
GATE_MAX_AUTO_LEVEL = 5             # adaptive speed never goes above this level on its own

# ---------------------------------------------------------------- speed modes (like the 3 flight modes)
# A global ceiling on everything: autonomous horizontal stick (follow, seek, lock-on, race), manual
# stick rates, and the race mode's top speed level. Gentle person-TOUCH keeps its own fixed safe speed.
SPEED_MODES = {
    "SLOW":   {"cap": 35, "manual": 0.6, "gate_max": 2, "course": 35},
    "NORMAL": {"cap": 85, "manual": 1.0, "gate_max": 3, "course": 50},      # 10-08: autonomy cap 65 -> 85
    "FAST":   {"cap": 100, "manual": 1.0, "gate_max": 5, "course": 60},   # course: ICONIP cruise cm/s (80 clipped rings)
    # SPORT = a simulator-only manual speed mode (~25 deg tilt); autonomy keeps FAST's SDK speeds.
    "SPORT":  {"cap": 100, "manual": 1.0, "gate_max": 5, "course": 60},
}
SPORT_MAX_CMS = 450                  # simulator SPORT: speed cap (Fast mode ~8 m/s outdoors; indoors keep it lower)
SPORT_MAX_TILT_DEG = 25              # Tello Fast mode max attitude (user manual)
TELLO_SDK_MAX_TILT_DEG = 9           # SDK / Slow mode max attitude (manual: 9 deg; our logs ~7)
SPORT_RC_FULL_CMS = 500             # simulator SPORT: cm/s per 100 % stick (pitch reaches ~-25 deg near the cap)
SPEED_MODE = "FAST"               # start-up speed mode (touch buttons / + - keys / PS4 L2 change it)

# ---------------------------------------------------------------- manual / FPV
FPV_RATES = {
    #           rc_rate, super_rate, expo, max_rc
    "ANGLE":   (0.70, 0.00, 0.20, 75),      # 10-08: was 50 % - full stick now reaches 3/4 tilt
    "HORIZON": (1.00, 0.20, 0.15, 100),     # full stick = the Tello's maximum SDK tilt
    "ACRO":    (1.00, 0.45, 0.00, 100),
}
ACRO_ACCEL = 3.2                     # stick -> rc units per second^2 (momentum mode)
ACRO_DRAG = 0.35                     # per second; small = keeps drifting like acro
KEYBOARD_LAYOUT = "MODE2"            # MODE2: W/S throttle, A/D yaw, arrows pitch/roll (like a Mode 2 transmitter);
                                     # "LEGACY": W/S pitch, A/D roll, arrows throttle/yaw
KEYBOARD_RAMP = 5.0                 # keyboard sticks ramp 0->1 in 1/RAMP seconds (10-08: 3 -> 5, snappier)

# ---------------------------------------------------------------- web UI
WEB_PORT = 8765
WEB_STALE_S = 0.4                    # phone stops sending -> its sticks go to zero
WEB_JPEG_QUALITY = 70

# ---------------------------------------------------------------- sim
SIM_TAU_S = 0.35                     # velocity response time constant
SIM_VIDEO_LATENCY_S = 0.12
SIM_BRANDING = True                  # simulator: HORUS SKYWORKS logos - a DISPLAY layer (operator's views only)
SIM_BILLBOARDS = True                # ...logo boards round open courses (3.5 m out) / on arena walls
SIM_FLOOR_LOGO = True                # ...a big logo painted on the floor mid-course (+ the logo start pad)
SIM_GATE_LOGOS = True                # ...logo tags on the gates' ropes / poles above the top corners
SIM_BRANDING_VISION = False          # True = the drone's VISION sees the logos too (robustness test: up close the
                                     # lettering / falcon read as gates and rings and cost races - so off by default)
SIM_LOOK = True                      # simulator operator views: INDOOR RACING HALL look (AI-GP style arena: hall walls,
                                     # padded barriers, ceiling LED panels, epoxy floor + tape lines, contact shadows,
                                     # light from above + ambient, haze) - a DISPLAY layer like the logos
SIM_LOOK_VISION = False              # True = the drone's VISION gets the hall look too (A/B: ceiling panels are bright
                                     # rectangles, which is what the any-colour gate finder looks for)
SIM_LOOK_FLOOR_TEX = True            # ...textured epoxy floor (one perspective warp per frame, ~2 ms)
SIM_LOOK_SHADOWS = True              # ...soft contact shadows under gates / people / props + light reflections on the floor
SIM_HALL_TILE_CM = 1200              # ...walls / ceiling drawn as tiles this size (no whole-wall pop-in / triangles)
SIM_HALL_BANNERS = True              # ...HORUS SKYWORKS banners high on the hall walls (logo file only; display only)
SIM_HALL_MARGIN_CM = 1600           # ...hall walls this far outside the course (rooms with walls keep their own walls)
SIM_HALL_H_CM = 900                 # ...hall ceiling height (the ropes of hanging gates end at a truss at 3 m)
SIM_CAM_FX = True                    # simulator operator views: camera realism (vignette, tone curve, auto exposure,
                                     # sensor noise and motion blur on the drone camera) - DISPLAY only
SIM_CAM_FX_VISION = False            # True = the vision's frames get the camera effects too (A/B robustness test)
SIM_GPU = True                       # operator views drawn by the graphics card (tello_core/gl_render.py) - display
                                     # only; no OpenGL -> the software view automatically
SIM_FLOOR_GLOSS = 0.22               # GPU view: glossy epoxy floor - how much of the mirrored hall shows (0 = matt)
SIM_ROUND_GATES = False             # GPU view: gate bars as round tubes (pool noodles); False = SQUARE flat frames
                                    # like the A2RL / AI-GP panels (user 10-27: "supposed to be squared")
SIM_REAL_PEOPLE = False             # GPU view: people as 3D models from assets/models/people (none there now -
                                     # the cartoon set was dropped 10-27; realistic scans maybe later)
SIM_DRONE_MODEL = "edu"            # 3rd-person view's drone: "edu" (dark Tello EDU, the team's) or "white" (Tello)
SIM_DISPLAY_GRADE = True            # operator views only: bloom on lights, filmic grade, faint face creases (sim.py)
SIM_CAM_NOISE = 2.5                  # ...sensor noise (grey levels, 1 sigma)
SIM_CAM_VIGNETTE = 0.28              # ...corner darkening (0 = none)
SIM_CAM_MOTION_BLUR = True           # ...blur along the image motion when the drone turns / strafes / flies fast
SIM_DOMAIN_RAND = False              # simulator robustness tests: DOMAIN RANDOMISATION per run (drawn once per world from
                                     # its seed): lighting (brightness, colour temperature, light direction), floor
                                     # (colour + texture: plain / epoxy / tiles / concrete), every gate's colour shade,
                                     # the background colours - in the vision's frames AND the operator's views
SIM_DOMAIN_RAND_SEED = None          # ...None = the world's seed (same run, same draw); a number = one fixed draw
SIM_AIGP_DARK_BLUE = False           # AI-GP courses: dark blue gates instead of the orange ones (harder: dark, low value)
SIM_AIGP_DARK_BLUE_BGR = (105, 38, 12)
SIM_VISION_DROP_PCT = 0.0            # stress test: this % of the vision's frames are LOST (the stream repeats the last one)
SIM_VISION_CORRUPT_PCT = 0.0         # stress test: this % of the vision's frames are CORRUPTED (H.264-style grey / smeared
                                     # macroblocks, torn lower part, or a noise burst) - random per frame, own generator
TOOLTIP_DELAY_S = 0.8               # rest the mouse on a button this long -> a short description pops up
UI_REFUSAL_NOTICES = True           # a refused key / button (FLIP outside MANUAL, RTH landed...) says why on screen
UI_SPEED_SETS_BASE = True          # the pilot's race SPEED -/+ is also the level the next RACE GO starts at
UI_REMEMBER_VIEW = True            # FLIGHT HUB panels / EDGES / HUD look / sim view / GROUND CONTROL sections are
UI_ICONS = True                      # refined style: small vector icons on the main buttons (tello_core/icons.py)
UI_STYLE = "refined"                # "refined" (shadows, gradients, frosted glass - tello_core/style.py) or "flat"
UI_PREFS_FILE = "logs/ui_prefs.json"  # ...saved here when changed and come back next start
SIM_VIEW = "FPV"                    # simulator display: "FPV" (drone camera) / "CHASE" (3rd person) / "SPLIT"
SIM_CHASE_BACK_CM = 60               # 3rd-person chase camera: this far behind the drone...
SIM_CHASE_UP_CM = 20                 # ...this far above it...
SIM_CHASE_TILT_DEG = 12              # ...looking down this much
SIM_DET_DROPOUT = 0.05
SIM_WIND_CMS = 6.0
SIM_DRONE_RADIUS_CM = 11
SIM_BATTERY_DRAIN_PER_S = 0.13

LOG_DIR = "logs"                     # the station's internal files (screen settings, spatial database)
DATA_DIR = "DATA"                    # YOUR data - flights, race results, 3D maps, room scans, learning (tello_core/paths.py)
DATASET_DIR = "datasets/flights"     # REC button: frames + auto-labels + telemetry for training
DETLOG_HZ = 4.0                      # detection log rows per second (every session, always on)
REC_FPS = 4.0

# ---------------------------------------------------------------- control station UI
SPATIAL_DB = True                    # spatial map in logs/spatial_map.sqlite: gates, people pins, markers per flight
SPATIAL_DB_PEOPLE = True             # ...anonymous people pins (position + P-label only; no images / faces / names)
SPATIAL_PEOPLE_WINDOW_S = 30.0       # hub map shows people pins seen within this long
HUD_STYLE = "clean"                 # FLIGHT HUB look: "clean" (full-window camera, mode-aware HUD) or "classic"
DRONE_WIN_SIZE = (1240, 820)        # drone camera window canvas (scales to any window / fullscreen)
STATION_WIN_SIZE = (1280, 800)       # ground station window canvas
EDGES_DEPTH = True                   # EDGES view: edges coloured by distance (latest depth map: near red, far blue)
REPLAY_AFTER_FLIGHT = True          # real flights: tools/replay_flight.py diagnosis (+ charts) written after each
GATE_DATASET = True                 # real Tello races: save gate frames + outcomes (logs/gate_dataset/) for training
GATE_DATASET_HZ = 2
GATE_DATASET_MAX = 3000              # frames per session
SIM_SPLIT_EVERY = 3                  # SPLIT view: the small 3rd-person inset re-renders every this many frames
CLOUD_ON = False                   # 11-05 race-only: no 3D room mapping (was True)                  # live 3D point cloud of the room from the depth (mapping.PointCloud)
CLOUD_VOXEL_CM = 7
CLOUD_STEP = 3                       # depth-image pixel stride for the cloud
CLOUD_COLOUR = True                  # voxels take the camera's colour (the 3D view can also colour by height)
CLOUD_MAX_RANGE_CM = 600
CLOUD_MAX_H_CM = 400
CLOUD_MIN_UP_CM = 12                 # points below this (the floor) stay out of the cloud
CLOUD_WIN_HZ = 8                     # the 3D MAP window redraws this often (on the ground)...
CLOUD_WIN_HZ_FLYING = 3              # ...and this often while flying (a full redraw ~40 ms - the racer comes first)
CLOUD_VIEW_S = 0.25                 # the 3D view redraws this often (cached between)
CLOUD_MIN_HITS = 2                   # frames that must agree before a voxel shows
CLOUD_MAX_VOXELS = 120000
CLOUD_SAVE_PLY = False               # (race-only 11-05: no 3D map files)
CLOUD_PERSIST = False                # the venue's 3D map keeps building flight after flight (logs/clouds/venue_*.npz)
CLOUD_SAME_YAW_DEG = 20              # ...when the take-off heading matches it within this (same pad, same way)
STATION_MAP_3D = False               # GROUND CONTROL map: rotating 3D cloud view
STATION_CLOUD_VIEW = "BIG"           # 3D MAP button: BIG (fills the map, flat map inset) / CORNER / OFF - remembered
DETECT_HUMANS = True                 # LOCK-ON looks for people...
DETECT_OBJECTS = True                # ...and objects (switches in the LOCK-ON panel; never both off) - remembered
STATION_ADVANCED = False            # GROUND CONTROL MORE: the manual detection picks etc. (ADVANCED +) - remembered
ONE_WINDOW = True                   # the FLIGHT HUB only (maps enlarge on tap, MORE = Ground Control's extras);
                                    # False brings the GROUND CONTROL window back (a second monitor)
STATION_RAIL = True                # GROUND CONTROL side panel shown (False: the map edge to edge) - remembered
STATION_RAIL_W = 350                # map-first layout: the side panel's width (refined style; the map takes the rest)
STATION_CLOUD_COLOUR = "CAMERA"     # 3D COLOUR button: CAMERA (what it saw) / HEIGHT
STATION_MAP_HUB = True              # GROUND CONTROL map = the FLIGHT HUB's surroundings map (False = the old one)
SIM_GATE_CORNERS = False             # simulator gates with BARE CORNER joints (PVC elbows where the pool noodles stop)
SIM_GATE_CORNER_COLOR = (225, 228, 230)   # ...white PVC
SIM_GATE_PIPE_CM = 2.7               # ...the bare PVC pipe / elbow there (thinner than the 6.5 cm noodle)
SIM_GATE_CORNER_CM = 5.0            # ...reaching this far along each bar past the corner square
FX_PER_GATE = False                 # confetti on every gate (False: only the finish / lap fireworks - gates stay visible)
SIM_DISPLAY_SCALE = 0.75            # operator's drone-camera view rendered at this scale, then scaled up (live loop speed)
SIM_PHYSICS_HZ = 60                 # live simulator physics steps a second (its own thread; more starved the main loop)
STATION_HZ = 10                   # GROUND CONTROL redraws per second (the FLIGHT HUB stays at the full loop rate)
STATION_STYLE = "clean"              # GROUND CONTROL look: "clean" (per mode only its key actions, the rest in ONE
                                     # collapsed MORE section, FLIGHT HUB chips / colours) or "classic" (every option)
KILL_CONFIRM_S = 1.5                 # touch KILL must be tapped twice within this (SPACE key is instant)

OBJECT_SIZES_CM["gate"] = (GATE_OPENING_CM, GATE_OPENING_CM)
GATE_PROFILE = "small"                # current gate size profile (station GATE SIZE buttons / --gate-profile)
SHOW_DETECTIONS = True               # draw detection boxes on the camera view (station toggle)
MANUAL_DETECT_GATES = True          # manual mode also shows gates (and records gate labels with REC)


# ---------------------------------------------------------------- learned (auto-tuned) racing parameters
# tools/auto_tune.py flies hundreds of simulated races, scores each (gates in order, no hits, time) and keeps
# the settings that score best AND still pass the full gate regression. They are saved to
# models/tuned_params.json and applied here. Only racing-control numbers are tuned - never a safety limit.
# PID gains (were hard-coded in controllers.py; same defaults) - tunable below
FOLLOW_PID_YAW_KP, FOLLOW_PID_YAW_KD = 1.5, 0.12
FOLLOW_PID_UD_KP = 1.6
FOLLOW_PID_FB_KP, FOLLOW_PID_FB_KD = 0.28, 0.03
LOCK_PID_YAW_KP, LOCK_PID_YAW_KD = 1.3, 0.1
LOCK_PID_UD_KP = 1.5
GATE_PID_YAW_KP, GATE_PID_YAW_KD = 1.6, 0.10
GATE_PID_UD_KP = 0.9
COURSE_PID_UD_KP = 1.0

USE_TUNED_PARAMS = True
TUNABLE = {  # name: (min, max, integer?)
    "GATE_LAT_GAIN": (0.6, 2.0, False),
    "GATE_LAT_MAX_CMS": (30, 70, True),
    "GATE_COMMIT_DIST_CM": (60, 140, True),
    "GATE_COMMIT_EXTRA_CM": (40, 110, True),
    "GATE_LAT_TOL_CM": (8, 20, True),
    "GATE_VERT_TOL_CM": (8, 20, True),
    "GATE_ENTRY_CM": (80, 200, True),
    "GATE_SEARCH_YAW": (18, 45, True),
    "GATE_MAX_AUTO_LEVEL": (3, 5, True),
    "GATE_PID_YAW_KP": (0.8, 2.6, False),
    "GATE_PID_YAW_KD": (0.0, 0.3, False),
    "GATE_PID_UD_KP": (0.5, 1.6, False),
    "FOLLOW_PID_YAW_KP": (0.8, 2.4, False),
    "FOLLOW_PID_YAW_KD": (0.0, 0.3, False),
    "FOLLOW_PID_UD_KP": (0.8, 2.4, False),
    "FOLLOW_PID_FB_KP": (0.15, 0.45, False),
    "FOLLOW_PID_FB_KD": (0.0, 0.08, False),
    "LOCK_PID_YAW_KP": (0.7, 2.2, False),
    "LOCK_PID_YAW_KD": (0.0, 0.25, False),
    "LOCK_PID_UD_KP": (0.8, 2.2, False),
    "COURSE_PID_UD_KP": (0.5, 1.8, False),
    # follow: responsiveness only (min distance / reverse limits are NOT tunable)
    "FOLLOW_MAX_LR": (20, 45, True),
    "FOLLOW_MAX_UD": (25, 55, True),
    "FOLLOW_MAX_YAW": (50, 100, True),
    "FOLLOW_LOST_HOVER_S": (0.5, 2.0, False),
    "FOLLOW_LOST_SEARCH_S": (2.0, 7.0, False),
    "SEEK_YAW_RC": (25, 50, True),
    "ORBIT_SPEED_RC": (15, 35, True),
    # lock-on: lining up only (touch / RAM / TAG speeds and distances are NOT tunable; slow zone can only grow)
    "LOCK_MAX_YAW": (20, 50, True),
    "LOCK_MAX_LR": (10, 25, True),
    "LOCK_MAX_UD": (15, 35, True),
    "LOCK_ALIGN_TOL_DEG": (3.0, 10.0, False),
    "LOCK_BRAKE_LATENCY_S": (0.25, 0.5, False),
    "LOCK_SLOW_ZONE_CM": (80, 140, True),
    # ICONIP course: path following only (speed through a ring is NOT tunable)
    "COURSE_LOOKAHEAD_CM": (40, 100, True),
    "COURSE_XTRACK_GAIN": (0.5, 1.5, False),
    "COURSE_LOOK_AT_GATE_CM": (300, 520, True),
    "COURSE_GATE_ZONE_CM": (200, 340, True),
    "COURSE_SURVEY_YAW": (25, 50, True),
    # obstacle avoidance (stop distance can only GROW from 80 cm, the corridor never narrower than 50 cm)
    "AVOID_STOP_CM": (80, 140, True),
    "AVOID_SLOW_CM": (180, 320, True),
    "AVOID_STEER_RC": (25, 60, True),
    "OBST_CORRIDOR_CM": (50, 90, True),
    "OBST_SIDE_CM": (60, 130, True),
    "OBST_MEMORY_S": (2.0, 8.0, False),
    "OBST_BESIDE_CM": (30, 70, True),
}
TUNED_INFO = None


# tuned values a later A/B measured better by hand - the config value above wins over the (older) tuning
TUNED_SKIP = {"GATE_COMMIT_EXTRA_CM", "GATE_LAT_TOL_CM", "GATE_VERT_TOL_CM"}       # 40 vs tuned 59: library 107/108 vs 106/108, grand prix 12 6/6


def _load_tuned(path="models/tuned_params.json"):
    import json
    import os
    global TUNED_INFO
    here = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), path)
    if not (USE_TUNED_PARAMS and os.path.exists(here)):
        return
    try:
        with open(here) as f:
            data = json.load(f)
    except Exception:
        return
    g = globals()
    applied = {}
    for k, v in data.get("params", {}).items():
        if k in TUNABLE and k not in TUNED_SKIP:
            lo, hi, is_int = TUNABLE[k]
            v = min(max(float(v), lo), hi)
            g[k] = int(round(v)) if is_int else v
            applied[k] = g[k]
    TUNED_INFO = {"applied": applied, "score": data.get("score"), "date": data.get("date"),
                  "areas": {a: (i.get("date"), i.get("validation")) for a, i in data.get("areas", {}).items()}}


_load_tuned()
