# Changes - 2026-10-24: room 3D models on this laptop

- **BUILD 3D MODEL** (MAP ROOM button after landing, `BUILD 3D MODEL.bat`, Desktop > HORUS 3D MODELS): a room scan
  -> a coloured 3D point model on the processor - no NVIDIA card, nothing to install. Every photo goes through the
  depth AI at high resolution (518 px), gets metric scale (floor + motion stereo) and is placed with the drone's pose;
  4 cm voxels, a point counts once two photos agree. ~1 min for 200 photos; `model_3d.ply` in the scan + a copy in
  DATA/3D Maps. **VIEW 3D** (`tools/view_3d.py`) opens any .ply (ascii / binary) in the station's 3D view.
- Fixed: the MAP ROOM tab showed MANUAL's flip bar instead of its own buttons; sticks now take over from AUTO SCAN
  (the takeover skipped every manual-type mode).

# Changes - 2026-10-23 night: flight replay tool, racer navigation fixes

- **tools/replay_flight.py**: diagnoses a REAL flight from its logs - stick lag, false "stalled" aborts, gate-angle
  flips, raw height vs ToF, tumbles / touchdowns, loop rate - with a chart per race; runs by itself after every real
  flight (`*_replay.txt` next to the log). On the 10-22 race logs it flags every failure that was found by hand.
- **Memory legs go round other gates' frames** (lap 2 / remembered gates): a waypoint beside the frame, back on our
  side of it; reached within 70 cm. With the real stick lag: 26/30 -> 28/30 (slalom 4/6 -> 6/6).
- **Unstuck**: the remembered-spot watchdog now judges progress by the drone really moving (a hint flipping between a
  gate and its entry point reset it every second - split-s stuck for minutes).
- Tried and left OFF after A/B: vertical braking in the commit (ladder mix 0/3), entry-point lock (phys loop 4/6).
- Race lab (no lag) **193/198** (best yet); with the real stick lag (0.3 s) 50/54.

# Changes - 2026-10-23 evening: 3D MAP window, simpler modes, portable folder

- **3D MAP window** (VIEW: 3D WINDOW, or key `.`): the room's point cloud large - drag to turn, mouse wheel to zoom,
  double-click for the slow orbit; COLOURS (camera / height), SAVE 3D. Light while flying (3 redraws / s), full
  detail on the ground.
- **Modes**: SEEK / FOLLOW + LOCK-ON = one **TRACK** tab (FOLLOW ME / LOCK ON TARGET inside it, HUMANS / OBJECTS
  switches); the ICONIP tab is gone (its arena is a simulator course). ArUco gate finders removed from the screens.
- **Portable folder** for another PC (MAKE PORTABLE FOLDER.bat): Python + libraries + project in one folder,
  double-click START HORUS SKYWORKS.bat - nothing to install. SETUP rebuilds a .venv copied from another PC.
- **Unknown gate sizes**: one confident practice flight sets the size for the next start (mid-flight switching tested
  worse). **Stick lag**: the commit also brakes the sideways slide and the climb / descent still under way (the
  remaining grand prix 12 touches at the measured lag were a low gate's bottom bar).

# Changes - 2026-10-23: 3D map you can build on, simpler GROUND CONTROL, auto gate size

- **3D MAP**: BIG (fills the map, flat map in the corner) / CORNER / OFF - remembered; colours from the camera (or by
  height), 7 cm voxels, gates drawn as real 3D frames (green done / orange next / white to fly), 1 m floor grid,
  mistakes marked with a red X where they happened. It keeps building flight after flight for the same venue
  (logs/clouds/venue_*.npz - same take-off spot and heading), CLEAR 3D starts over; every flight also saves a .ply.
- **GROUND CONTROL simplified**: MORE / SETTINGS = TOOLS, SPEED, VIEW (3D map, colours, obstacles, sim camera) and
  DETECT = AUTO (finds gates of any colour / thickness and objects by itself). The manual picks (object model, gate
  finder, gate size, boxes, HUD, save / clear 3D) are under ADVANCED +, closed by default.
- **Gate size learned by flying**: on straight runs at a gate its vision distance must shrink as fast as the drone
  really moves; if not, the gate isn't the assumed size. The result card shows "gates ~N cm"; when two real flights
  agree on a different size, the next start flies with it (professors' gates of other sizes).
- One-gate practice: `--practice 1` (verdict on the card: lag, speed through the gates, line error, gate size).
- Race lab (no lag) 192/198 - unchanged; pytest 300.

# Changes - 2026-10-22 evening: training plan phases 1, 2, 4 (TRAINING_PLAN.md)

- **The drone learns its own stick lag** every flight (tello_core/learning.py): each stick step is timed against
  the tilt it causes, saved at landing in logs/learned.json, blended across flights; the real Tello's racer leads
  by it from the next start. From the 4 real flight logs: 0.49-0.50 s every time (simulator 0.15-0.23 s) -> the
  racer's lead defaults to 0.3 s. `python -m tello_core.learning logs/*.csv` measures it from any flight log.
- **Learning from mistakes**: every retry (stall / blocked / commit timeout), missed gate, bump and crash is logged
  with the situation in logs/lessons.jsonl; the result card shows "learned: ...". On the real Tello recurring ones
  change the next race's settings (stall grace, blocked guard, commit time - bounded) and clean races ease them back.
- **Live 3D point cloud** on GROUND CONTROL: the depth placed into 10 cm voxels as it flies (a voxel shows once two
  frames agree, floor left out), drawn as a slowly orbiting 3D view in the map's corner, coloured by height, with the
  path, gates and drone. Each flight's cloud is saved as logs/clouds/*.ply (MeshLab / CloudCompare / Blender).

# Changes - 2026-10-22: fixes from the real race (logs 13:58 + 14:11)

What the logs showed, and what changed:
- **"Hesitating", no gate flown (13:58)**: every commit was cancelled ~0.75 s in as "stalled in the gate". The real
  Tello starts to tilt only ~0.4-0.5 s after a stick command, so it hadn't got going yet. Each retry then slowed it
  a level, down to a 35 cm/s crawl that still "stalled". Also the blocked-motion guard ("commanded motion but not
  moving") fired on every slow approach (telemetry speed comes in 10 cm/s steps and reads 0).
  -> Stall checks wait longer on the real drone (REAL_STALL_GRACE_S), the stall threshold fits the telemetry, retries
  never drop below speed 3, and the blocked guard needs more stick and more time. A commit that times out well short
  of the gate plane is retried, never counted (a missed gate is a DQ).
- **The stick lag itself**: with that lag emulated in the simulator the racer was hopeless (0/6 courses at 0.6 s,
  frames clipped: every correction overshot). -> The racer now **leads by the lag** (REAL_RC_LAG_S 0.4): it steers on
  the gate as it will look when the sticks act, from its measured velocity / turn rate (also inside the gate).
  Simulator at 0.4 s lag: 10/12 (slalom, ladder, ladder 2 helix, oval) vs 0-2/6 before.
- **Swerving in front of gate 1**: the gate's facing angle flipped between -18 and +29 deg on alternate frames, so it
  yawed +-60 and never lined up. -> An axis jump > 25 deg between frames is treated as noise (GATE_AXIS_JUMP_DEG).
- **Crash at the top bar of gate 2 (14:13)**: inside the gate the racer compared the Tello's raw height 'h'
  (relative to take-off and drifting: -20 cm while the ToF said 95) with gate heights placed from the fused height.
  So it "saw" itself 1.1 m too low and climbed flat out into the top bar. -> On the real Tello the racer uses the
  station's fused height. The in-gate height correction is also bounded (GATE_COMMIT_DZ_MAX_CM 15).
- **Upside down for 9 s while "exploring"**: a tumble (roll / pitch past 75 deg) now ends the flight like a
  touchdown.
- Checked and fine: the camera model (vision distances match odometry ~1:1 on straight approaches).
- Simulator: SIM_RC_LAG_S emulates the stick lag (`LAB_SET="SIM_RC_LAG_S=0.4"`) to test all this without the drone.
  tests/test_real_race_fixes.py pins each failure.

# Changes - 2026-10-15 .. 10-21: race lab 197/198, AI-GP race flow, KILL + crashes, take-off calibration

- **Racing**: grand prix 12 fixed (6/6) - the commit overshoot is 40 cm (it parked the drone 1 m in front of a low
  next gate it couldn't see whole); split-S / loop entries follow the course flow. Full race lab **197/198**.
- **AI Grand Prix race flow**: RACE GO = 3-2-1, then the drone takes off and races by itself; the clock runs from GO.
  Races **learn from their results**: a clean finish -> the next race on that course starts one speed level faster
  (up to 4), a crash / contact / DNF -> one back.
- **KILL + crashes**: hub KILL tested end to end (1st tap arms, 2nd cuts, SPACE instant); race results count gate
  contacts and crashes (result card: "clean run" or contacts / CRASHED; crashed runs never rank). Real Tello: a
  touchdown without a LAND is detected and shown ("THE TELLO IS DOWN").
- **Take-off calibration (real Tello)**: right after take-off it holds still 1.5 s - home heading from the average of
  the yaw readings, velocity bias + floor offset measured, home locked (for RTH / autonomy). Sticks skip it.
- **EDGES view**: the racer's own gates (target gold + distance, outer frame dotted), edges coloured by DEPTH (near
  red -> far blue), legend, labels never overlap.
- **GROUND CONTROL**: streamlined (mode chips, status card, the mode's key actions, ONE collapsed MORE / SETTINGS,
  big safety row), the FLIGHT HUB's surroundings map, redrawn at 10 Hz (the live simulator loop stays real time).
- **Map + depth**: hub map shows the surroundings (obstacles, path, home, gates with facing, view cone); motion stereo
  on (20 cm keyframe baseline).
- **Simulator**: racing-hall arena (16 m around the course, banners on the walls), walls clipped properly (no more
  triangles / flicker), CAM chip (drone cam / 3rd person / both).
- From real flight logs: no traceback when the MAIN MENU is closed with its X, djitellopy per-packet log spam off,
  flip refused mid-flip says "busy", no geofence alarm while landing; [perf] loop rate in the app log.

# Changes - 2026-10-14: racer 194/198, swarm walkthrough, smoother UI, racing-hall simulator

- **Racer**: gates scaled to their size (AI-GP 150 cm: tolerances, commit, speed), apex curve onto big gates' line,
  a lost gate is backed off to its entry point and remembered, finish-gate run-out. Race lab 183 -> **194/198**
  (3-stack ladders, AI-GP chicane + procedural now 6/6).
- **Swarm in the app**: START SCREEN -> SWARM opens a walkthrough - ADD DRONE TO ROUTER (type the router's name +
  password, sent to the Tello EDU you're connected to), SCAN FOR DRONES -> swarm station, SWARM SIMULATOR.
- **UI flow**: headless click-monkey (`tools/ui_monkey.py`, `tests/test_ui_flow.py`); course picker on the FLIGHT HUB
  (NEW RANDOM COURSE, playground, SHOWCASE), result card RACE AGAIN / NEW RANDOM + GO / NEXT COURSE, LAND + LOAD while
  flying, view chips (MAP / BAR / INFO / DETAILS / EDGES, CLEAN / SHOW ALL) remembered, **CAM** chip (drone cam / 3rd
  person / both), LAND / CANCEL / KILL never dimmed.
- **Simulator look**: racing hall (walls, padded barriers, LED ceiling, epoxy floor, shadows, haze) + camera realism
  in the operator / chase views; the vision's frames are unchanged. Options (off by default): domain randomisation,
  dark-blue AI-GP gates, dropped / corrupted video frames.
- **Depth**: robust floor fit default (obstacle error 0.58 -> 0.46), time-to-contact cross-check, `tools/depth_eval.py`.
- SHOWCASE: courses that pass every lab seed, varied (slalom, ladders, AI-GP chicane, split-S, oval 8...).

# Changes - 2026-10-13 (night): AI Grand Prix world, AI-GP gate vision, solver API, no 360 before a lap

- **AI Grand Prix courses** (`aigp easy` = Elodin's EASY_COURSE, `aigp chicane`, `aigp procedural` = new every build):
  standing 1.5 m gates in 2.7 m frames, 26 cm deep (spec), each course switches the vision to its gate profile and the
  simulator's race geofence grows to the course (furthest gate + 5 m).
- **Vision for big thick-frame gates**: gates in a line hide each other's openings (a tunnel of frames) - the finder now
  finds the front gate from its solid outer frame (opening corners from the frame geometry, 8-point pose) from ~12 m
  instead of ~6 m, and a gate's outer outline is no longer taken for a second gate at half the distance.
  Race lab: aigp easy 6/6, chicane 5/6 (procedural 1/6 - next).
- **AI-GP solver API** (`tello_core/aigp_api.py`, `solver/`, `tools/run_solver.py`): write `autopilot(SensorUpdate) ->
  RCCommand` like the Elodin practice sim; the same file flies the headless sim, the station sim and the Tello, with all
  safety layers on top. See `solver/README.md`.
- **No full 360 before closing a lap / taking a gate**: a look both ways (+-70 deg) is enough now (ladder briefs still
  look all round for the next stack - it's often behind). Tight-slalom short commit only for a gate beside the line at
  the same level. Full race lab 183/198 (library 87/90 excluding AI-GP, was 84/90).

# Changes - 2026-10-13 (evening): no-hesitation racing, race director, sim courses + ladders, new UI, vision

- **No hesitation at gates**: the racer climbs / descends ahead of time for the next gate's height, keeps rolling
  instead of stopping in front of a gate it isn't perfectly lined up with, keeps correcting height + line while flying
  through, and flies a gate from memory when it slides off the picture edge (it used to back up). Measured with the new
  `tools/race_lab.py` (live-like Tello physics, every course): hesitations 32 -> ~1, courses passed 30/45 -> 91/96.
- **RACE GO** (race director): 3-2-1 countdown -> take off -> race -> land -> time saved (`logs/race_results.jsonl`),
  result card + leaderboard. Virtual courses: point-to-point layouts finish at the last gate; the geofence grows to the
  course.
- **Simulator course library** (`tello_core/courselib.py`, GROUND CONTROL -> SIM COURSE, `--sim-course`): every
  virtual layout as real simulator gates in the same coordinates + **stacked ladders** (double / triple, helix =
  circle the outside, zigzag = U-turn down, mixed courses). The racer gets the course brief (ladder rules) and finds
  the gates by camera: ladders 22-24/24 in simulation. Simulator gates now match the vision's gate profile (80 cm
  frames: a thicker frame made every distance ~20 % short).
- **New FLIGHT HUB** (default, `HUD_STYLE = "classic"` for the old one): full-window camera, safety rail (KILL always),
  mode-aware HUD - racing brackets on gates, lock-on circles on people - one status / battery / telemetry line, race
  timer, countdown, result card, hub map with pins, collapsible action bar / map, DETAILS (full telemetry), EDGES view.
  GROUND CONTROL: collapsible sections (RACE + leaderboard, SIM COURSE, VIRTUAL RACE, DETECTION), map pins.
- **Gate vision**: ladders (each opening of a stack is its own gate), floor squares seen through an opening rejected
  (flat-square + "inside a gate" + under-the-floor checks), doors (no perspective) and solid boards (no see-through)
  rejected. **ByteTrack** for gates with the drone's own yaw / pitch as ego-motion (3 vs 35 id switches at 60 deg/s
  yaw sweeps) - available as `GATE_TRACKER = "bytetrack"`, but the old IoU tracker stays the default: at race speed 5
  it won (apex slalom 5/5 vs 3/5). People: drone-tuned BoT-SORT (camera-motion compensation) / ByteTrack configs in
  `trackers/` (BoT-SORT default).
- **Learned gate model v2** (fine-tuned on ladders + mined hard frames): on unseen scenes courses recall 0.68 -> 0.93,
  logo-covered gates precision 0.50 -> 0.94, ladders 1.00 / 1.00. Used by `--gate-detector fused`; racing stays on the
  classic finder (faster, 12/12 in the lab) until it's checked on real gates. v1 kept as models/gate_pose_v1_*.
- Full scenario suite re-run: return-home tests answer the new LAND HERE prompt; regressions found and bisected
  (apex slalom) fixed.
- **Spatial map** (`logs/spatial_map.sqlite`): gates with stack level + facing, anonymous people pins, fiducial markers,
  per flight; feeds the hub map pins.
- **Training data**: ladders in `tools/make_gate_dataset.py`; `tools/mine_hard_negatives.py` finds the frames the
  vision gets wrong (precision / recall per scene) and saves them labelled; `train_gate_detector.py --add-hard --base`.
- **Logo decals** on the simulator gates' top bars (no more tags on poles - they stuck out of stacked ladders).
- `docs/UI_OPTIONS.md`: PySide6 / QML vs Foxglove vs the refined OpenCV UI + boilerplate for both.

# Changes - 2026-10-13: race laps, RTH flies home, Mode 2 keys, SPORT (aggressive pitch)

- **Race laps count in the live simulator / real drone**: loop closure now uses a radius that grows with distance
  flown (10 %, min 2.5 m) plus heading and ToF height, and lap 1 never re-flies a gate backwards. The frame guard no
  longer trips the blocked-motion abort near a gate (it recovers instead). `tools/live_sim_check.py` tests this.
- **RTH actually flies back** (up to 1 m/s, eases in over the last ~3 m), then hovers and asks **LAND HERE / STAY
  HOVERING**.
- **Keyboard Mode 2**: W/S throttle, A/D yaw, arrows pitch/roll (`KEYBOARD_LAYOUT = "LEGACY"` for the old keys).
- **SPORT speed mode** = the Tello's own Fast mode for more aggressive pitch (~25° instead of the SDK's ~9°), manual
  flying only. Real drone: sticks go through the app's binary protocol with the Fast bit (`tello_core/fastlink.py`);
  locked until `python tools/fast_mode_probe.py` passes and `EXPERIMENTAL_FAST_MODE = True`. The live simulator now
  limits tilt like the real drone (9° SDK / 25° SPORT).

# Changes - 2026-10-10: desktop app, preflight checklist, battery swap, branding, steadier 3rd person

- **Desktop app**: double-click **HORUS SKYWORKS** on the Desktop / Start menu (made by
  `python tools/make_desktop_app.py`, icon from the company logo). No terminal: it runs `HORUS SKYWORKS.pyw`, which
  comes back to the MAIN MENU after every flight session (close the menu to quit), logs to `logs/app_*.log`, and
  shows a message box if it ever fails. `--remove` takes the shortcuts away.
- **RUN PREFLIGHT CHECKLIST** button (FLIGHT HUB side column + GROUND CONTROL): live safety readings before
  take-off (link, battery, temperature, level, height sensor, camera, detectors, controller, speed mode, obstacle
  avoidance, limits, Wi-Fi security) + the pilot's own checks to tick; **TAKE OFF** in it unlocks only when all GO.
  The ticks reset after every landing.
- **Simulator battery**: **SWAP BATTERY** (F8, landed) and **RESET SIM** (BACKSPACE: motors off, back on the
  pad, battery 100 %, crash cleared). A refused take-off now says "press SWAP BATTERY". On a real drone they do
  nothing (swap by hand).
- **3rd person locks onto the drone**: the chase camera now aims at the drone (and swings behind its flight path
  when it races), so it stays in the same spot of the picture in hard turns. The renderer is ~3x faster
  (17 -> 6 ms a frame, pixel-identical images) - more time for the vision / control loop in both views.
- **HORUS SKYWORKS in the simulator** (company logo file only): logo billboards round every course (on the arena
  walls where there are walls), logo tags on every gate's ropes above the top corners, a big logo painted on the
  floor mid-course and a logo start pad - in the drone-camera view, the 3rd person view and recorded videos.
  It is a DISPLAY layer: the drone's vision gets the same frame without the logos. Tested why: up close the
  lettering ("O", "R") and the falcon read as gates / rings and cost races (one ICONIP run hit a wall).
  `SIM_BRANDING_VISION = True` puts them in the vision's frames as a signage robustness test.
- **Multi-drone setup in one command** (Tello EDU): line them up, switch them on,
  `python swarm_autosetup.py --router-ssid MyRouter` (password asked hidden) - the laptop hops onto each
  TELLO-xxxxxx Wi-Fi, sends it to your router, comes back, finds them all and prints / saves
  `python tello_swarm.py --ips ...`. `--dry-run` shows the plan first. Also fixed: the router scan
  (`--swarm auto`, `swarm_setup.py --scan`) could die on Windows ("port unreachable") and find nothing.
- **Easy to learn**: a welcome card with the essential keys for the first 20 s (any key hides it), **CONTROLS (I)**
  button on the tab row, I or ? anywhere (main menu too), a QUICK START tab in big type, "I = CONTROLS · SPACE =
  KILL" always on the FLIGHT HUB, tooltips on the new buttons.

# Changes - 2026-10-09 (night): dialled in from the real logs - apex racing, 6-show ladder, streamlined

- **Calibrated to YOUR Tello** (20 real flight logs, 112k samples, 3,340 steady stretches): 1.9 cm/s per stick %,
  saturating at ~140 cm/s, dead band ~12 % stick, ~7 deg max tilt (SDK mode). The autopilot compensates the dead band
  on the real drone; the simulator now has the same dead band + saturation, so simulated laps = real laps.
- **Gate approach rewritten (time-to-align)**: the old law crawled at ~45 cm/s whenever the next gate was off to the
  side (most of every lap). Now: full speed sideways with a braking limit so it stops ON the centre line, forward
  speed set so it is lined up exactly at the commit point. Apex 5-gate loop x3 at speed 5: 163 s with 2 clips ->
  ~79 s, 0 clips, speed held at 5 (laps 42-56 s -> 23-25 s).
- **Vision corrected for pitch at the moment the frame was taken** (the angle-of-attack effect): speeding up /
  braking swings the Tello's pitch 10-15 deg inside the ~0.15 s video delay; levelling the gate with the CURRENT
  pitch put a gate 2 m away ~40 cm too high or low -> clipped bottom bars at speed. Gate poses now use the pitch
  from the frame's capture time (pitch history on the flight clock). Virtual AR gates (no video delay) use the
  current pitch.
- **Racer fixes from the apex runs**: one noisy frame no longer stops the drone dead in front of a gate (0.35 s
  alignment memory); full-speed sideways only once the gate pose is good (<= 3 m; far poses swing metres);
  race start climbs (up to 1.7 m) until a near gate is in view - a high first gate close ahead had its top bar
  above the camera; a remembered gate that isn't there -> back off and look around HERE first (after drift
  it is usually beside the drone, out of view); point-to-point races never re-fly a gate; FRAME GUARD keeps
  >= 35 cm from the posts of gates already flown (hairpins used to clip them).
- **Loop closing**: on a lap race, when nothing else is in view after the last gate, the racer flies to GATE 1's
  entry point (it knows where it is and which way it flew it) and, if odometry has drifted, looks around there.
  The search gives up after 24 s instead of 16 s. Two loop courses that always ended after lap 1 now finish
  every lap (loop 6/6 on fresh seeds).
- **Known course (laps 2+)**: the racer now flies all the way to the next gate's entry point (it stopped 1.6 m
  short and could stare at an empty spot until the race timed out), and if the mapped gate isn't there
  (drift), it looks around.
- **FRAME GUARD** now covers the whole frame of gates already flown: posts, top / bottom bars, and drifting up /
  down / sideways while inside a gate's opening (split-S contacts 33 -> 14 over 8 seeds).
- **Known limit - split-S on a completely UNKNOWN course** (0/8): the next gate sits back beside the last one,
  edge-on to the camera, so it is never seen and the racer flies the gates out of order. An entry-point approach
  (GATE_SEEN_ENTRY, off) gets it to 3/8 but sent the drone the wrong way on an ordinary slalom, so it stays off.
  For split-S tracks use the course map (known-course mode) - A2RL-style events publish the map.
- **3rd-person simulator view** (U / VIEW button): chase camera + a Tello model built to the real specs, with
  DRONE CAM / 3RD PERSON / BOTH. Display only - the vision keeps using the drone camera.
- **CONTROLS menu** (I / ? / CONTROLS buttons, main menu too): keyboard, number pad, PS4, hand gestures, body /
  two-hand gestures, touch, and the current mode. **Hover tooltips** on every button in every window
  (rest the mouse ~0.8 s), main-menu options included.
- **6 shows, scaling in difficulty** (see CONTROLS.md): WARM-UP, SQUARES + 360, FLIP + FIGURE 8, SLALOM OUT & BACK,
  STAR & ORBIT (side flips, nose-to-centre orbit), GRAND FINALE (helix, 4 flips, lands). Paths are flown with PURE
  PURSUIT - smooth curves instead of stop-start at every waypoint. Simulator: 6/6 shows, every step, every flip,
  ends within 5-6 cm of where it thinks the start is (4 seeds each). SHOWS tab keys 1-6; swarm buttons 1-6.
- **Streamlined**: MAIN MENU is 9 choices (FLY TELLO / FLY RACE / FLY SHOWS, RACE / SHOW / free SIMULATOR, RACE AUTO
  DEMO, ICONIP COURSE, SWARM). The old single-mode apps and legacy/ scripts moved to archive/ (nothing used them).
- New simulator checks: `show1`-`show6`, `apex_*` (max speed, laps, 0 clips).

# Changes - 2026-10-09 (late): SHOW 4, keyboard = PS4, crowd, flips verified

- **SHOW 4 - SLALOM OUT & BACK**: slalom 4 m out, flip forward, the SAME slalom in reverse back to the start, flip
  back, LAND (show over). Live station + simulator: both flips performed, landed, no contact.
- **Flips in shows verified** in the live station (SHOW 1 forward; SHOW 3 forward + back; SHOW 4 forward + back).
  Shows now hover-settle before each flip; the real drone stops the sticks and settles 0.4 s before the flip
  command, retries once if the Tello refuses, and logs it. Shows keep full speed (drift only shifts the dance).
- **Keyboard = PS4** (everything works without a controller): Z / X previous / next target (D-pad), E GO / FOLLOW
  (Cross), numpad 1/2/3 TAG / TOUCH / RAM, ENTER GO, F9-F12 SHOW 1-4, K / Y virtual gates / restart, O obstacle
  mode, MANUAL 1/2/3 flight modes. Swarm station: SHOW 4 button.
- **Practice crowd** in the simulator playground: 6 more people (SIM_CROWD) with different shirts / heights strolling
  round - for picking, switching and following among many.
- Fixed: the station crashed on the first frame when fiducial markers were configured (variable-name clash).
- Self-tuner: new "avoid" area (obstacle avoidance) trains on freshly generated obstacle courses; stop distance can
  only grow from 80 cm, corridor never below 50 cm.

# Changes - 2026-10-09: state estimation + FIDUCIAL LOCALIZATION

- **Position uncertainty (state estimation)**: odometry now carries a 1-sigma uncertainty that grows ~8 % of the
  distance flown (15 % when it has to integrate commanded speed) and shrinks with every ABSOLUTE fix - a Kalman
  update per axis, with outlier rejection (a fix too far from the estimate is ignored). GROUND CONTROL shows
  POS +-xx cm and the number of fixes; the map draws an uncertainty ring round the drone.
- **Fiducial localization**: printed ArUco markers (DICT_4X4_50, ids 20+) at known spots on the walls
  (fiducials.json) -> PnP -> the drone's absolute position, each fix weighted by range / view angle / fit; markers
  touching the frame edge are rejected (bad corners). Tello EDU mission pads at known spots (PAD_MAP) are fixes too.
  `python tools/make_fiducials.py` prints the marker sheets.
  Simulator, 60 m of laps: average position error 160-270 cm WITHOUT markers -> 5-11 cm WITH them (3/3).
- **Acts on uncertainty** (lesson from the AIGP-3385 Webots debrief: their estimator knew it was unsure, nothing
  acted on it): SHOWS, the ICONIP course, RTH and the virtual-race return slow down (to >= 40 %) when the position
  uncertainty passes 60 cm. ICONIP ring sightings count as soft fixes.

# Changes - 2026-10-09: camera-only room MAP (pseudo-LiDAR) + RTH round obstacles

- **Live occupancy map** of the room on GROUND CONTROL (white = walls / obstacles, dark blue = explored free space),
  built from the depth image as a 70 deg "laser scan" each frame (idea from Rostum et al., Pollack Periodica 2025:
  Tello + monocular camera + virtual laser rays -> 2D map; our depth is already metric, so the map is to scale).
- **RETURN HOME plans round mapped obstacles** (A* on the map, 35 cm clearance) when something is on the straight
  line home; obstacle avoidance still runs on top.
- Simulator, obstacle course + RTH (6 runs): mapped walls are real 79-100 % of the time, ~60-80 % of the obstacles'
  visible outline gets mapped in one pass, RTH planned round obstacles and landed with no contact. Limit: odometry
  drift (~1-1.5 m over an 18 m round trip in the sim) shifts the map and the landing spot - a mission pad at home
  fixes the landing. Scan-to-map matching (SLAM-style drift correction) is built but OFF (MAP_SCAN_MATCH): it only
  helped a little (home error 180 -> 167 cm) and caused one contact.

# Changes - 2026-10-08 (night): HORUS SKYWORKS branding, depth + obstacle avoidance

- **HORUS | SKYWORKS** branding: welcome splash (logo + WELCOME) -> MAIN MENU -> options; navy / sky-blue / gold theme
  on the menu, GROUND CONTROL (laptop) and FLIGHT HUB (camera) windows. The real logo is used from
  assets/horus_logo.png (until that file exists only the company name is shown as text - never a drawn imitation).
- **Depth from the one camera** (a Tello has no stereo): Depth Anything V2 Small (OpenVINO, ~150 ms on this laptop),
  scaled to centimetres from the floor; the simulator renders exact ground-truth depth for training / checking.
- **Obstacle avoidance** (ground control OBSTACLES button: AVOID / BRAKE / WARN / OFF): brakes from 2.3 m, stops at
  0.8 m, and in AVOID a local planner (vector-field-histogram) flies the clear direction closest to the wanted one;
  obstacle MEMORY (5 s, room coordinates) covers what has left the camera's view; a side guard never slides into
  something beside the drone. Protects MANUAL (brake only), FOLLOW, LOCK-ON, SHOWS, RTH; off in race / ICONIP and
  during a TOUCH / RAM strike. Simulator: brake test 8/8 (stops 63-106 cm short), 9 m pillar / box slalom 6/8
  reached with ZERO contacts in 8/8 (2 stopped safely short in a tight cluster).
  Honest limit: on simulator graphics the network reads obstacles ~30 % nearer than they are (safe side - it brakes
  early); check it on the real drone by hovering in front of a wall at a known distance.
- **Shows**: flips now actually fire in the live station (they were silently skipped at the station's frame rate);
  shows climb to 1.4 m before a flip.

# Changes - 2026-10-08 (evening)

- **Choreography SHOWS** (new SHOWS tab; swarm station SHOW buttons): SHOW 1 flip + figure 8 (x2), SHOW 2 forward
  square + 360 spin + reverse square (flown backwards), SHOW 3 full show (flip, figure 8, forward square, 360, reverse
  square, flip back). Closed-loop on each drone's odometry at 50 cm/s, ends hovering at its start point. Flips only
  with >= 50 % battery and >= 80 cm height (else skipped). Sticks / H / STOP SHOW stop it.
- **Swarm: one-button link + sync**: LINK ALL (select every drone), ALL TAKEOFF, then SHOW 1/2/3 starts the same
  routine on every selected drone in the same instant (3 simulated drones stayed step-for-step in sync).
  Fixed: Cross / Square on the PS4 didn't take off / flip in the swarm station after the controller remap.
- **Keyboard**: MANUAL tab 1 / 2 / 3 = ANGLE / HORIZON / ACRO (the mission shortcuts used to swallow them); a held
  WASD key is now FULL stick (was 70 % without SHIFT) and ramps up faster.
- **Virtual gates stick to the picture**: drawn for the pose the video frame shows (video is ~0.15 s late), so they
  no longer swim when turning / accelerating; pass margin 25 cm.
- **Height fusion**: ToF + barometer - a table / box under the drone no longer makes the height jump.
- **A2RL course elements** in the simulator / virtual layouts: LADDER (passes 4/4) and SPLIT-S (still hard for the
  unknown-course racer: wrong gate order after the 180 turn - kept as a training scenario).
- **Gate training data**: desaturated scenes + complex lighting (AI-GP VQ1 / VQ2) and ~20 % negative frames.

# Changes - 2026-10-08 (afternoon)

- **Gestures OFF means off**: one master GESTURES switch (station button / G), default OFF. When off, no camera reads
  hands at all - the drone camera used to keep reading them even with the laptop gestures off.
- **RTH lands now**: it stalled ~45 cm from home (its final slow-down was below the speed the real Tello responds to)
  and drifted. New final approach slides onto home without turning, never commands a too-small stick, and lands
  inside 50 cm, when it stops getting closer, or after 8 s - precision pad landing if a mission pad is below.
  Simulator: 12/12 returns landed (also with dead velocity telemetry).
- **Faster lock-on / follow**: NORMAL autonomy cap 65 -> 85 %, lock-on turn 35 -> 55, sideways 15 -> 22, starts moving
  when within 8 deg (was 6). All lock-on / follow sims pass; touch / RAM / TAG safety numbers unchanged.
- **Virtual gates**: SOLID orange AI Grand Prix square frames or HOOPS (station STYLE button), 90 cm opening drawn,
  passes count 15 cm outside the opening (odometry / height error), height from the ToF sensor (1 cm) instead of the
  10 cm-step barometer height. Autonomous runs: 6/6 clean on the 8- and 12-gate courses, lap 2 faster than lap 1.
- **Race simulator**: solid orange square gates (AI Grand Prix look); the ICONIP simulator keeps the hoops.
- **Face recognition** (OpenCV YuNet + SFace): `python face_enroll.py --name <name>` (webcam or --photos), then the
  drone shows that person's NAME and the SEEK / FOLLOW bar gets FOLLOW <NAME> buttons (seeks them if not in view).
  Faces stay on this laptop (models/faces.npz). Enrol only people who agree.
- **Self-tuner results**: race settings saved (full race check 26/27 vs 23/27 before); follow: tiny damping changes
  (45/45 both). Lock-on and ICONIP still tuning.

# Changes - 2026-10-08

- **Wi-Fi lock** (`wifi_secure.py --lock`): replaces the drone's open network with WPA2 + a 20-character random
  password, saved privately; preflight now warns when the drone's network is open (and no longer opens the webcam;
  its gamepad check was also fixed - it missed PS4 controllers).
- **Full tilt on the sticks**: full stick used to give only ~31 % of the Tello's max tilt with the PS4 (R2-less 0.8 cut x
  ANGLE 50 % x expo x NORMAL 0.9). Now full stick = 75 % in ANGLE, **100 % in HORIZON / ACRO** (NORMAL and FAST),
  no R2 needed. SLOW stays gentle (45-60 %).
- **Fewer gestures**: PALM stop, THUMB UP lock/start, THUMB DOWN land, FIST pause, BOTH HANDS follow me, OK takeoff
  (`GESTURE_SET = "all"` brings the rest back). Everything else is on buttons / keys / PS4.
- **Laptop = ground control station**: big live map (drone, trail, real + virtual gates, start line), VIRTUAL RACE
  panel (on/off, layout, laps, restart, build here, manual / auto, lap stats), DETECTION panel (object detector,
  gate detector, gate size, boxes on/off), safety row. The other window is the clean flying view.
  The laptop webcam is only opened when LAPTOP GESTURES is turned on.
- **Object detection choice** (LOCK-ON): FAST (YOLO26n), ACCURATE (YOLO26s, ~1.3x the time), ANY (YOLOE prompt-free,
  4585 object names filtered to `OPEN_VOCAB_TARGETS`).
- **PID gains tunable**: follow / lock-on / race / ICONIP PID gains moved to config and added to the self-tuner;
  the tuner now checkpoints every round (`--resume`) so a reboot doesn't lose the run.

# Changes - 2026-10-07 (evening, 3): PS4 target switching + GO / FOLLOW

- **D-pad left / right = previous / next target** in SEEK/FOLLOW and LOCK-ON (people and objects). While lining up
  or approaching it re-locks onto the new target; never during the final touch / strike.
- **Cross = GO / FOLLOW** once flying: a locked / selected person is followed, an object is flown to and the drone
  stops ~1.1 m away (no contact); RACE / ICONIP: start. Landed, Cross is still TAKEOFF.

# Changes - 2026-10-07 (evening, 2)

- **Confetti** when a gate is passed and **fireworks + RACE COMPLETE** when the laps are done - virtual gates
  (3 laps, `AR_LAPS`), real race gates and ICONIP rings.
- **Virtual race RESTART (Y)**: the drone flies back to the start line, faces gate 1, laps reset; AUTO RACE restarts
  itself. **BUILD HERE** moves the course to the drone. Virtual gates ON / OFF from the MANUAL tab too (K).
- Virtual gates run in the real flying station (same code as the simulator: drawn on the live Tello video,
  passes measured from the drone's odometry).

# Changes - 2026-10-07 (evening): more gates + self-tuning

- **More gates everywhere**: virtual courses oval 8 / grand prix 12 / random 10 (+ RESTART button, key Y); race
  simulator demo loop now 8 hanging gates; new training scenarios: 9-gate slalom, unknown 10-12 gate course,
  10-gate loop x 2 laps, virtual 8- and 12-gate courses flown by the autonomous racer.
- **Self-improving race tuner** (`tools/auto_tune.py`): flies batches of simulated races, scores each (gates in
  order, no hits, time), keeps a change only if it beats the current settings on the same courses, rotates courses
  so it can't over-fit, and saves `models/tuned_params.json` only if the winner also passes the full gate
  regression at least as well. Loaded automatically at start-up (the station log says so);
  `USE_TUNED_PARAMS = False` turns it off. Only control gains / timings are tuned - never a safety limit (follow minimum distance, reverse limits,
  touch / RAM / TAG speeds and distances, the speed through an ICONIP ring are all fixed). Each area is scored on its
  own missions (races: gates in order, hits, time; follow: person kept in view, distance error, time to re-find;
  lock-on: job done, done sooner; ICONIP: rings in order, contacts, centring).
- Simulated races pause the tuner while your simulator / station is open.

# Changes — 2026-10-07 (afternoon, before real testing)

- **PS4 lock-on fixed**: clicking R3 (GO) / L3 nudged the stick, which read as MANUAL OVERRIDE and cancelled the lock
  the GO had just started. A clicked stick is now ignored until 0.6 s after the click.
- **PS4 actions**: outside MANUAL, **Square = TAG**, **Triangle = TOUCH**, **R2 + Square = RAM** (objects only, still
  refused on people). In MANUAL they keep flip / flight mode.
- **BOTH HANDS open (10 fingers) = FOLLOW ME** from any mode (locks whoever shows it, follows). **One open hand =
  stop following** (lowering one hand right after both-hands is ignored for 2 s so it doesn't read as STOP).
- **VIRTUAL RACE GATES** (RACE GATES tab, key K): gates drawn on the live camera picture around the drone; AUTO
  RACE = the racer flies them (it sees them like real gates - sim: gates 1-3 passed within 1 cm of centre), FLY
  MANUAL = you fly them, with pass / miss and a lap timer. Works on the real drone and in the simulator.
- **NEXT >** line on the camera view: the likely next command (gesture / key / PS4) for the current mode and state.
- **Speed**: the live simulator now flies like the real Tello (2 m/s at full stick, was 1.2 m/s); NORMAL manual
  rates 80 → 90 %, HORIZON 80 → 90 %, ACRO accelerates ~45 % harder. ICONIP cruise follows the speed mode
  (SLOW 35 / NORMAL 50 / FAST 60 cm/s on the straights; every ring is flown at 50 cm/s - 80 cm/s through a
  ring clipped it in sims, and a crash ends an ICONIP attempt).
- **ICONIP restart facing the wrong way** (your second run hit a wall): the drone assumed it faced gate 1 after
  landing somewhere else. The survey spin now measures the real heading from the ring bearings and turns the map
  (up to ~80 deg; rings 1 and 3 face each other, so beyond that it's ambiguous - place it roughly facing gate 1),
  then a steady look at gate 1 fixes any drift on the pad.
- **Bigger simulator room**: ICONIP simulator is a 14 x 12 m open hall (AI-GP style) with the 6 x 4 m ICONIP course
  in the middle (`SIM_ROOM_MARGIN_CM`, 0 = the real competition box). Batch tests still use the strict 6 x 4 m box.

# Changes — 2026-10-07 (day)

- **One entry point**: `python tello_master.py` opens a start screen - single drone, simulator, ICONIP course
  (real / simulated), swarm (real, drones found automatically / simulated) and the speed mode.
- **RACE SIMULATOR** + **AUTO DEMOS** (start screen): a loop of 5 gates hanging from the ceiling at different
  heights. The auto demo takes off, races 2 laps by itself (lap 1 learns the course, lap 2 faster - e.g. 50.7 s then
  39.4 s) and lands; the ICONIP auto demo flies a full circuit and lands on the start pad. `--demo` on the command line.
- ICONIP course: after the last ring it finds the start pad (spiral search if odometry drifted) and precision-lands.
- Odometry when the Tello's velocity telemetry is dead (common indoors): models the ~0.4 s velocity lag and
  integrates commanded motion from the first second (it used to freeze for ~2 s until 'dead' was detected).

- **Real Tello speed fixed.** The text SDK flies ~2 m/s at full stick (the 8 m/s / 18 mph spec is the app's sport
  mode over DJI's binary protocol). The code assumed 1.2 m/s, so autonomy would have flown ~1.7x faster than
  planned on the real drone. Autonomous commands are now scaled so planned speeds are real speeds; manual sticks
  keep the full 2 m/s.
- **ICONIP 2026 COURSE mode** (new tab): the competition arena (6 x 4 m, 3 hanging RINGS, start pad at (3,3)) with
  all 3 published circuits (oval, figure eight, double figure eight) as smooth splines - constant speed and
  continuous turning for the smooth-trajectory bonus. Ring heights are NOT trusted (they change): the drone surveys
  the rings from the start pad first, measures each one with the camera, bends its path through the real centre,
  sweeps height if a ring isn't in view, and servos onto the ring centre on the final approach. Returns to the start
  pad and precision-lands. `python tello_master.py --gate-profile iconip --ring-size <cm> --start COURSE`
- **Circular gate detection** (`--gate-profile iconip` / `GATE_SHAPE = "circle"`): ellipse fit, range from the ring's
  height (never foreshortened), 2.4 % median range error in tests.
- **Mission pads (Tello EDU)**: pad ID / position on the OSD, odometry re-anchored whenever centred over a pad,
  **P** = precision landing on the pad below (the drone's own pad-relative `go` command).
- **Swarm**: `tello_swarm.py` flies 2+ Tello EDUs on one router - split camera feeds, tap / 1-9 to select, sticks fly
  every selected drone together, KILL ALL. `swarm_setup.py` puts drones on the router and finds their IPs.
- **PS4 controller verified** on this laptop (all buttons, both sticks full range, R2 boost, L1+R1 kill, L3 cancel);
  fixed the missing "controller connected" message + rumble.
- Trained gate model installed but OFF by default (`--gate-detector fused` to try it).

# Changes — overnight 2026-10-06 → 10-07

Start here: [README.md](README.md) · controls: [CONTROLS.md](CONTROLS.md) · today's test plan: [TEST_FLIGHT_CHECKLIST.md](TEST_FLIGHT_CHECKLIST.md)

## New
- **3 speed modes** SLOW / NORMAL / FAST (like the flight modes): caps autonomy stick, manual rates and race speed.
  Numpad `+` / `-`, PS4 **L2**, SPD chips on both windows, `--speed-mode`.
- **Number pad = every task without gestures**: 7 SEEK · 8 SEEK NEW · 9 FOLLOW · 4 SWITCH · 5 TRACK · 6 ORBIT ·
  1 TAG · 2 TOUCH · 3 RAM · 0 RACE · . CANCEL · ENTER GO · * next mode · / REC.
- **THUMB UP on the locked person = engage** (TAG, or TOUCH if chosen). RAM is never allowed on people.
- **Detection log** after each flight: every unique person (snapshot, first / last seen, height estimate), detection
  counts — inside the flight report (FLIGHT LOG button, `python flight_logs.py`).
- **Rectangular gates**: `--gate-size 100x80 --gate-outer 120x100` (square gates: `--gate-size 60 --gate-outer 80`).
- 8-corner gate pose (opening + outer frame) when the frame size is known.

## Racing fixes (from failing simulator seeds)
- Phantom gates: an opening cut in two by the horizon looked like a second, farther gate → halves are joined.
- Gate choice by flight-path length to the gate's entry point (was distance + 3×offset → skipped near gates).
- Look-alikes (door frames, posters): openings that don't fit the gate's shape in perspective are rejected
  (real gates < 4.2 % corner-fit error in 99 % of frames, door ~11 %).
- **Same-coloured gate seen through the near one** (normal on a real course!) used to bite a notch out of the near
  gate's opening and corrupt its corners → now the corners are rebuilt from the opening's 4 straight sides with
  RANSAC line fits (the notch is ignored), as MonoRace (A2RL 2025 winner) does with line-based corners.
- One-frame detector dropouts no longer make the racer jump to another gate (flies the remembered gate ≤ 0.6 s).
- Gate too close to see whole (corners off-screen) → it backs off slowly while looking at where the gate is
  (never backwards into a gate it already passed) instead of giving up and spinning away.
- Picked a far gate because the near one flickered out? A clearly closer gate (< 60 % of the path) takes over.
- **Loop closure actually works now**: odometry drifts ~1 m per lap, which was more than the 90 cm map match →
  the course never closed and every lap was flown "blind". Now the first gate is recognised within 2.5 m if it
  faces the same way, the lap's drift is spread back over the map (like SLAM) and odometry is reset onto it.
  Lap 2 is ~15–20 % faster in the simulator.
- While flying through a gate it already turns toward the next gate it saw; far-only sightings are approached carefully.

## Follow fixes
- A bystander close in front no longer limits backing away from a target who walks toward the drone.
- Target closing in faster than the drone may reverse (blind) → it also steps aside.

## Simulator results (headless, 10 runs per scenario)
Race scenarios after the fixes: straight gates, slalom, unknown AIGP-style courses, look-alikes, 2-lap loop with
recolouring, rectangular gates — see the latest `run_simulations.py` report. People / follow / lock-on suite: 84+/89 in
the last full 3-run regression (remaining misses: extreme 4 Hz detector case).
