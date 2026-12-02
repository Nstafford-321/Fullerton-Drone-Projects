# Air65 Practice: notes and status

Author: Nicholas Stafford, built with Claude Code

Goal: fly the user's real BetaFPV Air65 with an AI pilot running on a laptop. The laptop sees through
the analog FPV video and steers through the TX12 MKII's trainer jack (Arduino UNO → PPM). There is no
telemetry and no extra hardware on the drone. Webots world `worlds/air65_practice.wbt` mirrors that exact setup.

## Files
- `protos/Air65.proto`: 24.5 g whoop, 0702 27000KV / 31 mm props (thrust 7.56e-9 w², ~31 g/motor), C03-style camera (tilt field, 25° in the world).
- `protos/WhoopGate.proto`: buildable foam-board gate, 50 cm opening, 10 cm frame, orange/blue.
- `worlds/air65_practice.wbt`: 12 x 8 m room, 6 gates (left-hand loop, gate 4 on a table), furniture, ceiling lights.
- `controllers/air65_sim/`: `air65_sim.py` (drag, links, referee, HUD, report), `betaflight_sim.py` (angle mode,
  rate PID 1 kHz, airmode mixer, motor lag, 1S sag, failsafe), `fpv_link.py` (70 ms noisy analog video; PPM 22.5 ms + ELRS).
- `pilot/air65_pilot.py`: **the AI pilot** (same code for sim and real). Vision = `pilot/gate_detector.py` (copied
  from the AI Grand Prix Practice project, `classes=GATE_CLASSES`). EKF state [p, v, hover output, heading];
  sightings correct position + heading (level-frame update), facing update from lap 2; exploration lap → map →
  race laps with per-gate speed learning; LOST/relocalize; landing. Arming stays with the human.
- `hardware/`: `devices.py` (saved settings in `air65_settings.json`, VideoFeed thread + fisheye undistort to the
  pilot's 2.0 rad pinhole from `camera_calibration.json`, StickLink → Arduino), `trainer_ppm/trainer_ppm.ino`,
  `video_check.py`, `calibrate_camera.py` (+ printable `checkerboard_9x6.png`), `bench_sticks.py`, `fly_real.py`,
  `check_python.bat`.
- Root: numbered launchers `1 - ... .bat` to `6 - ... .bat`, `READ ME FIRST.md`, `HOW TO CONNECT EVERYTHING.md`.
- Folder moved to `C:\Users\nicho\Desktop\Air65 AI Pilot` on 2026-10-29 (self-contained Webots project); nothing
  Air65 is left in the AI Grand Prix Practice project.

## Headless test
`webots.exe --batch --mode=fast --no-rendering --stdout --stderr --minimize worlds/air65_practice.wbt` with env
`AIR65_AUTOQUIT=1 AIR65_SEED=7|11|42 AIR65_LAPS=n` (`AIR65_TRACE=1` = estimate vs truth, sightings; `AIR65_TEST=fc` =
scripted FC/physics check; `AIR65_PROBE=t0,t1` = per-ms contacts/gyro). About 1 min per 3-lap run. One Webots at a time.

Easier: `tools\run_headless.ps1 -Seed 7 -Laps 3 [-Trace] [-Test fc]` → log in `logs\headless_<seed>.txt`.
Look for `[ref ] PASS` (truth) vs `[pilot] through gate` (its belief); `[true]` vs `[trace]` lines compare estimate to truth.

## Status (2026-10-29, end of day)
- FC + physics verified. With the LAVA LiHV pack (4.35 V full) hover is ~45% output / 2.5 A.
- Vision on the noisy delayed video: 1-5 cm error at 2.5 m.
- Best results so far (before the LiHV change): exploration lap clean on all 3 seeds once; seed 7 got 2 clean
  laps (22.3 s explore, 13.2-15 s race).
- **BROKEN RIGHT NOW (user saw it in the GUI too: "can't get through one gate"):** last headless check, seed 7:
  takeoff overshoots to 0.93 m (target 0.4) because the pilot's HOVER_GUESS 0.50 is now ~12% above the real
  hover output (0.448 on LiHV), so it climbs past gate 1 (pilot thinks it passed; referee: no PASS), then maps a
  wrong "gate 2" at z -0.28 and loops "missed gate 2 - going back". Plus the older inconsistency below.

## NEW DIRECTION 2026-10-30 (user): forget racing; "the AI that flies the drone", done THIS WEEKEND.
No gates/orange boards, no FPV receiver (couldn't find one under $70; goggles SJ RHD430 have no AV out).
→ **Ground-camera mode**: phone/webcam on a tripod at ~hover height (0.75 m), ~2.2 m behind the take-off
spot; the drone faces AWAY from the camera; the AI finds it by its light-blue ducts and flies it through the
Arduino → TX12 trainer jack. Files: `pilot/ground_pilot.py` (GroundTracker + GroundPilot: blob tracking with
piece-merging capped at the expected size, alpha-beta filter, position→speed→tilt control, hover throttle
learned in flight, hold/box missions, lost-sight → level → land), `worlds/air65_groundcam.wbt`,
`protos/GroundCam.proto` + `controllers/ground_cam/` (tripod camera streams frames via Emitter ch 3 to the
Air65's Receiver), sim `--mode=groundcam --mission=box|hold`. Test: `tools\run_headless.ps1 -World
air65_groundcam.wbt -Mission box -Seed 7` (AIR65_DUMP=dir saves frames tagged with the true drone pixel).
**Status when stopped:** seed 7 box mission 8/8 waypoints, 98% tracking, hover learned 0.453, hold avg 20 cm,
landed. Seed 42: lands at waypoint 3 ("0.8 m from the camera": distance estimate fails high up/at the
corners). Seed 11: run didn't print a report (check log). Next: make the distance estimate robust when the
drone is above/beside camera height (width from below changes) - e.g. trust width less when far from image
center, or limit z targets; then 3/3 seeds clean.

### WEEKEND PLAN (replaces the racing phases below for now)
1. Finish ground mode in the sim: box mission 3/3 seeds (see status above).
2. Write `hardware/fly_ground.py` + launcher "7 - Fly with a ground camera": phone/webcam pick (DroidCam/Iriun
   or laptop webcam), ask lens height + tape-measured distance to the drone, CLICK the drone to learn its
   color (GroundTracker.sample_color), SPACE take off, ESC land, Q cut; hold mission first.
3. User side (in parallel): Arduino upload (launcher 2), wiring (3 equal resistors from the kit bag: one
   pin 9 → tip, two in a row tip → GND; AUX cable stereo → tie ring+sleeve to GND, or a 3.5 mm breakout),
   TX12 trainer (Master/Jack, :=, SF1 SD↓ Trainer Sticks), stick test props off (launcher 5).
4. Betaflight with Claude: `diff all` backup, angle mode, angle limit 45, linear rates / yaw 300, failsafe drop.
5. Props-off dry run of fly_ground, then first real hover over a soft floor (thumb on SD).
6. Rebuild the hookup-guide artifact (https://claude.ai/artifact/Qq4mzndwUJxMankiEUgL2K) for the
   ground-camera setup (user asked: "rebuild the plan as well the artifact").

### Air65 3D model rebuild (user: "looks nothing like the Air65") - IN PROGRESS
`tools/make_air65_meshes.py` generates protos/meshes/air65_ducts.obj, air65_canopy.obj, air65_plate.obj
(rounded ducts with lip, spokes, bumper ring, feet, bridges; clear canopy hoops/spine/rails). NOT wired into
protos/Air65.proto yet: replace the primitive duct/canopy/plate shapes with Shape { geometry Mesh { url
"meshes/air65_ducts.obj" } } using the same appearances, keep physics/boundingObject, take a snapshot
(AIR65_SNAPSHOT) to check. Re-check ground tracking after (duct look changes the color/size the camera sees).

## UPDATE 2026-10-30: Phase 0 + Phase 1 DONE
Fixes: HOVER_GUESS 0.45 + straight-up takeoff that settles at gate-1 height (TAKEOFF_CLIMB); a gate only counts
if seen within SEEN_CLOSE 1.8 m; search height = lowest mapped gate + 0.5 but never below the gate just passed;
hold height for CLEAR_AFTER 1.3 m past a gate (table); MAX_RETRIES 3 then land.
**Exploration lap: seeds 7/11/42 all 7/7 clean, 0 contacts, ~26 s laps.**
3-lap run: lap 2 clean on 11 and 42 (14.6 / 15.4 s); seed 7 clipped gate 6's frame at the end of lap 2 and
crashed; lap 3 not clean on 11 (lost sight of gate 5) or 42 (missed gate 1 per referee, pilot thought it passed).
→ **Next: Phase 2** (race laps: line-up into gate 6 / corners at speed, lap-3 speeds, relocalize).

## PHASE PLAN (resume here, in order; each phase ends with a headless check before moving on)

### Phase 0: Get back to a passing baseline (do first)
1. Takeoff: set `HOVER_GUESS` ~0.45 **and** make takeoff robust to a wrong guess: limit climb speed in TAKEOFF
   (target vertical speed ~0.5 m/s, not an acceleration), keep the vision z-update active during takeoff, and
   don't switch to FLY until the estimate has seen gate 1 for a few frames while airborne.
2. Never declare a gate passed unless it was seen within ~1.5 m on this approach (prevents "passed" while
   flying over it). If the estimate says passed but it never got close, treat as a miss → re-approach.
3. Exploration: re-check the search rules added last (stop + climb to last-gate + 0.5 m before turning,
   nearest-first, SPOT_RANGE 5.5 m). Gate 2 must be found straight ahead after gate 1 (it worked before
   these rules). Keep what fixed the table gate (search height) but take the first good candidate in view.
4. Pass criteria: seed 7 one lap = 7/7 referee PASS, then seeds 11 and 42.

### Phase 1: Exploration lap reliable
- 1 lap × seeds 7/11/42 (then 5 more seeds) all clean, including table gate 4. Trace `sees=` while scanning.
- Fix map height drift: when a gate is found far away (>4 m), re-anchor its position from the first close
  (<2.5 m) sightings before committing to it.

### Phase 2: Race laps reliable and faster
- Corner line-up: aim for a pre-gate point 0.8 m in front of the next gate when the approach angle is >30°,
  and pick the approach speed from the turn angle. Goal: no frame clips (they spin the whoop ~1500°/s).
- Fix LOST/relocalize loops (currently color + NIS matching); add "slow down if no gate seen for 1 s".
- 3 laps × 3 seeds clean, lap 2-3 times ~13 s; then 5 laps.

### Phase 3: GUI and realtime check
- Run "1 - Watch the AI fly (simulator).bat" and confirm the HUD, the "what the AI sees" window, and that
  realtime speed holds on the laptop (1 kHz Python loop). If slow: FC at 500 Hz, camera window every 3rd frame.

### Phase 4: Match the sim to the user's real drone
- Ask: Racing (27000KV) or Freestyle (23000KV)? Set thrust/props accordingly (Freestyle = HQ 31 mm props).
- Camera tilt the user actually runs; real video delay (measure with a stopwatch on screen) → VIDEO_DELAY.
- Gate colors: tune GATE_CLASSES from real snapshots of the user's foam board (video_check `s` key).

### Phase 5: Real hardware bring-up (as parts arrive)
- Arduino sketch uploaded? (user was about to). Then mono 3.5 mm wiring, TX12 trainer setup, stick test props off.
- USB 5.8 GHz UVC receiver → video check → camera calibration.
- Add a **"hover in front of gate 1" first-flight mode** to fly_real.py (safer than a full race), props-off
  dry run first, then real hover tests, then one gate, then the course.

### Phase 6: Nimbus-style modes (user interest)
- Hold position in front of a gate/marker; follow a colored object / person (OpenCV tracker); orbit.
