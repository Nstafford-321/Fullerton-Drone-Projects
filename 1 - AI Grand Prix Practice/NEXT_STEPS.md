# RESUME HERE - 2026-11-17 late: read `C:\Users\nicho\Projects\AI Grand Prix Practice - Dev Work\START HERE.md`
Dev copies moved there: "1 - fixes in progress" (was AIGP race fix; + Split-S look-at: seed 12 now 10/10, seed 10
9/10, seeds 2 and 6 crash hitting gate 11 TOP on approach -> not promoted), "2 - AIGP qualifier spec", archive.
# (older) 2026-11-17 (usage limit hit mid-campaign)
In project + Desktop copy: OpenCV <4.11 fallback (gate_detector.four_corners), version print at start + in Start Race.bat.
Campaign (tools_campaign.ps1, full 10-lap races): GUI-like seed 7 with skill memory 4/4 finished. Fresh seeds:
finish 2,4,5,7,8,11,15,17; FAIL 6 (lap 2, gate 7/8 after helix), 10 (lap 8, Split-S bottom), 12 (lap 2, Split-S top),
13 (lap 2, helix bottom). Seeds 18,20,42,3 not run. All failures = blind spots (helix orbit, Split-S loop, gate 7
after helix): est drifts 0.5-1 m with no gate in view.
Fix copy `C:\Users\nicho\Projects\AIGP race fix`: FEEDFORWARD_MARGIN cap + helix_look_yaw (only while gate ahead).
fix3 result: seeds 7, 4 finish; 6 and 2 now crash at the Split-S -> NOT promoted. Next: Split-S blind loop
(look-at / slower), then re-run all seeds with the fix copy vs the project.
# (older) saved 2026-11-06 night
Project = verified version: full 10-lap race on the default seed 10/10 valid, 0 contacts, 26.6 -> 24.3 s laps.
Professor folder + zip REBUILT on the Desktop 11/06 from it (68 KB, copyright in every file, test-flown 1 lap).
Tried tonight in `...\AI Grand Prix Practice - gates step` (copy of the verified version + ONLY the AIGP orange
gates, no edge strips, detector one orange class, hole size calibrated 1.45 m): 4/21 clean -> NOT promoted.
Why: the current course alternates blue/orange gates in the slalom, which lets color separate overlapping gates;
all-orange (real AIGP) merges the gate behind with the one in front -> SKIPPED gates on 11 seeds. Next: the ring
check the VQ2 team used (hole > 20% of outline, reprojection < 4 px, view angle < 65 deg) and then a learned
8-corner detector (YOLOv8n-pose, needs PyTorch) - that is what lets all-orange gates work. (gate_detector.py in the
gates-step copy has a literal "\r\n" in a comment from a PowerShell edit - clean it.)
# (older) paused 2026-11-05 night (user switched projects)
Diagnosis so far (dev copy): the failsafe tripped because the filter only takes gate fixes within VISION_MAX_RANGE
(22 m); with the 90 deg spec camera, the known gates are 30-40 m away while scanning, so it ran on the IMU alone for
8-13 s and its uncertainty hit 11 m (true error 1.7 m). The 400 s stuck landing came AFTER the failsafe (blind
hovering) - LAND_MAX_TIME now fixes that. Was testing far fixes: RACE_VISION_RANGE=40 (env var, no code change):
seed 8 got further (7/18 gates, no failsafe) but crashed at 121 s heading for gate 7; seeds 7 and 5 not run yet.
Resume: run `tools_sweep.ps1 -Project "C:\Users\nicho\Projects\AI Grand Prix Practice - AIGP spec dev" -Seeds 8,7,5`
with $env:RACE_VISION_RANGE="40", look at the seed 8 crash, then all 21.
# (older) 2026-11-05 late
**RULE: never develop in this folder again - the Desktop shortcut runs it.** This folder is back to the VERIFIED
version (= professor copy code, 16/21 clean lap 1, skill memory). The AIGP-spec work lives in
`C:\Users\nicho\Projects\AI Grand Prix Practice - AIGP spec dev` (test it with `tools_sweep.ps1 -Project "<dev path>"`).
Promote it here only when it beats 16/21 on all 21 seeds with nothing newly failing.
Spec version status: partial sweep 0/9 clean. Problems: slalom misses (7/9), failsafe fires while the real error is
only ~1 m (position_sigma overestimates), and after a failsafe the estimate keeps drifting so touchdown is never
detected (user saw it hover-land for 400 s until the battery hit 0) -> LAND_MAX_TIME 25 s disarm added in dev.
Next in dev: find why the EKF attitude diverged (suspect update_gate_on_floor applied on EVERY update = overconfident;
try once per gate per second or only when added), FC-style attitude estimate (gyro+accel, like Betaflight) for the
failsafe landing, then IMU 200 Hz, CTBR split, ring check, learned detector.
# (older) saved 2026-11-05 evening
**AIGP SPEC WORK IN PROGRESS** (see AIGP_SPEC_AND_TEAMS.md for the researched spec + sources). Done in code:
camera 640x360, fx=320 (90 deg), +20 deg tilt, 34 ms; all gates solid AIGP orange (RGB 249,61,11), no edge strips,
detector one orange class, hole 1.5 m; USE_BAROMETER = False; height kept by "gates stand on the floor" EKF
constraint (ekf.update_gate_on_floor, GATE_FLOOR_Z/SIGMA) -> gates map at 1.35 m exactly; seek: after an empty scan, fly
toward the far (30-40 m) gate-like sighting that best fits the course flow (best_far_sighting); search heading turns
after each empty scan (EXPLORE_SEARCH_TURNS); tether (blind search within 18 m of a known gate); geofence (ARENA_X/Y);
FAILSAFE land-in-place when position_sigma > LOST_SIGMA (12 m; also stops RETURN on a bad estimate).
The slalom tracking attempts were all reverted (worse every time). Sweep "spec6" (21 seeds) was running at save.
Still to do for the spec: IMU 200 Hz, thrust+body-rate (CTBR) interface split, ring check (hole > 20% of outline,
reprojection < 4 px, view angle < 65 deg), learned corner detector (YOLOv8n-pose, needs PyTorch), then re-tune.
# (older) saved 2026-11-05
**11/05 done:** cleanup (MultiGP gate code + files, RACE_ESTIMATOR=sim path, VIO_* constants, debug print, old logs ->
Recycle Bin; verified identical flights on seeds 5 and 7). SKILL MEMORY added: learned/flight_skills.json keeps the best
clean racing limits + push_scale + history; next run races from 97% of them (load_skills / save_skills; RACE_FRESH=1
for tests - both sweep scripts set it). Tested: run 2 faster on every racing lap than run 1 (seed 7). Copyright headers
now in every project source file. README.md now lives in the project. Professor copy + zip REBUILT 11/05 (68 KB) and
test-flown from its own folder (1 lap clean).
**Next:** slalom (retry tracking without the 34 m change, full 21 seeds), seed 19 Split-S, then a learned gate detector
(RACE_DATASET already saves frames + true pose for auto-labelled training data; needs PyTorch to train, export ONNX,
run with cv2.dnn so the professor copy still needs only numpy + opencv). Hardware split: move Webots I/O to one file.
# (older) saved 2026-11-04
**SLALOM FIX in code (being tested as sweep "slal4"):** cause = gate 9 was tracked well while flying gate 8, but spot_gates
dropped tracking within 6 m of the current gate and start_search cleared candidates; after gate 8, gate 9 stayed in view only
3 frames (< EXPLORE_CONFIRM 4) -> gate 10 got mapped as 9. Fix: spot_gates keeps tracking the gate after next ("track_only"
when close), candidates are tagged c["for"] = gate index and survive start_search. Plus EXPLORE_SPOT_RANGE 30 -> 34 m
(seed 9's scan saw the helix at 31-35 m and ignored it). Quick results: seeds 1, 9, 14, 16 all clean now.
TEMP debug print "RACE_SPOT_DEBUG" in fuse_gates - REMOVE before the professor copy.
If slal4 shows no regressions -> keep (would be 20/21; seed 19 Split-S left).
**FINAL 11/04: slal4 (slalom tracking + 34 m) was WORSE: new failures 6, 10, 12, 13 (crashes heading for gate 7), plus 1 and
14 failing -> REVERTED. The code is back to the gate-12-fix version (g12b, verified 16/21).** The slalom attempt is kept in
backups\race_controller_2026-11-04_slalom.py. Next try: the slalom tracking WITHOUT the 34 m change (slal2 fixed 1, 14, 16
on its own but crashed seed 9 at the helix), run all 21 seeds. TEMP RACE_SPOT_DEBUG print is still in fuse_gates.
(older) slal4 partial: seed 1 now SKIPS one gate (17/18, lap invalid) - it was clean with the slalom fix BEFORE the
34 m range change (slal2), so the 34 m range likely hurt seed 1. Seed 2 clean. Read the rest of runs\slal4-*.txt (session
scratchpad) or rerun `tools_sweep.ps1 -Seeds 1,...,20,42 -Tag slal4`. Check which gate seed 1 skips; if the 34 m range is the
cause, try 32 m or use far (30-34 m) sightings only to pick the search direction after a scan. Backup of today's code:
backups\race_controller_2026-11-04_slalom.py.
**GATE 12 FIX in code (refine_facing, FACING_FLIP_VOTES = 3):** while exploring toward a single gate with an untrusted facing
(first 10 close checks), the way through is re-chosen "away from where the drone is" (skip edge-on |dot|<0.25 or < 3 m);
3 readings in a row that disagree -> flip normal, re-plan, reset prev_s. Cause: gates 12/13 in a line, seen nearly side-on
after the Split-S -> facing 141 vs true -90 -> flew it backwards.
**g12b RESULT: 16/21 clean lap 1 (was 14), no regressions. KEPT.** Still failing: slalom 1, 9, 14, 16 (gate 7/9 miss, count slips,
then 11 top) and 19 (14 contacts at 11 top). Seed 14 also crashes on the way home after giving up.
**NEXT:** slalom (visual-lock final approach: steer on the live detection of the target gate in the last 10-15 m), then seed 19.
**State of the code now:** original laps + safe RETURN (5.5 m, climb straight up) + two untested additions:
(1) referee re-fly rules: a missed gate is NOT skipped; the drone may come back and fly it (a clean re-fly clears the miss);
    flying through the NEXT gate first logs "Gate X SKIPPED". (2) exploration pass check: counts a gate as passed only if it crossed
    within 1.1 m of the opening's center by its own estimate (EXPLORE_PASS_HALF); otherwise prints "missed ... coming back to fly it" and re-approaches.
The 11/04 "commit2" sweep of these was INVALID: a revert glued EXPLORE_LINEUP_MIN onto a comment line -> NameError at launch on every seed. Fixed 11/04.
**commit2 RESULT 2026-11-04: 14/21 clean = same as baseline, SAME failing seeds (1,3,5,9,14,16,19). KEPT (referee is more realistic).**
Failures by cause: gate 12 bad far facing -> 3 m miss (3,5); slalom 7-9 count slip (1,9,14,16); seed 19 hit something 14x near 11 top.
Seeds 3 and 14 also crash on the way home AFTER giving up (RETURN from a give-up spot still clips something - check).
**(done) was:** rerun `tools_sweep.ps1 -Seeds 1,2,...,20,42 -Tag commit2` (do NOT edit code while it runs). Keep the additions only if >= 14/21 clean lap-1; else revert them.
Also tried and REMOVED 11/04: nose-on-gate yaw during approach (EXPLORE_LOOK_HANDOVER) -> 5/21, crashes in the slalom.
**Still owed to the user:** a written comparison of our stack vs the pasted "Jetson/stereo/MPCC" engineer plan, with AIGP research links
(AIGP = one wide FPV camera + IMU, no stereo/lidar, Python, no map; A2RL paper arXiv 2512.20475 = YOLO gate corners + VIO + PnP drift fix + NMPC;
Swift Nature 2023 = VIO + corner net + Kalman + RL with a keep-gate-in-view reward). Our barometer is NOT on the AIGP sensor list.
Then: visual-lock final approach (below), cleanup to Recycle Bin (MULTIGP_RACE_NOTES.md, worlds\multigp_race.wbt + .wbproj, protos\MultiGPGate.proto,
worlds\.air65_practice.wbproj, RACE_ESTIMATOR=sim path, MultiGPGate support in load_gates), 10-lap runs, refresh professor copy + zip.

# OLDER: saved 2026-10-31, reliability work
User report: the race is inconsistent - "misses one, goes back and crashes into the side". The "10x3 clean" result below
covered only seeds 7/11/42; every logged run on this PC is seed 7 replaying identically. Not reliable yet.
**Testing:** Windows Smart App Control blocks webots.exe. User approved webotsw.exe (stop if that gets blocked; never change the setting).
PowerShell Start-Process webotsw.exe with --batch --mode=fast --no-rendering --stdout --stderr --minimize <world>,
-RedirectStandardOutput/-RedirectStandardError, env RACE_AUTOQUIT=1 RACE_LAPS=1 RACE_SEED=n.
**Baseline:** 20-seed lap-1 sweep (1,2,4-20,42) was started before this save; outputs may be in the session scratchpad crashcheck\s<seed>.txt. Rerun if lost.
**Baseline finished 2026-10-31 (RAW line counts, not checked yet; PASS/MISS/CRASH may include report lines):** crash lines on seeds 1,6,10,11,14,16,17,18,42; few passes on 5,9,14,16,19; timeouts on 7,13,20. Seeds 7/11/42 look worse than the earlier clean runs (also seed 7 in the GUI), so FIRST check whether RACE_LAPS=1 or the changed gate_detector.py (10/29) explains it. Logs: session scratchpad crashcheck\s<seed>.txt.
**UPDATE 2026-11-03 late - code REVERTED to the original laps; only the safer trip home is kept** (RETURN_ALTITUDE 5.5 m, straight-up climb).
Verified: seeds 6,10,11,17,18,42,7 now land instead of crashing on the way home. Lap behavior is identical to the original (14/21 clean exploration laps).
The changes (b)-(e) above were all REMOVED: in full 21-seed runs they made it 10/21 (blend + occlusion + tilt) and 5/21 (+ slowdown).
RULED OUT: slowing near gates (the 30 deg uptilt camera loses close gates off the bottom); notched-hole detection as built
(in the slalom it picks the gate behind -> the count slips; truncated holes map gates 0.8 m low).
USER WANTS: "seek, find and commit like the Anduril AI Grand Prix - not fly around missing gates".
NEXT (agreed direction): camera-steered final approach ("visual lock"). In the last 10-15 m, steer on the live detection of THAT gate
(bearing to its center in the image + its close-up measured facing), not the map path. Commit only once locked on.
Keep the map for finding gates and for the racing laps. Test every change on all 21 seeds (project tools_sweep.ps1 -Seeds 1,2,...,20,42 -Tag x; writes runs\<tag>-<seed>.txt; about 20 min).
Seed 1 safe run ended early at 60 s (log cut, cause unknown, trajectory matched the original) - rerun it.
**Status 2026-11-03 evening (code CHANGED, not yet better overall):** the baseline lap-1 failures were 1,3,5,9,14,16,19 (14/21 clean). The crash on the way home after lap 1 was a test artifact of RACE_LAPS=1.
Changes now in the code:
(a) RETURN_ALTITUDE 3.0 -> 5.5 m, plus a straight-up climb before flying home. Clearly good: no more frame hits on the way home.
(b) refine_facing flips a backwards far-away facing for the gate being explored toward (not double-gate bottoms).
(c) approach_path blends from straight-at-gate (at 20 m) to the gate's facing (at 10 m) while the facing is untrusted.
(d) gate_detector accepts notched (partly occluded) openings: MIN_SOLIDITY_OCCLUDED 0.6, edge_support >= 0.6. This fixed the slalom on 1,16,14,19,9.
(e) fuse_gates drops occluded sightings that measure tilted > 15 deg (OCCLUDED_MAX_TILT): notched holes gave gates mapped 0.8 m low.
Result: about 12/22 clean; it flips which seeds fail. Weak spots: oblique 6-top entry (+0.45 m) -> helix clip; gate 12 after a scan; gate 15/1 count off by one; slalom.
Proposed next: a cautious exploration lap - fly to a look point about 8 m in front of each new gate, slow, measure it up close, then commit (and slower through the slalom).
Test tool: scratchpad sweep.ps1 -Seeds ... -Tag x, 21 seeds 1-20 + 42.
**Cause found (seed 3, not yet fixed):** after a scan, gate 12 was spotted from 18.3 m at an oblique angle, measured facing 141 deg (true axis +-90).
spot_gates chose the through-direction sign from that bad facing. refine_facing keeps the existing sign, so it converged to +90 instead of -90.
The drone missed gate 12 by 3 m (MISS), circled round, went through backwards, searched north and gave up after 5 scans.
**Planned fix (race_controller.py):**
1. refine_facing, for the gate currently being explored toward (not the second opening of a double gate): until FACING_TRUSTED, snap to the first close-up
   measurement, pick the sign so the normal points away from the drone, skip edge-on views (|dot| < 0.35). Do not re-sign after it has overshot the plane.
2. approach_path: while the facing is untrusted and range > FACING_REFINE_RANGE, fly straight at the gate instead of curving along the unreliable normal.
3. Note: refine_facing only runs when own_map is true at line 1490 - confirm it is true while exploring.
Then: rerun all seeds, look at any other failures (especially crashes after a miss), run 10-lap races on them, refresh the professor copy + zip.
# AI Grand Prix Practice — plan of attack (resume Tuesday 2026-10-27)

## AUTONOMY ROADMAP (user goal 2026-10-27): "truly autonomous", code that could go on a real drone
Show the professor the drone perceives, estimates and learns on its own like an A2RL / DCL / Anduril AI Grand
Prix entry (user's team reached qualifier 2). Rule of thumb: the flight stack may only use what a real drone
has - IMU (gyro + accelerometer), one FPV camera, a rough track map, its own clock. Supervisor "truth" is
allowed ONLY for scoring/logging and the Webots-only aerodynamics.
- **A. Perception - DONE 2026-10-27** `controllers/race_controller/gate_detector.py` (pure OpenCV, runs on a Jetson):
  HSV panel segmentation -> hole contours -> 4 corners (approxPolyN + cornerSubPix) -> PnP (IPPE_SQUARE, 1.6 m hole)
  -> gate center + normal in the body frame. Camera now 640x480 @ 32 ms, pitched up **30 deg** (user OK'd 25-35;
  beat 45 deg: 61% vs 53% frames with a gate). Offline scoring (scratchpad eval_detector.py on RACE_DATASET
  recordings): direction 0.3 deg, position 8-13 cm within 10 m, ~2% at 10-20 m, ~7% at 20-40 m; ~2 ms/frame.
- **B. Live vision in the race - DONE 2026-10-27**: detector on every frame (`run_vision`), Display "vision" (400x300,
  FPV + green gate boxes) shown top-right via .wbproj `vision;1;1.2;1;0` (camera overlay set to 0) + registry
  View3d hideAllDisplayOverlays=false; "vision:" column in the status line; VISION section in the RACE REPORT.
  1 lap: 852 frames, 59% with a gate, every gate detected, 7-11 cm within 10 m. Flight still uses truth+noise.
- **C. State estimation - DONE 2026-10-27** (`ekf.py`, default; `RACE_ESTIMATOR=sim` = old stand-in). Flight now uses
  only accelerometer (0.3 m/s^2 noise + random bias) + InertialUnit attitude + gate detections + map. Pad = known
  position + zero velocity; vision fused only airborne, <=15 m, facing check (35 deg), 32 ms latency (p_ref).
  Range calibration in gate_detector (RANGE_GAIN beyond 12 m). Learning/return/landing use the estimate.
  2 laps seed 7: est err avg 7.1 cm, worst 38 cm (IMU-only ~4 s in helix/Split-S).
  **10 laps x seeds 7/11/42 on the EKF: all 171/171, 0 contacts, landed, ~19.5% battery left; laps 26.2 -> ~23.8-24.0 s
  (faster than with the old stand-in); est err avg 8.9-9.6 cm, worst 50-73 cm (IMU-only stretches up to ~6 s).**
  Next: test the Desktop "Professor Copy" from its own folder; graceful start without numpy/OpenCV. Open: IMU drift during the helix
  (~6 -> 29 cm in 4 s) - check accelerometer lever arm (CoM z 0.015) and attitude source; yaw from InertialUnit is
  truth-like (real AHRS yaw drifts) - add yaw error state + gate-normal yaw updates.
  (Original plan:) replace `estimate_state()` (truth + noise) with an error-state EKF:
  IMU propagation at 500 Hz (accelerometer + gyro, with bias states), vision updates from each gate detection
  (bearing-heavy: range noise grows with distance), map = surveyed gate positions with noise. Start at the pad.
  Gate data association by predicted position. Report estimate vs truth (already have "est err").
- **C2. Attitude from the gyro - DONE 2026-10-27 (afternoon)**: `ekf.py` is now a 15-state error-state KF
  (p, v, attitude, accel bias, gyro bias). Gyro + accel modeled on ICM-42688-P x10 for vibration (ACCEL_NOISE 0.11,
  GYRO_NOISE 0.0055 per 500 Hz sample; gyro bias sigma 0.6 deg/s). Pad: position + zero velocity + gyro-at-rest.
  Gate update = body-frame center (H_p = -R^T, H_theta = R^T [G-p]x), center-only gating for association; facing
  update optional (RACE_EKF_FACING=1, off: planar-pose ambiguity twisted heading 9 deg). Control (fly, yaw) uses
  ekf.R and gyro - b_g; truth only for aero, crash/referee, scoring, dataset. 2 laps seed 7 clean: tilt 0.17 deg avg,
  heading 0.15 deg avg, pos 10.3 cm avg, worst ~45-65 cm (end of hard braking zones, Split-S, camera on ceiling).
  Pessimistic noise (0.3 / 0.02) crashed lap 2 in the Split-S. First 10x3: seeds 7/42 clean, seed 11 crashed lap 3
  at gate 3 (braking-zone drift 30-50 cm) -> Accelerometer moved to CoM (translation 0 0 0.015 in the proto):
  seed 11 3 laps clean, braking drift ~20-40 cm. Then 10x3 failed again (seed 7 lap 4, seed 11 lap 6, both from the
  Split-S: no gate usable up close -> vertical IMU drift 40-60 cm). Added BAROMETER (50 Hz, zeroed on pad, noise
  0.08 m, drift walk, unknown speed^2 error ~1.6 m at 90 mph; filter sigma grows with v_est^2) -> Split-S 3-7 cm.
  Seed 11 then crashed lap 3 at gate 3: heading drift up to 3 deg x 2 g horizontal thrust = 0.6 m sideways. Added gate
  FACING update only within 7 m (FACING_MAX_RANGE; sigma 0.05+0.01 d rad). **FINAL 10x3: all clean, 171/171,
  landed, ~19% battery, laps 26.3 -> 24.2-24.5 s; pos err avg 11-13 cm (worst 62-75 cm), tilt 0.2 deg, heading
  0.14 deg avg.** Possible next: drag/velocity aiding, uncertainty-aware margins/speed (EKF P), map learning (E). Ideas if 10 laps fail: drag-aided velocity
  (accelerometer x/y ~ -drag * v_body), slow down when no gate fused for >1.5 s (D's safe mode).
- **D. Fly on the estimate only**: guidance/control read only the EKF; outlier rejection; keep a slower
  "safe mode" when no gate has been seen for >1 s. Show it stays clean for 10 laps x 3 seeds.
- **E1. Map learning - DONE 2026-10-27 (evening)**: Gate.true_center (referee/scoring only) vs Gate.center (drone's
  map, committed each lap) vs live map (EKF landmarks). ekf.py = EKF-SLAM: 15 + 3 x 15 states (one landmark per
  physical gate; openings = landmark + known offset). Default map error MAP_ERROR (0.15 h, 0.05 v) m; RACE_MAP_ERROR
  scales (2.7 = +-0.4 m: sighting lap OK, map -> ~15 cm, but lap 2 crashed in 2/2 seeds - needs slower sighting
  laps until map sigma settles). Guidance map_shift() blends to the live gate within 15 m (5 m after); commit_map()
  at lap end -> apex line rebuilt. Also: speed plan now forward-accel limited (ACCEL_LIMIT) - fixed gate-13 balloon
  (sprint-then-brake flip); VISION_MAX_RANGE 22 m (RACE_VISION_RANGE) to see gate 3 after the braking zone.
  Tried + REMOVED: "gentle braking within 10 m of a gate" (made the camera miss gates -> est err 25 cm, crashes).
  **10x3 all clean** (171/171, landed, ~20% batt, laps 26 -> 23.7-24.4 s; map 17 -> 9-12 cm after lap 1, creeps to
  12-15 cm by lap 10; pos est avg 13-19 cm). Next (optional): map anchoring (known gate height/floor),
  uncertainty-aware speed (slower when EKF sigma big).
  USER DECISION 2026-10-27: NO unknown-track mode and NO second course / track switching - stick with this one
  race (tried mapping laps for +-0.4 m maps: estimate fell apart, code removed). Keep it shareable.
- **Telemetry - DONE 2026-10-27 night**: STATE: lines, 3 status lines/s (status; position + waypoint steered at +
  next gate; own attitude/g/rpm/sigma/vision), per-gate "drone's own view", per-lap TELEMETRY, WAYPOINTS table at
  start + learned waypoints in the report, flight recorder logs/flight_*.csv (20 Hz, 43 cols, keep newest 5).
- **ANSWERED 2026-10-27 night: ZERO course knowledge** ("it shouldn't know the course at all, it searches and
  finds the gates and continues learning... no known waypoints - Anduril AI Grand Prix"). PLAN (in progress):
  lap 1 = EXPLORE (search -> discover gate from camera -> add EKF landmark -> local path through it -> next;
  scan by flying on then hover+yaw; loop closes on gate 1), then build the racing line on its OWN map and race/learn
  as before. Allowed prior = race rules only: gate count + order, double gate = top then bottom, gate 6 helix
  right, gate 11 Split-S, standard gate size. Referee keeps true gates.
- **EXPLORATION DONE (2026-10-28 ~13:30, automatic resume run): 10 laps x seeds 7/11/42 ALL CLEAN on an unknown
  course** - 171/171 gates, 0 contacts, landed with ~21% battery. Laps: explore 80.9-83.5 s, sighting ~37 s, then
  26.6-26.9 -> 24.2-24.3 s (as fast as the old surveyed-map version). Notes + professor copy/zip refreshed and
  test-run from the zip (3 laps, identical). Fixes this run (details in AI_GRAND_PRIX_PRACTICE_NOTES.md
  "Exploration"): (1) EKF covariance re-symmetrized after every update - rounding asymmetry was amplified until P
  went indefinite (the old "crash at gate 5" was a 900 m EKF jump, not guidance); (2) spot_gates tracks all
  candidates, confirms only the NEAREST (slalom); (3) EXPLORE_KNOWN_RADIUS 5 m; (4) stuck detector ignores scans;
  (5) remap_to_next(): nearer new gate on the way -> the far one was the next-but-one; (6) facing check in
  association only after FACING_TRUSTED close-up checks; refine gain 0.2 / range 10 m; (7) new-gate height must be
  standard +-0.8 m; nose weave +-35 deg while searching; (8) approach line-up point only when < 1.5 m in front;
  (9) SIGHTING_LIMITS (16 m/s, 7, 8) for the first lap on its own map, then START_LIMITS; (10) facing->heading EKF
  update off for the whole race on its own map (own_map), facings keep refining up close; (11) RELOCALIZE: >=12
  rejected sightings of known gates in 1 s with no accepted fix (not while exploring) -> ekf.widen(1.5 m, 0.5 m/s)
  (fixed seed 7 drifting 500 m on the way home after braking from 90 mph).
  Possible next: absolute est error vs truth is 0.7-2 m avg (own map frame drifts; relative is good) - fine for
  racing, but anchoring (known gate height/floor, loop-closure smoothing of the map) would make the TRACK MAP
  look better; lap-3 mode label says "attack" if a sighting lap had to be repeated; try a second unknown layout.
- (history) **EXPLORATION BUILD STATUS (2026-10-28 ~00:30) - IN PROGRESS, code is mid-change (race NOT working yet):**
  DONE in code: Gate split (true_* = referee, center/normal/lateral = drone, None until found; set_found());
  load_gates gives NO positions (exploring=True); ekf.add_gate() (landmark init with proper Jacobian/covariance);
  fuse_gates matches only found gates, passes unknown sightings to spot_gates(); explorer = start_search /
  blocked_ahead / spot_gates (rules: top opening z>2.5 when a double gate is expected; 4-frame confirm) /
  discover / approach_path (Hermite) / follow_path / passed_opening (helix orbit or split_s path for double gates;
  loop closure on gate 1) / finish_exploration (optimize_apex on own map) / scan (hover+yaw) / explore_failed.
  lap_mode: lap1 "explore", lap2 sighting, then attack. Report: TRACK MAP "first spotted -> learned -> vs real".
  FIRST TEST (seed 7): spotted+mapped gates 1,2,3 and flew 1,2 PASS; but est err grew 10 -> 166 cm by gate 3
  during slow search/approach (5 m/s), gate 3 mapped 1.6 m off from 29 m; drone "passed" gate 3 by its own
  estimate but referee shows no PASS. NEXT: debug relative (drone-vs-gate) error growth in slow flight - check
  landmark init cov / far-range (29 m) init with big range error, limit EXPLORE_SPOT_RANGE or re-init when closer;
  check velocity drift at 5 m/s (baro trusted, horizontal free); maybe only approach when gate < 15 m.
  Scratch log: scratchpad explore1.txt.
  UPDATE ~01:10: fixed (1) search-stop next to the gate just passed (blocked_ahead now skips that gate, uses
  travel direction, only after EXPLORE_EXIT m), (2) search direction = actual flight direction (EKF velocity),
  (3) refine_facing(): close-range (<8 m) sightings blend into the mapped facing, and the EKF facing->heading update
  is OFF while exploring (it created a heading<->facing feedback loop: 5 m drift + crash). LATEST TEST (seed 7):
  gates 1,2,3,4 PASS (2-16 cm off-center), gate 5 spotted at 10.5 m right after gate 4, then at ~30 s the drone
  climbed to 7 m and flipped (CRASH at 84,15,7.1) while approaching gate 5. NEXT: trace 27.5-30.5 s
  (RACE_TRACE=1, RACE_LAPS=1): likely the approach_path from just past gate 4 to gate 5 (Hermite with pre-point
  when ahead<4 m, or a bad v_des/yaw), or EKF divergence. Absolute est err grows ~40 cm/s on long searches
  (velocity unobservable when no gate <22 m) - relative accuracy is what matters and has been good.
- (old) **OPEN QUESTION for the user (asked at bedtime 2026-10-27):** user said "it doesn't know the course prior to the
  start". Today it gets the gate ORDER + rough positions (~15 cm) - like A2RL/Swift/MonoRace track maps - and learns
  real positions, line, speeds, braking. True zero-knowledge (search for each next gate by camera) = big new
  capability (exploration); the +-0.4 m attempt crashed. Ask: keep rough gate list (honestly labelled) or build
  exploration?
- **E. Learning on top**: keep lap-to-lap learning; add map learning (refine each gate's position from detections
  every lap - SLAM-lite) and learn a per-gate detection-confidence.
- **F. Sim-to-real packaging**: split the controller into perception / estimation / planning / control modules with a
  hardware interface (Webots now; MAVLink/MSP to Betaflight + a USB/CSI camera on a Jetson later); camera calibration
  script (checkerboard); notes on what changes on real hardware (lens distortion, motion blur, lighting, latency).
- **B+ Perception view - DONE 2026-10-27** (matches what real AI racers show, per the user's research notes):
  yellow gate edges (segmentation mask -> Canny), green openings + range, red corner dots (PnP inputs), BLUE
  predicted next gate projected from map + state estimate, "LOCKED" when a detection lands in it (data association).
  1 lap: next gate in picture 537 frames, locked 71%. Vision exceptions are caught (frame dropped, flight continues)
  after a cornerSubPix border crash in the GUI; fuzz test (scratchpad fuzz_detector.py) 12,600 frames, 0 exceptions.
- **G. Learned components (research-scale)**: (1) small CNN gate-corner detector (MonoRace / Swift style) trained on
  auto-labelled sim frames (we already record frames + true poses with RACE_DATASET, so labels are free);
  (2) reinforcement-learning policy mapping state -> motor commands ("direct-to-motor", MonoRace/Swift) trained in
  a fast Python copy of our quad model, then flown here against the classical cascade.
- Later: depth/stereo camera option for comparison; true 100 mph with better brake-flip control.

## UPDATE 2026-10-27: Split-S DONE (gate 11), floor + markings, FPV locked
- Gate 11 double gate moved to (-20, 31.5), `maneuver "splitS"`: top -> half loop down (2.1 m) -> back out the
  bottom the other way. Gates 12-14 rerouted: tight right out of the Split-S, -y straight at x=-16, 12 m left-hander.
- Controller: `split_s()` path, reversed bottom gate, SPLIT_S_SPEED 2.5 m/s inside 3 m of the openings,
  SPLIT_S_EXIT_ACCEL 8 m/s^2 for 12 m after, YAW_SLEW 6 rad/s (the 180 deg nose flip tumbled it), RACE_LAPS env overrides.
- Seeds 7/11/42, 10 laps: 171/171, 0 contacts, landed, ~18% battery left; laps ~26.1 -> ~24.2 s; 93.8 mph.
- Floor: RoughConcrete 300x160 centered (gate 4 hung off the old 200x200 floor) + `protos/TrackMarkings.proto`.
- FPV: `.ai_grand_prix_practice.wbproj` is READ-ONLY so Webots can't switch the camera overlay off on quit.
- Still open: true 100 mph (brake-flip / altitude-priority control or MPC), gate detection from the FPV camera,
  faster Split-S (needs a taller double gate or better vertical control).

## UPDATE 2026-10-25: 10 laps on a 6S 2200 mAh pack DONE
- Drone 1.00 kg (+100 g), inertia 0.0058/0.0059/0.0099, thrust-to-weight 10.6; `CAPACITY_AH 2.2`, reserve 15%,
  world `--laps=10`, `RACE_TIMEOUT 420`.
- Seeds 7/11/42: 171/171 gates, 0 contacts, landed; laps ~22.9 -> ~20.9-21.2 s; 93.7 mph; ~8%/lap, ~18% left.
- Test-script note: the lap-time regex only catches single-digit laps (misses "LAP 10").

## STATUS 2026-10-25 END OF SESSION: Phases 0-5 DONE
- `worlds/ai_grand_prix_practice.wbt` is the main world; Desktop shortcuts **Start AI Grand Prix Practice** and
  **Start MultiGP Race** both open it. Verified on screen: FPV top-right, HUD bottom-left, states, mph.
- Final layout (36 m braking zone before the sweeper): seeds 7/11/42 all clean, 103/103, laps ~22.9 -> ~21.1 s,
  93 mph top (spec caps v 41.6 m/s, turn/brake 22 m/s^2, crest 0.4 g held).
- Console states ARMING/COUNTDOWN/LAUNCH/RACE/RETURN/LANDING/LANDED + "est err" column + estimate stats in report.
- Notes: `AI_GRAND_PRIX_PRACTICE_NOTES.md` (Desktop folder README.md).
- Still open: Split-S maneuver, true 100 mph (needs better
  braking-flip control: altitude-priority thrust / MPC), gate detection from the FPV camera.

## PROGRESS 2026-10-25 (resumed early)
- DONE Phase 0: race pauses + controller exits after landing & report; `--laps=N` in controllerArgs (6 default;
  10 laps won't fit the 1500 mAh pack at ~10%/lap - user to decide pack size); FPV overlay fixed (per-world
  .wbproj had camera off; headless tests rewrite .wbproj - re-apply `camera;1;1.5;1;0` after tests); HUD bigger.
- DONE Phase 1: 100 mph sweeper crash fixed (brake cap 26, narrow-gate slowdown) - MultiGP world seeds 7/11/42 clean.
- DONE Phase 2-4 (first pass): `protos/RaceGate.proto` (a2rl / aigp / double), `worlds/ai_grand_prix_practice.wbt`
  (dark hall, 22 m braking zone, double-gate helixes at 6 and 11), titles renamed. Controller: per-gate speed learning,
  helix set-up zone with a hard 12 m/s cap, double-gate helix radius 2 m, vertical thrust headroom 0.5.
  Seed 42: CLEAN, 103/103, laps 21.92 -> 20.39 s, 96.4 mph. Seeds 7/11 were running.
- Seeds 7/11 then crashed on lap 4 at the sweeper entry: braking flip (pitch +75 -> -89 deg) balloons ~1.5 m
  once learning pushes top speed ~95 mph / braking 2.15 g. Fix being tested: caps v_max 41.6 (93 mph spec),
  brake 22, turn 22. If still failing: "altitude priority" thrust allocation (limit tilt to ~70 deg, scale
  horizontal accel down before vertical) in fly().
- TODO: Desktop shortcut -> new world (after seeds 7/11/42 clean), Phase 5 states (LAUNCH/LANDING/LANDED + state
  estimate), re-apply FPV .wbproj for the new world, notes rename, Split-S (later).

Say **"continue"** and work through the phases in order. Each phase ends with a headless test;
only move on when it is clean. The Desktop shortcut **Start MultiGP Race** opens THIS folder's world
directly and is the only way the user runs it, so never leave the working copy broken.

## Where things stand (Saturday 2026-10-24)
- Working copy (then): `Webots_Home_Projects` (world `worlds/multigp_race.wbt`, controller
  `controllers/race_controller/race_controller.py`, protos `MultiGPProSpec7`, `MultiGPGate`, `MultiGPFlag`).
- Course ~225 m, 17 race gates: 35 m front straight, 14 m A2RL sweeper (gates 3-5), two ladder helixes
  (6 and 11: top -> tight around the ladder's own side post -> bottom), esses, two left-handers home.
- Countdown 3-2-1-GO, launch off the pad, 6 laps, return high and land. Learning every lap (aim learning,
  apex search, push/back-off). Speeds in mph, 100 mph cap. Full RACE REPORT at the end. 500 Hz control.
- 100 mph setting: seeds 7 and 42 clean (96.5 / 92 mph peaks, laps ~15.8 -> ~14.0-14.5 s);
  **seed 11 crashed on lap 6 at A2RL gate 3** (sweeper entry, braking from ~92 mph).
- Headless test helper (recreate in the scratchpad if missing): run
  `webots.exe --batch --mode=fast --no-rendering --stdout --stderr --minimize <world>` in a PowerShell job with
  `RACE_AUTOQUIT=1` and `RACE_SEED=7/11/42`; count ` PASS `, ` MISS `, `Contact!`, `CRASH`, `Landing`; ~5 min per seed.

## Phase 0 — User requests added 2026-10-24 (do these early)
1. **FPV camera still doesn't show when launched from the Desktop shortcut.** Likely cause: "Overlays -> Hide All
   Camera Overlays" is a Webots *global preference*; I unticked it in a session but then force-closed Webots
   (Stop-Process), so the preference was probably never saved. Plan:
   - Launch via the shortcut, take a screenshot, open Overlays and check the "Hide All Camera Overlays" tick.
   - Untick it, then close Webots normally (File -> Quit, not a kill) so the setting is saved; relaunch from the
     shortcut and screenshot to confirm the FPV window shows.
   - If it still doesn't stick, find where Webots R2025a stores preferences (Windows registry under
     HKCU\Software\Cyberbotics, or its .ini) and set the camera-overlay option there.
   - Belt and braces: also show the FPV image ourselves in a Webots `Display` overlay fed from the camera
     (only if the camera overlay can't be made reliable), and keep the HUD bottom-left.
2. **Lap count: 6 or 10 laps, getting better every lap, then land.**
   - Make `LAPS` easy to pick (6 default, 10 option, e.g. via `controllerArgs` in the world or an env var) and show
     it in the HUD/report.
   - Battery check: at the 100 mph setting a lap uses ~11% of the 6S 1500 mAh pack, so 10 laps won't fit.
     Options to decide with the user: a bigger pack (6S 1800-2200 mAh: more mass, re-check thrust/weight), or
     keep 1500 mAh and let the low-battery rule end the race early and land (report says why).
   - Keep the "faster every lap" learning across 10 laps (push taper already makes gains smaller late).

## Phase 1 — Fix the 100 mph crash (small, do first)
- In `race_controller.py`: `LIMIT_CAPS["brake"]` 30 -> 26, and give narrow gates (A2RL, 1.5 m) extra braking room:
  in `build_racing_line`, cap the speed plan within ~6 m of any gate whose width < 1.6 m to
  `sqrt(turn * radius) * 0.9`.
- Test seeds 7, 11, 42 -> all clean before moving on.

## Phase 2 — New gates: A2RL / DCL / AI-GP style (user's photos)
New proto `protos/RaceGate.proto` (keep `MultiGPGate.proto` for the old world):
- `style "a2rl"`: square, **1.5 m inner, 2.7 m outer**, deep-blue/purple panels, white lit edge strips
  (as built now, recolor panels to the photos' royal blue + purple glow).
- `style "double"`: A2RL **double gate** — one tall panel (2.7 m wide x ~5.2 m) with two 1.5 m square openings
  stacked (bottom opening ~0.6-2.1 m, top ~3.1-4.6 m), lit edges. Flown as a helix (top -> tight around the side
  -> bottom) or as a **Split-S** (through the top one way, dive back through the bottom the opposite way).
- `style "aigp"`: AI Grand Prix look — orange frame with a white inner border, same 1.5 m / 2.7 m size.
- **No real sponsor logos/names** (A2RL, DCL, Anduril, UNICEF...). Plain panels, light strips, our own colors only.
- Controller: `Gate` reads the new proto (type name `RaceGate`); `GATE_STYLES` gets `double` levels
  (bottom/top openings) like the ladder; ladder helix code works for `double` with the post = frame edge
  (radius = inner/2 + frame width/2).

## Phase 3 — Rename to "AI Grand Prix Practice"
- New world file `worlds/ai_grand_prix_practice.wbt` (copy, then edit; keep `multigp_race.wbt` as backup).
- WorldInfo title, HUD title ("AI Grand Prix Practice | autonomous"), RACE REPORT header, notes/README title.
- Desktop: new shortcut **Start AI Grand Prix Practice** -> `--mode=realtime ...\worlds\ai_grand_prix_practice.wbt`;
  re-point the old **Start MultiGP Race** shortcut to the new world too (so whichever they click is current).
- Copy `worlds/.multigp_race.wbproj` to `worlds/.ai_grand_prix_practice.wbproj` (FPV overlay setting).

## Phase 4 — Course with the new gates (keep it LARGE and fast; user said don't shrink it)
- Same layout footprint (~95 x 35 m) or larger; swap every MultiGP arch for `a2rl`/`aigp` gates
  (opening center ~1.35 m instead of 0.91 m).
- Gate 6 and 11 ladders -> `double` gates: one helix (top -> around -> bottom) and one **Split-S** like the real
  A2RL track. Split-S fallback if the controller can't do it cleanly: a descending banked U-turn under the top gate
  (no inverted flight) — test both.
- For a higher average speed (100 mph goal): lengthen the front straight (~50-60 m), widen the sweeper radius
  (14 -> ~18 m), keep 8 ft flags as apex markers.
- Every opening is now 1.5 m -> keep the cautious sighting lap, aim learning and margins; expect to retune
  `START_LIMITS` and `CLOSE_CALL`.

## Phase 5 — Console states and state estimation (user request)
- Console `state=` should show the whole flight like the class labs:
  `ARMING -> COUNTDOWN -> LAUNCH -> RACE -> RETURN -> LANDING -> LANDED`
  (make the first second after GO its own `LAUNCH` state; rename `LAND` -> `LANDING`, `DISARMED` -> `LANDED`).
- Print the state estimate next to truth once per second (estimated position/velocity error, VIO drift) and add
  an estimation section to the RACE REPORT.

## Phase 6 — FPV camera visible by default
- In `worlds/.ai_grand_prix_practice.wbproj` set `renderingDevicePerspectives: MultiGP_Pro_Spec_Proto:camera;1;<bigger scale>;<x>;<y>`
  (try scale 1.6, top-left), launch the shortcut, take a screenshot to confirm the FPV window shows, and that
  Shift+F10 toggles it. HUD text stays bottom-left.

## Phase 7 — Final check
- Seeds 7, 11, 42 clean; run the Desktop shortcut once and screenshot the start, a gate pass and the report.
- Update `MULTIGP_RACE_NOTES.md` -> rename to `AI_GRAND_PRIX_PRACTICE_NOTES.md` (course, gates, results, sources),
  refresh the Desktop folder copy, update memory.

## Later ideas (not this round)
- Better tracking (main speed limit): model-predictive contouring control (Romero et al.) or a learned policy.
- Detect gates in the 45-degree FPV camera instead of being told where they are.
