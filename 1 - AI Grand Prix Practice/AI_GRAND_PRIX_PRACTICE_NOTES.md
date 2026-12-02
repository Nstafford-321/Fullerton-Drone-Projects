# AI Grand Prix Practice — Webots

Author: Nicholas Stafford · Webots R2025a

An autonomous 7" racing quad flies an indoor AI-racing-style course with real-world physics.
The gates are styled after the A2RL / DCL and AI Grand Prix tracks (plain panels, no sponsor logos).
**The drone does not know the course.** It launches on a countdown and spends lap 1 exploring: it searches with
its camera, finds each gate, puts it on its own map and flies through it, then looks for the next one. Then it
builds a racing line on the map it made, races and gets faster lap after lap, returns to the pad, lands, prints a
full race report and pauses.

## How to run

1. Double-click **Start AI Grand Prix Practice** on the Desktop.
2. The drone arms, a **3, 2, 1, GO!** countdown shows, and it launches off the pad.
3. **Drone camera window:** the window **"Drone camera - AI Grand Prix Practice"** opens by itself in the top-right
   corner of the screen and stays on top. It shows the drone's camera with gate edges, detected gates, corners and
   the predicted next gate drawn on it (colors explained under Vision below). The same view also appears inside
   Webots, top right, but Webots' overlay didn't always show on your screen, so the separate window is the reliable
   one.
   Overlays menu -> Display Devices toggles it (the plain camera overlay is switched off, since this view replaces it).
   - The FPV setting lives in the hidden file `worlds\.ai_grand_prix_practice.wbproj`.
   - That file is set read-only, so Webots can't switch the FPV off again when it closes.
   - **Chase view:** the 3D view follows the drone automatically.
     - Don't scroll the mouse wheel over it: that zooms the follow view far out, and the drone gets lost.
     - If that happens, press **Reset**, or close and reopen from the shortcut.
4. **Ending:** after the last lap it lands, prints the **RACE REPORT** and pauses. Press **Reset** then
   **Play** to race again.
5. **Lap count:** the race is **10 laps** (`"--laps=10"` in the RACER's `controllerArgs`; set 6 for a shorter race).
   - The drone carries a **6S 2200 mAh** pack: 1.00 kg all-up, about 100 g heavier than with a 1500.
   - The exploration lap uses about 10%, each racing lap about 8%; 10 laps finish with about 21% left.
   - If it ever drops to the **15%** reserve, it abandons the race and lands.

## Requirements
- Webots R2025a and Python 3.
- **Required:** `pip install numpy opencv-python`, which the camera vision and the IMU + camera estimate need. If
  they're missing, the console prints that install command and the drone stays on the pad, so it never runs
  differently from the real version.

## Where the code is
- **Desktop shortcut "AI Grand Prix Practice - Code"** opens the controller folder.
- In Webots you can also right-click the drone and choose **Edit Controller**.

| File | What it is |
|---|---|
| `controllers/race_controller/race_controller.py` | The autonomous racer: race flow, learning, guidance, flight control, report |
| `controllers/race_controller/gate_detector.py` | Computer vision: finds the gates in the FPV camera image (OpenCV) |
| `controllers/race_controller/ekf.py` | State estimation: IMU + camera Kalman filter, no GPS |
| `worlds/ai_grand_prix_practice.wbt` | The course: gates, floor, launch pad, lap count (`--laps=10`) |
| `protos/MultiGPProSpec7.proto` | The 7" race quad: mass, inertia, motors/props, camera, sensors |
| `protos/RaceGate.proto` | A2RL / AI-GP style gates, including the double gate |
| `protos/TrackMarkings.proto` | Floor markings (arena boundary, grid, start/finish line) |

Inside `race_controller.py` (top to bottom):

| Part | Where | What it does |
|---|---|---|
| Settings | top of file | Every tuning constant, with units and a comment |
| `class Gate` | | One gate opening: position, which way it faces, learned aim and margin |
| `class Motors`, `class Battery` | | Rotor lag model and 6S battery model (voltage sag, mAh, energy) |
| `class RaceStats` | | Collects everything for the end-of-race report |
| `load_gates`, `orbit`, `split_s` | `RaceController` | Reads the race rules (gate order, types; positions only for the referee) and builds the helix and Split-S paths |
| `explore_setpoint`, `start_search`, `spot_gates`, `discover`, `remap_to_next`, `approach_path`, `passed_opening`, `finish_exploration` | | **Exploration (lap 1):** search, spot, map, fly through, correct, close the loop |
| `build_racing_line` | | Racing line through every gate, plus the speed plan (corner, crest and braking limits) |
| `optimize_apex`, `learn` | | **Learning:** apex-line search, aim learning, limit push/back-off, per-gate speed |
| `run_vision`, `fuse_gates` | | **Vision:** gate detector on every frame; matches each gate to the map and feeds the EKF |
| `predict_gate_in_image` | | The blue "next gate" box, projected from the drone's own estimate |
| `estimate_state` | | The old simulated estimate (kept for comparison, `RACE_ESTIMATOR=sim`) |
| `race_setpoint`, `fly`, `mix` | | Guidance -> velocity -> attitude -> rate loops -> motor mixer |
| `run` | | Main loop: ARMING -> COUNTDOWN -> LAUNCH -> RACE -> RETURN -> LANDING -> LANDED |
| `open_blackbox`, `record` | | Flight recorder: one CSV row every 50 ms into `logs/` |
| `summary` | | Prints the RACE REPORT |

## Telemetry: console log and flight recorder
- **State changes:** `STATE: COUNTDOWN -> LAUNCH`, like the class labs.
- **Once a second, two lines:**
  - flight state, battery (%, J, V, A), altitude, speed, the estimate's error against the truth, lap and next gate,
    and what the vision just measured;
  - the drone's **own** estimate of roll, pitch and heading, g-load, motor RPM (and % of max), "how sure of its
    position" (the filter's own uncertainty), how many gates are in view, and whether the next gate is LOCKED.
- **At every gate:** the referee's PASS/MISS with speed and how far off-center it really was. Underneath, the
  **drone's own view**: where it thought it crossed, how far off its position estimate was, and how many camera
  fixes it got on the way in.
- **After every lap:** a **TELEMETRY** line with top and average speed, peak g, peak current, energy used, camera
  fixes, next-gate lock %, the estimate's average and worst error, and the longest stretch flown blind. Then the
  MAP and LEARN lines.
- **Exploration lines (lap 1):** `EXPLORE: spotted gate N ... mapped at x y z, facing ...`, `through N by its own
  estimate`, `no gate ahead - stopping to scan around`, and `a nearer gate showed up` when it corrects which gate
  is which. Every second: `EXPLORING (search / approach / scan / maneuver)` with its position and target.
- **Waypoints:**
  - every second, its estimated x, y, z, the waypoint it's steering at (x, y, z and planned speed), and the next
    gate's position (or "not found yet - searching");
  - in the RACE REPORT, a TRACK MAP: where it first spotted each gate, where it learned the gate is, and how far
    that is from the real gate.
- **What it knows before the start:** only the race rules - how many gates and their order, that a double gate is
  flown top then bottom, that gate 6 is a helix to the right and gate 11 a Split-S, and the standard gate size.
  It does **not** know where any gate is, the racing line, the speeds or the braking points: it finds the gates
  itself on lap 1 and learns the rest while racing.
- **Flight recorder (black box):** each race in Webots writes `logs/flight_<date>_<time>.csv`, 20 rows a second,
  43 columns:
  - true vs estimated position, velocity and attitude;
  - the estimate's error and its own uncertainty;
  - each motor's RPM, thrust, g-load, battery;
  - gates in view, next gate locked;
  - the waypoint being steered at and planned speed, and the next gate's position.

  It opens in Excel to plot anything (estimate vs truth, the path vs the waypoints, battery sag, motor RPM
  through the Split-S). Only the newest 5 flights are kept, to save space.

## Console output (like the class labs)
- **States:** `state=` goes `ARMING -> COUNTDOWN -> LAUNCH -> RACE -> RETURN -> LANDING -> LANDED`.
- **Status line, once per second:** battery %, J, V and A; altitude; mph; the state-estimate error; lap and gate.
- **Events:** every gate pass (mph, off-center), lap times, and what it learned after each lap.
- **RACE REPORT at the end:**
  - lap-by-lap table and best-lap splits
  - flight envelope and the helix times
  - per-gate stats
  - learning summary
  - state-estimate accuracy
  - battery
  - where to improve

## The course (indoor hall, ~110 x 35 m, 17 race gates)

| # | Gate | Notes |
|---|---|---|
| 1 | AI-GP orange | Start/finish; lap timing starts here |
| 2 | A2RL blue | End of the 40 m front straight (~90 mph), then a 36 m braking zone |
| 3–5 | A2RL / AI-GP | 16 m-radius sweeper around a flag (~35 mph) |
| 6 | A2RL double gate | **Helix:** top opening -> tight turn around the side panel -> bottom opening |
| 7–10 | A2RL / AI-GP | Esses, gates 7.5 m apart, swinging 2.5 m side to side |
| 11 | A2RL double gate | **Split-S:** top opening -> half loop down -> back out through the bottom opening the other way |
| 12–15 | A2RL / AI-GP | Tight right out of the Split-S, a straight, then a 12 m left-hander back to the start |

- **Single gates:** square, **1.5 m inner opening, 2.7 m outer frame** (A2RL Drone Championship size), with glowing edges.
- **Double gate:** one tall panel with two stacked 1.5 m openings, like the A2RL double gate.
- **Floor:** textured concrete (300 x 160 m, centered on the course, so every gate stands well inside it).
- **Floor markings** (`protos/TrackMarkings.proto`, visual only):
  - a white arena boundary;
  - a 10 m grid that helps show speed;
  - a checkered start/finish line at gate 1.

## How it races and learns
- **Lap 1 (exploration):** finds and maps every gate at walking-to-jogging pace (about 11 mph); see
  "Exploration" below.
- **Lap 2 (sighting):** the first lap on its own map, gently (36 mph top, 0.7 g corners), so every gate is seen up
  close and the map settles. Racing limits start once this lap is clean.
- Every lap after that:
  - **Aim learning (iterative learning control):** shifts its aim at each gate to cancel repeatable drift.
  - **Limits:** pushes speed and braking up toward the caps, with smaller steps each lap.
  - **Close calls:** after one, it commits back to its best clean line.
  - **Per-gate speed learning:** a gate that nearly caught it is approached slower for the rest of the race.
  - **Apex line:** re-optimizes where it crosses each gate.
- **Helix set-up:** it arrives at each double gate slow and settled (capped at 27 mph in the last 15 m), the way a pilot sets up a ladder.
- **Split-S (gate 11):** the loop between the two openings is only 2.1 m tall, so the drone takes it at walking pace (about 5 mph).
  - Coming out of the dive it stops falling first, then speeds back up gently.
  - Its nose swings round smoothly (at most 6 rad/s) instead of snapping 180° at the bottom.
  - The whole move takes about 3.5 s.
- **Spec caps:** top speed **93 mph (41.6 m/s)**, cornering and braking **2.2 g**.

## Results: unknown course (headless tests 2026-10-28, 10 laps, 6S 2200 mAh, 1.00 kg)

| Seed | Gates | Contacts | Lap times (s): explore, sighting, racing... | Landed with |
|---|---|---|---|---|
| 7 | 171/171 | 0 | 83.5, 37.4, 26.6 -> 26.1 -> 25.1 -> 25.0 -> 24.6 -> 24.6 -> 24.4 -> 24.3 | 21.9% |
| 11 | 171/171 | 0 | 82.1, 36.8, 26.9 -> 26.2 -> 24.7 -> 24.7 -> 24.5 -> 24.5 -> 24.2 -> 24.2 | 21.2% |
| 42 | 171/171 | 0 | 80.9, 36.6, 26.9 -> 26.1 -> 25.3 -> 24.6 -> 24.3 -> 24.3 -> 24.2 -> 24.3 | 21.1% |

- Racing laps on its own map end up as fast as they were when the drone was given a surveyed map (about 24.2 s).
- Top speed 93 mph, cornering and braking up to 2.2 g, peak current about 210 A.

## Older results (drone given a surveyed map, before exploration was built)

| Seed | Gates | Contacts | Lap times (s) |
|---|---|---|---|
| 7 | 171/171 | 0 | 26.20 -> 25.50 -> 25.32 -> 25.21 -> 24.25 -> ... -> 24.07 (lap 9) -> 24.21 |
| 11 | 171/171 | 0 | 26.02 -> 25.82 -> 25.32 -> 24.80 -> 24.23 -> ... -> 24.25 (lap 9) -> 24.37 |
| 42 | 171/171 | 0 | 26.06 -> 25.75 -> 25.32 -> 24.52 -> 24.38 -> ... -> 24.26 (lap 9) -> 24.21 |

- **Laps are about 3 s longer than with two helixes:** the Split-S is flown at walking pace. Gains come in laps 1–5, and after that it holds steady at about 24.2 s.
- **Speeds:** top speed 93.8 mph. The helix (gate 6) takes about 2.6 s; the Split-S (gate 11) averages 2.9 s and gets down to 2.6 s.
- **State estimate vs truth:** about 9 cm on average, 26 cm worst.
- **Battery:** about 82% used for 10 laps plus the return (18% left).
- **Heavier pack:** thrust-to-weight drops from 11.8 to 10.6, which is realistic for a 7" with a 2200 mAh pack.

## What limits speed (found in testing)
- **Brake balloon:** at 80+ mph the props spin near max against inflow. Flipping from full-forward to
  full-back pitch to brake reverses that airflow, and with the 18 ms rotor lag, thrust spikes and the
  quad balloons up about 1.5 m. That's real FPV physics. It needs a long braking zone before a 1.5 m gate,
  which is why the course has 36 m.
- **Double gates:** narrow top openings plus a tight helix need a slow, settled entry.
- **Next steps for more speed:** model-predictive contouring control or a learned policy (Swift / MonoRace style),
  and detecting gates in the 45° FPV camera.

## Vision: gate detection from the FPV camera (step A of the autonomy roadmap)
The drone now finds the gates in its own camera picture, the way an A2RL / DCL / AI Grand Prix entry has to.
- **Camera:** 640x480 at 31 FPS, pitched up 30° (it sees gates in slow sections too; tests showed 30° beats 45°).
- **Detector** (`controllers/race_controller/gate_detector.py`): plain OpenCV, no Webots code, so it can run on a
  real drone's Jetson. Each frame:
  1. Pick out the gate panel colors.
  2. Find the edges of each opening (a hole in a panel).
  3. Reduce the opening to its 4 corners and sharpen them to sub-pixel accuracy.
  4. Solve Perspective-n-Point on the known gate size. That gives the distance (depth from one camera), the
     direction, and which way the gate faces.
- **On screen: the perception view** (top right), styled like the debug screens of real AI racers:
  - **yellow:** gate edges, from the color segmentation;
  - **green:** each gate opening found, with its measured range;
  - **red dots:** the 4 corners used to measure the gate;
  - **blue:** where the drone *predicts* the next gate will appear, worked out from its own position estimate and
    the track map. It shows **LOCKED** when the camera finds the gate there; that's how the drone knows which gate
    it is looking at. Over one lap it locked on in 71% of the frames where the next gate was in the picture.
- **Robust:** if the vision ever fails on a frame, that frame is dropped and the drone keeps flying, like a real
  racer. A stress test ran 12,600 distorted frames through the detector with 0 errors.
- **In the console:** each status line shows the gate it just measured and the error against the truth. The RACE
  REPORT has a VISION section.
- **Accuracy:**
  - within 10 m: about 7–11 cm;
  - at 10–20 m: about 2% of range;
  - at 20–40 m: about 7% (a far gate is only about 11 pixels wide);
  - direction: 0.3°;
  - speed: about 2 ms per frame;
  - every gate on the course is detected at some point each lap.
- **Truth is used only to grade the vision.** The next steps make the flight itself depend only on what a real drone
  has:
  - an IMU + camera state estimator (EKF);
  - flying on that estimate;
  - learning the map.

  The full plan is in `NEXT_STEPS.md`.

## State estimation: IMU + camera, no GPS (step C of the autonomy roadmap)
The drone flies on its own estimate of where it is **and which way it is tilted and pointing**, the way
A2RL / AI Grand Prix drones must: no GPS and no compass (`controllers/race_controller/ekf.py`, plain numpy).
It's a 15-state error-state Kalman filter covering position, velocity, attitude, accelerometer bias and gyro bias.
- **IMU, 500 readings a second:**
  - the **gyro** is integrated for the attitude;
  - the **accelerometer** is integrated for velocity and position.

  Both drift. They're modeled on an ICM-42688-P, the IMU on many current flight controllers, with 10× extra noise
  for 7" frame vibration, and each gets a hidden bias that's different every power-up.
- **Flight control uses only this estimate.** The attitude loop runs on the estimated attitude and on the gyro
  minus its estimated bias, not on the simulator's perfect sensor.
- **Camera corrections:** every gate the camera recognizes within 15 m is used. Where the gate appears in the image
  corrects position **and** attitude, including heading, since the drone has no compass. The filter knows the camera
  is precise on direction but less sure about range, and works that into how much it trusts each fix.
- **The gate's facing fixes the heading,** but only from gates closer than 7 m. Far away, a square seen from
  4 corners can look the same tilted either way, and fusing those wrong facings twisted the heading by up to 9°.
- **Barometer** (on almost every flight controller): altitude from air pressure, zeroed on the pad, read at 50 Hz.
  At racing speed the airflow over the board distorts the pressure (simulated as an unknown error growing with
  speed², about 1.6 m at 90 mph). So the filter trusts it when slow, as in the Split-S and the helix, and barely when
  fast.
- **Which gate is it?** Each sighting is matched to the map gate that fits the current estimate best (statistical
  distance). It must also face the way the map says that gate faces. A half-hidden gate distorts its outline and
  fails this check.
- **Realism:**
  - Camera fixes arrive one frame (32 ms) late, like a real vision pipeline.
  - The launch pad is the known start point and heading. Sitting still on it also teaches the filter both biases,
    like a flight controller's gyro calibration at arming.
  - Touchdown is detected from the estimate, not from the simulator.
- **Learning uses the drone's own estimate,** not the simulator's truth. The truth is used only like a race's timing
  system: lap times, gate passes, and grading the estimate.
- **Results, 10 laps × 3 test seeds, full filter (gyro + accelerometer + barometer + camera):**
  - every run: 171/171 gates, 0 contacts, landed with about 19% battery left;
  - laps from about 26.3 s down to about 24.2–24.5 s, top speed 93 mph;
  - tilt error about 0.2° average (under 1° worst), heading error 0.14° average (2.5° worst);
  - position error 11–13 cm average, worst about 60–75 cm (brief, at the end of the 90 mph braking zone);
  - per race, about 3,300 gate sightings fused (about 1,400 also gave a heading fix from the gate's facing) and
    about 13,000 barometer readings;
  - gyro bias learned to within about 0.03 °/s, accelerometer bias to within about 0.006 m/s².
- **Problems found and fixed along the way** (these are worth telling your professor):
  1. While waiting on the pad, fusing gate 1 sightings pulled the estimate 22 cm off. Fix: use the known start point
     and only fuse the camera once airborne.
  2. Far gates measured up to 5% short. Fix: a range calibration measured on recorded flights.
  3. In the esses, the gates line up and a far gate half-hidden behind a nearer blue one gave wrong corners, 1–2 m
     off. Fix: only fuse gates within 15 m, plus the facing check.
  4. With the attitude estimated too, a pessimistic IMU model (25× a real gyro's noise) let the tilt estimate wander
     about 0.3°. That leaked gravity into the position, and the drone crashed in the Split-S on lap 2. Fix:
     datasheet-based noise (ICM-42688-P with 10× for vibration). After that, 2 laps clean.
  5. One 10-lap test crashed at gate 3 on lap 3, right after the 90 mph braking zone. The accelerometer sat 1.5 cm
     below the center of mass, so the violent braking flip added rotation-induced acceleration that the filter took
     as motion. Fix: mount the IMU at the center of mass, as a real stack-mounted flight controller is.
  6. In the Split-S, the gate is too close and fills the frame, so the camera can't use it. On the IMU alone, the
     height estimate drifted 40–60 cm and the drone hit the bottom opening. Fix: the barometer, trusted at low
     speed. After it, the estimate stays within 3–7 cm through the Split-S.
  7. Braking from 90 mph, the thrust is almost horizontal, so a small heading error becomes a big sideways error.
     Heading drifted up to 3°, which put the drone 0.6 m off the line at gate 3. Fix: the gate's facing at close
     range. Braking-zone error dropped to about 20 cm or less.

## Track map learning: searching for the real gates (EKF-SLAM, step E of the roadmap)
A real drone at a real track never gets perfect gate positions, so this one doesn't either.
- **Starting map:** every physical gate is placed with a random error, about 15 cm sideways and 5 cm in height,
  like a tape or laser survey. A double gate's two openings move together, since they're one structure.
- **Mapping while flying:** each gate's position is part of the Kalman filter. Every camera sighting refines both
  where the drone is **and** where that gate really is (simultaneous localization and mapping).
- **Steering to what it learned:** within 15 m of a gate, guidance shifts toward where the map **now** puts that
  gate, so even the sighting lap flies to the gates' real positions as it discovers them.
- **Commit, then build the apex line:** at the end of each lap the learned map is adopted and the apex line is
  re-optimized on it. The console prints `MAP after lap N` and the report has a TRACK MAP section.
- **Who sees the real gates:** the referee (gate passes, lap times) uses the real positions; the drone never does.
- **Results (10 laps × 3 seeds):** all clean, 171/171 gates, 0 contacts, landed with about 20% battery left, laps
  about 26 s -> 23.7–24.4 s.
  - The map went from about 17 cm off (worst 45 cm) to about 9–12 cm after the sighting lap.
  - The corrections shrank lap by lap (0.35 → 0.10 → 0.06 m), which is a map converging.
  - Over 10 laps the map creeps back to about 12–15 cm, a slow drift of the whole map plus the drone together.
    Next step: anchor it better, for example with each gate's known height above the floor.
- **Fixes this needed:**
  - **Gate 13 balloon:** the speed plan used to assume instant acceleration. Right after gate 12 it planned a sprint,
    then braking, all within 8 m, and that flip ballooned the drone into gate 13's top bar. The plan now only uses
    acceleration the quad can actually reach (about 2.2 g).
  - **Vision range:** gates are now fused out to 22 m, up from 15 m, so gate 3 is used as it reappears after the
    90 mph braking zone. That's where the estimate drifts the most.
- **Superseded:** this section describes the earlier version that started from a surveyed map. The drone now
  starts with no map at all (next section); the same map learning keeps refining the map it builds itself.

## Exploration: racing an unknown course (like the Anduril AI Grand Prix)
The drone is given no gate positions and no waypoints - only the race rules (gate count and order, double gate =
top then bottom, gate 6 helix to the right, gate 11 Split-S, standard gate size). The world file's gate positions
are read only by the referee, for scoring.
- **Search:** after each gate it flies straight on at about 9 mph, swinging its nose 35° left and right to widen
  the camera's view. If nothing turns up within 20 m it stops and turns on the spot to look around.
- **Spot and confirm:** every gate-like thing the camera sees that isn't on the map yet is tracked over several
  frames. By the race rules the next gate is the **nearest** new one (a double gate's top opening when a double
  gate is due). It must sit at a standard gate height, be seen at least 4 times and its facing measured at least
  twice before it goes on the map.
- **Map it:** the gate becomes a new landmark in the Kalman filter (`ekf.add_gate`), with an uncertainty that
  combines the camera's range error and the drone's own uncertainty.
- **Fly through:** a smooth path from where it is, square through the opening and 4 m out the other side (around
  the side first if it's behind the gate). For a double gate it flies the helix or the Split-S on its own map.
- **Correct itself:** if, on the way to a gate it spotted far away, a nearer new gate shows up, the far one was
  really the next-but-one: it is re-labelled and the near one mapped (this happens in the slalom right after the
  helix, where gate 7 is hidden at first). Which way a gate faces, measured from far away, can be 60° off, so it is
  refined from close-up sightings and only used to tell gates apart once checked up close.
- **Loop closure:** after gate 15 it looks for gate 1 again, which is already on its map. Through gate 1 =
  exploration complete: it builds the apex line on its own map and starts racing.
- **Its own map vs the real world:** the map and the drone's position both live in the drone's own frame, which
  slowly drifts (no GPS, no compass). The whole map can sit a metre or two shifted or turned against the real
  hall - the report's "position vs truth" shows that - but what it flies by is where it is *relative to its
  gates*, and that stays within a few tens of centimetres (see the "drone's own view" line at every gate).
- **Problems found and fixed while building it:**
  1. **Filter blow-up after mapping a few gates.** Tiny rounding asymmetries in the covariance matrix were
     amplified update after update (the drone and the gates it just mapped are strongly correlated) until the
     estimate jumped 900 m. Fix: re-symmetrize the covariance after every update.
  2. **Wrong gate in the slalom.** The nearest gate dropped out every other frame while the ones behind it stayed
     visible, so a gate 27 m away got confirmed as "the next one". Fix: track every candidate at once and confirm
     only the nearest.
  3. **Old gate taken for a new one.** After the Split-S it flew back past gate 10 (seen from behind, 3.4 m off in
     its drifted map). Fix: a sighting within 5 m of a mapped gate is that gate.
  4. **Bad far-range facing locked a gate out.** A facing 61° off made every close-up sighting of that gate fail
     the "faces the right way" check, so its position was never corrected and the drone missed it by 1.6 m. Fix:
     match on position only until the facing has been checked up close.
  5. **Phantom gate below the floor** (z = -0.75 m) from a bad far detection. Fix: gates stand on the floor, so a
     new opening must be at the standard height (±0.8 m).
  6. **U-turn wobble near a gate:** a replanned path added a "line up" point behind the drone. Fix: only when it
     is really too close (under 1.5 m) to turn in.
  7. **Hovering to scan counted as a crash** by the stuck detector. Fix: scanning is excluded.
  8. **First fast lap on a fresh map crashed** at gates 3-5 (map still about ±1 m). Fix: a gentle sighting lap
     (36 mph, 0.7 g) first.
  9. **Lost on the way home:** hard braking from 90 mph after the finish left its velocity 0.5 m/s off with no gate
     in view; it then rejected every correct gate sighting as an outlier and drifted 500 m. Fix:
     **relocalization** - if known gates keep being seen where it doesn't expect them and nothing has been
     accepted for 1 s, it widens its own uncertainty and locks back on (135 cm -> 8 cm in 2 s).

## Physics, controller, sources
These are the same as the MultiGP version: see `MULTIGP_RACE_NOTES.md` for the full physics model, the
controller cascade (500 Hz control, 1 ms physics), the Webots quirks fixed, and the sources (A2RL, MonoRace,
Swift, MultiGP).
