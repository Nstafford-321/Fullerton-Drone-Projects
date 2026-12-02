# AI Grand Prix Practice: autonomous drone racing in Webots

**Author:** Nicholas Stafford (built with Claude Code)
**Copyright (c) 2026 Nicholas Stafford. All rights reserved.** Shared for academic review only. Do not copy,
modify, redistribute or reuse without written permission.

A 7" racing quad flies an A2RL / DCL / AI-Grand-Prix-style course **on its own, without knowing the course**,
like the Anduril AI Grand Prix:

- **It is given no gate positions and no waypoints** - only the race rules: how many gates and their order, that a
  double gate is flown top then bottom, that gate 6 is a helix and gate 11 a Split-S, and the standard gate size.
- **Lap 1 = exploration:** it searches with its camera, spots each gate, puts it on its own map, flies through it
  and looks for the next one, until it comes back to gate 1.
- It works out where it is, which way it's tilted and which way it's pointing from its gyro, accelerometer,
  barometer and those gate sightings, with no GPS and no compass, and it flies only on that estimate.
- **Then it races:** a gentle sighting lap on its own map, then it builds an apex line, keeps refining the map and
  gets faster every lap.
- **It keeps learning from run to run:** after each race it saves what it proved about its own flying (see
  *Learning* below), so the next race starts faster - on a course it still has to find from scratch.

## How to run
1. **Required before running:** install **Webots R2025a** and **Python 3** (on Windows, tick "Add python.exe to
   PATH"). The race also needs two Python packages for the camera vision and the position estimate:

   `pip install numpy opencv-python`

2. **Windows: unzip the folder, then double-click `Start Race.bat`.** It finds Webots, checks Python and the two
   packages (and offers to install them if missing), then opens the race in Webots.
   **Mac / Linux:** open `worlds/ai_grand_prix_practice.wbt` in Webots instead.
   The first time, Webots downloads its standard textures, which needs internet.
3. The race starts on its own:
   - The drone arms, counts down **3-2-1-GO**, explores the course on lap 1 and then races; 10 laps in all.
   - It returns to the pad, lands, prints a **RACE REPORT** in the console and pauses.
   - Press Reset and Play (or start it again) to race again: the second race starts from what the first one learned.
4. **Drone camera window:** opens by itself in the top-right corner of the screen, kept on top (also shown inside
   Webots, top right):
   - yellow = gate edges;
   - green = gates found, with their measured range;
   - red = the corners it measured;
   - blue = where it predicts the next gate (once that gate is on its map).

## The code (`controllers/race_controller/`)

| File | What it does |
|---|---|
| `race_controller.py` | Race flow, exploration (search, spot, map, fly through), learning (lap to lap and run to run), racing line and speed plan, flight control (velocity -> attitude -> rate -> motor mixer), race report |
| `gate_detector.py` | Computer vision: color segmentation -> gate edges -> 4 corners -> Perspective-n-Point range (one camera) |
| `ekf.py` | Kalman filter with mapping (EKF-SLAM): gyro + accelerometer at 500 Hz, corrected by each recognized gate and the barometer; adds every gate it finds to its map and keeps refining it (no GPS, no compass) |

The real gate positions in the world file are read only by the "referee" (gate passes, lap times, how good the
drone's own map and estimate are), never by the drone.

## Learning
**Lap to lap (within a race):**
- **Aim learning (iterative learning control):** after each lap it shifts its aim point at every gate against the
  repeatable part of where it actually crossed, so next lap it lands closer to the center.
- **Apex line:** the racing line through every gate is re-optimized on the map learned so far.
- **Limits:** a clean lap pushes its top speed, cornering and braking limits (in shrinking steps); a close call
  commits back to its best clean setup and keeps pushing more gently.
- **Per-gate caution:** a gate where it came close to the frame is approached slower afterwards.

**Run to run (skill memory, `learned/flight_skills.json`):**
- At the end of a race it saves the speed, cornering and braking limits of its best clean racing lap, how hard it
  is still pushing, and a short history of its runs.
- The next race starts racing just below those limits (97%) and keeps pushing from there; a race with no clean
  racing lap lowers them again.
- It keeps only what it learned **about itself**, never anything about the course: every race still starts by
  exploring an unknown course. Delete the file to start learning from scratch.
- Test run, same course and sensor noise: race 1 raced from 85 mph, best lap 25.09 s; race 2 started from what race
  1 learned (90 mph) and every racing lap was faster (26.13 / 25.62 / 25.03 s against 26.60 / 26.11 / 25.09 s).

## Telemetry
- **Console, once a second:** flight state, battery, speed, the estimate's error, what the vision sees, and the
  drone's own roll/pitch/heading, g-load, motor RPM and how sure it is of its position. It also prints every state
  change.
- **Exploration:** `EXPLORE: spotted gate N ... mapped at x y z`, `through N by its own estimate`,
  `no gate ahead - stopping to scan around`, and what it is doing every second (search / approach / scan /
  maneuver).
- **At every gate:** the referee's PASS/MISS next to what the drone itself believed, and how many camera fixes it got.
  Like a real race, a gate only counts if it is flown: a missed gate is flown again before the next one counts.
- **After every lap:** a TELEMETRY line (speeds, g, current, energy, vision lock %, estimate accuracy), then what it
  learned.
- **Race report:** includes a TRACK MAP - where it first spotted each gate, where it learned it is, and how far
  that is from the real gate - and what it saved to its skill memory.
- **Flight recorder:** each race writes `logs/flight_<date>_<time>.csv` (20 rows a second, 43 columns), which opens
  in Excel. Only the newest 5 are kept.

## Results
- **Reliability of the exploration lap** (the hard part: an unknown course), tested on 21 different sensor-noise
  seeds: a clean lap 1 on **16 of 21**. The remaining failures are in the tight slalom (gates 7-10, where the gate
  behind hides the one in front) and one at the Split-S - this is the current work.
- **Recorded 10-lap flights** (seeds where exploration succeeds): 171/171 gates passed, 0 contacts, landed with
  about 21% battery left. Exploration lap about 81-83 s, sighting lap about 37 s, then racing laps from about
  26.9 s down to 24.2-24.3 s. Top speed about 93 mph, cornering and braking up to 2.2 g.
- Its map lives in its own frame, which drifts slowly (no GPS, no compass): the whole map can sit a metre or two
  off the real hall, but where it is *relative to its gates* - what it flies by - stays within a few tens of
  centimetres.
- Gate vision: about 7-11 cm accuracy within 10 m, about 2 ms per frame.

## Toward real hardware
What carries over to a physical drone as it is:
- `gate_detector.py` and `ekf.py` are plain Python + numpy + OpenCV with no Webots code: they take a camera image,
  IMU samples and a calibrated camera matrix, the same inputs a companion computer (e.g. a Jetson) would have.
- The guidance and control chain ends in per-motor commands, the same signal a flight controller's motor output
  takes.

What a real drone would still need (honest list, not done yet):
- The Webots sensor and motor calls in `race_controller.py` replaced by the real camera, IMU and flight-controller
  link (for example MSP / MAVLink to Betaflight or PX4), and the code split so that interface is one small file.
- Camera calibration and gate colors re-measured on the real camera; on a real course a learned gate detector
  (trained on labelled images) is more robust to lighting than color thresholds.
- Proven safety layers: geofence, failsafe on lost vision, kill switch, and testing at low speed first.
- The simulator applies its own extra aerodynamics (body drag, propeller inflow) and the referee uses ground truth:
  both are simulation-only and are not part of what the drone uses to fly.
