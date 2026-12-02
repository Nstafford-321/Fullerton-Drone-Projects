# AI Grand Prix: the qualifier spec, what the teams that got through did, and how this simulator compares

Researched 2026-11-05. **There is no public official spec page.** Everything below comes from teams' published
qualifier code and from news coverage, so treat each number as "what teams report", with its source.

## 1. What the qualifiers looked like

| Item | What teams report | Source |
|---|---|---|
| Hardware | Identical Neros drone for every team, one camera, no pilot, no GPS, no lidar | suasnews, dronelife |
| Camera (virtual qualifier) | 640 x 360, 30 Hz, H.264 video over UDP 5600 | jhk-a1 VQ2 repo |
| Camera intrinsics | fx = fy = 320 px, cx = 320, cy = 180 (about 90 deg horizontal, 59 deg vertical field of view), +20 deg up-tilt | Elodin practice sim ("tech-spec intrinsics") |
| Camera (physical) | Sony IMX477, 30 fps, 20 deg up-tilt | Etienne-Sasenarine PQ repo |
| IMU | 200 Hz (MAVLink HIGHRES_IMU) | jhk-a1 VQ2 repo |
| Position telemetry | **None**: no LOCAL_POSITION_NED, no ODOMETRY, no GPS. The race stream only says which gate is next | jhk-a1, click-b8 |
| Control input | Collective thrust + body rates (CTBR) over MAVLink in the sim; on the real drone, RC channels to a Betaflight flight controller (MSP), rate mode | jhk-a1, Etienne-Sasenarine |
| Onboard computer (physical) | NVIDIA Jetson Orin NX | Etienne-Sasenarine |
| Gates | Square annulus: 1.5 m opening, 2.7 m outside, solid orange (RGB 249, 61, 11). Printed orange markings on the gates can look like gates to a color detector | jhk-a1, Etienne-Sasenarine |
| Courses | VQ1: start, 4 gates, finish. VQ2: about 15-17 gates, about 243 m, flown once. Physical (Costa Mesa, Sept.): 10-gate hall course | click-b8, jhk-a1, Etienne-Sasenarine |
| Scoring | A run only counts when every gate registers in order; time decides | click-b8 (registration signal), Anduril announcements |

## 2. What the teams that got through did
1. **A learned gate detector that finds the corners, not just the color.** The physical-qualifier team used a fine-tuned
   **YOLOv8n-pose** network that returns all **8 gate corners** (4 outer, 4 inner) with a confidence for each, exported to
   ONNX for the Jetson. Teams that stayed with color found it locked onto the orange markings; one fixed that by only
   accepting a *ring* (the hole must be over 20% of the outline) and checking the reprojection error (under 4 px), range
   (1.2-35 m) and view angle (under 65 deg).
2. **PnP on the known gate, fused with the IMU.** The 4-8 corners and the known 1.5 m / 2.7 m size give the drone's
   position relative to each gate. That goes into an error-state Kalman filter (15 states) driven by the IMU, with
   outlier rejection, and the filter is trusted less while no gate is in view. The finalist team (Remanguys) builds a
   3D map of the hall as it flies and tracks itself in it.
3. **A control policy trained with reinforcement learning (PPO) in simulation**, outputting collective thrust + body
   rates at about 40 Hz (Isaac Sim / Isaac Lab, or a home-made vectorised simulator with thousands of drones at once),
   with **domain randomisation** (thrust-to-weight, motor lag, drag) so it survives the real drone. A classical
   controller is kept as a fallback.
4. **Real-time discipline:** steady loop timing (one team found Windows' 15.6 ms timer was costing them gates), a
   commit latch in the last metres when the gate leaves the picture (about 2.4 m before its plane), and a fast,
   repeatable test campaign (one team ran 546 automated attempts overnight).

## 3. This simulator against that spec

| Item | Qualifier | This simulator now | Change |
|---|---|---|---|
| Camera | 640 x 360, ~90 deg, +20 deg, 30 Hz | 640 x 480, ~115 deg, +30 deg, 31 Hz | **Match it** |
| Gates | 1.5 m / 2.7 m solid orange square | 1.5 m / 2.7 m, blue and orange, with bright edge strips | **All orange, no edge strips** |
| No position data | Camera + IMU only | Camera + IMU **+ barometer** | **Remove the barometer** |
| IMU rate | 200 Hz | 500 Hz | **200 Hz** |
| Control | Thrust + body rates into a flight controller | Its own loops all the way to the motors | **Split at thrust + body rates** (also the hardware boundary) |
| Detector | Learned corner network (YOLOv8n-pose) | Color + contour + PnP (like the classical teams) | Ring check now; learned detector next (needs PyTorch to train) |
| Estimator | IMU + gate PnP Kalman filter, own map | Same idea (EKF-SLAM with its own gate map) | Already matches |
| Policy | RL (PPO) at ~40 Hz, classical fallback | Classical planner + learning between laps and runs | RL is a later stage |
| Course | 10-17 gates, flown once | 15 gates / 17 openings, explored then raced for laps | Keep (laps show the learning) |

## Sources
- https://github.com/jhk-a1/ai-grand-prix-work-2 (VQ2 stack: sensors, interface, gate color, ESKF, ring detector, PPO)
- https://github.com/click-b8/AI-GrandPrix- (VQ1: camera + MAVLink only, registration, gate leaves view ~2.4 m out)
- https://github.com/Etienne-Sasenarine/AI-Grand-Prix (physical qualifier: Jetson Orin NX, IMX477, YOLOv8n-pose 8 corners, PPO in Isaac Sim, MSP to Betaflight)
- https://github.com/elodin-sys/ai-grand-prix (practice sim: camera intrinsics 640x360, fx=fy=320, +20 deg, 30 Hz)
- https://www.suasnews.com/2026/10/remanguys-from-tallinn-reaches-the-final-of-andurils-ai-grand-prix-a-world-race-of-drones-that-fly-themselves/
- https://dronelife.com/2026/10/26/anduril-ai-grand-prix-autonomous-drone-racing/
- https://www.anduril.com/news/anduril-launches-the-ai-grand-prix-a-global-autonomous-drone-race
