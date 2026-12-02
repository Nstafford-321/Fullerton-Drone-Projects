"""One-time calibration of the velocity telemetry used for 'distance from home' and the home arrow.

FLIES THE DRONE: takeoff, forward 150 cm, turn 90 deg right, forward 150 cm, land.
Needs ~3 x 3 m of clear space. SPACE in this terminal is not monitored - keep a
hand ready on the drone's power button, or Ctrl+C (lands).

It integrates vgx/vgy during each leg and tells you which config values
(VEL_SCALE_TO_CMS, VEL_FRAME, VEL_SIGN_X/Y, YAW_SIGN) match your firmware.
"""

import math
import threading
import time

from djitellopy import Tello


def integrate(t, stop):
    acc = {"x": 0.0, "y": 0.0}
    last = time.time()
    while not stop.is_set():
        now = time.time()
        dt = now - last
        last = now
        acc["x"] += t.get_speed_x() * dt
        acc["y"] += t.get_speed_y() * dt
        time.sleep(0.02)
    return acc


def leg(t, fn):
    stop = threading.Event()
    box = {}
    th = threading.Thread(target=lambda: box.update(integrate(t, stop)))
    th.start()
    fn()
    time.sleep(1.0)
    stop.set()
    th.join()
    return box


def main():
    t = Tello()
    t.connect()
    print(f"battery {t.get_battery()}%")
    input("Clear 3x3 m area? Drone on the floor facing the long side? ENTER to fly, Ctrl+C to abort... ")
    try:
        t.takeoff()
        time.sleep(1)
        yaw0 = t.get_yaw()
        a = leg(t, lambda: t.move_forward(150))
        t.rotate_clockwise(90)
        time.sleep(1)
        yaw1 = t.get_yaw()
        b = leg(t, lambda: t.move_forward(150))
    finally:
        t.land()
        t.end()

    print(f"\nleg A (forward, heading 0):   integrated vgx={a['x']:.1f}  vgy={a['y']:.1f}  (raw units * s)")
    print(f"leg B (forward after +90deg): integrated vgx={b['x']:.1f}  vgy={b['y']:.1f}")
    print(f"yaw before turn {yaw0}, after {yaw1}  -> YAW_SIGN = {1 if (yaw1 - yaw0) % 360 < 180 else -1}")
    mag = math.hypot(a["x"], a["y"])
    scale = 150 / mag if mag > 1e-3 else float("nan")
    print(f"VEL_SCALE_TO_CMS ~= {scale:.1f}   (10 means dm/s, 1 means cm/s)")
    if abs(b["x"]) > abs(b["y"]):
        print('leg B shows up on x -> VEL_FRAME = "body"')
    else:
        print('leg B shows up on y -> VEL_FRAME = "world"')
    print(f"VEL_SIGN_X = {1 if a['x'] >= 0 else -1}")
    if abs(b["y"]) > abs(b["x"]):
        print(f"VEL_SIGN_Y = {1 if b['y'] >= 0 else -1}")
    print("\nPut these in tello_core/config.py")


if __name__ == "__main__":
    main()
