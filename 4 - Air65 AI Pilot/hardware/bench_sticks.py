"""bench_sticks - check the laptop -> Arduino -> trainer jack -> radio -> drone chain.

Author: Nicholas Stafford, built with Claude Code

PROPS OFF. The drone stays DISARMED (your arm switch is on the radio and this
script never touches it). Throttle is held at minimum the whole time.

It slowly sweeps roll, pitch and yaw. Watch the bars move:
  1. on the TX12: SYS -> Trainer page (with the AI switch on);
  2. in Betaflight Configurator's Receiver tab (drone on USB, battery in).
The first time it asks which COM port is the Arduino, then remembers.
Stop with Ctrl+C - the Arduino falls back to sticks centered / throttle low.
"""
import math
import time

import devices


def main():
    settings = devices.load_settings()
    port = devices.pick_port(settings)
    print(f"Opening the Arduino on {port}...")
    link = devices.StickLink(port)
    greeting = link.ser.readline().decode(errors="ignore").strip()
    print(greeting or "(no greeting - if nothing moves, is the trainer_ppm sketch uploaded?)")
    print("\nPROPS OFF. Flip your AI switch on: roll, pitch, yaw sweep; throttle stays LOW. Ctrl+C to stop.\n")
    t0 = time.time()
    try:
        while True:
            t = time.time() - t0
            roll = 0.8 * math.sin(0.8 * t)
            pitch = 0.8 * math.sin(0.8 * t + 2.1)
            yaw = 0.8 * math.sin(0.8 * t + 4.2)
            r, p, thr, y = link.send(roll, pitch, yaw, 0.0)
            print(f"\rroll {r}  pitch {p}  throttle {thr}  yaw {y}    "
                  f"(roll above 1500 should show RIGHT in Betaflight)   ", end="")
            time.sleep(0.02)
    except KeyboardInterrupt:
        print("\nStopped - the Arduino now outputs sticks centered, throttle low.")
    finally:
        link.close()


if __name__ == "__main__":
    main()
