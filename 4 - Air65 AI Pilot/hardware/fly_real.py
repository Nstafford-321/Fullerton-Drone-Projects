"""fly_real - the AI pilot flies the real Air65: FPV video in, sticks out through the TX12 trainer jack.

Author: Nicholas Stafford, built with Claude Code

Same pilot code as the simulator (pilot/air65_pilot.py). You stay in charge:
  * your ARM switch is yours - the laptop cannot arm or disarm (disarm = motors off, always)
  * your AI switch (trainer, e.g. SD) hands the sticks over; flip it back and you are flying
  * on the laptop: SPACE = take off, ESC = land now, Q = cut throttle and stop

Before the first real flight: do this whole thing once with the PROPS OFF and watch
Betaflight's Receiver/Motors tabs react. Then fly over a soft floor with room to spare.

Setup on the floor: drone on its pad facing gate 1, about 2.5 m in front of it.
Then: arm on your radio (throttle low) -> flip the AI switch on -> press SPACE.
"""
import math
import os
import time

import cv2

import devices
from air65_pilot import Air65Pilot

LOOP = 0.01                 # s, 100 Hz like in the simulator
VIDEO_LOST = 1.0            # s without a frame while flying -> land


def main():
    settings = devices.load_settings()
    cam = devices.pick_camera(settings)
    port = devices.pick_port(settings)
    if "gates" not in settings:
        settings["gates"] = int(devices.ask("How many gates in your course", 6))
        settings["laps"] = int(devices.ask("How many laps (lap 1 explores slowly)", 3))
        settings["camera_tilt_deg"] = float(devices.ask("Air65 camera tilt in degrees", 25))
        devices.save_settings(settings)
    if not os.path.exists(devices.CALIBRATION_FILE):
        print("\nThe camera is not calibrated yet - run '4 - Calibrate the camera' first.")
        print("Without it the AI misjudges distances to the gates.")
        input("Press Enter to close.")
        return

    os.makedirs(os.path.join(devices.ROOT, "logs"), exist_ok=True)
    log_path = os.path.join(devices.ROOT, "logs", time.strftime("flight_%Y%m%d_%H%M%S.txt"))
    log_file = open(log_path, "w")

    def log(msg):
        print(msg)
        log_file.write(msg + "\n")
        log_file.flush()

    feed = devices.VideoFeed(cam)
    link = devices.StickLink(port)
    link.safe()
    pilot = Air65Pilot(devices.WIDTH, devices.HEIGHT, devices.PILOT_FOV, (0.022, 0.0, 0.012),
                       math.radians(settings["camera_tilt_deg"]), gate_count=settings["gates"],
                       laps=settings["laps"], log=log)
    log(f"Air65 AI pilot: camera {cam}, Arduino {port}, {settings['gates']} gates, {settings['laps']} laps")
    log("Drone on the pad facing gate 1. ARM on your radio, flip the AI switch on, then press SPACE.")

    started = False
    stopped = False
    last_frame = time.monotonic()
    frame = None
    n = 0
    try:
        while True:
            t0 = time.monotonic()
            frames = feed.frames()
            if frames:
                last_frame = frames[-1][0]
                frame = frames[-1][1]
            if started and not stopped:
                if t0 - last_frame > VIDEO_LOST and pilot.mode not in ("LAND", "DONE"):
                    log(f"[safety] no video for {t0 - last_frame:.1f} s - landing")
                    pilot.set_mode("LAND", t0)
                roll, pitch, yaw, thr, _arm = pilot.update(t0, frames)
                link.send(roll, pitch, yaw, thr)
                if pilot.done:
                    stopped = True
                    log("Landed. DISARM on your radio, then flip the AI switch off.")
            else:
                link.safe()

            n += 1
            if n % 3 == 0 and frame is not None:
                if started:
                    view = pilot.view((640, 480)) if pilot.last_frame is not None else frame.copy()
                else:
                    view = frame.copy()
                    found = pilot.detector.detect(frame)
                    for d in found:
                        cv2.polylines(view, [d.corners.astype("int32").reshape(-1, 1, 2)], True, (0, 255, 0), 2)
                    msg = (f"gate in view {found[0].distance:.1f} m - ready" if found else "no gate in view - aim at gate 1")
                    cv2.putText(view, msg, (8, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0) if found else (0, 0, 255),
                                2, cv2.LINE_AA)
                    cv2.putText(view, "ARM on radio -> AI switch ON -> SPACE here", (8, 24),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
                if stopped:
                    cv2.putText(view, "STOPPED - DISARM on your radio", (8, 460), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                                (0, 0, 255), 2, cv2.LINE_AA)
                cv2.imshow("Air65 AI pilot  (SPACE take off, ESC land, Q stop)", view)
            key = cv2.waitKey(1) & 0xFF
            if key == ord(" ") and not started:
                started = True
                log(f"[go] {t0:.2f}  AI taking off")
            elif key == 27 and started and not stopped:
                log("[you] ESC - landing")
                pilot.set_mode("LAND", t0)
            elif key in (ord("q"), ord("Q")):
                log("[you] Q - throttle cut, stopping")
                break
            time.sleep(max(0.0, LOOP - (time.monotonic() - t0)))
    finally:
        link.close()                    # sends throttle low a few times
        feed.close()
        cv2.destroyAllWindows()
        if pilot.lap_times:
            log("laps (its own clock): " + "  ".join(f"{x:.2f} s" for x in pilot.lap_times))
        log(f"log saved: {log_path}")
        log_file.close()


if __name__ == "__main__":
    main()
