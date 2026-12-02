"""video_check - see the drone's FPV picture on the laptop and run the gate detector on it.

Author: Nicholas Stafford, built with Claude Code

Works with either video path:
  * your analog goggles' AV-out -> USB video capture dongle (shows up as a webcam), or
  * a USB 5.8 GHz receiver (also a webcam).
The first time it asks which camera number is the FPV video, then remembers.

Keys:  q = quit,  s = save a snapshot,  c = choose a different camera next time
Hold a gate (orange or blue frame, 50 cm opening) in front of the drone's camera:
a green outline + distance means the AI can see it. If it never finds the gate,
press s and send the snapshot - the colors may need tuning for your foam board.
"""
import math
import os
import time

import cv2

import devices
from air65_pilot import GATE_CLASSES
from gate_detector import GateDetector


def main():
    settings = devices.load_settings()
    cam = devices.pick_camera(settings)
    try:
        feed = devices.VideoFeed(cam)
    except RuntimeError as e:
        print(e)
        return
    tilt = math.radians(float(settings.get("camera_tilt_deg", 25.0)))
    detector = GateDetector(devices.WIDTH, devices.HEIGHT, devices.PILOT_FOV, (0.022, 0.0, 0.012), tilt,
                            classes=GATE_CLASSES)
    print("Video window open (q = quit, s = snapshot, c = pick another camera next time).")
    if not feed.fix.calibrated:
        print("Not calibrated yet: distances are rough until you run '4 - Calibrate the camera'.")
    shown, t0 = 0, time.time()
    while True:
        got = feed.frames()
        if not got:
            time.sleep(0.005)
            if time.time() - t0 > 3 and shown == 0:
                print("No picture yet - is the receiver/goggles on the drone's channel and the drone powered?")
                t0 = time.time()
            continue
        frame = got[-1][1]
        found = detector.detect(frame)
        view = GateDetector.draw(frame.copy(), found)
        shown += 1
        cv2.putText(view, f"gates: {len(found)}" + ("" if feed.fix.calibrated else "   (not calibrated)"),
                    (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.imshow("Air65 video check  (q quit, s snapshot)", view)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            os.makedirs(os.path.join(devices.ROOT, "logs"), exist_ok=True)
            name = os.path.join(devices.ROOT, "logs", f"snapshot_{int(time.time())}.png")
            cv2.imwrite(name, frame)
            print(f"saved {name}")
        if key == ord("c"):
            settings.pop("camera", None)
            devices.save_settings(settings)
            print("Camera choice cleared - you'll be asked next time.")
    feed.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
