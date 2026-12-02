"""Tune the fixed-colour gate detector (--gate-detector color) on your real gates. The motors never start.

    python gate_tuner.py                 # Tello camera (laptop on the TELLO-XXXXXX Wi-Fi)
    python gate_tuner.py --webcam 0      # laptop camera
    python gate_tuner.py --image gate.jpg

CLICK on the gate's frame to pick its colour, fine-tune with the sliders until only the gate is white in the
MASK window and the green box sits on the opening. S = save to tello_core/config.py, Q / ESC = quit.
"""

import argparse
import os
import re
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tello_core import config  # noqa: E402
from tello_core.detection import GateColorDetector  # noqa: E402

WIN, MASK = "GATE TUNER", "MASK"
SLIDERS = [("H lo", 0, 179), ("H hi", 1, 179), ("S lo", 2, 255), ("S hi", 3, 255), ("V lo", 4, 255), ("V hi", 5, 255)]


def source(a):
    if a.image:
        img = cv2.imread(a.image)
        if img is None:
            sys.exit(f"cannot read {a.image}")
        return (lambda: img.copy()), (lambda: None)
    if a.webcam is not None:
        cap = cv2.VideoCapture(a.webcam, cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
        return (lambda: cap.read()[1]), cap.release
    from djitellopy import Tello
    t = Tello()
    t.connect()
    print(f"Tello battery {t.get_battery()}% - video only, the motors stay off")
    t.streamon()
    fr = t.get_frame_read()

    def frame():
        f = fr.frame
        return None if f is None else cv2.cvtColor(f, cv2.COLOR_RGB2BGR)   # djitellopy decodes to RGB

    def close():
        t.streamoff()
        t.end()
    return frame, close


def save(lo, hi):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tello_core", "config.py")
    with open(path, encoding="utf-8") as f:
        txt = f.read()
    txt = re.sub(r"^GATE_HSV_LO = \([^)]*\)", f"GATE_HSV_LO = {tuple(int(v) for v in lo)}", txt, flags=re.M)
    txt = re.sub(r"^GATE_HSV_HI = \([^)]*\)", f"GATE_HSV_HI = {tuple(int(v) for v in hi)}", txt, flags=re.M)
    with open(path, "w", encoding="utf-8") as f:
        f.write(txt)
    print(f"saved GATE_HSV_LO = {tuple(lo)}  GATE_HSV_HI = {tuple(hi)}  -> run with --gate-detector color")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--webcam", type=int, default=None)
    ap.add_argument("--image", default=None)
    a = ap.parse_args()
    grab, close = source(a)
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.namedWindow(MASK, cv2.WINDOW_NORMAL)
    init = list(config.GATE_HSV_LO[:1]) + list(config.GATE_HSV_HI[:1]) + [config.GATE_HSV_LO[1], config.GATE_HSV_HI[1],
                                                                          config.GATE_HSV_LO[2], config.GATE_HSV_HI[2]]
    for (name, i, top) in SLIDERS:
        cv2.createTrackbar(name, WIN, int(init[i]), top, lambda v: None)
    last = {"hsv": None}

    def pick(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and last["hsv"] is not None:
            h, s, v = (int(c) for c in last["hsv"][y, x])
            vals = [(h - 10) % 180, (h + 10) % 180, max(60, s - 70), 255, max(50, v - 90), 255]
            for (name, i, _), val in zip(SLIDERS, vals):
                cv2.setTrackbarPos(name, WIN, val)
            print(f"picked HSV ({h}, {s}, {v}) at ({x}, {y})")
    cv2.setMouseCallback(WIN, pick)
    det = GateColorDetector()
    try:
        while True:
            img = grab()
            if img is None:
                if cv2.waitKey(30) & 0xFF in (ord("q"), 27):
                    break
                continue
            last["hsv"] = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            v = [cv2.getTrackbarPos(n, WIN) for n, _, _ in SLIDERS]
            lo, hi = (v[0], v[2], v[4]), (v[1], v[3], v[5])      # hue lo > hi = red wrapping around 180
            det.set_hsv(lo, hi)
            dets = det.detect(img)
            show = img.copy()
            for d in dets:
                x1, y1, x2, y2 = (int(c) for c in d.box)
                cv2.rectangle(show, (x1, y1), (x2, y2), (0, 255, 0), 2)
                if d.keypoints is not None:
                    for px, py in np.asarray(d.keypoints, int):
                        cv2.circle(show, (px, py), 5, (0, 0, 255), -1)
            cv2.putText(show, f"LO {lo}  HI {hi}   gates: {len(dets)}   click = pick colour   S = save   Q = quit",
                        (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.imshow(WIN, show)
            if det.mask is not None:
                cv2.imshow(MASK, det.mask)
            k = cv2.waitKey(30) & 0xFF
            if k in (ord("q"), 27):
                break
            if k == ord("s"):
                save(lo, hi)
    finally:
        close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
