"""Flight data collection: camera frames + auto-labels + telemetry, ready for training.

Press REC (touch button / N key) in any mode. Every 1/REC_FPS seconds it saves:
    datasets/flights/<session>/images/000123.jpg
    datasets/flights/<session>/labels_people/000123.txt   YOLO boxes   (class 0 = person)
    datasets/flights/<session>/labels_gates/000123.txt    YOLO-pose    (class 0 = gate, 4 corner keypoints)
    datasets/flights/<session>/meta.csv                   time, mode, status, telemetry, rc
The labels come from the live detectors, so they are a head start, not ground truth - fix the
mistakes (e.g. in CVAT / Roboflow / Label Studio) and add the images to a training set.
"""

import csv
import os
import time
from datetime import datetime

import cv2

from . import config


class DataRecorder:
    def __init__(self, log=print):
        self.log = log
        self.on = False
        self.n = 0
        self._last = 0.0
        self.dir = None
        self._csv = None
        self._w = None

    def toggle(self):
        self.stop() if self.on else self.start()

    def start(self):
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.dir = os.path.join(config.DATASET_DIR, stamp)
        for sub in ("images", "labels_people", "labels_gates"):
            os.makedirs(os.path.join(self.dir, sub), exist_ok=True)
        self._csv = open(os.path.join(self.dir, "meta.csv"), "w", newline="")
        self._w = csv.writer(self._csv)
        self._w.writerow(["idx", "t", "mode", "status", "flying", "bat", "h", "tof", "pitch", "roll", "yaw",
                          "vgx", "vgy", "lr", "fb", "ud", "yw", "people", "gates"])
        self.n = 0
        self.on = True
        self.log(f"[rec] recording training data -> {self.dir}")

    def stop(self):
        if not self.on:
            return
        self.on = False
        self._csv.close()
        self.log(f"[rec] stopped: {self.n} frames in {self.dir}")

    def record(self, t, frame, dets, gate_dets, state, mode, status, rc):
        if not self.on or frame is None or t - self._last < 1.0 / config.REC_FPS:
            return
        self._last = t
        H, W = frame.shape[:2]
        name = f"{self.n:06d}"
        cv2.imwrite(os.path.join(self.dir, "images", name + ".jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
        people = [d for d in dets if d.cls == "person"]
        with open(os.path.join(self.dir, "labels_people", name + ".txt"), "w") as f:
            for d in people:
                x1, y1, x2, y2 = (max(0.0, min(v, lim)) for v, lim in zip(d.box, (W, H, W, H)))
                if x2 - x1 > 2 and y2 - y1 > 2:
                    f.write(f"0 {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}\n")
        with open(os.path.join(self.dir, "labels_gates", name + ".txt"), "w") as f:
            for g in gate_dets:
                if g.keypoints is None or len(g.keypoints) != 4:
                    continue
                from .detection import order_quad
                q = order_quad(g.keypoints)
                x1, y1 = q.min(axis=0)
                x2, y2 = q.max(axis=0)
                kp = " ".join(f"{x / W:.6f} {y / H:.6f} 2" for x, y in q)
                f.write(f"0 {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f} {kp}\n")
        self._w.writerow([self.n, round(t, 3), mode, status, int(state.is_flying), state.battery, state.height,
                          state.tof, state.pitch, state.roll, state.yaw, state.vgx, state.vgy, *rc,
                          len(people), len(gate_dets)])
        self.n += 1
        if self.n % 50 == 0:
            self._csv.flush()
