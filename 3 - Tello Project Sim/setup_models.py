"""One-time setup on a new laptop: download + export every model the apps use.

    python setup_models.py

  - YOLO person/pose + object detectors (yolo11n-pose, yolo26n-pose, yolo26n, yolo11n), exported to
    OpenVINO (~1.5x faster on a laptop CPU than the PyTorch files)
  - MediaPipe hand landmarker + gesture recognizer
The apps pick the fastest model that exists (config.YOLO_*_CANDIDATES). Internet needed once.
"""

import os
import shutil
import urllib.request

os.chdir(os.path.dirname(os.path.abspath(__file__)))

MP = {
    "hand_landmarker.task": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
    "gesture_recognizer.task": "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task",
}


def main():
    for f, url in MP.items():
        if not os.path.exists(f):
            print("downloading", f)
            urllib.request.urlretrieve(url, f)
    from ultralytics import YOLO
    for name in ("yolo11n-pose", "yolo26n-pose", "yolo26n", "yolo11n"):
        ov = f"{name}_openvino_model"
        if os.path.exists(ov):
            print("ok", ov)
            continue
        try:
            out = YOLO(f"{name}.pt").export(format="openvino", imgsz=480, dynamic=False)
            if os.path.abspath(out) != os.path.abspath(ov):
                shutil.move(out, ov)
            print("exported", ov)
        except Exception as e:
            print(f"could not export {name} ({e}) - the .pt file will be used instead")
    print("\nall set. Optional: python tools/train_gate_detector.py  (learned gate detector, runs for hours)")


if __name__ == "__main__":
    main()
