"""Train the learned gate detector (YOLO11n-pose: box + 4 opening corners) on synthetic sim renders.

    python tools/train_gate_detector.py                 # make 2400 images (if missing), train, export, install
    python tools/train_gate_detector.py --epochs 80 --n 4000
    python tools/train_gate_detector.py --add-real datasets/flights/<session>   # + your corrected real frames

Runs on the CPU (a few hours on a laptop; leave it in the background). Result is installed to
models/gate_pose.pt and models/gate_pose_openvino_model (fast CPU inference), which the race mode
then fuses with the colour-agnostic finder automatically.
"""

import argparse
import glob
import os
import shutil
import subprocess
import sys
import time

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="datasets/gates")
    ap.add_argument("--n", type=int, default=2400)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--add-real", default=None, help="a REC session folder with corrected labels_gates/")
    ap.add_argument("--add-hard", default=None, help="hard examples from tools/mine_hard_negatives.py (folder)")
    ap.add_argument("--base", default="yolo11n-pose.pt", help="start from these weights (e.g. models/gate_pose.pt "
                                                                 "to fine-tune the current model)")
    ap.add_argument("--no-install", action="store_true", help="keep the result in runs_gates/ (bench it first)")
    ap.add_argument("--name", default="gate_pose")
    a = ap.parse_args()
    os.chdir(ROOT)
    yaml = os.path.join(a.data, "gates.yaml")
    if not os.path.exists(yaml):
        subprocess.check_call([sys.executable, "tools/make_gate_dataset.py", "--n", str(a.n), "--out", a.data])
    if a.add_hard:                                    # mined hard negatives / missed gates, x2 (they matter most)
        for img in glob.glob(os.path.join(a.add_hard, "images", "train", "*.jpg")):
            lab = img.replace(os.sep + "images" + os.sep, os.sep + "labels" + os.sep).replace(".jpg", ".txt")
            if os.path.exists(lab):
                for k in range(2):
                    name = f"hard{k}_" + os.path.basename(img)
                    shutil.copy(img, os.path.join(a.data, "images", "train", name))
                    shutil.copy(lab, os.path.join(a.data, "labels", "train", name.replace(".jpg", ".txt")))
    if a.add_real:
        for img in glob.glob(os.path.join(a.add_real, "images", "*.jpg")):
            lab = img.replace("images", "labels_gates").replace(".jpg", ".txt")
            if os.path.exists(lab) and os.path.getsize(lab) > 0:
                name = "real_" + os.path.basename(img)
                shutil.copy(img, os.path.join(a.data, "images", "train", name))
                shutil.copy(lab, os.path.join(a.data, "labels", "train", name.replace(".jpg", ".txt")))
    from ultralytics import YOLO
    t0 = time.time()
    m = YOLO(a.base)
    res = m.train(data=yaml, imgsz=a.imgsz, epochs=a.epochs, patience=15, batch=16, device=a.device, workers=4,
                  project="runs_gates", name=a.name, exist_ok=True, plots=True, verbose=False,
                  degrees=8, translate=0.1, scale=0.4, fliplr=0.5, mosaic=0.8, hsv_h=0.5, hsv_s=0.6, hsv_v=0.5)
    best = os.path.join(str(res.save_dir), "weights", "best.pt")
    if a.no_install:
        print(f"trained -> {best}  (not installed: python tools/bench_gate_detector.py --model {best})")
    else:
        install(best, a.imgsz)
    print(f"done in {(time.time() - t0) / 60:.0f} min")


def install(best, imgsz=320):
    from ultralytics import YOLO
    os.makedirs("models", exist_ok=True)
    shutil.copy(best, "models/gate_pose.pt")
    out = YOLO("models/gate_pose.pt").export(format="openvino", imgsz=imgsz, dynamic=False)
    dst = "models/gate_pose_openvino_model"
    if os.path.abspath(out) != os.path.abspath(dst):
        shutil.rmtree(dst, ignore_errors=True)
        shutil.move(out, dst)
    print("installed models/gate_pose.pt and", dst)


if __name__ == "__main__":
    main()
