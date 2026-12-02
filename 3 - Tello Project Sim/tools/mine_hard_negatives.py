"""HARD-NEGATIVE MINING for the gate vision - find the frames the classic gate finder gets WRONG and keep them.

Renders thousands of simulator frames in tricky scenes, runs the finder, compares with the simulator's ground truth
(the exact corners of every gate opening) and saves:
  hard negatives  - frames where it fired on something that is NOT a gate (doors, posters, floor grids, logos,
                    shelves, a far gate's fragment...)
  hard positives  - frames where a fully visible gate was MISSED
both with correct YOLO-pose labels, ready to add to a training set (tools/train_gate_detector.py), plus a report
of precision / recall per scene type - the detector's weak spots in numbers.

  python tools/mine_hard_negatives.py --n 600                       # -> datasets/gates_hard + report
  python tools/mine_hard_negatives.py --n 300 --scenes floor,logos
"""

import argparse
import json
import math
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "tools"))
os.chdir(HERE)

from tello_core import config, courselib, sim  # noqa: E402
from tello_core.detection import GateFinder  # noqa: E402
import make_gate_dataset as mg  # noqa: E402

SCENES = ["courses", "ladders", "doors", "posters", "floor", "logos", "clutter"]


def _distractor_objs(rng, kind):
    """Things that look a bit like gates."""
    objs = []
    for k in range(int(rng.integers(2, 6))):
        ang, d = rng.uniform(-0.7, 0.7), rng.uniform(200, 900)
        x, y = d * math.cos(ang), d * math.sin(ang)
        if kind == "doors":
            o = sim.SimObject(f"door{k}", "frame", (x, y, 0), (10, 90, 210), sim.rand_gate_color(rng), kind="gate",
                              yaw=float(rng.uniform(-60, 60)), opening=float(rng.uniform(70, 100)),
                              bar=float(rng.uniform(6, 14)))
            o.opening_h = float(rng.uniform(170, 220))           # tall: a door, not a gate
        elif kind == "posters":
            o = sim.SimObject(f"poster{k}", "box", (x, y, float(rng.uniform(40, 150))),
                              (4, float(rng.uniform(60, 140)), float(rng.uniform(60, 140))), sim.rand_gate_color(rng))
        else:                                                   # shelves / boxes
            o = sim.SimObject(f"box{k}", "box", (x, y, 0), (float(rng.uniform(30, 80)), float(rng.uniform(30, 120)),
                                                           float(rng.uniform(40, 200))), sim.rand_gate_color(rng))
        objs.append(o)
    return objs


def build_world(rng, kind):
    w = sim.SimWorld([], seed=int(rng.integers(1e9)), wind=False)
    if kind == "courses":
        name = str(rng.choice(list(courselib.LIBRARY)))         # one of the simulator courses
        courselib.install(w, name, seed=int(rng.integers(1e6)), log=lambda m: None)
        gates = [o for o in w.objects if o.kind == "gate" and o.cls == "gate"]
        p = gates[int(rng.integers(0, len(gates)))]
        a = math.radians(p.yaw + rng.uniform(-50, 50))
        d = rng.uniform(120, 700)
        pos = np.array([p.pos[0] - d * math.cos(a), p.pos[1] - d * math.sin(a), rng.uniform(50, 220)])
        yaw = math.degrees(a) + rng.uniform(-25, 25)
        return w, pos, yaw, name
    objs = []
    if kind == "ladders":
        objs += mg.make_ladder(rng)
    elif kind in ("doors", "posters", "clutter"):
        objs += _distractor_objs(rng, kind)
        if rng.random() < 0.5:
            objs += mg.make_scene(rng)[0][:2]
    elif kind == "floor":                                       # low camera, steep down-look over the floor grid
        if rng.random() < 0.6:
            objs += mg.make_scene(rng)[0][:1]
    elif kind == "logos":
        objs += mg.make_scene(rng)[0][:2]
    w.objects = objs
    if kind == "logos":
        w.no_billboards = False
        sim.add_branding(w, billboards=True, gate_tags=True, pad=True)
    pitch_bias = -12 if kind == "floor" else 0
    return w, np.array([0.0, 0.0, rng.uniform(40, 200)]), float(rng.uniform(-10, 10)), kind, pitch_bias


def truth(w, pos, yaw, pitch):
    """Ground-truth opening quads of every real gate (not doors) fully in front of the camera."""
    out = []
    w.history.clear()
    w.history.append((0.0, np.array(pos, float), yaw, pitch))
    for g in w.objects:
        if g.kind != "gate" or g.cls != "gate":
            continue
        q = mg.corners_px(w, g)
        if q is None:
            continue
        x1, y1 = q.min(axis=0)
        x2, y2 = q.max(axis=0)
        inside = x1 >= 2 and y1 >= 2 and x2 <= config.FRAME_W - 2 and y2 <= config.FRAME_H - 2
        out.append((q, (x1, y1, x2, y2), inside))
    return out


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=600, help="frames to test")
    ap.add_argument("--out", default="datasets/gates_hard")
    ap.add_argument("--scenes", default=",".join(SCENES))
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--detector", default="finder", help="'finder' (classic) or a learned model .pt to evaluate")
    ap.add_argument("--no-save", action="store_true", help="evaluate only (no hard examples written)")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    kinds = a.scenes.split(",")
    for sub in ("images/train", "labels/train"):
        os.makedirs(os.path.join(a.out, sub), exist_ok=True)
    stats = {k: {"frames": 0, "tp": 0, "fp": 0, "fn": 0, "saved": 0} for k in kinds}
    t0 = time.time()
    saved = 0
    for i in range(a.n):
        kind = kinds[i % len(kinds)]
        built = build_world(rng, kind)
        w, pos, yaw = built[0], built[1], built[2]
        pitch = float(rng.uniform(-10, 10)) + (built[4] if len(built) > 4 else 0)
        gt = truth(w, pos, yaw, pitch)
        img = w.render_pose(pos, yaw, pitch, branded=(kind == "logos"))
        img = mg.photometric(img, rng) if rng.random() < 0.7 else img
        if a.detector == "finder":
            finder = GateFinder()
        else:
            if "learned" not in globals():
                from tello_core.detection import YoloGateDetector
                globals()["learned"] = YoloGateDetector(a.detector)
            finder = globals()["learned"]
            finder._tracker = GateFinder()                       # fresh ids per frame
        for _ in range(config.GATE_CONFIRM_FRAMES):              # the finder confirms over frames
            dets = finder.detect(img)
        s = stats[kind]
        s["frames"] += 1
        used = set()
        fp = 0
        for d in dets:
            best = max(range(len(gt)), key=lambda k: iou(d.box, gt[k][1]), default=None)
            if best is not None and iou(d.box, gt[best][1]) >= 0.4 and best not in used:
                used.add(best)
                s["tp"] += 1
            else:
                fp += 1
        fn = sum(1 for k, (_, _, inside) in enumerate(gt) if inside and k not in used)
        s["fp"] += fp
        s["fn"] += fn
        if (fp or fn) and not a.no_save:                          # a hard example: keep it with correct labels
            lines = [mg.label_line(q, config.FRAME_W, config.FRAME_H) for q, _, _ in gt]
            name = f"hard_{kind}_{i:05d}"
            cv2.imwrite(os.path.join(a.out, "images/train", name + ".jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            with open(os.path.join(a.out, "labels/train", name + ".txt"), "w") as f:
                f.write("\n".join(ln for ln in lines if ln))
            s["saved"] += 1
            saved += 1
        if (i + 1) % 100 == 0:
            print(f"{i + 1}/{a.n}  hard examples so far {saved}", flush=True)
    print(f"\n{'scene':10s} {'frames':>6s} {'precision':>9s} {'recall':>7s} {'false+':>6s} {'missed':>6s} {'saved':>5s}")
    for k, s in stats.items():
        p = s["tp"] / max(1, s["tp"] + s["fp"])
        r = s["tp"] / max(1, s["tp"] + s["fn"])
        print(f"{k:10s} {s['frames']:6d} {p:9.2f} {r:7.2f} {s['fp']:6d} {s['fn']:6d} {s['saved']:5d}")
    rep = os.path.join(a.out, f"report_{time.strftime('%Y%m%d_%H%M%S')}.json")
    with open(rep, "w") as f:
        json.dump({"stats": stats, "n": a.n, "seconds": round(time.time() - t0)}, f, indent=1)
    with open(os.path.join(a.out, "gates_hard.yaml"), "w") as f:
        f.write(f"path: {os.path.abspath(a.out)}\ntrain: images/train\nval: images/train\n"
                "kpt_shape: [4, 3]\nflip_idx: [1, 0, 3, 2]\nnames:\n  0: gate\n")
    print(f"\n{saved} hard examples -> {a.out}   report -> {rep}")


if __name__ == "__main__":
    main()
