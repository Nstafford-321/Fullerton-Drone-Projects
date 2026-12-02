"""Synthetic gate dataset (YOLO-pose format: box + 4 corner keypoints) rendered by the simulator.

Domain randomisation in the spirit of the AI-Grand-Prix teams (synthetic-only training):
  - distance 0.8-10 m, approach angle +-55 deg, camera height 40-220 cm, roll / pitch jitter
  - gate colours: random hues + LED-ish neon (orange, amber, magenta, cyan, white) + black
  - gate styles: thin frame, wide AI-GP banner frame, tall stands, different openings
  - backgrounds: random floor / wall colours and noise textures, clutter boxes, door frames
  - multi-gate scenes, gates seen through gates, occlusion patches, image-edge truncation
  - photometric: brightness / contrast / gamma, motion blur, sensor noise, JPEG artefacts, colour cast

    python tools/make_gate_dataset.py --n 2400 --out datasets/gates
"""

import argparse
import math
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tello_core import config, sim  # noqa: E402

LED = [(0, 110, 255), (0, 170, 255), (255, 0, 220), (255, 230, 0), (255, 255, 255)]   # BGR neon-ish
NOODLE_SHARE = 0.45      # share of scenes with the real classroom gates (open-bottom pool-noodle frames)


def gate_color(rng):
    r = rng.random()
    if r < 0.35:
        c = np.array(LED[int(rng.integers(0, len(LED)))], float)
        return tuple(int(v) for v in np.clip(c * rng.uniform(0.75, 1.0) + rng.normal(0, 12, 3), 0, 255))
    return sim.rand_gate_color(rng)


def texture(rng, h, w):
    base = np.array(rng.uniform(30, 230, 3))
    small = rng.normal(0, rng.uniform(5, 40), (max(2, h // 40), max(2, w // 40), 3))
    noise = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    img = np.clip(base + noise, 0, 255).astype(np.uint8)
    for _ in range(int(rng.integers(0, 6))):                       # warehouse clutter: shelves, posters, lights
        x1, y1 = int(rng.integers(0, w)), int(rng.integers(0, h))
        x2, y2 = x1 + int(rng.integers(20, w // 3)), y1 + int(rng.integers(10, h // 3))
        cv2.rectangle(img, (x1, y1), (x2, y2), tuple(int(v) for v in rng.uniform(0, 255, 3)), -1)
    return img


def photometric(img, rng):
    img = img.astype(np.float32)
    img = img * rng.uniform(0.6, 1.35) + rng.uniform(-35, 35)              # contrast / brightness
    img = img * rng.uniform(0.85, 1.15, 3)                                  # colour cast
    img = 255 * (np.clip(img, 0, 255) / 255) ** rng.uniform(0.75, 1.35)     # gamma
    if rng.random() < 0.3:              # AI-GP VQ1: DESATURATED environment -> gates must be found by shape too
        grey = img.mean(axis=2, keepdims=True)
        img = grey + (img - grey) * rng.uniform(0.0, 0.5)
    if rng.random() < 0.35:             # AI-GP VQ2: COMPLEX LIGHTING - uneven light, a hot spot or a shadow band
        H, W = img.shape[:2]
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        kind = rng.integers(0, 3)
        if kind == 0:                                                       # light gradient across the frame
            a = rng.uniform(0, 2 * np.pi)
            g = (np.cos(a) * xx / W + np.sin(a) * yy / H)
            light = 1.0 + rng.uniform(0.3, 0.7) * (g - g.mean())
        elif kind == 1:                                                     # spotlight / window glare
            cx, cy, r = rng.uniform(0, W), rng.uniform(0, H), rng.uniform(0.15, 0.5) * W
            light = 0.65 + rng.uniform(0.5, 1.0) * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r * r))
        else:                                                               # hard shadow band
            x0 = rng.uniform(0, W)
            light = np.where(np.abs(xx - x0) < rng.uniform(0.08, 0.25) * W, rng.uniform(0.35, 0.6), 1.0)
        img = img * light[..., None]
    if rng.random() < 0.4:                                                  # motion blur
        k = int(rng.integers(3, 13))
        ker = np.zeros((k, k), np.float32)
        ang = rng.uniform(0, 180)
        cv2.line(ker, (0, k // 2), (k - 1, k // 2), 1.0, 1)
        M = cv2.getRotationMatrix2D((k / 2, k / 2), ang, 1.0)
        ker = cv2.warpAffine(ker, M, (k, k))
        img = cv2.filter2D(img, -1, ker / max(ker.sum(), 1e-6))
    img = img + rng.normal(0, rng.uniform(0, 9), img.shape)                 # sensor noise
    img = np.clip(img, 0, 255).astype(np.uint8)
    if rng.random() < 0.5:
        ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(35, 90))])
        img = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return img


def make_ladder(rng):
    """A stacked LADDER (2-3 gates on top of one another, shared bars) somewhere ahead - every opening a label."""
    levels = int(rng.choice([2, 2, 3]))
    d = rng.uniform(150, 800)
    brg = rng.uniform(-30, 30)
    opening = float(rng.uniform(50, 110))
    bar = float(opening * rng.uniform(0.1, 0.2))
    yaw = float(brg + rng.uniform(-45, 45))
    col = gate_color(rng)
    x, y = d * math.cos(math.radians(brg)), d * math.sin(math.radians(brg))
    gates = []
    for k in range(levels):
        gates.append(sim.SimObject(f"lad{k}", "gate", (x, y, float(rng.uniform(0, 30)) + k * (opening + bar)),
                                   (10, 80, 80), col, kind="gate", yaw=yaw, opening=opening, bar=bar))
    return gates


NOODLE = [(140, 60, 225), (170, 80, 235), (190, 170, 60), (200, 160, 40), (220, 120, 40), (40, 140, 240)]  # BGR


def noodle_gate(rng, name, x, y, z, yaw, opening=None, up=None):
    """The classroom's real gate (11-05 photos): pool-noodle top bar + posts on white PVC T-feet, NO bottom bar."""
    col = NOODLE[int(rng.integers(len(NOODLE)))]
    col = tuple(int(min(255, max(0, c + rng.normal(0, 18)))) for c in col)
    op = float(opening or rng.uniform(52, 72))
    g = sim.SimObject(name, "gate", (x, y, z), (10, 80, 80), col, kind="gate", yaw=yaw, opening=op,
                      bar=float(rng.uniform(8, 12)))
    g.open_bottom = True
    g.corner_color = (235, 235, 235)
    g.up_ext = float(up if up is not None else (rng.uniform(20, 70) if rng.random() < 0.4 else 0.0))
    return g


def make_noodle_scene(rng):
    """1-3 noodle gates (sometimes a 2-high stack, like the real course) in front of the camera."""
    gates = []
    for i in range(int(rng.choice([1, 1, 2, 2, 3]))):
        d = rng.uniform(70, 700)
        brg = rng.uniform(-35, 35) if i == 0 else rng.uniform(-60, 60)
        x, y = d * math.cos(math.radians(brg)), d * math.sin(math.radians(brg))
        yaw = float(brg + rng.uniform(-50, 50))
        z = float(rng.uniform(0, 25))                              # opening bottom = z + bar (PVC below)
        g = noodle_gate(rng, f"nd{i}", x, y, z, yaw)
        gates.append(g)
        if rng.random() < 0.35:                                    # stacked: a second gate on top of it
            gates.append(noodle_gate(rng, f"nd{i}u", x, y, z + g.opening + g.bar, yaw, g.opening, up=0.0))
    objs = list(gates)
    if rng.random() < 0.5:
        objs += sim.scene_distractors(rng, gates)
    return objs, gates


def make_scene(rng):
    """Gates (+ distractors) placed in front of a camera at the origin facing +x."""
    if rng.random() < NOODLE_SHARE:
        return make_noodle_scene(rng)
    objs, gates = [], []
    if rng.random() < 0.2:                                        # stacked ladder frames
        lad = make_ladder(rng)
        objs += lad
        gates += lad
    n = int(rng.choice([1, 1, 1, 2, 2, 3, 4])) - (1 if gates else 0)
    for i in range(n):
        d = rng.uniform(80, 1000)
        brg = rng.uniform(-38, 38) if i == 0 else rng.uniform(-60, 60)
        style = rng.random()
        opening = float(rng.uniform(50, 160))
        bar = float(opening * (rng.uniform(0.35, 0.55) if style < 0.35 else rng.uniform(0.08, 0.2)))  # AI-GP banner vs frame
        z = float(rng.uniform(0, 140))
        g = sim.SimObject(f"gate{i}", "gate", (d * math.cos(math.radians(brg)), d * math.sin(math.radians(brg)), z),
                          (10, 80, 80), gate_color(rng), kind="gate", yaw=float(brg + rng.uniform(-55, 55)),
                          opening=opening, bar=bar)
        objs.append(g)
        gates.append(g)
    if rng.random() < 0.5:
        objs += sim.scene_distractors(rng, gates)
    return objs, gates


def corners_px(world, g):
    """Image corners (TL, TR, BR, BL) of a gate's opening + visibility flags, from the sim camera."""
    t, pos, yaw, pitch = world.delayed_pose(0)
    c = g.bbox_corners(world.t)                   # 4 opening corners: (-s,-z) (-s,+z) (+s,-z) (+s,+z)
    cam = world.cam.to_cam(c, pos, yaw)
    if np.any(cam[:, 0] < 10):
        return None
    uv = world.cam.project(cam, pitch)
    # bbox_corners order: right*s for s in (-1,1), z in (-1,1) -> (L,B) (L,T) (R,B) (R,T) in gate frame
    L_B, L_T, R_B, R_T = uv
    return np.array([L_T, R_T, R_B, L_B])


def label_line(q, W, H, cls=0):
    q = q.copy()
    x1, y1 = q.min(axis=0)
    x2, y2 = q.max(axis=0)
    bx1, by1, bx2, by2 = max(x1, 0), max(y1, 0), min(x2, W), min(y2, H)
    if bx2 - bx1 < 6 or by2 - by1 < 6:
        return None
    vis_area = (bx2 - bx1) * (by2 - by1) / max((x2 - x1) * (y2 - y1), 1)
    if vis_area < 0.35:
        return None
    kp = []
    for x, y in q:
        v = 2 if (0 <= x < W and 0 <= y < H) else 0
        kp += [x / W if v else 0.0, y / H if v else 0.0, v]
    cx, cy, w, h = (bx1 + bx2) / 2 / W, (by1 + by2) / 2 / H, (bx2 - bx1) / W, (by2 - by1) / H
    return f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f} " + " ".join(f"{v:.6f}" if isinstance(v, float) else str(v) for v in kp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2400)
    ap.add_argument("--out", default="datasets/gates")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--val", type=float, default=0.12)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    W, H = config.FRAME_W, config.FRAME_H
    for split in ("train", "val"):
        os.makedirs(os.path.join(a.out, "images", split), exist_ok=True)
        os.makedirs(os.path.join(a.out, "labels", split), exist_ok=True)
    made = 0
    i = 0
    while made < a.n:
        i += 1
        objs, gates = make_scene(rng)
        w = sim.SimWorld(objs, seed=int(rng.integers(1e9)), wind=False)
        w.pos[:] = (0, 0, rng.uniform(40, 220))
        w.history.clear()
        w.history.append((0.0, w.pos.copy(), float(rng.uniform(-6, 6)), float(rng.uniform(-12, 12))))
        img = w.render(latency=0)
        if rng.random() < 0.75:                                   # replace sky / floor with random textures
            sky = (np.abs(img.astype(int) - img[2, 2].astype(int)).sum(axis=2) < 40)
            floor_c = np.array([95, 110, 105])
            floor = (np.abs(img.astype(int) - floor_c).sum(axis=2) < 50)
            img[sky] = texture(rng, H, W)[sky]
            img[floor] = texture(rng, H, W)[floor]
        if rng.random() < 0.2:                                    # roll: hand-held / banking camera
            M = cv2.getRotationMatrix2D((W / 2, H / 2), rng.uniform(-12, 12), 1.0)
            img = cv2.warpAffine(img, M, (W, H), borderMode=cv2.BORDER_REFLECT)
        else:
            M = None
        lines = []
        for g in gates:
            q = corners_px(w, g)
            if q is None:
                continue
            if M is not None:
                q = (M[:, :2] @ q.T).T + M[:, 2]
            ln = label_line(q, W, H)
            if ln:
                lines.append(ln)
        if rng.random() < 0.3 and lines:                          # occlusion patches
            for _ in range(int(rng.integers(1, 3))):
                x1, y1 = int(rng.integers(0, W)), int(rng.integers(0, H))
                cv2.rectangle(img, (x1, y1), (x1 + int(rng.integers(30, 220)), y1 + int(rng.integers(30, 220))),
                              tuple(int(v) for v in rng.uniform(0, 255, 3)), -1)
        img = photometric(img, rng)
        if not lines and rng.random() > 0.20:                     # keep ~20 % empty frames (negatives: "no gate")
            continue
        split = "val" if rng.random() < a.val else "train"
        name = f"g{made:05d}"
        cv2.imwrite(os.path.join(a.out, "images", split, name + ".jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        with open(os.path.join(a.out, "labels", split, name + ".txt"), "w") as f:
            f.write("\n".join(lines))
        made += 1
        if made % 200 == 0:
            print(f"{made}/{a.n}", flush=True)
    yaml = os.path.join(a.out, "gates.yaml")
    with open(yaml, "w") as f:
        f.write(f"path: {os.path.abspath(a.out)}\ntrain: images/train\nval: images/val\n"
                "kpt_shape: [4, 3]\nflip_idx: [1, 0, 3, 2]\nnames:\n  0: gate\n")
    print("done ->", yaml)


if __name__ == "__main__":
    main()
