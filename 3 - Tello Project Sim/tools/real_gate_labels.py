"""REAL gate pictures -> YOLO-pose training labels (box + 4 opening corners), from what the racer saw in flight.

While racing real gates the app saves frames + every gate its finder outlined (DATA/Learning/Gate Pictures/<session>/
index.jsonl) and later appends what happened (gate passed / missed / timeout). A finder outline is trusted as a label
only when that gate was PASSED within the next few seconds - the racer flew through it, so it really was a gate and the
outline was good enough to fly by. Those frames are split into train / val by session (val = whole flights the model
never saw) for a fair real-world score.

    python tools/real_gate_labels.py                     # -> datasets/real_gates/{train,val}/{images,labels_gates}
    python tools/train_gate_detector.py --base models/gate_pose.pt --add-real datasets/real_gates/train --no-install

Nicholas Stafford, developed with Claude Code.
"""
import argparse
import glob
import json
import os
import shutil
import sys

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)


def labels_for_session(folder, before_s=4.0, min_conf=0.8, min_px=24, W=960, H=720):
    """[(image path, [label lines])] for the frames of one session that preceded a PASSED gate."""
    idx = os.path.join(folder, "index.jsonl")
    if not os.path.exists(idx):
        return []
    frames, passes = [], []
    with open(idx, encoding="utf-8") as fh:
        for line in fh:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("outcome") == "passed":
                passes.append(float(r["t"]))
            elif "file" in r:
                frames.append(r)
    out = []
    for r in frames:
        t = float(r.get("t", 0.0))
        if not any(0.0 <= p - t <= before_s for p in passes):
            continue
        lines = []
        for g in r.get("gates", []):
            q = g.get("quad")
            if not q or len(q) != 4 or float(g.get("conf", 0.0)) < min_conf:
                continue
            xs, ys = [p[0] for p in q], [p[1] for p in q]
            x1, x2, y1, y2 = max(0.0, min(xs)), min(W, max(xs)), max(0.0, min(ys)), min(H, max(ys))
            if x2 - x1 < min_px or y2 - y1 < min_px:
                continue
            kp = " ".join(f"{min(max(px / W, 0), 1):.6f} {min(max(py / H, 0), 1):.6f} 2" for px, py in q)
            lines.append(f"0 {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f} {kp}")
        img = os.path.join(folder, r["file"])
        if lines and os.path.exists(img):
            out.append((img, lines))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join(ROOT, "DATA", "Learning", "Gate Pictures"))
    ap.add_argument("--out", default=os.path.join(ROOT, "datasets", "real_gates"))
    ap.add_argument("--val-sessions", type=int, default=2, help="newest N sessions held out for validation")
    a = ap.parse_args()
    sessions = sorted(d for d in glob.glob(os.path.join(a.src, "*")) if os.path.isdir(d))
    if os.path.isdir(a.out):
        shutil.rmtree(a.out)
    counts = {"train": 0, "val": 0}
    for k, s in enumerate(sessions):
        split = "val" if k >= len(sessions) - a.val_sessions else "train"
        items = labels_for_session(s)
        if not items:
            continue
        di, dl = os.path.join(a.out, split, "images"), os.path.join(a.out, split, "labels_gates")
        os.makedirs(di, exist_ok=True)
        os.makedirs(dl, exist_ok=True)
        tag = os.path.basename(s).replace(" ", "_")
        for img, lines in items:
            name = f"{tag}_{os.path.basename(img)}"
            shutil.copy(img, os.path.join(di, name))
            with open(os.path.join(dl, name.replace(".jpg", ".txt")), "w") as fh:
                fh.write("\n".join(lines) + "\n")
            counts[split] += 1
        print(f"{split:5s} {os.path.basename(s)}: {len(items)} frames")
    print(f"-> {a.out}: train {counts['train']}, val {counts['val']}")


if __name__ == "__main__":
    main()
