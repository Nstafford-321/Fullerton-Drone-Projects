"""Depth accuracy against the simulator's GROUND TRUTH (SimWorld.render_depth).

Short flights (a few depth frames at DEPTH_HZ) through many simulator scenes / seeds. Every frame: the camera image
-> Depth Anything V2 (the real drone's depth path) -> metric depth by each METHOD, compared with the true depth.

    python tools/depth_eval.py                                   # all scenes, seeds 1-6, all methods
    python tools/depth_eval.py --scenes race,room --seeds 1-3 --frames 8
    python tools/depth_eval.py --cache scratch/depthcache        # network outputs cached: re-runs take seconds
    LAB_SET="DEPTH_STEREO_MIN_PARALLAX_DEG=1.5" python tools/depth_eval.py --methods robust+stereo

Methods (all share one network inference per frame; 'ms' is the method's own cost on top of the network):
    floor          the old pipeline: floor fit on the lower image rows (FloorScale, DEPTH_SCALE_FIT="floor")
    robust         grown floor + outlier rejection (DEPTH_SCALE_FIT="robust", the default)
    robust+stereo  robust + MOTION-STEREO anchors from the odometry pose change (DEPTH_STEREO=True)
    floor+stereo   lower-rows floor + motion-stereo anchors
Metrics:
    absrel   mean |est - true| / true over pixels with true depth <= 10 m (sky / beyond: not scored)
    d10/d25  share of those pixels within 10 % / 25 %
    obst     absrel on OBSTACLE pixels only (above the floor band, within OBST_VIS_MAX_CM) - what avoidance uses
    cover    share of scored pixels that got a depth at all
    corr     mean abs error of the corridor clearances (depth.corridors: centre / left / right) where the truth is
             within OBST_VIS_MAX_CM
    phantom  a corridor reads < AVOID_SLOW_CM while the truth is > 1.5x that (needless braking)
    missed   the truth is < AVOID_SLOW_CM while the corridor reads > 1.5x that (obstacle not seen in time)
Also: motion-stereo sparse points vs truth, and the gate PnP / depth cross-check (depth.gate_depth_check) on real
gates (true distance), scale phantoms (distance x0.6 / x1.7) and poster phantoms (a gate-sized square on a solid
object at about the right distance - only the 'hole' cue can catch those).
Odometry given to motion stereo is noisy like the real Tello's: per-flight scale error, cm jitter, yaw drift.
"""

import argparse
import ast
import json
import math
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tello_core import config, depth as dp, sim  # noqa: E402

EVAL_MAX_CM = 1000.0
METHODS = {                     # name -> (FloorScale mode, DEPTH_STEREO)
    "floor": ("floor", False),
    "robust": ("robust", False),
    "robust+stereo": ("robust", True),
    "floor+stereo": ("floor", True),
    "oracle": (None, False),    # NOT a method: the network with the best scale fitted on the truth = the ceiling
}                               # any scale fit can reach (what is left is the network's own shape error)


def oracle_metric(rel, gt):
    g = cv2.resize(gt, (rel.shape[1], rel.shape[0]), interpolation=cv2.INTER_NEAREST)
    ok = (g > 30) & (g <= EVAL_MAX_CM)
    A = np.stack([1.0 / g[ok], np.ones(ok.sum())], axis=1)
    (a, b), *_ = np.linalg.lstsq(A, rel[ok], rcond=None)
    fs = dp.FloorScale()
    fs.a, fs.b = float(a), float(b)
    return fs.metric(rel) if a > 0 else None
SCENES = ("playground", "race", "people", "follow", "lockon")


def apply_lab_set():
    for kv in os.environ.get("LAB_SET", "").split(";"):
        if kv.strip():
            k, v = kv.split("=", 1)
            try:
                v = ast.literal_eval(v.strip())
            except (ValueError, SyntaxError):
                v = v.strip()
            setattr(config, k.strip(), v)


def parse_seeds(s):
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


# ---------------------------------------------------------------- scenes + flights
def build_scene(name, rng):
    """(objects, start area (xmin, xmax, ymin, ymax) or None)."""
    if name == "playground":
        return sim.scene_playground(rng), None
    if name == "race":
        return sim.scene_race(rng, str(rng.choice(["random", "slalom", "loop", "ladder"]))) + \
            sim.scene_distractors(rng, None), None
    if name == "people":
        return sim.scene_people(rng, n=5), None
    if name == "follow":
        return sim.scene_follow(rng, "line"), None
    if name == "lockon":
        return sim.scene_lockon(rng)[0], None
    raise ValueError(name)


def plan_flight(objs, area, rng, n, dt):
    """True camera poses [(t, pos, yaw, pitch)] of a short flight toward something in the scene."""
    solid = [o for o in objs if o.cls not in ("wall",)]
    tgt = solid[int(rng.integers(len(solid)))].at(0.0) if solid else np.array([400.0, 0, 0])
    v = rng.uniform(30, 120)
    if area is not None:
        p = np.array([rng.uniform(area[0], area[1]), rng.uniform(area[2], area[3]), rng.uniform(70, 170)])
        yaw = rng.uniform(-180, 180)
    else:
        dist = rng.uniform(320, 650)
        ang = rng.uniform(-math.pi, math.pi)
        p = np.array([tgt[0] - dist * math.cos(ang), tgt[1] - dist * math.sin(ang), rng.uniform(60, 180)])
        yaw = math.degrees(ang) + rng.uniform(-25, 25)
    wr, vz, slide = rng.uniform(-15, 15), rng.uniform(-12, 12), rng.uniform(-0.3, 0.3)
    pitch0 = rng.uniform(-6, 3)
    out = []
    t = float(rng.uniform(0, 20))
    for k in range(n):
        out.append((t, p.copy(), float(yaw), float(pitch0 + rng.normal(0, 0.8))))
        h = math.radians(yaw)
        step = v * dt
        p += [step * (math.cos(h) - slide * math.sin(h)), step * (math.sin(h) + slide * math.cos(h)), vz * dt]
        p[2] = float(np.clip(p[2], 40, 220))
        yaw += wr * dt
        t += dt
    return out


class NoisyOdom:
    """Tello-like odometry of the true poses: per-flight scale error, jitter, yaw drift; height from the ToF."""

    def __init__(self, rng, first):
        self.rng, self.s = rng, rng.normal(1.0, 0.06)
        self.prev_true = first[1].copy()
        self.est = first[1].copy()
        self.yaw_err = 0.0

    def pose(self, pos, yaw):
        d = (pos - self.prev_true) * self.s + self.rng.normal(0, 1.0, 3) * [1, 1, 0.5]
        self.prev_true = pos.copy()
        self.est = self.est + d
        self.yaw_err += self.rng.normal(0, 0.3)
        return float(self.est[0]), float(self.est[1]), float(pos[2] + self.rng.normal(0, 1.5)), float(yaw + self.yaw_err)


def set_pose(world, t, pos, yaw, pitch):
    world.t = t
    world.pos = np.array(pos, float)
    world.yaw, world.pitch = yaw, pitch
    world.history.clear()


# ---------------------------------------------------------------- metrics
def dense_metrics(est, gt, cam_h, pitch):
    est = cv2.resize(est, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST)
    score = (gt > 0) & (gt <= EVAL_MAX_CM)
    have = score & (est > 0)
    r = np.abs(est[have] - gt[have]) / gt[have]
    rx, ry = dp.rays(gt.shape, pitch)
    up = cam_h + gt * ry
    # obstacle pixels: error capped at 100 %, and an obstacle pixel with NO depth counts as 100 % wrong (unseen)
    obst = score & (up > config.OBST_FLOOR_CM) & (gt < config.OBST_VIS_MAX_CM)
    ro = np.where(est[obst] > 0, np.minimum(np.abs(est[obst] - gt[obst]) / gt[obst], 1.0), 1.0)
    cg, ce = dp.corridors(gt, cam_h, pitch), dp.corridors(est, cam_h, pitch)
    corr, phantom, missed = [], 0, 0
    slow = config.AVOID_SLOW_CM
    for k in cg:
        g, e = min(cg[k], EVAL_MAX_CM), min(ce[k], EVAL_MAX_CM)
        if g < config.OBST_VIS_MAX_CM:
            corr.append(abs(e - g))
        phantom += int(e < slow and g > 1.5 * slow)
        missed += int(g < slow and e > 1.5 * slow)
    return {"absrel": r.sum(), "n": r.size, "d10": (r < 0.10).sum(), "d25": (r < 0.25).sum(),
            "obst": ro.sum(), "n_obst": ro.size, "obst25": (ro < 0.25).sum(), "scored": int(score.sum()),
            "corr": sum(corr), "n_corr": len(corr), "phantom": phantom, "missed": missed, "n_cor3": 3}


def gate_cases(world, objs, pos, yaw, pitch, rng):
    """[(kind, quad px, pnp_dist)]: real gates (true distance), scale phantoms, poster phantoms."""
    cam = world.cam
    out = []
    for o in objs:
        corners = o.bbox_corners(world.t)
        c = cam.to_cam(corners, pos, yaw)
        if (c[:, 0] < 40).any():
            continue
        uv = cam.project(c, pitch)
        if uv[:, 0].min() < 2 or uv[:, 0].max() > cam.w - 2 or uv[:, 1].min() < 2 or uv[:, 1].max() > cam.h - 2:
            continue
        if o.kind == "gate" and o.cls == "gate":
            rng_true = float(np.linalg.norm(corners.mean(axis=0) - pos))
            wd, ht = uv[:, 0].max() - uv[:, 0].min(), uv[:, 1].max() - uv[:, 1].min()
            if rng_true > 700 or ht < 12 or wd < 0.35 * ht:      # far, tiny or edge-on (no PnP from those)
                continue
            ring = getattr(o, "shape", "square") == "ring"
            out.append(("real", uv, rng_true, ring))
            out.append(("scale", uv, rng_true * (0.6 if rng.random() < 0.5 else 1.7), ring))
        elif o.kind in ("person", "box") and o.cls not in ("wall",):
            x1, y1 = uv.min(axis=0)
            x2, y2 = uv.max(axis=0)
            cx, cy = (x1 + x2) / 2, y1 + 0.45 * (y2 - y1) if o.kind == "person" else (y1 + y2) / 2
            s = 0.18 * min(x2 - x1, y2 - y1)
            if s < 8:
                continue
            quad = np.array([[cx - s, cy - s], [cx + s, cy - s], [cx + s, cy + s], [cx - s, cy + s]])
            rng_true = float(np.linalg.norm(corners.mean(axis=0) - pos))
            if rng_true > 700:
                continue
            out.append(("poster", quad, rng_true * rng.uniform(0.85, 1.15), False))
    return out


# ---------------------------------------------------------------- one scene / seed
def run_unit(args):
    scene, seed, n_frames, methods, cache = args
    apply_lab_set()
    rng = np.random.default_rng(1000 * (SCENES.index(scene) + 1) + seed)
    objs, area = build_scene(scene, rng)
    world = sim.SimWorld(objs, seed=seed, wind=False)
    dt = 1.0 / config.DEPTH_HZ
    flight = plan_flight(objs, area, rng, n_frames, dt)
    odom = NoisyOdom(np.random.default_rng(seed + 77), flight[0])
    net = None
    est = {m: dp.MetricDepth(METHODS[m][0]) for m in methods}
    acc = {m: [] for m in methods}      # per frame: metric sums, or None (no depth yet / scale refused)
    ms = {m: [] for m in methods}
    stereo_pts = defaultdict(float)
    gates = defaultdict(list)           # method -> [(kind, ok, agree, hole)]
    net_ms, gate_ms = [], []
    for k, (t, pos, yaw, pitch) in enumerate(flight):
        set_pose(world, t, pos, yaw, pitch)
        frame = world.render_pose(world.pos, yaw, pitch)
        gt = world.render_depth(scale=0.25, latency=0)
        cam_h = float(pos[2] + rng.normal(0, 1.5))
        pitch_tel = float(round(pitch))                 # the Tello reports whole degrees
        opose = odom.pose(pos, yaw)
        key = os.path.join(cache, f"{scene}_{seed}_{n_frames}_{k}.npy") if cache else None
        if key and os.path.exists(key):
            rel = np.load(key)
        else:
            if net is None:
                net = dp.DepthNet()
            t0 = time.perf_counter()
            rel = net.infer(frame)
            net_ms.append(1000 * (time.perf_counter() - t0))
            if key:
                np.save(key, rel)
        cases = gate_cases(world, objs, pos, yaw, pitch, rng)
        for kind, quad, d, ring in cases:
            t0 = time.perf_counter()
            v = dp.gate_depth_check(gt, quad, d, pitch_tel, ring=ring)
            gate_ms.append(1000 * (time.perf_counter() - t0))
            gates["truth"].append((kind, v["ok"], v["agree"], v["hole"]))
        for m in methods:
            mode, stereo = METHODS[m]
            config.DEPTH_STEREO = stereo
            t0 = time.perf_counter()
            if m == "oracle":
                dm = oracle_metric(rel, gt)
            else:
                dm = est[m].update(rel, frame, cam_h, pitch_tel, opose)
            ms[m].append(1000 * (time.perf_counter() - t0))
            if stereo and est[m].anchors is not None:
                u, v, z, w = est[m].anchors
                iu = np.clip((u * gt.shape[1]).astype(int), 0, gt.shape[1] - 1)
                iv = np.clip((v * gt.shape[0]).astype(int), 0, gt.shape[0] - 1)
                # a corner on an object's outline is either side of the edge at the truth's 1/4 resolution:
                # score against the closest true depth within +-1 px
                nb = np.stack([gt[np.clip(iv + dv, 0, gt.shape[0] - 1), np.clip(iu + du, 0, gt.shape[1] - 1)]
                               for dv in (-1, 0, 1) for du in (-1, 0, 1)])
                nb = np.where(nb > 0, nb, np.inf)
                g = nb[np.argmin(np.abs(nb - z[None]), axis=0), np.arange(len(z))]
                ok = np.isfinite(g)
                if m == "robust+stereo" or "robust+stereo" not in methods:
                    r = np.abs(z[ok] - g[ok]) / g[ok]
                    stereo_pts["n"] += r.size
                    stereo_pts["absrel"] += float(r.sum())
                    stereo_pts["d10"] += float((r < 0.1).sum())
                    stereo_pts["med"] += float(np.median(r)) if r.size else 0.0
                    stereo_pts["frames"] += 1
            if dm is None:
                acc[m].append(None)
                continue
            acc[m].append(dense_metrics(dm, gt, cam_h, pitch_tel))
            for kind, quad, d, ring in cases:
                v = dp.gate_depth_check(dm, quad, d, pitch_tel, ring=ring)
                gates[m].append((kind, v["ok"], v["agree"], v["hole"]))
    config.DEPTH_STEREO = dp.DEFAULTS["DEPTH_STEREO"]
    return {"scene": scene, "seed": seed, "acc": acc, "ms": ms,
            "stereo": dict(stereo_pts), "gates": dict(gates), "net_ms": net_ms, "gate_ms": gate_ms}


# ---------------------------------------------------------------- time to contact (--ttc)
TTC_BINS = ((100, 200), (200, 300), (300, 400))


def run_ttc_unit(args):
    """One straight-ish approach to one gate from ~4.4 m to ~0.9 m: the real gate finder on the rendered frames,
    GateTTC on its outline, PnP (detection.gate_pose) on its corners, both against the true forward distance.
    Odometry speed is noisy like the Tello's (per-flight scale error + jitter). Phantom checks: the same PnP
    range x0.6 / x1.7 (a wrong-size / far gate taken for a near one) must FAIL ttc_range_check."""
    seed, hz = args
    apply_lab_set()
    from tello_core import detection as det_mod
    rng = np.random.default_rng(5000 + seed)
    gyaw = float(rng.uniform(-30, 30))
    bar = float(rng.uniform(8, 14))
    gate = sim.SimObject("g", "gate", (0.0, 0.0, float(rng.uniform(30, 90))), (10, 80, 80), sim.rand_gate_color(rng),
                         kind="gate", yaw=gyaw, opening=config.GATE_OPENING_CM, bar=bar)
    world = sim.SimWorld([gate], seed=seed, wind=False)
    centre = gate.bbox_corners(0.0).mean(axis=0)
    # start ~4.4 m out, roughly on the gate's axis (+- 35 deg), fly at the gate centre with a slow drift
    ang = math.radians(gyaw + 180 + rng.uniform(-35, 35))
    start = centre + 440 * np.array([math.cos(ang), math.sin(ang), 0.0])
    start[2] = centre[2] + rng.uniform(-25, 25)
    v = float(rng.uniform(40, 150))
    to = centre - start
    to /= np.linalg.norm(to)
    yaw = math.degrees(math.atan2(to[1], to[0])) + rng.uniform(-6, 6)
    drift = rng.normal(0, 8, 3) * [1, 1, 0.3]
    s_odo = rng.normal(1.0, 0.06)
    finder = det_mod.GateFinder()
    ttc = dp.GateTTC()
    out = []
    p = start.copy()
    t = 0.0
    dt = 1.0 / hz
    while True:
        speed = v * (1.0 + 0.08 * math.sin(1.3 * t))
        vel = speed * to + drift
        h = math.radians(yaw)
        fwd = np.array([math.cos(h), math.sin(h), 0.0])
        pitch = float(-2.0 + rng.normal(0, 0.6))            # forward flight noses down a little
        c = world.cam.to_cam(gate.bbox_corners(0.0), p, yaw)
        z_true = float(world.cam.to_cam(centre[None], p, yaw)[0, 0])    # forward distance of the opening centre
        if z_true < 90 or (c[:, 0] < 30).any():
            break
        set_pose(world, t, p, yaw, pitch)
        frame = world.render_pose(world.pos, yaw, pitch)
        uv = world.cam.project(c, pitch)
        dets = [d for d in finder.detect(frame) if d.cls == "gate" and d.keypoints is not None]
        tc = uv.mean(axis=0)
        best = min(dets, key=lambda d: math.hypot(d.cx - tc[0], d.cy - tc[1]), default=None)
        if best is not None and math.hypot(best.cx - tc[0], best.cy - tc[1]) > 0.25 * (np.ptp(uv[:, 1]) + 20):
            best = None
        v_fwd_true = float(np.dot(vel, fwd))
        v_odo = v_fwd_true * s_odo + rng.normal(0, 4.0)
        if best is not None:
            t0 = time.perf_counter()
            tau = ttc.update(t, quad=best.keypoints)
            ms = 1000 * (time.perf_counter() - t0)
            pose = det_mod.gate_pose(best, float(round(pitch)))
            pnp = float(pose.center[2]) if pose is not None else None
            checks = {}
            if pnp:
                for k, f in (("real", 1.0), ("x0.6", 0.6), ("x1.7", 1.7)):
                    checks[k] = dp.ttc_range_check(pnp * f, tau, v_odo)["ok"]
            out.append({"z": z_true, "tau": tau, "tau_true": z_true / max(v_fwd_true, 1e-6),
                        "r_ttc": dp.ttc_range(tau, v_odo), "pnp": pnp, "checks": checks, "ms": ms})
        p = p + vel * dt
        t += dt
    return {"seed": seed, "v": v, "rows": out}


def ttc_report(results):
    rows = [r for res in results for r in res["rows"]]
    print(f"\nTIME TO CONTACT: {len(results)} approaches, {len(rows)} frames with the gate detected, "
          f"GateTTC {np.mean([r['ms'] for r in rows]) if rows else 0:.3f} ms/update")
    print(f"{'true dist':>10s} {'frames':>6s} {'tau given':>9s} {'tau err s':>9s} {'ttc absrel':>10s} "
          f"{'ttc<10%':>7s} {'pnp absrel':>10s} {'pnp<10%':>7s} {'real ok':>8s} {'x0.6 rej':>8s} {'x1.7 rej':>8s}")
    summary = {}
    for lo, hi in TTC_BINS:
        b = [r for r in rows if lo <= r["z"] < hi]
        have = [r for r in b if r["r_ttc"] is not None]
        e_ttc = np.array([abs(r["r_ttc"] - r["z"]) / r["z"] for r in have]) if have else np.zeros(0)
        e_tau = np.array([abs(r["tau"] - r["tau_true"]) for r in have]) if have else np.zeros(0)
        pn = [r for r in b if r["pnp"]]
        e_pnp = np.array([abs(r["pnp"] - r["z"]) / r["z"] for r in pn]) if pn else np.zeros(0)

        def rate(k, want):
            vs = [r["checks"].get(k) for r in b if r["checks"]]
            vs = [x for x in vs if x is not None]
            return (sum(x is want for x in vs) / len(vs)) if vs else float("nan"), len(vs)
        real, x06, x17 = rate("real", True), rate("x0.6", False), rate("x1.7", False)
        cell = {"frames": len(b), "tau_given": len(have) / max(len(b), 1),
                "tau_err_s": float(np.median(e_tau)) if e_tau.size else None,
                "ttc_absrel_med": float(np.median(e_ttc)) if e_ttc.size else None,
                "ttc_absrel_mean": float(np.mean(e_ttc)) if e_ttc.size else None,
                "ttc_d10": float(np.mean(e_ttc < 0.1)) if e_ttc.size else None,
                "pnp_absrel_med": float(np.median(e_pnp)) if e_pnp.size else None,
                "pnp_d10": float(np.mean(e_pnp < 0.1)) if e_pnp.size else None,
                "real_ok": real[0], "x0.6_rej": x06[0], "x1.7_rej": x17[0]}
        summary[f"{lo}-{hi}"] = cell
        f = lambda x, p=False: ("   -   " if x is None or (isinstance(x, float) and math.isnan(x))  # noqa: E731
                                else (f"{x:7.1%}" if p else f"{x:7.3f}"))
        print(f"{lo / 100:.0f}-{hi / 100:.0f} m".rjust(10) + f" {len(b):6d} {cell['tau_given']:9.1%} "
              f"{f(cell['tau_err_s']):>9s} {f(cell['ttc_absrel_med']):>10s} {f(cell['ttc_d10'], True):>7s} "
              f"{f(cell['pnp_absrel_med']):>10s} {f(cell['pnp_d10'], True):>7s} {f(real[0], True):>8s} "
              f"{f(x06[0], True):>8s} {f(x17[0], True):>8s}")
    print("  (absrel columns = MEDIAN relative error of the range; tau err = median |tau - true Z / true speed|)")
    return summary


# ---------------------------------------------------------------- report
def summarize(results, methods, common=True):
    """common: score only the frames where EVERY method had a depth image (a method that refuses hard frames
    must not look better for it); the frames without depth are counted in 'frames' as x/y."""
    rows = {}
    for m in methods:
        a = defaultdict(float)
        times = []
        for r in results:
            for i, fm in enumerate(r["acc"][m]):
                a["total"] += 1
                if fm is None:
                    a["no_depth"] += 1
                    continue
                if common and any(r["acc"][o][i] is None for o in methods):
                    continue
                for k, v in fm.items():
                    a[k] += v
                a["frames"] += 1
            times += r["ms"][m]
        n, no, nc = max(a["n"], 1), max(a["n_obst"], 1), max(a["n_corr"], 1)
        ncor = max(3 * a["frames"], 1)
        rows[m] = {"frames": int(a["frames"]), "no_depth": int(a["no_depth"]), "total": int(a["total"]),
                   "absrel": a["absrel"] / n, "d10": a["d10"] / n, "d25": a["d25"] / n, "obst": a["obst"] / no,
                   "obst25": a["obst25"] / no,
                   "cover": a["n"] / max(a["scored"], 1), "corr_cm": a["corr"] / nc,
                   "phantom": a["phantom"] / ncor, "missed": a["missed"] / ncor,
                   "ms": float(np.mean(times)) if times else 0.0,
                   "ms_p95": float(np.percentile(times, 95)) if times else 0.0}
    return rows


def _verdict(case, cue):
    kind, ok, agree, hole = case
    if ok is None:
        return None
    if cue == "range":
        return agree >= 0.25
    if cue == "hole":
        return hole is None or hole >= 0.4
    return ok


def gate_table(results, cue="both"):
    """{method: {kind: (right, can't tell, all)}} - real gates should pass, phantoms should fail."""
    tot = defaultdict(list)
    for r in results:
        for m, cases in r["gates"].items():
            tot[m] += cases
    out = {}
    for m, cases in tot.items():
        row = {}
        for kind, want in (("real", True), ("scale", False), ("poster", False)):
            vs = [_verdict(c, cue) for c in cases if c[0] == kind]
            row[kind] = (sum(v is want for v in vs), sum(v is None for v in vs), len(vs))
        out[m] = row
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", default=",".join(SCENES))
    ap.add_argument("--seeds", default="1-6")
    ap.add_argument("--frames", type=int, default=8, help="depth frames per flight (at DEPTH_HZ)")
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--cache", default="", help="folder for cached network outputs (re-runs skip the network)")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--json", default="", help="write the summary here")
    ap.add_argument("--by-scene", action="store_true")
    ap.add_argument("--all-frames", action="store_true",
                    help="score every frame a method has depth for (default: only frames ALL methods have depth for)")
    ap.add_argument("--ttc", action="store_true", help="time-to-contact eval instead (gate approaches; --seeds)")
    ap.add_argument("--hz", type=float, default=15.0, help="--ttc: gate detection rate")
    a = ap.parse_args()
    apply_lab_set()
    if a.ttc:
        units = [(sd, a.hz) for sd in parse_seeds(a.seeds)]
        if a.jobs > 1:
            with ProcessPoolExecutor(a.jobs) as ex:
                results = list(ex.map(run_ttc_unit, units))
        else:
            results = [run_ttc_unit(u) for u in units]
        summary = ttc_report(results)
        if a.json:
            with open(a.json, "w") as f:
                json.dump({"ttc": summary, "args": vars(a), "lab_set": os.environ.get("LAB_SET", "")}, f, indent=1,
                          default=float)
        return
    methods = [m for m in a.methods.split(",") if m]
    scenes = [s for s in a.scenes.split(",") if s]
    if a.cache:
        os.makedirs(a.cache, exist_ok=True)
    units = [(s, sd, a.frames, methods, a.cache) for s in scenes for sd in parse_seeds(a.seeds)]
    t0 = time.time()
    if a.jobs > 1:
        with ProcessPoolExecutor(a.jobs) as ex:
            results = list(ex.map(run_unit, units))
    else:
        results = [run_unit(u) for u in units]
    rows = summarize(results, methods, not a.all_frames)
    net_ms = [x for r in results for x in r["net_ms"]]
    print(f"\n{len(units)} flights x {a.frames} frames, {time.time() - t0:.0f} s"
          + (f", network {np.mean(net_ms):.0f} ms/frame" if net_ms else ", network outputs from cache"))
    hdr = f"{'method':15s} {'absrel':>7s} {'d10':>6s} {'d25':>6s} {'obst':>6s} {'obst25':>6s} {'cover':>6s} " \
          f"{'corr cm':>8s} {'phantom':>8s} {'missed':>7s} {'ms':>6s} {'p95':>6s}  scored/all (no depth)"
    print(hdr)
    for m, r in rows.items():
        print(f"{m:15s} {r['absrel']:7.3f} {r['d10']:6.1%} {r['d25']:6.1%} {r['obst']:6.3f} {r['obst25']:6.1%} "
              f"{r['cover']:6.1%} "
              f"{r['corr_cm']:8.0f} {r['phantom']:8.1%} {r['missed']:7.1%} {r['ms']:6.1f} {r['ms_p95']:6.1f}  "
              f"{r['frames']}/{r['total']} ({r['no_depth']})")
    sp = defaultdict(float)
    for r in results:
        for k, v in r["stereo"].items():
            sp[k] += v
    if sp["n"]:
        print(f"\nmotion stereo points: {sp['n'] / max(sp['frames'], 1):.0f} per frame, absrel {sp['absrel'] / sp['n']:.3f}, "
              f"within 10 % {sp['d10'] / sp['n']:.1%}, median per-frame absrel {sp['med'] / max(sp['frames'], 1):.3f}")
    gt_ = gate_table(results)
    gms = [x for r in results for x in r["gate_ms"]]
    print("\ngate depth cross-check   real gates accepted | scale phantoms rejected | poster phantoms rejected"
          f"   (right / can't tell / all)   {np.mean(gms) if gms else 0:.2f} ms per check")
    for cue in ("both", "range", "hole"):
        print(f" {cue} cue{'s' if cue == 'both' else ''}:")
        for m, row in gate_table(results, cue).items():
            cells = []
            for kind in ("real", "scale", "poster"):
                right, unk, n = row[kind]
                cells.append(f"{right / max(n, 1):6.1%} ({right}/{unk}/{n})")
            print(f"  {m:15s} " + " | ".join(cells))
    if a.by_scene:
        for s in scenes:
            sr = summarize([r for r in results if r["scene"] == s], methods, not a.all_frames)
            print(f"\n[{s}] " + "  ".join(f"{m}: absrel {r['absrel']:.3f} obst {r['obst']:.3f} corr {r['corr_cm']:.0f}"
                                          for m, r in sr.items()))
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"rows": rows, "gates": {m: {k: list(v) for k, v in row.items()} for m, row in gt_.items()},
                       "stereo": dict(sp), "args": vars(a), "lab_set": os.environ.get("LAB_SET", "")}, f, indent=1,
                      default=float)                    # numpy scalars


if __name__ == "__main__":
    main()
