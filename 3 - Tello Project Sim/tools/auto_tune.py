"""Self-improving tuner for every autonomous skill (trial -> reward -> keep what works).

For one AREA at a time (race, follow, lockon, course) it flies batches of simulated missions with a candidate
set of control numbers, scores every mission, and keeps the candidate only if it beats the current best on the
SAME missions (common random numbers, so luck can't win). Every few rounds the missions change, so it can't
over-fit. Before anything is saved, the winner must ALSO pass that area's full regression at least as well as
the current settings. Only control gains / timings are tuned - never a safety limit (see config.TUNABLE).

Reward per mission: 100 if the mission passes its checks, plus small shaping terms from what was measured:
  race / course : 100 x fraction of gates in order - 40 per gate / ring hit - 0.15 per second
  follow        : + time the person stayed in view, - distance error, - seconds to (re)find, - drift
  lock-on       : pass / fail (contact speeds are fixed safety numbers, they are checked, not tuned)

  python tools/auto_tune.py --area follow --rounds 20 --save
  python tools/auto_tune.py --area all --rounds 20 --save     # race, follow, lockon, course in turn
  python tools/auto_tune.py --show

Pauses itself while tello_master / tello_swarm is running. Results: models/tuned_params.json (loaded at start-up,
USE_TUNED_PARAMS = False in config.py to disable), log: sim_reports/auto_tune_log.txt.
"""

import argparse
import datetime
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

OUT = os.path.join(ROOT, "models", "tuned_params.json")
STATE = os.path.join(ROOT, "sim_reports", "auto_tune_state.json")      # checkpoint: survives a reboot / sleep
HIST = os.path.join(ROOT, "sim_reports", "auto_tune_history.csv")

AREAS = {
    "race": {
        "prefix": ("GATE_",),
        "train": ["aigp", "aigp_distract", "slalom9", "loop", "ar_oval8"],
        "validate": ["gates", "slalom", "aigp", "aigp_distract", "loop", "rect", "slalom9", "aigp_long", "ar_oval8"],
    },
    "avoid": {
        "prefix": ("AVOID_", "OBST_"),
        "train": ["obstacles", "brake", "map"],
        "validate": ["obstacles", "brake", "map"],
    },
}


def area_keys(area):
    from tello_core import config
    return [k for k in config.TUNABLE if k.startswith(AREAS[area]["prefix"])]


def _apply(params):
    from tello_core import config
    for k, v in params.items():
        setattr(config, k, v)


def reward_of(ok, out):
    r = 100.0 if ok else 0.0
    g = out.get
    if "in_order" in out:                                     # races, ICONIP
        r += 100 * g("in_order") / max(g("need"), 1) - 100
        r -= 40 * (g("gate_hits", 0) + g("contacts", 0))
        r -= 0.15 * float(g("time", 0) or 0)
        if g("max_off") is not None:
            r -= 0.2 * float(g("max_off"))
    elif "reached" in out:                                    # obstacle slalom: get there, sooner, never touch
        r -= 0.5 * float(g("time", 0) or 0) + 60 * g("contacts", 0)
    elif "stopped_gap_cm" in out:                             # brake test: stop ~70 cm short, not miles away
        r -= 0.15 * abs(float(out["stopped_gap_cm"]) - 70) + 60 * g("contacts", 0)
    elif "recall" in out:                                     # mapping: catch the obstacles, only real walls
        r += 40 * float(out["recall"]) + 20 * float(out["precision"]) - 40 - 60 * g("contacts", 0)
    elif "passes" in out and "misses" in out:                 # virtual course
        need = out["gates"] * 2
        r += 100 * min(out["passes"], need) / need - 100 - 40 * (out["misses"] + out["contacts"])
        r -= 0.15 * float(g("time", 0) or 0)
    else:                                                     # follow / lock-on: small shaping terms
        if g("inview_pct") is not None:
            r += 0.5 * (float(g("inview_pct")) - 95)
        if g("lock_correct_pct") is not None:
            r += 0.3 * (float(g("lock_correct_pct")) - 100)
        if g("dist_err") is not None:
            r -= 0.1 * float(g("dist_err"))
        for k in ("refound_after_s", "acquired_after_s"):
            if g(k) is not None:
                r -= 1.0 * float(g(k))
        if g("radius_std") is not None:
            r -= 0.5 * float(g("radius_std"))
        if g("drift_cm") is not None:
            r -= 0.1 * float(g("drift_cm"))
        if g("engage_s") is not None:
            r -= 0.5 * float(g("engage_s"))                   # lock-on: get the job done sooner
        if g("contacts"):
            r -= 40 * float(g("contacts"))
        if g("wrong_contacts"):
            r -= 60 * float(g("wrong_contacts"))
    return r


def run_one(job):
    """Worker: one simulated mission with `params` -> (scenario, seed, reward, passed, info)."""
    params, scen, seed = job
    import io
    import contextlib
    from tello_core import config
    config.USE_TUNED_PARAMS = False
    _apply(params)
    import run_simulations as rs
    with contextlib.redirect_stdout(io.StringIO()):
        try:
            ok, out, _ = rs.SCENARIOS[scen][1](seed)
        except Exception as e:                                  # a crash in the sim = worst score, not a dead tuner
            return scen, seed, -100.0, False, {"error": str(e)[:80]}
    return scen, seed, float(reward_of(ok, out)), bool(ok), out


def user_busy():
    """True while the user's station / simulator / swarm app is open (don't steal its CPU)."""
    try:
        import psutil
    except ImportError:
        return False
    me = os.getpid()
    for p in psutil.process_iter(["pid", "cmdline"]):
        try:
            cl = " ".join(p.info["cmdline"] or [])
        except Exception:
            continue
        if p.info["pid"] != me and "tello_master.py" in cl:
            return True
    return False


def wait_free(log):
    said = False
    while user_busy():
        if not said:
            log("  (your simulator / station is open - tuner paused)")
            said = True
        time.sleep(10)
    if said:
        log("  (resumed)")


def evaluate(pool, params, scens, seeds, log):
    wait_free(log)
    res = list(pool.map(run_one, [(params, s, seed) for s in scens for seed in seeds]))
    return float(np.mean([r for _, _, r, _, _ in res])), sum(ok for _, _, _, ok, _ in res), len(res)


def mutate(p, keys, sigma, rng):
    from tello_core import config
    for _ in range(20):                                       # a "change" that rounds back to the same value is wasted
        q = dict(p)
        for k in rng.choice(keys, size=int(rng.integers(1, min(3, len(keys)) + 1)), replace=False):
            lo, hi, is_int = config.TUNABLE[k]
            v = min(max(float(q[k]) + rng.normal(0, sigma) * (hi - lo), lo), hi)
            q[k] = int(round(v)) if is_int else round(v, 3)
        if any(q[k] != p[k] for k in keys):
            return q
    return q


def validate(pool, params, scens, runs, log):
    wait_free(log)
    res = list(pool.map(run_one, [(params, s, 500 + i) for s in scens for i in range(runs)]))
    return sum(ok for _, _, _, ok, _ in res), len(res)


def load_saved():
    if os.path.exists(OUT):
        try:
            with open(OUT, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {"params": {}, "areas": {}}


def _state():
    try:
        with open(STATE, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _save_state(area, data):
    s = _state()
    s[area] = data
    os.makedirs(os.path.dirname(STATE), exist_ok=True)
    with open(STATE + ".tmp", "w", encoding="utf-8") as f:
        json.dump(s, f, indent=1)
    os.replace(STATE + ".tmp", STATE)


def tune_area(area, pool, a, log):
    from tello_core import config
    keys = area_keys(area)
    saved = load_saved()
    # start from what is in use now: defaults + anything already tuned (all areas), so areas build on each other
    base = {k: getattr(config, k) for k in config.TUNABLE}
    base.update({k: v for k, v in saved.get("params", {}).items() if k in config.TUNABLE})
    best, start = dict(base), dict(base)
    rng = np.random.default_rng(int(time.time()) + hash(area) % 1000)
    sigma = a.sigma
    seed0 = 1000
    first = 1
    ck = _state().get(area) if a.resume else None
    if ck and not ck.get("done"):
        best.update({k: v for k, v in ck["best"].items() if k in config.TUNABLE})
        start.update({k: v for k, v in ck.get("start", {}).items() if k in config.TUNABLE})
        sigma, seed0, first = ck.get("sigma", sigma), ck.get("seed0", seed0), ck.get("round", 0) + 1
        log(f"[{area}] RESUMING at round {first} from the checkpoint")
    elif ck and ck.get("done") and a.resume:
        log(f"[{area}] already finished in the checkpoint - skipping (delete {STATE} to redo)")
        return
    seeds = list(range(seed0, seed0 + a.seeds))
    scens = AREAS[area]["train"]
    log(f"[{area}] START tuning {keys} - rounds {first}..{a.rounds} x {len(scens) * a.seeds} missions")
    best_r, bp, bn = evaluate(pool, best, scens, seeds, log)
    log(f"[{area}] champion reward {best_r:.1f}  ({bp}/{bn} missions pass)")
    for rnd in range(first, a.rounds + 1):
        if rnd % 5 == 0:
            seed0 += 100
            seeds = list(range(seed0, seed0 + a.seeds))
            best_r, bp, bn = evaluate(pool, best, scens, seeds, log)
            log(f"[{area}] round {rnd}: new missions - champion re-scored {best_r:.1f} ({bp}/{bn})")
        cand = mutate(best, keys, sigma, rng)
        r, p, n = evaluate(pool, cand, scens, seeds, log)
        diff = {k: cand[k] for k in keys if cand[k] != best[k]}
        if r > best_r + 1.0 and p >= bp:
            best, best_r, bp = cand, r, p
            sigma = min(0.3, sigma * 1.25)
            log(f"[{area}] round {rnd}: BETTER {r:.1f} ({p}/{n})  {diff}")
        else:
            sigma = max(0.04, sigma * 0.9)
            log(f"[{area}] round {rnd}: kept champion ({r:.1f} vs {best_r:.1f})  tried {diff}")
        with open(HIST, "a", encoding="utf-8") as h:
            h.write(f"{datetime.datetime.now().isoformat()},{area},{rnd},{r:.2f},{best_r:.2f},{json.dumps(diff)}\n")
        _save_state(area, {"round": rnd, "best": best, "start": start, "best_r": best_r, "sigma": sigma,
                           "seed0": seed0})
    changed = {k: best[k] for k in keys if best[k] != start[k]}
    _save_state(area, {"round": a.rounds, "best": best, "start": start, "best_r": best_r, "done": True})
    log(f"[{area}] DONE - best reward {best_r:.1f}; changed: {changed or 'nothing'}")
    if not (a.save and changed):
        return
    log(f"[{area}] validating on the full {area} regression (tuned vs current) ...")
    v_new = validate(pool, best, AREAS[area]["validate"], a.validate_runs, log)
    v_old = validate(pool, start, AREAS[area]["validate"], a.validate_runs, log)
    log(f"[{area}] validation: tuned {v_new[0]}/{v_new[1]}  vs  current {v_old[0]}/{v_old[1]}")
    if v_new[0] < v_old[0]:
        log(f"[{area}] NOT saved - tuned settings did worse on the full regression")
        return
    saved = load_saved()                                      # re-read: another area may have saved meanwhile
    saved.setdefault("params", {}).update({k: best[k] for k in keys})
    now = datetime.datetime.now().isoformat(timespec="minutes")
    saved.setdefault("areas", {})[area] = {"date": now, "reward": round(best_r, 1), "changed": changed,
                                           "validation": f"{v_new[0]}/{v_new[1]}",
                                           "baseline_validation": f"{v_old[0]}/{v_old[1]}"}
    saved["date"], saved["score"] = now, round(best_r, 1)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(saved, f, indent=2)
    log(f"[{area}] SAVED -> {OUT}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--area", default="race", choices=list(AREAS) + ["all"])
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--seeds", type=int, default=3, help="missions per scenario per round")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--sigma", type=float, default=0.15)
    ap.add_argument("--save", action="store_true", help="write models/tuned_params.json if it validates")
    ap.add_argument("--validate-runs", type=int, default=3)
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--resume", action="store_true", help="continue from sim_reports/auto_tune_state.json")
    a = ap.parse_args()

    from tello_core import config
    if a.show:
        print(json.dumps(load_saved(), indent=2))
        return
    os.makedirs(os.path.join(ROOT, "sim_reports"), exist_ok=True)
    logf = open(os.path.join(ROOT, "sim_reports", "auto_tune_log.txt"), "a", encoding="utf-8")

    def log(msg):
        line = f"{datetime.datetime.now():%H:%M:%S} {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    areas = list(AREAS) if a.area == "all" else [a.area]
    with ProcessPoolExecutor(a.workers) as pool:
        for area in areas:
            tune_area(area, pool, a, log)


if __name__ == "__main__":
    main()
