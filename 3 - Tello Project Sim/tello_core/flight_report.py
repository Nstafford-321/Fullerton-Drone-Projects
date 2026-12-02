"""Flight log reports: one HTML page per flight (takeoff -> landing) from the CSV + events log.

Each live session writes logs/<app>_<time>.csv (all telemetry, ~30 Hz) and _events.txt. This turns
them into logs/reports/<app>_<time>_flight<N>.html: summary numbers, charts, flight-path map, mode
timeline and the event list. Built automatically after every landing; `python flight_logs.py` lists
and opens them.
"""

import base64
import csv
import html
import io
import math
import os
from datetime import datetime

from . import config

MODE_COLORS = {"MANUAL": "#8a8a96", "FOLLOW-ME": "#3fae49", "LOCK-ON": "#a35ab0", "GATE-RUN": "#e8862a"}


def _f(v, default=0.0):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def load_rows(csv_path):
    with open(csv_path, newline="") as f:
        return list(csv.DictReader(f))


def split_flights(rows):
    """[(start_idx, end_idx)] for every takeoff -> landing in the session."""
    flights, start = [], None
    for i, r in enumerate(rows):
        fl = r.get("flying") == "1"
        if fl and start is None:
            start = i
        elif not fl and start is not None:
            if i - start > 15:
                flights.append((start, i))
            start = None
    if start is not None and len(rows) - start > 15:
        flights.append((start, len(rows) - 1))
    return flights


def load_events(ev_path, t0=None, t1=None):
    if not ev_path or not os.path.exists(ev_path):
        return []
    with open(ev_path, encoding="utf-8", errors="replace") as f:
        return [ln.rstrip("\n") for ln in f if ln.strip()]


def summarize(rows):
    t = [_f(r["t"]) for r in rows]
    dur = t[-1] - t[0] if len(t) > 1 else 0.0
    h = [_f(r["h"]) for r in rows]
    bat = [_f(r["bat"]) for r in rows]
    x = [_f(r["x"]) for r in rows]
    y = [_f(r["y"]) for r in rows]
    dist = sum(math.hypot(x[i + 1] - x[i], y[i + 1] - y[i]) for i in range(len(x) - 1))
    spd = [0.0] + [math.hypot(x[i + 1] - x[i], y[i + 1] - y[i]) / max(t[i + 1] - t[i], 1e-3) for i in range(len(x) - 1)]
    spd = [min(s, 800.0) for s in spd]
    modes = {}
    for i in range(len(rows) - 1):
        modes[rows[i]["app"]] = modes.get(rows[i]["app"], 0.0) + (t[i + 1] - t[i])
    warns = sorted({w for r in rows for w in (r.get("warnings") or "").split("|") if w})
    targets = sorted({f"{r['target']} #{r['target_id']}" for r in rows if r.get("target")})
    return {
        "duration_s": dur, "max_alt_cm": max(h) if h else 0, "avg_alt_cm": sum(h) / max(len(h), 1),
        "distance_m": dist / 100, "max_speed_cms": max(spd) if spd else 0, "avg_speed_cms": dist / max(dur, 1e-3),
        "max_home_m": max(_f(r["home_dist"]) for r in rows) / 100 if rows else 0,
        "battery_start": bat[0] if bat else 0, "battery_end": bat[-1] if bat else 0,
        "max_temp_c": max(_f(r["temph"]) for r in rows) if rows else 0,
        "modes": modes, "warnings": warns, "targets": targets, "speed": spd, "t": t,
    }


def _png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=90, bbox_inches="tight", facecolor=fig.get_facecolor())
    return base64.b64encode(buf.getvalue()).decode()


def _charts(rows, s):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t0 = s["t"][0]
    t = [v - t0 for v in s["t"]]
    plt.rcParams.update({"axes.facecolor": "#1b1d22", "figure.facecolor": "#14161a", "axes.edgecolor": "#555",
                         "axes.labelcolor": "#ddd", "xtick.color": "#aaa", "ytick.color": "#aaa", "text.color": "#eee",
                         "grid.color": "#333"})
    fig, axs = plt.subplots(4, 1, figsize=(10, 9.5), sharex=True)
    series = [("Altitude (cm)", [_f(r["h"]) for r in rows], "#5ad1ff"), ("Battery (%)", [_f(r["bat"]) for r in rows], "#7be37b"),
              ("Speed (cm/s)", s["speed"], "#ffb44a")]
    for ax, (lab, v, c) in zip(axs[:3], series):
        ax.plot(t, v, color=c, lw=1.4)
        ax.set_ylabel(lab)
        ax.grid(True, alpha=0.4)
    for k, c in (("fb", "#ff6b6b"), ("lr", "#ffd166"), ("ud", "#5ad1ff"), ("yw", "#c792ea")):
        axs[3].plot(t, [_f(r[k]) for r in rows], lw=0.9, color=c, label=k.upper())
    axs[3].set_ylabel("Sticks (rc)")
    axs[3].legend(loc="upper right", ncol=4, fontsize=8, facecolor="#1b1d22")
    axs[3].grid(True, alpha=0.4)
    axs[3].set_xlabel("time since takeoff (s)")
    # mode timeline as background bands
    for ax in axs:
        start = 0
        for i in range(1, len(rows) + 1):
            if i == len(rows) or rows[i]["app"] != rows[start]["app"]:
                ax.axvspan(t[start], t[min(i, len(t) - 1)], color=MODE_COLORS.get(rows[start]["app"], "#666"), alpha=0.10)
                start = i
    charts = _png(fig)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 6))
    xs = [_f(r["x"]) / 100 for r in rows]
    ys = [_f(r["y"]) / 100 for r in rows]
    for i in range(len(rows) - 1):
        ax.plot([ys[i], ys[i + 1]], [xs[i], xs[i + 1]], color=MODE_COLORS.get(rows[i]["app"], "#5ad1ff"), lw=2)
    ax.plot([0], [0], "s", color="white", ms=9)
    ax.annotate("START", (0, 0), textcoords="offset points", xytext=(8, -12), color="white")
    ax.plot([ys[-1]], [xs[-1]], "o", color="#ff6b6b", ms=8)
    ax.annotate("LAND", (ys[-1], xs[-1]), textcoords="offset points", xytext=(8, 4), color="#ff6b6b")
    ax.set_xlabel("right (m)")
    ax.set_ylabel("forward (m)")
    ax.axis("equal")
    ax.grid(True, alpha=0.4)
    ax.set_title("Flight path (dead reckoning, coloured by mode)")
    path = _png(fig)
    plt.close(fig)
    return charts, path


def _detections_html(csv_path, t0, t1):
    """People (with snapshots) and detection counts for one flight, from the detection log."""
    import json
    base = os.path.splitext(csv_path)[0]
    out = []
    pj = base + "_people.json"
    if os.path.exists(pj):
        try:
            data = json.load(open(pj))
        except Exception:
            data = {}
        tiles = []
        for name, p in sorted((data.get("people") or {}).items(), key=lambda kv: int(kv[0][1:])):
            if p["last"] < t0 - 1 or p["first"] > t1 + 1:
                continue
            img = ""
            if p.get("snapshot") and os.path.exists(p["snapshot"]):
                with open(p["snapshot"], "rb") as f:
                    img = f"<img src='data:image/jpeg;base64,{base64.b64encode(f.read()).decode()}'>"
            h = f"{p['height_cm']:.0f} cm" if p.get("height_cm") else "height ?"
            ids = ", ".join(f"#{i}" for i in p.get("tracker_ids", []))
            tiles.append(f"<div class='person'>{img}<b>{html.escape(name)}</b><br>{h}<br>"
                         f"seen {p['first'] - t0:+.0f}s .. {p['last'] - t0:+.0f}s<br>{p.get('frames', 0)} frames<br>"
                         f"<span class='dim'>tracker ids {html.escape(ids)}</span></div>")
        if tiles:
            out.append(f"<h3>People detected ({len(tiles)} unique - re-identified, not double counted)</h3>"
                       f"<div class='people'>{''.join(tiles)}</div>")
    dc = base + "_detections.csv"
    if os.path.exists(dc):
        counts, ids = {}, {}
        with open(dc, newline="") as f:
            for r in csv.DictReader(f):
                t = _f(r["t"])
                if t0 <= t <= t1:
                    counts[r["cls"]] = counts.get(r["cls"], 0) + 1
                    ids.setdefault(r["cls"], set()).add(r["track_id"])
        if counts:
            rows = "".join(f"<tr><td>{html.escape(k)}</td><td>{v}</td><td>{len(ids[k])}</td></tr>"
                           for k, v in sorted(counts.items(), key=lambda kv: -kv[1]))
            out.append("<h3>Detections</h3><table><tr><th>class</th><th>sightings</th><th>tracker ids</th></tr>"
                       f"{rows}</table>")
    return "".join(out)


def build_report(csv_path, ev_path=None, flight=None):
    """Write HTML reports for every flight in this session log (or just `flight` index). -> [paths]"""
    rows = load_rows(csv_path)
    flights = split_flights(rows)
    if not flights:
        return []
    ev_path = ev_path or csv_path.replace(".csv", "_events.txt")
    events = load_events(ev_path)
    # next to its flight log: DATA/Flights/<date time>/report_flightN.html (old flat logs: logs/reports/)
    new_layout = os.path.basename(csv_path) == "flight_log.csv"
    out_dir = os.path.dirname(os.path.abspath(csv_path)) if new_layout else os.path.join(config.LOG_DIR, "reports")
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.splitext(os.path.basename(csv_path))[0]
    if new_layout:
        base = os.path.basename(out_dir)                 # the session's date-time (shown in the report title)
    paths = []
    for n, (a, b) in enumerate(flights, 1):
        if flight is not None and n != flight:
            continue
        fr = rows[a:b + 1]
        s = summarize(fr)
        charts, path_png = _charts(fr, s)
        modes = "".join(f"<span class='chip' style='background:{MODE_COLORS.get(m, '#666')}'>{html.escape(m)} "
                        f"{v:.0f}s</span>" for m, v in sorted(s["modes"].items(), key=lambda kv: -kv[1]))
        key_events = [e for e in events if any(k in e for k in (
            "TAKEOFF", "LAND", "gate", "LAP", "TAG", "RAM", "TOUCH", "ACQUIRED", "FOLLOW", "SEEK", "SAFETY",
            "EMERGENCY", "KILL", "GESTURE", "mode ->", "locked", "MISSED", "RECOVER", "people"))]
        cards = [("Flight time", f"{s['duration_s'] / 60:.0f}:{s['duration_s'] % 60:04.1f}"),
                 ("Distance flown", f"{s['distance_m']:.1f} m"), ("Max altitude", f"{s['max_alt_cm']:.0f} cm"),
                 ("Max speed", f"{s['max_speed_cms'] / 100:.1f} m/s"), ("Avg speed", f"{s['avg_speed_cms'] / 100:.2f} m/s"),
                 ("Farthest from home", f"{s['max_home_m']:.1f} m"),
                 ("Battery", f"{s['battery_start']:.0f}% &rarr; {s['battery_end']:.0f}%"),
                 ("Max temp", f"{s['max_temp_c']:.0f} &deg;C")]
        gates = sum(1 for e in key_events if "[gates] gate" in e and "done" in e)
        laps = [e.split("LAP", 1)[1].strip() for e in key_events if "[gates] LAP" in e]
        tags = sum(1 for e in key_events if "TAG!" in e)
        rams = sum(1 for e in key_events if "RAM done" in e)
        touches = sum(1 for e in key_events if "touch complete" in e)
        if gates:
            cards.append(("Gates passed", str(gates)))
        if laps:
            cards.append(("Laps", ", ".join(laps)[:40]))
        if tags or rams or touches:
            cards.append(("Tag / touch / ram", f"{tags} / {touches} / {rams}"))
        if s["targets"]:
            cards.append(("Targets", ", ".join(s["targets"])[:60]))
        card_html = "".join(f"<div class='card'><div class='k'>{k}</div><div class='v'>{v}</div></div>" for k, v in cards)
        warn_html = "".join(f"<li>{html.escape(w)}</li>" for w in s["warnings"]) or "<li>none</li>"
        ev_html = "".join(f"<li>{html.escape(e)}</li>" for e in key_events[-400:]) or "<li>no events</li>"
        started = datetime.fromtimestamp(_f(fr[0]["t"])).strftime("%Y-%m-%d %H:%M:%S") if _f(fr[0]["t"]) > 1e9 else ""
        page = f"""<!doctype html><html><head><meta charset="utf-8"><title>Flight log {n} - {html.escape(base)}</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
body{{background:#0f1114;color:#e6e6e6;font-family:Segoe UI,system-ui,sans-serif;margin:0;padding:18px 22px}}
h1{{font-size:22px;margin:0 0 4px}} .sub{{color:#9aa;margin-bottom:14px}}
.cards{{display:grid;grid-template-columns:repeat(auto-fill,minmax(170px,1fr));gap:10px;margin:14px 0}}
.card{{background:#1b1d22;border:1px solid #2c2f36;border-radius:10px;padding:10px 12px}}
.k{{color:#9aa;font-size:12px;text-transform:uppercase;letter-spacing:.04em}} .v{{font-size:22px;margin-top:4px}}
.chip{{display:inline-block;padding:4px 10px;border-radius:12px;margin:2px 6px 2px 0;color:#111;font-weight:600}}
.grid{{display:grid;grid-template-columns:2fr 1fr;gap:14px}} img{{max-width:100%;border-radius:8px}}
ul{{background:#1b1d22;border:1px solid #2c2f36;border-radius:10px;padding:10px 26px;max-height:420px;overflow:auto;font-family:Consolas,monospace;font-size:12.5px}}
.people{{display:flex;flex-wrap:wrap;gap:10px}} .person{{background:#1b1d22;border:1px solid #2c2f36;border-radius:10px;padding:8px;width:150px;font-size:13px}}
.person img{{width:134px;height:180px;object-fit:cover;display:block;margin-bottom:6px}} .dim{{color:#8a9}}
table{{border-collapse:collapse;background:#1b1d22}} td,th{{border:1px solid #2c2f36;padding:4px 12px;text-align:left}}
@media(max-width:900px){{.grid{{grid-template-columns:1fr}}}}
</style></head><body>
<h1>Flight log #{n}</h1><div class="sub">{html.escape(base)} {started} &middot; modes: {modes}</div>
<div class="cards">{card_html}</div>
<div class="grid"><div><img src="data:image/png;base64,{charts}"></div><div><img src="data:image/png;base64,{path_png}">
<h3>Warnings</h3><ul>{warn_html}</ul></div></div>
{_detections_html(csv_path, _f(fr[0]["t"]), _f(fr[-1]["t"]))}
<h3>Events</h3><ul>{ev_html}</ul>
<div class="sub">raw data: {html.escape(os.path.abspath(csv_path))}</div>
</body></html>"""
        p = os.path.join(out_dir, f"report_flight{n}.html" if new_layout else f"{base}_flight{n}.html")
        with open(p, "w", encoding="utf-8") as f:
            f.write(page)
        paths.append(p)
    return paths


def latest_report():
    import glob
    from . import paths as dpaths
    files = glob.glob(os.path.join(dpaths.flights(), "*", "report_flight*.html"))
    d = os.path.join(config.LOG_DIR, "reports")
    if os.path.isdir(d):
        files += [os.path.join(d, f) for f in os.listdir(d) if f.endswith(".html")]
    return max(files, key=os.path.getmtime) if files else None
