"""Ground-only GO / NO-GO check. Never starts the motors.

Checks: model files, Python packages, webcam, gamepad, Tello link, battery,
temperature, Wi-Fi SNR, video stream frame rate, and the frame colour order.

  python preflight_check.py            # with the Tello on and the laptop on its Wi-Fi
  python preflight_check.py --no-drone # just the laptop side
"""

import argparse
import importlib
import os
import time

import cv2

from tello_core import config

results = []


def check(name, ok, detail="", warn=False):
    results.append((name, "GO" if ok else ("WARN" if warn else "NO-GO"), detail))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-drone", action="store_true")
    ap.add_argument("--webcam", action="store_true", help="also test the laptop webcam (only for laptop gestures)")
    args = ap.parse_args()

    for f in (config.YOLO_MODEL, config.YOLO_POSE_MODEL, config.HAND_MODEL):
        check(f"model {f}", os.path.exists(f), "" if os.path.exists(f) else "missing (auto-download on first use)",
              warn=True)
    for mod in ("djitellopy", "cv2", "mediapipe", "ultralytics", "numpy", "rich", "pynput", "aiohttp", "qrcode",
                "pygame", "lap"):
        try:
            importlib.import_module(mod)
            check(f"python: {mod}", True)
        except Exception as e:
            check(f"python: {mod}", False, str(e), warn=mod in ("pygame", "qrcode", "rich"))

    if args.webcam:                                   # the laptop is the ground station: webcam only for laptop gestures
        cap = cv2.VideoCapture(config.WEBCAM_INDEX, cv2.CAP_DSHOW)
        ok = cap.isOpened() and cap.read()[0]
        cap.release()
        check("laptop webcam (gestures)", ok, "" if ok else "laptop gestures unavailable (buttons / PS4 still work)",
              warn=True)

    try:
        from tello_core.inputs import GamepadSticks
        gp = GamepadSticks(log=lambda m: None)
        gp.start()
        check("gamepad", gp.connected, gp.name if gp.connected else "none (keyboard / phone still work)", warn=True)
    except Exception as e:
        check("gamepad", False, str(e), warn=True)

    try:                                              # the drone's Wi-Fi must not be OPEN (anyone could fly it)
        from wifi_secure import current_wifi
        ssid, auth = current_wifi()
        if ssid and ssid.upper().startswith("TELLO"):
            is_open = bool(auth) and auth.lower().startswith("open")
            check("drone Wi-Fi security", not is_open, f"{ssid}: {auth}" + (" -> python wifi_secure.py --lock" if is_open
                                                                           else ""), warn=True)
    except Exception:
        pass

    if not args.no_drone:
        from djitellopy import Tello
        t = Tello()
        try:
            t.connect()
            check("tello link", True)
        except Exception as e:
            check("tello link", False, f"{e} -> join the TELLO-XXXXXX Wi-Fi, drone powered on")
            return report()
        bat = t.get_battery()
        check("battery", bat >= config.MIN_TAKEOFF_BATTERY, f"{bat}% (need {config.MIN_TAKEOFF_BATTERY}%+, flips need 50%+)")
        temp = t.get_highest_temperature()
        check("temperature", temp < config.TEMP_WARN_C, f"{temp}C", warn=temp < config.TEMP_LAND_C)
        try:
            snr = int(str(t.query_wifi_signal_noise_ratio()).split()[0])
            check("wifi SNR", snr > 40, f"{snr} (higher is better; move closer / away from 2.4 GHz noise)", warn=True)
        except Exception as e:
            check("wifi SNR", False, str(e), warn=True)
        try:
            check("SDK version", True, str(t.query_sdk_version()))
        except Exception:
            pass
        st = t.get_current_state()
        check("state packets", bool(st), f"pitch {st.get('pitch')} roll {st.get('roll')} yaw {st.get('yaw')} vgx {st.get('vgx')}")
        try:
            t.streamon()
            fr = t.get_frame_read()
            last, n, t0 = None, 0, time.time()
            frame = None
            while time.time() - t0 < 4:
                f = fr.frame
                if f is not None and f is not last and f.ndim == 3 and f.shape[0] > 100:
                    n += 1
                    last = frame = f
                time.sleep(0.005)
            fps = n / 4
            check("video stream", fps > 15, f"{fps:.0f} fps, {frame.shape[1]}x{frame.shape[0]}" if frame is not None else "no frames",
                  warn=fps > 5)
            if frame is not None:
                bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                cv2.imwrite("preflight_frame.jpg", bgr)
                check("colour order", True, "djitellopy gives RGB -> converted to BGR (see preflight_frame.jpg)")
            t.streamoff()
        except Exception as e:
            check("video stream", False, str(e))
        t.end()
    report()


def report():
    try:
        from rich.console import Console
        from rich.table import Table
        tb = Table(title="TELLO PREFLIGHT")
        for c in ("check", "result", "detail"):
            tb.add_column(c)
        for n, r, d in results:
            style = {"GO": "green", "WARN": "yellow", "NO-GO": "bold red"}[r]
            tb.add_row(n, f"[{style}]{r}[/{style}]", d)
        Console().print(tb)
    except Exception:
        for n, r, d in results:
            print(f"{r:6} {n:28} {d}")
    nogo = [n for n, r, _ in results if r == "NO-GO"]
    print("\n>>> NO-GO: " + ", ".join(nogo) if nogo else "\n>>> ALL GO (no hard failures)")


if __name__ == "__main__":
    main()
