"""devices - the laptop's side of the real hardware, shared by the click-and-go scripts.

Author: Nicholas Stafford, built with Claude Code

  settings      remembers your camera number, Arduino port and course in air65_settings.json
  VideoFeed     the FPV picture (goggles AV-out -> USB capture dongle, or a USB 5.8 GHz
                receiver), grabbed on its own thread so the newest frame is always ready,
                resized to 640x480 and - once calibrated - corrected to the same
                straight-line lens the pilot and the simulator use
  StickLink     sticks -> Arduino UNO (trainer_ppm sketch) -> TX12 trainer jack
"""
import json
import math
import os
import sys
import threading
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SETTINGS_FILE = os.path.join(ROOT, "air65_settings.json")
CALIBRATION_FILE = os.path.join(ROOT, "camera_calibration.json")
sys.path.insert(0, os.path.join(ROOT, "pilot"))

WIDTH, HEIGHT = 640, 480
PILOT_FOV = 2.0                 # rad horizontal: the straight-line view the pilot works in (same as the sim)


# ------------------------------------------------------------------ settings
def load_settings():
    try:
        with open(SETTINGS_FILE) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def save_settings(s):
    with open(SETTINGS_FILE, "w") as f:
        json.dump(s, f, indent=2)


def ask(prompt, default=None):
    tip = f" [{default}]" if default is not None else ""
    answer = input(f"{prompt}{tip}: ").strip()
    return answer if answer else (str(default) if default is not None else "")


def pick_camera(settings, change=False):
    """Camera number of the video receiver; asks once, then remembers."""
    if "camera" in settings and not change:
        return int(settings["camera"])
    print("Looking for video devices (the FPV receiver shows up as a webcam)...")
    found = []
    for i in range(6):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        ok = cap.isOpened() and cap.read()[0]
        cap.release()
        if ok:
            found.append(i)
            print(f"  camera {i}")
    if not found:
        print("No video devices found. Plug in the capture dongle / receiver and try again.")
        sys.exit(1)
    print("Tip: your laptop's own webcam is usually 0; the FPV receiver is usually the higher number.")
    cam = int(ask("Which camera is the FPV video", found[-1]))
    settings["camera"] = cam
    save_settings(settings)
    return cam


def pick_port(settings, change=False):
    """COM port of the Arduino UNO; asks once, then remembers."""
    try:
        from serial.tools import list_ports
    except ImportError:
        print("Needs pyserial:  pip install pyserial")
        sys.exit(1)
    ports = list(list_ports.comports())
    names = [p.device for p in ports]
    if settings.get("port") in names and not change:
        return settings["port"]
    if not ports:
        print("No COM ports found. Plug the Arduino UNO into the laptop and try again.")
        sys.exit(1)
    guess = None
    print("Serial ports:")
    for p in ports:
        print(f"  {p.device:8s} {p.description}")
        if guess is None and any(k in p.description for k in ("Arduino", "CH340", "USB-SERIAL", "USB Serial")):
            guess = p.device
    port = ask("Which one is the Arduino", guess or names[0]).upper()
    settings["port"] = port
    save_settings(settings)
    return port


# ------------------------------------------------------------------ video
class Undistort:
    """Fisheye lens (calibrated) -> the straight-line 640x480 view with PILOT_FOV."""

    def __init__(self):
        self.maps = None
        if not os.path.exists(CALIBRATION_FILE):
            return
        with open(CALIBRATION_FILE) as f:
            cal = json.load(f)
        K, D = np.array(cal["K"]), np.array(cal["D"])
        f_new = (WIDTH / 2) / math.tan(PILOT_FOV / 2)
        K_new = np.array([[f_new, 0, WIDTH / 2], [0, f_new, HEIGHT / 2], [0, 0, 1]])
        self.maps = cv2.fisheye.initUndistortRectifyMap(K, D, np.eye(3), K_new, (WIDTH, HEIGHT), cv2.CV_16SC2)

    @property
    def calibrated(self):
        return self.maps is not None

    def __call__(self, frame):
        if self.maps is None:
            return frame
        return cv2.remap(frame, self.maps[0], self.maps[1], cv2.INTER_LINEAR)


class VideoFeed:
    """Grabs frames on a background thread; frames() returns the new ones since the last call."""

    def __init__(self, camera, undistort=True):
        self.cap = cv2.VideoCapture(camera, cv2.CAP_DSHOW)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self.cap.isOpened():
            raise RuntimeError(f"could not open camera {camera}")
        self.fix = Undistort() if undistort else (lambda f: f)
        self.lock = threading.Lock()
        self.new = []
        self.latest = None
        self.running = True
        threading.Thread(target=self.loop, daemon=True).start()

    def loop(self):
        while self.running:
            ok, frame = self.cap.read()
            t = time.monotonic()
            if not ok:
                time.sleep(0.01)
                continue
            frame = self.fix(cv2.resize(frame, (WIDTH, HEIGHT)))
            with self.lock:
                self.new.append((t, frame))
                self.new = self.new[-3:]
                self.latest = frame

    def frames(self):
        with self.lock:
            out, self.new = self.new, []
        return out

    def close(self):
        self.running = False
        time.sleep(0.05)
        self.cap.release()


# ------------------------------------------------------------------ sticks
class StickLink:
    """Sticks (pilot convention: roll/pitch/yaw -1..1, right/forward/right positive,
    throttle 0..1) -> microseconds in AETR order -> the Arduino."""

    def __init__(self, port):
        import serial
        self.ser = serial.Serial(port, 115200, timeout=0.05)
        time.sleep(2.0)                              # the UNO resets when the port opens
        self.ser.reset_input_buffer()

    @staticmethod
    def to_us(roll, pitch, yaw, throttle):
        c = lambda v: int(round(1500 + 500 * max(-1.0, min(1.0, v))))
        thr = int(round(1000 + 1000 * max(0.0, min(1.0, throttle))))
        return c(roll), c(pitch), thr, c(yaw)

    def send(self, roll, pitch, yaw, throttle):
        r, p, t, y = self.to_us(roll, pitch, yaw, throttle)
        self.ser.write(f"{r},{p},{t},{y}\n".encode())
        return r, p, t, y

    def safe(self):
        """Sticks centered, throttle at minimum."""
        return self.send(0.0, 0.0, 0.0, 0.0)

    def close(self):
        try:
            for _ in range(5):
                self.safe()
                time.sleep(0.02)
        finally:
            self.ser.close()
