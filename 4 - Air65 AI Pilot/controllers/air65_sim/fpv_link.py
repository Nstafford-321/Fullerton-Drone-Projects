"""fpv_link - the radio links between the Air65 and the laptop, as on the real hardware.

Author: Nicholas Stafford, built with Claude Code

Video (drone -> laptop): C03 analog camera -> 5.8 GHz VTX -> USB 5.8 GHz receiver
(UVC webcam) -> OpenCV. Delay ~70 ms (capture buffering dominates), soft and noisy
picture, washed-out colors, now and then a band of static or a dropped frame.

Sticks (laptop -> drone): Python -> USB serial -> ESP32 -> PPM into the TX12's
trainer jack (22.5 ms frames) -> ELRS 2.4 GHz -> Betaflight. Each PPM frame
carries the newest command; channels are 1 us steps (1000-2000 us).
The laptop gets NO telemetry in this setup - only the picture.
"""
import random

import cv2
import numpy as np

VIDEO_LATENCY = 0.070           # s, camera -> laptop (mean)
VIDEO_JITTER = 0.008            # s
NOISE_SIGMA = 7.0               # grey levels of analog noise
SATURATION = 0.8                # analog color is washed out
STATIC_BAND_CHANCE = 0.03       # per frame: a band of static rolls through
DROPOUT_CHANCE = 0.004          # per frame: the receiver shows a frame of pure static

SERIAL_DELAY = 0.002            # s, laptop -> ESP32
PPM_FRAME = 0.0225              # s, one PPM frame on the trainer jack
ELRS_DELAY = (0.002, 0.006)     # s, radio -> drone (250 Hz packets + air time)


class VideoLink:
    def __init__(self, seed, latency=VIDEO_LATENCY, analog=True):
        """analog=False: a USB webcam / phone camera - clean digital picture, light sensor noise."""
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)
        self.latency = latency
        self.analog = analog
        self.queue = []

    def push(self, t, bgr):
        frame = self.degrade(bgr)
        delay = max(0.035, self.rng.gauss(self.latency, VIDEO_JITTER))
        self.queue.append((t + delay, frame))

    def poll(self, t):
        """Frames that have reached the laptop by time t: (arrival time, BGR image)."""
        ready = [f for f in self.queue if f[0] <= t]
        if ready:
            self.queue = [f for f in self.queue if f[0] > t]
        return ready

    def degrade(self, bgr):
        h, w = bgr.shape[:2]
        if not self.analog:
            img = cv2.GaussianBlur(bgr, (3, 3), 0.6).astype(np.int16)
            img += self.np_rng.normal(0.0, 3.0, (h, w, 1)).astype(np.int16)
            return np.clip(img, 0, 255).astype(np.uint8)
        if self.rng.random() < DROPOUT_CHANCE:
            return self.np_rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
        img = cv2.GaussianBlur(bgr, (3, 3), 0.8)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        hsv[:, :, 1] = (hsv[:, :, 1] * SATURATION).astype(np.uint8)
        img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR).astype(np.int16)
        img += self.np_rng.normal(0.0, NOISE_SIGMA, (h, w, 1)).astype(np.int16)   # luma noise
        if self.rng.random() < STATIC_BAND_CHANCE:
            y0 = self.rng.randrange(0, h - 20)
            band = self.rng.randrange(6, 40)
            img[y0:y0 + band] = self.np_rng.integers(0, 255, (min(band, h - y0), w, 1), dtype=np.int16)
        return np.clip(img, 0, 255).astype(np.uint8)


class StickLink:
    def __init__(self, seed):
        self.rng = random.Random(seed + 1)
        self.pending = []           # (time it reaches the ESP32, sticks)
        self.latest = None          # what the ESP32 is outputting
        self.next_frame = 0.0
        self.in_flight = []         # (time it reaches the drone, sticks)

    def send(self, t, sticks):
        self.pending.append((t + SERIAL_DELAY, sticks))

    def poll(self, t):
        """Stick packets arriving at the drone by time t (oldest first)."""
        while self.next_frame <= t:
            ready = [p for p in self.pending if p[0] <= self.next_frame]
            if ready:
                self.latest = ready[-1][1]
                self.pending = [p for p in self.pending if p[0] > self.next_frame]
            if self.latest is not None:
                arrive = self.next_frame + PPM_FRAME + self.rng.uniform(*ELRS_DELAY)
                self.in_flight.append((arrive, quantize(self.latest)))
            self.next_frame += PPM_FRAME
        out = [p[1] for p in self.in_flight if p[0] <= t]
        if out:
            self.in_flight = [p for p in self.in_flight if p[0] > t]
        return out


def quantize(sticks):
    """PPM channels are whole microseconds: 1 us of 500 us per half stick."""
    roll, pitch, yaw, thr, arm = sticks
    q = lambda v: round(v * 500.0) / 500.0
    return (q(roll), q(pitch), q(yaw), round(thr * 1000.0) / 1000.0, arm)
