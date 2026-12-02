"""Confetti (gate passed) and fireworks (race / laps complete) drawn over the camera picture.

Pure screen effects: they never touch the drone. Used by the virtual course and by the real-gate racer.
"""

import math
import random
import time

import cv2
import numpy as np

COLOURS = [(0, 0, 255), (0, 165, 255), (0, 255, 255), (0, 255, 0), (255, 200, 0), (255, 0, 180), (255, 255, 255)]


class Celebrate:
    def __init__(self):
        self.parts = []          # [x, y, vx, vy, colour, born, life, kind]
        self.banner = None       # (text, colour, until)
        self.shells = []         # fireworks still to launch: (t_launch, x, y)

    def confetti(self, img_shape, n=120, text=None):
        """Two confetti cannons fire up from the bottom corners (gate passed)."""
        H, W = img_shape[:2]
        now = time.time()
        for i in range(n):
            left = i % 2 == 0
            x0 = 0.04 * W if left else 0.96 * W
            ang = math.radians(random.uniform(-82, -52) if left else random.uniform(-128, -98))
            sp = random.uniform(0.75, 1.15) * H
            self.parts.append([x0, 0.97 * H, sp * math.cos(ang), sp * math.sin(ang),
                               random.choice(COLOURS), now, random.uniform(2.2, 3.2), "confetti"])
        if text:
            self.banner = (text, (0, 255, 0), now + 1.8)

    def fireworks(self, img_shape, text="RACE COMPLETE!", shells=7):
        """Several firework shells over ~2.5 s + a big banner (laps / race complete)."""
        H, W = img_shape[:2]
        now = time.time()
        for i in range(shells):
            self.shells.append((now + i * 0.35, random.uniform(0.15, 0.85) * W, random.uniform(0.15, 0.5) * H))
        self.confetti(img_shape, n=200)
        self.banner = (text, (0, 255, 255), now + 4.0)

    def _explode(self, x, y):
        now = time.time()
        col = random.choice(COLOURS)
        for k in range(70):
            ang = 2 * math.pi * k / 70 + random.uniform(-0.05, 0.05)
            sp = random.uniform(120, 300)
            self.parts.append([x, y, sp * math.cos(ang), sp * math.sin(ang), col, now, random.uniform(0.9, 1.5),
                               "spark"])

    @property
    def busy(self):
        return bool(self.parts or self.shells or (self.banner and time.time() < self.banner[2]))

    def draw(self, img):
        now = time.time()
        if self.shells:
            due = [s for s in self.shells if s[0] <= now]
            self.shells = [s for s in self.shells if s[0] > now]
            for _, x, y in due:
                self._explode(x, y)
        alive = []
        for p in self.parts:
            x, y, vx, vy, col, born, life, kind = p
            age = now - born
            if age > life:
                continue
            g = 520 if kind == "confetti" else 160
            px = x + vx * age
            py = y + vy * age + 0.5 * g * age * age
            if kind == "confetti":
                if age > 0.8:                                                  # air drag: drift down
                    py = y + vy * 0.8 + 0.5 * g * 0.64 + 90 * (age - 0.8) ** 1.3 if vy * 0.8 + 0.5 * g * 0.64 < 0 else py
                px += 12 * math.sin(age * 9 + born)
                w = int(4 + 7 * abs(math.sin(age * 7 + born * 3)))           # tumbling paper
                cv2.rectangle(img, (int(px), int(py)), (int(px) + w, int(py) + 7), col, -1)
            else:
                fade = 1.0 - age / life                                         # sparks shrink as they burn out
                c = col
                cv2.circle(img, (int(px), int(py)), max(1, int(4 * fade + 0.5)), c, -1, cv2.LINE_AA)
                if fade > 0.3:
                    cv2.line(img, (int(px), int(py)), (int(px - vx * 0.06 * fade), int(py - vy * 0.06 * fade)), c, 2,
                             cv2.LINE_AA)
            alive.append(p)
        self.parts = alive[-1500:]
        if self.banner and now < self.banner[2]:
            text, col, _ = self.banner
            H, W = img.shape[:2]
            scale = 1.6 if len(text) < 18 else 1.2
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, scale, 4)
            x, y = W // 2 - tw // 2, int(H * 0.30)
            cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_DUPLEX, scale, (0, 0, 0), 9, cv2.LINE_AA)
            cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_DUPLEX, scale, col, 4, cv2.LINE_AA)
        return img
