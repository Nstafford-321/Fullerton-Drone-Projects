"""ground_cam - the phone/webcam on the tripod: sends every frame to the Air65 controller.

Author: Nicholas Stafford, built with Claude Code
Packet = 8-byte send time (ms, little-endian) + width/height (2+2 bytes) + raw BGRA pixels.
"""
import struct

from controller import Robot

PERIOD = 33                     # ms, ~30 fps

robot = Robot()
step = int(robot.getBasicTimeStep())
camera = robot.getDevice("camera")
camera.enable(PERIOD)
emitter = robot.getDevice("emitter")
w, h = camera.getWidth(), camera.getHeight()
t_ms = 0
while robot.step(step) != -1:
    t_ms += step
    if t_ms % PERIOD == 0:
        img = camera.getImage()
        if img:
            emitter.send(struct.pack("<qHH", t_ms, w, h) + img)
