"""Small shared data types."""

from dataclasses import dataclass, field
from enum import Enum


class Gesture(str, Enum):
    NONE = "NONE"
    FIST = "FIST"
    OPEN_PALM = "OPEN_PALM"
    POINT = "POINT"
    PEACE = "PEACE"
    THREE = "THREE"
    FOUR = "FOUR"
    THUMBS_UP = "THUMBS_UP"
    THUMBS_DOWN = "THUMBS_DOWN"
    ROCK = "ROCK"
    OK = "OK"
    ARMS_UP = "ARMS_UP"      # from body pose, readable from far away
    TEN = "TEN"              # BOTH hands open (10 fingers) = FOLLOW ME


GESTURE_ICON = {
    Gesture.NONE: "-",
    Gesture.FIST: "FIST",
    Gesture.OPEN_PALM: "PALM 5",
    Gesture.POINT: "POINT 1",
    Gesture.PEACE: "PEACE 2",
    Gesture.THREE: "THREE 3",
    Gesture.FOUR: "FOUR 4",
    Gesture.THUMBS_UP: "THUMB UP",
    Gesture.THUMBS_DOWN: "THUMB DOWN",
    Gesture.ROCK: "ROCK",
    Gesture.OK: "OK",
    Gesture.ARMS_UP: "ARMS UP",
    Gesture.TEN: "BOTH HANDS 10",
}


@dataclass
class Detection:
    cls: str
    conf: float
    box: tuple            # x1, y1, x2, y2 in frame pixels
    track_id: int = -1
    keypoints: object = None   # (17, 3) array for pose detections

    @property
    def cx(self):
        return (self.box[0] + self.box[2]) / 2

    @property
    def cy(self):
        return (self.box[1] + self.box[3]) / 2

    @property
    def w(self):
        return self.box[2] - self.box[0]

    @property
    def h(self):
        return self.box[3] - self.box[1]


@dataclass
class DroneState:
    battery: float = 100
    height: float = 0          # cm above takeoff (Tello 'h')
    tof: float = 0             # cm, downward ToF
    baro: float = 0
    pitch: float = 0
    roll: float = 0
    yaw: float = 0
    vgx: float = 0             # raw Tello units (see config.VEL_SCALE_TO_CMS)
    vgy: float = 0
    vgz: float = 0
    templ: float = 0
    temph: float = 0
    flight_time: float = 0
    is_flying: bool = False
    busy: str = ""             # name of a blocking command in progress (takeoff/land/flip)
    link_age: float = 0.0      # seconds since last state packet
    wifi_snr: int = -1
    pad_id: int = -1           # Tello EDU mission pad under the drone (1-8), -1 = none
    pad_x: float = 0.0         # drone position relative to that pad (cm, pad coordinates)
    pad_y: float = 0.0
    pad_z: float = 0.0


@dataclass
class BrainOutput:
    rc: tuple = (0, 0, 0, 0)               # lr, fb, ud, yaw
    action: str = None                     # 'land' | 'takeoff' | 'flip:f' | ...
    status: str = ""
    color: tuple = (255, 255, 0)
    target: Detection = None
    target_dist: float = None
    overlay: dict = field(default_factory=dict)
