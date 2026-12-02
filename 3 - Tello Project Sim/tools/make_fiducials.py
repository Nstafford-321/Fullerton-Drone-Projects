"""Printable ArUco fiducial markers for HORUS SKYWORKS position fixes (fiducial localization).

    python tools/make_fiducials.py                 # ids 20-27, one per page, 20 cm black square
    python tools/make_fiducials.py --ids 20-35 --size 15

Writes PNG pages (300 dpi, US Letter) to fiducials_print/. Print at 100 % ("actual size", no fit-to-page), measure
the BLACK square with a ruler and put that size in fiducials.json - the range is only as good as that number.
Tape each sheet flat on a wall at drone height (~1.2 m), note where it is (cm from the take-off spot: x forward,
y right, z up) and which way it faces (yaw, degrees: 0 = facing the way the drone faces at take-off, 180 = facing
back toward the take-off spot), and add a line to fiducials.json:

    [{"id": 20, "x": 500, "y": 0, "z": 120, "yaw": 180, "size": 20}]

Gate markers use ids 1-19 (DICT_4X4_50), so fiducials start at 20.
"""

import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tello_core import config                     # noqa: E402

DPI = 300
PAGE = (int(8.5 * DPI), int(11 * DPI))             # US Letter, portrait


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ids", default="20-27", help="e.g. 20-27 or 20,21,25")
    ap.add_argument("--size", type=float, default=18.0, help="black square side in cm (max ~19 on Letter)")
    ap.add_argument("--out", default="fiducials_print")
    a = ap.parse_args()
    if "-" in a.ids:
        lo, hi = (int(v) for v in a.ids.split("-"))
        ids = list(range(lo, hi + 1))
    else:
        ids = [int(v) for v in a.ids.split(",")]
    os.makedirs(a.out, exist_ok=True)
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, config.FIDUCIAL_DICT))
    side = int(round(a.size / 2.54 * DPI))
    for i in ids:
        page = np.full((PAGE[1], PAGE[0]), 255, np.uint8)
        mk = cv2.aruco.generateImageMarker(d, i, side)
        x0, y0 = (PAGE[0] - side) // 2, (PAGE[1] - side) // 2 - 150
        page[y0:y0 + side, x0:x0 + side] = mk
        cv2.putText(page, f"HORUS SKYWORKS fiducial  ID {i}", (150, 200), cv2.FONT_HERSHEY_SIMPLEX, 2.2, 0, 5)
        cv2.putText(page, f"{config.FIDUCIAL_DICT}  black square = {a.size:g} cm (measure it!)", (150, PAGE[1] - 300),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.6, 0, 3)
        cv2.putText(page, "print at 100 % - tape flat - add to fiducials.json", (150, PAGE[1] - 200),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.6, 0, 3)
        cv2.imwrite(os.path.join(a.out, f"fiducial_{i}.png"), page)
    example = [{"id": i, "x": 0, "y": 0, "z": 120, "yaw": 180, "size": a.size} for i in ids]
    with open(os.path.join(a.out, "fiducials_template.json"), "w", encoding="utf-8") as f:
        json.dump(example, f, indent=1)
    print(f"{len(ids)} marker page(s) -> {a.out}/  (fill in x / y / yaw in fiducials_template.json, save as "
          f"{config.FIDUCIAL_FILE} in the project folder)")


if __name__ == "__main__":
    main()
