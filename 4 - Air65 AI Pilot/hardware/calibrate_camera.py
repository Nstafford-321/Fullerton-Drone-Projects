"""calibrate_camera - measure the Air65 camera's fisheye lens once, so the AI can judge distances.

Author: Nicholas Stafford, built with Claude Code

1. Print hardware/checkerboard_9x6.png at 100% / "actual size" (US Letter, landscape)
   and tape it flat to a piece of cardboard.
2. Power the drone (props off), video coming in like in "3 - Check the video".
3. Run this, then slowly move the board in front of the drone's camera: near and far,
   tilted, in every corner of the picture. It grabs a view by itself every second
   the whole board is visible (green dots). 20 views and it's done.
4. It saves camera_calibration.json; from then on every script straightens the
   picture to the same lens the simulator uses.

Keys: q = quit without saving, c = calculate now (needs at least 10 views)
"""
import json
import os
import sys
import time

import cv2
import numpy as np

import devices

BOARD = (9, 6)            # inner corners of the printed checkerboard
SQUARE_MM = 25.0
WANTED = 20


def make_board_png(path):
    """10 x 7 squares of 25 mm at 300 dpi on a landscape US Letter page."""
    px = int(round(SQUARE_MM / 25.4 * 300))
    page = np.full((2550, 3300), 255, np.uint8)
    w, h = (BOARD[0] + 1) * px, (BOARD[1] + 1) * px
    x0, y0 = (3300 - w) // 2, (2550 - h) // 2
    for r in range(BOARD[1] + 1):
        for c in range(BOARD[0] + 1):
            if (r + c) % 2 == 0:
                page[y0 + r * px:y0 + (r + 1) * px, x0 + c * px:x0 + (c + 1) * px] = 0
    cv2.putText(page, "Air65 calibration board - print at 100% (actual size): squares must measure 25 mm",
                (x0, y0 - 40), cv2.FONT_HERSHEY_SIMPLEX, 1.4, 0, 3, cv2.LINE_AA)
    cv2.imwrite(path, page)


def main():
    png = os.path.join(devices.ROOT, "hardware", "checkerboard_9x6.png")
    if not os.path.exists(png):
        make_board_png(png)
        print("Opening the checkerboard - print it at 100% / actual size, then come back.")
        os.startfile(png)
        input("Press Enter once it is printed and taped flat to cardboard...")
    print(f"Checkerboard: {png}")
    settings = devices.load_settings()
    cam = devices.pick_camera(settings)
    feed = devices.VideoFeed(cam, undistort=False)
    obj = np.zeros((1, BOARD[0] * BOARD[1], 3), np.float64)
    obj[0, :, :2] = np.mgrid[0:BOARD[0], 0:BOARD[1]].T.reshape(-1, 2) * SQUARE_MM / 1000.0
    views, last_grab = [], 0.0
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK
    print("Move the board around in front of the camera. q = quit, c = calculate now.")
    while True:
        got = feed.frames()
        if not got:
            time.sleep(0.005)
            continue
        frame = got[-1][1]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        ok, corners = cv2.findChessboardCorners(gray, BOARD, flags)
        view = frame.copy()
        if ok:
            corners = cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1),
                                       (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01))
            cv2.drawChessboardCorners(view, BOARD, corners, ok)
            if time.time() - last_grab > 1.0:
                views.append(corners.reshape(1, -1, 2).astype(np.float64))
                last_grab = time.time()
        cv2.putText(view, f"views {len(views)}/{WANTED}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 255, 0) if ok else (0, 0, 255), 2, cv2.LINE_AA)
        cv2.imshow("Air65 camera calibration  (q quit, c calculate)", view)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            feed.close()
            return
        if len(views) >= WANTED or (key == ord("c") and len(views) >= 10):
            break
    feed.close()
    cv2.destroyAllWindows()
    print(f"Calculating from {len(views)} views...")
    K, D = np.zeros((3, 3)), np.zeros((4, 1))
    try:
        rms, K, D, _r, _t = cv2.fisheye.calibrate(
            [obj] * len(views), views, (devices.WIDTH, devices.HEIGHT), K, D,
            flags=cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC | cv2.fisheye.CALIB_FIX_SKEW,
            criteria=(cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 100, 1e-6))
    except cv2.error as e:
        print(f"Calibration failed ({e}). Try again with the board flatter and in more places.")
        sys.exit(1)
    with open(devices.CALIBRATION_FILE, "w") as f:
        json.dump({"K": K.tolist(), "D": D.tolist(), "rms_px": rms, "views": len(views),
                   "size": [devices.WIDTH, devices.HEIGHT], "made": time.strftime("%Y-%m-%d %H:%M")}, f, indent=2)
    print(f"Saved {devices.CALIBRATION_FILE}  (error {rms:.2f} px - under 1 px is good, under 2 px is OK)")


if __name__ == "__main__":
    main()
