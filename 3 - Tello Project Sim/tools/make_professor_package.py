"""Build the folder to give a professor / reviewer: the SIMULATOR ready to run + the CODE to read - nothing else.

    python tools/make_professor_package.py                 # -> Desktop\\HORUS SKYWORKS - Nicholas Stafford
    python tools/make_professor_package.py --code-only     # just a small .zip of the code (for e-mail)

  HORUS SKYWORKS - Nicholas Stafford\\
    START HORUS SKYWORKS.bat  double-click: the HORUS SKYWORKS desktop app (MAIN MENU -> SIMULATOR); nothing to install
    READ ME FIRST.txt       author, licence, how to start, where to begin reading
    LICENSE.txt
    CODE\\                   only the source (Python files + guides) - CODE_GUIDE.md is the place to start
    program\\                Python + libraries + AI models (MAKE PORTABLE FOLDER.bat); no need to open it

Never copied: the Wi-Fi password file, flight logs / scans (DATA), datasets, training runs, the .venv.

Author: Nicholas Stafford (developed with Claude Code). (c) 2026 Nicholas Stafford, all rights reserved -
no copying or changing without his permission; see LICENSE.txt.
"""
import argparse
import glob
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(os.path.expanduser("~"), "Desktop", "HORUS SKYWORKS - Nicholas Stafford")

CODE = ["tello_master.py", "HORUS SKYWORKS.pyw", "run_simulations.py", "preflight_check.py",
        "flight_logs.py", "gate_tuner.py", "calibrate_odometry.py", "setup_models.py", "wifi_secure.py",
        "tello_core/*.py", "tools/*.py", "tests/*.py", "trackers/*.yaml",
        "README.md", "CODE_GUIDE.md", "CONTROLS.md", "RACE_DAY.md", "VIRTUAL_RACE.md", "CHANGES.md", "LICENSE.txt",
        "requirements.txt"]
NEVER = ("_tello_wifi_secret",)

READ_ME = """HORUS SKYWORKS - DJI Tello EDU control station, autonomous racer and simulator
===============================================================================
Author: Nicholas Stafford - developed with Claude Code (Anthropic's AI coding assistant).
(c) 2026 Nicholas Stafford. All rights reserved: you may read the code and run the program; copying, changing or
sharing the code needs Nicholas Stafford's written permission (LICENSE.txt).

TRY IT (Windows 10 / 11, 64-bit - nothing to install)
  Copy this folder onto the PC first (it starts much faster than from a USB stick), then double-click
  START HORUS SKYWORKS.bat  ->  the HORUS SKYWORKS desktop app opens  ->  MAIN MENU -> SIMULATOR.
  RACE GO = watch the autonomous racer fly the gates.
  Keys: SPACE = kill motors, L = land, H = hover. The mouse works on every button.

READ THE CODE
  CODE\\CODE_GUIDE.md  - what to read first, how one tick of flight works, where each feature lives.
  CODE\\README.md      - what it does and the research it builds on.

The "program" folder holds Python, the libraries and the AI models the simulator needs - no need to open it.
"""

START = ('@echo off\r\nrem HORUS SKYWORKS (Nicholas Stafford) - opens the app; pick SIMULATOR in the MAIN MENU.\r\n'
         'cd /d "%~dp0program\\app"\r\nstart "" "%~dp0program\\python\\pythonw.exe" "HORUS SKYWORKS.pyw"\r\n')


def code_files():
    seen = []
    for pat in CODE:
        for f in sorted(glob.glob(os.path.join(HERE, pat))):
            rel = os.path.relpath(f, HERE)
            if os.path.isfile(f) and not any(n in rel for n in NEVER) and rel not in seen:
                seen.append(rel)
    return seen


def copy_code(dest):
    if os.path.isdir(dest):
        shutil.rmtree(dest)
    files = code_files()
    for rel in files:
        os.makedirs(os.path.join(dest, os.path.dirname(rel)), exist_ok=True)
        shutil.copy2(os.path.join(HERE, rel), os.path.join(dest, rel))
    return files


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--code-only", action="store_true", help="only a small zip of the code (~0.7 MB, for e-mail)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    zip_name = os.path.join(a.out, "HORUS SKYWORKS code - Nicholas Stafford")
    if a.code_only:                                     # one small file, next to (not inside) the full folder
        tmp = os.path.join(a.out, "_code_tmp")
        copy_code(os.path.join(tmp, "CODE"))
        shutil.copy2(os.path.join(HERE, "LICENSE.txt"), os.path.join(tmp, "CODE"))
        print(f"zip: {shutil.make_archive(zip_name, 'zip', tmp, 'CODE')}")
        shutil.rmtree(tmp)
        return
    files = copy_code(os.path.join(a.out, "CODE"))
    print(f"CODE: {len(files)} files")
    if os.path.exists(zip_name + ".zip"):               # (the first builds also put a code zip in here - one thing only)
        os.remove(zip_name + ".zip")
    shutil.copy2(os.path.join(HERE, "LICENSE.txt"), a.out)
    with open(os.path.join(a.out, "READ ME FIRST.txt"), "w", encoding="utf-8") as f:
        f.write(READ_ME)
    print("program: Python + libraries + models (MAKE PORTABLE FOLDER.bat, a few minutes the first time) ...")
    bat, dest = os.path.join(HERE, "MAKE PORTABLE FOLDER.bat"), os.path.join(a.out, "program")
    r = subprocess.run(f'"{bat}" "{dest}"', shell=True, cwd=HERE)      # shell=True: cmd /c ""bat" "dest"" (spaces)
    if r.returncode != 0:
        sys.exit("the program folder failed - see above")
    for extra in ("START HORUS SKYWORKS.bat", "README.txt"):                  # the folder's own starter replaces these
        p = os.path.join(a.out, "program", extra)
        if os.path.exists(p):
            os.remove(p)
    old = os.path.join(a.out, "START SIMULATOR.bat")                       # (the first build's name)
    if os.path.exists(old):
        os.remove(old)
    with open(os.path.join(a.out, "START HORUS SKYWORKS.bat"), "w", newline="") as f:
        f.write(START)
    print(f"Done: {a.out}")


if __name__ == "__main__":
    main()
