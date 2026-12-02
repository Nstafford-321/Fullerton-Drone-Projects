"""HORUS SKYWORKS - desktop app entry (double-click; no terminal window).

Runs the control station (tello_master.py) with this project's own Python, shows the MAIN MENU again whenever a
flight session ends (close the menu / QUIT to leave), writes everything the station prints to DATA/App Logs/, and
pops up a message box with the last lines if it ever fails to start.

Make the Desktop / Start-menu icon once:   python tools/make_desktop_app.py

Author: Nicholas Stafford (developed with Claude Code). (c) 2026 Nicholas Stafford, all rights reserved -
no copying or changing without his permission; see LICENSE.txt.
"""

import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BACK_TO_MENU = 10                                   # tello_master.py's exit code for "session over, show the menu"


def _python():
    """This project's venv Python, windowless (pythonw) when there is one."""
    for name in ("pythonw.exe", "python.exe"):
        p = os.path.join(HERE, ".venv", "Scripts", name)
        if os.path.exists(p):
            return p
    return sys.executable


def _message(title, text):
    try:
        import ctypes
        ctypes.windll.user32.MessageBoxW(None, text, title, 0x10)   # MB_ICONERROR
    except Exception:
        pass


def _single_instance():
    """True if this is the only HORUS SKYWORKS running (a Windows named mutex). A second copy can't reach the drone
    (its connection port is taken) - 10-26: clicked open 3 times while the first was connecting, two crashed."""
    try:
        import ctypes
        k32 = ctypes.windll.kernel32
        _single_instance.handle = k32.CreateMutexW(None, False, "Local\\HORUS_SKYWORKS_STATION")
        return k32.GetLastError() != 183                       # ERROR_ALREADY_EXISTS
    except Exception:
        return True


def main():
    if not _single_instance():
        _message("HORUS SKYWORKS", "HORUS SKYWORKS is already open (it may still be connecting to the drone - give it "
                                   "a few seconds). Use that window, or close it first.")
        return
    logs = os.path.join(HERE, "DATA", "App Logs")              # (tello_core/paths.py: the DATA folder)
    os.makedirs(logs, exist_ok=True)
    log_path = os.path.join(logs, time.strftime("app_%Y%m%d_%H%M%S.log"))
    env = dict(os.environ, HORUS_APP="1", PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    first = True
    with open(log_path, "a", encoding="utf-8", errors="replace") as log:
        while True:
            if not first:
                env["HORUS_NO_SPLASH"] = "1"                  # back from a flight: straight to the MAIN MENU
            first = False
            log.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} start =====\n")
            log.flush()
            code = subprocess.call([_python(), os.path.join(HERE, "tello_master.py")], cwd=HERE, env=env,
                                   stdout=log, stderr=subprocess.STDOUT, creationflags=flags)
            log.write(f"===== exit {code} =====\n")
            log.flush()
            if code == BACK_TO_MENU:
                continue
            if code != 0:
                with open(log_path, encoding="utf-8", errors="replace") as f:
                    tail = "".join(f.readlines()[-18:])
                _message("HORUS SKYWORKS - something went wrong",
                         f"The control station stopped (code {code}).\n\nLast lines of {log_path}:\n\n{tail}")
            return


if __name__ == "__main__":
    main()
