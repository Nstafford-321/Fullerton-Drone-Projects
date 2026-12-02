"""Make HORUS SKYWORKS a click-to-start desktop app (Windows): an icon made from the company's own logo
(assets/horus_logo.png -> assets/horus.ico) and shortcuts on the Desktop and in the Start menu that open
'HORUS SKYWORKS.pyw' with this project's Python - no terminal.

  python tools/make_desktop_app.py            # Desktop + Start menu
  python tools/make_desktop_app.py --no-start # Desktop only
  python tools/make_desktop_app.py --remove   # take the shortcuts away again
"""

import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAME = "HORUS SKYWORKS"


def make_icon(png=os.path.join(ROOT, "assets", "horus_logo.png"), ico=os.path.join(ROOT, "assets", "horus.ico")):
    """Square icon from the logo file itself (padded on the logo's navy, never redrawn)."""
    from PIL import Image
    img = Image.open(png).convert("RGBA")
    side = max(img.size)
    sq = Image.new("RGBA", (side, side), (1, 17, 32, 255))       # the logo's own navy #011120
    sq.alpha_composite(img, ((side - img.width) // 2, (side - img.height) // 2))
    sq.save(ico, sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    return ico


def _folder(kind):
    out = subprocess.run(["powershell", "-NoProfile", "-Command", f"[Environment]::GetFolderPath('{kind}')"],
                         capture_output=True, text=True)
    return out.stdout.strip()


def make_shortcut(folder, ico):
    """A .lnk in `folder`: pythonw 'HORUS SKYWORKS.pyw', started in the project folder, with the logo icon."""
    pyw = os.path.join(ROOT, ".venv", "Scripts", "pythonw.exe")
    if not os.path.exists(pyw):
        pyw = sys.executable.replace("python.exe", "pythonw.exe")
    lnk = os.path.join(folder, f"{NAME}.lnk")
    app = os.path.join(ROOT, f"{NAME}.pyw")
    ps = ("$s = (New-Object -ComObject WScript.Shell).CreateShortcut($env:HS_LNK); "
          "$s.TargetPath = $env:HS_PYW; $s.Arguments = '\"' + $env:HS_APP + '\"'; "
          "$s.WorkingDirectory = $env:HS_ROOT; $s.IconLocation = $env:HS_ICO; "
          "$s.Description = 'HORUS SKYWORKS - Ground Control / Flight Hub'; $s.Save()")
    env = dict(os.environ, HS_LNK=lnk, HS_PYW=pyw, HS_APP=app, HS_ROOT=ROOT, HS_ICO=ico)
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True, env=env)
    return lnk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-start", action="store_true", help="Desktop shortcut only")
    ap.add_argument("--remove", action="store_true", help="delete the shortcuts")
    a = ap.parse_args()
    folders = [_folder("Desktop")] + ([] if a.no_start else [_folder("Programs")])
    if a.remove:
        for f in folders:
            p = os.path.join(f, f"{NAME}.lnk")
            if os.path.exists(p):
                os.remove(p)
                print("removed", p)
        return
    ico = make_icon()
    print("icon:", ico)
    for f in folders:
        print("shortcut:", make_shortcut(f, ico))
    print(f"\nDouble-click '{NAME}' on the Desktop (or find it in the Start menu). Logs go to logs/app_*.log.")


if __name__ == "__main__":
    main()
