"""Lock the Tello's Wi-Fi: replace the OPEN default network with WPA2 + a long random password.

Out of the box a Tello broadcasts an open TELLO-XXXXXX network and its command port has no login, so anyone in
range can join and fly it. The SDK 'wifi <ssid> <password>' command puts a WPA2 password on the drone's network.

    python wifi_secure.py --check              # is the Wi-Fi this laptop is on open or protected?
    python wifi_secure.py --lock               # laptop on the drone's Wi-Fi: set a strong random password
    python wifi_secure.py --lock --name RACER1 # ...and rename the network to TELLO-RACER1

The password is saved to _tello_wifi_secret.txt next to this file (files starting with "_" are never copied to
the shared Drive folder) and is NOT printed. The drone restarts; reconnect the laptop with the new password.

Limits (honest): nothing wireless is unbreachable. WPA2 with a 20-character random password is strong against
outsiders, but - holding the drone's power button ~5 s resets the Wi-Fi to OPEN (anyone with the drone in hand can
undo this), - anyone who learns the password can fly it (the Tello has no second login), so keep the file private.
Swarm / router mode: the router's WPA2/WPA3 password protects the drones instead - use a private network.
"""

import argparse
import datetime
import os
import re
import secrets
import string
import subprocess
import sys

SECRET_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_tello_wifi_secret.txt")
ALPHABET = string.ascii_letters + string.digits      # no spaces / symbols: the SDK command is space-separated


def current_wifi():
    """(ssid, authentication) of the Wi-Fi this Windows laptop is connected to, via netsh."""
    try:
        out = subprocess.run(["netsh", "wlan", "show", "interfaces"], capture_output=True, text=True,
                             timeout=10).stdout
    except Exception:
        return None, None
    ssid = re.search(r"^\s*SSID\s*:\s*(.+)$", out, re.M)
    auth = re.search(r"^\s*Authentication\s*:\s*(.+)$", out, re.M)
    return (ssid.group(1).strip() if ssid else None), (auth.group(1).strip() if auth else None)


def check():
    ssid, auth = current_wifi()
    if ssid is None:
        print("Not connected to any Wi-Fi (or netsh unavailable).")
        return 1
    print(f"Connected to: {ssid}   security: {auth}")
    if auth and auth.lower().startswith("open"):
        print("  -> OPEN network: anyone in range can join it" +
              (" and fly the drone. Run:  python wifi_secure.py --lock" if ssid.upper().startswith("TELLO") else "."))
        return 2
    print("  -> password protected.")
    return 0


def lock(name=None, yes=False):
    ssid_now, auth = current_wifi()
    if not ssid_now or not ssid_now.upper().startswith("TELLO"):
        print(f"The laptop is on '{ssid_now}', not a TELLO-xxxxxx network. Join the drone's Wi-Fi first.")
        return 1
    new_ssid = f"TELLO-{name}" if name else ssid_now
    if not re.fullmatch(r"[A-Za-z0-9_\-]{1,32}", new_ssid):
        print("Network name: letters, digits, - and _ only (max 32).")
        return 1
    password = "".join(secrets.choice(ALPHABET) for _ in range(20))     # ~119 bits
    print(f"This will set the drone's Wi-Fi to  {new_ssid}  with a new 20-character WPA2 password,")
    print(f"saved to {SECRET_FILE} (not shown here). The drone restarts afterwards.")
    if not yes and input("Type YES to continue: ").strip() != "YES":
        print("cancelled - nothing changed")
        return 1
    from djitellopy import Tello
    t = Tello()
    t.connect()
    try:
        sn = t.send_read_command("sn?")
    except Exception:
        sn = "?"
    # save FIRST, so the password is never lost if the drone accepts it and restarts
    with open(SECRET_FILE, "a", encoding="utf-8") as f:
        f.write(f"{datetime.datetime.now():%Y-%m-%d %H:%M}  drone {sn}  network {new_ssid}  password {password}\n")
    try:
        os.chmod(SECRET_FILE, 0o600)
    except OSError:
        pass
    try:
        t.send_control_command(f"wifi {new_ssid} {password}")
    except Exception as e:
        print(f"The drone didn't confirm ({e}). It may still have applied it - try joining {new_ssid}.")
        return 1
    print(f"Done. The drone restarts as {new_ssid} (WPA2). Join it with the password from {os.path.basename(SECRET_FILE)}.")
    print("Forgot it? Hold the power button ~5 s (drone on) to reset the Wi-Fi to open, then run --lock again.")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--lock", action="store_true")
    ap.add_argument("--name", help="new network name suffix: TELLO-<name>")
    ap.add_argument("--yes", action="store_true", help="don't ask for confirmation")
    a = ap.parse_args()
    if a.lock:
        return lock(a.name, a.yes)
    return check()


if __name__ == "__main__":
    sys.exit(main())
