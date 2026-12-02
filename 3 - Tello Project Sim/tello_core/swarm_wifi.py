"""One command puts every Tello EDU in range on your Wi-Fi router (swarm / station mode) and finds their IPs.

The manual way (swarm_setup.py): join a drone's own TELLO-xxxxxx Wi-Fi by hand, send 'ap <router> <password>',
repeat for every drone, rejoin the router, scan. This module does the whole loop with Windows' netsh:
  1. 'netsh wlan show networks mode=bssid' -> every TELLO- / RMTT- network in range, strongest first
  2. per drone: add a temporary Wi-Fi profile, connect, wait for 'command' -> 'ok', send 'ap <router> <pw>',
     delete the temporary profile (the drone restarts and joins the router)
  3. back onto the router (its saved Windows profile), wait for an IP, scan the /24 until every drone answers
     (they need ~20-40 s to restart; scan_safe = swarm.scan surviving Windows' WSAECONNRESET)

Parsers are pure functions and netsh / UDP are injectable (runner, link_factory, scan_fn, clock), so all of it is
testable without a radio. Only the Tello EDU / RoboMaster TT have router mode (the original Tello has none) and
the router must be 2.4 GHz. Undo on a drone: hold its power button ~5 s -> back to its own TELLO-xxxxxx network.
The router password is never logged ('****'); a drone locked by wifi_secure.py is joined with the key it saved.
"""

import os
import re
import socket
import subprocess
import tempfile
import time
from xml.sax.saxutils import escape

from . import config

TELLO_IP, TELLO_CMD_PORT = "192.168.10.1", 8889


def scan(prefix, timeout=2.0):
    """Find Tellos on a /24 subnet ('192.168.1'): send 'command' to every host, collect who answers 'ok'."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("", 0))
    s.settimeout(0.2)
    for i in range(1, 255):
        try:
            s.sendto(b"command", (f"{prefix}.{i}", 8889))
        except OSError:
            pass
    found, t_end = set(), time.time() + timeout
    while time.time() < t_end:
        try:
            data, (ip, _) = s.recvfrom(1024)
            if data.strip().lower().startswith(b"ok"):
                found.add(ip)
        except OSError:          # timeout - or on Windows a swept host's 'port unreachable' (WSAECONNRESET 10054),
            continue             # which used to end the scan with no drones found
    s.close()
    return sorted(found, key=lambda a: int(a.split(".")[-1]))
DRONE_PREFIXES = ("TELLO-", "RMTT-")
TEMP_PROFILE_PREFIX = "HORUS-setup-"     # our temporary profiles never overwrite / delete one of yours
# Timings (getattr: they can move into config.py later without touching this file)
CONNECT_TIMEOUT_S = getattr(config, "SWARM_WIFI_CONNECT_S", 20.0)    # join a drone's Wi-Fi + 'command' -> 'ok'
ROUTER_TIMEOUT_S = getattr(config, "SWARM_WIFI_ROUTER_S", 30.0)      # back on the router with an IP
DISCOVER_TIMEOUT_S = getattr(config, "SWARM_WIFI_DISCOVER_S", 60.0)  # drones restart onto the router
POLL_S = 0.5                             # interface polling while joining a drone
RECONNECT_S = 8.0                        # re-issue 'netsh wlan connect' this often if it hasn't joined yet
DISCOVER_POLL_S = 3.0                    # pause between subnet scans
MASK = "****"

_KV = re.compile(r"^\s*(.+?)\s*:\s?(.*?)\s*$")              # "    Key name     : value" (value may hold ':')
_AUTH_KEYS = ("auth", "autent", "authent", "проверка подлинности")
_CHANNEL_KEYS = ("channel", "kanal", "canal", "canale", "канал")
_STATE_KEYS = ("state", "status", "état", "etat", "estado", "stato", "состояние")
_PROFILE_KEYS = ("profile", "profil", "perfil", "profilo", "профиль")
_NAME_KEYS = ("name", "nom", "nombre", "nome", "имя")


# ---------------------------------------------------------------- netsh text parsers (pure)
def parse_networks(netsh_text):
    """'netsh wlan show networks mode=bssid' -> [{ssid, auth, signal, bands, channels}] (hidden SSIDs dropped).

    signal = strongest BSSID in %, bands = ['2.4', '5', ...]. Keys are matched loosely (spacing, some languages);
    signal and band are recognised by their values ('88 %', '2,4 GHz') so they work in any language.
    """
    nets, cur = [], None
    for line in (netsh_text or "").splitlines():
        m = _KV.match(line)
        if not m:
            continue
        key, val = m.group(1).lower(), m.group(2)
        if re.fullmatch(r"ssid\s+\d+", key):                   # "SSID 3 : My Home Net" starts a network
            cur = {"ssid": val, "auth": None, "signal": None, "bands": [], "channels": []}
            nets.append(cur)
        elif cur is None or re.fullmatch(r"bssid\s+\d+", key):
            continue
        elif re.fullmatch(r"\d{1,3}\s*%", val):
            cur["signal"] = max(cur["signal"] or 0, int(re.match(r"\d+", val).group()))
        elif re.fullmatch(r"\d+(?:[.,]\d+)?\s*GHz", val, re.I):
            band = re.match(r"\d+(?:[.,]\d+)?", val).group().replace(",", ".")
            if band not in cur["bands"]:
                cur["bands"].append(band)
        elif key.startswith(_AUTH_KEYS):
            cur["auth"] = cur["auth"] or val
        elif key in _CHANNEL_KEYS and val.isdigit():
            cur["channels"].append(int(val))
    for n in nets:                                             # older Windows: no 'Band' line -> from the channel
        if not n["bands"]:
            n["bands"] = sorted({"2.4" if c <= 14 else "5" for c in n["channels"]})
    return [n for n in nets if n["ssid"]]


def parse_interface(netsh_text):
    """'netsh wlan show interfaces' -> {state, ssid, profile, name, connected} (the connected adapter first)."""
    blocks, cur = [], None
    for line in (netsh_text or "").splitlines():
        m = _KV.match(line)
        if not m:
            continue
        key, val = m.group(1).lower(), m.group(2)
        if not (key in _NAME_KEYS or key in _STATE_KEYS or key == "ssid" or key in _PROFILE_KEYS):
            continue                                           # header lines, BSSID, radio type, rates ...
        if key in _NAME_KEYS or cur is None:                   # every adapter's block starts with its Name
            cur = {"state": None, "ssid": None, "profile": None, "name": None}
            blocks.append(cur)
        if key in _NAME_KEYS:
            cur["name"] = val
        elif key in _STATE_KEYS:
            cur["state"] = val.lower()
        elif key == "ssid":
            cur["ssid"] = val or None
        elif key in _PROFILE_KEYS:
            cur["profile"] = val or None
    best = next((b for b in blocks if b["ssid"]), blocks[0] if blocks else
                {"state": None, "ssid": None, "profile": None, "name": None})
    # Windows only lists an SSID while connected, so that works in every language
    best["connected"] = bool(best["ssid"]) or (best["state"] or "").startswith("connected")
    return best


def parse_profiles(netsh_text):
    """'netsh wlan show profiles' -> saved profile names ('    All User Profile : MyRouter' lines)."""
    names = []
    for line in (netsh_text or "").splitlines():
        m = re.match(r"^\s{2,}\S.*?\s+:\s(.+?)\s*$", line)
        if m and m.group(1) not in names:
            names.append(m.group(1))
    return names


def is_drone_ssid(ssid):
    """A drone's own Wi-Fi by name (strict: SWARM setup joins these). FLY TELLO also knows a renamed one (10-27:
    'FCTello001') by the 192.168.10.x address the Tello hands out - RealDrone._find_on_network."""
    return bool(ssid) and ssid.upper().startswith(DRONE_PREFIXES)


def drone_ssids(networks):
    """TELLO- / RMTT- network names (any case), strongest signal first, no duplicates."""
    best = {}
    for n in networks:
        s = n.get("ssid")
        if is_drone_ssid(s):
            sig = n.get("signal") if n.get("signal") is not None else -1
            best[s] = max(best.get(s, -1), sig)
    return sorted(best, key=lambda s: (-best[s], s))


def is_secured(auth):
    """True for WPA / WEP networks ('WPA2-Personal'), False for open ones ('Open', 'Offen', unknown)."""
    return bool(auth) and re.search(r"wpa|wep|psk|sae|personal|enterprise", auth, re.I) is not None


def router_bands(networks, router_ssid):
    """Bands the router name is seen on in the scan: set() = not seen, {'2.4', '5'} = dual band."""
    out = set()
    for n in networks:
        if (n.get("ssid") or "").lower() == (router_ssid or "").lower():
            out.update(n.get("bands") or ["?"])
    return out


def router_problems(router_ssid, router_pass):
    """(errors, warnings) for the router name / password before anything is touched."""
    errors, warnings = [], []
    if not router_ssid:
        errors.append("give the router's Wi-Fi name: --router-ssid MyRouter")
    elif is_drone_ssid(router_ssid):
        errors.append(f"'{router_ssid}' is a drone network - give your ROUTER's Wi-Fi name")
    elif re.search(r"\s", router_ssid):
        errors.append("the router name has a space - the drone's 'ap' command is space-separated, rename the "
                      "router's 2.4 GHz network (letters, digits, - and _)")
    if router_pass and re.search(r"\s", router_pass):
        errors.append("the router password has a space - the drone's 'ap' command can't carry it")
    if router_pass is not None and not 8 <= len(router_pass) <= 63:
        warnings.append("WPA2 passwords are 8-63 characters - double-check it")
    return errors, warnings


def profile_xml(ssid, key=None, name=None):
    """Windows WLAN profile XML: open when key is None, WPA2-PSK/AES otherwise. name = profile name (def. ssid)."""
    def esc(s):
        return escape(s, {'"': "&quot;", "'": "&apos;"})
    if key is None:
        security = ("                <authentication>open</authentication>\n"
                    "                <encryption>none</encryption>\n"
                    "                <useOneX>false</useOneX>\n"
                    "            </authEncryption>\n")
    else:
        security = ("                <authentication>WPA2PSK</authentication>\n"
                    "                <encryption>AES</encryption>\n"
                    "                <useOneX>false</useOneX>\n"
                    "            </authEncryption>\n"
                    "            <sharedKey>\n"
                    "                <keyType>passPhrase</keyType>\n"
                    "                <protected>false</protected>\n"
                    f"                <keyMaterial>{esc(key)}</keyMaterial>\n"
                    "            </sharedKey>\n")
    return ('<?xml version="1.0"?>\n'
            '<WLANProfile xmlns="http://www.microsoft.com/networking/WLAN/profile/v1">\n'
            f"    <name>{esc(name or ssid)}</name>\n"
            "    <SSIDConfig>\n"
            "        <SSID>\n"
            f"            <hex>{ssid.encode('utf-8').hex().upper()}</hex>\n"
            f"            <name>{esc(ssid)}</name>\n"
            "        </SSID>\n"
            "    </SSIDConfig>\n"
            "    <connectionType>ESS</connectionType>\n"
            "    <connectionMode>manual</connectionMode>\n"
            "    <MSM>\n"
            "        <security>\n"
            "            <authEncryption>\n"
            f"{security}"
            "        </security>\n"
            "    </MSM>\n"
            "</WLANProfile>\n")


def mask(text, *secrets):
    """Replace every secret in text with ****."""
    text = str(text)
    for s in secrets:
        if s:
            text = text.replace(s, MASK)
    return text


def _masked(log, *secrets):
    return lambda m: log(mask(m, *secrets))


def _first_line(text):
    return next((ln.strip() for ln in (text or "").splitlines() if ln.strip()), "")


def _same(a, b):
    return bool(a) and bool(b) and a.lower() == b.lower()


def _sort_ips(ips):
    return sorted(set(ips), key=lambda a: tuple(int(x) if x.isdigit() else 0 for x in a.split(".")))


# ---------------------------------------------------------------- stored drone Wi-Fi keys (wifi_secure.py)
def parse_secret_text(text):
    """{NETWORK (upper case): password} from wifi_secure.py's secret file lines; the newest line wins."""
    keys = {}
    for line in (text or "").splitlines():
        m = re.search(r"\bnetwork\s+(\S+)\s+password\s+(\S+)\s*$", line)
        if m:
            keys[m.group(1).upper()] = m.group(2)
    return keys


def stored_key(ssid, path=None):
    """The password wifi_secure.py --lock gave this drone network, or None. Never printed or logged.

    Uses a reader in wifi_secure if it has one, else its SECRET_FILE (lines '... network X  password Y').
    """
    if path is None:
        try:
            import wifi_secure as ws
        except Exception:
            ws = None
        for fn_name in ("stored_key", "read_key", "key_for"):
            fn = getattr(ws, fn_name, None)
            if callable(fn):
                try:
                    k = fn(ssid)
                except Exception:
                    k = None
                return k if isinstance(k, str) and k else None
        path = getattr(ws, "SECRET_FILE", None) or os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "_tello_wifi_secret.txt")
    try:
        with open(path, encoding="utf-8") as f:
            return parse_secret_text(f.read()).get(ssid.upper())
    except OSError:
        return None


# ---------------------------------------------------------------- thin Windows / network wrappers
def _quote(arg):
    """netsh wants key="value with spaces" (not "key=value with spaces")."""
    if "=" in arg:
        k, v = arg.split("=", 1)
        return f'{k}="{v}"' if re.search(r'[\s&|<>^()]', v) or v == "" else arg
    return f'"{arg}"' if re.search(r"\s", arg) else arg


def _decode(data):
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        for enc in ("oem", "mbcs", "latin-1"):              # netsh writes the console (OEM) code page
            try:
                return data.decode(enc, errors="replace")
            except LookupError:
                continue
    return data.decode("latin-1", errors="replace")


def netsh(args, timeout=15):
    """Run 'netsh <args>' -> (returncode, output). args like ['wlan', 'connect', 'name=X']. Default runner."""
    cmd = "netsh " + " ".join(_quote(a) for a in args)
    try:
        p = subprocess.run(cmd, capture_output=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError) as e:
        return 1, f"netsh failed: {e}"
    return p.returncode, _decode((p.stdout or b"") + (p.stderr or b""))


def local_prefix():
    """'192.168.0' of this laptop's main route, or None (no network / APIPA). Sends nothing."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
    except OSError:
        return None
    finally:
        s.close()
    if ip.startswith(("0.", "127.", "169.254.")):
        return None
    return ".".join(ip.split(".")[:3])


def _sweep(prefix, timeout=2.0, sock=None):
    """swarm.scan's sweep ('command' to prefix.1-254, collect 'ok'), ignoring Windows' WSAECONNRESET."""
    s = sock or socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    found = set()
    try:
        s.bind(("", 0))
        s.settimeout(0.2)
        for i in range(1, 255):
            try:
                s.sendto(b"command", (f"{prefix}.{i}", TELLO_CMD_PORT))
            except OSError:
                pass
        t_end = time.monotonic() + timeout
        while time.monotonic() < t_end:
            try:
                data, (ip, _) = s.recvfrom(1024)
            except OSError:                                    # timeout, or a host's 'port unreachable'
                continue
            if data.strip().lower().startswith(b"ok"):
                found.add(ip)
    finally:
        s.close()
    return _sort_ips(found)


def scan_safe(prefix, timeout=2.0):
    """tello_core.swarm.scan that survives Windows (default discovery scan).

    On Windows a UDP socket's recvfrom raises ConnectionResetError once any swept host answers 'port unreachable'
    - this laptop's own IP is in the sweep, so it nearly always does - and swarm.scan dies. Then sweep again
    ignoring those errors.
    """
    try:
        return scan(prefix, timeout)
    except OSError:
        return _sweep(prefix, timeout)


class UdpTransport:
    """Real UDP socket for TelloLink: sendto + recv(timeout) keeping only packets from `host`."""

    def __init__(self, host=None):
        self.host = host
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("", 0))

    def drain(self):
        self.sock.setblocking(False)
        try:
            while True:
                self.sock.recvfrom(1024)
        except OSError:
            pass
        finally:
            self.sock.setblocking(True)

    def sendto(self, data, addr):
        self.drain()                                           # a late reply must not answer the next command
        self.sock.sendto(data, addr)

    def recv(self, timeout):
        deadline = time.monotonic() + timeout
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                return None
            self.sock.settimeout(left)
            try:
                data, (ip, _) = self.sock.recvfrom(1024)
            except socket.timeout:
                return None
            if self.host is None or ip == self.host:
                return data

    def close(self):
        try:
            self.sock.close()
        except OSError:
            pass


class TelloLink:
    """Tiny command link to a drone on its own Wi-Fi (192.168.10.1:8889). transport is injectable for tests."""

    def __init__(self, host=TELLO_IP, port=TELLO_CMD_PORT, transport=None):
        self.addr = (host, port)
        self._t = transport

    def send(self, cmd, timeout=2.0, retries=1):
        """Reply text, or None after 1 + retries silent tries (network errors count as silence)."""
        for _ in range(retries + 1):
            try:
                if self._t is None:                            # created lazily: the laptop may still be joining
                    self._t = UdpTransport(self.addr[0])
                self._t.sendto(cmd.encode("utf-8"), self.addr)
                reply = self._t.recv(timeout)
            except OSError:
                reply = None
            if reply:
                return reply.decode("utf-8", errors="replace").strip()
        return None

    def close(self):
        if self._t is not None:
            self._t.close()


def is_ok(reply):
    """'ok' / 'OK,drone will reboot in 3s' -> True; None / 'error ...' -> False."""
    return bool(reply) and reply.strip().lower().startswith("ok")


def _add_profile(runner, xml):
    """Write the profile to a temp file, 'netsh wlan add profile' it, delete the file right away (it may hold a key)."""
    fd, path = tempfile.mkstemp(prefix="horus_wlan_", suffix=".xml")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(xml)
        return runner(["wlan", "add", "profile", f"filename={path}", "user=current"])
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


# ---------------------------------------------------------------- the setup steps
def setup_drone(ssid, router_ssid, router_pass, key=None, runner=None, link_factory=None, wait_fn=time.sleep,
                log=print, clock=time.monotonic, interface=None, timeout=None):
    """Join one drone's Wi-Fi, send 'ap <router_ssid> <router_pass>', drop the temp profile.

    -> {ssid, ok, status, message}; status 'ok' (drone confirmed), 'unconfirmed' (no reply - it may have restarted
    already) or 'failed'. The temporary profile is deleted whatever happens. Logs show the password as ****.
    """
    runner = runner or netsh
    link_factory = link_factory or TelloLink
    timeout = CONNECT_TIMEOUT_S if timeout is None else timeout
    say = _masked(log, router_pass, key)
    profile = TEMP_PROFILE_PREFIX + ssid
    res = {"ssid": ssid, "ok": False, "status": "failed", "message": ""}
    link = None
    try:
        rc, out = _add_profile(runner, profile_xml(ssid, key, name=profile))
        if rc != 0:
            res["message"] = f"netsh couldn't add a Wi-Fi profile: {_first_line(out)}"
            return res
        say(f"[{ssid}] joining its Wi-Fi{' (WPA2, stored key)' if key else ''} ...")
        link = link_factory()
        iface_arg = [f"interface={interface}"] if interface else []
        deadline, next_connect, ready, joined = clock() + timeout, clock(), False, False
        while clock() < deadline:
            if not joined and clock() >= next_connect:         # re-connecting a joined link would drop its DHCP
                rc, out = runner(["wlan", "connect", f"name={profile}", f"ssid={ssid}"] + iface_arg)
                if rc != 0:
                    say(f"[{ssid}] netsh connect: {_first_line(out)}")
                next_connect = clock() + RECONNECT_S
            iface = parse_interface(runner(["wlan", "show", "interfaces"])[1])
            joined = _same(iface["ssid"], ssid)
            if joined and is_ok(link.send("command", timeout=1.0, retries=0)):
                ready = True
                break
            wait_fn(POLL_S)
        if not ready:
            res["message"] = (f"no 'ok' from the drone within {timeout:.0f} s (out of range? switched off? "
                              f"password-locked?)")
            return res
        say(f"[{ssid}] connected - sending: ap {router_ssid} {MASK}")
        reply = link.send(f"ap {router_ssid} {router_pass}", timeout=3.0, retries=2)
        if is_ok(reply):
            res.update(ok=True, status="ok", message="accepted - it restarts and joins the router")
        elif reply is None:
            res.update(status="unconfirmed", message="no reply to 'ap' (it may have restarted already) - "
                                                     "will look for it on the router")
        else:
            res["message"] = (f"the drone answered '{reply}' to 'ap' - only a Tello EDU / RoboMaster TT has "
                              f"router mode (the original Tello has none)")
        return res
    except Exception as e:                                     # one bad drone must not stop the others
        res["message"] = f"{type(e).__name__}: {e}"
        return res
    finally:
        if link is not None:
            try:
                link.close()
            except Exception:
                pass
        try:
            runner(["wlan", "delete", "profile", f"name={profile}"])
        except Exception:
            pass
        res["message"] = mask(res["message"], router_pass, key)
        say(f"[{ssid}] {res['status'].upper()}: {res['message']}")


def pick_router_profile(router_ssid, profiles, original_profile=None):
    """Saved Windows profile to get back onto the router: one named like it, else the one we started on."""
    for p in profiles:
        if p == router_ssid:
            return p
    for p in profiles:
        if _same(p, router_ssid):
            return p
    if original_profile and not is_drone_ssid(original_profile) and \
            not original_profile.startswith(TEMP_PROFILE_PREFIX):
        return original_profile
    return None


def reconnect_router(router_ssid, runner=None, start=None, wait_fn=time.sleep, log=print, clock=time.monotonic,
                     local_prefix_fn=None, timeout=None):
    """Put the laptop back on the router and wait for an IP -> its /24 prefix ('192.168.0'), or None."""
    runner = runner or netsh
    local_prefix_fn = local_prefix_fn or local_prefix
    timeout = ROUTER_TIMEOUT_S if timeout is None else timeout
    start = start or {}
    name = pick_router_profile(router_ssid, parse_profiles(runner(["wlan", "show", "profiles"])[1]),
                               start.get("profile"))
    if name is None:
        log(f"no saved Wi-Fi profile for {router_ssid} on this laptop - join it from the taskbar now "
            f"(waiting {timeout:.0f} s)")
    else:
        log(f"reconnecting this laptop to {router_ssid} (profile '{name}') ...")
        if not _same(name, router_ssid) and not _same(start.get("ssid"), router_ssid):
            log(f"  (that is the network the laptop started on, '{start.get('ssid')}' - if it isn't the router, "
                f"discovery finds nothing: join {router_ssid} and run --discover-only)")
    iface_arg = [f"interface={start['name']}"] if start.get("name") else []
    deadline, next_connect, joined = clock() + timeout, clock(), False
    while clock() < deadline:
        if name and not joined and clock() >= next_connect:     # joined, waiting for DHCP: don't drop it
            runner(["wlan", "connect", f"name={name}"] + iface_arg)
            next_connect = clock() + RECONNECT_S
        iface = parse_interface(runner(["wlan", "show", "interfaces"])[1])
        joined = iface["connected"] and (_same(iface["ssid"], router_ssid) or (name and _same(iface["profile"], name)))
        if joined:
            prefix = local_prefix_fn()
            if prefix:
                log(f"on {iface['ssid']}, subnet {prefix}.x")
                return prefix
        wait_fn(1.0)
    log(f"couldn't get back onto {router_ssid} within {timeout:.0f} s")
    return None


def discover(prefix, expected=None, timeout=None, scan_fn=None, wait_fn=time.sleep, log=print,
             clock=time.monotonic, known=()):
    """Scan prefix.1-254 until `expected` drones answer (or timeout); no expected count = two quick scans."""
    scan_fn = scan_fn or scan_safe
    timeout = DISCOVER_TIMEOUT_S if timeout is None else timeout
    found = set(known)
    if not prefix:
        log("no subnet to scan - give --prefix 192.168.0")
        return _sort_ips(found)
    log(f"scanning {prefix}.1-254 for " + (f"{expected} drone(s), up to {timeout:.0f} s (they take ~20-40 s to "
                                            f"restart) ..." if expected else "Tellos ..."))
    deadline, passes, last = clock() + timeout, 0, -1
    while True:
        found.update(scan_fn(prefix))
        passes += 1
        if len(found) != last:
            last = len(found)
            log(f"  found {len(found)}" + (f"/{expected}" if expected else "") +
                (f": {', '.join(_sort_ips(found))}" if found else ""))
        if (expected and len(found) >= expected) or (not expected and passes >= 2) or clock() >= deadline:
            break
        wait_fn(DISCOVER_POLL_S)
    return _sort_ips(found)


def setup_all(router_ssid, router_pass, max_drones=None, prefix=None, runner=None, link_factory=None,
              wait_fn=time.sleep, log=print, clock=time.monotonic, scan_fn=None, key_lookup=None,
              local_prefix_fn=None, networks=None, connect_timeout=None, router_timeout=None,
              discover_timeout=None):
    """Every drone network in range -> onto the router, then find them all.

    -> {drones: [setup_drone results], ips: [...], expected, prefix, baseline, router_connected}.
    baseline = drones already on the router before we started (they count towards `expected`).
    networks: pre-parsed parse_networks() list (skips the netsh scan). Raises ValueError on a bad router name.
    """
    errors, _ = router_problems(router_ssid, router_pass)
    if errors:
        raise ValueError("; ".join(errors))
    runner = runner or netsh
    scan_fn = scan_fn or scan_safe
    key_lookup = key_lookup or stored_key
    local_prefix_fn = local_prefix_fn or local_prefix
    say = _masked(log, router_pass)
    start = parse_interface(runner(["wlan", "show", "interfaces"])[1])
    if networks is None:
        networks = parse_networks(runner(["wlan", "show", "networks", "mode=bssid"])[1])
    auth = {n["ssid"]: n.get("auth") for n in networks}
    ssids = drone_ssids(networks)[:max_drones] if max_drones else drone_ssids(networks)
    out = {"drones": [], "ips": [], "expected": 0, "prefix": prefix, "baseline": [], "router_connected": False}
    if start["connected"] and _same(start["ssid"], router_ssid):   # already-converted drones answer right now
        pfx = prefix or local_prefix_fn()
        if pfx:
            out["baseline"] = _sort_ips(scan_fn(pfx))
            if out["baseline"]:
                say(f"already on the router: {', '.join(out['baseline'])}")
    say(f"{len(ssids)} drone network(s) to set up" + (f": {', '.join(ssids)}" if ssids else ""))
    tried = False
    try:
        for i, s in enumerate(ssids, 1):
            say(f"--- drone {i}/{len(ssids)}: {s}")
            key = None
            if is_secured(auth.get(s)):
                key = key_lookup(s)
                if not key:
                    r = {"ssid": s, "ok": False, "status": "skipped",
                         "message": "its Wi-Fi is password-locked and wifi_secure.py has no key stored for it - "
                                    "hold its power button ~5 s (Wi-Fi back to open) and run again"}
                    say(f"[{s}] SKIPPED: {r['message']}")
                    out["drones"].append(r)
                    continue
            tried = True
            out["drones"].append(setup_drone(s, router_ssid, router_pass, key, runner, link_factory, wait_fn, say,
                                             clock, interface=start.get("name"), timeout=connect_timeout))
    finally:
        if tried:                                              # always leave the laptop on the router
            got = reconnect_router(router_ssid, runner, start, wait_fn, say, clock, local_prefix_fn, router_timeout)
            out["router_connected"] = bool(got)
            out["prefix"] = prefix or got
        else:
            out["router_connected"] = start["connected"] and _same(start["ssid"], router_ssid)
            out["prefix"] = prefix or (local_prefix_fn() if out["router_connected"] else None)
    new = sum(d["status"] in ("ok", "unconfirmed") for d in out["drones"])
    out["expected"] = len(out["baseline"]) + new
    if new or out["baseline"]:
        out["ips"] = discover(out["prefix"], out["expected"], discover_timeout, scan_fn, wait_fn, say, clock,
                              known=out["baseline"])
    return out
