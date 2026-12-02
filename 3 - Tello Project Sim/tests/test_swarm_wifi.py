"""Tests for the Tello Wi-Fi helpers (tello_core/swarm_wifi.py: netsh parsing, joining, finding a Tello on a network).

No radio, no netsh, no UDP: netsh is a fake runner, the drone is a fake link, time is a fake clock.
Run: .venv\\Scripts\\python -m pytest tests/test_swarm_wifi.py -q
"""

import os
import re
import socket
import sys
import time
import types
import xml.etree.ElementTree as ET

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from tello_core import swarm_wifi as sw

PASSWORD = "S3cretRouterPw"
NS = {"w": "http://www.microsoft.com/networking/WLAN/profile/v1"}

# ---------------------------------------------------------------- realistic netsh output
NETWORKS_EN = """
Interface name : Wi-Fi
There are 6 networks currently visible.

SSID 1 : HomeNet
    Network type            : Infrastructure
    Authentication          : WPA2-Personal
    Encryption              : CCMP
    BSSID 1                 : 3c:a6:2f:11:22:33
         Signal             : 72%
         Radio type         : 802.11ax
         Band               : 2.4 GHz
         Channel            : 6
         Basic rates (Mbps) : 1 2 5.5 11
         Other rates (Mbps) : 6 9 12 18 24 36 48 54
    BSSID 2                 : 3c:a6:2f:11:22:34
         Signal             : 91%
         Radio type         : 802.11ax
         Band               : 5 GHz
         Channel            : 44
         Basic rates (Mbps) : 6 12 24
         Other rates (Mbps) : 9 18 36 48 54

SSID 2 : TELLO-5A1B2C
    Network type            : Infrastructure
    Authentication          : Open
    Encryption              : None
    BSSID 1                 : 60:60:1f:aa:bb:cc
         Signal             : 64%
         Radio type         : 802.11n
         Band               : 2.4 GHz
         Channel            : 1

SSID 3 : Coffee Shop Guest WiFi
    Network type            : Infrastructure
    Authentication          : Open
    Encryption              : None
    BSSID 1                 : 10:20:30:40:50:60
         Signal             : 30 %
         Channel            : 11

SSID 4 :
    Network type            : Infrastructure
    Authentication          : WPA2-Personal
    Encryption              : CCMP
    BSSID 1                 : 10:20:30:40:50:61
         Signal             : 40%
         Channel            : 1

SSID 5 : tello-RACER1
    Network type            : Infrastructure
    Authentication          : WPA2-Personal
    Encryption              : CCMP
    BSSID 1                 : 60:60:1f:dd:ee:ff
         Signal             : 99%
         Radio type         : 802.11n
         Band               : 2.4 GHz
         Channel            : 1

SSID 6 : RMTT-11AA22
    Network type            : Infrastructure
    Authentication          : Open
    Encryption              : None
    BSSID 1                 : 34:d2:62:00:11:22
         Signal             : 80%
         Band               : 2.4 GHz
         Channel            : 11
"""

NETWORKS_DE = """
Schnittstellenname : WLAN
Momentan sind 2 Netzwerke sichtbar.

SSID 1 : FRITZ!Box 7590 XY
    Netzwerktyp             : Infrastruktur
    Authentifizierung       : WPA2-Personal
    Verschlüsselung         : CCMP
    BSSID 1                 : 3c:a6:2f:11:22:33
         Signal             : 58%
         Funktyp            : 802.11ax
         Band               : 5 GHz
         Kanal              : 36

SSID 2 : TELLO-ABCDEF
    Netzwerktyp             : Infrastruktur
    Authentifizierung       : Offen
    Verschlüsselung         : Keine
    BSSID 1                 : 60:60:1f:01:02:03
         Signal             : 77%
         Funktyp            : 802.11n
         Band               : 2,4 GHz
         Kanal              : 6
"""

# a small swarm for the end-to-end tests: two open drones, one locked drone, the router
NETWORKS_SWARM = """
Interface name : Wi-Fi
There are 4 networks currently visible.

SSID 1 : HomeNet
    Network type            : Infrastructure
    Authentication          : WPA2-Personal
    Encryption              : CCMP
    BSSID 1                 : 3c:a6:2f:11:22:33
         Signal             : 80%
         Band               : 2.4 GHz
         Channel            : 6

SSID 2 : TELLO-AAAAAA
    Network type            : Infrastructure
    Authentication          : Open
    Encryption              : None
    BSSID 1                 : 60:60:1f:00:00:01
         Signal             : 70%
         Band               : 2.4 GHz
         Channel            : 1

SSID 3 : TELLO-BBBBBB
    Network type            : Infrastructure
    Authentication          : Open
    Encryption              : None
    BSSID 1                 : 60:60:1f:00:00:02
         Signal             : 95%
         Band               : 2.4 GHz
         Channel            : 1

SSID 4 : RMTT-CCCCCC
    Network type            : Infrastructure
    Authentication          : WPA2-Personal
    Encryption              : CCMP
    BSSID 1                 : 34:d2:62:00:00:03
         Signal             : 60%
         Band               : 2.4 GHz
         Channel            : 11
"""

PROFILES = """
Profiles on interface Wi-Fi:

Group policy profiles (read only)
---------------------------------
    <None>

User profiles
-------------
    All User Profile     : HomeNet
    All User Profile     : Campus Secure
    Current User Profile : TELLO-OLD123
"""


def iface_text(ssid=None, profile=None, name="Wi-Fi"):
    head = ("\nThere is 1 interface on the system:\n\n"
            f"    Name                   : {name}\n"
            "    Description            : Intel(R) Wi-Fi 6 AX201 160MHz\n"
            "    GUID                   : 4b0c1a2e-1111-2222-3333-444455556666\n"
            "    Physical address       : a4:b1:c1:00:11:22\n"
            "    Interface type         : Primary\n")
    if ssid is None:
        return head + ("    State                  : disconnected\n"
                       "    Radio status           : Hardware On\n"
                       "                             Software On\n\n"
                       "    Hosted network status  : Not available\n")
    return head + ("    State                  : connected\n"
                   f"    SSID                   : {ssid}\n"
                   "    AP BSSID               : 60:60:1f:aa:bb:cc\n"
                   "    Band                   : 2.4 GHz\n"
                   "    Channel                : 1\n"
                   "    Network type           : Infrastructure\n"
                   "    Radio type             : 802.11n\n"
                   "    Authentication         : Open\n"
                   "    Cipher                 : None\n"
                   "    Connection mode        : Profile\n"
                   "    Receive rate (Mbps)    : 72.2\n"
                   "    Transmit rate (Mbps)   : 72.2\n"
                   "    Signal                 : 99%\n"
                   f"    Profile                : {profile or ssid}\n"
                   "    QoS MAP                : Inactive\n\n"
                   "    Hosted network status  : Not available\n")


# ---------------------------------------------------------------- fakes
class FakeNetsh:
    """Stands in for netsh: remembers every call, the profiles added and which network the laptop is on."""

    def __init__(self, networks=NETWORKS_SWARM, profiles=PROFILES, ssid="HomeNet", profile="HomeNet", join=True,
                 profile_ssids=None, fail_on=None):
        self.networks, self.profiles = networks, profiles
        self.ssid, self.profile = ssid, profile
        self.join = join                         # False: drone networks never associate
        self.profile_ssids = profile_ssids or {}
        self.fail_on = fail_on                   # (verb, exception) -> raise when that verb runs
        self.calls, self.added, self.xml, self.files = [], {}, [], []

    def __call__(self, args):
        args = list(args)
        self.calls.append(args)
        kv = dict(a.split("=", 1) for a in args if "=" in a)
        verb = args[1]
        if self.fail_on and self.fail_on[0] == verb:
            raise self.fail_on[1]
        if args[:3] == ["wlan", "add", "profile"]:
            path = kv["filename"]
            self.files.append(path)
            with open(path, encoding="utf-8") as f:
                xml = f.read()
            self.xml.append(xml)
            name = re.search(r"<name>(.*?)</name>", xml).group(1)
            self.added[name] = xml
            return 0, f"Profile {name} is added on interface Wi-Fi."
        if verb == "connect":
            name = kv["name"]
            ssid = kv.get("ssid") or self.profile_ssids.get(name, name)
            if name.startswith(sw.TEMP_PROFILE_PREFIX):
                if name not in self.added:
                    return 1, f'There is no profile "{name}" assigned to the specified interface.'
                if not self.join:
                    return 0, "Connection request was completed successfully."
            self.ssid, self.profile = ssid, name
            return 0, "Connection request was completed successfully."
        if args[:3] == ["wlan", "show", "interfaces"]:
            return 0, iface_text(self.ssid, self.profile)
        if args[:3] == ["wlan", "show", "networks"]:
            return 0, self.networks
        if args[:3] == ["wlan", "show", "profiles"]:
            return 0, self.profiles
        if args[:3] == ["wlan", "delete", "profile"]:
            self.added.pop(kv["name"], None)
            return 0, f'Profile "{kv["name"]}" is deleted from interface "Wi-Fi".'
        return 1, "The following command was not found"

    def summary(self):
        """['add profile', 'connect X', 'show interfaces', 'delete X', ...] with repeated shows collapsed."""
        out = []
        for c in self.calls:
            kv = dict(a.split("=", 1) for a in c if "=" in a)
            s = {"add": "add profile", "connect": f"connect {kv.get('name')}", "delete": f"delete {kv.get('name')}",
                 "show": f"show {c[2]}"}[c[1]]
            if not out or out[-1] != s:
                out.append(s)
        return out


class FakeLink:
    def __init__(self, replies=None):
        self.replies = {"command": "ok", "ap": "OK,drone will reboot in 3s"}
        self.replies.update(replies or {})
        self.sent, self.closed = [], False

    def send(self, cmd, timeout=2.0, retries=1):
        self.sent.append(cmd)
        return self.replies.get(cmd.split()[0])

    def close(self):
        self.closed = True


class LinkFactory:
    def __init__(self, **replies):
        self.replies, self.links = replies, []

    def __call__(self):
        self.links.append(FakeLink(self.replies))
        return self.links[-1]


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


class Scans:
    """scan_fn fake: returns the given results in turn, then repeats the last one."""

    def __init__(self, *results):
        self.results, self.prefixes = list(results), []

    def __call__(self, prefix):
        self.prefixes.append(prefix)
        return list(self.results.pop(0) if len(self.results) > 1 else self.results[0])


# ---------------------------------------------------------------- parsers
def test_parse_networks_english_multi_bssid_spaces_hidden():
    nets = sw.parse_networks(NETWORKS_EN)
    by = {n["ssid"]: n for n in nets}
    assert [n["ssid"] for n in nets] == ["HomeNet", "TELLO-5A1B2C", "Coffee Shop Guest WiFi", "tello-RACER1",
                                         "RMTT-11AA22"]                  # hidden SSID 4 dropped
    assert by["HomeNet"]["signal"] == 91                                # strongest of its two BSSIDs
    assert by["HomeNet"]["bands"] == ["2.4", "5"] and by["HomeNet"]["channels"] == [6, 44]
    assert by["HomeNet"]["auth"] == "WPA2-Personal"
    assert by["TELLO-5A1B2C"] == {"ssid": "TELLO-5A1B2C", "auth": "Open", "signal": 64, "bands": ["2.4"],
                                  "channels": [1]}
    assert by["Coffee Shop Guest WiFi"]["signal"] == 30                 # "30 %" spacing
    assert by["Coffee Shop Guest WiFi"]["bands"] == ["2.4"]             # no Band line -> from channel 11


def test_parse_networks_localized_and_line_endings():
    nets = sw.parse_networks(NETWORKS_DE.replace("\n", "\r\n"))
    by = {n["ssid"]: n for n in nets}
    assert set(by) == {"FRITZ!Box 7590 XY", "TELLO-ABCDEF"}
    assert by["TELLO-ABCDEF"]["auth"] == "Offen" and not sw.is_secured("Offen")
    assert by["TELLO-ABCDEF"]["bands"] == ["2.4"] and by["TELLO-ABCDEF"]["channels"] == [6]   # "2,4 GHz", Kanal
    assert by["FRITZ!Box 7590 XY"]["bands"] == ["5"] and by["FRITZ!Box 7590 XY"]["signal"] == 58
    assert sw.is_secured(by["FRITZ!Box 7590 XY"]["auth"])
    assert sw.parse_networks("") == [] and sw.parse_networks(None) == []


def test_drone_ssids_filter_and_strongest_first():
    nets = sw.parse_networks(NETWORKS_EN)
    assert sw.drone_ssids(nets) == ["tello-RACER1", "RMTT-11AA22", "TELLO-5A1B2C"]
    extra = nets + [{"ssid": "TELLO-5A1B2C", "signal": 100}, {"ssid": "MyTELLO-fake", "signal": 100},
                    {"ssid": "TELLO-NOSIG", "signal": None}, {"ssid": "rmtt-lower", "signal": 10}]
    assert sw.drone_ssids(extra) == ["TELLO-5A1B2C", "tello-RACER1", "RMTT-11AA22", "rmtt-lower", "TELLO-NOSIG"]
    assert sw.drone_ssids([]) == []


def test_parse_interface_connected_disconnected_and_two_adapters():
    up = sw.parse_interface(iface_text("TELLO-5A1B2C", "HORUS-setup-TELLO-5A1B2C"))
    assert up == {"state": "connected", "ssid": "TELLO-5A1B2C", "profile": "HORUS-setup-TELLO-5A1B2C",
                  "name": "Wi-Fi", "connected": True}
    down = sw.parse_interface(iface_text(None))
    assert down["ssid"] is None and down["state"] == "disconnected" and down["name"] == "Wi-Fi"
    assert down["connected"] is False
    two = iface_text(None, name="Wi-Fi 2").replace("There is 1 interface", "There are 2 interfaces") + \
        iface_text("HomeNet", name="Wi-Fi").split("system:\n", 1)[1]
    got = sw.parse_interface(two)
    assert got["ssid"] == "HomeNet" and got["name"] == "Wi-Fi"
    assert sw.parse_interface("")["ssid"] is None


def test_parse_profiles_and_pick_router_profile():
    names = sw.parse_profiles(PROFILES)
    assert names == ["HomeNet", "Campus Secure", "TELLO-OLD123"]
    assert sw.pick_router_profile("HomeNet", names) == "HomeNet"
    assert sw.pick_router_profile("homenet", names) == "HomeNet"
    assert sw.pick_router_profile("Other", names, "My Office") == "My Office"
    assert sw.pick_router_profile("Other", names, "TELLO-OLD123") is None          # never back onto a drone
    assert sw.pick_router_profile("Other", names, sw.TEMP_PROFILE_PREFIX + "TELLO-X") is None


# ---------------------------------------------------------------- profile XML
def _xml(ssid, key=None, name=None):
    root = ET.fromstring(sw.profile_xml(ssid, key, name))
    return root, (lambda path: root.find(path, NS))


def test_profile_xml_open():
    root, f = _xml("TELLO-5A1B2C")
    assert f("w:name").text == "TELLO-5A1B2C"
    assert f("w:SSIDConfig/w:SSID/w:hex").text == "TELLO-5A1B2C".encode().hex().upper()
    assert f("w:SSIDConfig/w:SSID/w:name").text == "TELLO-5A1B2C"
    assert f("w:MSM/w:security/w:authEncryption/w:authentication").text == "open"
    assert f("w:MSM/w:security/w:authEncryption/w:encryption").text == "none"
    assert f("w:MSM/w:security/w:sharedKey") is None
    assert f("w:connectionMode").text == "manual"


def test_profile_xml_wpa2_and_profile_name():
    root, f = _xml("TELLO-RACER1", key="abcDEF123456", name="HORUS-setup-TELLO-RACER1")
    assert f("w:name").text == "HORUS-setup-TELLO-RACER1"
    assert f("w:SSIDConfig/w:SSID/w:name").text == "TELLO-RACER1"
    assert f("w:MSM/w:security/w:authEncryption/w:authentication").text == "WPA2PSK"
    assert f("w:MSM/w:security/w:authEncryption/w:encryption").text == "AES"
    assert f("w:MSM/w:security/w:sharedKey/w:keyType").text == "passPhrase"
    assert f("w:MSM/w:security/w:sharedKey/w:keyMaterial").text == "abcDEF123456"


def test_profile_xml_escapes_ssid_and_key():
    ssid, key = 'Tom & Jerry\'s <"Net">', "p&ss<word>"
    text = sw.profile_xml(ssid, key)
    assert "Tom & Jerry" not in text                                    # raw '&' would break the XML
    root, f = _xml(ssid, key)
    assert f("w:SSIDConfig/w:SSID/w:name").text == ssid
    assert f("w:SSIDConfig/w:SSID/w:hex").text == ssid.encode("utf-8").hex().upper()
    assert f("w:MSM/w:security/w:sharedKey/w:keyMaterial").text == key


# ---------------------------------------------------------------- small helpers
def test_tello_link_with_fake_transport():
    class T:
        def __init__(self, replies):
            self.replies, self.sent, self.closed = list(replies), [], False

        def sendto(self, data, addr):
            self.sent.append((data, addr))

        def recv(self, timeout):
            r = self.replies.pop(0)
            if isinstance(r, Exception):
                raise r
            return r

        def close(self):
            self.closed = True

    t = T([None, ConnectionResetError("WinError 10054"), b"ok\r\n"])
    link = sw.TelloLink(transport=t)
    assert link.send("command", timeout=0.1, retries=2) == "ok"
    assert t.sent == [(b"command", ("192.168.10.1", 8889))] * 3
    t2 = T([None, None])
    assert sw.TelloLink(transport=t2).send("command", timeout=0.1, retries=1) is None
    link.close()
    assert t.closed
    assert sw.is_ok("ok") and sw.is_ok(" OK,drone will reboot in 3s ") and not sw.is_ok("error") \
        and not sw.is_ok(None) and not sw.is_ok("")


def test_mask_router_problems_and_bands():
    assert sw.mask(f"ap HomeNet {PASSWORD}", PASSWORD) == "ap HomeNet ****"
    assert sw.mask("nothing", None, "") == "nothing"
    assert sw.router_problems("HomeNet", PASSWORD) == ([], [])
    assert sw.router_problems("Home Net", PASSWORD)[0]                  # spaces break 'ap <ssid> <pw>'
    assert sw.router_problems("HomeNet", "pass word")[0]
    assert sw.router_problems("TELLO-5A1B2C", PASSWORD)[0]              # that's a drone, not the router
    assert sw.router_problems("", PASSWORD)[0]
    assert sw.router_problems("HomeNet", "short")[1]                    # warning only
    nets = sw.parse_networks(NETWORKS_EN)
    assert sw.router_bands(nets, "homenet") == {"2.4", "5"}
    assert sw.router_bands(nets, "Nope") == set()
    assert sw._quote("name=My Net") == 'name="My Net"' and sw._quote("user=current") == "user=current"


def test_stored_key_from_wifi_secure_file(tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("2026-10-01 10:00  drone 0TQZK1  network TELLO-RACER1  password oldOldOld123\n"
                      "2026-10-02 11:00  drone 0TQZK1  network TELLO-RACER1  password newNewNew456\n"
                      "2026-10-02 11:05  drone 0TQZK2  network TELLO-RACER2  password other789\n", encoding="utf-8")
    assert sw.stored_key("TELLO-RACER1", path=str(secret)) == "newNewNew456"   # newest line wins
    assert sw.stored_key("tello-racer2", path=str(secret)) == "other789"
    assert sw.stored_key("TELLO-NOPE", path=str(secret)) is None
    assert sw.stored_key("TELLO-RACER1", path=str(tmp_path / "missing.txt")) is None


def test_stored_key_prefers_a_wifi_secure_reader(monkeypatch):
    fake = types.ModuleType("wifi_secure")
    fake.stored_key = lambda ssid: "fromReader999" if ssid == "TELLO-X" else None
    monkeypatch.setitem(sys.modules, "wifi_secure", fake)
    assert sw.stored_key("TELLO-X") == "fromReader999"
    assert sw.stored_key("TELLO-Y") is None


# ---------------------------------------------------------------- setup_drone
def test_setup_drone_order_cleanup_and_masked_logs():
    net, links, clock, logs = FakeNetsh(), LinkFactory(), Clock(), []
    res = sw.setup_drone("TELLO-5A1B2C", "HomeNet", PASSWORD, None, net, links, clock.sleep, logs.append, clock,
                         interface="Wi-Fi")
    prof = sw.TEMP_PROFILE_PREFIX + "TELLO-5A1B2C"
    assert res["status"] == "ok" and res["ok"]
    assert net.summary() == ["add profile", f"connect {prof}", "show interfaces", f"delete {prof}"]
    assert ["wlan", "connect", f"name={prof}", "ssid=TELLO-5A1B2C", "interface=Wi-Fi"] in net.calls
    assert "user=current" in net.calls[0]
    assert net.added == {}                                              # temp profile gone again
    assert net.files and not any(os.path.exists(p) for p in net.files)  # temp XML file deleted
    link = links.links[0]
    assert link.sent == ["command", f"ap HomeNet {PASSWORD}"] and link.closed   # the drone gets the real one
    text = "\n".join(logs)
    assert PASSWORD not in text and "ap HomeNet ****" in text and PASSWORD not in res["message"]


def test_setup_drone_timeout_still_deletes_profile():
    net, links, clock, logs = FakeNetsh(join=False), LinkFactory(), Clock(), []
    t0 = clock()
    res = sw.setup_drone("TELLO-5A1B2C", "HomeNet", PASSWORD, None, net, links, clock.sleep, logs.append, clock,
                         timeout=20)
    assert res["status"] == "failed" and not res["ok"]
    assert 20 <= clock() - t0 < 22                                      # gave up after ~20 s
    assert net.summary()[-1] == f"delete {sw.TEMP_PROFILE_PREFIX}TELLO-5A1B2C"
    assert sum(c[1] == "connect" for c in net.calls) >= 2               # connect re-issued while waiting
    assert net.added == {} and not any(os.path.exists(p) for p in net.files)
    assert not any(s.startswith("ap") for s in links.links[0].sent)     # never sent 'ap' to nobody
    assert PASSWORD not in "\n".join(logs)


def test_setup_drone_exception_deletes_profile_and_masks():
    net = FakeNetsh(fail_on=("connect", RuntimeError(f"netsh exploded near {PASSWORD}")))
    logs, clock = [], Clock()
    res = sw.setup_drone("TELLO-5A1B2C", "HomeNet", PASSWORD, None, net, LinkFactory(), clock.sleep, logs.append,
                         clock)
    assert res["status"] == "failed" and "RuntimeError" in res["message"]
    assert PASSWORD not in res["message"] and PASSWORD not in "\n".join(logs)
    assert net.summary()[-1].startswith("delete ") and net.added == {}
    assert not any(os.path.exists(p) for p in net.files)


def test_setup_drone_add_profile_failure_still_cleans_up():
    net, logs, clock = FakeNetsh(), [], Clock()
    real = net.__call__
    net_calls = []

    def runner(args):
        net_calls.append(list(args))
        if args[1] == "add":
            return 1, "The profile is not valid."
        return real(args)

    res = sw.setup_drone("TELLO-5A1B2C", "HomeNet", PASSWORD, None, runner, LinkFactory(), clock.sleep,
                         logs.append, clock)
    assert res["status"] == "failed" and "profile" in res["message"]
    assert net_calls[-1][:3] == ["wlan", "delete", "profile"]
    assert not any(c[1] == "connect" for c in net_calls)


@pytest.mark.parametrize("reply,status", [("error", "failed"), (None, "unconfirmed"), ("ok", "ok")])
def test_setup_drone_ap_replies(reply, status):
    net, clock, logs = FakeNetsh(), Clock(), []
    res = sw.setup_drone("TELLO-5A1B2C", "HomeNet", PASSWORD, None, net, LinkFactory(ap=reply), clock.sleep,
                         logs.append, clock)
    assert res["status"] == status
    if reply == "error":
        assert "EDU" in res["message"]                                  # the original Tello has no 'ap'
    assert net.added == {}


def test_setup_drone_locked_drone_uses_key_without_logging_it():
    key = "K3yMaterial123456789"
    net, clock, logs = FakeNetsh(), Clock(), []
    res = sw.setup_drone("TELLO-RACER1", "HomeNet", PASSWORD, key, net, LinkFactory(), clock.sleep, logs.append,
                         clock)
    assert res["status"] == "ok"
    assert f"<keyMaterial>{key}</keyMaterial>" in net.xml[0] and "WPA2PSK" in net.xml[0]
    assert not any(os.path.exists(p) for p in net.files)                # the key never stays on disk
    text = "\n".join(logs)
    assert key not in text and PASSWORD not in text


# ---------------------------------------------------------------- setup_all
def _setup_all(net, scans, **kw):
    clock, logs, links = Clock(), [], LinkFactory()
    kw.setdefault("key_lookup", lambda ssid: None)
    res = sw.setup_all("HomeNet", PASSWORD, runner=net, link_factory=links, wait_fn=clock.sleep, log=logs.append,
                       clock=clock, scan_fn=scans, local_prefix_fn=lambda: "192.168.0", **kw)
    return res, logs, links, clock


def test_setup_all_full_flow():
    net = FakeNetsh()
    scans = Scans([], ["192.168.0.15"], ["192.168.0.15", "192.168.0.12"])
    res, logs, links, _ = _setup_all(net, scans)
    a, b = sw.TEMP_PROFILE_PREFIX + "TELLO-AAAAAA", sw.TEMP_PROFILE_PREFIX + "TELLO-BBBBBB"
    s = net.summary()
    assert [x for x in s if x.startswith("connect")] == [f"connect {b}", f"connect {a}", "connect HomeNet"]
    assert s.index(f"delete {b}") < s.index(f"connect {a}")             # one drone at a time, cleaned up
    assert s.index(f"delete {a}") < s.index("connect HomeNet")
    assert ["wlan", "connect", "name=HomeNet", "interface=Wi-Fi"] in net.calls
    assert net.added == {}
    assert [d["ssid"] for d in res["drones"]] == ["TELLO-BBBBBB", "TELLO-AAAAAA", "RMTT-CCCCCC"]
    assert [d["status"] for d in res["drones"]] == ["ok", "ok", "skipped"]
    assert "password-locked" in res["drones"][2]["message"]
    assert res["ips"] == ["192.168.0.12", "192.168.0.15"] and res["expected"] == 2
    assert res["router_connected"] and res["prefix"] == "192.168.0" and res["baseline"] == []
    assert scans.prefixes == ["192.168.0"] * 3                         # baseline + 2 discovery scans
    text = "\n".join(logs)
    assert PASSWORD not in text and "****" in text
    assert all(l.sent[-1] == f"ap HomeNet {PASSWORD}" for l in links.links)


def test_setup_all_max_and_stored_key():
    net = FakeNetsh()
    keys = {"RMTT-CCCCCC": "LockedKey987654"}
    res, logs, _, _ = _setup_all(net, Scans([], ["192.168.0.20"]), key_lookup=keys.get, max_drones=1)
    assert [d["ssid"] for d in res["drones"]] == ["TELLO-BBBBBB"]       # only the strongest
    net2 = FakeNetsh()
    res2, logs2, _, _ = _setup_all(net2, Scans([], ["192.168.0.20", "192.168.0.21", "192.168.0.22"]),
                                   key_lookup=keys.get)
    assert [d["status"] for d in res2["drones"]] == ["ok", "ok", "ok"]
    assert any("<keyMaterial>LockedKey987654</keyMaterial>" in x for x in net2.xml)
    assert "LockedKey987654" not in "\n".join(logs2)
    assert res2["ips"] == ["192.168.0.20", "192.168.0.21", "192.168.0.22"]


def test_setup_all_counts_drones_already_on_the_router():
    net = FakeNetsh()
    scans = Scans(["192.168.0.5"], ["192.168.0.5", "192.168.0.15"], ["192.168.0.5", "192.168.0.15",
                                                                     "192.168.0.12"])
    res, logs, _, _ = _setup_all(net, scans)
    assert res["baseline"] == ["192.168.0.5"] and res["expected"] == 3
    assert res["ips"] == ["192.168.0.5", "192.168.0.12", "192.168.0.15"]


def test_setup_all_back_on_router_even_when_every_drone_fails():
    net = FakeNetsh(join=False)
    scans = Scans([])
    res, logs, _, _ = _setup_all(net, scans, connect_timeout=5)
    assert all(d["status"] in ("failed", "skipped") for d in res["drones"])
    assert "connect HomeNet" in net.summary() and res["router_connected"]
    assert net.added == {} and res["ips"] == [] and res["expected"] == 0
    assert scans.prefixes == ["192.168.0"]                              # only the baseline scan


def test_setup_all_falls_back_to_the_original_profile():
    profiles = PROFILES.replace("All User Profile     : HomeNet", "All User Profile     : HomeNet-profile")
    net = FakeNetsh(profiles=profiles, profile="HomeNet-profile", profile_ssids={"HomeNet-profile": "HomeNet"})
    res, _, _, _ = _setup_all(net, Scans([], ["192.168.0.1", "192.168.0.2"]))
    assert "connect HomeNet-profile" in net.summary() and res["router_connected"]


def test_setup_all_drone_left_mid_way_still_reconnects():
    net, clock = FakeNetsh(), Clock()

    def boom():
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        sw.setup_all("HomeNet", PASSWORD, runner=net, link_factory=boom, wait_fn=clock.sleep, log=lambda m: None,
                     clock=clock, scan_fn=Scans([]), key_lookup=lambda s: None, local_prefix_fn=lambda: "192.168.0")
    assert net.summary()[-2:] == ["connect HomeNet", "show interfaces"]  # Ctrl+C: laptop back on the router
    assert net.added == {}


def test_setup_all_rejects_bad_router_names():
    for ssid in ("Home Net", "TELLO-5A1B2C", ""):
        with pytest.raises(ValueError):
            sw.setup_all(ssid, PASSWORD, runner=FakeNetsh())


def test_setup_drone_does_not_reconnect_once_joined():
    """On the drone's Wi-Fi but no 'ok' yet (DHCP / SDK slow): re-issuing connect would drop the link."""
    class SlowLink(FakeLink):
        def send(self, cmd, timeout=2.0, retries=1):
            self.sent.append(cmd)
            if cmd == "command":
                return "ok" if len(self.sent) > 30 else None          # ~15 s of silence (> RECONNECT_S)
            return "ok"

    net, clock, logs = FakeNetsh(), Clock(), []
    res = sw.setup_drone("TELLO-5A1B2C", "HomeNet", PASSWORD, None, net, SlowLink, clock.sleep, logs.append, clock,
                         timeout=20)
    assert res["status"] == "ok"
    assert sum(c[1] == "connect" for c in net.calls) == 1


def test_reconnect_router_waits_for_dhcp_without_reconnecting():
    net, clock, calls = FakeNetsh(ssid=None, profile=None), Clock(), []

    def prefix():
        calls.append(1)
        return "192.168.0" if len(calls) > 12 else None              # ~12 s without an IP (> RECONNECT_S)

    got = sw.reconnect_router("HomeNet", net, {"name": "Wi-Fi"}, clock.sleep, lambda m: None, clock, prefix,
                              timeout=30)
    assert got == "192.168.0"
    assert sum(c[1] == "connect" for c in net.calls) == 1


class FakeSock:
    """UDP socket fake for the discovery sweep."""

    def __init__(self, replies):
        self.replies, self.sent, self.closed = list(replies), [], False

    def bind(self, addr):
        pass

    def settimeout(self, t):
        pass

    def sendto(self, data, addr):
        self.sent.append((data, addr))

    def recvfrom(self, n):
        if self.replies:
            r = self.replies.pop(0)
            if isinstance(r, Exception):
                raise r
            return r
        time.sleep(0.01)
        raise socket.timeout()

    def close(self):
        self.closed = True


def test_sweep_survives_windows_connreset():
    sock = FakeSock([ConnectionResetError(10054, "port unreachable"), (b"ok", ("192.168.0.15", 8889)),
                     (b"error", ("192.168.0.9", 8889)), ConnectionResetError(), (b"ok\r\n", ("192.168.0.3", 8889))])
    assert sw._sweep("192.168.0", 0.3, sock=sock) == ["192.168.0.3", "192.168.0.15"]
    assert len(sock.sent) == 254 and sock.sent[0] == (b"command", ("192.168.0.1", 8889)) and sock.closed


def test_scan_safe_falls_back_when_swarm_scan_dies(monkeypatch):
    swept = []

    def dies(prefix, timeout=2.0):
        raise ConnectionResetError(10054, "An existing connection was forcibly closed by the remote host")

    monkeypatch.setattr(sw, "scan", dies)
    monkeypatch.setattr(sw, "_sweep", lambda p, t=2.0: swept.append(p) or ["192.168.0.7"])
    assert sw.scan_safe("192.168.0") == ["192.168.0.7"] and swept == ["192.168.0"]
    monkeypatch.setattr(sw, "scan", lambda p, t=2.0: ["192.168.0.4"])
    assert sw.scan_safe("192.168.0") == ["192.168.0.4"] and swept == ["192.168.0"]   # no second sweep


def test_discover_gives_up_after_timeout():
    clock, logs = Clock(), []
    t0 = clock()
    ips = sw.discover("192.168.0", 3, 60, Scans(["192.168.0.9"]), clock.sleep, logs.append, clock)
    assert ips == ["192.168.0.9"] and 60 <= clock() - t0 < 64
    assert sw.discover(None, 2, 60, Scans([]), clock.sleep, logs.append, clock) == []

