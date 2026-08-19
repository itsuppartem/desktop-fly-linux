"""Permission-free (as far as Linux allows) senses for the fly."""

from __future__ import annotations

import datetime
import math
import os
import subprocess
from dataclasses import dataclass

from .fly import Ledge


@dataclass
class WindowSnapshot:
    ledges: list[Ledge]
    new_windows: list[tuple[tuple[float, float], float]]


class WindowSense:
    def __init__(self) -> None:
        self._known: set[int] = set()
        self._first = True
        self._my_pid = os.getpid()

    def poll(self, screen_w: float, screen_h: float) -> WindowSnapshot:
        ledges: list[Ledge] = []
        new_wins: list[tuple[tuple[float, float], float]] = []
        ids: set[int] = set()
        midx, midy = screen_w / 2, screen_h / 2
        for wid, x, y, w, h in _list_windows():
            if wid == 0 or w < 160 or h < 60:
                continue
            ids.add(wid)
            # X11: origin top-left. Scene: origin screen center, y up (Cocoa-like).
            top_y = (screen_h - y) - midy
            x0 = max(x - midx, -screen_w / 2 + 15)
            x1 = min((x + w) - midx, screen_w / 2 - 15)
            if top_y < screen_h / 2 - 8 and top_y > -screen_h / 2 + 8 and x1 - x0 > 100 and len(ledges) < 12:
                ledges.append(Ledge(y=top_y, x0=x0, x1=x1, id=wid))
            if not self._first and wid not in self._known:
                center = (x + w / 2 - midx, (screen_h - (y + h / 2)) - midy)
                new_wins.append((center, max(w, h)))
        self._known = ids
        self._first = False
        return WindowSnapshot(ledges=ledges, new_windows=new_wins)


def _list_windows() -> list[tuple[int, float, float, float, float]]:
    """Return (id, x, y, w, h) in X11 screen coordinates, top-left origin."""
    out = _list_x11_windows()
    if out:
        return out
    return []


def _list_x11_windows() -> list[tuple[int, float, float, float, float]]:
    try:
        from Xlib import X
        from Xlib.error import XError
    except Exception:
        return []
    d, root = _x11()
    if d is None or root is None:
        return []
    result: list[tuple[int, float, float, float, float]] = []
    try:
        client = d.intern_atom("_NET_CLIENT_LIST")
        wins = root.get_full_property(client, X.AnyPropertyType)
        if wins is None:
            return []
        net_state = d.intern_atom("_NET_WM_STATE")
        skip_taskbar = d.intern_atom("_NET_WM_STATE_SKIP_TASKBAR")
        hidden = d.intern_atom("_NET_WM_STATE_HIDDEN")
        my_pid = os.getpid()
        pid_atom = d.intern_atom("_NET_WM_PID")
        for w in wins.value:
            try:
                win = d.create_resource_object("window", w)
                pid_p = win.get_full_property(pid_atom, X.AnyPropertyType)
                if pid_p and int(pid_p.value[0]) == my_pid:
                    continue
                st = win.get_full_property(net_state, X.AnyPropertyType)
                if st:
                    states = set(st.value)
                    if skip_taskbar in states or hidden in states:
                        continue
                geom = win.get_geometry()
                abs_pos = geom.root.translate_coords(win, 0, 0)
                result.append((int(w), float(abs_pos.x), float(abs_pos.y), float(geom.width), float(geom.height)))
            except (XError, Exception):
                continue
    except Exception:
        return []
    return result


def circadian_activity(hour: float) -> float:
    pts = [
        (0, 0.25), (5, 0.25), (8, 1.0), (10, 1.0), (13, 0.55),
        (15, 0.55), (17, 1.0), (20, 1.0), (23, 0.3), (24, 0.25),
    ]
    for i in range(len(pts) - 1):
        if pts[i][0] <= hour <= pts[i + 1][0]:
            t = (hour - pts[i][0]) / max(0.001, pts[i + 1][0] - pts[i][0])
            return pts[i][1] + (pts[i + 1][1] - pts[i][1]) * t
    return 0.25


def user_idle_seconds() -> float:
    d, root = _x11()
    if d is not None and root is not None:
        try:
            from Xlib.ext import screensaver
            info = screensaver.query_info(d, root)
            return float(info.idle) / 1000.0
        except Exception:
            pass
    return 0.0


# Updated by thermal_tempo(). Read via cpu_celsius() so importers see live values.
last_cpu_celsius: float | None = None


def cpu_celsius() -> float | None:
    return last_cpu_celsius

_CPU_HWMON = {
    "k10temp",  # AMD
    "coretemp",  # Intel
    "zenpower",
    "cpu_thermal",
    "cpu-thermal",
    "x86_pkg_temp",
}


def _read_milli_c(path: str) -> float | None:
    try:
        return int(open(path).read().strip()) / 1000.0
    except Exception:
        return None


def _cpu_celsius() -> float | None:
    temps: list[float] = []
    hwmon = "/sys/class/hwmon"
    try:
        chips = os.listdir(hwmon)
    except Exception:
        chips = []
    for name in chips:
        base = os.path.join(hwmon, name)
        try:
            chip = open(os.path.join(base, "name")).read().strip().lower()
        except Exception:
            continue
        if chip not in _CPU_HWMON:
            continue
        try:
            files = os.listdir(base)
        except Exception:
            continue
        for fn in files:
            if fn.startswith("temp") and fn.endswith("_input"):
                t = _read_milli_c(os.path.join(base, fn))
                if t is not None and 0 < t < 125:
                    temps.append(t)
    if temps:
        return max(temps)

    # Fallback: kernel thermal zones that look like a CPU, then ACPI.
    acpi: list[float] = []
    try:
        zones = os.listdir("/sys/class/thermal")
    except Exception:
        zones = []
    for zone in zones:
        base = f"/sys/class/thermal/{zone}"
        t = _read_milli_c(f"{base}/temp")
        if t is None or not (0 < t < 125):
            continue
        try:
            ztype = open(f"{base}/type").read().strip().lower()
        except Exception:
            ztype = ""
        if "cpu" in ztype or "pkg" in ztype or ztype in _CPU_HWMON:
            temps.append(t)
        elif ztype == "acpitz":
            acpi.append(t)
    if temps:
        return max(temps)
    if acpi:
        return max(acpi)
    return None


def thermal_tempo() -> float:
    """Hot processor → faster walk. Same multipliers as the Mac original."""
    global last_cpu_celsius
    t = _cpu_celsius()
    last_cpu_celsius = t
    if t is None:
        return 1.0
    if t < 55:
        return 1.0
    if t < 70:
        return 1.15
    if t < 85:
        return 1.35
    return 1.5


def current_hour() -> float:
    now = datetime.datetime.now()
    return now.hour + now.minute / 60.0


_xdisp = None
_xroot = None
_prev_buttons = 0


def _x11():
    global _xdisp, _xroot
    if _xdisp is not None:
        return _xdisp, _xroot
    try:
        from Xlib import display
        _xdisp = display.Display()
        _xroot = _xdisp.screen().root
        return _xdisp, _xroot
    except Exception:
        return None, None


def global_pointer(screen_w: float, screen_h: float) -> tuple[tuple[float, float] | None, bool]:
    """Return (scene mouse, click_edge). Scene origin is screen center, y up."""
    global _prev_buttons
    d, root = _x11()
    if d is None:
        return None, False
    try:
        from Xlib import X
        data = root.query_pointer()
        x, y = float(data.root_x), float(data.root_y)
        scene = (x - screen_w / 2, (screen_h - y) - screen_h / 2)
        buttons = int(data.mask) & (X.Button1Mask | X.Button3Mask)
        edge = buttons != 0 and _prev_buttons == 0
        _prev_buttons = buttons
        return scene, edge
    except Exception:
        return None, False


def global_mouse_scene(screen_w: float, screen_h: float) -> tuple[float, float] | None:
    p, _ = global_pointer(screen_w, screen_h)
    return p
