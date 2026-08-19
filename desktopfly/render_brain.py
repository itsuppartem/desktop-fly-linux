"""Rotating FlyWire soma cloud — rasterized to a texture (one blit per frame)."""

from __future__ import annotations

import math

import numpy as np
import pyglet

from .sim import BrainPointsFile, LIFSim

CLASS_COLORS = np.array(
    [
        (41, 56, 87),
        (115, 84, 41),
        (36, 92, 87),
        (26, 122, 158),
        (97, 56, 140),
        (158, 71, 26),
        (51, 115, 46),
        (140, 36, 36),
        (128, 64, 102),
    ],
    dtype=np.uint8,
)

ROLE_COLORS = {
    "lc4": (38, 217, 255),
    "lplc2": (38, 217, 255),
    "dna01": (255, 140, 26),
    "dna02": (255, 140, 26),
    "mdn": (255, 51, 204),
    "dnp09": (64, 255, 89),
    "dng11": (191, 140, 255),
    "escw": (255, 89, 64),
    "gf": (255, 242, 102),
}


def _stamp(buf: np.ndarray, xs: np.ndarray, ys: np.ndarray, cols: np.ndarray, rad: int) -> None:
    h, w = buf.shape[:2]
    xi = np.rint(xs).astype(np.int32)
    yi = np.rint(ys).astype(np.int32)
    for dx in range(-rad, rad + 1):
        for dy in range(-rad, rad + 1):
            if rad and dx * dx + dy * dy > rad * rad:
                continue
            x = xi + dx
            y = yi + dy
            m = (x >= 0) & (x < w) & (y >= 0) & (y < h)
            if not m.any():
                continue
            buf[y[m], x[m], :3] = cols[m]
            buf[y[m], x[m], 3] = 255


class BrainView:
    def __init__(self, points: BrainPointsFile, sim: LIFSim, x: int, y: int, w: int, h: int) -> None:
        self.sim = sim
        self.x, self.y, self.w, self.h = x, y, w, h
        self.yaw = 0.5
        self.pitch = -0.15
        self.paused = False
        self.label = ""
        self._flashes: list[tuple[int, float, bool]] = []
        self._ring: tuple[np.ndarray, float] | None = None

        pts = []
        cols = []
        for p in points.points:
            if len(p) >= 4:
                pts.append((p[0], p[1], p[2]))
                ci = int(p[3])
                cols.append(CLASS_COLORS[ci] if 0 <= ci < len(CLASS_COLORS) else (80, 80, 80))
        self._pts = np.array(pts, dtype=np.float32)
        self._cols = np.array(cols, dtype=np.uint8)
        if len(self._pts) > 4000:
            idx = np.linspace(0, len(self._pts) - 1, 4000).astype(np.int32)
            self._pts = self._pts[idx]
            self._cols = self._cols[idx]

        self._role_cols = np.array(
            [ROLE_COLORS.get(r, (115, 115, 128)) for r in sim.roles], dtype=np.uint8
        )
        self._buf = np.zeros((h, w, 4), dtype=np.uint8)
        self._img = pyglet.image.ImageData(w, h, "RGBA", self._buf.tobytes(), pitch=w * 4)
        self._dirty = True
        self._accum = 0.0

    def hover(self, hovering: bool) -> None:
        self.paused = hovering

    def tick(self, dt: float) -> None:
        if not self.paused:
            self.yaw += 0.35 * dt
            self._dirty = True
        if self.sim.spike_bus is not None:
            events = self.sim.spike_bus.pop_all()
            if events:
                self._dirty = True
            for n, is_gf in events:
                self._flashes.append((n, 0.6 if is_gf else 0.28, is_gf))
        if self._flashes:
            self._dirty = True
        self._flashes = [(n, t - dt, g) for n, t, g in self._flashes if t - dt > 0]
        if self._ring is not None:
            self._dirty = True
            pos, t = self._ring
            t -= dt
            self._ring = (pos, t) if t > 0 else None
        self._accum += dt

    def _project(self, pts: np.ndarray) -> np.ndarray:
        cy, sy = math.cos(self.yaw), math.sin(self.yaw)
        cp, sp = math.cos(self.pitch), math.sin(self.pitch)
        x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
        xz = x * cy + z * sy
        zz = -x * sy + z * cy
        yy = y * cp - zz * sp
        zz = y * sp + zz * cp
        cam_z = 29.0
        f = 1.0 / math.tan(math.radians(46) / 2)
        px = (xz * f) / (zz + cam_z)
        py = ((yy - 0.6) * f) / (zz + cam_z)
        sx = (px * 0.5 + 0.5) * self.w
        sy = (py * 0.5 + 0.5) * self.h
        return np.stack([sx, sy], axis=1)

    def click(self, mx: float, my: float) -> str | None:
        if not (self.x <= mx <= self.x + self.w and self.y <= my <= self.y + self.h):
            return None
        lx, ly = mx - self.x, my - self.y
        proj = self._project(self.sim.positions)
        d2 = (proj[:, 0] - lx) ** 2 + (proj[:, 1] - ly) ** 2
        best = int(np.argmin(d2))
        anchor = self.sim.positions[best]
        dist = np.linalg.norm(self.sim.positions - anchor, axis=1)
        picked = np.flatnonzero(dist < 2.2).tolist()
        if len(picked) < 4:
            picked = np.argsort(dist)[:6].tolist()
        elif len(picked) > 60:
            picked = np.argsort(dist)[:60].tolist()
        self.sim.stimulate(picked, 0.25, 400)
        for i in picked[:16]:
            self._flashes.append((int(i), 0.28, False))
        self._ring = (anchor.copy(), 0.55)
        self.label = self._region_name(picked)
        return self.label

    def _region_name(self, picked: list[int]) -> str:
        counts: dict[str, int] = {}
        for i in picked:
            counts[self.sim.roles[i]] = counts.get(self.sim.roles[i], 0) + 1
        major = max(counts, key=counts.get)  # type: ignore[arg-type]

        def side_suffix(role: str) -> str:
            l = sum(1 for i in picked if self.sim.roles[i] == role and self.sim.positions[i][0] < 0)
            r = sum(1 for i in picked if self.sim.roles[i] == role) - l
            return "" if l == r else (" · left" if l > r else " · right")

        names = {
            "lc4": f"Looming detectors (LC4/LPLC2){side_suffix(major)}",
            "lplc2": f"Looming detectors (LC4/LPLC2){side_suffix(major)}",
            "gf": "Giant Fiber (DNp01) — escape!",
            "dna01": f"Steering neurons (DNa01/02){side_suffix(major)}",
            "dna02": f"Steering neurons (DNa01/02){side_suffix(major)}",
            "dnp09": "Walking command (DNp09)",
            "dng11": "Grooming command (DNg11)",
            "escw": "Escape-wing DNs (DNp02/04/11)",
            "mdn": "Moonwalker neurons (MDN)",
        }
        if major in names:
            return names[major]
        t = self.sim.types[next((i for i in picked if self.sim.roles[i] == "other"), picked[0])]
        if not t or t == "?":
            t = "central"
        return f"{t} neurons"

    def redraw(self) -> None:
        buf = self._buf
        buf[:] = 0
        buf[:, :, :3] = (8, 9, 15)
        buf[:, :, 3] = 255
        proj = self._project(self._pts)
        _stamp(buf, proj[:, 0], proj[:, 1], self._cols, 0)
        cproj = self._project(self.sim.positions)
        _stamp(buf, cproj[:, 0], cproj[:, 1], self._role_cols, 1)
        gf = np.array(self.sim.gf, dtype=np.int32)
        if gf.size:
            _stamp(buf, cproj[gf, 0], cproj[gf, 1], self._role_cols[gf], 2)
        if self._flashes:
            fx, fy, fc = [], [], []
            for n, t, is_gf in self._flashes:
                if n >= len(cproj):
                    continue
                fx.append(cproj[n, 0])
                fy.append(cproj[n, 1])
                a = min(1.0, t / (0.6 if is_gf else 0.28))
                fc.append((int(191 * a + 8 * (1 - a)), int(242 * a + 9 * (1 - a)), int(255 * a + 15 * (1 - a))))
            _stamp(buf, np.array(fx), np.array(fy), np.array(fc, dtype=np.uint8), 2)
        if self._ring is not None:
            pos, t = self._ring
            p = self._project(pos.reshape(1, 3))[0]
            rad = int(4 + 12 * (1 - t / 0.55))
            col = np.array([[255, 230, 128]], dtype=np.uint8)
            _stamp(buf, np.array([p[0]]), np.array([p[1]]), col, rad)
        self._img.set_data("RGBA", self.w * 4, buf.tobytes())

    def blit(self) -> None:
        if self._dirty or self._accum >= 1 / 24:
            self.redraw()
            self._dirty = False
            self._accum = 0.0
        self._img.blit(self.x, self.y)
