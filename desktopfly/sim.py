"""Leaky-integrate-and-fire simulation of the FlyWire escape/steering circuit."""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DATA_CANDIDATES = []


def find_data_dir() -> Path | None:
    here = Path(__file__).resolve().parent.parent
    candidates = [
        here / "data",
        Path.cwd() / "data",
        Path(sys_argv0_dir()) / "data",
    ]
    for c in candidates:
        if (c / "circuit.json").is_file():
            return c
    return None


def sys_argv0_dir() -> Path:
    import sys
    return Path(sys.argv[0]).resolve().parent


@dataclass
class BrainPointsFile:
    classes: list[str]
    points: list[list[float]]


@dataclass
class CircuitNeuron:
    id: str
    type: str
    role: str
    side: str
    pos: list[float]


@dataclass
class CircuitFile:
    neurons: list[CircuitNeuron]
    edges: list[list[float]]


def load_brain_data() -> tuple[BrainPointsFile, CircuitFile] | None:
    d = find_data_dir()
    if d is None:
        return None
    with open(d / "brain_points.json", encoding="utf-8") as f:
        pr = json.load(f)
    with open(d / "circuit.json", encoding="utf-8") as f:
        cr = json.load(f)
    points = BrainPointsFile(classes=pr["classes"], points=pr["points"])
    neurons = [
        CircuitNeuron(
            id=n["id"], type=n["type"], role=n["role"], side=n["side"], pos=n["pos"]
        )
        for n in cr["neurons"]
    ]
    circuit = CircuitFile(neurons=neurons, edges=cr["edges"])
    return points, circuit


class SpikeBus:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._events: list[tuple[int, bool]] = []

    def push(self, events: list[tuple[int, bool]]) -> None:
        with self._lock:
            self._events.extend(events)
            if len(self._events) > 256:
                self._events = self._events[-256:]

    def pop_all(self) -> list[tuple[int, bool]]:
        with self._lock:
            e = self._events
            self._events = []
            return e


@dataclass
class BrainSignals:
    escape: bool = False
    nervous: float = 0.0
    turn_bias: float = 0.0
    backward: bool = False
    walk_drive: float = 0.0
    groom_drive: float = 0.0
    wing_drive: float = 0.0
    arousal: float = 0.0
    tempo: float = 1.0
    sleep: bool = False


class LIFSim:
    def __init__(self, circuit: CircuitFile, spike_bus: SpikeBus | None) -> None:
        self.spike_bus = spike_bus
        self.n = len(circuit.neurons)
        self.roles = [n.role for n in circuit.neurons]
        self.types = [n.type for n in circuit.neurons]
        self.positions = np.array(
            [
                n.pos if len(n.pos) == 3 else [0.0, 0.0, 0.0]
                for n in circuit.neurons
            ],
            dtype=np.float32,
        )

        self.v = np.zeros(self.n, dtype=np.float32)
        self.refr = np.zeros(self.n, dtype=np.float32)

        self.loom_left: list[int] = []
        self.loom_right: list[int] = []
        self.gf: list[int] = []
        self.dna_l: list[int] = []
        self.dna_r: list[int] = []
        self.mdn: list[int] = []
        self.fwd: list[int] = []
        self.groom: list[int] = []
        self.escw: list[int] = []
        self.ascend: list[int] = []
        self.sens: list[int] = []

        for i, nr in enumerate(circuit.neurons):
            role, side = nr.role, nr.side
            if role in ("lc4", "lplc2"):
                (self.loom_left if side == "left" else self.loom_right).append(i)
            elif role == "gf":
                self.gf.append(i)
            elif role in ("dna01", "dna02"):
                (self.dna_l if side == "left" else self.dna_r).append(i)
            elif role == "mdn":
                self.mdn.append(i)
            elif role == "dnp09":
                self.fwd.append(i)
            elif role == "dng11":
                self.groom.append(i)
            elif role == "escw":
                self.escw.append(i)
            elif role == "other":
                if nr.type == "ascending":
                    self.ascend.append(i)
                elif nr.type == "sensory":
                    self.sens.append(i)

        self.ascend_phase = np.random.uniform(0, 2 * np.pi, size=len(self.ascend)).astype(np.float32)

        base = np.zeros(self.n, dtype=np.float32)
        for i, nr in enumerate(circuit.neurons):
            if nr.role == "other":
                base[i] = np.random.uniform(0.010, 0.070)
            elif nr.role in ("lc4", "lplc2"):
                base[i] = 0.004
            elif nr.role in ("dna01", "dna02", "mdn", "dng11", "escw"):
                base[i] = 0.036
            elif nr.role == "dnp09":
                base[i] = 0.038
            else:
                base[i] = 0.002
        self.baseline = base

        self.decay = np.float32(0.9512)
        self.threshold = np.float32(1.0)
        self.refractory_ms = np.float32(2)
        weight_scale = np.float32(0.0008)
        self.p_noise = np.float32(0.0022)
        self.noise_kick = np.float32(0.42)
        self.loom_gain = np.float32(0.30)
        self.rate_alpha = np.float32(1.0 / 120.0)
        gap_junction_boost = np.float32(6.0)

        counts = np.zeros(self.n, dtype=np.int32)
        for e in circuit.edges:
            counts[int(e[0])] += 1
        self.row_start = np.zeros(self.n + 1, dtype=np.int32)
        for i in range(self.n):
            self.row_start[i + 1] = self.row_start[i] + counts[i]
        n_edges = len(circuit.edges)
        self.col_idx = np.zeros(n_edges, dtype=np.int32)
        self.w = np.zeros(n_edges, dtype=np.float32)
        fill = self.row_start.copy()
        roles = self.roles
        types = self.types
        for e in circuit.edges:
            pre, post = int(e[0]), int(e[1])
            weight = np.float32(e[2]) * weight_scale
            electrical = roles[pre] in ("lc4", "lplc2") or (
                roles[pre] == "other" and types[pre] == "sensory"
            )
            if electrical and roles[post] == "gf":
                weight *= gap_junction_boost
            slot = fill[pre]
            self.col_idx[slot] = post
            self.w[slot] = weight
            fill[pre] += 1

        self.inh_delay_ms = 4
        self.inh_queue = np.zeros((5, self.n), dtype=np.float32)
        self.q_head = 0

        self.loom_l = 0.0
        self.loom_r = 0.0
        self.gait_drive = 0.0
        self.gait_phase = 0.0
        self.air_puff = 0.0
        self.activity_scale = 1.0
        self.sensory_gate = 1.0

        self.rate_loom = 0.0
        self.rate_dna_l = 0.0
        self.rate_dna_r = 0.0
        self.rate_mdn = 0.0
        self.rate_fwd = 0.0
        self.rate_groom = 0.0
        self.rate_escw = 0.0
        self.rate_pop = 0.0
        self._gf_latch = False
        self.sim_ms = 0
        self.total_spikes = 0

        self._burst_until = 0
        self._burst_next = 12_000

        self._stim_lock = threading.Lock()
        self._pending_stims: list[tuple[list[int], float, int, int]] = []
        self._active_stims: list[tuple[list[int], float, int, int]] = []

        self._dna_l_set = set(self.dna_l)
        self._role_is_loom = np.array(
            [r in ("lc4", "lplc2") for r in self.roles], dtype=bool
        )
        self._role_is_gf = np.array([r == "gf" for r in self.roles], dtype=bool)
        self._role_is_dna = np.array(
            [r in ("dna01", "dna02") for r in self.roles], dtype=bool
        )
        self._role_is_mdn = np.array([r == "mdn" for r in self.roles], dtype=bool)
        self._role_is_fwd = np.array([r == "dnp09" for r in self.roles], dtype=bool)
        self._role_is_groom = np.array([r == "dng11" for r in self.roles], dtype=bool)
        self._role_is_escw = np.array([r == "escw" for r in self.roles], dtype=bool)

        self._loom_left_i = np.array(self.loom_left, dtype=np.int32)
        self._loom_right_i = np.array(self.loom_right, dtype=np.int32)
        self._ascend_i = np.array(self.ascend, dtype=np.int32)
        self._sens_i = np.array(self.sens, dtype=np.int32)

    def stimulate(self, indices: list[int], strength: float, duration_ms: int) -> None:
        if not indices:
            return
        with self._stim_lock:
            self._pending_stims.append((list(indices), float(strength), int(duration_ms), 0))
            if len(self._pending_stims) > 8:
                self._pending_stims = self._pending_stims[-8:]

    def consume_gf(self) -> bool:
        s = self._gf_latch
        self._gf_latch = False
        return s

    def step(self, ms: int) -> None:
        if ms <= 0:
            return
        with self._stim_lock:
            for idx, strength, duration_ms, _ in self._pending_stims:
                self._active_stims.append((idx, strength, duration_ms, self.sim_ms + duration_ms))
            self._pending_stims.clear()
        self._active_stims = [s for s in self._active_stims if self.sim_ms < s[3]]

        spiked_now: list[tuple[int, bool]] = []
        rng = np.random
        for _ in range(ms):
            self.sim_ms += 1
            if self.sim_ms >= self._burst_next:
                self._burst_until = self.sim_ms + 400
                self._burst_next = self.sim_ms + int(rng.randint(15_000, 40_001))
            p = (self.p_noise * 6 if self.sim_ms < self._burst_until else self.p_noise) * self.activity_scale

            active = self.refr <= 0
            self.refr = np.maximum(0, self.refr - 1)
            self.v *= self.decay
            self.v[active] += self.baseline[active] * np.float32(self.activity_scale)
            kicks = (rng.random(self.n) < p) & active
            self.v[kicks] += self.noise_kick

            if self.loom_l > 0.001 and len(self._loom_left_i):
                self.v[self._loom_left_i] += np.float32(self.loom_l * self.loom_gain * self.sensory_gate)
            if self.loom_r > 0.001 and len(self._loom_right_i):
                self.v[self._loom_right_i] += np.float32(self.loom_r * self.loom_gain * self.sensory_gate)
            if self.gait_drive > 0.001 and len(self._ascend_i):
                ph = self.gait_phase * 2 * np.pi
                self.v[self._ascend_i] += np.float32(self.gait_drive * 0.09) * (
                    0.5 + 0.5 * np.sin(ph + self.ascend_phase)
                )
            if self.air_puff > 0.001 and len(self._sens_i):
                self.v[self._sens_i] += np.float32(self.air_puff * 0.12 * self.sensory_gate)
            for idx, strength, _, until in self._active_stims:
                if self.sim_ms < until:
                    self.v[idx] += np.float32(strength)

            q = self.inh_queue[self.q_head]
            nz = q != 0
            if nz.any():
                self.v[nz] = np.maximum(-2, self.v[nz] + q[nz])
                q[:] = 0

            spiked_mask = (self.refr <= 0) & (self.v >= self.threshold)
            spiked = np.flatnonzero(spiked_mask)
            if spiked.size:
                self.v[spiked] = 0
                self.refr[spiked] = self.refractory_ms
            self.total_spikes += int(spiked.size)

            inh_slot = (self.q_head + self.inh_delay_ms) % self.inh_queue.shape[0]
            col = self.col_idx
            w = self.w
            rs = self.row_start
            v = self.v
            inh = self.inh_queue[inh_slot]
            for i in spiked:
                a, b = int(rs[i]), int(rs[i + 1])
                posts = col[a:b]
                ww = w[a:b]
                pos = ww >= 0
                if pos.any():
                    v[posts[pos]] = np.maximum(-2, v[posts[pos]] + ww[pos])
                neg = ~pos
                if neg.any():
                    inh[posts[neg]] += ww[neg]
            self.q_head = (self.q_head + 1) % self.inh_queue.shape[0]

            if spiked.size:
                c_loom = int(self._role_is_loom[spiked].sum())
                dna_sp = spiked[self._role_is_dna[spiked]]
                c_dl = sum(1 for i in dna_sp if int(i) in self._dna_l_set)
                c_dr = int(dna_sp.size) - c_dl
                c_m = int(self._role_is_mdn[spiked].sum())
                c_f = int(self._role_is_fwd[spiked].sum())
                c_g = int(self._role_is_groom[spiked].sum())
                c_w = int(self._role_is_escw[spiked].sum())
                if self._role_is_gf[spiked].any():
                    self._gf_latch = True
            else:
                c_loom = c_dl = c_dr = c_m = c_f = c_g = c_w = 0

            n_loom = max(1, len(self.loom_left) + len(self.loom_right))
            a = self.rate_alpha
            self.rate_loom += (c_loom * 1000 / n_loom - self.rate_loom) * a
            self.rate_dna_l += (c_dl * 1000 / max(1, len(self.dna_l)) - self.rate_dna_l) * a
            self.rate_dna_r += (c_dr * 1000 / max(1, len(self.dna_r)) - self.rate_dna_r) * a
            self.rate_mdn += (c_m * 1000 / max(1, len(self.mdn)) - self.rate_mdn) * a
            self.rate_fwd += (c_f * 1000 / max(1, len(self.fwd)) - self.rate_fwd) * a
            self.rate_groom += (c_g * 1000 / max(1, len(self.groom)) - self.rate_groom) * a
            self.rate_escw += (c_w * 1000 / max(1, len(self.escw)) - self.rate_escw) * a
            self.rate_pop += (spiked.size * 1000 / max(1, self.n) - self.rate_pop) * a

            if self.spike_bus is not None and spiked.size:
                stride = max(1, spiked.size // 12)
                roles = self.roles
                for i in spiked[::stride]:
                    ii = int(i)
                    spiked_now.append((ii, roles[ii] == "gf"))

        if self.spike_bus is not None:
            self.spike_bus.push(spiked_now)
