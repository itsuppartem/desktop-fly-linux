"""Rate → body command mapping (identical to the macOS SignalBuilder)."""

from __future__ import annotations

from .fly import clampf
from .sim import BrainSignals, LIFSim


class SignalBuilder:
    def __init__(self) -> None:
        self._dna_baseline = 0.0

    def make(self, sim: LIFSim, dt: float) -> BrainSignals:
        diff = sim.rate_dna_l - sim.rate_dna_r
        self._dna_baseline += (diff - self._dna_baseline) * min(1.0, dt / 8.0)
        s = BrainSignals()
        s.escape = sim.consume_gf()
        s.nervous = clampf(sim.rate_loom / 80, 0, 1)
        s.turn_bias = clampf((diff - self._dna_baseline) * 0.04, -1.0, 1.0)
        s.backward = sim.rate_mdn > 8
        s.walk_drive = clampf(sim.rate_fwd / 10, 0, 1.3)
        s.groom_drive = sim.rate_groom / 8
        s.wing_drive = clampf(sim.rate_escw / 10, 0, 1.3)
        s.arousal = clampf(sim.rate_pop / 20, 0, 1)
        return s
