"""Coordinator: sensory transduction + sim step + fly updates."""

from __future__ import annotations

import math
import os
import threading
from typing import Callable

from .fly import Fly, Ledge, clampf, rnd
from .signals import SignalBuilder
from .sim import BrainSignals, LIFSim


class Coordinator:
    def __init__(self, bounds: tuple[float, float], sim: LIFSim | None) -> None:
        self.bounds = bounds
        self.sim = sim
        self.flies: list[Fly] = []
        self.mouse_scene: tuple[float, float] | None = None
        self._lock = threading.Lock()
        self._pending: list[Callable[["Coordinator"], None]] = []
        self._signal_builder = SignalBuilder()
        self._ms_acc = 0.0
        self._prev_mouse: tuple[float, float] | None = None
        self._mouse_vel = (0.0, 0.0)
        self.loom_override = 0.0
        self.terrain: list[Ledge] = []
        self.typing_level = 0.0
        self.sleepy = False
        self.tempo = 1.0
        self.activity = 1.0
        self.window_loom_l = 0.0
        self.window_loom_r = 0.0
        self.last_fly_pos = (0.0, 0.0)
        self.paused = False
        self.enqueue(lambda c: c._add_fly_now())

    def enqueue(self, action: Callable[["Coordinator"], None]) -> None:
        with self._lock:
            self._pending.append(action)

    def _add_fly_now(self) -> None:
        hw = self.bounds[0] / 2 - 100
        hh = self.bounds[1] / 2 - 100
        fly = Fly(at=(rnd(-hw, hw), rnd(-hh, hh)))
        self.flies.append(fly)

    def add_fly(self) -> None:
        self.enqueue(lambda c: c._add_fly_now())

    def remove_fly(self) -> None:
        def act(c: Coordinator) -> None:
            if len(c.flies) > 1:
                c.flies.pop()
        self.enqueue(act)

    def scare_all(self) -> None:
        def act(c: Coordinator) -> None:
            c.loom_override = 0.6
            for fly in c.flies[1:]:
                if fly.state != Fly.State.flying:
                    fly.start_flight(c.bounds)
        self.enqueue(act)

    def escape_test(self) -> None:
        self.enqueue(lambda c: setattr(c, "loom_override", 0.6))

    def set_mouse(self, p: tuple[float, float] | None) -> None:
        with self._lock:
            self.mouse_scene = p

    def set_terrain(self, ledges: list[Ledge]) -> None:
        self.enqueue(lambda c, L=ledges: setattr(c, "terrain", L))

    def set_ambient(self, typing: float, sleepy: bool, tempo: float, activity: float) -> None:
        def act(c: Coordinator) -> None:
            c.typing_level = typing
            c.sleepy = sleepy
            c.tempo = tempo
            c.activity = activity
        self.enqueue(act)

    def fly_position(self) -> tuple[float, float]:
        with self._lock:
            return self.last_fly_pos

    def inject_window_loom(self, strength: float, at: tuple[float, float]) -> None:
        def act(c: Coordinator) -> None:
            if not c.flies:
                return
            fly = c.flies[0]
            rel = (at[0] - fly.pos_x, at[1] - fly.pos_y)
            dist = max(1, math.hypot(*rel))
            f = (math.cos(fly.heading), math.sin(fly.heading))
            cross_z = (f[0] * rel[1] - f[1] * rel[0]) / dist
            c.window_loom_l = max(c.window_loom_l, strength * clampf(0.5 + 0.5 * cross_z, 0.12, 1))
            c.window_loom_r = max(c.window_loom_r, strength * clampf(0.5 - 0.5 * cross_z, 0.12, 1))
        self.enqueue(act)

    def inject_tap(self, at: tuple[float, float]) -> None:
        def act(c: Coordinator) -> None:
            if c.sim is None or not c.flies:
                return
            fly = c.flies[0]
            d = math.hypot(at[0] - fly.pos_x, at[1] - fly.pos_y)
            strength = clampf(1 - d / 520, 0, 1)
            if strength > 0.05:
                c.sim.stimulate(c.sim.sens, 0.15 + strength * 0.35, 130)
        self.enqueue(act)

    def _compute_loom(self, fly: Fly, mouse: tuple[float, float] | None, dt: float) -> tuple[float, float, float]:
        if mouse is None:
            return (0.0, 0.0, 0.0)
        if self._prev_mouse is not None and dt > 0:
            v = (
                (mouse[0] - self._prev_mouse[0]) / dt,
                (mouse[1] - self._prev_mouse[1]) / dt,
            )
            self._mouse_vel = (
                self._mouse_vel[0] + (v[0] - self._mouse_vel[0]) * 0.4,
                self._mouse_vel[1] + (v[1] - self._mouse_vel[1]) * 0.4,
            )
        self._prev_mouse = mouse
        rel = (mouse[0] - fly.pos_x, mouse[1] - fly.pos_y)
        dist = max(20, math.hypot(*rel))
        approach = -(rel[0] * self._mouse_vel[0] + rel[1] * self._mouse_vel[1]) / dist
        loom = clampf(approach / dist * 6, 0, 1) * clampf(1 - dist / 800, 0, 1)
        loom += clampf((200 - dist) / 200, 0, 1) * 0.65
        loom = clampf(loom + self.loom_override, 0, 1)
        f = (math.cos(fly.heading), math.sin(fly.heading))
        rd = (rel[0] / dist, rel[1] / dist)
        cross_z = f[0] * rd[1] - f[1] * rd[0]
        lw = clampf(0.5 + 0.5 * cross_z, 0.12, 1)
        rw = clampf(0.5 - 0.5 * cross_z, 0.12, 1)
        puff = clampf(math.hypot(*self._mouse_vel) / 1500, 0, 1) * clampf(1 - dist / 500, 0, 1)
        return (loom * lw, loom * rw, puff)

    def update(self, dt: float) -> None:
        if self.paused:
            return
        dt = min(0.05, max(0.0, dt))
        with self._lock:
            actions = list(self._pending)
            self._pending.clear()
            mouse = self.mouse_scene
        for a in actions:
            a(self)

        signals: BrainSignals | None = None
        if self.sim is not None and self.flies:
            first = self.flies[0]
            sensory = self._compute_loom(first, mouse, dt)
            decay_f = math.exp(-4 * dt)
            self.window_loom_l *= decay_f
            self.window_loom_r *= decay_f
            self.sim.loom_l = max(sensory[0], self.window_loom_l)
            self.sim.loom_r = max(sensory[1], self.window_loom_r)
            self.sim.air_puff = max(sensory[2], self.typing_level * 0.30)
            self.sim.gait_drive = first.walking_intensity
            self.sim.gait_phase = first.gait_phase_public
            self.sim.activity_scale = (1 - (1 - self.activity) * 0.35) * (0.75 if self.sleepy else 1)
            self.sim.sensory_gate = 0.55 if self.sleepy else 1
            self.loom_override = max(0, self.loom_override - dt * 1.2)
            self._ms_acc += dt * 1000
            steps = min(16, int(self._ms_acc))
            self._ms_acc -= steps
            self.sim.step(steps)
            s = self._signal_builder.make(self.sim, dt)
            s.tempo = self.tempo
            s.sleep = self.sleepy
            signals = s

        for i, fly in enumerate(self.flies):
            fly.terrain = self.terrain
            fly.update(dt, self.bounds, mouse, signals if i == 0 else None)
        if self.flies:
            with self._lock:
                self.last_fly_pos = self.flies[0].pos
