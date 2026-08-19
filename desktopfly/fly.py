"""Procedural fly body + connectome-driven behavior."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from enum import Enum

from .sim import BrainSignals

SHADOWS_ENABLED = True
FLY_SCALE = 1.15
EDGE_MARGIN = 50.0
SCARE_RADIUS = 110.0
NERVOUS_RADIUS = 240.0


def rnd(lo: float, hi: float) -> float:
    return random.uniform(lo, hi)


def clampf(v: float, lo: float, hi: float) -> float:
    return min(hi, max(lo, v))


def angle_diff(frm: float, to: float) -> float:
    d = (to - frm) % (2 * math.pi)
    if d > math.pi:
        d -= 2 * math.pi
    if d < -math.pi:
        d += 2 * math.pi
    return d


def smoothstep(t: float) -> float:
    x = clampf(t, 0, 1)
    return x * x * (3 - 2 * x)


class Vec3:
    __slots__ = ("x", "y", "z")

    def __init__(self, x: float = 0.0, y: float = 0.0, z: float = 0.0) -> None:
        self.x, self.y, self.z = float(x), float(y), float(z)


class Node:
    def __init__(self) -> None:
        self.position = Vec3()
        self.euler_angles = Vec3()
        self.scale = Vec3(1, 1, 1)
        self.child_nodes: list[Node] = []
        self.is_hidden = False
        self.opacity = 1.0

    @property
    def eulerAngles(self) -> Vec3:
        return self.euler_angles

    @eulerAngles.setter
    def eulerAngles(self, v: Vec3) -> None:
        self.euler_angles = v

    @property
    def childNodes(self) -> list[Node]:
        return self.child_nodes


@dataclass
class Ledge:
    y: float
    x0: float
    x1: float
    id: int


class Leg:
    def __init__(
        self,
        root: Node,
        base_yaw: float,
        swing_sign: float,
        phase: float,
        is_front: bool,
        femur: float,
        tibia: float,
        tarsus: float,
        attach: tuple[float, float, float],
    ) -> None:
        self.root = root
        self.base_yaw = base_yaw
        self.swing_sign = swing_sign
        self.phase = phase
        self.is_front = is_front
        self.femur = femur
        self.tibia = tibia
        self.tarsus = tarsus
        self.attach = attach
        self.angle = 0.0
        self.lift = 0.0

    def apply(self) -> None:
        self.root.euler_angles = Vec3(0, -self.lift, self.base_yaw + self.swing_sign * self.angle)


class FlyModel:
    def __init__(self) -> None:
        self.root = Node()
        self.root.scale = Vec3(FLY_SCALE, FLY_SCALE, FLY_SCALE)
        self.legs: list[Leg] = []
        self.folded_wings = Node()
        self.blur_wing_l = Node()
        self.blur_wing_r = Node()
        self.abdomen = Node()
        self.abdomen.scale = Vec3(0.9, 1.5, 0.75)
        self.blur_wing_l.is_hidden = True
        self.blur_wing_r.is_hidden = True


def build_fly_model() -> FlyModel:
    m = FlyModel()
    z = 4.5
    specs = [
        (1, (3.1, 5.3, z), 0.95, 0.0, True, 4.2, 4.8, 3.2),
        (-1, (-3.1, 5.3, z), 0.95, 0.5, True, 4.2, 4.8, 3.2),
        (1, (3.7, 2.0, z), -0.10, 0.5, False, 4.8, 5.6, 3.8),
        (-1, (-3.7, 2.0, z), -0.10, 0.0, False, 4.8, 5.6, 3.8),
        (1, (3.3, -1.2, z), -0.95, 0.0, False, 5.8, 7.0, 4.6),
        (-1, (-3.3, -1.2, z), -0.95, 0.5, False, 5.8, 7.0, 4.6),
    ]
    for side, attach, yaw_off, phase, is_front, f, t, ta in specs:
        base_yaw = yaw_off if side > 0 else (math.pi - yaw_off)
        root = Node()
        root.position = Vec3(*attach)
        leg = Leg(root, base_yaw, side, phase, is_front, f, t, ta, attach)
        leg.apply()
        m.root.child_nodes.append(root)
        m.legs.append(leg)

    for i, side in enumerate((-1.0, 1.0)):
        wing = Node()
        wing.position = Vec3(side * 1.6, 0.5, 7.7 if side > 0 else 7.55)
        wing.euler_angles = Vec3(0, 0, side * 0.13)
        m.folded_wings.child_nodes.append(wing)
    m.root.child_nodes.append(m.folded_wings)

    m.blur_wing_l.position = Vec3(-6.0, 1.5, 8.2)
    m.blur_wing_r.position = Vec3(6.0, 1.5, 8.2)
    m.root.child_nodes.append(m.blur_wing_l)
    m.root.child_nodes.append(m.blur_wing_r)
    return m


class Fly:
    class State(str, Enum):
        walking = "walking"
        idle = "idle"
        grooming = "grooming"
        flying = "flying"
        sleeping = "sleeping"

        def __eq__(self, other: object) -> bool:
            if isinstance(other, str):
                return self.value == other
            return super().__eq__(other)

        def __str__(self) -> str:
            return self.value

    def __init__(self, at: tuple[float, float] = (0.0, 0.0)) -> None:
        self.model = build_fly_model()
        self.pos_x, self.pos_y = float(at[0]), float(at[1])
        self.heading = rnd(0, 2 * math.pi)
        self.speed = 30.0
        self.state = Fly.State.walking
        self.state_timer = rnd(1.5, 4)
        self.gait_phase = rnd(0, 1)
        self.time = rnd(0, 100)
        self.scare_cooldown = 0.0
        self.dart_cooldown = 0.0
        self.backward_timer = 0.0
        self.dart_timer = 0.0
        self.state_age = 0.0
        self.terrain: list[Ledge] = []
        self.ledge: Ledge | None = None

        self.flight_from = (0.0, 0.0)
        self.flight_to = (0.0, 0.0)
        self.flight_t = 0.0
        self.flight_dur = 1.0
        self.flight_effort = 0.6
        self.effort_current = 0.6
        self.alt = 0.0
        self.pitch = 0.0
        self.flap_phase = 0.0
        self.wing_raise = 0.0
        self._brain_live = False
        self._live_arousal = 0.0
        self._live_wing = 0.0
        self.node = self.model.root
        self.sync_node()

    @property
    def pos(self) -> tuple[float, float]:
        return (self.pos_x, self.pos_y)

    @pos.setter
    def pos(self, p: tuple[float, float]) -> None:
        self.pos_x, self.pos_y = float(p[0]), float(p[1])

    @property
    def gait_phase_public(self) -> float:
        return self.gait_phase

    @property
    def walking_intensity(self) -> float:
        if self.state != Fly.State.walking:
            return 0.0
        v = abs(-22 if self.backward_timer > 0 else self.speed)
        return clampf(v / 60, 0, 1)

    def sync_node(self) -> None:
        self.node.position.x = self.pos_x
        self.node.position.y = self.pos_y
        self.node.euler_angles = Vec3(self.pitch, 0, self.heading - math.pi / 2)

    def start_flight(
        self,
        bounds: tuple[float, float],
        away_from: tuple[float, float] | None = None,
        escape: bool = False,
        effort: float | None = None,
    ) -> None:
        self.state = Fly.State.flying
        self.ledge = None
        if effort is None:
            self.flight_effort = clampf(1.0 if escape else rnd(0.4, 0.75), 0.25, 1)
        else:
            self.flight_effort = clampf(effort, 0.25, 1)
        self.effort_current = self.flight_effort
        self.flap_phase = 0.0
        self.wing_raise = 0.0
        self.flight_from = (self.pos_x, self.pos_y)
        hw = bounds[0] / 2 - EDGE_MARGIN
        hh = bounds[1] / 2 - EDGE_MARGIN
        target = (0.0, 0.0)
        chosen = False
        if (not escape) and away_from is None and self.terrain and rnd(0, 1) < 0.45:
            L = random.choice(self.terrain)
            if L.x1 - L.x0 > 90:
                target = (rnd(L.x0 + 25, L.x1 - 25), L.y)
                chosen = math.hypot(target[0] - self.pos_x, target[1] - self.pos_y) > 180
        if not chosen:
            for _ in range(16):
                target = (rnd(-hw, hw), rnd(-hh, hh))
                far = math.hypot(target[0] - self.pos_x, target[1] - self.pos_y) > (350 if escape else 260)
                if not far:
                    continue
                if away_from is not None:
                    to_t = (target[0] - self.pos_x, target[1] - self.pos_y)
                    to_a = (away_from[0] - self.pos_x, away_from[1] - self.pos_y)
                    if to_t[0] * to_a[0] + to_t[1] * to_a[1] > 0:
                        continue
                break
        self.flight_to = target
        dist = math.hypot(target[0] - self.pos_x, target[1] - self.pos_y)
        self.flight_dur = clampf(dist / 650, 0.45, 1.2) if escape else clampf(dist / 420, 0.7, 2.0)
        self.flight_t = 0.0
        self.scare_cooldown = 2.0 if escape else 2.5
        self.model.blur_wing_l.is_hidden = False
        self.model.blur_wing_r.is_hidden = False

    def _land(self) -> None:
        self.state = Fly.State.idle
        self.state_timer = rnd(0.3, 0.8)
        self.speed = 0.0
        self.alt = 0.0
        self.pitch = 0.0
        s = FLY_SCALE
        self.node.scale = Vec3(s, s, s)
        self.node.position.z = 0
        for i, wing in enumerate(self.model.folded_wings.child_nodes):
            side = -1.0 if i == 0 else 1.0
            wing.euler_angles = Vec3(0, 0, side * 0.13)
        self.model.blur_wing_l.is_hidden = True
        self.model.blur_wing_r.is_hidden = True

    def _pick_next_state(self) -> None:
        if self.state == Fly.State.walking:
            r = rnd(0, 1)
            if r < 0.30:
                self.state = Fly.State.idle
                self.state_timer = rnd(0.8, 3)
                self.speed = 0
            elif r < 0.55:
                self.state_timer = rnd(0.3, 0.8)
                self.speed = rnd(95, 150)
                self.heading += rnd(-1.2, 1.2)
            else:
                self.state_timer = rnd(1.5, 5)
                self.speed = rnd(18, 45)
        elif self.state == Fly.State.idle:
            r = rnd(0, 1)
            if r < 0.35:
                self.state = Fly.State.grooming
                self.state_timer = rnd(1.0, 2.5)
            else:
                self.state = Fly.State.walking
                self.state_timer = rnd(1.5, 5)
                self.speed = rnd(18, 45)
                self.heading += rnd(-1.5, 1.5)
        elif self.state == Fly.State.grooming:
            self.state = Fly.State.idle
            self.state_timer = rnd(0.3, 1.0)

    def update(
        self,
        dt: float,
        bounds: tuple[float, float],
        mouse: tuple[float, float] | None,
        signals: BrainSignals | None,
    ) -> None:
        self.time += dt
        self.scare_cooldown = max(0, self.scare_cooldown - dt)
        self.dart_cooldown = max(0, self.dart_cooldown - dt)
        self.backward_timer = max(0, self.backward_timer - dt)
        self.state_age += dt
        self.dart_timer = max(0, self.dart_timer - dt)

        self._brain_live = signals is not None
        self._live_arousal = signals.arousal if signals else 0
        self._live_wing = signals.wing_drive if signals else 0

        if self.state == Fly.State.flying:
            self._update_flight(dt)
        elif signals is not None:
            self._brain_behavior(signals, dt, bounds, mouse)
            if self.state == Fly.State.walking:
                self._update_walk(dt, bounds)
        else:
            if self.scare_cooldown == 0 and mouse is not None:
                mouse_dist = math.hypot(mouse[0] - self.pos_x, mouse[1] - self.pos_y)
                if mouse_dist < SCARE_RADIUS:
                    self.start_flight(bounds, away_from=mouse)
                elif mouse_dist < NERVOUS_RADIUS and self.state != Fly.State.walking:
                    self._set_state(Fly.State.walking)
                    self.heading = math.atan2(self.pos_y - mouse[1], self.pos_x - mouse[0]) + rnd(-0.4, 0.4)
                    self.speed = rnd(110, 150)
                    self.state_timer = rnd(0.4, 0.9)
                    self.scare_cooldown = 1.0
            if self.state != Fly.State.flying:
                self.state_timer -= dt
                if self.state_timer <= 0:
                    if self.state == Fly.State.walking and rnd(0, 1) < 0.10:
                        self.start_flight(bounds)
                    else:
                        self._pick_next_state()
                if self.state == Fly.State.walking:
                    self._update_walk(dt, bounds)

        self._update_legs(dt)
        self._update_wings(dt)
        breathe = (1 + 0.05 * math.sin(self.time * 1.1)) if self.state == Fly.State.sleeping else (
            1 + 0.03 * math.sin(self.time * 3.0)
        )
        self.model.abdomen.scale = Vec3(0.9, 1.5, 0.75 * breathe)
        self.sync_node()

    def _set_state(self, s: Fly.State) -> None:
        if s == self.state:
            return
        self.state = s
        self.state_age = 0

    def _brain_behavior(
        self,
        s: BrainSignals,
        dt: float,
        bounds: tuple[float, float],
        mouse: tuple[float, float] | None,
    ) -> None:
        if s.escape and self.scare_cooldown == 0:
            self.start_flight(bounds, away_from=mouse, escape=True)
            return
        if s.sleep:
            if self.state != Fly.State.sleeping:
                self._set_state(Fly.State.sleeping)
                self.speed = 0
                self.dart_timer = 0
                self.backward_timer = 0
            return
        if self.state == Fly.State.sleeping:
            self._set_state(Fly.State.grooming)
            return
        if s.nervous > 0.40 and self.dart_cooldown == 0:
            self.ledge = None
            self._set_state(Fly.State.walking)
            if mouse is not None:
                self.heading = math.atan2(self.pos_y - mouse[1], self.pos_x - mouse[0]) + rnd(-0.4, 0.4)
            else:
                self.heading += rnd(-1.5, 1.5)
            self.speed = rnd(110, 155)
            self.dart_timer = rnd(0.4, 0.9)
            self.dart_cooldown = 1.2
        if self.state != Fly.State.walking or self.dart_timer == 0:
            if self.state != Fly.State.grooming and s.groom_drive > 0.5 and s.nervous < 0.3 and self.state_age > 0.4:
                self._set_state(Fly.State.grooming)
            elif self.state == Fly.State.grooming and s.groom_drive < 0.3 and self.state_age > 0.6:
                self._set_state(Fly.State.idle)
        if self.state == Fly.State.idle and s.walk_drive > 0.22 and self.state_age > 0.4:
            self._set_state(Fly.State.walking)
            self.heading += rnd(-0.8, 0.8)
        elif self.state == Fly.State.walking and self.dart_timer == 0 and s.walk_drive < 0.08 and self.state_age > 0.5:
            self._set_state(Fly.State.idle)
            self.speed = 0
        if s.backward and self.backward_timer == 0 and self.dart_timer == 0:
            if self.state != Fly.State.walking:
                self._set_state(Fly.State.walking)
                self.speed = 0
            self.backward_timer = 0.5
        if self.state == Fly.State.walking:
            if self.dart_timer == 0 and self.backward_timer == 0:
                target = (14 + s.walk_drive * 55) * s.tempo
                self.speed += (target - self.speed) * min(1, 3 * dt)
            if self.ledge is None:
                self.heading += s.turn_bias * dt
        flight_chance = 0.6 if s.arousal > 0.5 else 0.005
        if self.state == Fly.State.walking and rnd(0, 1) < flight_chance * dt:
            self.start_flight(bounds, effort=0.35 + s.arousal * 0.6)

    @property
    def _effective_speed(self) -> float:
        return -22 if self.backward_timer > 0 else self.speed

    def _update_walk(self, dt: float, bounds: tuple[float, float]) -> None:
        if self.ledge is not None:
            L = self.ledge
            cur = next((t for t in self.terrain if t.id == L.id and abs(t.y - L.y) < 40), None)
            if cur is not None:
                self.ledge = cur
            else:
                self.ledge = None
                self.start_flight(bounds)
                return
        if self.ledge is not None:
            L = self.ledge
            self.heading += rnd(-1, 1) * 0.2 * dt
            along = 0.0 if math.cos(self.heading) >= 0 else math.pi
            self.heading += angle_diff(self.heading, along) * min(1, 6 * dt)
            self.pos_x += math.cos(self.heading) * self._effective_speed * dt
            self.pos_y += (L.y - self.pos_y) * min(1, 10 * dt)
            if self.pos_x <= L.x0 + 6 and math.cos(self.heading) < 0:
                self.heading = 0
            if self.pos_x >= L.x1 - 6 and math.cos(self.heading) > 0:
                self.heading = math.pi
            self.pos_x = clampf(self.pos_x, L.x0, L.x1)
            if rnd(0, 1) < 0.05 * dt:
                self.ledge = None
        else:
            self.heading += rnd(-1, 1) * 1.6 * dt
            hw = bounds[0] / 2 - EDGE_MARGIN
            hh = bounds[1] / 2 - EDGE_MARGIN
            if abs(self.pos_x) > hw or abs(self.pos_y) > hh:
                to_center = math.atan2(-self.pos_y, -self.pos_x)
                self.heading += angle_diff(self.heading, to_center) * min(1, 4 * dt)
            v = self._effective_speed
            self.pos_x += math.cos(self.heading) * v * dt
            self.pos_y += math.sin(self.heading) * v * dt
            self.pos_x = clampf(self.pos_x, -bounds[0] / 2 + 20, bounds[0] / 2 - 20)
            self.pos_y = clampf(self.pos_y, -bounds[1] / 2 + 20, bounds[1] / 2 - 20)
            for L in self.terrain:
                if self.pos_x > L.x0 - 8 and self.pos_x < L.x1 + 8 and abs(self.pos_y - L.y) < 20:
                    if rnd(0, 1) < 0.9 * dt:
                        self.ledge = L
                        self.heading = 0 if math.cos(self.heading) >= 0 else math.pi
                        break
        self.node.position.z = 0.35 * abs(math.sin(self.gait_phase * math.pi * 2))

    def _apply_altitude(self) -> None:
        s = FLY_SCALE * (1 + 0.8 * self.alt)
        self.node.scale = Vec3(s, s, s)
        self.node.position.z = 90 * self.alt

    def _update_flight(self, dt: float) -> None:
        self.flight_t = min(1, self.flight_t + dt / self.flight_dur)
        if self.flight_t >= 1:
            self.pos_x = self.flight_to[0] + math.sin(self.time * 26) * 1.2
            self.pos_y = self.flight_to[1] + math.cos(self.time * 22) * 1.0
            self.pitch = clampf(self.alt * 0.4, 0, 0.35)
            self.alt += (0 - self.alt) * min(1, 9 * dt)
            self._apply_altitude()
            if self.alt < 0.035:
                self.pos = self.flight_to
                self._land()
            return
        e = smoothstep(self.flight_t)
        dx = self.flight_to[0] - self.flight_from[0]
        dy = self.flight_to[1] - self.flight_from[1]
        length = max(1, math.hypot(dx, dy))
        px, py = -dy / length, dx / length
        wob = math.sin(self.time * 32) * 4 * math.sin(self.flight_t * math.pi)
        self.pos_x = self.flight_from[0] + dx * e + px * wob
        self.pos_y = self.flight_from[1] + dy * e + py * wob
        self.heading = math.atan2(dy, dx) + math.sin(self.time * 18) * 0.12
        if self._brain_live:
            self.effort_current = clampf(
                max(
                    self.flight_effort,
                    self.flight_effort * 0.55 + self._live_arousal * 0.25 + self._live_wing * 0.6,
                ),
                0.25,
                1.3,
            )
        else:
            self.effort_current = self.flight_effort
        rise_env = min(self.flight_t / 0.25, 1)
        fall_env = min((1 - self.flight_t) / 0.3, 1)
        target = self.effort_current * min(rise_env, fall_env) * (0.85 + 0.15 * math.sin(self.time * 7))
        self.pitch = clampf((target - self.alt) * 2.5, -0.45, 0.45)
        self.alt += (target - self.alt) * min(1, 6 * dt)
        self._apply_altitude()

    def _update_legs(self, dt: float) -> None:
        v = abs(self._effective_speed)
        walking = self.state == Fly.State.walking and v > 1
        if walking:
            amp = clampf(0.20 + v * 0.0022, 0.20, 0.50)
            stride = max(5, 2 * amp * 13)
            freq = clampf(v / stride, 3, 11)
            self.gait_phase = (self.gait_phase + freq * dt) % 1
            stance_frac = 0.6
            for leg in self.model.legs:
                p = (self.gait_phase + leg.phase) % 1
                if p < stance_frac:
                    leg.angle = amp * (1 - 2 * (p / stance_frac))
                    leg.lift = 0
                else:
                    s = (p - stance_frac) / (1 - stance_frac)
                    leg.angle = -amp + 2 * amp * smoothstep(s)
                    leg.lift = math.sin(s * math.pi) * 0.55
                if self.backward_timer > 0:
                    leg.angle = -leg.angle
                leg.apply()
        elif self.state == Fly.State.grooming:
            for leg in self.model.legs:
                if leg.is_front:
                    leg.angle = 0.45 + 0.25 * math.sin(self.time * 20 + leg.swing_sign * 1.3)
                    leg.lift = 0.55 + 0.15 * math.sin(self.time * 22)
                else:
                    leg.angle += (0 - leg.angle) * min(1, 8 * dt)
                    leg.lift += (0 - leg.lift) * min(1, 8 * dt)
                leg.apply()
        elif self.state == Fly.State.flying:
            for leg in self.model.legs:
                leg.angle += (-0.35 - leg.angle) * min(1, 6 * dt)
                leg.lift += (0.5 - leg.lift) * min(1, 6 * dt)
                leg.apply()
        else:
            for leg in self.model.legs:
                leg.angle += (0 - leg.angle) * min(1, 10 * dt)
                leg.lift += (0 - leg.lift) * min(1, 10 * dt)
                leg.apply()

    def _update_wings(self, dt: float) -> None:
        if self.state != Fly.State.flying:
            if not self.model.folded_wings.is_hidden:
                raise_target = (
                    1
                    if (
                        self.state != Fly.State.sleeping
                        and (self._live_wing > 0.7 or (self._brain_live and self.dart_timer > 0))
                    )
                    else 0
                )
                self.wing_raise += (raise_target - self.wing_raise) * min(1, 8 * dt)
                if self.wing_raise > 0.01:
                    for i, wing in enumerate(self.model.folded_wings.child_nodes):
                        side = -1.0 if i == 0 else 1.0
                        wing.euler_angles = Vec3(
                            -0.5 * self.wing_raise,
                            0,
                            side * (0.13 + 0.3 * self.wing_raise),
                        )
            return
        self.flap_phase = (self.flap_phase + dt * (14 + 10 * self.effort_current)) % 1
        stroke = math.sin(self.flap_phase * 2 * math.pi)
        for i, wing in enumerate(self.model.folded_wings.child_nodes):
            side = -1.0 if i == 0 else 1.0
            wing.euler_angles = Vec3(stroke * 0.35, 0, side * (0.45 + 0.35 * (0.5 + 0.5 * stroke)))
        flick = 0.10 + 0.14 * abs(stroke)
        self.model.blur_wing_l.opacity = flick
        self.model.blur_wing_r.opacity = flick
        self.model.blur_wing_l.euler_angles = Vec3(0, 0, 0.45 + stroke * 0.2)
        self.model.blur_wing_r.euler_angles = Vec3(0, 0, -0.45 - stroke * 0.2)
