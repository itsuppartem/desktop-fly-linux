"""Headless tests matching the original DesktopFly --simtest / --behaviortest."""

from __future__ import annotations

import math
import sys

from .environment import circadian_activity
from .fly import FLY_SCALE, Fly, Ledge
from .signals import SignalBuilder
from .sim import BrainSignals, LIFSim, load_brain_data


def run_simtest() -> int:
    data = load_brain_data()
    if data is None:
        print("no data/ — run etl.py first", file=sys.stderr)
        return 1
    points, circuit = data
    sim = LIFSim(circuit, spike_bus=None)
    print(
        f"circuit: {sim.n} neurons | loom L/R: {len(sim.loom_left)}/{len(sim.loom_right)}"
        f" | GF: {len(sim.gf)} | DNa L/R: {len(sim.dna_l)}/{len(sim.dna_r)} | MDN: {len(sim.mdn)}"
        f" | DNp09: {len(sim.fwd)} | DNg11: {len(sim.groom)} | escW: {len(sim.escw)}"
        f" | ascend: {len(sim.ascend)} | sens: {len(sim.sens)}"
    )

    gf_spont = 0
    for _ in range(40):
        sim.step(100)
        if sim.consume_gf():
            gf_spont += 1
    pop_hz = sim.total_spikes / 4.0 / sim.n
    print(
        f"spontaneous 4s: pop {pop_hz:.2f} Hz/neuron, LC {sim.rate_loom:.1f} Hz, "
        f"DNa02 L/R {sim.rate_dna_l:.1f}/{sim.rate_dna_r:.1f} Hz, "
        f"MDN {sim.rate_mdn:.1f} Hz, GF spikes: {gf_spont}"
    )

    gf_latency_ms = -1
    gf_loom = 0
    for ms in range(400):
        sim.loom_l = 1.0
        sim.loom_r = 0.5
        sim.step(1)
        if sim.consume_gf():
            gf_loom += 1
            if gf_latency_ms < 0:
                gf_latency_ms = ms
    sim.loom_l = 0
    sim.loom_r = 0
    print(
        f"abrupt loom 0.4s: LC rate {sim.rate_loom:.1f} Hz, GF spikes {gf_loom}, first at {gf_latency_ms} ms"
    )

    walk_on = 0
    groom_on = 0
    samples = 0
    fwd_min = float("inf")
    fwd_max = 0.0
    for ms in range(20_000):
        sim.gait_drive = 0.5
        sim.gait_phase = (ms % 125) / 125
        sim.step(1)
        if ms % 10 == 0:
            samples += 1
            if sim.rate_fwd / 10 > 0.22:
                walk_on += 1
            if sim.rate_groom / 8 > 0.5:
                groom_on += 1
            fwd_min = min(fwd_min, sim.rate_fwd)
            fwd_max = max(fwd_max, sim.rate_fwd)
    print(
        f"behavior 20s: walk-drive on {100 * walk_on / samples:.0f}%, "
        f"groom-drive on {100 * groom_on / samples:.0f}%, "
        f"DNp09 {fwd_min:.1f}-{fwd_max:.1f} Hz, pop {sim.rate_pop:.1f} Hz"
    )

    sim.activity_scale = 1 - (1 - 0.55) * 0.35
    siesta_walk_on = 0
    siesta_samples = 0
    for ms in range(15_000):
        sim.step(1)
        if ms % 10 == 0:
            siesta_samples += 1
            if sim.rate_fwd / 10 > 0.22:
                siesta_walk_on += 1
    sim.activity_scale = 1
    siesta_pct = 100 * siesta_walk_on / siesta_samples
    print(f"siesta 15s (scale 0.84): walk-drive on {siesta_pct:.0f}%")

    gf_puff = 0
    for _ in range(1000):
        sim.air_puff = 1.0
        sim.step(1)
        if sim.consume_gf():
            gf_puff += 1
    sim.air_puff = 0
    print(f"air puff 1s: GF spikes {gf_puff}")

    for _ in range(500):
        sim.step(1)
        sim.consume_gf()
    diff0 = sim.rate_dna_l - sim.rate_dna_r
    for _ in range(1000):
        sim.loom_l = 0.30
        sim.loom_r = 0
        sim.step(1)
        sim.consume_gf()
    diff1 = sim.rate_dna_l - sim.rate_dna_r
    sim.loom_l = 0
    print(
        f"left-eye loom: DNa L-R rate diff {diff0:+.1f} -> {diff1:+.1f} Hz, LC {sim.rate_loom:.1f} Hz"
    )

    sim.stimulate(sim.gf, 0.5, 40)
    sim.step(60)
    gf_stim = sim.consume_gf()
    sim.stimulate(sim.groom, 0.25, 400)
    sim.step(400)
    groom_stim = sim.rate_groom
    sim.consume_gf()
    print(
        f"click probes: GF cluster -> spike {'yes' if gf_stim else 'NO'}, "
        f"DNg11 cluster -> groom rate {groom_stim:.0f} Hz"
    )

    passed = gf_spont == 0 and gf_loom > 0 and walk_on > 0 and gf_stim and siesta_pct > 3
    print(
        "PASS: GF silent at rest, fires on loom; locomotor drive fluctuates; stim works; siesta alive"
        if passed
        else "FAIL: tune weights/noise"
    )
    return 0 if passed else 1


def run_behavior_test() -> int:
    data = load_brain_data()
    if data is None:
        print("no data/ — run etl.py first", file=sys.stderr)
        return 1
    _, circuit = data
    bounds = (1512.0, 982.0)
    dt = 1.0 / 60.0
    failures = 0

    def scenario(name, stim, hold, check, describe, setup=None):
        nonlocal failures
        sim = LIFSim(circuit, spike_bus=None)
        builder = SignalBuilder()
        fly = Fly(at=(0, 0))
        fly.state = Fly.State.idle
        fly.speed = 0
        if setup:
            setup(fly)
        sim.step(400)
        sim.consume_gf()
        stim(sim)
        passed = False
        frames = int(hold / dt)
        while frames > 0:
            frames -= 1
            sim.step(int(round(dt * 1000)))
            s = builder.make(sim, dt)
            fly.update(dt, bounds, None, s)
            if check(fly):
                passed = True
                break
        if not passed:
            failures += 1
        print(f"{'PASS' if passed else 'FAIL'}  {name}: {describe(fly)}")

    scenario(
        "GF stim -> escape flight",
        stim=lambda sim: sim.stimulate(sim.gf, 0.5, 40),
        hold=0.5,
        check=lambda f: f.state == Fly.State.flying,
        describe=lambda f: f"state={f.state}",
    )
    scenario(
        "DNg11 stim -> grooming",
        stim=lambda sim: sim.stimulate(sim.groom, 0.25, 600),
        hold=1.5,
        check=lambda f: f.state == Fly.State.grooming,
        describe=lambda f: f"state={f.state}",
    )
    scenario(
        "DNp09 stim -> walks, speed rises (capped)",
        stim=lambda sim: sim.stimulate(sim.fwd, 0.25, 1200),
        hold=1.5,
        check=lambda f: f.state == Fly.State.walking and f.speed > 40 and f.speed < 100,
        describe=lambda f: f"state={f.state} speed={int(f.speed)}",
    )
    scenario(
        "MDN stim (from idle) -> backward walk",
        stim=lambda sim: sim.stimulate(sim.mdn, 0.3, 600),
        hold=1.2,
        check=lambda f: f.backward_timer > 0,
        describe=lambda f: f"backwardTimer={f.backward_timer:.2f}",
    )

    heading0 = 0.0

    def setup_turn(fly):
        nonlocal heading0
        fly.state = Fly.State.walking
        fly.speed = 30
        fly.heading = 0
        heading0 = 0

    scenario(
        "DNa-left stim -> left (CCW) turn while walking",
        stim=lambda sim: sim.stimulate(sim.dna_l, 0.3, 900),
        hold=1.4,
        setup=setup_turn,
        check=lambda f: f.heading - heading0 > 0.25,
        describe=lambda f: f"heading change {f.heading - heading0:+.2f} rad",
    )
    scenario(
        "moderate loom -> fear response (dart or escape)",
        stim=lambda sim: setattr(sim, "loom_l", 0.45) or setattr(sim, "loom_r", 0.45),
        hold=1.0,
        check=lambda f: (f.state == Fly.State.walking and f.speed > 100) or f.state == Fly.State.flying,
        describe=lambda f: f"state={f.state} speed={int(f.speed)}",
    )
    scenario(
        "tap near fly -> startle escape via sensory pathway",
        stim=lambda sim: sim.stimulate(sim.sens, 0.45, 150),
        hold=0.8,
        check=lambda f: f.state == Fly.State.flying,
        describe=lambda f: f"state={f.state}",
    )

    def body_check(name, run):
        nonlocal failures
        ok, detail = run()
        if not ok:
            failures += 1
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")

    walk_signals = BrainSignals(walk_drive=0.6)

    def ledge_attach():
        fly = Fly(at=(0, -55))
        fly.state = Fly.State.walking
        fly.speed = 30
        fly.heading = 0
        fly.terrain = [Ledge(y=-40, x0=-300, x1=300, id=1)]
        for _ in range(240):
            fly.update(dt, bounds, None, walk_signals)
            if fly.ledge is not None and abs(fly.pos_y + 40) < 8:
                return True, f"attached, y={int(fly.pos_y)}"
        return False, f"state={fly.state} y={int(fly.pos_y)} ledge={fly.ledge is not None}"

    body_check("ledge attach + follow window edge", ledge_attach)

    def window_closes():
        fly = Fly(at=(0, -40))
        fly.state = Fly.State.walking
        fly.speed = 25
        fly.heading = 0
        fly.terrain = [Ledge(y=-40, x0=-300, x1=300, id=1)]
        fly.ledge = fly.terrain[0]
        fly.terrain = []
        for _ in range(60):
            fly.update(dt, bounds, None, walk_signals)
            if fly.state == Fly.State.flying:
                return True, "took off"
        return False, f"state={fly.state}"

    body_check("window closes underfoot -> takeoff", window_closes)

    def sleep_wake():
        fly = Fly(at=(0, 0))
        fly.state = Fly.State.idle
        s = BrainSignals(sleep=True)
        for _ in range(60):
            fly.update(dt, bounds, None, s)
        if fly.state != Fly.State.sleeping:
            return False, f"no sleep: {fly.state}"
        s.sleep = False
        fly.update(dt, bounds, None, s)
        return fly.state == Fly.State.grooming, f"woke to {fly.state}"

    body_check("sleep signal -> sleeping; wake -> grooming", sleep_wake)

    def thermal():
        fly = Fly(at=(0, 0))
        fly.state = Fly.State.walking
        fly.speed = 20
        fly.heading = 0
        cool = BrainSignals(walk_drive=0.6, tempo=1.0)
        for _ in range(120):
            fly.update(dt, bounds, None, cool)
        cool_speed = fly.speed
        hot = BrainSignals(walk_drive=0.6, tempo=1.5)
        for _ in range(120):
            fly.update(dt, bounds, None, hot)
        hot_speed = fly.speed
        return (
            fly.state == Fly.State.walking and hot_speed > cool_speed + 10,
            f"cool {int(cool_speed)} -> hot {int(hot_speed)} pt/s",
        )

    body_check("thermal tempo scales walking speed", thermal)

    def flight_alt():
        def flight(escape, effort):
            fly = Fly(at=(0, 0))
            fly.state = Fly.State.idle
            fly.start_flight(bounds, escape=escape, effort=effort)
            max_alt = 0.0
            max_scale = 0.0
            frames = 0
            while fly.state == Fly.State.flying and frames < 400:
                frames += 1
                fly.update(dt, bounds, None, BrainSignals())
                max_alt = max(max_alt, fly.alt)
                max_scale = max(max_scale, fly.node.scale.x)
            return max_alt, max_scale

        esc = flight(True, None)
        casual = flight(False, 0.45)
        ok = (
            esc[0] > casual[0] + 0.15
            and esc[1] > FLY_SCALE * 1.5
            and abs(esc[1] - FLY_SCALE * (1 + 0.8 * esc[0])) < 0.15
        )
        return ok, (
            f"escape alt {esc[0]:.2f} scale {esc[1]:.2f} | casual alt {casual[0]:.2f} scale {casual[1]:.2f}"
        )

    body_check("flight: altitude drives scale; escape flies higher than casual", flight_alt)

    def wings_beat():
        fly = Fly(at=(0, 0))
        fly.state = Fly.State.idle
        fly.start_flight(bounds, effort=0.8)
        lo, hi = float("inf"), -float("inf")
        for _ in range(30):
            if fly.state != Fly.State.flying:
                break
            fly.update(dt, bounds, None, BrainSignals())
            z = fly.model.folded_wings.child_nodes[0].euler_angles.z
            lo, hi = min(lo, z), max(hi, z)
        return hi - lo > 0.25, f"wing sweep {hi - lo:.2f} rad over 0.5 s"

    body_check("flight: wings actually beat", wings_beat)

    def midflight_effort():
        fly = Fly(at=(0, 0))
        fly.state = Fly.State.idle
        fly.start_flight(bounds, effort=0.5)
        calm = BrainSignals()
        for _ in range(12):
            fly.update(dt, bounds, None, calm)
        calm_effort = fly.effort_current
        hot = BrainSignals(wing_drive=1.0, arousal=0.6)
        for _ in range(12):
            if fly.state != Fly.State.flying:
                break
            fly.update(dt, bounds, None, hot)
        hot_effort = fly.effort_current
        return (
            fly.state == Fly.State.flying and hot_effort > calm_effort + 0.2,
            f"effort {calm_effort:.2f} -> {hot_effort:.2f}",
        )

    body_check("escape-DN activity mid-flight raises wing-beat effort", midflight_effort)

    def threat_wings():
        fly = Fly(at=(0, 0))
        fly.state = Fly.State.walking
        fly.speed = 20
        fly.dart_cooldown = 99
        threat = BrainSignals(wing_drive=0.9, walk_drive=0.4)
        for _ in range(40):
            fly.update(dt, bounds, None, threat)
        x = fly.model.folded_wings.child_nodes[0].euler_angles.x
        return (
            fly.state != Fly.State.flying and fly.wing_raise > 0.6 and x < -0.2,
            f"raise {fly.wing_raise:.2f}, wing tilt {x:.2f} rad",
        )

    body_check("threat while grounded raises the wings (no takeoff)", threat_wings)

    def landing_smooth():
        fly = Fly(at=(0, 0))
        fly.state = Fly.State.idle
        fly.start_flight(bounds, escape=True)
        prev_scale = fly.node.scale.x
        prev_z = fly.node.position.z
        max_ds = 0.0
        max_dz = 0.0
        post = 20
        frames = 0
        landed = False
        while post > 0 and frames < 600:
            frames += 1
            fly.update(dt, bounds, None, BrainSignals())
            max_ds = max(max_ds, abs(fly.node.scale.x - prev_scale))
            max_dz = max(max_dz, abs(fly.node.position.z - prev_z))
            prev_scale = fly.node.scale.x
            prev_z = fly.node.position.z
            if fly.state != Fly.State.flying:
                landed = True
                post -= 1
        return (
            landed and max_ds < 0.2 and max_dz < 25,
            f"landed={'yes' if landed else 'NO'}, max per-frame Δscale {max_ds:.2f}, Δz {max_dz:.1f}",
        )

    body_check("landing is smooth: no scale/height snap at touchdown", landing_smooth)

    def circadian():
        night = circadian_activity(3)
        dawn = circadian_activity(9)
        siesta = circadian_activity(14)
        dusk = circadian_activity(18)
        ok = night < 0.4 and dawn > 0.9 and siesta < 0.7 and siesta > 0.3 and dusk > 0.9
        return ok, f"3h {night:.2f}, 9h {dawn:.2f}, 14h {siesta:.2f}, 18h {dusk:.2f}"

    body_check("circadian curve: siesta + night dips, dawn/dusk peaks", circadian)

    print("ALL BEHAVIOR TESTS PASS" if failures == 0 else f"{failures} FAILURES")
    return 0 if failures == 0 else 1
