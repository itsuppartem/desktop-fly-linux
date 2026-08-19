"""Live overlay + brain window."""

from __future__ import annotations

import math
import sys

import pyglet
from pyglet import gl, shapes, text
from pyglet.window import FPSDisplay, key

from .coordinator import Coordinator
from .environment import (
    WindowSense,
    circadian_activity,
    cpu_celsius,
    current_hour,
    global_pointer,
    thermal_tempo,
    user_idle_seconds,
)
from .fly import clampf
from .overlay import configure_overlay_window
from .render_brain import BrainView
from pyglet.math import Mat4, Vec3 as PVec3

from .render_fly import begin_3d, draw_fly_2d, end_3d
from .sim import LIFSim, SpikeBus, load_brain_data

OVERLAY_SIZE = 160


class OverlayWindow(pyglet.window.Window):
    def __init__(self, coord: Coordinator, screen_w: int, screen_h: int, overlay: bool) -> None:
        display = pyglet.canvas.get_display()
        screen = display.get_default_screen()
        cfg = gl.Config(double_buffer=True, alpha_size=8, depth_size=24)
        self.overlay_mode = overlay
        self.screen_w = screen_w
        self.screen_h = screen_h
        self._win_x = 0
        self._win_y = 0
        if overlay:
            w = h = OVERLAY_SIZE
            style = pyglet.window.Window.WINDOW_STYLE_OVERLAY
        else:
            w, h = 960, 640
            style = pyglet.window.Window.WINDOW_STYLE_DEFAULT
        try:
            super().__init__(
                width=w,
                height=h,
                caption="Desktop Fly",
                style=style,
                config=cfg,
                screen=screen,
            )
        except Exception:
            super().__init__(width=w, height=h, caption="Desktop Fly")
        self.coord = coord
        self.set_caption("Desktop Fly")
        self.set_mouse_visible(True)
        self.set_vsync(False)
        self._keep: list = []
        self._batch = shapes.Batch()
        self.draw_count = 0
        self.hovering = False
        self.hover_scene: tuple[float, float] | None = None

    def _local_to_scene(self, x: float, y: float) -> tuple[float, float]:
        scene_x = (self._win_x + x) - self.screen_w / 2
        scene_y = self.screen_h / 2 - (self._win_y + self.height - y)
        return (scene_x, scene_y)

    def _note_mouse(self, x: float, y: float) -> tuple[float, float]:
        p = self._local_to_scene(x, y)
        self.hovering = True
        self.hover_scene = p
        self.coord.set_mouse(p)
        return p

    def track_fly(self) -> None:
        if not self.overlay_mode or not self.coord.flies:
            return
        fly = self.coord.flies[0]
        sx = self.screen_w / 2 + fly.pos_x
        sy_top = self.screen_h / 2 - fly.pos_y
        wx = int(sx - self.width / 2)
        wy = int(sy_top - self.height / 2)
        wx = int(clampf(wx, 0, max(0, self.screen_w - self.width)))
        wy = int(clampf(wy, 0, max(0, self.screen_h - self.height)))
        if abs(wx - self._win_x) > 1 or abs(wy - self._win_y) > 1:
            self._win_x, self._win_y = wx, wy
            try:
                self.set_location(wx, wy)
            except Exception:
                pass

    def on_draw(self) -> None:
        if self.overlay_mode:
            gl.glClearColor(0, 0, 0, 0)
        else:
            gl.glClearColor(0.96, 0.96, 0.97, 1)
        self.clear()
        rnd = begin_3d(self, self.overlay_mode)
        flies = self.coord.flies
        if rnd is not None and flies:
            f0 = flies[0]
            for fly in flies:
                dx = fly.pos_x - f0.pos_x
                dy = fly.pos_y - f0.pos_y
                if fly is not f0 and dx * dx + dy * dy > 90 * 90:
                    continue
                origin = Mat4.from_translation(PVec3(dx * 0.4, dy * 0.4, 0.0))
                rnd.draw_fly(fly, origin)
            end_3d()
            self.projection = Mat4.orthogonal_projection(0, self.width, 0, self.height, -255, 255)
            self.view = Mat4()
        else:
            batch = shapes.Batch()
            keep: list = []
            if self.overlay_mode:
                ox = self.screen_w / 2 - self._win_x
                oy = self._win_y + self.height - self.screen_h / 2
            else:
                ox = self.width / 2
                oy = self.height / 2
                keep.append(
                    shapes.Rectangle(0, 0, self.width, self.height, color=(245, 245, 247), batch=batch)
                )
            for fly in flies:
                keep.extend(draw_fly_2d(fly, ox, oy, batch))
            batch.draw()
            self._keep = keep
        self.draw_count += 1

    def on_key_press(self, symbol, modifiers) -> None:
        if symbol in (key.Q, key.ESCAPE):
            pyglet.app.exit()
        elif symbol == key.P:
            self.coord.paused = not self.coord.paused
        elif symbol == key.E:
            self.coord.escape_test()
        elif symbol == key.A:
            self.coord.add_fly()
        elif symbol == key.R:
            self.coord.remove_fly()
        elif symbol == key.S:
            self.coord.scare_all()

    def on_mouse_motion(self, x, y, dx, dy) -> None:
        self._note_mouse(x, y)

    def on_mouse_drag(self, x, y, dx, dy, buttons, modifiers) -> None:
        self._note_mouse(x, y)

    def on_mouse_enter(self, x, y) -> None:
        self._note_mouse(x, y)

    def on_mouse_leave(self, x, y) -> None:
        self.hovering = False
        self.hover_scene = None
        self.coord.set_mouse(None)

    def on_mouse_press(self, x, y, button, modifiers) -> None:
        p = self._note_mouse(x, y)
        self.coord.inject_tap(p)


class BrainWindow(pyglet.window.Window):
    def __init__(self, coord: Coordinator, brain: BrainView, info: str) -> None:
        super().__init__(width=360, height=420, caption="Fly Brain — FlyWire v783")
        self.coord = coord
        self.brain = brain
        self.info = info
        self.set_vsync(False)
        self._fps_disp = FPSDisplay(self)
        self._help = text.Label(
            "P pause   E escape   A add   R remove   S scare   Q quit",
            font_size=8,
            x=10,
            y=8,
            color=(200, 210, 220, 255),
        )
        self._info = text.Label(
            "after DenisSergeevitch/desktop-fly  ·  " + info,
            font_size=8,
            x=10,
            y=self.height - 14,
            color=(160, 170, 180, 255),
        )
        self._title = text.Label(
            "FlyWire v783  (click = stimulate)",
            font_size=9,
            x=16,
            y=28 + 360 - 16,
            color=(230, 230, 240, 255),
        )
        self._hint = text.Label(
            "",
            font_size=10,
            x=self.width / 2,
            y=40,
            anchor_x="center",
            color=(255, 245, 200, 255),
        )
        self._temp = text.Label(
            "",
            font_size=9,
            x=10,
            y=24,
            color=(255, 210, 140, 255),
        )

    def on_draw(self) -> None:
        self.projection = Mat4.orthogonal_projection(0, self.width, 0, self.height, -255, 255)
        self.view = Mat4()
        gl.glClearColor(0.03, 0.035, 0.06, 1)
        self.clear()
        self.brain.blit()
        self._hint.text = self.brain.label
        cpu = cpu_celsius()
        tempo = self.coord.tempo
        if cpu is None:
            self._temp.text = f"CPU: no sensor  ·  walk speed x{tempo:.2f}"
        else:
            self._temp.text = f"CPU {cpu:.0f} C  ·  walk speed x{tempo:.2f}"
        self._title.draw()
        self._help.draw()
        self._info.draw()
        self._hint.draw()
        self._temp.draw()
        self._fps_disp.draw()

    def on_mouse_press(self, x, y, button, modifiers) -> None:
        self.brain.click(x, y)

    def on_mouse_enter(self, x, y) -> None:
        self.brain.hover(True)

    def on_mouse_leave(self, x, y) -> None:
        self.brain.hover(False)

    def on_key_press(self, symbol, modifiers) -> None:
        if symbol in (key.Q, key.ESCAPE):
            pyglet.app.exit()
        elif symbol == key.P:
            self.coord.paused = not self.coord.paused
        elif symbol == key.E:
            self.coord.escape_test()
        elif symbol == key.A:
            self.coord.add_fly()
        elif symbol == key.R:
            self.coord.remove_fly()
        elif symbol == key.B:
            self.set_visible(not self.visible)
        elif symbol == key.S:
            self.coord.scare_all()


def run_app(overlay: bool = True) -> int:
    data = load_brain_data()
    display = pyglet.canvas.get_display()
    screen = display.get_default_screen()
    sw, sh = screen.width, screen.height

    spike_bus = SpikeBus()
    sim = None
    points = None
    info = "no data — run etl.py"
    if data is not None:
        points, circuit = data
        sim = LIFSim(circuit, spike_bus)
        info = (
            f"FlyWire v783 · {len(points.points)} somas · "
            f"circuit {len(circuit.neurons)}n/{len(circuit.edges)}e"
        )

    bounds = (float(sw), float(sh)) if overlay else (960.0, 640.0)
    coord = Coordinator(bounds, sim)
    overlay_win = OverlayWindow(coord, int(bounds[0]), int(bounds[1]), overlay)

    if overlay:
        overlay_win.track_fly()
        configure_overlay_window(overlay_win, click_through=False)
        pyglet.clock.schedule_once(
            lambda _dt: configure_overlay_window(overlay_win, click_through=False), 0.4
        )

    brain_view = None
    if sim is not None and points is not None:
        brain_view = BrainView(points, sim, 8, 28, 344, 360)
        BrainWindow(coord, brain_view, info)

    sense = WindowSense()
    typing = 0.0
    import time as _time
    fps_t = [_time.perf_counter()]

    last_x11 = [None]

    def tick(dt: float) -> None:
        nonlocal typing
        if overlay_win.hovering and overlay_win.hover_scene is not None:
            mouse = overlay_win.hover_scene
            clicked = False
        else:
            mouse, clicked = global_pointer(sw, sh)
            if mouse == last_x11[0]:
                mouse = None
            else:
                last_x11[0] = mouse
        if mouse is not None:
            coord.set_mouse(mouse)
        if clicked and mouse is not None:
            coord.inject_tap(mouse)
        coord.update(dt)
        if overlay:
            overlay_win.track_fly()
        if brain_view is not None:
            brain_view.tick(dt)

    last_tempo = [thermal_tempo()]

    def senses(_dt: float) -> None:
        nonlocal typing
        idle = user_idle_seconds()
        hour = current_hour()
        typing += ((1.0 if idle < 0.6 else 0.0) - typing) * 0.15
        sleepy = (idle > 600 and (hour >= 22 or hour < 6)) or idle > 1800
        tempo = thermal_tempo()
        if abs(tempo - last_tempo[0]) > 0.01:
            cpu = cpu_celsius()
            src = f"{cpu:.0f} C" if cpu is not None else "?"
            print(f"CPU {src} -> fly walk speed x{tempo:.2f}", file=sys.stderr)
            last_tempo[0] = tempo
        coord.set_ambient(typing, sleepy, tempo, circadian_activity(hour))

    def windows(_dt: float) -> None:
        snap = sense.poll(sw, sh)
        coord.set_terrain(snap.ledges)
        fly_pos = coord.fly_position()
        for center, size in snap.new_windows:
            d = math.hypot(center[0] - fly_pos[0], center[1] - fly_pos[1])
            strength = clampf(1 - d / 480, 0, 1) * 0.75
            if strength > 0.08:
                coord.inject_window_loom(strength, center)

    pyglet.clock.schedule_interval(tick, 1 / 60.0)
    pyglet.clock.schedule_interval(senses, 1.0)
    pyglet.clock.schedule_interval(windows, 0.7)

    def _fps(_dt: float) -> None:
        now = _time.perf_counter()
        dt = max(1e-6, now - fps_t[0])
        fps_t[0] = now
        n = overlay_win.draw_count
        overlay_win.draw_count = 0
        print(f"fps: {n / dt:.0f}", file=sys.stderr)

    pyglet.clock.schedule_interval(_fps, 2.0)
    print("Linux port of https://github.com/DenisSergeevitch/desktop-fly", file=sys.stderr)
    print(info, file=sys.stderr)
    _t0 = thermal_tempo()
    _cpu = cpu_celsius()
    if _cpu is None:
        print("CPU sensor not found; fly walks at the default tempo", file=sys.stderr)
    else:
        print(
            f"CPU {_cpu:.0f} C -> fly walk speed x{_t0:.2f} "
            "(hotter silicon, faster fly)",
            file=sys.stderr,
        )
    print("controls: P pause · E escape test · A/R add/remove fly · S scare · Q quit", file=sys.stderr)
    print("click the brain window to stimulate a region", file=sys.stderr)
    pyglet.app.run(interval=1 / 60.0)
    return 0
