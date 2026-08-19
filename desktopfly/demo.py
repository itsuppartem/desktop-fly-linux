"""Record a staged GIF: cursor loom, escape, brain click. Not the host desktop."""

from __future__ import annotations

import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pyglet
from pyglet import gl, shapes, text
from pyglet.math import Mat4, Vec3 as PVec3

from .coordinator import Coordinator
from .fly import Fly
from .render_brain import BrainView
from .render_fly import begin_3d, end_3d
from .sim import SpikeBus, load_brain_data, LIFSim

WIN_W, WIN_H = 960, 500
DESK_X, DESK_Y = 8, 44
DESK_W, DESK_H = 572, 448
BRAIN_X, BRAIN_Y = 590, 52
BRAIN_W, BRAIN_H = 344, 360
PX = 2.45
ORTHO = DESK_H / (2.0 * PX)
FPS_GIF = 16
DURATION = 11.5


def _scene_to_desk(x: float, y: float) -> tuple[float, float]:
    return (DESK_X + DESK_W / 2 + x * PX, DESK_Y + DESK_H / 2 + y * PX)


def _pointer(x: float, y: float, clicking: bool, batch) -> list:
    keep = []
    fill = (255, 214, 64) if clicking else (255, 255, 255)
    edge = (20, 18, 16)
    keep.append(shapes.Triangle(x, y, x - 2, y - 20, x + 14, y - 14, color=edge, batch=batch))
    keep.append(shapes.Triangle(x, y, x, y - 17, x + 11, y - 12, color=fill, batch=batch))
    if clicking:
        keep.append(shapes.Circle(x + 4, y - 8, 16, color=(255, 230, 90), batch=batch))
        keep[-1].opacity = 90
    return keep


def run_demo_gif(out: Path | None = None) -> int:
    random.seed(7)
    root = Path(__file__).resolve().parent.parent
    out = out or (root / "assets" / "demo.gif")
    out.parent.mkdir(parents=True, exist_ok=True)

    data = load_brain_data()
    if data is None:
        print("no data/ — run etl.py first", file=sys.stderr)
        return 1
    points, circuit = data
    spike_bus = SpikeBus()
    sim = LIFSim(circuit, spike_bus)
    bounds = (DESK_W / PX, DESK_H / PX)
    coord = Coordinator(bounds, sim)
    coord.update(0.0)
    fly = coord.flies[0]
    fly.pos_x, fly.pos_y = -18.0, 4.0
    fly.heading = 0.35
    fly.state = Fly.State.walking
    fly.speed = 28.0
    fly.state_timer = 30.0
    coord.set_ambient(0.0, False, 1.0, 1.0)

    cfg = gl.Config(double_buffer=True, alpha_size=8, depth_size=24)
    win = pyglet.window.Window(
        WIN_W, WIN_H, caption="Desktop Fly demo", config=cfg, visible=True
    )
    win.set_vsync(False)
    win.set_mouse_visible(False)
    brain = BrainView(points, sim, BRAIN_X, BRAIN_Y, BRAIN_W, BRAIN_H)
    caption = text.Label(
        "",
        font_name="DejaVu Sans",
        font_size=11,
        x=14,
        y=14,
        color=(240, 236, 228, 255),
    )
    credit = text.Label(
        "Linux port of https://github.com/DenisSergeevitch/desktop-fly",
        font_name="DejaVu Sans",
        font_size=8,
        x=14,
        y=WIN_H - 16,
        color=(180, 176, 168, 255),
    )
    brain_title = text.Label(
        "FlyWire v783  —  click to stimulate",
        font_name="DejaVu Sans",
        font_size=9,
        x=BRAIN_X + 8,
        y=BRAIN_Y + BRAIN_H + 8,
        color=(210, 214, 220, 255),
    )

    t_acc = [0.0]
    capture_acc = [0.0]
    frames_dir = Path(tempfile.mkdtemp(prefix="desktop-fly-demo-"))
    frame_i = [0]
    clicked = [False]
    dive_from = [None]
    keep_shapes: list = []
    escaped_once = [False]

    def gf_click_xy() -> tuple[float, float]:
        if not sim.gf:
            return (BRAIN_X + BRAIN_W * 0.5, BRAIN_Y + BRAIN_H * 0.55)
        i = int(sim.gf[0])
        p = brain._project(sim.positions[i : i + 1])[0]
        return (BRAIN_X + float(p[0]), BRAIN_Y + float(p[1]))

    def cursor_for_time(t: float, fly: Fly) -> tuple[float, float, bool, str, str]:
        """Return scene_or_none marker: ('desk', sx, sy) or ('brain', px, py)."""
        if t < 2.1:
            sx, sy = fly.pos_x + 72, fly.pos_y + 38
            return ("desk", sx, sy, False, "The fly walks. Cursor stays away.")
        if t < 4.0:
            if dive_from[0] is None:
                dive_from[0] = (fly.pos_x + 78, fly.pos_y + 42)
            k = min(1.0, (t - 2.1) / 1.7)
            k = k * k
            sx = dive_from[0][0] + (fly.pos_x - dive_from[0][0]) * k
            sy = dive_from[0][1] + (fly.pos_y - dive_from[0][1]) * k
            return ("desk", sx, sy, False, "Cursor lunges in. Looming hits LC4 / LPLC2.")
        if t < 6.6:
            sx = fly.pos_x + 22
            sy = fly.pos_y + 16
            msg = "Escape: Giant Fiber spiked, the fly takes off."
            if fly.state == Fly.State.flying:
                escaped_once[0] = True
                msg = "It flees the cursor — same Giant Fiber circuit as a real fly."
            return ("desk", sx, sy, False, msg)
        gx, gy = gf_click_xy()
        if t < 8.0:
            # lerp from last desk pixel toward the GF
            k = min(1.0, (t - 6.6) / 1.4)
            dx, dy = _scene_to_desk(fly.pos_x + 22, fly.pos_y + 16)
            px = dx + (gx - dx) * k
            py = dy + (gy - dy) * k
            return ("brain", px, py, False, "Cursor moves to the brain window.")
        clicking = t < 8.25
        if clicking and not clicked[0]:
            brain.click(gx, gy)
            clicked[0] = True
        return ("brain", gx, gy, clicking, "Click the Giant Fiber. The network decides the rest.")

    @win.event
    def on_draw() -> None:
        nonlocal keep_shapes
        gl.glClearColor(0.10, 0.10, 0.11, 1)
        win.clear()

        gl.glEnable(gl.GL_SCISSOR_TEST)
        gl.glScissor(DESK_X, DESK_Y, DESK_W, DESK_H)
        gl.glViewport(DESK_X, DESK_Y, DESK_W, DESK_H)
        gl.glClearColor(0.78, 0.76, 0.72, 1)
        gl.glClear(gl.GL_COLOR_BUFFER_BIT | gl.GL_DEPTH_BUFFER_BIT)
        rnd = begin_3d(win, False, ortho_half=ORTHO, aspect=DESK_W / float(DESK_H))
        if rnd is not None:
            for f in coord.flies:
                origin = Mat4.from_translation(PVec3(f.pos_x, f.pos_y, 0.0))
                rnd.draw_fly(f, origin)
            end_3d()
        gl.glDisable(gl.GL_SCISSOR_TEST)
        gl.glViewport(0, 0, WIN_W, WIN_H)
        win.projection = Mat4.orthogonal_projection(0, WIN_W, 0, WIN_H, -255, 255)
        win.view = Mat4()

        brain.blit()
        credit.draw()
        brain_title.draw()
        caption.draw()

        t = t_acc[0]
        kind, a, b, clicking, msg = cursor_for_time(t, coord.flies[0] if coord.flies else fly)
        caption.text = msg
        batch = shapes.Batch()
        if kind == "desk":
            px, py = _scene_to_desk(a, b)
        else:
            px, py = a, b
        keep_shapes = _pointer(px, py, clicking, batch)
        batch.draw()

        if capture_acc[0] >= 1.0 / FPS_GIF:
            capture_acc[0] -= 1.0 / FPS_GIF
            path = frames_dir / f"{frame_i[0]:04d}.png"
            pyglet.image.get_buffer_manager().get_color_buffer().save(str(path))
            frame_i[0] += 1

    def tick(dt: float) -> None:
        dt = min(0.05, dt)
        t_acc[0] += dt
        capture_acc[0] += dt
        fly = coord.flies[0]
        kind, a, b, clicking, _msg = cursor_for_time(t_acc[0], fly)
        if kind == "desk":
            coord.set_mouse((a, b))
        else:
            coord.set_mouse(None)
        if t_acc[0] > 4.4 and fly.state != Fly.State.flying and not escaped_once[0]:
            coord.escape_test()
        coord.update(dt)
        brain.tick(dt)
        if t_acc[0] >= DURATION:
            pyglet.app.exit()

    pyglet.clock.schedule_interval(tick, 1 / 60.0)
    pyglet.app.run(interval=1 / 60.0)
    win.close()

    n = frame_i[0]
    if n < 8:
        print(f"demo: too few frames ({n})", file=sys.stderr)
        shutil.rmtree(frames_dir, ignore_errors=True)
        return 1

    pal = frames_dir / "palette.png"
    pattern = str(frames_dir / "%04d.png")
    vf_pal = "scale=720:-1:flags=lanczos,palettegen=max_colors=160:stats_mode=full"
    r1 = subprocess.run(
        ["ffmpeg", "-y", "-framerate", str(FPS_GIF), "-i", pattern, "-vf", vf_pal, str(pal)],
        capture_output=True,
        text=True,
    )
    if r1.returncode != 0:
        print(r1.stderr[-1500:], file=sys.stderr)
        shutil.rmtree(frames_dir, ignore_errors=True)
        return 1
    r2 = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-framerate",
            str(FPS_GIF),
            "-i",
            pattern,
            "-i",
            str(pal),
            "-filter_complex",
            "[0:v]scale=720:-1:flags=lanczos[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=3",
            "-loop",
            "0",
            str(out),
        ],
        capture_output=True,
        text=True,
    )
    shutil.rmtree(frames_dir, ignore_errors=True)
    if r2.returncode != 0:
        print(r2.stderr[-1500:], file=sys.stderr)
        return 1
    print(f"wrote {out} ({out.stat().st_size // 1024} KB, {n} frames)", file=sys.stderr)
    return 0
