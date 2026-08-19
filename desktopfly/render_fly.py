"""3D fruit-fly drawing for the Linux port of DesktopFly.

Camera sits a little behind and above, so the body reads as volume
(not a flat stamp). Geometry follows the original SceneKit model:
https://github.com/DenisSergeevitch/desktop-fly  (FlyModel.swift)
Local frame: +Y forward, +Z up.
"""

from __future__ import annotations

import math
import sys

from pyglet import gl, shapes
from pyglet.graphics.shader import Shader, ShaderProgram
from pyglet.math import Mat4, Vec3 as PVec3

from .fly import FLY_SCALE, Fly

# SceneKit units → overlay. Keep the fly small on the desk (original is ~50 px).
VISUAL_SCALE = 1.0
# Half-height of the top-down view, in fly units. Larger = smaller fly on screen.
ORTHO_HALF = 105.0

VERT = """#version 330 core
in vec3 position;
in vec3 normals;

uniform WindowBlock
{
    mat4 projection;
    mat4 view;
} window;

uniform mat4 model;
uniform vec4 base_color;
uniform float shininess;
uniform float stripe;
uniform float wingish;

out vec3 v_normal;
out vec3 v_world;
out vec3 v_obj;
out vec4 v_color;
out float v_stripe;
out float v_wing;
out float v_shine;

void main()
{
    vec4 world = model * vec4(position, 1.0);
    v_world = world.xyz;
    v_obj = position;
    mat3 nmat = transpose(inverse(mat3(model)));
    v_normal = nmat * normals;
    v_color = base_color;
    v_stripe = stripe;
    v_wing = wingish;
    v_shine = shininess;
    gl_Position = window.projection * window.view * world;
}
"""

FRAG = """#version 330 core
in vec3 v_normal;
in vec3 v_world;
in vec3 v_obj;
in vec4 v_color;
in float v_stripe;
in float v_wing;
in float v_shine;

uniform vec3 u_eye;
uniform vec3 u_light;
uniform float opacity;

out vec4 final_colors;

void main()
{
    vec3 N = normalize(v_normal);
    vec3 V = normalize(u_eye - v_world);
    vec3 L = normalize(u_light);
    if (!gl_FrontFacing) {
        N = -N;
    }

    vec3 albedo = v_color.rgb;
    if (v_stripe > 0.5) {
        float y = v_obj.y;
        float band = 0.5 + 0.5 * sin(y * 14.0 + 0.4);
        band = smoothstep(0.38, 0.62, band);
        vec3 honey = vec3(0.78, 0.58, 0.32);
        vec3 choc = vec3(0.20, 0.12, 0.07);
        albedo = mix(choc, honey, band);
        albedo *= 0.92 + 0.08 * v_obj.z;
    }

    if (v_wing > 0.5) {
        float vein = min(abs(v_obj.x) * 4.4, 1.0);
        float mid = smoothstep(0.0, 0.12, abs(v_obj.x));
        albedo = mix(vec3(0.55, 0.58, 0.62), vec3(0.93, 0.96, 1.00), mid * vein);
    }

    float ndl = max(dot(N, L), 0.0);
    vec3 H = normalize(L + V);
    float spec = pow(max(dot(N, H), 0.0), max(v_shine, 1.0));
    float rim = pow(1.0 - max(dot(N, V), 0.0), 2.4);
    float wrap = ndl * 0.72 + 0.28;
    vec3 amb = vec3(0.22, 0.20, 0.18);
    vec3 key = vec3(1.00, 0.96, 0.90) * wrap;
    vec3 fill = vec3(0.28, 0.34, 0.42) * (0.35 + 0.65 * max(dot(N, vec3(-0.3, 0.2, 0.4)), 0.0));
    vec3 color = albedo * (amb + key + fill);
    color += vec3(1.0, 0.97, 0.92) * spec * (0.12 + 0.55 * min(v_shine / 80.0, 1.0));
    color += vec3(0.55, 0.70, 0.85) * rim * 0.22;
    if (v_wing > 0.5) {
        color += vec3(0.35, 0.75, 0.85) * rim * 0.45;
    }
    float a = v_color.a * opacity;
    final_colors = vec4(color, a);
}
"""


def _T(x: float, y: float, z: float) -> Mat4:
    return Mat4.from_translation(PVec3(x, y, z))


def _S(x: float, y: float, z: float) -> Mat4:
    return Mat4.from_scale(PVec3(x, y, z))


def _Rx(a: float) -> Mat4:
    return Mat4.from_rotation(a, PVec3(1.0, 0.0, 0.0))


def _Ry(a: float) -> Mat4:
    return Mat4.from_rotation(a, PVec3(0.0, 1.0, 0.0))


def _Rz(a: float) -> Mat4:
    return Mat4.from_rotation(a, PVec3(0.0, 0.0, 1.0))


def _mul(*mats: Mat4) -> Mat4:
    out = mats[0]
    for m in mats[1:]:
        out = out @ m
    return out


def _uv_sphere(rings: int, segs: int) -> tuple[list[float], list[float], list[int]]:
    pos: list[float] = []
    nrm: list[float] = []
    for i in range(rings + 1):
        v = i / rings
        phi = v * math.pi
        sp, cp = math.sin(phi), math.cos(phi)
        for j in range(segs + 1):
            u = j / segs
            th = u * 2.0 * math.pi
            x = sp * math.cos(th)
            y = sp * math.sin(th)
            z = cp
            pos.extend((x, y, z))
            nrm.extend((x, y, z))
    idx: list[int] = []
    cols = segs + 1
    for i in range(rings):
        for j in range(segs):
            a = i * cols + j
            b = a + cols
            idx.extend((a, b, a + 1, a + 1, b, b + 1))
    return pos, nrm, idx


def _capsule(radius: float, length: float, segs: int = 8, rings: int = 5) -> tuple[list[float], list[float], list[int]]:
    """Capsule along +X from 0 to length (SceneKit femur layout)."""
    pos: list[float] = []
    nrm: list[float] = []
    idx: list[int] = []

    def add_hemisphere(center_x: float, toward: float) -> int:
        base = len(pos) // 3
        for i in range(rings + 1):
            v = i / rings
            phi = v * (math.pi * 0.5)
            sp, cp = math.sin(phi), math.cos(phi)
            for j in range(segs + 1):
                th = j / segs * 2.0 * math.pi
                nx = toward * cp
                ny = sp * math.cos(th)
                nz = sp * math.sin(th)
                pos.extend((center_x + nx * radius, ny * radius, nz * radius))
                nrm.extend((nx, ny, nz))
        cols = segs + 1
        for i in range(rings):
            for j in range(segs):
                a = base + i * cols + j
                b = a + cols
                if toward > 0:
                    idx.extend((a, a + 1, b, a + 1, b + 1, b))
                else:
                    idx.extend((a, b, a + 1, a + 1, b, b + 1))
        return base

    add_hemisphere(0.0, -1.0)
    add_hemisphere(length, 1.0)

    # cylinder
    base = len(pos) // 3
    for i in range(2):
        x = 0.0 if i == 0 else length
        for j in range(segs + 1):
            th = j / segs * 2.0 * math.pi
            ny, nz = math.cos(th), math.sin(th)
            pos.extend((x, ny * radius, nz * radius))
            nrm.extend((0.0, ny, nz))
    for j in range(segs):
        a = base + j
        b = a + segs + 1
        idx.extend((a, b, a + 1, a + 1, b, b + 1))
    return pos, nrm, idx


def _cone(r0: float, r1: float, height: float, segs: int = 10) -> tuple[list[float], list[float], list[int]]:
    """Cone along +Y from 0 to height."""
    pos: list[float] = [0.0, 0.0, 0.0, 0.0, height, 0.0]
    nrm: list[float] = [0.0, -1.0, 0.0, 0.0, 1.0, 0.0]
    ring0 = 2
    for j in range(segs + 1):
        th = j / segs * 2.0 * math.pi
        c, s = math.cos(th), math.sin(th)
        pos.extend((c * r0, 0.0, s * r0))
        nrm.extend((c, 0.15, s))
    ring1 = len(pos) // 3
    for j in range(segs + 1):
        th = j / segs * 2.0 * math.pi
        c, s = math.cos(th), math.sin(th)
        pos.extend((c * r1, height, s * r1))
        nrm.extend((c, 0.35, s))
    idx: list[int] = []
    for j in range(segs):
        a, b = ring0 + j, ring0 + j + 1
        c, d = ring1 + j, ring1 + j + 1
        idx.extend((a, c, b, b, c, d))
        idx.extend((0, b, a))
        idx.extend((1, c, d))
    return pos, nrm, idx


def _disc(rx: float, ry: float, segs: int = 20) -> tuple[list[float], list[float], list[int]]:
    pos = [0.0, 0.0, 0.0]
    nrm = [0.0, 0.0, 1.0]
    for j in range(segs + 1):
        th = j / segs * 2.0 * math.pi
        pos.extend((math.cos(th) * rx, math.sin(th) * ry, 0.0))
        nrm.extend((0.0, 0.0, 1.0))
    idx: list[int] = []
    for j in range(segs):
        idx.extend((0, j + 1, j + 2))
    return pos, nrm, idx


def _wing(segs: int = 18) -> tuple[list[float], list[float], list[int]]:
    """Cambered oval, attach near (0,0), blade toward -Y (abdomen)."""
    pos: list[float] = []
    nrm: list[float] = []
    rx, ry = 2.55, 8.2
    cy = -7.15
    rings = 6
    for i in range(rings + 1):
        t = i / rings
        for j in range(segs + 1):
            th = j / segs * 2.0 * math.pi
            x = math.cos(th) * rx * t
            y = cy + math.sin(th) * ry * t
            z = 0.32 * (1.0 - (x / rx) ** 2) * t
            pos.extend((x, y, z))
            nx, ny, nz = -0.18 * x, 0.02, 1.0
            L = math.sqrt(nx * nx + ny * ny + nz * nz)
            nrm.extend((nx / L, ny / L, nz / L))
    idx: list[int] = []
    cols = segs + 1
    for i in range(rings):
        for j in range(segs):
            a = i * cols + j
            b = a + cols
            idx.extend((a, b, a + 1, a + 1, b, b + 1))
    return pos, nrm, idx


class _Mesh:
    __slots__ = ("vlist",)
    _batch = None

    def __init__(self, program: ShaderProgram, pos, nrm, idx) -> None:
        import pyglet

        if _Mesh._batch is None:
            _Mesh._batch = pyglet.graphics.Batch()
        nvert = len(pos) // 3
        self.vlist = program.vertex_list_indexed(
            nvert,
            gl.GL_TRIANGLES,
            idx,
            batch=_Mesh._batch,
            position=("f", pos),
            normals=("f", nrm),
        )

    def draw(self) -> None:
        self.vlist.draw(gl.GL_TRIANGLES)


class FlyRenderer:
    """Reusable GPU meshes + lit shader. One instance per OpenGL window."""

    def __init__(self) -> None:
        self.ok = False
        try:
            self.program = ShaderProgram(Shader(VERT, "vertex"), Shader(FRAG, "fragment"))
            p = self.program
            self.sphere = _Mesh(p, *_uv_sphere(14, 20))
            self.sphere_lo = _Mesh(p, *_uv_sphere(8, 12))
            self.eye = _Mesh(p, *_uv_sphere(9, 12))
            self.cap_f = _Mesh(p, *_capsule(0.48, 1.0, 8, 4))
            self.cap_t = _Mesh(p, *_capsule(0.38, 1.0, 8, 4))
            self.cap_a = _Mesh(p, *_capsule(0.24, 1.0, 7, 3))
            self.cap_ant = _Mesh(p, *_capsule(0.14, 2.8, 6, 3))
            self.cone = _Mesh(p, *_cone(0.6, 0.22, 2.4, 10))
            self.wing = _Mesh(p, *_wing())
            self.disc = _Mesh(p, *_disc(1.0, 1.0, 22))
            self.ok = True
        except Exception as exc:
            print(f"3d fly: {exc}", file=sys.stderr)
            self.ok = False

    def _part(
        self,
        mesh: _Mesh,
        model: Mat4,
        color: tuple[float, float, float, float],
        shine: float,
        opacity: float = 1.0,
        stripe: float = 0.0,
        wingish: float = 0.0,
    ) -> None:
        p = self.program
        p["model"] = model
        p["base_color"] = color
        p["shininess"] = shine
        p["opacity"] = opacity
        p["stripe"] = stripe
        p["wingish"] = wingish
        mesh.draw()

    def draw_fly(self, fly: Fly, origin: Mat4) -> None:
        scale = fly.node.scale.x * VISUAL_SCALE
        heading = fly.heading
        pitch = fly.pitch
        alt = fly.alt
        # Same as FlyModel.swift: euler.z = heading - pi/2, camera looks down +Z.
        yaw = heading - math.pi / 2
        root = _mul(
            origin,
            _T(0.0, 0.0, 2.2 * alt),
            _Rz(yaw),
            _Rx(pitch),
            _S(scale, scale, scale),
        )

        gl.glDepthMask(False)
        sh_a = 0.32 * (1.0 - 0.75 * alt)
        sh = _mul(
            origin,
            _T(2.4 * alt, -1.6 * alt, 0.08),
            _Rz(yaw),
            _S(11.0 * scale, 16.0 * scale, 1.0),
        )
        self._part(self.disc, sh, (0.02, 0.02, 0.03, sh_a), 1.0, sh_a)
        gl.glDepthMask(True)

        # Abdomen (striped ellipsoid)
        abd = fly.model.abdomen.scale
        self._part(
            self.sphere,
            _mul(root, _T(0.0, -6.5, 5.6), _S(5.0 * abd.x, 5.0 * abd.y, 5.0 * abd.z)),
            (0.72, 0.55, 0.32, 1.0),
            28.0,
            stripe=1.0,
        )
        # Thorax
        self._part(
            self.sphere,
            _mul(root, _T(0.0, 2.5, 6.2), _S(4.6 * 0.95, 4.6 * 1.15, 4.6 * 0.85)),
            (0.48, 0.34, 0.19, 1.0),
            36.0,
        )
        for hx, hy, hz, tilt in (
            (0.9, 3.4, 10.0, -0.35),
            (-0.9, 3.2, 10.1, -0.32),
            (1.6, 1.6, 9.6, -0.15),
            (-1.6, 1.8, 9.5, -0.18),
            (0.0, 4.4, 9.8, -0.45),
        ):
            self._part(
                self.cap_a,
                _mul(root, _T(hx, hy, hz), _Rx(tilt), _Rz(math.pi / 2), _S(1.6, 0.55, 0.55)),
                (0.22, 0.15, 0.09, 1.0),
                8.0,
            )
        # Head
        self._part(
            self.sphere,
            _mul(root, _T(0.0, 9.0, 6.0), _S(3.0, 3.0 * 0.85, 3.0 * 0.9)),
            (0.62, 0.48, 0.32, 1.0),
            32.0,
        )
        # Eyes + catchlights
        for side in (-1.0, 1.0):
            self._part(
                self.eye,
                _mul(root, _T(side * 2.25, 9.85, 6.55), _S(2.35 * 0.88, 2.45, 2.45 * 1.12)),
                (0.78, 0.07, 0.05, 1.0),
                110.0,
            )
            self._part(
                self.sphere_lo,
                _mul(root, _T(side * 2.55, 10.45, 7.45), _S(0.48, 0.40, 0.40)),
                (1.0, 0.97, 0.94, 0.92),
                140.0,
                opacity=0.92,
            )
        # Antennae: stalk + tiny club (fruit-fly silhouette)
        for side in (-1.0, 1.0):
            Mant = _mul(
                root,
                _T(side * 1.15, 11.55, 7.15),
                _Rx(-0.95),
                _Rz(side * 0.62),
                _Rz(math.pi / 2),
                _T(-0.15, 0.0, 0.0),
            )
            self._part(self.cap_ant, Mant, (0.28, 0.20, 0.12, 1.0), 14.0)
            self._part(
                self.sphere_lo,
                _mul(Mant, _T(2.75, 0.0, 0.0), _S(0.42, 0.32, 0.32)),
                (0.22, 0.16, 0.10, 1.0),
                20.0,
            )
        # Proboscis
        self._part(
            self.cone,
            _mul(root, _T(0.0, 10.4, 4.6), _Rx(-0.5)),
            (0.35, 0.26, 0.16, 1.0),
            14.0,
        )

        # Legs — same joint chain as FlyModel.swift buildLeg
        for leg in fly.model.legs:
            ax, ay, az = leg.attach
            roll = leg.base_yaw + leg.swing_sign * leg.angle
            Mroot = _mul(root, _T(ax, ay, az), _Rx(0.0) @ _Ry(-leg.lift) @ _Rz(roll))
            self._part(
                self.cap_f,
                _mul(Mroot, _S(leg.femur, 1.0, 1.0)),
                (0.33, 0.24, 0.14, 1.0),
                18.0,
            )
            knee = _mul(Mroot, _T(leg.femur, 0.0, 0.0), _Ry(0.75) @ _Rz(-0.30 * leg.swing_sign))
            self._part(
                self.cap_t,
                _mul(knee, _S(leg.tibia, 1.0, 1.0)),
                (0.30, 0.22, 0.13, 1.0),
                16.0,
            )
            ankle = _mul(knee, _T(leg.tibia, 0.0, 0.0), _Ry(0.35) @ _Rz(-0.15 * leg.swing_sign))
            self._part(
                self.cap_a,
                _mul(ankle, _S(leg.tarsus, 1.0, 1.0)),
                (0.22, 0.16, 0.10, 1.0),
                12.0,
            )

        flying = fly.state.value == "flying"
        gl.glDepthMask(False)
        # Folded / flapping wings
        for i, wing in enumerate(fly.model.folded_wings.child_nodes):
            side = -1.0 if i == 0 else 1.0
            z = 7.7 if side > 0 else 7.55
            M = _mul(
                root,
                _T(side * 1.6, 0.5, z),
                _Rx(wing.euler_angles.x - 0.22),
                _Ry(wing.euler_angles.y + side * 0.12),
                _Rz(wing.euler_angles.z),
            )
            self._part(
                self.wing,
                M,
                (0.93, 0.96, 1.0, 0.58),
                80.0,
                opacity=0.58 if not flying else 0.40,
                wingish=1.0,
            )

        if not fly.model.blur_wing_l.is_hidden:
            for blur, side in ((fly.model.blur_wing_l, -1.0), (fly.model.blur_wing_r, 1.0)):
                M = _mul(
                    root,
                    _T(side * 6.0, 1.5, 8.2),
                    _Rz(side * -0.45),
                    _S(5.5, 2.4, 0.35),
                )
                a = max(0.08, float(blur.opacity) * 0.45)
                self._part(self.sphere_lo, M, (0.88, 0.90, 0.94, a), 8.0, opacity=a, wingish=1.0)
        gl.glDepthMask(True)


_renderer: FlyRenderer | None = None


def get_renderer() -> FlyRenderer:
    global _renderer
    if _renderer is None:
        _renderer = FlyRenderer()
    return _renderer


def setup_camera(
    window,
    overlay: bool,
    ortho_half: float | None = None,
    aspect: float | None = None,
) -> tuple[PVec3, PVec3]:
    """Top-down like the Mac overlay: camera on +Z, light from a slight angle."""
    if aspect is None:
        aspect = max(window.width / float(max(1, window.height)), 0.2)
    half = ORTHO_HALF if ortho_half is None else ortho_half
    window.projection = Mat4.orthogonal_projection(
        -half * aspect, half * aspect, -half, half, 1.0, 200.0
    )
    eye = PVec3(0.0, 0.0, 80.0)
    target = PVec3(0.0, 0.0, 0.0)
    window.view = Mat4.look_at(eye, target, PVec3(0.0, 1.0, 0.0))
    # Directional light, same idea as SceneKit euler (-0.35, 0.30, 0).
    light = PVec3(0.48, 0.28, 0.82)
    return eye, light


def begin_3d(
    window,
    overlay: bool,
    ortho_half: float | None = None,
    aspect: float | None = None,
) -> FlyRenderer | None:
    rnd = get_renderer()
    if not rnd.ok:
        return None
    eye, light = setup_camera(window, overlay, ortho_half=ortho_half, aspect=aspect)
    try:
        window.ubo.bind()
    except Exception:
        pass
    gl.glEnable(gl.GL_DEPTH_TEST)
    gl.glDepthFunc(gl.GL_LESS)
    gl.glEnable(gl.GL_BLEND)
    gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)
    gl.glDisable(gl.GL_CULL_FACE)
    rnd.program.use()
    rnd.program["u_eye"] = (eye.x, eye.y, eye.z)
    rnd.program["u_light"] = (light.x, light.y, light.z)
    return rnd


def end_3d() -> None:
    gl.glDisable(gl.GL_DEPTH_TEST)
    try:
        ShaderProgram.stop()
    except Exception:
        pass


# --- 2D fallback (old overlay stamps) ---------------------------------------

BODY_BROWN = (128, 97, 56)
HEAD_BROWN = (148, 118, 78)
LEG_BROWN = (84, 61, 36)
EYE_RED = (158, 26, 18)
ABD_BASE = (184, 140, 82)
ABD_DARK = (56, 38, 23)
WING = (235, 235, 240)
SHADOW = (0, 0, 0)
_2D_SCALE = 2.4


def _rot(lx: float, ly: float, heading: float) -> tuple[float, float]:
    c = math.cos(heading)
    s = math.sin(heading)
    return (lx * s + ly * c, -lx * c + ly * s)


def draw_fly_2d(fly: Fly, origin_x: float, origin_y: float, batch, group=None) -> list:
    keep: list = []
    scale = fly.node.scale.x * _2D_SCALE
    heading = fly.heading
    px = origin_x + fly.pos_x
    py = origin_y + fly.pos_y
    shadow_ox = 10 * fly.alt
    shadow_oy = -8 * fly.alt

    def put(lx: float, ly: float) -> tuple[float, float]:
        wx, wy = _rot(lx * scale, ly * scale, heading)
        return px + wx, py + wy

    sx, sy = put(0, 0)
    sh = shapes.Ellipse(sx + shadow_ox, sy + shadow_oy, 11 * scale, 16 * scale, color=SHADOW, batch=batch, group=group)
    sh.opacity = int(70 * (1 - 0.7 * fly.alt))
    sh.rotation = -math.degrees(heading)
    keep.append(sh)
    abd_s = fly.model.abdomen.scale
    ax, ay = put(0, -6.5)
    abd = shapes.Ellipse(ax, ay, 5.0 * 0.9 * scale, 5.0 * abd_s.y * scale * 0.55, color=ABD_BASE, batch=batch, group=group)
    abd.rotation = -math.degrees(heading)
    keep.append(abd)
    hx, hy = put(0, 9.0)
    hd = shapes.Ellipse(hx, hy, 3.0 * scale, 2.55 * scale, color=HEAD_BROWN, batch=batch, group=group)
    hd.rotation = -math.degrees(heading)
    keep.append(hd)
    return keep


def draw_fly(fly: Fly, origin_x: float, origin_y: float, batch, group=None) -> list:
    """Kept for tests / fallback. Prefer FlyRenderer in the live overlay."""
    return draw_fly_2d(fly, origin_x, origin_y, batch, group)
