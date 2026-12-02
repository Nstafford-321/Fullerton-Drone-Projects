"""GPU view of the simulator for the OPERATOR (display only - the vision keeps the software renderer, so race results
can't change). moderngl on the laptop's own graphics (OpenGL 3.3, integrated GPUs are enough), off-screen, read back
as a BGR image like the old renderer's.

What it adds over the painter's-algorithm renderer: per-pixel lighting (hemisphere ambient + key light + soft
specular, two-sided), anti-aliased edges (4x MSAA), glowing LED ceiling panels with pools of light on the floor,
soft contact shadows under every object and the drone, depth fog, a real depth buffer (no face-order glitches).
Same scene data: the hall (_hall), the objects' boxes, the banners / logo decals (textured), the drone model.
Falls back (returns None) if OpenGL isn't available - the caller then uses the old renderer.
"""
import math
import threading

import numpy as np

from . import config

_TLS = threading.local()                    # one GL context per thread (contexts are thread-bound on Windows)

_VS = """
#version 330
uniform mat4 mvp;
in vec3 in_pos; in vec3 in_norm; in vec3 in_col; in float in_emit;
out vec3 v_pos; out vec3 v_norm; out vec3 v_col; out float v_emit;
void main() { v_pos = in_pos; v_norm = in_norm; v_col = in_col; v_emit = in_emit; gl_Position = mvp * vec4(in_pos, 1.0); }
"""
_FS = """
#version 330
uniform vec3 cam; uniform vec3 light_dir; uniform vec3 fog_col; uniform float fog_near; uniform float fog_far;
in vec3 v_pos; in vec3 v_norm; in vec3 v_col; in float v_emit;
out vec4 f_col;
void main() {
    vec3 n = normalize(v_norm);
    vec3 vd = normalize(cam - v_pos);
    if (dot(n, vd) < 0.0) n = -n;                                   // two-sided
    vec3 l = normalize(light_dir);
    float hemi = 0.5 + 0.5 * n.z;
    float diff = max(dot(n, l), 0.0);
    float spec = pow(max(dot(n, normalize(l + vd)), 0.0), 40.0) * 0.22;
    vec3 c = v_col * (0.34 + 0.30 * hemi + 0.46 * diff) + vec3(spec);
    c = mix(c, v_col * 1.15, v_emit);
    float fg = clamp((length(cam - v_pos) - fog_near) / (fog_far - fog_near), 0.0, 0.42);
    f_col = vec4(mix(c, fog_col, fg), 1.0);
}
"""
_FLOOR_FS = """
#version 330
uniform vec3 cam; uniform vec3 base; uniform vec3 fog_col; uniform float fog_near; uniform float fog_far;
uniform vec4 box;                     // x0 x1 y0 y1 of the hall
uniform float gloss;                  // floor opacity over the mirrored hall (1 = matt)
uniform int n_lights; uniform vec2 lights[80];
uniform int n_blobs; uniform vec3 blobs[96];
in vec3 v_pos; in vec3 v_norm; in vec3 v_col; in float v_emit;
out vec4 f_col;
float line(float x, float w) { return 1.0 - smoothstep(0.0, w, abs(x)); }
void main() {
    vec2 p = v_pos.xy;
    vec3 c = base;
    float g = max(line(mod(p.x + 100.0, 200.0) - 100.0, 1.2), line(mod(p.y + 100.0, 200.0) - 100.0, 1.2));
    c *= 1.0 + 0.07 * g;                                            // faint 2 m layout grid
    float tx = min(abs(p.x - (box.x + 100.0)), abs(p.x - (box.y - 100.0)));
    float ty = min(abs(p.y - (box.z + 100.0)), abs(p.y - (box.w - 100.0)));
    bool inside = p.x > box.x + 96.0 && p.x < box.y - 96.0 && p.y > box.z + 96.0 && p.y < box.w - 96.0;
    if (inside && (tx < 2.5 || ty < 2.5)) c = vec3(0.86, 0.84, 0.81);   // boundary tape
    float pool = 0.0;
    for (int i = 0; i < n_lights; i++) { vec2 d = (p - lights[i]) / vec2(190.0, 120.0); pool += exp(-dot(d, d)); }
    c *= 0.80 + 0.30 * min(pool, 1.4);                              // pools of light under the LED panels
    float sh = 0.0;
    for (int i = 0; i < n_blobs; i++) { float d = length(p - blobs[i].xy) / blobs[i].z; sh = max(sh, exp(-d * d * 2.2)); }
    c *= 1.0 - 0.55 * sh;                                           // soft contact shadows
    float fg = clamp((length(cam - v_pos) - fog_near) / (fog_far - fog_near), 0.0, 0.42);
    float a = mix(gloss, 1.0, sh);                                  // (no mirror image inside a contact shadow)
    f_col = vec4(mix(c, fog_col, fg), a);
}
"""
_TEX_VS = """
#version 330
uniform mat4 mvp;
in vec3 in_pos; in vec2 in_uv; out vec2 v_uv; out vec3 v_pos;
void main() { v_uv = in_uv; v_pos = in_pos; gl_Position = mvp * vec4(in_pos, 1.0); }
"""
_TEX_FS = """
#version 330
uniform sampler2D tex; uniform vec3 cam; uniform vec3 fog_col; uniform float fog_near; uniform float fog_far;
in vec2 v_uv; in vec3 v_pos; out vec4 f_col;
void main() {
    vec3 c = texture(tex, v_uv).rgb * 0.95;
    float fg = clamp((length(cam - v_pos) - fog_near) / (fog_far - fog_near), 0.0, 0.42);
    f_col = vec4(mix(c, fog_col, fg), 1.0);
}
"""
_FACES = np.array([(0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)])


def _rgb(bgr):
    return np.array([bgr[2], bgr[1], bgr[0]], np.float32) / 255.0


# ---------------------------------------------------------------- real 3D people (Kenney "Mini Characters", CC0)
PEOPLE_DIR = __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.dirname(
    __import__("os").path.abspath(__file__))), "assets", "models", "people")
_OBJ = {}


def load_obj(path, texture=None):
    """A Wavefront OBJ as a triangle soup: (positions (n,3), normals (n,3), RGB colours (n,3) 0..1). Colours are
    sampled from the palette texture at each corner's UV (the Kenney models colour by palette) - no texture needed
    at draw time. Polygons are fan-triangulated."""
    import cv2
    vs, vts, vns, P, N, T = [], [], [], [], [], []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            s = line.split()
            if not s:
                continue
            if s[0] == "v":
                vs.append([float(a) for a in s[1:4]])
            elif s[0] == "vt":
                vts.append([float(a) for a in s[1:3]])
            elif s[0] == "vn":
                vns.append([float(a) for a in s[1:4]])
            elif s[0] == "f":
                idx = [tuple((int(x) - 1 if x else -1) for x in (c.split("/") + ["", ""])[:3]) for c in s[1:]]
                for k in range(1, len(idx) - 1):
                    for vi, ti, ni in (idx[0], idx[k], idx[k + 1]):
                        P.append(vs[vi])
                        T.append(vts[ti] if ti >= 0 and vts else [0.5, 0.5])
                        N.append(vns[ni] if ni >= 0 and vns else [0.0, 1.0, 0.0])
    P, N, T = np.array(P, np.float32), np.array(N, np.float32), np.array(T, np.float32)
    col = np.full((len(P), 3), 0.7, np.float32)
    if texture is not None:
        img = cv2.imread(texture)
        if img is not None:
            h, w = img.shape[:2]
            u = np.clip((T[:, 0] % 1.0) * (w - 1), 0, w - 1).astype(int)
            v = np.clip((1.0 - (T[:, 1] % 1.0)) * (h - 1), 0, h - 1).astype(int)
            col = img[v, u][:, ::-1].astype(np.float32) / 255.0
    return P, N, col


def people_models():
    """The 12 character models (cached), or [] if the folder isn't there."""
    import glob
    import os
    if "people" not in _OBJ:
        tex = os.path.join(PEOPLE_DIR, "colormap.png")
        _OBJ["people"] = [load_obj(p, tex) for p in sorted(glob.glob(os.path.join(PEOPLE_DIR, "character-*.obj")))]
    return _OBJ["people"]


def person_mesh(o, t, drone_pos):
    """A real character for a simulated person: its model picked by name, scaled to the person's height, facing its
    walking direction (or the drone when standing). -> interleaved (pos, normal, colour, emit) float32."""
    models = people_models()
    if not models:
        return None
    P, N, C = models[sum(map(ord, o.name)) % len(models)]
    if o.path is not None:
        heading = math.radians(float(o.path(t)[2]))
    else:
        base = o.at(t)
        heading = math.atan2(float(drone_pos[1]) - base[1], float(drone_pos[0]) - base[0])
    base = o.at(t)
    s = float(o.size[2]) / max(float(P[:, 1].max()), 1e-6)
    f = np.array([math.cos(heading), math.sin(heading), 0.0], np.float32)
    left = np.array([-math.sin(heading), math.cos(heading), 0.0], np.float32)
    up = np.array([0.0, 0.0, 1.0], np.float32)
    M = np.stack([left, up, f])                      # model x -> left, y -> up, z (its front) -> heading
    pos = (P * s) @ M + np.asarray(base, np.float32)
    nrm = N @ M
    emit = np.zeros((len(P), 1), np.float32)
    return np.concatenate([pos, nrm, C, emit], axis=1).astype(np.float32)


class GLRenderer:
    def __init__(self):
        import moderngl
        self.mgl = moderngl
        self.ctx = moderngl.create_standalone_context(require=330)
        self.prog = self.ctx.program(vertex_shader=_VS, fragment_shader=_FS)
        self.floor = self.ctx.program(vertex_shader=_VS, fragment_shader=_FLOOR_FS)
        self.tex_prog = self.ctx.program(vertex_shader=_TEX_VS, fragment_shader=_TEX_FS)
        self.size = None
        self.textures = {}
        self.hall_key, self.hall_vbo = None, None

    # ---------------------------------------------------------------- buffers
    def _fbos(self, w, h):
        if self.size == (w, h):
            return
        for a in ("fbo_ms", "fbo"):
            if getattr(self, a, None) is not None:
                getattr(self, a).release()
        samples = 4 if self.ctx.max_samples >= 4 else 0
        self.fbo_ms = self.ctx.framebuffer(self.ctx.renderbuffer((w, h), 4, samples=samples),
                                           self.ctx.depth_renderbuffer((w, h), samples=samples))
        self.fbo = self.ctx.framebuffer(self.ctx.renderbuffer((w, h), 4))
        self.size = (w, h)

    @staticmethod
    def _boxes(prims, emit=0.0):
        """[(corners(8,3), BGR)] -> interleaved vertices (pos, normal, colour, emit) as float32 (n, 10)."""
        if not prims:
            return np.zeros((0, 10), np.float32)
        C = np.array([c for c, _ in prims], np.float32)                          # (N, 8, 3)
        cols = np.array([_rgb(c) for _, c in prims], np.float32)                  # (N, 3)
        q = C[:, _FACES]                                                          # (N, 6, 4, 3)
        n = q.mean(axis=2) - C.mean(axis=1)[:, None, :]
        n /= np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-6)
        tri = q[:, :, [0, 1, 2, 0, 2, 3]]                                         # (N, 6, 6, 3)
        N = len(C)
        nn = np.repeat(n[:, :, None, :], 6, axis=2)
        cc = np.broadcast_to(cols[:, None, None, :], (N, 6, 6, 3))
        ee = np.full((N, 6, 6, 1), emit, np.float32)
        return np.concatenate([tri, nn, cc, ee], axis=3).reshape(-1, 10).astype(np.float32)

    @staticmethod
    def _tubes(prims, seg=18):
        """Boxes as ROUND tubes along their longest side (gate bars = PVC pipe + pool noodles, the hanging ropes):
        radius from the other two sides, end caps, smooth normals. -> interleaved float32 (n, 10)."""
        if not prims:
            return np.zeros((0, 10), np.float32)
        C = np.array([c for c, _ in prims], np.float64)                           # (N, 8, 3) box_corners order
        cols = np.array([_rgb(c) for _, c in prims], np.float32)
        ctr = C.mean(axis=1)
        E = np.stack([C[:, 2] - C[:, 0], C[:, 1] - C[:, 0], C[:, 4] - C[:, 0]], axis=1)   # (N, 3 axes, 3)
        L = np.linalg.norm(E, axis=2)                                             # (N, 3)
        k = L.argmax(axis=1)
        N = len(C)
        ax = E[np.arange(N), k] / np.maximum(L[np.arange(N), k], 1e-9)[:, None]
        length = L[np.arange(N), k]
        other = np.where(np.arange(3)[None, :] == k[:, None], 0.0, L)
        r = other.sum(axis=1) / 4.0                                               # mean of the two half-sides
        ref = np.where(np.abs(ax[:, 2:3]) < 0.9, np.array([[0, 0, 1.0]]), np.array([[1.0, 0, 0]]))
        u = np.cross(ax, ref)
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        v = np.cross(ax, u)
        th = np.linspace(0, 2 * np.pi, seg + 1)[:-1]
        ring = np.cos(th)[None, :, None] * u[:, None, :] + np.sin(th)[None, :, None] * v[:, None, :]   # (N, S, 3)
        a0 = ctr - ax * length[:, None] / 2
        a1 = ctr + ax * length[:, None] / 2
        p0 = a0[:, None, :] + ring * r[:, None, None]
        p1 = a1[:, None, :] + ring * r[:, None, None]
        j = (np.arange(seg) + 1) % seg
        side_p = np.stack([p0, p1, p1[:, j], p0, p1[:, j], p0[:, j]], axis=2)    # (N, S, 6, 3)
        side_n = np.stack([ring, ring, ring[:, j], ring, ring[:, j], ring[:, j]], axis=2)
        cap0 = np.stack([np.repeat(a0[:, None, :], seg, 1), p0[:, j], p0], axis=2)    # (N, S, 3, 3)
        cap1 = np.stack([np.repeat(a1[:, None, :], seg, 1), p1, p1[:, j]], axis=2)
        n0 = np.broadcast_to(-ax[:, None, None, :], cap0.shape)
        n1 = np.broadcast_to(ax[:, None, None, :], cap1.shape)
        P = np.concatenate([side_p.reshape(N, -1, 3), cap0.reshape(N, -1, 3), cap1.reshape(N, -1, 3)], axis=1)
        Nn = np.concatenate([side_n.reshape(N, -1, 3), n0.reshape(N, -1, 3), n1.reshape(N, -1, 3)], axis=1)
        M = P.shape[1]
        cc = np.broadcast_to(cols[:, None, :], (N, M, 3))
        ee = np.zeros((N, M, 1), np.float32)
        return np.concatenate([P.astype(np.float32), Nn.astype(np.float32), cc, ee], axis=2).reshape(-1, 10)

    @staticmethod
    def _quads(quads, colors, emits):
        if quads is None or len(quads) == 0:                                      # (the hall gives an array)
            return np.zeros((0, 10), np.float32)
        Q = np.array(quads, np.float32)                                           # (N, 4, 3)
        n = np.cross(Q[:, 1] - Q[:, 0], Q[:, 3] - Q[:, 0])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-6)
        tri = Q[:, [0, 1, 2, 0, 2, 3]]
        N = len(Q)
        nn = np.repeat(n[:, None, :], 6, axis=1)
        cc = np.repeat(np.array([_rgb(c) for c in colors], np.float32)[:, None, :], 6, axis=1)
        ee = np.repeat(np.array(emits, np.float32)[:, None, None], 6, axis=1)
        return np.concatenate([tri, nn, cc, ee], axis=2).reshape(-1, 10).astype(np.float32)

    def _draw(self, prog, data):
        if not len(data):
            return
        vbo = self.ctx.buffer(data.tobytes())
        vao = self.ctx.vertex_array(prog, [(vbo, "3f 3f 3f 1f", "in_pos", "in_norm", "in_col", "in_emit")])
        vao.render(self.mgl.TRIANGLES)
        vao.release()
        vbo.release()

    def _texture(self, img):
        key = id(img)
        t = self.textures.get(key)
        if t is None:
            if len(self.textures) > 64:
                for tt in self.textures.values():
                    tt[0].release()
                self.textures.clear()
            rgb = np.ascontiguousarray(img[:, :, ::-1])
            tex = self.ctx.texture((rgb.shape[1], rgb.shape[0]), 3, rgb.tobytes())
            tex.build_mipmaps()
            tex.filter = (self.mgl.LINEAR_MIPMAP_LINEAR, self.mgl.LINEAR)
            tex.anisotropy = 4.0
            t = self.textures[key] = (tex, img)                                   # (keep img alive: id stays valid)
        return t[0]

    # ---------------------------------------------------------------- camera
    @staticmethod
    def matrices(v):
        """The software renderer's _View as OpenGL view + projection (same intrinsics, tilt and pitch shift)."""
        cam = v.cam
        a = math.radians(v.yaw)
        fwd = np.array([math.cos(a), math.sin(a), 0.0])
        right = np.array([-math.sin(a), math.cos(a), 0.0])
        z = np.array([0.0, 0.0, 1.0])
        ct, st = math.cos(math.radians(v.tilt)), math.sin(math.radians(v.tilt))
        f_ax, u_ax = fwd * ct - z * st, fwd * st + z * ct
        R = np.stack([right, u_ax, -f_ax])
        view = np.eye(4)
        view[:3, :3] = R
        view[:3, 3] = -R @ np.asarray(v.pos, float)
        W, H, n, F = cam.w, cam.h, 5.0, 6000.0
        cy = cam.cy + cam.fy * math.tan(math.radians(v.pitch))
        proj = np.array([[2 * cam.fx / W, 0, 1 - 2 * cam.cx / W, 0],
                         [0, 2 * cam.fy / H, 2 * cy / H - 1, 0],
                         [0, 0, -(F + n) / (F - n), -2 * F * n / (F - n)],
                         [0, 0, -1, 0]])
        return proj @ view

    # ---------------------------------------------------------------- frame
    def render(self, world, v, extra=(), branded=True):
        from . import brand
        from .sim import _hall
        W, H = v.cam.w, v.cam.h
        self._fbos(W, H)
        mvp = self.matrices(v).T.astype("f4").tobytes()
        ctx = self.ctx
        self.fbo_ms.use()
        ctx.viewport = (0, 0, W, H)
        haze = _rgb(brand.ARENA_HAZE)
        ctx.clear(*haze, 1.0)
        ctx.enable(self.mgl.DEPTH_TEST)
        ctx.disable(self.mgl.CULL_FACE)
        cam_pos = tuple(float(c) for c in v.pos)
        hall = _hall(world)
        x0, x1, y0, y1, hh = hall["box"] if "box" in hall else (-2000, 2000, -2000, 2000, 600)
        for p in (self.prog, self.floor, self.tex_prog):
            p["mvp"].write(mvp)
            p["cam"].value = cam_pos
            p["fog_col"].value = tuple(float(c) for c in haze)
            p["fog_near"].value = 900.0
            p["fog_far"].value = 9000.0
        self.prog["light_dir"].value = (0.35, -0.25, 0.9)
        # floor with light pools + contact shadows
        lights = [((q[0][0] + q[2][0]) / 2, (q[0][1] + q[2][1]) / 2) for q, c in zip(hall["quads"], hall["colors"])
                  if c == brand.ARENA_LIGHT][:80]
        blobs = []
        for o in world.objects:
            if o.cls == "wall":
                continue
            p = o.at(world.t)
            r = 0.6 * max(o.size[0], o.size[1]) if hasattr(o, "size") else 30.0
            blobs.append((float(p[0]), float(p[1]), float(max(12.0, r))))
        if extra:
            dp = np.asarray(world.pos, float)
            blobs.append((float(dp[0]), float(dp[1]), 9.0 + 0.05 * max(0.0, float(dp[2]))))
        blobs = blobs[:96] if config.SIM_LOOK_SHADOWS else []                    # (the shadows switch, as before)
        self.floor["base"].value = tuple(float(c) for c in _rgb(brand.ARENA_FLOOR))
        self.floor["box"].value = (float(x0), float(x1), float(y0), float(y1))
        self.floor["n_lights"].value = len(lights)
        if lights:
            self.floor["lights"].write(np.array(lights + [(0, 0)] * (80 - len(lights)), "f4").tobytes())
        self.floor["n_blobs"].value = len(blobs)
        if blobs:
            self.floor["blobs"].write(np.array(blobs + [(0, 0, 1)] * (96 - len(blobs)), "f4").tobytes())
        fl = [[(x0 - 4000, y0 - 4000, 0.0), (x1 + 4000, y0 - 4000, 0.0), (x1 + 4000, y1 + 4000, 0.0),
               (x0 - 4000, y1 + 4000, 0.0)]]
        floor_data = self._quads(fl, [brand.ARENA_FLOOR], [0.0])
        # hall (cached: it only changes with the course)
        key = id(hall)
        if key != self.hall_key:
            emits = [1.0 if c == brand.ARENA_LIGHT else (0.6 if c != brand.ARENA_CEILING and sum(c) > 600 else 0.0)
                     for c in hall["colors"]]
            self.hall_data = self._quads(hall["quads"], hall["colors"], emits)
            self.hall_key = key
        scene = [self.hall_data]
        # objects, truss, branding boxes, the drone
        meshes, prims, tubes = [], [], []
        for o in world.objects:                       # gates as round tubes; 3D people if models are there; boxes
            if o.cls == "wall":
                continue
            if o.kind == "gate" and config.SIM_ROUND_GATES:
                tubes += [(c, col) for c, col in o.prims(world.t)]
                continue
            m = person_mesh(o, world.t, world.pos) if (o.kind == "person" and config.SIM_REAL_PEOPLE) else None
            if m is not None:
                meshes.append(m)
            else:
                prims += [(c, col) for c, col in o.prims(world.t)]
        if tubes:
            meshes.append(self._tubes(tubes))
        if meshes:
            scene.append(np.concatenate(meshes))
        prims += [(c, col) for _, c, col in hall.get("truss", [])]
        if branded:
            prims += list(world.brand_boxes)
        if extra:
            prims += [(c, col) for c, col in extra[:-1]]                         # (last = the old flat shadow)
        scene.append(self._boxes(prims))
        # textured panels: banners on the walls (reflected too), logo pads / start line on the floor (not)
        wall_decals = list(world.decals) + list(hall.get("banners", [])) if branded else list(hall.get("banners", []))
        floor_decals = list(world.floor_decals) + list(hall.get("decals", []))

        def draw_decals(decals):
            for d in decals:
                q = np.asarray(d["quad"], np.float32)
                if q.shape != (4, 3):
                    continue
                uv = np.array([(0, 0), (1, 0), (1, 1), (0, 1)], np.float32)
                idx = [0, 1, 2, 0, 2, 3]
                data = np.concatenate([q[idx] + (np.asarray(d.get("n", (0, 0, 1)), np.float32) * 0.3 if "n" in d
                                                 else np.array([0, 0, 0.3], np.float32)), uv[idx]], axis=1)
                self._texture(d["tex"]).use(0)
                vbo = ctx.buffer(data.astype("f4").tobytes())
                vao = ctx.vertex_array(self.tex_prog, [(vbo, "3f 2f", "in_pos", "in_uv")])
                vao.render(self.mgl.TRIANGLES)
                vao.release()
                vbo.release()

        gloss = float(config.SIM_FLOOR_GLOSS)
        if gloss > 0:                       # glossy epoxy: the hall mirrored under the floor, the floor half over it
            mir = (self.matrices(v) @ np.diag([1.0, 1.0, -1.0, 1.0])).T.astype("f4").tobytes()
            self.prog["mvp"].write(mir)
            self.tex_prog["mvp"].write(mir)
            for data in scene:
                self._draw(self.prog, data)
            draw_decals(wall_decals)
            self.prog["mvp"].write(mvp)
            self.tex_prog["mvp"].write(mvp)
            ctx.enable(self.mgl.BLEND)
            ctx.blend_func = self.mgl.SRC_ALPHA, self.mgl.ONE_MINUS_SRC_ALPHA
        self.floor["gloss"].value = 1.0 - gloss
        self._draw(self.floor, floor_data)
        ctx.disable(self.mgl.BLEND)
        for data in scene:
            self._draw(self.prog, data)
        draw_decals(wall_decals + floor_decals)
        ctx.copy_framebuffer(self.fbo, self.fbo_ms)
        raw = self.fbo.read(components=3, alignment=1)
        img = np.frombuffer(raw, np.uint8).reshape(H, W, 3)[::-1, :, ::-1]
        return np.ascontiguousarray(img)


def get():
    """This thread's renderer, or None when OpenGL / moderngl isn't available (the caller falls back)."""
    r = getattr(_TLS, "r", "unset")
    if r == "unset":
        try:
            r = GLRenderer()
        except Exception:
            r = None
        _TLS.r = r
    return r
