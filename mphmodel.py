"""
Metroid Prime Hunters model format (*_Model.bin, *_Anim.bin, *_Tex.bin).

A port of the parsing code of MphRead (https://github.com/NoneGiven/MphRead, Read.cs,
Formats/RawFormats.cs, Formats/Model.cs), which documents the format:

  Model.bin  header, nodes (a tree: name, parent/child/next, mesh range, scale, Euler
             angles, position, billboard mode), meshes (material + display list), Nintendo DS
             geometry-engine display lists, materials, texture and palette headers, and the
             "node weights": which node each matrix-stack slot of the display lists is.
  Anim.bin   animation groups: node (scale/rotation/translation curves), material
             (colour/alpha curves), texcoord (UV transform curves) and texture (flipbook)
  Tex.bin    texture/palette pixel data, for models whose textures live in their own file

Display list vertices are in the local space of a node: the node a matrix-stack slot
(MTX_RESTORE) stands for, or, in models without node weights, the node owning the mesh.
"""
import math
import struct

import numpy as np

# --------------------------------------------------------------------------- binary helpers


def fx(v):
    return v / 4096.0


def cstr(b):
    return b.split(b"\0", 1)[0].decode("latin-1")


class Reader:
    def __init__(self, data):
        self.d = data

    def u8(self, o):
        return self.d[o]

    def u16(self, o):
        return struct.unpack_from("<H", self.d, o)[0]

    def s16(self, o):
        return struct.unpack_from("<h", self.d, o)[0]

    def u32(self, o):
        return struct.unpack_from("<I", self.d, o)[0]

    def s32(self, o):
        return struct.unpack_from("<i", self.d, o)[0]

    def vec(self, o):
        return np.array(struct.unpack_from("<3i", self.d, o), np.float64) / 4096.0


# --------------------------------------------------------------------------- enums

TEX_2BIT, TEX_4BIT, TEX_8BIT, TEX_A5I3, TEX_DIRECT, TEX_A3I5 = 0, 1, 2, 4, 5, 6
TEX_FORMAT_NAMES = {0: "2bpp", 1: "4bpp", 2: "8bpp", 4: "A5I3", 5: "direct", 6: "A3I5"}
CULL_NONE, CULL_FRONT, CULL_BACK = 0, 1, 2
REPEAT_CLAMP, REPEAT_REPEAT, REPEAT_MIRROR = 0, 1, 2
TEXGEN_NONE, TEXGEN_TEXCOORD, TEXGEN_NORMAL, TEXGEN_VERTEX = 0, 1, 2, 3
RENDER_NORMAL, RENDER_DECAL, RENDER_TRANSLUCENT = 0, 1, 2
POLY_MODULATE, POLY_DECAL, POLY_TOON, POLY_SHADOW = 0, 1, 2, 3
BILLBOARD_NONE, BILLBOARD_SPHERE, BILLBOARD_CYLINDER = 0, 1, 2

# geometry engine commands (packed 4 per word in the display lists) and their argument counts
OP_NOP, OP_MTX_RESTORE, OP_COLOR, OP_NORMAL, OP_TEXCOORD = 0x00, 0x14, 0x20, 0x21, 0x22
OP_VTX_16, OP_VTX_10, OP_VTX_XY, OP_VTX_XZ, OP_VTX_YZ, OP_VTX_DIFF = 0x23, 0x24, 0x25, 0x26, 0x27, 0x28
OP_DIF_AMB, OP_BEGIN, OP_END = 0x30, 0x40, 0x41
ARITY = {OP_NOP: 0, OP_MTX_RESTORE: 1, OP_COLOR: 1, OP_NORMAL: 1, OP_TEXCOORD: 1, OP_VTX_16: 2,
         OP_VTX_10: 1, OP_VTX_XY: 1, OP_VTX_XZ: 1, OP_VTX_YZ: 1, OP_VTX_DIFF: 1, OP_DIF_AMB: 1,
         OP_BEGIN: 1, OP_END: 0}


def rgb15(c):
    return ((c & 0x1F) / 31.0, ((c >> 5) & 0x1F) / 31.0, ((c >> 10) & 0x1F) / 31.0)


def sx(v, bits):
    v &= (1 << bits) - 1
    return v - (1 << bits) if v & (1 << (bits - 1)) else v


# --------------------------------------------------------------------------- structures

class Node:
    def __init__(self, r, o, index):
        self.index = index
        self.name = cstr(r.d[o:o + 64])
        self.parent = r.s16(o + 64)
        self.child = r.s16(o + 66)
        self.next = r.s16(o + 68)
        self.enabled = r.u32(o + 72) != 0
        self.mesh_count = r.u16(o + 76)
        self.mesh_id = r.u16(o + 78)
        self.scale = r.vec(o + 80)
        self.angle = np.array([r.s16(o + 92), r.s16(o + 94), r.s16(o + 96)], np.float64) / 65536.0 * 2 * math.pi
        self.position = r.vec(o + 100)
        self.billboard = r.u8(o + 140)

    def mesh_ids(self):
        start = self.mesh_id // 2
        return list(range(start, start + self.mesh_count))


class Material:
    def __init__(self, r, o, index):
        self.index = index
        self.name = cstr(r.d[o:o + 64])
        self.lighting = r.u8(o + 64)
        self.culling = r.u8(o + 65)
        self.alpha = r.u8(o + 66)
        self.wireframe = r.u8(o + 67)
        self.palette_id = r.s16(o + 68)
        self.texture_id = r.s16(o + 70)
        self.repeat_s = r.u8(o + 72)
        self.repeat_t = r.u8(o + 73)
        self.diffuse = tuple(r.u8(o + 74 + i) for i in range(3))
        self.ambient = tuple(r.u8(o + 77 + i) for i in range(3))
        self.specular = tuple(r.u8(o + 80 + i) for i in range(3))
        self.polygon_mode = r.u32(o + 84)
        self.render_mode = r.u8(o + 88)
        self.anim_flags = r.u8(o + 89)
        self.texgen = r.u32(o + 92)
        self.matrix_id = r.u32(o + 100)
        self.scale_s = fx(r.s32(o + 104))
        self.scale_t = fx(r.s32(o + 108))
        self.rotate_z = r.u16(o + 112) / 65536.0 * 2 * math.pi
        self.translate_s = fx(r.s32(o + 116))
        self.translate_t = fx(r.s32(o + 120))

    def uv_matrix(self):
        """The texgen 'texcoord' matrix (MphRead EntityBase.GetTexcoordMatrix), as a function on
        (N,2) normalised UVs: rotate, scale, then translate."""
        c, s = math.cos(self.rotate_z), math.sin(self.rotate_z)
        a = np.array([[c, s], [-s, c]]) @ np.diag([self.scale_s, self.scale_t])
        t = np.array([self.scale_s * self.translate_s, self.scale_t * self.translate_t])
        return a, t


class TextureHeader:
    def __init__(self, r, o):
        self.format = r.u8(o)
        self.width = r.u16(o + 2)
        self.height = r.u16(o + 4)
        self.image_offset = r.u32(o + 8)
        self.image_size = r.u32(o + 12)
        self.opaque = r.u32(o + 28)


class PaletteHeader:
    def __init__(self, r, o):
        self.offset = r.u32(o)
        self.size = r.u32(o + 4)


def read_header(r):
    h = dict(
        scale_factor=r.u32(0), scale_base=fx(r.s32(4)),
        material_offset=r.u32(16), dlist_offset=r.u32(20), node_offset=r.u32(24),
        node_weight_count=r.u16(28), node_weight_offset=r.u32(32), mesh_offset=r.u32(36),
        texture_count=r.u16(40), texture_offset=r.u32(44), palette_count=r.u16(48), palette_offset=r.u32(52),
        material_count=r.u16(72), node_count=r.u16(74), mesh_count=r.u16(96), texture_matrix_count=r.u16(98))
    return h


def read_textures(data):
    r = Reader(data)
    h = read_header(r)
    tex = [TextureHeader(r, h["texture_offset"] + 40 * i) for i in range(h["texture_count"])] \
        if h["texture_offset"] else []
    pal = [PaletteHeader(r, h["palette_offset"] + 16 * i) for i in range(h["palette_count"])] \
        if h["palette_offset"] else []
    return tex, pal


# --------------------------------------------------------------------------- textures

class TexData:
    """Decoded texture: index (or direct colour) per pixel + alpha per pixel."""

    def __init__(self, header, idx, alpha):
        self.header = header
        self.format = header.format
        self.width, self.height = header.width, header.height
        self.idx = idx        # (H, W) uint16
        self.alpha = alpha    # (H, W) uint8


def decode_texture(t, data):
    w, h = t.width, t.height
    n = w * h
    fmt = t.format
    if n == 0:
        return TexData(t, np.zeros((h, w), np.uint16), np.zeros((h, w), np.uint8))
    if fmt == TEX_DIRECT:
        raw = np.frombuffer(data, np.uint16, n, t.image_offset)
        alpha = np.where(raw & 0x8000, 255, 0).astype(np.uint8)
        return TexData(t, raw.astype(np.uint16).reshape(h, w), alpha.reshape(h, w))
    bits = {TEX_2BIT: 2, TEX_4BIT: 4}.get(fmt, 8)
    nbytes = n * bits // 8
    raw = np.frombuffer(data, np.uint8, nbytes, t.image_offset)
    if bits < 8:
        per = 8 // bits
        shifts = np.arange(per, dtype=np.uint8) * bits
        idx = ((raw[:, None] >> shifts[None, :]) & ((1 << bits) - 1)).reshape(-1)
    else:
        idx = raw.copy()
    alpha = np.full(n, 255, np.uint8)
    if fmt == TEX_A5I3:
        alpha = np.round((raw >> 3) / 31.0 * 255.0).astype(np.uint8)
        idx = raw & 0x07
    elif fmt == TEX_A3I5:
        alpha = np.round((raw >> 5) / 7.0 * 255.0).astype(np.uint8)
        idx = raw & 0x1F
    elif fmt in (TEX_2BIT, TEX_4BIT, TEX_8BIT):
        if t.opaque == 0:
            alpha[idx == 0] = 0
    else:
        raise ValueError(f"unsupported texture format {fmt}")
    return TexData(t, idx.astype(np.uint16).reshape(h, w), alpha.reshape(h, w))


def decode_palette(p, data):
    n = p.size // 2
    return np.frombuffer(data, np.uint16, n, p.offset).copy() if n else np.zeros(0, np.uint16)


def c15_to_rgb8(c):
    c = np.asarray(c, np.uint32)
    r = np.round((c & 0x1F) / 31.0 * 255.0)
    g = np.round(((c >> 5) & 0x1F) / 31.0 * 255.0)
    b = np.round(((c >> 10) & 0x1F) / 31.0 * 255.0)
    return np.stack([r, g, b], -1).astype(np.uint8)


class Recolor:
    def __init__(self, name, textures, palettes):
        self.name = name
        self.textures = textures   # list of TexData
        self.palettes = palettes   # list of uint16 arrays

    def rgba(self, tex_id, pal_id):
        """RGBA image (H, W, 4) uint8, or None when the ids don't resolve."""
        if tex_id < 0 or tex_id >= len(self.textures):
            return None
        t = self.textures[tex_id]
        if t.width == 0 or t.height == 0:
            return None
        if t.format == TEX_DIRECT:
            rgb = c15_to_rgb8(t.idx)
        else:
            if pal_id < 0 or pal_id >= len(self.palettes):
                return None
            pal = self.palettes[pal_id]
            if len(pal) == 0:
                return None
            idx = np.minimum(t.idx, len(pal) - 1)   # out-of-range indices: clamp (never seen in use)
            rgb = c15_to_rgb8(pal[idx])
        return np.concatenate([rgb, t.alpha[..., None]], -1)


# The "Power" pick-ups share one texture file per area and the game patches some ids
# (MphRead Read.ReadModel, ApplyFixes). Palettes are the in-game ones.
POWER_PALETTES = {
    "Alimbic_Power": [32576, 32576, 32608, 32640, 32711, 32719, 32758, 32733],
    "Generic_Power": [19393, 18369, 17345, 16321, 19400, 23535, 26614, 31741],
    "Ice_Power": [29453, 29453, 29485, 29517, 30578, 30614, 31705, 32734],
    "Lava_Power": [671, 639, 607, 575, 7807, 16127, 23391, 30719],
}


# --------------------------------------------------------------------------- animation

class AnimGroup:
    """One animation of one kind (node / material / texcoord / texture)."""

    def __init__(self, kind, frame_count, entries, **luts):
        self.kind = kind
        self.frame_count = frame_count
        self.entries = entries     # name -> dict of fields
        self.__dict__.update(luts)


def interpolate(values, start, frame, blend, length, frame_count, rotation=False):
    """MphRead Model.InterpolateAnimation (the game's curve evaluation)."""
    if length == 1:
        return values[start]
    if blend == 1:
        return values[start + frame]
    limit = ((frame_count - 1) >> (blend >> 1)) << (blend >> 1)
    if frame >= limit:
        return values[start + length - (frame_count - limit - (frame - limit))]
    index, rem = divmod(frame, blend)
    if rem == 0:
        return values[start + index]
    first, second = values[start + index], values[start + index + 1]
    if rotation:
        if first - second > math.pi:
            second += 2 * math.pi
        elif first - second < -math.pi:
            first += 2 * math.pi
    return first + (second - first) * (rem / blend)


def _safe_interp(values, start, frame, blend, length, frame_count, rotation=False, default=0.0):
    try:
        return interpolate(values, start, frame, blend, length, frame_count, rotation)
    except IndexError:
        return default


def read_animations(data, nodes):
    """Returns dict(node=[AnimGroup|None], material=[...], texcoord=[...], texture=[...])."""
    r = Reader(data)
    node_off, _unused, mat_off, uv_off, tex_off, count = struct.unpack_from("<5IH", data, 0)

    def offsets(o):
        return [r.u32(o + 4 * i) for i in range(count)] if o else [0] * count

    out = dict(node=[], material=[], texcoord=[], texture=[])
    names = [n.name for n in nodes]
    for o in offsets(node_off):
        if o == 0:
            out["node"].append(None)
            continue
        frames, scale_lut, rot_lut, trans_lut, anim_off = struct.unpack_from("<5I", data, o)
        if not names or anim_off >= o:
            out["node"].append(AnimGroup("node", frames, {}))
            continue
        n_anim = (o - anim_off) // 48
        entries = {}
        for i in range(n_anim):
            a = anim_off + 48 * i
            e = {}
            for j, kind in enumerate(("scale", "rotate", "translate")):
                base = a + 16 * j
                e[kind + "_blend"] = [r.u8(base + k) for k in range(3)]
                e[kind + "_len"] = [r.u16(base + 4 + 2 * k) for k in range(3)]
                e[kind + "_idx"] = [r.u16(base + 10 + 2 * k) for k in range(3)]
            name = names[i] if i < len(names) else f"__no_node_{i:02d}"
            entries[name] = e
        scales = [fx(v) for v in struct.unpack_from(f"<{(rot_lut - scale_lut) // 4}i", data, scale_lut)]
        rots = [v / 65536.0 * 2 * math.pi for v in struct.unpack_from(f"<{(trans_lut - rot_lut) // 2}H", data, rot_lut)]
        trans = [fx(v) for v in struct.unpack_from(f"<{(anim_off - trans_lut) // 4}i", data, trans_lut)]
        out["node"].append(AnimGroup("node", frames, entries, scales=scales, rotations=rots, translations=trans))
    for o in offsets(mat_off):
        if o == 0:
            out["material"].append(None)
            continue
        frames, color_lut, n_anim, anim_off = struct.unpack_from("<4I", data, o)
        entries = {}
        colors = []
        if n_anim:
            for i in range(n_anim):
                a = anim_off + 140 * i
                e = {"material_id": r.u16(a + 138)}
                for j, kind in enumerate(("diffuse", "ambient", "specular")):
                    base = a + 68 + 16 * j
                    e[kind + "_blend"] = [r.u8(base + k) for k in range(3)]
                    e[kind + "_len"] = [r.u16(base + 4 + 2 * k) for k in range(3)]
                    e[kind + "_idx"] = [r.u16(base + 10 + 2 * k) for k in range(3)]
                e["alpha_blend"] = r.u8(a + 132)
                e["alpha_len"] = r.u16(a + 134)
                e["alpha_idx"] = r.u16(a + 136)
                entries[cstr(data[a:a + 64])] = e
            colors = [float(b) for b in data[color_lut:anim_off]]
        out["material"].append(AnimGroup("material", frames, entries, colors=colors))
    for o in offsets(uv_off):
        if o == 0:
            out["texcoord"].append(None)
            continue
        frames, scale_lut, rot_lut, trans_lut, n_anim, anim_off = struct.unpack_from("<6I", data, o)
        entries = {}
        scales = rots = trans = []
        if n_anim:
            for i in range(n_anim):
                a = anim_off + 60 * i
                e = dict(scale_blend=[r.u8(a + 32), r.u8(a + 33)],
                         scale_len=[r.u16(a + 34), r.u16(a + 36)], scale_idx=[r.u16(a + 38), r.u16(a + 40)],
                         rotate_blend=r.u8(a + 42), rotate_len=r.u16(a + 44), rotate_idx=r.u16(a + 46),
                         translate_blend=[r.u8(a + 48), r.u8(a + 49)],
                         translate_len=[r.u16(a + 50), r.u16(a + 52)],
                         translate_idx=[r.u16(a + 54), r.u16(a + 56)])
                entries[cstr(data[a:a + 32])] = e
            scales = [fx(v) for v in struct.unpack_from(f"<{(rot_lut - scale_lut) // 4}i", data, scale_lut)]
            rots = [v / 65536.0 * 2 * math.pi
                    for v in struct.unpack_from(f"<{(trans_lut - rot_lut) // 2}H", data, rot_lut)]
            trans = [fx(v) for v in struct.unpack_from(f"<{(anim_off - trans_lut) // 4}i", data, trans_lut)]
        out["texcoord"].append(AnimGroup("texcoord", frames, entries, scales=scales, rotations=rots,
                                         translations=trans))
    for o in offsets(tex_off):
        if o == 0:
            out["texture"].append(None)
            continue
        frames, n_fi, n_ti, n_pi, n_anim = struct.unpack_from("<5H", data, o)
        fi_off, ti_off, pi_off, anim_off = struct.unpack_from("<4I", data, o + 12)
        entries = {}
        fi = ti = pi = []
        if n_anim:
            for i in range(n_anim):
                a = anim_off + 44 * i
                entries[cstr(data[a:a + 32])] = dict(count=r.u16(a + 32), start=r.u16(a + 34),
                                                     material_id=r.u16(a + 38))
            fi = list(struct.unpack_from(f"<{n_fi}H", data, fi_off))
            ti = list(struct.unpack_from(f"<{n_ti}H", data, ti_off))
            pi = list(struct.unpack_from(f"<{n_pi}H", data, pi_off))
        out["texture"].append(AnimGroup("texture", frames, entries, frame_indices=fi, texture_ids=ti,
                                        palette_ids=pi))
    return out


def node_anim_trs(group, entry, frame):
    """(scale xyz, euler xyz radians, translation xyz) of a node at a frame."""
    fc = group.frame_count
    out = []
    for kind, lut, rot in (("scale", group.scales, False), ("rotate", group.rotations, True),
                           ("translate", group.translations, False)):
        out.append([_safe_interp(lut, entry[kind + "_idx"][k], frame, entry[kind + "_blend"][k],
                                 entry[kind + "_len"][k], fc, rot, 1.0 if kind == "scale" else 0.0)
                    for k in range(3)])
    return out


def material_anim_values(group, entry, frame):
    """(diffuse rgb 0..1, alpha 0..1) at a frame."""
    fc = group.frame_count
    rgb = [_safe_interp(group.colors, entry["diffuse_idx"][k], frame, entry["diffuse_blend"][k],
                        entry["diffuse_len"][k], fc) / 31.0 for k in range(3)]
    a = _safe_interp(group.colors, entry["alpha_idx"], frame, entry["alpha_blend"], entry["alpha_len"], fc,
                     default=31.0) / 31.0
    return rgb, a


def texcoord_anim_values(group, entry, frame):
    """(scale s,t, rotation radians, translation s,t) at a frame."""
    fc = group.frame_count
    ss = [_safe_interp(group.scales, entry["scale_idx"][k], frame, entry["scale_blend"][k],
                       entry["scale_len"][k], fc, default=1.0) for k in range(2)]
    rot = _safe_interp(group.rotations, entry["rotate_idx"], frame, entry["rotate_blend"],
                       entry["rotate_len"], fc, True)
    tt = [_safe_interp(group.translations, entry["translate_idx"][k], frame, entry["translate_blend"][k],
                       entry["translate_len"][k], fc) for k in range(2)]
    return ss, rot, tt


# --------------------------------------------------------------------------- display lists

def parse_dlist(data, offset, size):
    """List of (opcode, [args])."""
    out = []
    p, end = offset, offset + size
    while p < end:
        packed = struct.unpack_from("<I", data, p)[0]
        p += 4
        for _ in range(4):
            op = packed & 0xFF
            packed >>= 8
            n = ARITY.get(op)
            if n is None:
                raise ValueError(f"unknown display list command 0x{op:02X}")
            args = list(struct.unpack_from(f"<{n}I", data, p)) if n else []
            p += 4 * n
            out.append((op, args))
    return out


def run_dlist(cmds, start_color, use_stack):
    """Execute a display list. Returns triangles as a list of vertex dicts (3 per triangle):
    pos (local), nrm (or None), st (texels), color (r,g,b 0..1), mtx (matrix-stack slot), and
    whether the list sets normals / colours."""
    vtx = [0.0, 0.0, 0.0]
    nrm = None
    st = (0.0, 0.0)
    col = tuple(start_color)
    mtx = 0
    prim = -1
    strip = []
    tris = []
    has_normals = has_colors = False

    def emit():
        return (tuple(vtx), nrm, st, col, mtx)

    for op, a in cmds:
        if op == OP_MTX_RESTORE:
            mtx = a[0] if use_stack else 0
        elif op == OP_COLOR:
            col = rgb15(a[0])
            has_colors = True
        elif op == OP_DIF_AMB:
            # MPH only sets the diffuse here (zero ambient), for lit meshes: it's their colour
            col = rgb15(a[0])
            has_colors = True
        elif op == OP_NORMAL:
            v = a[0]
            nrm = (sx(v, 10) / 512.0, sx(v >> 10, 10) / 512.0, sx(v >> 20, 10) / 512.0)
            has_normals = True
        elif op == OP_TEXCOORD:
            v = a[0]
            st = (sx(v, 16) / 16.0, sx(v >> 16, 16) / 16.0)
        elif op in (OP_VTX_16, OP_VTX_10, OP_VTX_XY, OP_VTX_XZ, OP_VTX_YZ, OP_VTX_DIFF):
            v = a[0]
            if op == OP_VTX_16:
                vtx = [fx(sx(v, 16)), fx(sx(v >> 16, 16)), fx(sx(a[1], 16))]
            elif op == OP_VTX_10:
                vtx = [sx(v, 10) / 64.0, sx(v >> 10, 10) / 64.0, sx(v >> 20, 10) / 64.0]
            elif op == OP_VTX_XY:
                vtx = [fx(sx(v, 16)), fx(sx(v >> 16, 16)), vtx[2]]
            elif op == OP_VTX_XZ:
                vtx = [fx(sx(v, 16)), vtx[1], fx(sx(v >> 16, 16))]
            elif op == OP_VTX_YZ:
                vtx = [vtx[0], fx(sx(v, 16)), fx(sx(v >> 16, 16))]
            else:
                vtx = [vtx[0] + fx(sx(v, 10)), vtx[1] + fx(sx(v >> 10, 10)), vtx[2] + fx(sx(v >> 20, 10))]
            if prim >= 0:
                strip.append(emit())
        elif op == OP_BEGIN:
            prim = a[0] & 3
            strip = []
        elif op == OP_END:
            _triangulate(prim, strip, tris)
            prim = -1
            strip = []
    if prim >= 0 and strip:
        _triangulate(prim, strip, tris)
    return tris, has_normals, has_colors


def _triangulate(prim, v, tris):
    if prim == 0:      # triangles
        for i in range(0, len(v) - 2, 3):
            tris += [v[i], v[i + 1], v[i + 2]]
    elif prim == 1:    # quads
        for i in range(0, len(v) - 3, 4):
            tris += [v[i], v[i + 1], v[i + 2], v[i + 2], v[i + 3], v[i]]
    elif prim == 2:    # triangle strip
        for i in range(len(v) - 2):
            if i % 2:
                tris += [v[i + 2], v[i + 1], v[i]]
            else:
                tris += [v[i], v[i + 1], v[i + 2]]
    elif prim == 3:    # quad strip
        for i in range(0, len(v) - 3, 2):
            tris += [v[i], v[i + 1], v[i + 2], v[i + 3], v[i + 2], v[i + 1]]


# --------------------------------------------------------------------------- model

class Model:
    def __init__(self, name, data):
        self.name = name
        self.data = data
        r = Reader(data)
        self.header = h = read_header(r)
        self.scale = h["scale_base"] * (1 << h["scale_factor"])
        self.nodes = [Node(r, h["node_offset"] + 240 * i, i) for i in range(h["node_count"])] \
            if h["node_offset"] else []
        self.meshes = [struct.unpack_from("<HH", data, h["mesh_offset"] + 4 * i) for i in range(h["mesh_count"])] \
            if h["mesh_offset"] else []
        self.materials = [Material(r, h["material_offset"] + 132 * i, i) for i in range(h["material_count"])] \
            if h["material_offset"] else []
        self.dlists = []
        for i in range(h["mesh_count"]):
            o = h["dlist_offset"] + 32 * i
            off, size = struct.unpack_from("<II", data, o)
            self.dlists.append(parse_dlist(data, off, size))
        self.node_weights = list(struct.unpack_from(f"<{h['node_weight_count']}i", data, h["node_weight_offset"])) \
            if h["node_weight_offset"] and h["node_weight_count"] else []
        self.recolors = []
        self.anims = dict(node=[], material=[], texcoord=[], texture=[])
        self.texture_matrices = {}
        self.warnings = []

    # ---- textures

    def load_recolors(self, files, recolors, name=None):
        """recolors: list of dict(name, model, texture, palette, replace, replace_ids) (models.tsv).
        files: ndsfs.GameFiles."""
        name = name or self.name
        for rc in recolors:
            model_bytes = files.read(rc["model"])
            tex_h, pal_h = read_textures(model_bytes)
            tex_h, pal_h = list(tex_h), list(pal_h)
            tex_h, pal_h = _fix_ids(name, rc["name"], tex_h, pal_h)
            tex_bytes = model_bytes if rc["texture"] == rc["model"] else files.read(rc["texture"])
            pal_bytes = tex_bytes
            if rc["palette"] != rc["texture"] and not rc["replace_ids"]:
                pal_bytes = files.read(rc["palette"])
                _t, pal_h = read_textures(pal_bytes)
            textures = []
            for t in tex_h:
                try:
                    textures.append(decode_texture(t, tex_bytes))
                except (ValueError, struct.error) as e:
                    self.warnings.append(f"{rc['name']}: texture {len(textures)}: {e}")
                    textures.append(TexData(t, np.zeros((t.height, t.width), np.uint16),
                                            np.zeros((t.height, t.width), np.uint8)))
            palettes = []
            for p in pal_h:
                try:
                    palettes.append(decode_palette(p, pal_bytes) if p is not None else np.zeros(0, np.uint16))
                except (ValueError, struct.error):
                    palettes.append(np.zeros(0, np.uint16))
            if name in ("Alimbic_Power", "Generic_Power", "Ice_Power", "Lava_Power"):
                textures, palettes = self._power_fix(files, name, textures, palettes)
            if rc["replace_ids"]:
                rp = rc["replace"] or rc["palette"]
                rbytes = files.read(rp)
                _t, rpal = read_textures(rbytes)
                rdata = [decode_palette(p, rbytes) for p in rpal]
                for src, dsts in rc["replace_ids"].items():
                    if src < len(rdata):
                        for d in dsts:
                            while len(palettes) <= d:
                                palettes.append(np.zeros(0, np.uint16))
                            palettes[d] = rdata[src]
            self.recolors.append(Recolor(rc["name"], textures, palettes))

    def _power_fix(self, files, name, textures, palettes):
        """MphRead's fix for the area 'Power' pickups: texture 8 is Ruins_Power's, with a fixed palette."""
        try:
            ruins = Model("Ruins_Power", files.read("models/Ruins_Power_mdl_Model.bin"))
            ruins.load_recolors(files, [dict(name="default", model="models/RuinsEquipTextureShare_img_Model.bin",
                                             texture="models/RuinsEquipTextureShare_img_Model.bin",
                                             palette="models/RuinsEquipTextureShare_img_Model.bin",
                                             replace="", replace_ids={})], "Ruins_Power")
            tex8 = ruins.recolors[0].textures[8]
        except Exception as e:     # noqa: BLE001 - best effort, like the game data
            self.warnings.append(f"power fix: {e}")
            return textures, palettes
        pal8 = np.array(POWER_PALETTES[name], np.uint16)
        textures, palettes = list(textures), list(palettes)
        if name == "Lava_Power":
            textures.append(tex8)
            palettes.append(pal8)
        else:
            if len(textures) > 8:
                textures[8] = tex8
            if len(palettes) > 8:
                palettes[8] = pal8
        return textures, palettes

    # ---- animations

    def load_animations(self, files, path, share=None):
        for p in (path, share):
            if not p:
                continue
            try:
                data = files.read(p)
            except FileNotFoundError:
                self.warnings.append(f"animation file not found: {p}")
                continue
            try:
                a = read_animations(data, self.nodes)
            except (struct.error, IndexError, ValueError) as e:
                self.warnings.append(f"bad animation file {p}: {e}")
                continue
            for k in self.anims:
                self.anims[k] += a[k]

    # ---- geometry

    def joint_of(self, node, mtx):
        if self.node_weights:
            if 0 <= mtx < len(self.node_weights):
                return self.node_weights[mtx]
            return self.node_weights[0]
        return node.index

    def node_meshes(self):
        """[(node, mesh index)] for every mesh, in node order; meshes no node owns are given
        to node 0 (or None if the model has no nodes)."""
        out, owned = [], set()
        for n in self.nodes:
            for m in n.mesh_ids():
                if 0 <= m < len(self.meshes) and m not in owned:
                    owned.add(m)
                    out.append((n, m))
        for m in range(len(self.meshes)):
            if m not in owned:
                out.append((self.nodes[0] if self.nodes else None, m))
        return out


def _fix_ids(name, recolor, tex, pal):
    """MphRead's ApplyFixes id swaps (Read.ReadModel)."""
    if name in ("Guardian_lod0", "Guardian_lod1") and recolor != "pal_01":
        if recolor in ("pal_02", "pal_03", "pal_04") and len(tex) >= 8 and len(pal) >= 8:
            t, p = list(tex), list(pal)
            a, b, c, d = {"pal_02": (5, 4, 4, 0), "pal_03": (6, 3, 5, 1), "pal_04": (7, 2, 6, 2)}[recolor]
            t[0], t[1], p[7], p[3] = t[a], t[b], p[c], p[d]
            return t, p
        if recolor in ("pal_Team01", "pal_Team02", "pal_team01", "pal_team02") and len(tex) >= 2 and len(pal) >= 2:
            return [tex[1], tex[0]], [None, None, None, pal[0], None, None, None, pal[1]]
    if name in ("Alimbic_Power", "Lava_Power", "Ruins_Power"):
        t, p = list(tex), list(pal)
        try:
            if name == "Alimbic_Power":
                t[1], p[1] = t[0], p[0]
            elif name == "Lava_Power":
                t[1], p[1] = t[2], p[2]
            else:
                t[0], p[0] = t[1], p[1]
        except IndexError:
            pass
        return t, p
    return tex, pal
