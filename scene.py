"""
Turn a parsed MPH model into an export-neutral scene: objects (one per model node that has
meshes) made of per-material primitives, the skeleton (model nodes as joints), materials,
images per recolor, and the node animations baked per frame.

Coordinates: the game's own units (4096 = 1.0 in the fixed-point data), Y up, which the
exporters write as metres. The model's scale factor (header ScaleBase * 2^ScaleFactor) is
applied to the vertices; node and animation translations are in the same scaled units
already (the game divides them by the scale and then scales the whole model).

Modes:
  static   no node animation: vertices baked in their pose, one object per node, no skeleton
  skinned  node animations exist: model nodes become joints, each vertex is bound (weight 1)
           to its node (the matrix-stack node of the display list, or the node owning the mesh)
Rooms never use their node transforms in game (vertices are already in room space), so their
nodes rest at the identity; animated room parts get joints the same way.
"""
import math

import numpy as np

import mphmodel as M

FPS = 30     # the game advances animations once per 30 Hz frame


# --------------------------------------------------------------------------- math

def qmul(a, b):
    aw, ax, ay, az = np.moveaxis(np.asarray(a, float), -1, 0)
    bw, bx, by, bz = np.moveaxis(np.asarray(b, float), -1, 0)
    return np.stack([aw * bw - ax * bx - ay * by - az * bz,
                     aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw], -1)


def euler_quat(x, y, z):
    """Rotation about X, then Y, then Z (the game's order), as w,x,y,z."""
    qx = np.array([math.cos(x / 2), math.sin(x / 2), 0, 0])
    qy = np.array([math.cos(y / 2), 0, math.sin(y / 2), 0])
    qz = np.array([math.cos(z / 2), 0, 0, math.sin(z / 2)])
    return qmul(qz, qmul(qy, qx))


def quat_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def mat_quat(m):
    t = np.trace(m)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    q = np.array(q)
    return q / np.linalg.norm(q)


def trs_matrix(t, q, s):
    m = np.eye(4)
    m[:3, :3] = quat_mat(q) * np.asarray(s)[None, :]
    m[:3, 3] = t
    return m


def game_node_matrix(scale, angle, position):
    """The game's node matrix (MphRead Model.ComputeNodeTransforms), as a column-vector 4x4.
    It is scale, then rotation X, Y, Z, then translation, except for one term the game gets
    wrong (kept: it's what the game shows; it only matters when Y and Z rotations are both set)."""
    sx_, sy_, sz_ = np.sin(angle)
    cx, cy, cz = np.cos(angle)
    r = np.zeros((4, 4))     # row-vector form, as in the game
    r[0, :3] = scale[0] * np.array([cy * cz, cy * sz_, -sy_])
    r[1, :3] = scale[1] * np.array([sx_ * sy_ * cz - cx * sz_, sx_ * sy_ * sz_ + cx * cz, sx_ * cy])
    v19 = cx * sz_
    r[2, :3] = scale[2] * np.array([cx * cz * sy_ + sx_ * sz_, v19 * sy_ + v19 * sy_ - sx_ * cz, cx * cy])
    r[3, :3] = position
    r[3, 3] = 1
    return r.T


def decompose(m):
    """4x4 -> (t, q, s); the rotation is the nearest proper rotation."""
    t = m[:3, 3].copy()
    a = m[:3, :3]
    s = np.linalg.norm(a, axis=0)
    s[s < 1e-12] = 1e-12
    r = a / s[None, :]
    if np.linalg.det(r) < 0:
        s[0] = -s[0]
        r[:, 0] = -r[:, 0]
    u, _w, vt = np.linalg.svd(r)
    r = u @ vt
    return t, mat_quat(r), s


# --------------------------------------------------------------------------- scene

class Prim:
    def __init__(self, material):
        self.material = material
        self.pos, self.nrm, self.uv, self.col, self.joint, self.tris = [], [], [], [], [], []
        self.keys = {}


class Scene:
    pass


def node_anim_groups(model):
    """[(index, group)] node animation groups that animate at least one of the model's nodes."""
    names = {n.name for n in model.nodes}
    out = []
    for i, g in enumerate(model.anims["node"]):
        if g is not None and g.frame_count > 0 and any(k in names for k in g.entries):
            out.append((i, g))
    return out


def build_scene(model, is_room=False, node_filter=None, anim_names=None, keep_disabled=True, face_front=True,
                rest_anim=None, object_of=None, object_names=None):
    sc = Scene()
    sc.name = model.name
    sc.is_room = is_room
    nodes = model.nodes
    nn = len(nodes)
    s = model.scale
    groups = node_anim_groups(model) if nn else []
    sc.skinned = bool(groups)
    sc.warnings = list(model.warnings)

    # ---- rest pose (local matrices) and world matrices
    local = []
    for n in nodes:
        if is_room:
            local.append(np.eye(4))
        else:
            local.append(game_node_matrix(n.scale, n.angle, n.position))
    # models whose node rest pose isn't what the game shows (the arm cannons' parts lie apart
    # until an animation puts them together): rest in the first frame of the given animation
    sc.rest_anim = None
    if rest_anim is not None and 0 <= rest_anim < len(model.anims["node"]):
        g = model.anims["node"][rest_anim]
        if g is not None and g.frame_count > 0:
            for i, n in enumerate(nodes):
                e = g.entries.get(n.name)
                if e is not None:
                    sv, rot, tr = M.node_anim_trs(g, e, 0)
                    local[i] = trs_matrix(tr, euler_quat(*rot), sv)
            sc.rest_anim = rest_anim
    world = [None] * nn

    def get_world(i, depth=0):
        if world[i] is None:
            p = nodes[i].parent
            if 0 <= p < nn and p != i and depth < nn:
                world[i] = get_world(p, depth + 1) @ local[i]
            else:
                world[i] = local[i]
        return world[i]

    for i in range(nn):
        get_world(i)
    sc.joints = []
    for i, n in enumerate(nodes):
        t, q, sv = decompose(local[i])
        p = n.parent if 0 <= n.parent < nn and n.parent != i else -1
        sc.joints.append(dict(name=n.name, parent=p, t=t, q=q, s=sv, billboard=n.billboard,
                              enabled=n.enabled))
    # world matrices of the decomposed rest pose (what the exporters' skeletons produce)
    jw = [None] * nn

    def get_jw(i, depth=0):
        if jw[i] is None:
            j = sc.joints[i]
            m = trs_matrix(j["t"], j["q"], j["s"])
            jw[i] = get_jw(j["parent"], depth + 1) @ m if j["parent"] >= 0 and depth < nn else m
        return jw[i]

    for i in range(nn):
        get_jw(i)
    sc.joint_world = jw

    # ---- materials and images
    sc.recolors = [rc.name for rc in model.recolors]
    rc0 = model.recolors[0] if model.recolors else None
    sc.materials = []
    for mat in model.materials:
        tex = None
        if rc0 is not None and 0 <= mat.texture_id < len(rc0.textures):
            th = rc0.textures[mat.texture_id]
            if th.width and th.height:
                tex = (mat.texture_id, mat.palette_id)
        images = []
        for rc in model.recolors:
            images.append(rc.rgba(*tex) if tex else None)
        if tex and all(im is None for im in images):
            sc.warnings.append(f"material {mat.name}: texture {tex[0]} / palette {tex[1]} can't be resolved")
            tex = None
        sc.materials.append(dict(mat=mat, name=mat.name or f"material{mat.index}", tex=tex, images=images,
                                 tex_size=(rc0.textures[tex[0]].width, rc0.textures[tex[0]].height) if tex else None,
                                 tex_format=rc0.textures[tex[0]].format if tex else None))

    # ---- geometry
    use_stack = bool(model.node_weights) and not is_room
    W = np.array(world) if nn else np.eye(4)[None]
    W3 = W[:, :3, :3]
    det = np.linalg.det(W3)
    NW = np.array([np.linalg.inv(m).T if abs(d) > 1e-12 else np.eye(3) for m, d in zip(W3, det)])
    raw = {}            # (node index, material) -> list of per-display-list arrays
    order = []
    for node, mi in model.node_meshes():
        if node_filter is not None and node is not None and not node_filter(node):
            continue
        mat_id, dl_id = model.meshes[mi]
        if mat_id >= len(model.materials) or dl_id >= len(model.dlists):
            sc.warnings.append(f"mesh {mi}: bad material/display list id")
            continue
        mat = model.materials[mat_id]
        start_col = tuple(c / 31.0 for c in mat.diffuse)
        tris, _has_n, _has_c = M.run_dlist(model.dlists[dl_id], start_col, use_stack)
        if not tris:
            continue
        key = (node.index if node is not None else -1, mat_id)
        if object_of is not None and node is not None:
            key = (object_of(node), mat_id)       # several nodes' meshes make one object
        if key not in raw:
            raw[key] = []
            order.append(key)
        pos = np.array([v[0] for v in tris], np.float64)
        nrm = np.array([v[1] if v[1] is not None else (np.nan, np.nan, np.nan) for v in tris], np.float64)
        st = np.array([v[2] for v in tris], np.float64)
        col = np.array([v[3] for v in tris], np.float64)
        mtx = np.array([v[4] for v in tris], np.int64)
        if nn:
            if node is None:
                jnt = np.zeros(len(tris), np.int64)
            elif model.node_weights:
                nw = np.array(model.node_weights, np.int64)
                jnt = nw[np.clip(mtx, 0, len(nw) - 1)]
            else:
                jnt = np.full(len(tris), node.index, np.int64)
            jnt[(jnt < 0) | (jnt >= nn)] = 0
        else:
            jnt = np.zeros(len(tris), np.int64)
        raw[key].append((pos, nrm, st, col, jnt))

    objects = {}
    for key in order:
        ni, mat_id = key
        mat = model.materials[mat_id]
        smat = sc.materials[mat_id]
        pos, nrm, st, col, jnt = (np.concatenate(x) for x in zip(*raw[key]))
        # bake into the rest pose
        Wj = W[jnt] if nn else np.broadcast_to(W[0], (len(pos), 4, 4))
        p = np.einsum("nij,nj->ni", Wj[:, :3, :3], pos * s) + Wj[:, :3, 3]
        has_n = ~np.isnan(nrm[:, 0])
        n3 = np.full_like(nrm, np.nan)
        if has_n.any():
            NWj = NW[jnt[has_n]] if nn else np.broadcast_to(NW[0], (int(has_n.sum()), 3, 3))
            t = np.einsum("nij,nj->ni", NWj, nrm[has_n])
            ln = np.linalg.norm(t, axis=1, keepdims=True)
            n3[has_n] = np.where(ln > 1e-12, t / np.maximum(ln, 1e-12), np.nan)
        tw, th = smat["tex_size"] or (1, 1)
        uv = st / np.array([tw, th], np.float64)
        if smat["tex"] and mat.texgen == M.TEXGEN_TEXCOORD:
            ua, ut = mat.uv_matrix()
            uv = uv @ ua + ut
        tri = np.arange(len(p)).reshape(-1, 3)
        if mat.culling == M.CULL_FRONT:
            # the game culls front faces here: turn the triangles around so that ordinary
            # back-face culling shows the same side
            tri = tri[:, [0, 2, 1]]
            n3 = -n3
        # smooth normals for display lists without NORMAL commands (unlit meshes)
        miss = np.isnan(n3[:, 0])
        if miss.any():
            fn = np.cross(p[tri[:, 1]] - p[tri[:, 0]], p[tri[:, 2]] - p[tri[:, 0]])
            pk = np.round(p, 5)
            _u, inv = np.unique(pk, axis=0, return_inverse=True)
            inv = inv.reshape(-1)
            acc = np.zeros((len(_u), 3))
            for c in range(3):
                np.add.at(acc, inv[tri[:, c]], fn)
            sm = acc[inv]
            ln = np.linalg.norm(sm, axis=1, keepdims=True)
            sm = np.where(ln > 1e-12, sm / np.maximum(ln, 1e-12), np.array([0.0, 1.0, 0.0]))
            n3[miss] = sm[miss]
        # merge identical vertices
        keyarr = np.concatenate([np.round(p, 6), np.round(n3, 4), np.round(uv, 6), np.round(col, 4),
                                 jnt[:, None].astype(np.float64)], 1)
        _u, first, inv = np.unique(keyarr, axis=0, return_index=True, return_inverse=True)
        inv = inv.reshape(-1)
        newtri = inv[tri]
        good = (newtri[:, 0] != newtri[:, 1]) & (newtri[:, 1] != newtri[:, 2]) & (newtri[:, 0] != newtri[:, 2])
        newtri = newtri[good]
        if not len(newtri):
            continue
        pr = Prim(mat_id)
        pr.pos = p[first].astype(np.float32)
        pr.nrm = n3[first].astype(np.float32)
        pr.uv = uv[first].astype(np.float32)
        pr.col = col[first].astype(np.float32)
        pr.joint = jnt[first].astype(np.uint16)
        pr.tris = newtri.astype(np.uint32)
        del pr.keys
        if ni not in objects:
            node = nodes[ni] if ni >= 0 else None
            oname = node.name if node is not None else model.name
            if object_names and oname in object_names:
                oname = object_names[oname]
            objects[ni] = dict(name=oname, node=ni, prims=[],
                               enabled=node.enabled if node is not None else True)
        objects[ni]["prims"].append(pr)
    sc.objects = [objects[k] for k in sorted(objects)]
    for o in sc.objects:
        o["prims"].sort(key=lambda pr: pr.material)

    # vertex colours: a material whose vertices all have one colour gets it as its own colour
    # (so OBJ viewers, which ignore vertex colours, show it); otherwise colours are per vertex
    for mi, smat in enumerate(sc.materials):
        cols = [pr.col for o in sc.objects for pr in o["prims"] if pr.material == mi]
        if not cols:
            smat["used"] = False
            continue
        smat["used"] = True
        allc = np.concatenate(cols)
        if np.allclose(allc, allc[0], atol=1e-6):
            smat["color"] = tuple(float(c) for c in allc[0])
            smat["vertex_colors"] = False
        else:
            smat["color"] = (1.0, 1.0, 1.0)
            smat["vertex_colors"] = True
        mat = smat["mat"]
        smat["alpha"] = min(mat.alpha, 31) / 31.0
        semi = cut = False
        for im in smat["images"]:
            if im is not None:
                a = im[..., 3]
                semi |= bool(np.any((a > 0) & (a < 255)))
                cut |= bool(np.any(a == 0))
        smat["blend"] = "BLEND" if (smat["alpha"] < 1.0 or semi) else ("MASK" if cut else "OPAQUE")
        smat["double_sided"] = mat.culling == M.CULL_NONE
        # full-lit and unshaded, as every PS1/DS ripper writes its models: the colour a lit
        # material's vertices get is its diffuse colour, what it shows in full light
        smat["unlit"] = True
        smat["lit_in_game"] = mat.lighting != 0
        smat["env_map"] = mat.texgen == M.TEXGEN_NORMAL and smat["tex"] is not None
    sc.materials_used = [i for i, m in enumerate(sc.materials) if m.get("used")]

    # ---- animations
    # An animation index plays a node group, a material (colour) group and a texcoord (UV)
    # group of that index together; each becomes one clip.
    sc.animations = []
    n_index = max([len(v) for v in model.anims.values()] + [0])
    node_groups = dict(groups)
    used = set(sc.materials_used)
    by_name = {}
    for mi, smat in enumerate(sc.materials):
        if mi in used:
            by_name.setdefault(smat["mat"].name, []).append(mi)
    for gi in range(n_index):
        ch, uv, color = {}, {}, {}
        frames = 0
        g = node_groups.get(gi) if sc.skinned else None
        if g is not None:
            F = g.frame_count
            for j, n in enumerate(nodes):
                e = g.entries.get(n.name)
                if e is None:
                    continue
                T = np.zeros((F, 3))
                Q = np.zeros((F, 4))
                S = np.zeros((F, 3))
                for f in range(F):
                    sc_, rot, tr = M.node_anim_trs(g, e, f)
                    S[f] = sc_
                    Q[f] = euler_quat(*rot)
                    T[f] = tr
                for f in range(1, F):
                    if np.dot(Q[f], Q[f - 1]) < 0:
                        Q[f] = -Q[f]
                ch[j] = (T, Q, S)
            if ch:
                frames = max(frames, F)
        tg = model.anims["texcoord"][gi] if gi < len(model.anims["texcoord"]) else None
        if tg is not None and tg.entries and tg.frame_count > 0:
            for mname, e in tg.entries.items():
                for mi in by_name.get(mname, []):
                    smat = sc.materials[mi]
                    if not smat["tex"] or smat["env_map"]:
                        continue
                    uv[mi] = uv_anim_curves(tg, e, smat)
                    frames = max(frames, tg.frame_count)
        mg = model.anims["material"][gi] if gi < len(model.anims["material"]) else None
        if mg is not None and mg.entries and mg.frame_count > 0:
            for mname, e in mg.entries.items():
                for mi in by_name.get(mname, []):
                    smat = sc.materials[mi]
                    mat = smat["mat"]
                    F = mg.frame_count
                    rgb = np.zeros((F, 3))
                    alpha = np.zeros(F)
                    for f in range(F):
                        c, al = M.material_anim_values(mg, e, f)
                        rgb[f], alpha[f] = c, al
                    rgb = np.clip(rgb, 0, 1)
                    alpha = np.clip(alpha, 0, 1)
                    if mat.anim_flags & 1 or smat["vertex_colors"]:    # DisableColor / colours per vertex
                        rgb[:] = smat["color"]
                    if mat.anim_flags & 2:                              # DisableAlpha
                        alpha[:] = smat["alpha"]
                    if np.allclose(rgb, smat["color"], atol=1e-4) and np.allclose(alpha, smat["alpha"], atol=1e-4):
                        continue
                    if alpha.min() < 1.0:
                        smat["blend"] = "BLEND"        # the game draws it translucent while alpha < 1
                    color[mi] = (rgb, alpha)
                    frames = max(frames, F)
        if not (ch or uv or color):
            continue
        name = (anim_names or {}).get(gi) or f"anim_{gi:02d}"
        sc.animations.append(dict(index=gi, name=name, frames=frames, fps=FPS, channels=ch, uv=uv, color=color))
    if face_front:
        turn_around(sc)
    return sc


def _uv_mat3(lin, off):
    m = np.eye(3)
    m[:2, :2] = lin
    m[:2, 2] = off
    return m


def uv_anim_curves(group, entry, smat):
    """Per-frame KHR_texture_transform (offset, rotation, scale) for a texcoord animation.

    The game transforms the UVs with scale, then rotation about the texture centre, then
    translation (MphRead Model.AnimateTexcoords), and this replaces the material's own UV
    matrix, which the exported UVs already have applied: so the transform written is the
    animation's after undoing the material matrix."""
    mat = smat["mat"]
    base = np.eye(3)
    if mat.texgen == M.TEXGEN_TEXCOORD:
        ua, ut = mat.uv_matrix()            # row-vector form: uv @ ua + ut
        base = _uv_mat3(ua.T, ut)
    base_inv = np.linalg.inv(base) if abs(np.linalg.det(base)) > 1e-12 else np.eye(3)
    F = group.frame_count
    off = np.zeros((F, 2))
    rot = np.zeros(F)
    scl = np.zeros((F, 2))
    c = np.array([0.5, 0.5])
    for f in range(F):
        ss, r, tt = M.texcoord_anim_values(group, entry, f)
        R = np.array([[math.cos(r), -math.sin(r)], [math.sin(r), math.cos(r)]])
        A = _uv_mat3(R @ np.diag(ss), c - R @ c + np.array(tt))
        C = A @ base_inv
        L = C[:2, :2]
        ang = math.atan2(L[1, 0], L[0, 0])
        Rc = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
        sd = np.diag(Rc.T @ L)
        off[f], rot[f], scl[f] = C[:2, 2], ang, sd
    rot = np.unwrap(rot)
    return off, rot, scl


def turn_around(sc):
    """Turn the scene 180 degrees about Y. The game's models face -Z; glTF wants the front
    facing +Z (and importers then show it from the front: Blender's front view, -Y)."""
    flip = np.array([-1.0, 1.0, -1.0])
    R = np.diag([-1.0, 1.0, -1.0, 1.0])
    for obj in sc.objects:
        for pr in obj["prims"]:
            pr.pos = (pr.pos * flip).astype(np.float32)
            pr.nrm = (pr.nrm * flip).astype(np.float32)
    qflip = np.array([1.0, -1.0, 1.0, -1.0])     # conjugating by a half turn about Y
    for j in sc.joints:
        j["t"] = j["t"] * flip
        j["q"] = j["q"] * qflip
    sc.joint_world = [R @ m @ R for m in sc.joint_world]
    for a in sc.animations:
        a["channels"] = {j: (T * flip, Q * qflip, S) for j, (T, Q, S) in a["channels"].items()}


def texture_animation_frames(model, sc):
    """Distinct (texture, palette) pairs that texture (flipbook) animations show, per material:
    {material index: [(anim index, [(frame, tex, pal), ...])]}."""
    out = {}
    names = {m.name: i for i, m in enumerate(model.materials)}
    for ai, g in enumerate(model.anims["texture"]):
        if g is None or not g.entries:
            continue
        for mname, e in g.entries.items():
            mi = names.get(mname)
            if mi is None:
                continue
            seq = []
            for k in range(e["start"], e["start"] + e["count"]):
                if k < len(g.frame_indices) and k < len(g.texture_ids) and k < len(g.palette_ids):
                    seq.append((g.frame_indices[k], g.texture_ids[k], g.palette_ids[k]))
            if seq:
                out.setdefault(mi, []).append((ai, g.frame_count, seq))
    return out
