"""
Writers: glTF 2.0 (.gltf + .bin), COLLADA 1.4.1 (.dae), Wavefront (.obj + .mtl), PNG.

No format holds its textures: they reference the PNG files written next to them, as The
Models Resource asks. A model with several recolors (palette swaps, team colours) gets
one set of files per recolor; the recolors' .gltf files share one .bin.
"""
import hashlib
import json
import os
import struct
from xml.sax.saxutils import escape

import numpy as np
from PIL import Image

import mphmodel as M
from scene import trs_matrix

GENERATOR = "mphdsrip"
UNLIT = "KHR_materials_unlit"
TEXTRANS = "KHR_texture_transform"
POINTER = "KHR_animation_pointer"
WRAP_GL = {M.REPEAT_CLAMP: 33071, M.REPEAT_REPEAT: 10497, M.REPEAT_MIRROR: 33648}
WRAP_DAE = {M.REPEAT_CLAMP: "CLAMP", M.REPEAT_REPEAT: "WRAP", M.REPEAT_MIRROR: "MIRROR"}


def safe(s):
    out = "".join(c if c.isalnum() or c in "-_.+" else "_" for c in s)
    return out or "unnamed"


# --------------------------------------------------------------------------- textures

class TextureSet:
    """PNG files for every recolor of a scene. Identical images are written once."""

    def __init__(self, folder, base, sc):
        self.folder, self.base, self.sc = folder, base, sc
        self.by_hash = {}
        self.files = {}          # (recolor, material) -> file name
        self.written = []
        multi = len(sc.recolors) > 1
        for r, rname in enumerate(sc.recolors):
            for mi in sc.materials_used:
                m = sc.materials[mi]
                if not m["tex"] or m["images"][r] is None:
                    continue
                im = m["images"][r]
                h = hashlib.sha1(im.tobytes() + bytes(str(im.shape), "ascii")).hexdigest()
                if h not in self.by_hash:
                    t, p = m["tex"]
                    tag = f"tex{t:02d}" if m["tex_format"] == M.TEX_DIRECT else f"tex{t:02d}_pal{p:02d}"
                    fn = f"{base}_{safe(rname)}_{tag}.png" if multi else f"{base}_{tag}.png"
                    if fn in self.written:
                        fn = fn[:-4] + f"_{h[:6]}.png"
                    Image.fromarray(im, "RGBA").save(os.path.join(folder, fn))
                    self.written.append(fn)
                    self.by_hash[h] = fn
                self.files[(r, mi)] = self.by_hash[h]
        self.mirrored = {}

    def get(self, r, mi):
        return self.files.get((r, mi))

    def mirrored_for_obj(self, r, mi):
        """For OBJ (no mirrored-repeat wrapping): the texture with its mirror image appended along
        each mirrored axis, and the UV scale that goes with it."""
        fn = self.get(r, mi)
        mat = self.sc.materials[mi]["mat"]
        ms, mt = mat.repeat_s == M.REPEAT_MIRROR, mat.repeat_t == M.REPEAT_MIRROR
        if fn is None or not (ms or mt):
            return fn, (1.0, 1.0)
        key = (fn, ms, mt)
        if key not in self.mirrored:
            im = np.array(Image.open(os.path.join(self.folder, fn)))
            if ms:
                im = np.concatenate([im, im[:, ::-1]], 1)
            if mt:
                im = np.concatenate([im, im[::-1]], 0)
            out = fn[:-4] + "_mirror" + ("S" if ms else "") + ("T" if mt else "") + ".png"
            Image.fromarray(im, "RGBA").save(os.path.join(self.folder, out))
            self.written.append(out)
            self.mirrored[key] = out
        return self.mirrored[key], (0.5 if ms else 1.0, 0.5 if mt else 1.0)


# --------------------------------------------------------------------------- glTF

class _Buf:
    def __init__(self):
        self.data = bytearray()
        self.views = []
        self.accessors = []

    def view(self, raw, target=None):
        while len(self.data) % 4:
            self.data.append(0)
        v = dict(buffer=0, byteOffset=len(self.data), byteLength=len(raw))
        if target:
            v["target"] = target
        self.data += raw
        self.views.append(v)
        return len(self.views) - 1

    def accessor(self, arr, ctype, typ, target=None, minmax=False):
        arr = np.ascontiguousarray(arr)
        a = dict(bufferView=self.view(arr.tobytes(), target), componentType=ctype,
                 count=int(arr.shape[0]), type=typ)
        if minmax:
            flat = arr.reshape(arr.shape[0], -1)
            a["min"] = [float(x) for x in flat.min(axis=0)]
            a["max"] = [float(x) for x in flat.max(axis=0)]
        self.accessors.append(a)
        return len(self.accessors) - 1


def _anim_keys(a):
    """Key times: one per game frame, the last frame held for one frame so the clip lasts
    frames/30 s (loops cycle at the game's speed)."""
    F = a["frames"]
    return np.arange(F + 1, dtype=np.float32) / a["fps"]


def _hold(arr):
    return np.concatenate([arr, arr[-1:]], 0)


def blender_safe_color_anim(smat):
    """Blender's glTF importer (4.4 and 5.0) fails the whole import on some baseColorFactor
    animations (io_scene_gltf2/blender/imp/animation_pointer.py): on a lit textured material
    (base_color_socket.links), and on an unlit material without an alpha socket, i.e. not
    BLEND (alpha_socket unset). With blender_safe, those animations are left out."""
    if smat["unlit"]:
        return smat["blend"] == "BLEND"
    return not smat["tex"]


class GltfGeometry:
    """The buffer part of the glTF, shared by every recolor's .gltf."""

    def __init__(self, sc, blender_safe=False):
        self.sc = sc
        buf = self.buf = _Buf()
        self.prim_acc = []    # per object: list of (material, attributes dict, indices acc)
        for obj in sc.objects:
            plist = []
            for pr in obj["prims"]:
                smat = sc.materials[pr.material]
                attrs = dict(POSITION=buf.accessor(pr.pos, 5126, "VEC3", 34962, True),
                             NORMAL=buf.accessor(pr.nrm, 5126, "VEC3", 34962))
                if smat["tex"]:
                    attrs["TEXCOORD_0"] = buf.accessor(pr.uv, 5126, "VEC2", 34962)
                if smat["vertex_colors"]:
                    attrs["COLOR_0"] = buf.accessor(pr.col, 5126, "VEC3", 34962)
                if sc.skinned:
                    n = len(pr.pos)
                    j = np.zeros((n, 4), np.uint16)
                    j[:, 0] = pr.joint
                    w = np.zeros((n, 4), np.float32)
                    w[:, 0] = 1
                    attrs["JOINTS_0"] = buf.accessor(j, 5123, "VEC4", 34962)
                    attrs["WEIGHTS_0"] = buf.accessor(w, 5126, "VEC4", 34962)
                idx = buf.accessor(pr.tris.reshape(-1), 5125, "SCALAR", 34963)
                plist.append((pr.material, attrs, idx))
            self.prim_acc.append(plist)
        self.ibm = None
        if sc.skinned:
            ibm = np.array([np.linalg.inv(m).T for m in sc.joint_world], np.float32)
            self.ibm = buf.accessor(ibm.reshape(-1, 16), 5126, "MAT4")
        self.anims = []
        self.uv_animated, self.color_animated, self.skipped_color = set(), set(), set()
        tcache = {}

        def times(F, fps):
            if (F, fps) not in tcache:
                tcache[(F, fps)] = buf.accessor(np.arange(F + 1, dtype=np.float32) / fps, 5126, "SCALAR", None, True)
            return tcache[(F, fps)]

        for a in sc.animations:
            chans = []      # (kind, node / material index, path, input, output)
            for j, (T, Q, S) in a["channels"].items():
                jt = sc.joints[j]
                tin = times(len(T), a["fps"])
                for path, arr, rest in (("translation", T, jt["t"]), ("rotation", Q[:, [1, 2, 3, 0]], None),
                                        ("scale", S, jt["s"])):
                    if path == "rotation":
                        q0 = jt["q"][[1, 2, 3, 0]]
                        if np.allclose(arr, q0, atol=1e-6) or np.allclose(arr, -q0, atol=1e-6):
                            continue
                    elif np.allclose(arr, rest, atol=1e-6):
                        continue
                    out = buf.accessor(_hold(arr).astype(np.float32), 5126, "VEC4" if path == "rotation" else "VEC3")
                    chans.append(("node", j, path, tin, out))
            for mi, (off, rot, scl) in a["uv"].items():
                tin = times(len(off), a["fps"])
                for path, arr, rest, typ in (("offset", off, (0, 0), "VEC2"), ("rotation", rot, 0.0, "SCALAR"),
                                             ("scale", scl, (1, 1), "VEC2")):
                    if np.allclose(arr, rest, atol=1e-6):
                        continue
                    out = buf.accessor(_hold(arr).astype(np.float32), 5126, typ)
                    chans.append(("uv", mi, path, tin, out))
                    self.uv_animated.add(mi)
            for mi, (rgb, alpha) in a["color"].items():
                if blender_safe and not blender_safe_color_anim(sc.materials[mi]):
                    self.skipped_color.add(mi)
                    continue
                tin = times(len(rgb), a["fps"])
                out = buf.accessor(_hold(np.concatenate([rgb, alpha[:, None]], 1)).astype(np.float32), 5126, "VEC4")
                chans.append(("color", mi, "baseColorFactor", tin, out))
                self.color_animated.add(mi)
            self.anims.append((a, chans))
        while len(buf.data) % 4:
            buf.data.append(0)


def _gltf_materials(sc, r, texset, image_for, uv_animated=(), color_animated=()):
    """glTF images, textures, samplers and materials of recolor r. image_for(png file name)
    makes the image entry (a uri, or embedded data)."""
    images, textures, samplers, sampler_index, materials, mat_index = [], [], [], {}, [], {}
    image_index = {}
    for mi in sc.materials_used:
        smat = sc.materials[mi]
        mat = smat["mat"]
        color = list(smat["color"]) + [smat["alpha"]]
        pbr = dict(baseColorFactor=[float(c) for c in color], metallicFactor=0.0, roughnessFactor=1.0)
        fn = texset.get(r, mi) if smat["tex"] else None
        if fn:
            if fn not in image_index:
                images.append(image_for(fn))
                image_index[fn] = len(images) - 1
            sk = (WRAP_GL.get(mat.repeat_s, 10497), WRAP_GL.get(mat.repeat_t, 10497))
            if sk not in sampler_index:
                samplers.append(dict(magFilter=9728, minFilter=9728, wrapS=sk[0], wrapT=sk[1]))
                sampler_index[sk] = len(samplers) - 1
            textures.append(dict(sampler=sampler_index[sk], source=image_index[fn]))
            pbr["baseColorTexture"] = dict(index=len(textures) - 1)
            if mi in uv_animated:
                pbr["baseColorTexture"]["extensions"] = {TEXTRANS: dict(offset=[0.0, 0.0], rotation=0.0,
                                                                        scale=[1.0, 1.0])}
        if pbr["baseColorFactor"] == [1.0, 1.0, 1.0, 1.0] and mi not in color_animated:
            del pbr["baseColorFactor"]
        m = dict(name=smat["name"], pbrMetallicRoughness=pbr)
        if smat["blend"] != "OPAQUE":
            m["alphaMode"] = smat["blend"]
            if smat["blend"] == "MASK":
                m["alphaCutoff"] = 0.5
        if smat["double_sided"]:
            m["doubleSided"] = True
        if smat["unlit"]:
            m["extensions"] = {UNLIT: {}}
        ex = {}
        if smat["env_map"]:
            ex["environment_mapped"] = True
        if ex:
            m["extras"] = ex
        materials.append(m)
        mat_index[mi] = len(materials) - 1
    return images, textures, samplers, materials, mat_index


def write_gltf(folder, base, bin_name, geo, sc, r, texset, extras=None):
    buf = geo.buf
    nodes = [dict(name=sc.name, children=[])]
    root = nodes[0]
    joint_nodes = []
    if sc.skinned:
        for j in sc.joints:
            nodes.append(dict(name=j["name"], translation=[float(x) for x in j["t"]],
                              rotation=[float(x) for x in j["q"][[1, 2, 3, 0]]],
                              scale=[float(x) for x in j["s"]]))
            joint_nodes.append(len(nodes) - 1)
        for i, j in enumerate(sc.joints):
            if j["parent"] >= 0:
                nodes[joint_nodes[j["parent"]]].setdefault("children", []).append(joint_nodes[i])
            else:
                root["children"].append(joint_nodes[i])
        for n in nodes[1:]:
            if n["translation"] == [0.0, 0.0, 0.0]:
                del n["translation"]
            if n["rotation"] == [0.0, 0.0, 0.0, 1.0]:
                del n["rotation"]
            if n["scale"] == [1.0, 1.0, 1.0]:
                del n["scale"]
    images, textures, samplers, materials, mat_index = _gltf_materials(
        sc, r, texset, lambda fn: dict(name=fn[:-4], uri=fn), geo.uv_animated, geo.color_animated)
    meshes = []
    scene_nodes = [0]
    for oi, obj in enumerate(sc.objects):
        prims = [dict(attributes=attrs, indices=idx, material=mat_index[mat]) for mat, attrs, idx in geo.prim_acc[oi]]
        meshes.append(dict(name=obj["name"], primitives=prims))
        nd = dict(name=obj["name"], mesh=len(meshes) - 1)
        if sc.skinned:
            nd["skin"] = 0
        if not obj["enabled"]:
            nd["extras"] = dict(hidden_in_game=True)
        nodes.append(nd)
        if sc.skinned:
            scene_nodes.append(len(nodes) - 1)      # skinned meshes sit at the scene root
        else:
            root["children"].append(len(nodes) - 1)
    gltf = dict(asset=dict(version="2.0", generator=GENERATOR), scene=0,
                scenes=[dict(name=sc.name, nodes=scene_nodes)], nodes=nodes, meshes=meshes, materials=materials,
                buffers=[dict(uri=bin_name, byteLength=len(buf.data))], bufferViews=buf.views,
                accessors=buf.accessors)
    if images:
        gltf.update(images=images, textures=textures, samplers=samplers)
    if sc.skinned:
        gltf["skins"] = [dict(name=f"{sc.name}_skeleton", joints=joint_nodes, inverseBindMatrices=geo.ibm)]
    anims = []
    for a, chans in geo.anims:
        samp, ch = [], []
        for kind, idx, path, tin, out in chans:
            samp.append(dict(input=tin, output=out, interpolation="LINEAR"))
            if kind == "node":
                target = dict(node=joint_nodes[idx], path=path)
            else:
                pbr_ptr = f"/materials/{mat_index[idx]}/pbrMetallicRoughness"
                ptr = (f"{pbr_ptr}/baseColorTexture/extensions/{TEXTRANS}/{path}" if kind == "uv"
                       else f"{pbr_ptr}/baseColorFactor")
                target = dict(path="pointer", extensions={POINTER: dict(pointer=ptr)})
            ch.append(dict(sampler=len(samp) - 1, target=target))
        if ch:
            anims.append(dict(name=a["name"], samplers=samp, channels=ch,
                              extras=dict(frames=a["frames"], fps=a["fps"], game_index=a["index"])))
    if anims:
        gltf["animations"] = anims
    used = []
    if any(UNLIT in m.get("extensions", {}) for m in materials):
        used.append(UNLIT)
    if geo.uv_animated:
        used.append(TEXTRANS)
    if any(c["target"]["path"] == "pointer" for an in anims for c in an["channels"]):
        used.append(POINTER)
    if used:
        gltf["extensionsUsed"] = used
    if extras:
        gltf["asset"]["extras"] = extras
    with open(os.path.join(folder, base + ".gltf"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(gltf, f, indent=1)


def write_preview_glb(path, sc, texset, r=0):
    """A single-file .glb of the model at rest, for The Models Resource's 3D preview: no
    skeleton, no animations, textures embedded (recolor r's)."""
    buf = _Buf()
    images_data = {}

    def image_for(fn):
        if fn not in images_data:
            with open(os.path.join(texset.folder, fn), "rb") as f:
                images_data[fn] = buf.view(f.read())
        return dict(name=fn[:-4], bufferView=images_data[fn], mimeType="image/png")

    images, textures, samplers, materials, mat_index = _gltf_materials(sc, r, texset, image_for)
    nodes = [dict(name=sc.name, children=[])]
    meshes = []
    for obj in sc.objects:
        prims = []
        for pr in obj["prims"]:
            smat = sc.materials[pr.material]
            attrs = dict(POSITION=buf.accessor(pr.pos, 5126, "VEC3", 34962, True),
                         NORMAL=buf.accessor(pr.nrm, 5126, "VEC3", 34962))
            if smat["tex"]:
                attrs["TEXCOORD_0"] = buf.accessor(pr.uv, 5126, "VEC2", 34962)
            if smat["vertex_colors"]:
                attrs["COLOR_0"] = buf.accessor(pr.col, 5126, "VEC3", 34962)
            prims.append(dict(attributes=attrs, indices=buf.accessor(pr.tris.reshape(-1), 5125, "SCALAR", 34963),
                              material=mat_index[pr.material]))
        meshes.append(dict(name=obj["name"], primitives=prims))
        nodes.append(dict(name=obj["name"], mesh=len(meshes) - 1))
        nodes[0]["children"].append(len(nodes) - 1)
    while len(buf.data) % 4:
        buf.data.append(0)
    gltf = dict(asset=dict(version="2.0", generator=GENERATOR), scene=0, scenes=[dict(name=sc.name, nodes=[0])],
                nodes=nodes, meshes=meshes, materials=materials, buffers=[dict(byteLength=len(buf.data))],
                bufferViews=buf.views, accessors=buf.accessors)
    if images:
        gltf.update(images=images, textures=textures, samplers=samplers)
    if any(UNLIT in m.get("extensions", {}) for m in materials):
        gltf["extensionsUsed"] = [UNLIT]
    js = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    js += b" " * (-len(js) % 4)
    total = 12 + 8 + len(js) + 8 + len(buf.data)
    with open(path, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, total))
        f.write(struct.pack("<I4s", len(js), b"JSON") + js)
        f.write(struct.pack("<I4s", len(buf.data), b"BIN\0") + bytes(buf.data))


def write_bin(folder, bin_name, geo):
    with open(os.path.join(folder, bin_name), "wb") as f:
        f.write(geo.buf.data)


# --------------------------------------------------------------------------- OBJ

def write_obj(folder, base, sc, r, texset, comment):
    lines = [f"# {comment}", f"mtllib {base}.mtl"]
    mtl = [f"# {comment}"]
    vbase = 1
    used = []
    for obj in sc.objects:
        lines.append(f"o {safe(obj['name'])}")
        for pr in obj["prims"]:
            smat = sc.materials[pr.material]
            _fn, (us, vs) = texset.mirrored_for_obj(r, pr.material) if smat["tex"] else (None, (1, 1))
            vc = smat["vertex_colors"]
            for i, p in enumerate(pr.pos):
                if vc:
                    c = pr.col[i]
                    lines.append(f"v {p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {c[0]:.4f} {c[1]:.4f} {c[2]:.4f}")
                else:
                    lines.append(f"v {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}")
            for uv in pr.uv:
                lines.append(f"vt {uv[0] * us:.6f} {1.0 - uv[1] * vs:.6f}")
            for n in pr.nrm:
                lines.append(f"vn {n[0]:.5f} {n[1]:.5f} {n[2]:.5f}")
            mname = safe(smat["name"])
            lines.append(f"usemtl {mname}")
            for a, b, c in (pr.tris + vbase):
                lines.append(f"f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}")
            vbase += len(pr.pos)
            if pr.material not in used:
                used.append(pr.material)
    for mi in used:
        smat = sc.materials[mi]
        mat = smat["mat"]
        col = smat["color"]
        mtl += ["", f"newmtl {safe(smat['name'])}",
                f"Ka {col[0]:.4f} {col[1]:.4f} {col[2]:.4f}", f"Kd {col[0]:.4f} {col[1]:.4f} {col[2]:.4f}",
                "Ks 0.0000 0.0000 0.0000", f"d {smat['alpha']:.4f}", "illum 1" if not smat["unlit"] else "illum 0"]
        if smat["tex"]:
            fn, _scale = texset.mirrored_for_obj(r, mi)
            if fn:
                clamp = "-clamp on " if (mat.repeat_s == M.REPEAT_CLAMP and mat.repeat_t == M.REPEAT_CLAMP) else ""
                mtl.append(f"map_Kd {clamp}{fn}")
                if smat["blend"] != "OPAQUE":
                    mtl.append(f"map_d {clamp}{fn}")
    with open(os.path.join(folder, base + ".obj"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(folder, base + ".mtl"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(mtl) + "\n")


# --------------------------------------------------------------------------- COLLADA

def _f(arr, fmt="{:.6g}"):
    return " ".join(fmt.format(float(x)) for x in np.asarray(arr).reshape(-1))


def _mat(m):
    return _f(np.asarray(m).reshape(4, 4))     # row-major


def write_dae(folder, base, sc, r, texset):
    X = []
    nm = safe(sc.name)
    X.append('<?xml version="1.0" encoding="utf-8"?>')
    X.append('<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">')
    X.append(f'<asset><contributor><authoring_tool>{GENERATOR}</authoring_tool></contributor>'
             '<created>2000-01-01T00:00:00</created><modified>2000-01-01T00:00:00</modified>'
             '<unit name="meter" meter="1"/><up_axis>Y_UP</up_axis></asset>')
    mid = {mi: f"m{mi:02d}_{safe(sc.materials[mi]['name'])}" for mi in sc.materials_used}
    # images / effects / materials
    X.append("<library_images>")
    imgs = {}
    for mi in sc.materials_used:
        fn = texset.get(r, mi) if sc.materials[mi]["tex"] else None
        if fn and fn not in imgs:
            imgs[fn] = f"img{len(imgs):02d}"
            X.append(f'<image id="{imgs[fn]}" name="{escape(fn[:-4])}"><init_from>{escape(fn)}</init_from></image>')
    X.append("</library_images>")
    X.append("<library_effects>")
    for mi in sc.materials_used:
        smat = sc.materials[mi]
        mat = smat["mat"]
        fn = texset.get(r, mi) if smat["tex"] else None
        X.append(f'<effect id="{mid[mi]}_fx"><profile_COMMON>')
        c = smat["color"]
        if fn:
            X.append(f'<newparam sid="surf"><surface type="2D"><init_from>{imgs[fn]}</init_from></surface></newparam>'
                     f'<newparam sid="samp"><sampler2D><source>surf</source>'
                     f'<wrap_s>{WRAP_DAE.get(mat.repeat_s, "WRAP")}</wrap_s>'
                     f'<wrap_t>{WRAP_DAE.get(mat.repeat_t, "WRAP")}</wrap_t>'
                     f'<minfilter>NEAREST</minfilter><magfilter>NEAREST</magfilter></sampler2D></newparam>')
            diffuse = '<texture texture="samp" texcoord="UVMap"/>'
        else:
            diffuse = f'<color>{c[0]:.4f} {c[1]:.4f} {c[2]:.4f} 1</color>'
        trans = ""
        if smat["blend"] != "OPAQUE":
            if fn:
                trans = '<transparent opaque="A_ONE"><texture texture="samp" texcoord="UVMap"/></transparent>'
            trans += f'<transparency><float>{smat["alpha"]:.4f}</float></transparency>'
        shade = "constant" if smat["unlit"] else "lambert"
        if shade == "constant":
            body = f'<emission>{diffuse}</emission>{trans}'
        else:
            body = f'<diffuse>{diffuse}</diffuse>{trans}'
        extra = ('<extra><technique profile="GOOGLEEARTH"><double_sided>1</double_sided></technique>'
                 '<technique profile="MAX3D"><double_sided>1</double_sided></technique></extra>'
                 if smat["double_sided"] else "")
        X.append(f'<technique sid="common"><{shade}>{body}</{shade}></technique></profile_COMMON>{extra}</effect>')
    X.append("</library_effects>")
    X.append("<library_materials>")
    for mi in sc.materials_used:
        X.append(f'<material id="{mid[mi]}" name="{escape(sc.materials[mi]["name"])}">'
                 f'<instance_effect url="#{mid[mi]}_fx"/></material>')
    X.append("</library_materials>")

    # geometries
    X.append("<library_geometries>")
    gids = []
    for oi, obj in enumerate(sc.objects):
        gid = f"geom{oi:03d}"
        gids.append(gid)
        pos = np.vstack([p.pos for p in obj["prims"]])
        nrm = np.vstack([p.nrm for p in obj["prims"]])
        uv = np.vstack([p.uv for p in obj["prims"]]).copy()
        uv[:, 1] = 1.0 - uv[:, 1]
        col = np.vstack([p.col for p in obj["prims"]])
        any_vc = any(sc.materials[p.material]["vertex_colors"] for p in obj["prims"])
        X.append(f'<geometry id="{gid}" name="{escape(obj["name"])}"><mesh>')
        srcs = [("pos", pos, "XYZ"), ("nrm", nrm, "XYZ"), ("uv", uv, "ST")]
        if any_vc:
            srcs.append(("col", col, "RGB"))
        for sid, arr, params in srcs:
            k = len(params)
            X.append(f'<source id="{gid}_{sid}"><float_array id="{gid}_{sid}_a" count="{arr.size}">{_f(arr)}'
                     f'</float_array><technique_common><accessor source="#{gid}_{sid}_a" count="{len(arr)}" '
                     f'stride="{k}">' + "".join(f'<param name="{c}" type="float"/>' for c in params)
                     + "</accessor></technique_common></source>")
        X.append(f'<vertices id="{gid}_v"><input semantic="POSITION" source="#{gid}_pos"/></vertices>')
        vb = 0
        for p in obj["prims"]:
            inputs = (f'<input semantic="VERTEX" source="#{gid}_v" offset="0"/>'
                      f'<input semantic="NORMAL" source="#{gid}_nrm" offset="0"/>'
                      f'<input semantic="TEXCOORD" source="#{gid}_uv" offset="0" set="0"/>')
            if any_vc:
                inputs += f'<input semantic="COLOR" source="#{gid}_col" offset="0" set="0"/>'
            X.append(f'<triangles material="{mid[p.material]}" count="{len(p.tris)}">{inputs}'
                     f'<p>{" ".join(str(int(i) + vb) for i in p.tris.reshape(-1))}</p></triangles>')
            vb += len(p.pos)
        X.append("</mesh></geometry>")
    X.append("</library_geometries>")

    jid = [f"{nm}_j{i:03d}" for i in range(len(sc.joints))]
    jsid = [f"j{i:03d}" for i in range(len(sc.joints))]
    if sc.skinned:
        nb = len(sc.joints)
        ibm = [np.linalg.inv(m) for m in sc.joint_world]
        X.append("<library_controllers>")
        for oi, obj in enumerate(sc.objects):
            cid = f"skin{oi:03d}"
            joints = np.concatenate([p.joint for p in obj["prims"]])
            nv = len(joints)
            X.append(f'<controller id="{cid}"><skin source="#{gids[oi]}">'
                     f'<bind_shape_matrix>{_mat(np.eye(4))}</bind_shape_matrix>'
                     f'<source id="{cid}_j"><Name_array id="{cid}_j_a" count="{nb}">{" ".join(jsid)}</Name_array>'
                     f'<technique_common><accessor source="#{cid}_j_a" count="{nb}" stride="1">'
                     f'<param name="JOINT" type="name"/></accessor></technique_common></source>'
                     f'<source id="{cid}_ibm"><float_array id="{cid}_ibm_a" count="{16 * nb}">'
                     + " ".join(_mat(m) for m in ibm) +
                     f'</float_array><technique_common><accessor source="#{cid}_ibm_a" count="{nb}" stride="16">'
                     f'<param name="TRANSFORM" type="float4x4"/></accessor></technique_common></source>'
                     f'<source id="{cid}_w"><float_array id="{cid}_w_a" count="1">1</float_array>'
                     f'<technique_common><accessor source="#{cid}_w_a" count="1" stride="1">'
                     f'<param name="WEIGHT" type="float"/></accessor></technique_common></source>'
                     f'<joints><input semantic="JOINT" source="#{cid}_j"/>'
                     f'<input semantic="INV_BIND_MATRIX" source="#{cid}_ibm"/></joints>'
                     f'<vertex_weights count="{nv}"><input semantic="JOINT" source="#{cid}_j" offset="0"/>'
                     f'<input semantic="WEIGHT" source="#{cid}_w" offset="1"/>'
                     f'<vcount>{" ".join("1" for _ in range(nv))}</vcount>'
                     f'<v>{" ".join(f"{int(j)} 0" for j in joints)}</v></vertex_weights>'
                     f'</skin></controller>')
        X.append("</library_controllers>")

        # animations: all clips one after another on one timeline (+ <animation_clip> ranges)
        if any(a["channels"] for a in sc.animations):
            times, clips, per_joint = [], [], {j: [] for j in range(nb)}
            start = 0.0
            for a in [a for a in sc.animations if a["channels"]]:
                kt = _anim_keys(dict(a, frames=max(len(c[0]) for c in a["channels"].values())))
                clips.append((a["name"], start, start + float(kt[-1])))
                for k in range(len(kt)):
                    times.append(start + float(kt[k]))
                    for j in range(nb):
                        jt = sc.joints[j]
                        if j in a["channels"]:
                            T, Q, S = a["channels"][j]
                            f = min(k, len(T) - 1)
                            per_joint[j].append(trs_matrix(T[f], Q[f], S[f]))
                        else:
                            per_joint[j].append(trs_matrix(jt["t"], jt["q"], jt["s"]))
                start += float(kt[-1]) + 1.0 / a["fps"]
            times = np.array(times)
            X.append("<library_animations>")
            animated = []
            for j in range(nb):
                mats = np.array(per_joint[j])
                if np.allclose(mats, mats[0], atol=1e-7):
                    continue
                animated.append(j)
                aid = f"{jid[j]}_anim"
                n = len(times)
                X.append(f'<animation id="{aid}">'
                         f'<source id="{aid}_in"><float_array id="{aid}_in_a" count="{n}">{_f(times)}</float_array>'
                         f'<technique_common><accessor source="#{aid}_in_a" count="{n}" stride="1">'
                         f'<param name="TIME" type="float"/></accessor></technique_common></source>'
                         f'<source id="{aid}_out"><float_array id="{aid}_out_a" count="{16 * n}">'
                         + " ".join(_mat(m) for m in mats) +
                         f'</float_array><technique_common><accessor source="#{aid}_out_a" count="{n}" stride="16">'
                         f'<param name="TRANSFORM" type="float4x4"/></accessor></technique_common></source>'
                         f'<source id="{aid}_interp"><Name_array id="{aid}_interp_a" count="{n}">'
                         + " ".join("LINEAR" for _ in range(n)) +
                         f'</Name_array><technique_common><accessor source="#{aid}_interp_a" count="{n}" stride="1">'
                         f'<param name="INTERPOLATION" type="name"/></accessor></technique_common></source>'
                         f'<sampler id="{aid}_s"><input semantic="INPUT" source="#{aid}_in"/>'
                         f'<input semantic="OUTPUT" source="#{aid}_out"/>'
                         f'<input semantic="INTERPOLATION" source="#{aid}_interp"/></sampler>'
                         f'<channel source="#{aid}_s" target="{jid[j]}/transform"/></animation>')
            X.append("</library_animations>")
            if animated:
                X.append("<library_animation_clips>")
                for i, (cname, s0, s1) in enumerate(clips):
                    X.append(f'<animation_clip id="{nm}_clip{i:03d}" name="{escape(cname)}" start="{s0:.6g}" '
                             f'end="{s1:.6g}">' + "".join(f'<instance_animation url="#{jid[j]}_anim"/>'
                                                          for j in animated) + "</animation_clip>")
                X.append("</library_animation_clips>")

    def bind(obj):
        mats = sorted({p.material for p in obj["prims"]})
        return ("<bind_material><technique_common>" + "".join(
            f'<instance_material symbol="{mid[m]}" target="#{mid[m]}">'
            f'<bind_vertex_input semantic="UVMap" input_semantic="TEXCOORD" input_set="0"/></instance_material>'
            for m in mats) + "</technique_common></bind_material>")

    X.append(f'<library_visual_scenes><visual_scene id="{nm}_scene" name="{escape(sc.name)}">')
    X.append(f'<node id="{nm}" name="{escape(sc.name)}" type="NODE">')
    if sc.skinned:
        children = {i: [] for i in range(len(sc.joints))}
        roots = []
        for i, j in enumerate(sc.joints):
            (children[j["parent"]] if j["parent"] >= 0 else roots).append(i)

        def emit(i):
            j = sc.joints[i]
            X.append(f'<node id="{jid[i]}" name="{escape(j["name"])}" sid="{jsid[i]}" type="JOINT">'
                     f'<matrix sid="transform">{_mat(trs_matrix(j["t"], j["q"], j["s"]))}</matrix>')
            for c in children[i]:
                emit(c)
            X.append("</node>")

        for i in roots:
            emit(i)
        for oi, obj in enumerate(sc.objects):
            X.append(f'<node id="{nm}_obj{oi:03d}" name="{escape(obj["name"])}" type="NODE">'
                     f'<instance_controller url="#skin{oi:03d}">'
                     + "".join(f"<skeleton>#{jid[i]}</skeleton>" for i in roots) + bind(obj)
                     + "</instance_controller></node>")
    else:
        for oi, obj in enumerate(sc.objects):
            X.append(f'<node id="{nm}_obj{oi:03d}" name="{escape(obj["name"])}" type="NODE">'
                     f'<instance_geometry url="#{gids[oi]}">{bind(obj)}</instance_geometry></node>')
    X.append("</node>")
    X.append(f'</visual_scene></library_visual_scenes><scene><instance_visual_scene url="#{nm}_scene"/></scene>')
    X.append("</COLLADA>")
    with open(os.path.join(folder, base + ".dae"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(X) + "\n")
