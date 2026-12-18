"""
A built scene (scene.build_scene) as a riplib.model.Model (to_model), which riplib.export writes:
glTF 2.0 (.gltf + .bin), COLLADA 1.4.1 (.dae), Wavefront (.obj + .mtl), PNG.

No format holds its textures: they reference the PNG files written next to them, as The
Models Resource asks. A model with several recolors (palette swaps, team colours) is one
riplib model with variants; it gets one set of files per recolor, and the recolors' .gltf
files share one .bin.
"""
import hashlib

import numpy as np

import mphmodel as M
from riplib import model as rm

GENERATOR = "mphdsrip"
WRAP = {M.REPEAT_CLAMP: "clamp", M.REPEAT_REPEAT: "repeat", M.REPEAT_MIRROR: "mirror"}


def safe(s):
    out = "".join(c if c.isalnum() or c in "-_.+" else "_" for c in s)
    return out or "unnamed"


def blender_safe_color_anim(smat):
    """Blender's glTF importer (4.4 and 5.0) fails the whole import on some baseColorFactor
    animations (io_scene_gltf2/blender/imp/animation_pointer.py): on a lit textured material
    (base_color_socket.links), and on an unlit material without an alpha socket, i.e. not
    BLEND (alpha_socket unset). With blender_safe, those animations are left out."""
    if smat["unlit"]:
        return smat["blend"] == "BLEND"
    return not smat["tex"]


def _images(sc, base):
    """{(recolor, material): rm.Image} for every recolor of a scene; identical pictures are
    one image (one PNG)."""
    by_hash, out, names = {}, {}, set()
    multi = len(sc.recolors) > 1
    for r, rname in enumerate(sc.recolors):
        for mi in sc.materials_used:
            m = sc.materials[mi]
            if not m["tex"] or m["images"][r] is None:
                continue
            im = m["images"][r]
            h = hashlib.sha1(im.tobytes() + bytes(str(im.shape), "ascii")).hexdigest()
            if h not in by_hash:
                t, p = m["tex"]
                tag = f"tex{t:02d}" if m["tex_format"] == M.TEX_DIRECT else f"tex{t:02d}_pal{p:02d}"
                fn = f"{base}_{safe(rname)}_{tag}" if multi else f"{base}_{tag}"
                if fn in names:
                    fn += f"_{h[:6]}"
                names.add(fn)
                by_hash[h] = rm.Image(fn, im)
            out[(r, mi)] = by_hash[h]
    return out


def to_model(sc, base, extras=None, blender_safe=False, still=False):
    """The riplib model of a scene; recolors are its variants (variant r = sc.recolors[r]).
    still: no skeleton and no animations (the model at rest). Returns (model, set of the
    materials whose colour animations blender_safe left out)."""
    m = rm.Model(sc.name, source="Metroid Prime Hunters (DS)", generator=GENERATOR, extras=extras)
    m.variants = list(sc.recolors)
    images = _images(sc, base)
    mats = {}
    for mi in sc.materials_used:
        smat = sc.materials[mi]
        mat = smat["mat"]
        wrap = (WRAP.get(mat.repeat_s, "repeat"), WRAP.get(mat.repeat_t, "repeat"))
        tex = {r: rm.Texture(images[(r, mi)], wrap=wrap, filter="nearest") if (r, mi) in images else None
               for r in range(len(sc.recolors))}
        mats[mi] = m.add_material(rm.Material(
            smat["name"], tex.get(0), color=tuple(smat["color"]) + (smat["alpha"],),
            alpha_mode=smat["blend"], double_sided=bool(smat["double_sided"]), unlit=bool(smat["unlit"]),
            variants={r: t for r, t in tex.items() if r > 0},
            extras=dict({"environment_mapped": True} if smat["env_map"] else {},
                        **({"lit_in_game": True} if smat.get("lit_in_game") else {}))))
    skin = None
    if sc.skinned and not still:
        skin = m.add_skeleton([j["name"] for j in sc.joints], [j["parent"] for j in sc.joints],
                              [j["t"] for j in sc.joints], [np.asarray(j["q"])[[1, 2, 3, 0]] for j in sc.joints],
                              [j["s"] for j in sc.joints], name=f"{sc.name}_skeleton",
                              inverse_bind=[np.linalg.inv(w) for w in sc.joint_world])
        skin.skeleton = None
    for obj in sc.objects:
        prims = []
        for pr in obj["prims"]:
            smat = sc.materials[pr.material]
            prims.append(rm.Primitive(mats[pr.material], pr.pos, pr.tris, nrm=pr.nrm,
                                      uv=pr.uv if smat["tex"] else None,
                                      col=pr.col if smat["vertex_colors"] else None,
                                      joint=pr.joint if skin is not None else None))
        m.add_mesh(rm.Mesh(obj["name"], prims), skin=skin,
                   extras=None if obj["enabled"] else dict(hidden_in_game=True))
    skipped = set()
    for a in [] if still else sc.animations:
        F = a["frames"]
        hold = lambda arr: np.concatenate([arr, arr[-1:]], 0)   # noqa: E731
        chans = []
        for j, (T, Q, S) in a["channels"].items():
            jt = sc.joints[j]
            tj = np.arange(len(T) + 1, dtype=np.float32) / a["fps"]
            q0 = np.asarray(jt["q"])[[1, 2, 3, 0]]
            for path, arr, rest in (("translation", T, jt["t"]), ("rotation", Q[:, [1, 2, 3, 0]], None),
                                    ("scale", S, jt["s"])):
                if path == "rotation":
                    if np.allclose(arr, q0, atol=1e-6) or np.allclose(arr, -q0, atol=1e-6):
                        continue
                elif np.allclose(arr, rest, atol=1e-6):
                    continue
                if skin is not None:
                    chans.append(rm.Channel(skin.joints[j], path, tj, hold(arr)))
        for mi, (off, rot, scl) in a["uv"].items():
            tm = np.arange(len(off) + 1, dtype=np.float32) / a["fps"]
            for path, arr, rest in (("uv_offset", off, (0, 0)), ("uv_rotation", rot, 0.0), ("uv_scale", scl, (1, 1))):
                if np.allclose(arr, rest, atol=1e-6):
                    continue
                chans.append(rm.Channel(mats[mi], path, tm, hold(np.asarray(arr))))
        for mi, (rgb, alpha) in a["color"].items():
            if blender_safe and not blender_safe_color_anim(sc.materials[mi]):
                skipped.add(mi)
                continue
            tm = np.arange(len(rgb) + 1, dtype=np.float32) / a["fps"]
            chans.append(rm.Channel(mats[mi], "color", tm, hold(np.concatenate([rgb, alpha[:, None]], 1))))
        m.animations.append(rm.Animation(a["name"], chans, fps=a["fps"], frames=F,
                                         extras=dict(game_index=a["index"])))
    return m, skipped
