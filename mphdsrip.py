#!/usr/bin/env python3
"""
mphdsrip - batch 3D model ripper for Metroid Prime Hunters (Nintendo DS).

    python mphdsrip.py "Metroid Prime Hunters (USA).nds" -o mph_models
    python mphdsrip.py extracted_rom_folder/ -o mph_models
    python mphdsrip.py rom.nds -o out --only Samus_lod0,Kanden_lod0
    python mphdsrip.py rom.nds --list

See README.md.
"""
import argparse
import fnmatch
import os
import re
import sys

import export
import mphmodel as M
import ndsfs
from riplib import export as riplib_export
from riplib import cli
from riplib.blend import BlendJobs
from riplib.log import Log
from scene import build_scene, texture_animation_frames

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")


# --------------------------------------------------------------------------- catalog

def _tsv(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        header = None
        for line in f:
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            cols = line.split("\t")
            if header is None:
                header = cols
                continue
            rows.append(dict(zip(header, cols + [""] * (len(header) - len(cols)))))
    return rows


def _recolors(text):
    out = []
    for part in text.split(" ; "):
        name, rest = part.split("=", 1)
        model, tex, pal, rep, rid = (rest.split("|") + [""] * 5)[:5]
        ids = {}
        if rid:
            for kv in rid.split(","):
                k, v = kv.split(">")
                ids[int(k)] = [int(x) for x in v.split("+")]
        out.append(dict(name=name, model=model, texture=tex, palette=pal, replace=rep, replace_ids=ids))
    return out


def load_anim_names():
    out = []
    path = os.path.join(DATA, "anim_names.tsv")
    if os.path.exists(path):
        for r in _tsv(path):
            out.append((r["models"].split(","), {int(i): n for i, n in
                                                 (x.split("=") for x in r["names"].split(","))}))
    return out


def load_rest_poses():
    out = []
    path = os.path.join(DATA, "rest_pose.tsv")
    if os.path.exists(path):
        for r in _tsv(path):
            out.append((r["models"].split(","), int(r["animation"])))
    return out


def rest_pose_for(table, name):
    for pats, idx in table:
        if any(fnmatch.fnmatchcase(name, p) for p in pats):
            return idx
    return None


def anim_names_for(table, name):
    for pats, names in table:
        if any(fnmatch.fnmatchcase(name, p) for p in pats):
            return names
    return None


def room_layer_mask(row):
    layer = int(row["node_layer"] or 0)
    if row["multiplayer"] == "1":
        return 0x20 | 0x08                       # MultiplayerU | MultiplayerLod0 (2 players, most detail)
    if layer > 0:
        return ((1 << layer) & 0xFF) << 6
    return 0


def node_layer_flags(name):
    """MphRead Model.FilterNodes: which layers a room node named '_...' belongs to."""
    flags = 0
    for i in range(0, len(name) - 3, 4):
        chunk = name[i:i + 4]
        if chunk.startswith("_s"):
            try:
                n = int(chunk[2:])
            except ValueError:
                n = None
            if n is not None and 0 <= n < 26:
                flags = (flags & 0xC03F) | (((((flags << 18) & 0xFFFFFFFF) >> 24) | (1 << n)) << 6)
                continue
        if chunk == "_ml0":
            flags |= 0x08
        elif chunk == "_ml1":
            flags |= 0x10
        elif chunk == "_mpu":
            flags |= 0x20
        elif chunk == "_ctf":
            flags |= 0x4000
    return flags


def room_visible_nodes(model, mask, room_name):
    vis = []
    for n in model.nodes:
        ok = True
        if n.name.startswith("_") and (node_layer_flags(n.name) & mask) == 0:
            ok = False
        vis.append(ok)
    if room_name == "UNIT2_C6" and len(vis) > 46:
        vis[46] = False      # a decal the game never shows (not on any surface), as in MphRead
    out = []
    for i, n in enumerate(model.nodes):
        ok, p, depth = vis[i], n.parent, 0
        while ok and 0 <= p < len(model.nodes) and depth < len(model.nodes):
            ok = vis[p]
            p = model.nodes[p].parent
            depth += 1
        out.append(ok)
    return out


AREAS = (("UNIT1", "Alinos"), ("CRYSTALROOM", "Alinos"), ("UNIT2", "Celestial_Archives"),
         ("UNIT3", "Vesper_Defense_Outpost"), ("UNIT4", "Arcterra"), ("GOREA", "Oubliette"))


def room_area(row):
    """Folder for a room: its area (from the game's internal room name), Multiplayer, or Shared
    (the corridors to the boss rooms every area uses)."""
    if row["multiplayer"] == "1":
        return "Multiplayer"
    up = row["name"].upper()
    for prefix, area in AREAS:
        if up.startswith(prefix):
            return area
    return "Shared"


def room_folder_name(names):
    """'Biodefense Chamber 02', 'Biodefense Chamber 05' -> 'Biodefense_Chamber_02-05'."""
    words = [n.split() for n in names]
    if len(names) > 1 and all(len(w) == len(words[0]) and w[:-1] == words[0][:-1] for w in words):
        names = [" ".join(words[0][:-1] + ["-".join(w[-1] for w in words)])]
    return "+".join(export.safe(n.replace(" ", "_")) for n in names)


AREA_NAMES = {"unit1": "Alinos", "unit2": "Celestial_Archives", "unit3": "Vesper_Defense_Outpost",
              "unit4": "Arcterra"}


def map_folder_name(name):
    """'unit1_2nav' -> 'Alinos_2': the area maps are one per area (Alinos 1, Alinos 2...)."""
    m = re.match(r"(unit\d)_(\d)nav$", name, re.I)
    if m and m.group(1).lower() in AREA_NAMES:
        return f"{AREA_NAMES[m.group(1).lower()]}_{m.group(2)}"
    return name


def cockpit_folder_name(name):
    """'unit2_land_cockpit' -> 'Celestial_Archives'."""
    m = re.match(r"(unit\d|gorea)_land_cockpit$", name, re.I)
    if m:
        return dict(AREA_NAMES, gorea="Oubliette").get(m.group(1).lower(), name)
    return name


def map_object_grouping(model):
    """Area maps: one node per room under the root, the room's shapes below it. Each room
    becomes one object, named after the room: 'Unit1_Land (Alinos Gateway)'."""
    nodes = model.nodes

    def room_of(node):
        i, depth = node.index, 0
        while 0 <= nodes[i].parent < len(nodes) and nodes[nodes[i].parent].parent >= 0 and depth < len(nodes):
            i = nodes[i].parent
            depth += 1
        return i

    ingame = {r["name"].lower(): r["ingame_name"] for r in _tsv(os.path.join(DATA, "rooms.tsv")) if r["ingame_name"]}
    names = {n.name: f"{n.name} ({ingame[n.name.lower()]})" for n in nodes if n.name.lower() in ingame}
    return room_of, names


class Item:
    def __init__(self, kind, name, folder, model, anim, share, recolors, room=None, title=None):
        self.kind, self.name, self.folder = kind, name, folder
        self.model, self.anim, self.share, self.recolors = model, anim, share, recolors
        self.room = room          # rooms.tsv row(s)
        self.title = title or name


def catalog(files, kinds):
    items = []
    referenced = set()
    room_rows = _tsv(os.path.join(DATA, "rooms.tsv"))
    for r in _tsv(os.path.join(DATA, "models.tsv")):
        kind = r["category"] if r["category"] in ("interface", "map", "cockpit") else "model"
        recs = _recolors(r["recolors"])
        for rc in recs:
            referenced.add(rc["model"].lower())
            referenced.add(rc["texture"].lower())
        referenced.add(r["model"].lower())
        if kind in kinds:
            folder = {"map": map_folder_name, "cockpit": cockpit_folder_name}.get(kind, str)(r["name"])
            it = Item(kind, r["name"], folder, r["model"], r["anim"], r["anim_share"], recs)
            if kind == "cockpit":
                # a lighter copy of the area's landing-site room, drawn like the room
                land = r["name"].lower().replace("_cockpit", "")
                rows = [x for x in room_rows if x["name"].lower() == land]
                if rows:
                    it.room = rows[:1]
                    it.title = f"{rows[0]['ingame_name'] or rows[0]['name']} (cockpit view)"
            items.append(it)
    rooms = {}
    for r in _tsv(os.path.join(DATA, "rooms.tsv")):
        referenced.add(r["model"].lower())
        if "room" not in kinds:
            continue
        key = (r["model"].lower(), room_layer_mask(r))
        rooms.setdefault(key, []).append(r)
    room_items = []
    for (_m, _mask), rows in rooms.items():
        r = rows[0]
        names = []
        for x in rows:
            nm = x["ingame_name"] or x["name"]
            if nm not in names:
                names.append(nm)
        title = " + ".join(names)
        tex = r["texture"] or r["model"]
        areas = {room_area(x) for x in rows}
        area = areas.pop() if len(areas) == 1 else "Shared"     # one model used in several areas
        it = Item("room", r["name"], area + "/" + room_folder_name(names), r["model"], r["anim"], "",
                  [dict(name="default", model=r["model"], texture=tex, palette=tex, replace="", replace_ids={})],
                  room=rows, title=title)
        room_items.append(it)
    # rooms with the same name in one area (the multiplayer versions of story rooms, the
    # two Transfer Locks...): add the game's internal room name to tell them apart
    count = {}
    for it in room_items:
        count[it.folder.lower()] = count.get(it.folder.lower(), 0) + 1
    for it in room_items:
        if count[it.folder.lower()] > 1:
            it.folder += "__" + export.safe(it.name.replace(" ", "_"))
    items += room_items
    if "unlisted" in kinds:
        for disp in sorted(files.all_paths(), key=str.lower):
            low = disp.lower()
            if not low.endswith("_model.bin") or low in referenced:
                continue
            base = os.path.basename(disp)[:-len("_model.bin")]
            stem = os.path.dirname(disp)
            anim = None
            for cand in (f"{stem}/{base}_Anim.bin",):
                if files.exists(cand):
                    anim = cand
            items.append(Item("unlisted", base, base, disp, anim, "",
                              [dict(name="default", model=disp, texture=disp, palette=disp, replace="",
                                    replace_ids={})]))
    # unique folder names within each kind
    seen = {}
    for it in items:
        k = (it.kind, it.folder.lower())
        if k in seen:
            seen[k] += 1
            it.folder = f"{it.folder}_{seen[k]}"
        else:
            seen[k] = 1
    return items


# --------------------------------------------------------------------------- ripping

KIND_FOLDERS = {"model": "Models", "room": "Rooms", "map": "Maps", "cockpit": "Cockpit_Views", "interface": "Interface",
                "unlisted": "Unlisted"}


def rip(files, item, out, args, anim_table, rest_table=()):
    data = files.read(item.model)
    model = M.Model(item.name, data)
    if not model.meshes:
        return None
    model.load_recolors(files, item.recolors)
    model.load_animations(files, item.anim, item.share)     # (--no-anims drops them from the riplib model)
    node_filter = None
    is_room = item.kind == "room" or (item.kind == "cockpit" and item.room is not None)
    if is_room and args.room_nodes == "game":
        vis = room_visible_nodes(model, room_layer_mask(item.room[0]), item.room[0]["name"])
        node_filter = lambda n: vis[n.index]   # noqa: E731
    object_of = object_names = None
    if item.kind == "map" and len(model.nodes) > 1:
        object_of, object_names = map_object_grouping(model)
    sc = build_scene(model, is_room=is_room, node_filter=node_filter, object_of=object_of, object_names=object_names,
                     anim_names=anim_names_for(anim_table, item.name), face_front=not args.game_axes,
                     rest_anim=None if args.raw_rest else rest_pose_for(rest_table, item.name))
    if not sc.objects:
        return None
    folder = os.path.join(out, KIND_FOLDERS[item.kind], item.folder)
    os.makedirs(folder, exist_ok=True)
    base = export.safe(item.name)
    multi = len(sc.recolors) > 1
    extras = dict(game="Metroid Prime Hunters (Nintendo DS)", model_file=item.model,
                  animation_files=[p for p in (item.anim, item.share) if p])
    rmodel, skipped_color = export.to_model(sc, base, extras, args.blender_safe)
    cli.adjust(args, rmodel)
    written = riplib_export.write_textures(folder, rmodel)
    safe_model = None
    for r, rname in enumerate(sc.recolors):
        fbase = f"{base}_{export.safe(rname)}" if multi else base
        comment = f"{item.title} ({rname}) - Metroid Prime Hunters (DS), ripped with mphdsrip"
        rmodel.extras = dict(extras, recolor=rname)
        if "gltf" in args.formats:
            riplib_export.write_gltf(folder, rmodel, tex_anims=args.gltf_tex_anims, variant=r, name=fbase, bin_name=base + ".bin",
                                     indent=1)
        if "glb" in args.formats:
            riplib_export.write_glb(folder, rmodel, tex_anims=args.gltf_tex_anims, variant=r, name=fbase)
        if "dae" in args.formats:
            riplib_export.write_dae(folder, rmodel, variant=r, name=fbase)
        if "obj" in args.formats:
            riplib_export.write_obj(folder, rmodel, variant=r, name=fbase, comment=comment)
        if "blend" in args.formats:
            # from a glTF without the colour animations Blender's importer fails on (--blender-safe)
            if safe_model is None:
                safe_model, _ = export.to_model(sc, base, rmodel.extras, blender_safe=True)
                cli.adjust(args, safe_model)
            args.blends.add(folder, safe_model, name=fbase, tex_anims=True, variant=r)
    # texture (flipbook) animation frames
    tex_frames = 0
    if not args.no_tex_anims:
        tframes = texture_animation_frames(model, sc)
        for mi, anims in tframes.items():
            mname = export.safe(model.materials[mi].name)
            for ai, _fc, seq in anims:
                done = {}
                for _frame, t, p in seq:
                    if (t, p) in done:
                        continue
                    for r, rc in enumerate(model.recolors):
                        im = rc.rgba(t, p)
                        if im is None:
                            continue
                        rn = f"_{export.safe(rc.name)}" if multi else ""
                        fn = f"{base}{rn}_texanim{ai:02d}_{mname}_{len(done):02d}.png"
                        from PIL import Image
                        Image.fromarray(im, "RGBA").save(os.path.join(folder, fn))
                        tex_frames += 1
                    done[(t, p)] = True
    ntris = sum(len(p.tris) for o in sc.objects for p in o["prims"])
    skipped = len(skipped_color) if args.gltf_tex_anims and ("gltf" in args.formats or "glb" in args.formats) else 0
    return dict(kind=item.kind, name=item.name, title=item.title, folder=os.path.relpath(folder, out),
                mode="skinned" if sc.skinned else "static", objects=len(sc.objects), triangles=ntris,
                materials=len(sc.materials_used), textures=len(written), recolors=",".join(sc.recolors),
                animations=len(sc.animations), texture_anim_frames=tex_frames, color_anims_skipped=skipped,
                rest_pose=("" if sc.rest_anim is None else
                           (anim_names_for(anim_table, item.name) or {}).get(sc.rest_anim, f"anim_{sc.rest_anim:02d}")),
                billboards=sum(1 for j in sc.joints if j["billboard"]) if sc.joints else 0,
                env_mapped=sum(1 for mi in sc.materials_used if sc.materials[mi]["env_map"]),
                model_file=item.model, warnings=" | ".join(sc.warnings), stats=rmodel.stats())


DUMPS = {"files": "the ROM's files, the .arc archives unpacked into _archives/<name>/ as MphRead does; "
         "mphdsrip reads that folder like the ROM"}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help=".nds ROM, folder of extracted ROM files, or .zip of them")
    ap.add_argument("-o", "--out", default="mph_models", help="output folder (default mph_models)")
    ap.add_argument("--only", help="comma-separated model/room names or folder names (wildcards allowed)")
    ap.add_argument("--kinds", default="model,room,map,cockpit,unlisted",
                    help="what to rip: model, room, map, cockpit, interface, unlisted "
                         "(default model,room,map,cockpit,unlisted)")
    ap.add_argument("--room-nodes", choices=["game", "all"], default="game",
                    help="rooms: only the parts the game shows in that room (default), or every part")
    ap.add_argument("--game-axes", action="store_true",
                    help="keep the game's orientation (models face -Z) instead of turning them to face +Z")
    ap.add_argument("--raw-rest", action="store_true",
                    help="keep the model files' own rest pose everywhere (see data/rest_pose.tsv)")
    cli.add_fps(ap, "30, the game's")
    cli.add_no_bones(ap, "texture and colour animations stay")
    cli.add_formats(ap)
    cli.add_no_anims(ap, "the models keep their skeleton (with --no-bones too: static meshes)")
    cli.add_no_tex_anims(ap)
    cli.add_gltf_tex_anims(ap, "here: the materials' UV, colour and texture animations")
    ap.add_argument("--blender-safe", action="store_true",
                    help="with --gltf-tex-anims: leave out the material colour animations Blender's glTF "
                         "importer (4.4, 5.0) fails on")
    cli.add_list(ap)
    cli.add_verbose(ap)
    cli.add_blender(ap)
    cli.add_tmp(ap, "Blender's job lists")
    cli.add_dump(ap, DUMPS)
    ap.add_argument("--debug", action="store_true", help="stop at the first error with a traceback")
    cli.sort_help(ap, "mphdsrip")
    args = ap.parse_args(argv)
    args.formats = cli.formats(args)

    files = ndsfs.open_game(args.input, args.tmp)
    if cli.dump_kinds(args, DUMPS):
        dest = cli.dump_folder(args.out, "files")
        paths = files.all_paths()
        for p in paths:
            target = os.path.join(dest, *p.split("/"))
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with open(target, "wb") as f:
                f.write(files.read(p))
        print(f"{len(paths)} files written to {dest}")
        files.close()
        return
    if files.game_code and not files.game_code.startswith(("AMH", "A76")):
        print(f"warning: game code {files.game_code} is not Metroid Prime Hunters", file=sys.stderr)
    kinds = {k.strip() for k in args.kinds.split(",") if k.strip()}
    items = catalog(files, kinds)
    if args.only:
        pats = [p.strip() for p in args.only.split(",") if p.strip()]
        items = [it for it in items if any(fnmatch.fnmatch(it.name.lower(), p.lower())
                                           or fnmatch.fnmatch(it.folder.lower(), p.lower())
                                           or fnmatch.fnmatch(it.folder.rsplit("/", 1)[-1].lower(), p.lower())
                                           for p in pats)]
    if args.list:
        log = Log(verbose=args.verbose)
        for it in items:
            log.listed(f"{KIND_FOLDERS[it.kind]}/{it.folder}", it.model,
                       "" if files.exists(it.model) else "(not in this game's files)")
        log.listed_done()
        files.close()
        return
    os.makedirs(args.out, exist_ok=True)
    log = Log(verbose=args.verbose)
    args.blends = BlendJobs(args.blender, args.tmp, log.info)
    anim_table = load_anim_names()
    rest_table = load_rest_poses()
    rows, missing, failed = [], [], []
    for i, it in enumerate(items):
        if not files.exists(it.model):
            missing.append(it)
            continue
        try:
            res = rip(files, it, args.out, args, anim_table, rest_table)
        except ndsfs.FileNotInGame as e:
            missing.append(it)
            log.warn(f"{it.name}: missing file {e}")
            continue
        except Exception as e:     # noqa: BLE001
            if args.debug:
                raise
            failed.append((it, e))
            log.fail(it.name, e)
            continue
        if res is None:
            continue
        rows.append(res)
        log.model(res["folder"].replace(os.sep, "/"), it.model, res["stats"], res["warnings"])
    cols = ["kind", "name", "title", "folder", "mode", "rest_pose", "objects", "triangles", "materials", "textures", "recolors",
            "animations", "texture_anim_frames", "color_anims_skipped", "billboards", "env_mapped", "model_file", "warnings"]
    with open(os.path.join(args.out, "manifest.tsv"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\t".join(cols) + "\n")
        for r in rows:
            f.write("\t".join(str(r[c]) for c in cols) + "\n")
    log.warnings += args.blends.run()
    if missing:
        log.info(f"{len(missing)} models of the list are not in this game's files")
    log.done(args.out)
    files.close()


if __name__ == "__main__":
    main()
