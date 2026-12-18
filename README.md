# mphdsrip — batch 3D model ripper for Metroid Prime Hunters (DS)

Rips the 3D models of *Metroid Prime Hunters* (Nintendo DS) into ready-to-upload folders,
one per model, each containing

| file | contents |
|---|---|
| `<name>.gltf` + `<name>.bin` | glTF 2.0: one object per model part (node), materials, vertex colours; animated models also get their skeleton (the model's nodes); every animation is a named clip, scrolling textures and colour/transparency changes included |
| `<name>.glb` | with `--formats glb`: the same in one binary glTF file |
| `<name>.dae` | with `--formats dae`: COLLADA 1.4.1, same content (animations one after another on one timeline, with `<animation_clip>` ranges) |
| `<name>.obj` / `.mtl` | with `--formats obj`: Wavefront OBJ, one object per part, in the rest pose |
| `<name>.blend` | with `--formats blend`: the glTF imported into Blender, saved (needs Blender: `--blender PATH`, on the PATH, or through `BLENDER`; made without the colour animations Blender's importer fails on, as with `--blender-safe`) |
| `<name>_texNN_palPP.png` | textures (texture NN shown with palette PP), shared by all the formats |

and a `manifest.tsv` listing every model (folder, triangle / material / texture / animation
counts, recolors, which file it came from, warnings).

None of the formats contain their textures: they reference the PNG files beside them, since
The Models Resource wants textures as separate files. Keep the PNGs next to the models when
moving them.

No GUI and no Blender needed (except for `.blend` files): plain Python 3.9+ with `numpy` and
`Pillow`.

## Install

```
pip install numpy pillow
```

## Usage

```
python mphdsrip.py "Metroid Prime Hunters (USA).nds" -o mph_models
python mphdsrip.py extracted_files/ -o mph_models          # a folder of files extracted from the ROM
python mphdsrip.py mph_files.zip -o mph_models             # or a zip of that folder
python mphdsrip.py rom.nds -o out --only Samus_lod0,Kanden*  # some models only (wildcards work)
python mphdsrip.py rom.nds --list                          # list what would be ripped
```

The input can be the `.nds` ROM itself (its file system is read directly, by `riplib/ndsrom.py`;
`riplib/` is the code every *rip script shares, the same files in each: its `model.py` is
the model every ripper builds, which its `export.py` writes in every format) or the files
extracted from it with any tool (ndstool, Tinke, DSLazy...), as a folder or a zip: the folder
holding `models/` and `archives/` is found automatically. The `.arc` archives (rooms, the
hunters, shared effects) are unpacked in memory; an already unpacked `_archives` folder (as
MphRead makes) works too.

| option | effect |
|---|---|
| `--list` | list what would be ripped (folder, model file; the models whose file the game lacks are marked), write nothing and stop |
| `--dump files` | instead of ripping, write the ROM's files to `<out>/_dump/files/` (the `.arc` archives unpacked into `_archives/<name>/`, as MphRead does; mphdsrip reads that folder like the ROM) and stop |
| `--formats LIST` | what to write for each model, comma-separated: `gltf` (`.gltf` + `.bin`), `glb`, `dae`, `obj`, `blend` (made by Blender from the glTF, see `--blender`); `none` for the textures only. Default: `gltf` (`--format` is the same option) |
| `--fps N` | play the animations at N frames per second (default: 30, the game's) |
| `--no-bones` | no skeletons: animated models are written frozen in their rest pose, without joints or node animations (their texture and colour animations stay) |
| `--no-anims` | no node animations: the models keep their skeleton, in its rest pose (with `--no-bones` too: static meshes); their texture and colour animations stay |
| `--no-tex-anims` | no texture animations: none of the UV, colour and texture animations, no `_texanim` frame PNGs |
| `--gltf-tex-anims` | put the material animations (texture scrolling, colour pulses...) in the `.gltf` / `.glb` too (see "Skeletons and animations") |
| `--blender PATH` | the Blender program that makes the `.blend` files of `--formats blend` (default: `$BLENDER`, `blender` on the PATH, or the usual install folders) |
| `--tmp DIR` | folder for temporary files (Blender's job lists; default: the system's temporary folder) |
| `-v`, `--verbose` | print more: what is being done, details, and a traceback for each model that fails |
| `--only LIST` | only these model / room names or output folder names (comma-separated, `*` and `?` allowed) |
| `--kinds LIST` | what to rip: `model`, `room`, `interface` (menu and HUD models), `map` (the area maps), `cockpit` (the landing sites seen from the cockpit), `unlisted` (model files the game data doesn't name, see below). Default `model,room,map,cockpit,unlisted` |
| `--room-nodes game\|all` | rooms: only the parts the game shows in that room (default), or every part, layer-specific ones included |
| `--game-axes` | keep the game's orientation, where models face -Z (by default they are turned round to face +Z, see below) |
| `--raw-rest` | rest every model in its file's own pose (see "Skeletons and animations") |
| `--blender-safe` | with `--gltf-tex-anims`: leave out the material colour animations that Blender's glTF importer fails on (see "Skeletons and animations") |
| `--debug` | stop at the first error with a traceback |

## Output layout

```
mph_models/
  manifest.tsv
  Models/Samus_lod0/   Samus_lod0_pal_01.{gltf,dae,obj,mtl}  Samus_lod0_pal_02...  Samus_lod0.bin  *.png
  Models/AlimbicDoor/  ...
  Rooms/Alinos/Alinos_Gateway/   UNIT1_LAND.{gltf,bin,dae,obj,mtl} + textures
  Rooms/Celestial_Archives/...  Rooms/Vesper_Defense_Outpost/...  Rooms/Arcterra/...  Rooms/Oubliette/...
  Rooms/Multiplayer/Combat_Hall/  MP3_PROVING_GROUND.*
  Rooms/Shared/Biodefense_Chamber_02-05-04/  UNIT1_B1.*
  Maps/Alinos_1/  unit1_1nav.*    Maps/Celestial_Archives_2/ ...   Maps/Door_NAV/  Maps/PlayerPos_NAV/
  Cockpit_Views/Alinos/  unit1_land_cockpit.*   Cockpit_Views/Oubliette/ ...
  Unlisted/<model file name>/ ...
```

Rooms are sorted by area (from the game's internal room name: `UNIT1_...` is Alinos,
`UNIT2_...` the Celestial Archives...), multiplayer arenas into `Multiplayer`. A room model
the game uses in several areas (the boss arenas and the corridors to them) goes to `Shared`.
Folders take the room's in-game name; the files keep the game's internal name (`UNIT1_LAND`,
`MP3_PROVING_GROUND`), which says where they come from. When two rooms of one area share a
name (the two multiplayer Transfer Locks), the internal name is added to the folder name.

### Units and orientation

One game unit (4096 in the fixed-point data) is written as one metre, which makes Samus
1.79 m tall. All formats are Y-up. The game's models face -Z; glTF expects the front of a
model to face +Z, so everything (rooms included) is turned half a turn about Y, which puts
the hunters facing the front view in Blender and other viewers. `--game-axes` keeps the
game's coordinates instead.

### Area maps

`Maps` has the 3D area maps of the Thermal Positioner (the map screen), from the `hud`
folder: one per area (Alinos 1 and 2, Celestial Archives 1 and 2, Vesper Defense Outpost 1
and 2, Arcterra 1; there is no map file for Arcterra 2 or the Oubliette), plus the door and
player-position markers drawn on them. Each room of a map is one object, named after the
map's node and the room's in-game name (`Unit1_Land (Alinos Gateway)`); `Con01`... are the
corridors between them. The maps are plain white in the files: the game colours rooms
(visited or not, current room) as it draws them.

### Cockpit views

`Cockpit_Views` has the landing sites as the game shows them from the gunship's cockpit,
when landing and taking off (`hud/*_land_cockpit`): lighter copies of each area's gateway
room, the Oubliette's included. They are ripped like rooms: in room space, with the parts the
landing-site room shows in the story.

### What's in the game, and where the list comes from

MPH has no table of its models in a readable form: the game code knows which files make up
each model. mphdsrip uses the list worked out by the [MphRead](https://github.com/NoneGiven/MphRead)
project (`data/models.tsv`, `data/rooms.tsv`, generated from MphRead's metadata by
`tools/gen_metadata.py`): for every model, its model file, its animation file(s) and, per
recolor, where its textures and palettes come from (many models keep their textures in a
separate `_Tex.bin`, or share another model's). Rooms get their in-game names ("Alinos
Gateway"); rooms that load the same model with the same visible parts are ripped once, the
folder named after all of them.

Any other `*_Model.bin` in the game (test models, leftovers) is ripped too, as **Unlisted**,
with the textures in its own file.

### Recolors

Models that come in several colours (the hunters' palette swaps and team colours, door
colours...) get one set of `.gltf` / `.dae` / `.obj` + `.mtl` files per recolor, named
`<name>_<recolor>`. All of a model's `.gltf` files share one `.bin`. Textures that are
identical between recolors are written once.

### Skeletons and animations

Models with node animations get a skeleton: each node of the model is a joint, and every
vertex follows the node the game moves it with (weight 1 — the DS has no vertex blending).
Each animation is a separate clip in the glTF (`anim_00`, `anim_01`... or the game's names
where known, from `data/anim_names.tsv`: the hunters' `Idle`, `WalkForward`, `Morph`..., their
alt forms', and their arm cannons', where each animation has a base clip and one clip per
weapon for that weapon's effects, e.g. `Charging` and `Charging_Judicator`), at
30 frames a second, the game's rate. In the DAE they are laid end to end on one timeline,
each also given as an `<animation_clip>`.

The rest (bind) pose is the one in the model file: the hunters stand in a T-pose. The arm
cannons are the exception: in their file the barrel parts lie apart until an animation puts
them together, so they rest in the first frame of their `Idle` clip, as the game shows them
(`data/rest_pose.tsv` lists such models; the manifest's `rest_pose` column says which clip
was used). `--raw-rest` keeps the file's rest pose for them too.

Models without node animations are written as static meshes in their rest pose, one object
per part, without a skeleton. Rooms are static except for their animated parts.

An animation in MPH also drives the materials: texture scrolling, rotation and scaling (lava,
water, screens, beams: 130-odd models and rooms) and colour/transparency pulses. They are in
the `.blend`, and in the glTF with `--gltf-tex-anims`, as part of the same clip, through the
`KHR_texture_transform` and `KHR_animation_pointer` extensions: Blender 4.4+ imports them
(the material's mapping and colour are animated by the clip's action), as do the Babylon.js
sandbox and three.js-based viewers. Programs that don't know the extensions just show the
material at rest.

A model whose only animations are material ones gets clips without a skeleton.

**Blender caveat:** Blender's glTF importer (4.4 and 5.0) has a bug that makes it fail on a
colour animation of an opaque material (or of a lit textured one), and then import nothing
at all; 30 models have such animations. The files are valid (the Khronos validator
accepts them, other viewers play them). To open those models' `--gltf-tex-anims` glTFs in
Blender, add `--blender-safe`, which leaves these animations out; the manifest's `color_anims_skipped`
column then counts what was left out per model.

COLLADA can't describe material animations, so the DAE has the node animations only. The OBJ
is always the rest pose.

### Materials

Materials keep the game's colour, transparency (material alpha, and textures with alpha:
`MASK` for cut-out, `BLEND` for translucent), culling (`doubleSided` where the game draws both
sides; faces the game culls from the front are turned around) and texture wrapping (repeat,
clamp, mirror). Like every PS1/DS model the *rip scripts write, materials are full-lit and
unshaded (`KHR_materials_unlit` in glTF, `illum 0` in OBJ) with unfiltered (nearest-neighbour)
textures: the materials the game lights show their diffuse colour, the colour they have in full
light (their glTF extras say `lit_in_game`). Vertex colours are kept; a material whose
vertices all share one colour gets it as its own colour instead, so OBJ viewers (which ignore
vertex colours) show it.

OBJ has no mirrored texture wrapping: for those materials the `.mtl` points to a
`..._mirrorS/T/ST.png` copy of the texture with its mirror image appended, and the OBJ's UVs
are scaled to match.

### What can't be carried over

- **Environment-mapped materials** (the game makes their UVs from the normals: reflective
  visors and metal) have the UVs of the model file, which only make sense in the game. They are
  marked in the manifest (`env_mapped`) and in the glTF material's `extras`.
- **Billboards** (parts that always face the camera) are exported facing their rest direction;
  counted in the manifest.
- **UV and material animations** are in the glTF only (see above). The format also has
  texture flipbook animations (`<name>_texanimAA_<material>_NN.png` frames would be written),
  but no model in the game uses them.

## Credits

The model, animation, texture and archive formats, and the list of models, rooms and
recolors, come from **[MphRead](https://github.com/NoneGiven/MphRead)** by NoneGiven
(MIT License): mphdsrip's parsers are a Python port of its C# code. MphRead in turn credits
dsgraph, Chemical's model format documentation, McKay42's mph-model-viewer and
mph-arc-extractor, and Barubary's dsdecmp.

MphRead's licence is in `LICENSE-MphRead`. mphdsrip itself is under the GPL v3 (`LICENSE`).
