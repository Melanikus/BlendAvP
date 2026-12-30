"""Convert a Blender mesh into REBINFF2 bytes.

Supports four modes:
    build_rif_bytes(mesh)                          — single mesh
    build_rif_multi([obj, ...])                    — multi REBSHAPE + RBOBJECT
    build_rif_multi([obj, ...], hierarchy={...})   — + OBJCHIER
    build_rif_level([obj, ...], level_name, ...)   — + REBENVDT + MODULEDT

Axis convention: Blender's world (X right, Y forward, Z up) is rotated to
RIF's world (X right, Y up, Z forward) via blender_to_rif_axis. Vertices,
normals and object transforms all go through the same rotation so the
round-trip through the community importer is lossless.

OBJ_FLAGS:
    - OBJ_FLAGS corrected to 0x200 (MODULE_OBJECT only), verified against
      battle.rif.

Spawn and texture override:
    - Safe Spawn places AVPSTART at AABB centre so AllNewModuleHandler
      creates DISPLAYBLOCKs for our modules.
    - texture_override forces bitmap_idx 0 pointing at a real .RIM.

Prelight path:
    - Prelight via SHPVTINT is the ONLY way to light static geometry in
      AvP without a full placed-light-object system (see bh_light.c).
      VertexIntensity_Standard_Opt in Kshape.c reads SHPVTINT only when the
      runtime shape has ShapeFlag_PreLit — without prelight and without
      runtime lights every vertex colour is 0 and the geometry renders black.
    - build_rif_level emits SHPVTINT (all-white prelight by default).
    - LightScaleChunk fixed: 40-byte payload, not 44.
    - StandardLightChunk defaults fixed: brightness = ONE_FIXED (65536),
      spread = 4096 (full circle).

Shape flag and object header:
    - Bit 0x00000001 does not make the loader treat the shape as a .3DS
      import or swap geometry axes: `ShapeFlag_3DS_AxisFlip` is only
      defined in shape.h and no compiled source reads it.
    - `build_rif_bytes` no longer writes a zero quaternion in OBJHEAD1.

Prelight flag collision ("empty level with Include Prelight on"):
    - shape.h:421 defines ShapeFlag_PreLit = 0x00001000 and
      SHPCHUNK.HPP:15 defines SHAPE_FLAG_EXTERNALFILE = 0x0001000: the SAME
      bit. Writing ShapeFlag_PreLit into SHPHEAD1.flags therefore made
      Projload.cpp:1974 take the "imported shape" branch, which calls
      copy_to_mainshapelist() with a stale object pointer (line 1986) and
      routes every linked object to deal_with_placed_object() instead of
      copy_to_module(). No MODULE is registered, AllNewModuleHandler
      (MODULE.C:123) creates no DISPLAYBLOCK, and the level renders empty.
      The file still validated: it is a loader-side semantic collision.
    - Fix: never write bit 0x1000 into SHPHEAD1.flags. Prelight is activated
      by the SHPVTINT chunk alone — Projload.cpp:1455/2067 OR the bit into
      the runtime shape on its own.
"""
from math import sqrt

from . import modules
from .entry_points import EntryModule, FLAG_VERTICAL, compute_entry_point
from .chunks.environment_settings import AVPEnvironmentChunk
from .chunks.trigger import DeathVolume
from .chunks.path import PathChunk, PathPoint
from .chunks.strategy import (GeneratorStrategyChunk, STRAT_ENEMY,
                              compose_mission_data)
from .chunks.sound import SoundDirectoryChunk, SoundObjectChunk
from .chunks.strategy import AVPStrategyChunk, ObjectProjectDataChunk
from .chunks.waypoint import WaypointChunk
from .types import (
    DEFAULT_LOCK_USER, DEFAULT_NOTES, DEFAULT_UV_PIXELS,
    meters_to_rif, uv_to_rif_pixels, blender_to_rif_axis,
)
from .texture_library import rim_name_for_material
from .chunks.root import GodFatherChunk, RIFVersionChunk
from .chunks.shape import ShapeChunk
from .chunks.header import ShapeHeaderChunk
from .chunks.vertex import ShapeVertexChunk
from .chunks.vnormal import ShapeVertexNormalChunk
from .chunks.pnormal import ShapePolygonNormalChunk
from .chunks.anim import TextureAnimationChunk
from .chunks.polygon import ShapePolygonChunk
from .chunks.uv import ShapeUVCoordChunk
from .chunks.centre import ShapeCentreChunk
from .chunks.object import (
    ObjectChunk, ObjectHeaderChunk,
    ObjectInterfaceDataChunk, ObjectNotesChunk,
)
from .chunks.hierarchy import (
    ObjectHierarchyChunk, ObjectHierarchyDataChunk,
    ObjectHierarchyNameChunk,
)
from .chunks.environment import (
    EnvironmentDataChunk, EnvironmentHeaderChunk, RIFNameChunk,
    BMPNamesChunk, BMPNamesVersionChunk, BMPNamesExtraDataChunk,
    EnvironmentScaleChunk, SpecialObjectsChunk, PlayerStartChunk,
    AVPGeneratorChunk, generator_flags, GlobalGeneratorDataChunk,
    GEN_MULTIPLAYERSTART, AVPGeneratorExtraChunk, GeneratorExSettingsChunk,
    AVPEnvironmentSettingsChunk,
    MATRIX_ONE,
)
from .chunks.lighting import (
    LightSetChunk, LightSetHeaderChunk, AmbienceChunk, LightScaleChunk,
    StandardLightChunk, ShapeVertexIntensitiesChunk,
    IDENTITY_MATRIX_16_16, ONE_FIXED,
)
from .ai_clusters import (cluster_kind, master_map,
                          slaves_of, without_internal_edges)
from .chunks.module import (AIModuleMasterChunk, AIModuleSlaveChunk,
                            ModuleFlagChunk, ObjectModuleDataChunk, module_flags,
                            AdjacentModuleEntryPointsChunk, VModuleArrayChunk,
                            ModuleAcousticsChunk,)
from .chunks.alt_locations import AlternateLocationsChunk
from .chunks.track import conjugate


# ------------------------------------------------------------------ constants

# Shape_Header_Chunk.flags. Bit layout verified against shape.h:
#
#     0x00000001  ShapeFlag_3DS_AxisFlip        (defined only, never read)
#     0x00000002  ShapeFlag_RSP
#     0x00000004  ShapeFlag_Detail
#     0x00000010  ShapeFlag_AugZ
#     0x00000020  ShapeFlag_AugZ_Lite
#     0x00000040  ShapeFlag_Free1
#     0x00000080  ShapeFlag_SizeSortItems
#     0x00000100  ShapeFlag_VSC_tx3d
#     0x00000200  ShapeFlag_ZSP
#     0x00000400  ShapeFlag_Sprite
#     0x00000800  ShapeFlag_SpriteR
#     0x00001000  ShapeFlag_PreLit / SHAPE_FLAG_EXTERNALFILE  <<< COLLISION
#     0x00002000  ShapeFlag_Cylinder
#     0x00008000  ShapeFlag_SpriteResizing
#     0x00010000  ShapeFlag_MultiViewSprite
#     0x00020000  ShapeFlag_UnrotatedPoints
#     0x00040000  ShapeFlag_HasTextureAnimation
#
# ROOT CAUSE of the "empty level with prelight on" bug:
#
#   shape.h:421       #define ShapeFlag_PreLit        0x00001000
#   SHPCHUNK.HPP:15   #define SHAPE_FLAG_EXTERNALFILE 0x0001000
#
# The two constants share bit 0x1000. Writing ShapeFlag_PreLit into
# SHPHEAD1.flags therefore also raises SHAPE_FLAG_EXTERNALFILE, and
# Projload.cpp:1974 sends the shape down the "imported shape" branch:
#
#   * copy_to_mainshapelist() is called with the stale `ob` of the previous
#     object loop (Projload.cpp:1986) instead of the object being processed,
#     so the shape's vertices are transformed by a dangling pointer;
#   * every linked object is pushed to deal_with_placed_object() and never to
#     copy_to_module(), so no MODULE is registered and AllNewModuleHandler
#     (MODULE.C:123) can never create a DISPLAYBLOCK — the level renders as
#     empty even though collisions and loading report no error.
#
# The bit is NOT needed in the file: Projload.cpp:1455/2067 OR it into the
# runtime shape as soon as the RBOBJECT carries a matching SHPVTINT.
# So prelight is driven purely by SHPVTINT, and the file-side flag stays 0.
SHAPE_FLAG_PRELIT = 0x00001000   # ShapeFlag_PreLit — do NOT write to a file

# Alias for the loader-side meaning of the same bit (SHPCHUNK.HPP:15).
SHAPE_FLAG_EXTERNALFILE = 0x00001000   # makes Projload.cpp:1974 misfire

# Flags actually written into SHPHEAD1. Always 0 for our exports: prelight is
# activated by the SHPVTINT chunk, and 0x1000 must stay clear to avoid the
# SHAPE_FLAG_EXTERNALFILE collision above.
SHAPE_FLAG_RECENTRED = 0x00002000   # SHPCHUNK.HPP:16, set when the
                                    # vertices have been moved to the
                                    # origin and location carries the
                                    # shift. 4554 of retail's 16653
                                    # shapes carry it.
SHAPE_FLAGS_DEFAULT = SHAPE_FLAG_RECENTRED

# Prelight path: full white per vertex (packed 0x00RRGGBB).
PRELIGHT_WHITE = 0x00FFFFFF


SHAPE_VERSION_NO = 1
POLY_FLAGS = 0x00C00000
POLY_ENGINE_TYPE = 7

# OBJHEAD1.flags — verified against OBCHUNK.HPP + battle.rif.
#
#   OBJECT_FLAG_BASE_OBJECT   0x0000100  base object marker
#   OBJECT_FLAG_MODULE_OBJECT 0x0000200  participates in module/collision system
#   OBJECT_FLAG_PLACED_OBJECT 0x0000400  handled by deal_with_placed_object
#   OBJECT_FLAG_PCLOAD        0x0008000  platform-specific load flag
#   (AVPGAMEMODE* bits only apply to generators/placed pickups)
#
# Every static renderable module in battle.rif uses exactly 0x200.
OBJ_FLAGS = 0x00000200

# What retail puts on a placed object. Measured across the 63 shipping levels:
# 4530 objects carry exactly this, and it is the six bits below. `PCLOAD` is not
# decorative -- `Objsetup.cpp:2278` skips an object without it **silently**, and
# one of the AVPGAMEMODE bits is likewise required before the object is created
# at all. All three race bits are set because a pickup is not race-specific in
# the shipping data.
PLACED_OBJECT_FLAGS = 0x0000FC00
# The one flag the game asks for to tell a placed object from a module.
OBJECT_FLAG_PLACED = 0x00000400

# The flags an object had in the file it was opened from, as a Custom Property.
OBJECT_FLAGS_PROP = "rif_object_flags"
OBJ_VERSION_NO = 1

# `shape.h:625` -- the polygon marks where a light flare goes: the engine
# averages its vertices into the flare's position (`bh_light.c:183-203`).
POLY_FLAG_LIGHT_CORONA = 0x20000000

# `shape.h:548` -- "Don't draw this item". A corona polygon is a marker, not a
# surface: the engine only reads its centroid, so leaving it drawable put a
# static textured quad next to the flare, with whatever alpha its texture had.
POLY_FLAG_NOT_VISIBLE = 0x00000001

# Surface bits, `shape.h:548-559`.
POLY_FLAG_NOLIGHT = 0x00000002
POLY_FLAG_TRANSPARENT = 0x00000010
POLY_FLAG_NO_BFC = 0x00000020


def _slot_flags(mesh):
    """Return the polygon flags each material slot asks for."""
    flags = []
    for material in mesh.materials:
        value = POLY_FLAGS
        if material is not None and getattr(
                material, "rif_material_light_corona", False):
            value |= POLY_FLAG_LIGHT_CORONA | POLY_FLAG_NOT_VISIBLE
        invisible = bool(material is not None and getattr(
            material, "rif_material_invisible", False))
        if invisible:
            # Not drawn, still solid: `Dynamics.c:2699` only steps over a notvis
            # polygon when the moving object carries `IgnoresNotVisPolys`, and the
            # only thing that sets it is a weapon (`bh_weap.c:1066`). So players
            # and NPCs collide, shots pass through.
            value |= POLY_FLAG_NOT_VISIBLE
        if material is not None and not invisible:
            # Invisible wins: a polygon that is never drawn has nothing to blend.
            if getattr(material, "rif_material_transparent", False):
                value |= POLY_FLAG_TRANSPARENT
            if getattr(material, "rif_material_two_sided", False):
                value |= POLY_FLAG_NO_BFC
            if getattr(material, "rif_material_unlit", False):
                value |= POLY_FLAG_NOLIGHT
        flags.append(value)
    return flags


POLY_BITMAP_MASK = 0x00000FFF
POLY_UV_HI_MASK  = 0x0000F000
BITMAP_IDX_PROP = "rif_bitmap_idx"
# Texture numbers in a RIF start at 1: every retail file numbers its BMPNAMES
# entries 1, 2, 3... and no polygon names texture 0. The original level editor
# (inteng) finds no texture behind number 0 and crashes on a polygon that names
# it (seen in its Strategy Data > No Textures view), so the exporter writes a
# texture's position in its list plus this, never the bare position. Every
# texture number below (BMPNAMES, polygons, TEXTANIM frames) is in this form;
# only a lookup into the Python list subtracts it again.
FIRST_BITMAP_INDEX = 1

DEFAULT_LIGHT_SET = "NORMALLT"

# LTCHUNK.HPP:15 — marks a STDLIGHT as one SetUpRunTimeLights should adopt.
LIGHT_LOCAL_FLAG_RUNTIME = 0x00000010


# ------------------------------------------------------------------ public API

def build_rif_bytes(mesh, object_name: str = None,
                    include_prelight: bool = True,
                    texture_animations=None) -> bytes:
    """Serialise a single Blender mesh to a REBINFF2 byte buffer.

    include_prelight : when True (default), emit an all-white SHPVTINT
        and set ShapeFlag_PreLit on the shape so the engine reads it.
        Without prelight, VertexIntensity_Standard_Opt in Kshape.c
        returns a zero vertex colour and the mesh renders black.
    """
    if object_name is None:
        object_name = mesh.name or "Mesh"

    slot_bitmaps = _resolve_bitmap_indices(mesh)
    shape_flags = SHAPE_FLAGS_DEFAULT

    shape = _build_shape_chunk(
        mesh, object_name, 1, slot_bitmaps, shape_flags=shape_flags,
        texture_animations=texture_animations,
    )

    num_vertices = len(mesh.vertices)
    prelight = None
    if include_prelight and num_vertices > 0:
        prelight = [PRELIGHT_WHITE] * num_vertices

    obj = _build_object_chunk(
        name=object_name,
        location_rif=(0, 0, 0),
        orientation_rif=(0.0, 0.0, 0.0, 1.0),
        index_num=0,
        shape_id_no=1,
        num_vertices=num_vertices,
        module_data=None,
        prelight_intensities=prelight,
    )
    root = GodFatherChunk([
        RIFVersionChunk(0),
        shape,
        obj,
    ])
    return root.serialize()


def build_rif_multi(objects, hierarchy=None, visibility=None,
                    include_prelight: bool = True) -> bytes:
    """Serialise a list of Blender mesh objects into one REBINFF2 buffer.

    No environment envelope, no module data — this is the export path used
    when assembling pieces before handing them to a level build.
    """
    objects = list(objects)
    if not objects:
        raise ValueError("build_rif_multi requires at least one object")

    # See the SHAPE_FLAG_EXTERNALFILE note above: the file-side flags stay 0
    # and prelight travels in the SHPVTINT chunk only.
    shape_flags = SHAPE_FLAGS_DEFAULT

    shapes = []
    objs = []
    for i, obj in enumerate(objects):
        if obj.type != "MESH":
            raise ValueError(f"Object {obj.name!r} is not a mesh")
        file_id = i + 1
        slot_bitmaps = _resolve_bitmap_indices(obj.data)
        shape = _build_shape_chunk(
            obj.data, obj.name, file_id, slot_bitmaps,
            shape_flags=shape_flags, recentre=True,
            matrix=_rotation_scale_matrix(obj),
            texture_animations=_texture_animations_for(obj),
        )
        shapes.append(shape)

        loc, rot_q, _scale = obj.matrix_world.decompose()
        bx, by, bz = blender_to_rif_axis(loc.x, loc.y, loc.z)
        shift = shape.origin_offset
        loc_rif = (meters_to_rif(bx) + shift[0], meters_to_rif(by) + shift[1],
                   meters_to_rif(bz) + shift[2])
        orient_rif = _convert_orientation(rot_q)

        num_vertices = len(obj.data.vertices)
        prelight = None
        if include_prelight and num_vertices > 0:
            prelight = [PRELIGHT_WHITE] * num_vertices

        objs.append(_build_object_chunk(
            name=obj.name,
            location_rif=loc_rif,
            orientation_rif=orient_rif,
            index_num=i,
            shape_id_no=file_id,
            num_vertices=num_vertices,
            module_data=None,
            prelight_intensities=prelight,
        ))

    children = [RIFVersionChunk(0)] + shapes + objs
    # NOTE: the OBJCHIER / OBJHIERD / OBHIERNM chunks are deliberately NOT
    # written. They appear in ZERO of the 63 retail levels, and emitting them
    # crashes the game on level load as soon as anything is parented. The
    # outliner hierarchy is still read for the module visibility graph; it just
    # does not belong in the file.

    return GodFatherChunk(children).serialize()


def written_as_placed(obj):
    """True when an object is written as a placed object and not as a module.

    The one place this is decided. `Projload.cpp:2078` sends an object down
    `deal_with_placed_object` or `deal_with_module_object` by the flag this
    becomes, so it settles where the object's rotation lives, whether it gets a
    module's data, and whether a module can have it as a neighbour.
    """
    return bool(getattr(obj, "rif_object_type", "MODULE") != "MODULE"
                or getattr(obj, "rif_module_plat_lift", False)
                or getattr(obj, "rif_module_fan", False)
                or getattr(obj, "rif_track_enabled", False)
                or getattr(obj, "rif_fragments", False)
                or getattr(obj, "rif_placed_light", False)
                or getattr(obj, "rif_placed_switch", False))


def build_rif_level(objects, level_name, texture_paths=None, texture_sizes=None,
                    player_start=None, player_orientation=None,
                    hierarchy=None, visibility=None, global_scale=None,
                    lights=None, ambient=255,
                    light_set_name=DEFAULT_LIGHT_SET,
                    include_litscale=True,
                    emit_runtime_lights=False,
                    sky_colour=(128, 128, 128),
                    include_avpenvir=True,
                    include_module_data=True,
                    include_prelight=True,
                    prelight_colour=PRELIGHT_WHITE,
                    object_intensities=None,
                    shape_flags_override=None,
                    spawns=None,
                    global_generator=None,
                    waypoints=None,
                    placed_objects=None,
                    sounds=None,
                    sound_directory=None,
                    paths=None,
                    envir=None,
                    death_volumes=None,
                    mission_objective=None,
                    area_switches=None,
                    multi_switches=None,
                    link_switches=None,
                    self_destructs=None,
                    messages=None,
                    particles=None) -> bytes:
    """Assemble a level RIF: shapes + objects + MODULEDT + REBENVDT.

    Composition:
        REBINFF2
          RIFVERIN
          REBSHAPE x N + RBOBJECT x N   (each RBOBJECT carries MODULEDT + SHPVTINT)
          OBJCHIER (opt.)
          REBENVDT
            ENDTHEAD + RIFFNAME + BMPNAMES + BMNAMEXT + BMNAMVER
            SPECLOBJ > AVPSTART (opt.)
            LIGHTSET (LTSETHDR + [LITSCALE] + AMBIENCE + STDLIGHT x N)
            AVPENVIR (opt.)
            ENVSDSCL (opt.)

    include_module_data : when True (default), every RBOBJECT receives a
        MODULEDT chunk with a full VMDARRAY of peer indices and an empty
        ADJMDLEP. This is what makes the geometry visible to the physics
        engine. Set False only for debugging.

    include_prelight : when True (default), every RBOBJECT gets a SHPVTINT
        with the given per-vertex intensity, which is the ONLY path to lit
        static geometry without a full placed-light-object system. The
        loader then sets ShapeFlag_PreLit on the runtime shape by itself
        (Projload.cpp:1455/2067); the flag is deliberately NOT written into
        SHPHEAD1 (see the SHAPE_FLAG_EXTERNALFILE collision note at the top
        of this module). Set False to omit SHPVTINT and reproduce the unlit
        export.

    lights : optional list of light spec dicts written as STDLIGHT chunks.
        `location` is in RIF millimetres, ALREADY axis-converted (x, -z, y) --
        the operator's `_collect_scene_lights` does that once, so the STDLIGHT
        record and the prelight bake compare positions in the same space as
        SHPRAWVT. Brightness is 16.16 fixed point, range is RIF millimetres and
        colour is packed 0x00BBGGRR. There is no fallback light: pass an empty
        list for an empty LIGHTSET. A fabricated light would light the player
        and NPCs, which read exactly these chunks.

    emit_runtime_lights : when True, every written STDLIGHT also gets
        LOFlag_Runtime so the engine's SetUpRunTimeLights adopts it as a real
        light for whichever module contains it. That is what lights dynamic
        objects — players, NPCs, dropped items — because only module objects
        carry ObFlag3_PreLit (comp_map.c:457) and are skipped by Avpview.c:170.
        Leave True for playable levels.

    prelight_colour : packed 0x00RRGGBB per-vertex intensity used when
        `object_intensities` has no entry for an object. Use PRELIGHT_WHITE
        for a fully-lit flat surface.

    object_intensities : optional list aligned with `objects`, each entry
        either None or a list of packed 0x00RRGGBB values, one per vertex of
        that mesh. This is where baked point-light results go: compute them
        with `rif.lighting.bake_for_object` so the values match what the
        engine would have produced itself.

    sounds : optional list of dicts, one per sound emitter. Keys:
            position     : (x, y, z) in RIF millimetres
            wav_name     : the file, resolved against `sound_directory`
            snd_name     : this level's name for the emitter
            inner_range  : full volume inside this radius, millimetres
            outer_range  : silence outside it
            max_volume   : 0-127
            pitch, flags, probability

    paths : optional list of dicts, one per patrol route. Keys:

            name         : the route's name, for people and the editor; the
                           engine addresses paths by index, not by name
            path_id      : index into the engine's PathArray. Must be dense from
                           zero -- `Projload.cpp:178` sizes that array from the
                           highest id it sees, so a gap wastes memory and
                           suggests the ids are meant to be consecutive
            flags        : PATH_FLAG_*; retail uses BACK_AND_FORTH on 80% and
                           LOOP on none
            points       : list of (module_index, (x, y, z) millimetres), in
                           order. Each module must exist, and the module a
                           generator starts on must be one of them or the engine
                           logs "Error setting up path" and asserts
                           (`Objsetup.cpp:2480`)

    sound_directory : optional string such as "env\\Temple". Written as a
        SOUNDDIR chunk beside SPECLOBJ. Retail's values are the level's own
        folder, and every retail level that places a sound has one, so a level
        with sounds and no directory is a level whose sounds will not resolve.

    placed_objects : optional list of dicts, each describing one placed
        object such as a pickup. Keys:
            mesh      : the mesh datablock to export as its REBSHAPE
            name      : object name written to OBJHEAD1
            location  : (x, y, z) in RIF millimetres
            orientation : quaternion, already in RIF form
            strategy  : keyword arguments for `AVPStrategyChunk`

        A placed object gets a shape and an RBOBJECT but **no MODULEDT**: the
        engine treats it as a thing in the world rather than as space the player
        walks through, and it is the presence of the group flag that decides
        that (Projload.cpp:2078). Its shape index continues the module
        numbering, because the loader resolves shapes through one list.

    waypoints : optional {module index: [record, ...]} mapping. Each record
        is `(min, max, centre, flags, links)` in absolute RIF millimetres. A
        module with no entry gets no WAYPOINT chunk at all.

    shape_flags_override : force a specific SHAPE_FLAGS value instead
        of the computed one. Kept for diagnostics only — never set bit
        0x1000 on a module shape (see the SHAPE_FLAG_EXTERNALFILE note at
        the top of this module).
    """

    global _LEVEL_NAME
    _LEVEL_NAME = str(level_name)
    objects = list(objects)
    # No shell is a legal level: a scene holding only placed objects still has a
    # world, a texture table and an environment, which is everything the engine
    # needs to load. Refusing it made a block-out of one pickup unexportable.
    if not objects and not placed_objects:
        raise ValueError(
            "build_rif_level needs objects or placed objects; it has neither")

    # A door leaf is a child mesh of a module marked as a door. Its geometry
    # goes into SHPMORPH > SUBSHAPE, not into a shape and module of its own, so
    # it leaves the module list here -- before anything is indexed. file ids,
    # object indices, module origins and the hierarchy all derive from this
    # list, and dropping a mesh later would shift every one of them.
    door_leaves = {}
    for candidate in objects:
        if not getattr(candidate, "rif_module_door", False):
            continue
        for child in candidate.children:
            if child.type == "MESH":
                door_leaves[candidate.name] = child
                break
    if door_leaves:
        leaves = {leaf.name for leaf in door_leaves.values()}
        # `object_intensities` is aligned with the list as it arrived, so it has
        # to lose the same entries. Filtering only `objects` shifted every baked
        # light after the door by one, and the corridor past it lit up in the
        # wrong colours.
        if object_intensities and len(object_intensities) >= len(objects):
            kept = [value for obj, value in zip(objects, object_intensities)
                    if obj.name not in leaves]
            if kept:
                object_intensities = kept
        objects = [obj for obj in objects if obj.name not in leaves]
        if not objects:
            raise ValueError(
                "the scene has only door leaves; a leaf needs its module")

    # Indices of the modules that are doors. Their neighbours list them with a
    # non-zero `branch_no`, and that entry is the only thing that makes the
    # engine treat a module as a door at all (`Projload.cpp:2344`).
    door_peers = {index for index, candidate in enumerate(objects)
                  if getattr(candidate, "rif_module_door", False)}

    # Prelight is carried by SHPVTINT and activated by the loader itself
    # (Projload.cpp:1455/2067). SHPHEAD1.flags must stay 0: bit 0x1000 is
    # ALSO SHAPE_FLAG_EXTERNALFILE (SHPCHUNK.HPP:15) and triggers the
    # imported-shape branch at Projload.cpp:1974, which never registers a
    # module — the level then renders empty.
    if shape_flags_override is not None:
        shape_flags = shape_flags_override
    else:
        shape_flags = SHAPE_FLAGS_DEFAULT

    n_objects = len(objects)
    all_indices = list(range(n_objects))

    # Module bounding boxes in RIF millimetres, in the same frame the object
    # locations use. Computed up front because the linking step needs every
    # module's box before it can write any module's chunk.
    module_bounds = []
    module_origins = []
    entry_modules = []
    for obj in objects:
        if obj.type != "MESH":
            raise ValueError(f"Object {obj.name!r} is not a mesh")
        loc, _rot, _scale = obj.matrix_world.decompose()
        bx, by, bz = blender_to_rif_axis(loc.x, loc.y, loc.z)
        world_origin = (meters_to_rif(bx), meters_to_rif(by),
                        meters_to_rif(bz))
        # The shape is recentred below, so the module's position has to absorb
        # the same shift. world_origin is the true world position and is what
        # the module box and the AI entry points are measured against; the two
        # only differ in which frame they are expressed in, never in where the
        # geometry ends up.
        module_origins.append(world_origin)
        points = []
        matrix = obj.matrix_world
        matrix_rotation = matrix.to_3x3()
        for vertex in obj.data.vertices:
            world = matrix @ vertex.co
            vx, vy, vz = blender_to_rif_axis(world.x, world.y, world.z)
            points.append((meters_to_rif(vx), meters_to_rif(vy),
                           meters_to_rif(vz)))
        box = modules.box_of(points)
        # Only a module can be a module's neighbour. A pickup or a lever whose
        # box touches a room is no room to walk into, so it gets no box here
        # and with that no entry point in the room's list. The loader skips an
        # entry that names no module anyway (`Projload.cpp:2425-2427`).
        module_bounds.append(None if written_as_placed(obj) else box)

        # The same numbers in the frame the entry point algorithm wants: local
        # points plus a place, the way the file stores them. The place in the
        # file is the middle of the mesh (`origin_offset`), which can be far from
        # the object's own origin.
        bound = box
        place = tuple((bound[0][axis] + bound[1][axis]) // 2
                      for axis in range(3))
        local_points = []
        for world_point in points:
            local_points.extend((world_point[0] - place[0],
                                 world_point[1] - place[1],
                                 world_point[2] - place[2]))
        corners = []
        normal_y = []
        for polygon in obj.data.polygons:
            indices = list(polygon.vertices)[:4]
            corners.append(len(indices))
            corners.extend(indices)
            corners.extend([-1] * (4 - len(indices)))
            normal = polygon.normal
            if matrix_rotation is not None:
                normal = matrix_rotation @ normal
            _nx, ny, _nz = blender_to_rif_axis(normal.x, normal.y, normal.z)
            normal_y.append(ny)
        entry_modules.append(EntryModule(
            place=place,
            min_extent=tuple(bound[0][axis] - place[axis]
                             for axis in range(3)),
            max_extent=tuple(bound[1][axis] - place[axis]
                             for axis in range(3)),
            points=local_points,
            polygon_corners=corners,
            polygon_normal_y=normal_y))

    module_neighbours = modules.neighbours(module_bounds, module_origins)

    # Replace each guessed arrival with the one the algorithm finds, keeping the
    # guess wherever the pair cannot be resolved. A pair that does not touch or
    # whose point cannot be placed still needs an entry: a missing link strands
    # NPCs, which is worse than a point in the wrong place.
    resolved = 0
    refined = {}
    for index, pairs in module_neighbours.items():
        kept = []
        for peer, arrival in pairs:
            result = compute_entry_point(entry_modules[index],
                                         entry_modules[peer], floor_below=0.0)
            if (not result.failed_to_place and not result.warned_no_touch
                    and result.axis >= 0):
                kept.append((peer, result.point,
                             result.flags & FLAG_VERTICAL))
                resolved += 1
            else:
                kept.append((peer, arrival, 0))
        refined[index] = kept
    module_neighbours = refined

    # An AI cluster is several modules the engine treats as one node. Its members
    # need no entry points between them -- the loader drops such an entry
    # (`Projload.cpp:2431`) -- so the pairs inside a cluster leave the graph here,
    # where the entry points have just been resolved.
    master_of = master_map(objects)
    module_neighbours = without_internal_edges(module_neighbours, master_of)

    # The outliner hierarchy doubles as the visibility graph: a module sees its
    # parent and its children (see `modules.linked_modules`). `hierarchy` maps
    # object NAME to parent NAME because that is what the writer needs for
    # OBJHIERD; indices are what the module graph needs.
    # Only a module is found by its name here, and only a module has a parent,
    # so a module's list of drawn modules holds modules only: a placed object
    # is not found as a name in a list, as a parent, or as a child.
    name_to_index = {obj.name: i for i, obj in enumerate(objects)
                     if not written_as_placed(obj)}
    parents = []
    for obj in objects:
        parent_name = (hierarchy or {}).get(obj.name)
        parents.append(None if written_as_placed(obj)
                       else name_to_index.get(parent_name))

    shapes = []
    objs = []
    for i, obj in enumerate(objects):
        if obj.type != "MESH":
            raise ValueError(f"Object {obj.name!r} is not a mesh")
        file_id = i + 1
        slot_bitmaps = _resolve_bitmap_indices(obj.data, texture_paths)
        fragments = _fragments_for(obj, texture_paths)
        # Which loader path the object takes decides where its rotation lives,
        # so it has to be known before the shape is built. `Projload.cpp:2078`
        # sends an object down `deal_with_placed_object` or
        # `deal_with_module_object`, and a placed object's orientation comes
        # from `OBJHEAD1`, not from its vertices.
        as_placed = written_as_placed(obj)
        shape = _build_shape_chunk(
            obj.data, obj.name, file_id, slot_bitmaps,
            shape_flags=shape_flags,
            # A fragmenting object keeps its vertices where the artist put them:
            # its pieces are offset from the object's origin, and recentring
            # would shift the geometry while the offsets stayed put. A placed
            # object keeps them for a different reason: the engine turns it
            # about its own origin (`track.c:326-341` puts the object at
            # `pivot + orient * object_offset`), so recentring a fan moved its
            # blades' hub to the middle of the housing and the model swung round
            # the bounding box instead of spinning on its axle.
            recentre=fragments is None and not as_placed,
            # A placed object's vertices stay local and its rotation is written
            # to OBJHEAD1: the engine applies that orientation itself, and a fan
            # or a lift adds its track on top of it. Baking the rotation here as
            # well turned those objects twice -- a fan stood at double its
            # angle, which is what made the model face the wrong way.
            matrix=(_scale_matrix(obj) if as_placed
                    else _rotation_scale_matrix(obj)),
            # Only a module gets its floor turned round, and only one that is not
            # a door: a placed object is not a room and its lowest surface may
            # legitimately face anywhere, while a door leaf moves and is blended
            # into its frame -- turning its surfaces would leave the panel drawn
            # and collided with from the wrong side the moment it swings open.
            # The engine rejects a polygon whose normal points along the direction
            # of travel (`Dynamics.c:4449-4450`), so a floor wound downward is a
            # floor the player falls through. A room from a file is left as it
            # is: some have a lowest face that looks down on purpose, with
            # another in the same place looking up.
            flip_floors=(not as_placed
                         and obj.get(OBJECT_FLAGS_PROP) is None
                         and not getattr(obj, "rif_module_door", False)),
            slot_sizes=_slot_sizes_for(slot_bitmaps, texture_paths,
                                       texture_sizes),
            texture_animations=_texture_animations_for(obj),
        )
        if fragments is not None:
            shape.children.append(fragments)
        leaf = door_leaves.get(obj.name)
        if leaf is not None:
            _attach_door_morph(
                shape, obj, leaf, texture_paths,
                _slot_sizes_for(_resolve_bitmap_indices(leaf.data, texture_paths),
                                texture_paths, texture_sizes))
        shapes.append(shape)

        # `module_origins[i]` is the true world position, which the module box
        # and the AI entry points are measured against. The location written to
        # the file also absorbs the shape's recentring offset, so that
        # `location + local vertices` still lands on exactly the same world
        # point. This is the retail convention: local vertices, position in
        # `object_data.location`.
        shift = shape.origin_offset
        loc_rif = tuple(module_origins[i][a] + shift[a] for a in range(3))

        # A module's vertices already carry its rotation (`_rotation_scale_matrix`
        # above), and writing it here as well turned every rotated module twice,
        # which a lamp -- the shape most often rotated -- showed as a fitting at
        # the wrong angle. A placed object is the opposite case: its vertices are
        # local, so its rotation belongs here.
        orient_rif = (_convert_orientation(obj.matrix_world.to_quaternion())
                      if as_placed else (0.0, 0.0, 0.0, 1.0))

        module_data = None
        # A platform lift and a fan are placed objects, not part of the level's
        # shell. It is not a matter of taste: `Projload.cpp:2078` sends an
        # object down `deal_with_placed_object` or `deal_with_module_object`
        # based on this flag, and BOTH `case StratFan` and `case StratPlatLift`
        # live in the former (`Objsetup.cpp:2273`, `:2307`). Exported as a
        # module, the strategy would be written and never dispatched.
        # The object type is the one switch that decides the path, and it is what
        # the panel shows. The switch checks stay as a fallback for scenes built
        # before the enum existed -- without them an old scene would silently
        # export as a module again.
        if include_module_data and not as_placed:
            # VMDARRAY is a VISIBILITY SCRIPT, not a graph (MODULE.C:190): the
            # engine walks it and marks every module it reaches as visible.
            # It comes from the outliner hierarchy — parent and children — and
            # not from the geometry, because a box test cannot tell a doorway
            # from a wall and treats a hollow room as a solid block.
            #
            # ADJMDLEP is the separate AI graph, built from which module boxes
            # actually meet. Without it NPCs have no path anywhere.
            module_data = {
                "vmdarray": _visibility_entries(
                    obj, visibility, name_to_index, i, parents, door_peers),
                "adjmdlep": modules.build_adjmdlep(
                    module_neighbours.get(i, [])),
                "modacous": (-1, -1.0, 0),
                # AIMODMAS on a head, AIMODSLA on a member, nothing for a module
                # that is its own AI node.
                "ai_cluster": cluster_kind(master_of, i),
                "waypoints": (waypoints or {}).get(i),
                # MODFLAGS, read off the object. Zero means no chunk: 12335 of
                # retail's 12813 modules carry none.
                # A door is a module with a strategy, not a kind of its
                # own: `Objsetup.cpp` reads the strategy from OBJPRJDT and
                # moves the shape the module already has.
                "door": (None if not getattr(obj, "rif_module_door", False)
                         else _build_door_strategy(obj)),
                # A track is the other module strategy that moves geometry.
                # Both at once would leave the engine with two behaviours on
                # one module, which no retail level does.
                "track": (None if not getattr(obj, "rif_track_enabled", False)
                          else _build_track_strategy_chunk(obj)),
                "module_flags": module_flags(
                    airduct=bool(getattr(obj, "rif_module_airduct", False)),
                    stairs=bool(getattr(obj, "rif_module_stairs", False)),
                    sky=bool(getattr(obj, "rif_module_sky", False)),
                    fog=bool(getattr(obj, "rif_module_fog", False)),
                ),
            }

        num_vertices = len(obj.data.vertices)
        prelight = None
        if include_prelight and num_vertices > 0:
            baked = (object_intensities[i]
                     if object_intensities and i < len(object_intensities)
                     else None)
            if baked is not None:
                prelight = list(baked)
            else:
                prelight = [prelight_colour] * num_vertices

        objs.append(_build_object_chunk(
            name=obj.name,
            location_rif=loc_rif,
            orientation_rif=orient_rif,
            index_num=i,
            shape_id_no=file_id,
            num_vertices=num_vertices,
            module_data=module_data,
            prelight_intensities=prelight,
            # Placed even without a strategy: a fragmenting object has none.
            placed=as_placed,
            own_flags=obj.get(OBJECT_FLAGS_PROP),
            # A lamp, a lift, a fan and a track have no module data, so their
            # strategy comes straight from the object. Written as an if-chain
            # rather than an `or` chain of conditionals: `A or B if C else D`
            # parses as `(A or B) if C else D`, which silently skipped the lamp.
            # The door strategy comes first: it is what makes a module a door, and
            # an always-present generic strategy used to shadow it, so every door
            # reached the loader as a plain placed object.
            strategy=(module_data or {}).get("door")
                     or _placed_object_strategy(obj, placed=as_placed),
            track=_track_for(obj),
            light=_placed_light_for(obj),
            sounds=_track_sounds_for(obj),
            alt_locations=_alt_locations_for(obj) if as_placed else None,
        ))

    # ---- placed objects -------------------------------------------------
    # A pickup is not a module: it carries PLACED_OBJECT_FLAGS and an
    # OBJPRJDT > AVPSTRAT child, and no MODULEDT at all. Its shape is built
    # exactly like a module's so the item can be seen in the world.
    for entry in (placed_objects or []):
        file_id = len(shapes) + 1
        bitmap_slots = _resolve_bitmap_indices(entry["mesh"], texture_paths)
        # A placed object can break into pieces too: a pickup imported from
        # shape_rifs carries the model's own fragment children, and without this
        # the shape went out whole and the engine had nothing to shatter
        # (`PVISIBLE.C:1734`). The entry names the Blender object for exactly
        # this reason -- the mesh alone cannot say what its children are.
        fragments = _fragments_for(entry["object"], texture_paths) if entry.get("object") else None
        # Local vertices with the position in location is the retail
        # convention, so no recentring is wanted here: a pickup is small and
        # sits where the artist put it.
        shape = _build_shape_chunk(
            entry["mesh"], entry["name"], file_id, bitmap_slots,
            # The pickup keeps its rotation in OBJHEAD1, so only the scale is
            # baked here -- without it a scaled pickup is drawn and collided at
            # its mesh's own size, not the size it has in the level.
            matrix=(_scale_matrix(entry["object"])
                    if entry.get("object") is not None else None),
            slot_sizes=_slot_sizes_for(bitmap_slots, texture_paths,
                                       texture_sizes),
            texture_animations=(_texture_animations_for(entry["object"])
                                if entry.get("object") is not None else None),
        )
        if fragments is not None:
            shape.children.append(fragments)
        shapes.append(shape)

        objs.append(_build_object_chunk(
            name=entry["name"],
            location_rif=entry["location"],
            orientation_rif=entry["orientation"],
            index_num=len(objs) + 1,
            shape_id_no=file_id,
            strategy=entry["strategy"],
            num_vertices=len(entry["mesh"].vertices),
            # Baked light, the same as a module gets: SHPVTINT is what the
            # engine reads, and without it the item is drawn unlit.
            prelight_intensities=entry.get("prelight"),
            # A pickup is a plain inanimate object, which is exactly the
            # behaviour that reads ALTLOCAT (`Objsetup.cpp:2183`).
            alt_locations=_alt_locations_for(entry.get("object")),
            own_flags=(entry["object"].get(OBJECT_FLAGS_PROP)
                       if entry.get("object") is not None else None),
        ))

    # ---- environment skeleton (REBENVDT) ----
    env_children = [
        EnvironmentHeaderChunk(),
        RIFNameChunk(level_name),
        _build_bmpnames(texture_paths, texture_sizes),
        BMPNamesExtraDataChunk(),
        BMPNamesVersionChunk(1),
    ]
    speclobj_children = []
    if player_start is not None:
        speclobj_children.append(
            _build_avpstart(player_start, player_orientation)
        )
    speclobj_children.extend(_build_generators(spawns))
    speclobj_children.extend(_build_generator_extras(spawns))
    for entry in (sounds or []):
        speclobj_children.append(SoundObjectChunk(
            position=entry["position"],
            wav_name=entry.get("wav_name", ""),
            snd_name=entry.get("snd_name", ""),
            inner_range=entry.get("inner_range", 5000),
            outer_range=entry.get("outer_range", 20000),
            max_volume=entry.get("max_volume", 127),
            pitch=entry.get("pitch", 0),
            flags=entry.get("flags", 0),
            probability=entry.get("probability", 0),
        ))
    # One AVPPATH2 per route, as siblings of the generators inside SPECLOBJ.
    for entry in (paths or []):
        speclobj_children.append(PathChunk(
            entry["name"],
            entry["path_id"],
            [PathPoint(index, location, entry.get("point_flags", 0))
             for index, location in entry["points"]],
            entry.get("flags", 0x2),
        ))

    # One VIOBJECT per kill volume, as siblings of the generators inside
    # SPECLOBJ -- `Objsetup.cpp:3635` looks for them there.
    for volume in (death_volumes or []):
        speclobj_children.append(
            volume.chunk() if hasattr(volume, "chunk") else volume)

    # The level's ending, written the same way: a VIOBJECT in SPECLOBJ.
    if mission_objective is not None:
        speclobj_children.append(mission_objective.chunk())

    # Emitters, which a switch turns on and off.
    for emitter in (particles or []):
        speclobj_children.append(
            emitter.chunk() if hasattr(emitter, "chunk") else emitter)

    # Messages, which a switch shows with code 2.
    for message in (messages or []):
        speclobj_children.append(message)

    # The countdown, which a switch arms like a volume.
    for target in (self_destructs or []):
        speclobj_children.append(
            target.chunk() if hasattr(target, "chunk") else target)

    # And the triggers, which are what finish an objective or arm a volume.
    for switch in (multi_switches or []):
        speclobj_children.append(
            switch.chunk() if hasattr(switch, "chunk") else switch)

    for switch in (area_switches or []):
        speclobj_children.append(
            switch.chunk() if hasattr(switch, "chunk") else switch)

    # The gates that wait for several switches before firing (LinkSwitch, 61).
    for switch in (link_switches or []):
        speclobj_children.append(
            switch.chunk() if hasattr(switch, "chunk") else switch)

    env_children.append(SpecialObjectsChunk(speclobj_children))

    # AVPENVIR: the sky and the level's AVP weapon settings. Written from the
    # World, and always present -- retail has one in every level that has an
    # environment chunk at all.

    if sound_directory:
        env_children.append(SoundDirectoryChunk(sound_directory))
    data_chunk = _build_global_generator(global_generator, spawns)
    if data_chunk is not None:
        env_children.append(data_chunk)
    env_children.append(
        _build_lightset(light_set_name, lights, ambient, include_litscale,
                        runtime_flags=emit_runtime_lights)
    )
    if include_avpenvir:
        settings = envir or {}
        env_children.append(AVPEnvironmentSettingsChunk(
            sky_r=settings.get("sky_colour", sky_colour)[0],
            sky_g=settings.get("sky_colour", sky_colour)[1],
            sky_b=settings.get("sky_colour", sky_colour)[2],
            bits=settings.get("bits", 0),
            predator_num_spears=settings.get("predator_num_spears", 30),
        ))
    if global_scale is not None:
        # A level-wide multiplier applied to every position on load
        # (`Projload.cpp:336`). Omitted rather than written as 1.0: 58 of the 63
        # retail levels have no ENVSDSCL at all, and multiplying by one is what
        # its absence already means.
        env_children.append(EnvironmentScaleChunk(global_scale))

    env = EnvironmentDataChunk(env_children)

    children = [RIFVersionChunk(0)] + shapes + objs
    # NOTE: the OBJCHIER / OBJHIERD / OBHIERNM chunks are deliberately NOT
    # written. They appear in ZERO of the 63 retail levels, and emitting them
    # crashes the game on level load as soon as anything is parented. The
    # outliner hierarchy is still read for the module visibility graph; it just
    # does not belong in the file.
    children.append(env)

    return GodFatherChunk(children).serialize()


# ------------------------------------------------------------------ helpers

def _convert_orientation(quat):
    """Rotate a Blender quaternion into RIF space; returns (x, y, z, w)."""
    from mathutils import Matrix
    M = Matrix((
        (1.0, 0.0, 0.0),
        (0.0, 0.0, -1.0),
        (0.0, 1.0, 0.0),
    ))
    m_rif = M @ quat.to_matrix() @ M.inverted()
    q_rif = m_rif.to_quaternion()
    return (q_rif.x, q_rif.y, q_rif.z, q_rif.w)


def _convert_orientation_matrix(quat):
    """Convert a Blender quaternion to a RIF 3x3 fixed-point matrix (16.16).

    Written as the game reads it: each row is where one axis of the object
    points, and the third is forward (`bh_agun.cpp:100-102`). Blender has those
    in the columns, so without the swap every turn comes out the other way.
    """
    from mathutils import Matrix
    M = Matrix((
        (1.0, 0.0, 0.0),
        (0.0, 0.0, -1.0),
        (0.0, 1.0, 0.0),
    ))
    m_rif = M @ quat.to_matrix() @ M.inverted()
    return tuple(
        int(round(m_rif[col][row] * MATRIX_ONE))
        for row in range(3) for col in range(3)
    )


def _build_hierarchy_chunk(hierarchy):
    """Build a recursive OBJCHIER tree from {child_name: parent_name}."""
    children_of = {}
    all_children = set()
    all_parents = set()
    for child, parent in hierarchy.items():
        children_of.setdefault(parent, []).append(child)
        all_children.add(child)
        all_parents.add(parent)

    roots = sorted(all_parents - all_children)
    if not roots:
        roots = [sorted(all_parents)[0]] if all_parents else []

    wrapper_children = []
    for root in roots:
        wrapper_children.append(_build_hierarchy_node(root, children_of))
    wrapper_children.append(ObjectHierarchyNameChunk(roots[0] if roots else ""))
    return ObjectHierarchyChunk(wrapper_children)


def _build_hierarchy_node(name, children_of):
    """Recursively build one OBJCHIER node: OBJHIERD + child OBJCHIER nodes."""
    node_children = [ObjectHierarchyDataChunk(name)]
    for child in sorted(children_of.get(name, [])):
        node_children.append(_build_hierarchy_node(child, children_of))
    return ObjectHierarchyChunk(node_children)


def _attach_door_morph(shape, module, leaf, texture_paths, slot_sizes=None):
    """Append SHPMORPH for a door leaf to its module's REBSHAPE.

    The leaf's geometry has to end up in the same frame as the module's, or the
    engine draws the sub-shape at the module's origin instead of where the door
    is. The module's shape is recentred, so its local vertices are the world
    position minus `shape.origin_offset`; the leaf gets the same treatment plus
    the distance between the two objects.

    Only the translation is taken from the leaf's transform. A leaf that is also
    rotated would need its normals turned as well, and the panel says so.

    `SUBSHAPE` carries the same geometry chunks as `REBSHAPE`: a sub-shape is a
    shape. Only the header differs, and it holds the counts, the radius and the
    bounds that the shape header also has.
    """
    from .chunks.morph import build_morph_chunk

    slots = _resolve_bitmap_indices(leaf.data, texture_paths)
    verts, vert_normals, polys, poly_normals, uv_lists, _anim = \
        _extract_geometry(leaf.data, slots, _rotation_scale_matrix(leaf), None,
                          slot_sizes, split_animated=False)
    if not verts or not polys:
        raise ValueError(f"door leaf {leaf.name!r} has no geometry")

    # The engine blends the two shapes VERTEX BY VERTEX: across all 35 morphed
    # modules in retail, module_verts == sub_verts in every one. A leaf with a
    # different count would be blended against unrelated vertices and collapse
    # into a shape nobody authored, which reads in game as a door that is simply
    # too small. Skipping the morph leaves a door that does not move -- the same
    # outcome as a door with no leaf at all -- which beats refusing to write the
    # whole level. The operator reports it, where the message can reach the user.
    module_verts = shape.children[0].num_verts
    if len(verts) != module_verts:
        return

    # Where the leaf sits relative to its module, in RIF millimetres.
    delta = leaf.matrix_world.translation - module.matrix_world.translation
    dx, dy, dz = blender_to_rif_axis(delta.x, delta.y, delta.z)
    shift = (meters_to_rif(dx) - shape.origin_offset[0],
             meters_to_rif(dy) - shape.origin_offset[1],
             meters_to_rif(dz) - shape.origin_offset[2])
    verts = [(x + shift[0], y + shift[1], z + shift[2]) for x, y, z in verts]
    bounds = _compute_bounds(verts)
    centre = _compute_centre(bounds)
    radius = _compute_radius(verts, centre)
    # Already in pixels: converted per polygon in `_extract_geometry`,
    # where the material slot that owns the size is known.
    uv_pixels = uv_lists

    geometry = [
        ShapeCentreChunk(centre, radius),
        ShapeVertexChunk(verts),
        ShapeVertexNormalChunk(vert_normals),
        ShapePolygonNormalChunk(poly_normals),
        ShapePolygonChunk(polys),
        ShapeUVCoordChunk(uv_pixels),
    ]
    shape.children.append(build_morph_chunk(
        geometry,
        num_verts=len(verts),
        num_polys=len(polys),
        radius=radius,
        max_xyz=bounds["max"],
        min_xyz=bounds["min"],
    ))


def _rotation_scale_matrix(obj):
    """Return the object's rotation and scale, with translation removed.

    The shape needs the transform so a scaled or rotated object draws what the
    module bounds describe. The translation is left out on purpose: the
    object's `location` already carries it, and applying it twice would
    place the geometry at twice the distance from the origin.
    """
    matrix = obj.matrix_world.copy()
    matrix.translation = (0.0, 0.0, 0.0)
    return matrix


def _scale_matrix(obj):
    """Return the object's scale alone, with rotation and translation removed.

    A placed object keeps its rotation in `OBJHEAD1`, because the engine applies
    that itself, but its SCALE has nowhere else to go: leaving it out exported a
    window at the size of its un-scaled mesh, so the glass was narrower than the
    hole it filled, and a scaled pickup collided as a shape the size of the model
    it was authored from rather than the size on screen.
    """
    from mathutils import Matrix

    scale = obj.matrix_world.to_scale()
    return Matrix.Diagonal(scale).to_4x4()


def _slot_sizes_for(slot_bitmaps, texture_paths, texture_sizes):
    """Return each material slot's (width, height), from the bitmap it names.

    `slot_bitmaps[slot]` is a texture number, the position in `texture_paths`
    plus FIRST_BITMAP_INDEX; `texture_paths` is the same list `BMPNAMES` is built
    from, so the size is looked up rather than passed in parallel -- two lists
    that must agree are two lists that can drift.
    """
    if not texture_sizes:
        return None
    sizes = []
    for number in slot_bitmaps or ():
        index = number - FIRST_BITMAP_INDEX
        name = (texture_paths[index]
                if 0 <= index < len(texture_paths) else "")
        sizes.append(texture_sizes.get(str(name), (DEFAULT_UV_PIXELS,
                                                    DEFAULT_UV_PIXELS)))
    return sizes


def _build_shape_chunk(mesh, object_name, file_id_num, slot_bitmaps,
                       shape_flags=None, recentre=False, matrix=None,
                       slot_flags=None, slot_sizes=None, flip_floors=False,
                       texture_animations=None):
    """Return a fully assembled REBSHAPE chunk for one mesh.

    shape_flags : SHPHEAD1.flags value; defaults to SHAPE_FLAGS_DEFAULT.
        Pass SHAPE_FLAG_PRELIT when the shape should read SHPVTINT.

    recentre : shift the vertices so the shape sits around the origin, and
        publish the shift as chunk.origin_offset. The caller adds that offset
        to the object's location, which leaves every vertex exactly where it
        was while putting the shape into the frame the engine expects: retail
        stores LOCAL vertices and carries the module's position in
        object_data.location, never world-space vertices with a zero
        location. With world-space vertices, m_world reads as (0, 0, 0) for
        every module, so the engine believes each one sits at the origin while
        its geometry is metres away — which is what makes a module fail to
        draw.
    """
    if shape_flags is None:
        shape_flags = SHAPE_FLAGS_DEFAULT

    verts_int, vert_normals, polys, poly_normals, uv_lists, animated = \
        _extract_geometry(mesh, slot_bitmaps, matrix,
                          slot_flags if slot_flags is not None
                          else _slot_flags(mesh), slot_sizes,
                          flip_floors=flip_floors,
                          texture_animations=texture_animations)
    offset = (0, 0, 0)
    if recentre:
        offset = _compute_centre(_compute_bounds(verts_int))
        verts_int = [(v[0] - offset[0], v[1] - offset[1], v[2] - offset[2])
                     for v in verts_int]
    bounds = _compute_bounds(verts_int)
    centre = _compute_centre(bounds)
    radius = _compute_radius(verts_int, centre)
    # Already in pixels: converted per polygon in `_extract_geometry`,
    # where the material slot that owns the size is known.
    uv_pixels = uv_lists

    chunk = ShapeChunk([
        ShapeHeaderChunk(
            flags=shape_flags,
            lock_user=DEFAULT_LOCK_USER,
            file_id_num=file_id_num,
            num_verts=len(verts_int),
            num_polys=len(polys),
            radius=radius,
            max_xyz=bounds["max"],
            min_xyz=bounds["min"],
            version_no=SHAPE_VERSION_NO,
            num_as_obj=1,
            object_names=object_name,
        ),
        ShapeCentreChunk(centre, radius),
        ShapeVertexChunk(verts_int),
        ShapeVertexNormalChunk(vert_normals),
        ShapePolygonNormalChunk(poly_normals),
        ShapePolygonChunk(polys),
        ShapeUVCoordChunk(uv_pixels),
    ])
    if animated:
        chunk.children.append(_build_texture_animation(animated))
    chunk.origin_offset = offset
    return chunk


def _build_texture_animation(animated):
    """Return the TEXTANIM chunk for one shape's animated triangles.

    Every frame is stored as absolute UVs taken from its own UV layer. Frame zero
    is the Base UV layer; the other layers are full copies the author edits in
    the UV Editor. The original UV data therefore never has to be moved for an
    animation frame.
    """
    polygons = []
    for item in animated:
        frames = item["frames"]
        uvs = []
        for frame in frames:
            for index in range(6):
                uvs.append(int(round(frame[index])))
        polygons.append({
            "poly": item["poly"],
            "num_verts": 3,
            "sequences": [{
                "speed": item["speed"],
                "flags": item["flags"],
                "textures": [item["bitmap"]] * len(frames),
                "uvs": uvs,
            }],
        })
    return TextureAnimationChunk(polygons)


def _placed_light_strategy(obj):
    """Return the NewSimpleObject strategy a lamp needs, or None."""
    if not getattr(obj, "rif_placed_light", False):
        return None

    from .chunks.strategy import AVPStrategyChunk, INDESTRUCTIBLE_INTEGRITY

    # `integrity` is the only number a lamp keeps, one byte in the loader. Zero reads as
    # "die immediately" (`PVISIBLE.C:1149`), and anything above 20 as indestructible
    # (`PVISIBLE.C:1144`), so the two states are all the panel offers.
    indestructible = bool(getattr(obj, "rif_light_indestructible", False))
    return AVPStrategyChunk(
        type_id=0,
        integrity=(INDESTRUCTIBLE_INTEGRITY if indestructible else 0),
        mass=int(getattr(obj, "rif_light_mass", 50)),
    )


def _pickup_strategy(obj):
    """Return a SimpleObject strategy carrying what this object is.

    Only when the object is a pickup: an object with no type is scenery, and
    MaintainPlayersInventory ignores anything whose 	ypeId is not one of the
    pickup kinds (Inventry.c:77).
    """
    if not getattr(obj, "rif_pickup", False):
        return None
    from .chunks.strategy import AVPStrategyChunk
    return AVPStrategyChunk(
        type_id=int(getattr(obj, "rif_pickup_kind", "2")),
        sub_type=int(getattr(obj, "rif_pickup_subtype", "0")),
    )


#: Level name of the build in progress, so a target id can be computed deep inside the
#: object writers. `build_rif_level` sets it before anything is written; the exporter is
#: single-threaded, so one module-level slot is enough.
_LEVEL_NAME = ""


def _target_object_id(target):
    """Return the id the target will carry in the level being built.

    A `VIOBJECT` -- a message, a kill volume, a switch -- is identified by the virtual
    hash, everything else by the level name glued to the object name.
    """
    from .chunks.trigger import target_id

    return target_id(_LEVEL_NAME, target.name, target.get("rif_placeable"))


def _trigger_strategy(obj, placed=True):
    """Return the SimpleObject strategy for a placed object, always.

    A placed object with no strategy is not passive: `add_default_object`
    (`Objsetup.cpp:843-847`) gives it type `IOT_Furniture`, mass 5 and integrity 2, so it
    is dynamic and breaks in two hits -- which is what made plain decorations slide and
    shatter when shot at. Retail writes a strategy for 8 833 of its 9 112 placed objects.

    Type 0 (`IOT_Static`) selects `DYNAMICS_TEMPLATE_STATIC`, so the object cannot be
    pushed, and an integrity above 20 sets `Indestructable` (`PVISIBLE.C:1132-1156`).
    """
    on_destroy = bool(getattr(obj, "rif_trigger_on_destroy", False))
    on_pickup = bool(getattr(obj, "rif_trigger_on_pickup", False))
    destructible = bool(getattr(obj, "rif_destructible", False))
    explosion = int(getattr(obj, "rif_trigger_explosion", "0"))
    # A video screen needs a strategy even with nothing to trigger: its type is
    # what makes the engine give it the behaviour that lights the room.
    video_screen = bool(getattr(obj, "rif_video_screen", False))
    # A notification of destruction, or an explosion, only means something if the
    # object can actually be destroyed, so those count as breakable too.
    breakable = destructible or on_destroy or explosion != 0
    # A fan, a lift and a bare track carry a strategy of their own, and this
    # generic one used to shadow them: the object went out as a SimpleObject and
    # the engine never started its track, so a fan stood still and its wind did
    # not exist. Only a track that also breaks keeps the generic strategy, which
    # is the one combination the track strategies cannot express yet.
    if getattr(obj, "rif_module_fan", False):
        return None
    if getattr(obj, "rif_module_plat_lift", False):
        return None
    if getattr(obj, "rif_track_enabled", False) and breakable \
            and not on_pickup and not video_screen:
        # A moving object that also breaks is `TrackDestruct`, which is the only
        # strategy carrying both a track and an integrity. A video screen keeps
        # the simple path: `add_newsimpleobject` recognises it by its type and
        # its playback comes from there (`Objsetup.cpp:2092-2096`).
        return _build_track_destruct_chunk(obj)
    if getattr(obj, "rif_track_enabled", False) and not breakable \
            and not on_pickup and not video_screen:
        # A track with nothing to destroy is a plain track. A leftover target
        # must not turn it back into a SimpleObject, because that strategy cannot
        # move: the object would carry an OBJTRAK2 that nothing ever starts.
        return None
    # A module that is not a video screen has nothing this strategy can do: its
    # geometry is architecture, and the module path reads a strategy only for doors,
    # tracks and screens.
    if not placed and not video_screen and not breakable and not on_pickup:
        return None

    # A target is only needed to send a message to something else. The
    # explosion is about this object being destroyed, and the engine reads it
    # from the strategy's own flags -- so a Destructible object with no target
    # still needs a strategy, or it cannot blow up at all.
    target = getattr(obj, "rif_trigger_target", None)

    from .chunks.strategy import (AVPStrategyChunk, DEFAULT_MASS,
                                  IOT_VIDEO_SCREEN,
                                  INDESTRUCTIBLE_INTEGRITY,
                                  MAX_BREAKABLE_INTEGRITY, compose_integrity,
                                  trigger_flags)
    from .chunks.trigger import virtual_object_id

    # An integrity of 0 is not "immune": `PVISIBLE.C:1149` reads anything below 1 as
    # "die immediately". Immunity is written as 21, which the engine reads as
    # `Indestructable`; a breakable object takes its own hit count, with One as the
    # weakest thing that still breaks.
    # The slider keeps this inside 0..20, and the clamp still covers a .blend saved
    # before it existed: anything above 20 would make the object indestructible.
    hits = min(MAX_BREAKABLE_INTEGRITY,
               max(0, int(getattr(obj, "rif_integrity", 1))))
    integrity = (compose_integrity(hits) if breakable
                 else compose_integrity(INDESTRUCTIBLE_INTEGRITY))
    # An indestructible decoration carries no mass, so nothing can push it; a
    # breakable one uses the artist's number, which defaults to retail's 50 g and can
    # be 0 for something that shatters where it stands.
    mass = int(getattr(obj, "rif_object_mass", DEFAULT_MASS)) if breakable else 0
    return AVPStrategyChunk(
        type_id=IOT_VIDEO_SCREEN if video_screen else 0,
        mass=mass,
        integrity=integrity,
        flags=trigger_flags(
            on_destroy if target is not None else False,
            on_pickup if target is not None else False,
            explosion),
        target_request=(1 if (target is not None
                              and getattr(obj, "rif_trigger_state", False))
                        else 0),
        # The chunk stores the id as one 64-bit word, so the bytes the
        # trigger writer produces are packed little-endian. Zero means "nobody".
        target_id=(int.from_bytes(_target_object_id(target), "little")
                   if target is not None else 0),
    )


def _build_track_destruct_chunk(obj):
    """Return the AVPSTRAT for a track object that can also be destroyed.

    The object follows its track and can be shot until it breaks, then it sends
    its target (`Objsetup.cpp:921-936`). Retail's own examples are a rolling
    barrel, a locker door, a flywheel and a dropship, all of which both move and
    break -- the one combination a `SimpleObject` strategy cannot express.
    """
    from .chunks.strategy import MAX_BREAKABLE_INTEGRITY
    from .chunks.track_destruct import TrackDestructChunk

    target = getattr(obj, "rif_trigger_target", None)
    # Bare hit count, not `compose_integrity`: a SimpleStrategy carries the
    # spares marker in the top bit and retail's track records do not.
    hits = min(MAX_BREAKABLE_INTEGRITY,
               max(0, int(getattr(obj, "rif_integrity", 1))))
    return TrackDestructChunk(
        integrity=hits,
        target_request=(1 if (target is not None
                              and getattr(obj, "rif_trigger_state", False))
                        else 0),
        target_id=(int.from_bytes(_target_object_id(target), "little")
                   if target is not None else 0),
    )


def _bin_switch_strategy(obj):
    """Return the BinSwitch strategy for a lever, or None."""
    if not getattr(obj, "rif_placed_switch", False):
        return None

    from .chunks.bin_switch import (
        BIN_SWITCH_FLAG_OFF_MESSAGE_NONE, BIN_SWITCH_FLAG_OFF_MESSAGE_SAME,
        BIN_SWITCH_FLAG_STARTS_ON, BinSwitchStrategyChunk, encode_request,
        seconds_to_fixed,
    )

    flags = 0
    if getattr(obj, "rif_switch_starts_on", False):
        flags |= BIN_SWITCH_FLAG_STARTS_ON
    if getattr(obj, "rif_switch_off_same", False):
        flags |= BIN_SWITCH_FLAG_OFF_MESSAGE_SAME
    if getattr(obj, "rif_switch_off_none", False):
        flags |= BIN_SWITCH_FLAG_OFF_MESSAGE_NONE

    target = getattr(obj, "rif_switch_target", None)
    target_id = b"\x00" * 8
    if target is not None:
        # The id the target itself carries, which is the level name glued to its
        # own name (`OBCHUNK.CPP:394-425`), not the virtual-object one.
        target_id = _target_object_id(target)

    return BinSwitchStrategyChunk(
        flags=flags,
        # The lever's list no longer offers 5; a .blend saved before the split
        # can still hold it, and the engine would remap it to 4 anyway
        # (`BH_BINSW.C:210-215`). Writing 4 keeps the file honest.
        mode=(4 if int(getattr(obj, "rif_switch_mode", "1")) == 5
              else int(getattr(obj, "rif_switch_mode", "1"))),
        # The panel holds seconds; the chunk holds 65536ths of one.
        time=seconds_to_fixed(getattr(obj, "rif_switch_time", 0.0)),
        security=getattr(obj, "rif_switch_security", 0),
        target_id=target_id,
        request=encode_request(
            getattr(obj, "rif_switch_press_state", False),
            getattr(obj, "rif_switch_extra", 0)),
    )


def _placed_object_strategy(obj, placed=True):
    """Return the strategy for a placed object, or None.

    One object carries at most one: a lamp, a lift, a fan and a track are
    different things, and the panel's type keeps them from overlapping.

    `placed` is False for a module. A module carries a strategy only when it is a door,
    a track or a video screen -- the rest of this chain would put a SimpleStrategy on
    architecture, which the loader's module path does not expect.
    """
    strategy = _placed_light_strategy(obj)
    if strategy is not None:
        return strategy
    strategy = _bin_switch_strategy(obj)
    if strategy is not None:
        return strategy
    strategy = _trigger_strategy(obj, placed=placed)
    if strategy is not None:
        return strategy
    strategy = _pickup_strategy(obj)
    if strategy is not None:
        return strategy
    if getattr(obj, "rif_module_plat_lift", False):
        return _build_plat_lift_strategy_chunk(obj)
    if getattr(obj, "rif_module_fan", False):
        return _build_fan_strategy_chunk(obj)
    # A track with nothing else attached is a track object: it moves and does
    # no more. A fan, a lift or a lever have already returned above and read
    # the same track from their own tools data.
    if getattr(obj, "rif_track_enabled", False):
        return _build_track_strategy_chunk(obj)
    return None


def _track_sounds_for(obj):
    """Return the TRAKSOUN chunks a moving object carries.

    The engine keeps three slots and picks them by `index`
    (`Objsetup.cpp:174-185`): 0 is the sound that loops while the track moves,
    1 plays when it starts and 2 when it reaches the last section. Only the
    looping one is flagged as a loop -- retail never loops a start or an end.
    """
    from .chunks.indexed_sound import TrackSoundChunk

    # The sentinel the panel uses for "nothing chosen"; spelled out here because
    # `builder` is loaded by path in the tests, where the add-on package is not
    # importable (`rif.sounds` does not exist).
    none_choice = "__none__"

    if not getattr(obj, "rif_track_enabled", False):
        return []
    # Index, property, loops. The order is the file's: start, loop, end are
    # written in slot order rather than by index, which is what retail does.
    slots = ((1, "rif_track_sound_start", False),
             (0, "rif_track_sound_loop", True),
             (2, "rif_track_sound_end", False))
    volume = max(0, min(127, int(getattr(obj, "rif_track_sound_volume", 127))))
    pitch = int(getattr(obj, "rif_track_sound_pitch", 0))
    outer = int(round(float(getattr(obj, "rif_track_sound_outer", 10.0)) * 1000.0))
    # Inner is a 0..1 fraction of Outer, like the Sound object's Inner.
    fraction = min(max(float(getattr(obj, "rif_track_sound_inner", 0.5)), 0.0), 1.0)
    inner = int(round(fraction * outer))
    chunks = []
    for index, prop, loops in slots:
        name = getattr(obj, prop, "") or ""
        if not name or name == none_choice:
            continue
        chunks.append(TrackSoundChunk(
            name, index=index, inner_range=inner, outer_range=outer,
            max_volume=volume, pitch=pitch, loop=loops))
    return chunks


def _alt_locations_for(obj):
    """Return the ALTLOCAT chunk for an object, or None.

    The places are the Alternate Location children of the object, numbered from
    zero in the order they are written: the engine indexes the list with
    `dieroll % num_locations` (`Objsetup.cpp:377`), so the number in the file is
    a position, never a value any object stores.

    Fewer than two entries returns None. That is not a shortcut: the engine
    returns the moment it sees a shorter list (`:358`), so writing one would add
    bytes that can never do anything, and the validator reports it instead.
    """
    if obj is None:
        return None
    # Imported here rather than at the top: `placeables` is the UI module and
    # pulls in `bpy`, while this builder is also loaded on its own by the tests.
    # The relative form fails there, because `rif` is then a top-level package.
    try:
        from ..placeables import alt_location_markers
    except ImportError:  # pragma: no cover - the test harness's layout
        from placeables import alt_location_markers

    markers = alt_location_markers(obj)
    if len(markers) < 2:
        return None
    locations = []
    for marker in markers:
        where = marker.matrix_world.translation
        bx, by, bz = blender_to_rif_axis(where.x, where.y, where.z)
        _, rotation, _scale = marker.matrix_world.decompose()
        locations.append((
            (meters_to_rif(bx), meters_to_rif(by), meters_to_rif(bz)),
            # The file holds the conjugate of the rotation, as OBJHEAD1 and
            # OBJTRAK2 do: the loader negates x, y and z (`Objsetup.cpp:573`).
            # Adding zero turns the -0.0 a conjugate produces into 0.0, so the
            # bytes match what an identity rotation is expected to look like.
            tuple(value + 0.0 for value in
                  conjugate(_convert_orientation(rotation))),
        ))
    return AlternateLocationsChunk(
        group=int(getattr(obj, "rif_alt_group", 0)),
        locations=locations,
    )


def _placed_light_for(obj):
    """Return the PLOBJLIT chunk for an object, or None.

    The light comes out of the object's origin (`Objsetup.cpp:1734`), so no
    position is stored here -- the lamp is the object, and moving the object
    moves the light.
    """
    if not getattr(obj, "rif_placed_light", False):
        return None

    from .chunks.light import (PLACED_LIGHT_FLAG_ON,
                               PLACED_LIGHT_FLAG_SWAP_COLOUR,
                               PlacedLightChunk, pack_colour)

    up = getattr(obj, "rif_light_colour", (1.0, 1.0, 1.0))
    down = getattr(obj, "rif_light_off_colour", (0.0, 0.0, 0.0))
    flags = 0
    if getattr(obj, "rif_light_on_at_start", True):
        flags |= PLACED_LIGHT_FLAG_ON
    if getattr(obj, "rif_light_swap_colour", False):
        # SwapColourBright: on and off switch between the two colours instead of
        # dimming to black (`bh_light.c:956-967`).
        flags |= PLACED_LIGHT_FLAG_SWAP_COLOUR
    return PlacedLightChunk(
        brightness=getattr(obj, "rif_light_brightness", 1.0),
        range_mm=int(round(getattr(obj, "rif_light_range", 10.0) * 1000.0)),
        up_colour=pack_colour(*(int(round(c * 255)) for c in up)),
        down_colour=pack_colour(*(int(round(c * 255)) for c in down)),
        fade_up_ms=getattr(obj, "rif_light_fade_up_ms", 0),
        fade_down_ms=getattr(obj, "rif_light_fade_down_ms", 0),
        up_ms=getattr(obj, "rif_light_on_ms", 0),
        down_ms=getattr(obj, "rif_light_off_ms", 0),
        start_ms=getattr(obj, "rif_light_start_ms", 0),
        light_type=int(getattr(obj, "rif_light_type", "0")),
        on_off_type=int(getattr(obj, "rif_light_on_off_type", "0")),
        flags=flags,
    )


def _fragments_for(obj, texture_paths=None):
    """Return the SHPFRAGS chunk for an object, or None.

    Each mesh child becomes a piece. Its position relative to the parent is
    the offset the engine uses as the scatter direction (`Bh_debri.c:800`),
    so a piece modelled to the left flies left. A child that is not a mesh is
    skipped: an empty has no geometry to break into.

    `texture_paths` is the level's BMPNAMES list. A piece names its own material
    -- a glass pane breaks into cell pieces that are not the pane's material --
    so its polygon indices have to be resolved against that list like any other
    mesh's. Without it the piece kept the stale per-material index and drew an
    unrelated texture.
    """
    if not getattr(obj, "rif_fragments", False):
        return None

    from .chunks.fragments import (FragmentSoundChunk, build_fragments_chunk,
                                   build_piece)

    pieces = []
    for child in obj.children:
        mesh = getattr(child, "data", None)
        if mesh is None or getattr(mesh, "vertices", None) is None:
            continue

        verts, _normals, polys, _pn, _uv, _anim = _extract_geometry(
            mesh, _resolve_bitmap_indices(mesh, texture_paths),
            _rotation_scale_matrix(child), split_animated=False)
        if not verts:
            continue
        bounds = _compute_bounds(verts)
        centre = _compute_centre(bounds)
        radius = _compute_radius(verts, centre)

        # Where the piece sits relative to the parent, in RIF millimetres.
        delta = (child.matrix_world.translation
                 - obj.matrix_world.translation)
        dx, dy, dz = blender_to_rif_axis(delta.x, delta.y, delta.z)
        location = (meters_to_rif(dx), meters_to_rif(dy), meters_to_rif(dz))

        pieces.append(build_piece(
            name=child.name,
            file_id_num=len(pieces) + 1,
            num_verts=len(verts),
            num_polys=len(polys),
            radius=radius,
            maximum=bounds["max"],
            minimum=bounds["min"],
            location=location,
            copies=getattr(child, "rif_fragment_copies", 1),
            # The geometry the engine reads when the piece appears. Its absence
            # was a null read, and the game crashed the moment it broke.
            verts=verts,
            vert_normals=_normals,
            poly_normals=_pn,
            polys=polys,
            uvs=_uv,
            centre=centre,
        ))

    if not pieces:
        return None
    sound = _fragment_sound_for(obj)
    return build_fragments_chunk(pieces, sound=sound)


def _fragment_sound_for(obj):
    """Return the FRGSOUND chunk for this object, or None.

    Without it the engine plays `SID_EXPLOSION` (`Bh_debri.c:678`), so one is written
    whenever the artist named a file.

    Two sources, in order: the name a model carried in its own `FRGSOUND`, then
    the sound the artist picked from the list. The first wins because a model
    imported from `shape_rifs` has to keep the wav retail ships -- the list is
    built from the scene's Sound Directory and may not even contain that name,
    and an enum cannot hold an identifier it was not offered.
    """
    # `sounds.NONE_CHOICE`, spelled out: the builder is loaded without the package
    # around it in the tests, and it should not depend on a UI constant anyway.
    carried = (getattr(obj, "rif_fragment_sound_wav", "") or "").strip()
    name = carried or (getattr(obj, "rif_fragment_sound", "") or "").strip()
    if not name or name == "__none__":
        return None

    from .chunks.fragments import FragmentSoundChunk

    return FragmentSoundChunk(name)



def _track_for(obj):
    """Return an OBJTRAK2 for this object, or None when it has no track.

    The object marks the start of the track and a child empty marks the end,
    which is the one-section case that 415 of retail's 663 tracks use. With no
    empty the run is zero, so the track stands where it is -- what 481 of the
    1312 sections do, and what a fan needs: its direction comes from the
    rotation, not from the distance.
    """
    if not getattr(obj, "rif_track_enabled", False):
        return None

    from .chunks.track import (
        TRACK_FLAG_LOOP, TRACK_FLAG_LOOP_BACK_AND_FORTH,
        TRACK_FLAG_PLAYING_AT_START, TRACK_FLAG_QUAT_PROBLEM_SORTED,
        TRACK_FLAG_USE_TRACK_SMOOTHING,
        TrackSection, build_track_chunk, fan_sections, negate, rotate,
        fan_wind_axis, quaternion_payload, rotation_degrees,
        sections_between,
    )

    start = obj.matrix_world.translation
    end = None
    marker = getattr(obj, "rif_track_end", None)
    if marker is not None:
        # A deleted empty leaves a pointer that still resolves for a moment, so
        # the name is checked against the data rather than trusted.
        end = marker.matrix_world.translation

    def to_rif(vector):
        """Convert a Blender position to RIF millimetres."""
        rx, ry, rz = blender_to_rif_axis(vector.x, vector.y, vector.z)
        return (meters_to_rif(rx), meters_to_rif(ry), meters_to_rif(rz))

    pivot_start = to_rif(start)
    pivot_end = to_rif(end) if end is not None else pivot_start

    offset = getattr(obj, "rif_track_object_offset", (0, 0, 0))
    flags = 0
    if getattr(obj, "rif_track_loop", False):
        flags |= TRACK_FLAG_LOOP
    if getattr(obj, "rif_track_playing_at_start", False):
        flags |= TRACK_FLAG_PLAYING_AT_START
    if getattr(obj, "rif_track_loop_back_forth", False):
        flags |= TRACK_FLAG_LOOP_BACK_AND_FORTH
    if getattr(obj, "rif_track_smoothing", False):
        flags |= TRACK_FLAG_USE_TRACK_SMOOTHING

    section = TrackSection(
        pivot_start=pivot_start,
        pivot_end=pivot_end,
        object_offset=(int(offset[0]), int(offset[1]), int(offset[2])),
        seconds=getattr(obj, "rif_track_seconds", 1.0),
        quat_start=negate(quaternion_payload(obj.matrix_world)),
    )

    # The End Point may be rotated as well as moved: its orientation is where
    # the object ends up, so a lever can swing round while it travels and a fan
    # can be aimed by turning the marker instead of typing a step. Rounded to a
    # tenth of a degree, because a float matrix is never exactly equal to the
    # object's own rotation.
    end_quat = None
    if marker is not None:
        candidate = negate(quaternion_payload(marker.matrix_world))
        if rotation_degrees(section.quat_start, candidate) > 0.1:
            end_quat = candidate
    if end_quat is not None and not getattr(obj, "rif_module_fan", False):
        section.quat_end = end_quat

    # A fan turns its own model: consecutive sections rotate it about the axle
    # by the requested step, so `Loop` reads as a spinning blade. The wind
    # direction follows the axis of that same step, which is why a fan blows
    # along its local +Y (`chunks/track.py:fan_wind_axis`).
    sections = [section]
    spinning = False
    if getattr(obj, "rif_module_fan", False):
        count = int(getattr(obj, "rif_track_sections", 1) or 1)
        step = float(getattr(obj, "rif_track_turn_degrees", 0.0) or 0.0)
        if end_quat is not None:
            # The marker's rotation wins: it is one turn split over the
            # sections, which is how an author aims a fan by eye.
            spinning = True
            sections = [
                TrackSection(
                    pivot_start=pivot_start,
                    pivot_end=pivot_end,
                    object_offset=section.object_offset,
                    seconds=section.seconds,
                    quat_start=start_quat,
                    quat_end=end_step,
                )
                for start_quat, end_step in sections_between(
                    section.quat_start, end_quat, count)
            ]
        elif count > 1 and step:
            spinning = True
            sections = [
                TrackSection(
                    pivot_start=pivot_start,
                    pivot_end=pivot_end,
                    object_offset=section.object_offset,
                    seconds=section.seconds,
                    quat_start=start,
                    quat_end=end,
                )
                for start, end in fan_sections(
                    section.quat_start, count, step,
                    desired=rotate(quaternion_payload(obj.matrix_world),
                                   fan_wind_axis()))
            ]
    # The sorting bit is not decoration: without it the loader permutes every
    # quaternion as if it came from the pre-2000 writer (`OBCHUNK.CPP:1254-1270`),
    # which scrambles an orientation written in today's order. Every retail
    # track carries it.
    flags |= TRACK_FLAG_QUAT_PROBLEM_SORTED
    if spinning:
        # A spinning blade is pointless unless the track runs and repeats: the
        # fan's behaviour only starts it when `playing` is already set
        # (`bh_fan.c:58-63`), and Loop is what makes one turn a continuous spin.
        flags |= TRACK_FLAG_LOOP | TRACK_FLAG_PLAYING_AT_START
    return build_track_chunk(sections, flags=flags)


def _build_object_chunk(name, location_rif, orientation_rif,
                        index_num, shape_id_no, num_vertices=0,
                        module_data=None, prelight_intensities=None,
                        strategy=None, track=None, placed=None,
                        light=None, sounds=None, alt_locations=None,
                        own_flags=None):
    """Return a fully assembled RBOBJECT chunk.

    Children order matches battle.rif:
        OBJHEAD1 → OBINTDT → MODULEDT (opt.) → SHPVTINT (opt.)

    strategy : dict or None. When provided the object is a **placed
        object** rather than a module: `OBJHEAD1` gets `PLACED_OBJECT_FLAGS`
        and an `OBJPRJDT > AVPSTRAT` child is emitted instead of `MODULEDT`.
        Keys are the keyword arguments of `AVPStrategyChunk`.

    module_data : dict or None. When provided, a MODULEDT child is
        emitted. Keys:
            vmdarray : list of (object_index, branch_no, flags, spare)
            adjmdlep : list of (object_index, flags, (x, y, z))
            modacous : tuple (env_index, reverb, spare), optional

    prelight_intensities : list[int] or None. When provided (and
        non-empty), a SHPVTINT child is emitted. Length must match
        num_vertices. The linked REBSHAPE must have ShapeFlag_PreLit
        set or the engine ignores this chunk (see Kshape.c).

    track : ObjectTrackChunk or None. When provided, an OBJTRAK2 child is
        emitted. Four strategies read it -- Track (72), TrackDestruct (80),
        Fan (75) and PlatLift (54) -- and it belongs to the object rather than
        to the strategy, so it is emitted for modules and placed objects alike.

    alt_locations : AlternateLocationsChunk or None. When provided, an ALTLOCAT
        child is emitted and the engine may start the object at one of its
        entries instead of at `location_rif` (`Objsetup.cpp:355-481`).

    own_flags : int or None. The flags the object had in the file it came from.
    """
    # PLACED_OBJECT_FLAGS is what makes the engine treat an object as a placed
    # object instead of a module (Projload.cpp: the header flag decides which
    # branch runs). A door is a MODULE that happens to carry a strategy, so the
    # flag must follow module_data, not strategy: keying it on the strategy
    # exported every door as a placed object, and the engine then never
    # registered it as a module -- no geometry, no collision, no navigation.
    flags = (PLACED_OBJECT_FLAGS if placed
             else OBJ_FLAGS if module_data is not None
             else PLACED_OBJECT_FLAGS if strategy is not None
             else OBJ_FLAGS)
    # The flags also say who gets the object: which species
    # (`Objsetup.cpp:2278-2280`) and at which difficulty (`:592-594`), so an
    # object from a file keeps its own. They no longer fit once the user has
    # made a module of an object, or the reverse.
    if (own_flags is not None
            and (int(own_flags) ^ flags) & OBJECT_FLAG_PLACED == 0):
        flags = int(own_flags)
    obj_header = ObjectHeaderChunk(
        flags=flags,
        lock_user=DEFAULT_LOCK_USER,
        location=location_rif,
        orientation=orientation_rif,
        index_num=index_num,
        version_no=OBJ_VERSION_NO,
        shape_id_no=shape_id_no,
        o_name=name,
    )
    children = [
        obj_header,
        ObjectInterfaceDataChunk([ObjectNotesChunk(DEFAULT_NOTES)]),
    ]
    if module_data is not None:
        children.append(_build_module_data(module_data))
    if strategy is not None:
        # The engine reaches the strategy as
        # `ob->lookup_single_child("OBJPRJDT")->lookup_single_child("AVPSTRAT")`,
        # so both levels are needed (Objsetup.cpp:2235).
        # A dict is the SimpleObject record a placed object uses; a
        # finished chunk is a strategy of its own, like a door.
        if hasattr(strategy, "serialize"):
            children.append(ObjectProjectDataChunk([strategy]))
        else:
            children.append(ObjectProjectDataChunk(
                [AVPStrategyChunk(**strategy)]))
    if light is not None:
        # A placed light belongs to the object: it lives and dies with it, which
        # is why shooting the lamp makes the light go out.
        children.append(light)
    if track is not None:
        # Read by the strategy's behaviour, not by the strategy itself, so it
        # sits on the object next to MODULEDT rather than inside AVPSTRAT.
        children.append(track)
    for sound in (sounds or []):
        # A track sound is a child of the object, like the track itself: the
        # engine collects every TRAKSOUN under it and sorts them by index.
        children.append(sound)
    if alt_locations is not None:
        # Read by the behaviour, not by the strategy: `add_newsimpleobject`
        # looks the chunk up on the object itself (`Objsetup.cpp:2181`).
        children.append(alt_locations)
    if prelight_intensities:
        children.append(ShapeVertexIntensitiesChunk(
            light_set_name=DEFAULT_LIGHT_SET,
            num_vertices=len(prelight_intensities),
            intensities=prelight_intensities,
        ))
    return ObjectChunk(children)


def _visibility_entries(obj, visibility, name_to_index, index, parents,
                        door_peers):
    """Return the VMDARRAY entries of one module, or None for no list at all."""
    if not getattr(obj, "rif_links_as_listed", False):
        return modules.build_vmdarray(
            index, _visibility_peers(obj, visibility, name_to_index, index,
                                     parents, door_peers), door_peers)
    # A name typed by hand may have a space too many. A name from a file may
    # end in one that belongs to it, so the name as it is comes first.
    rows = [(name_to_index.get(link.target_name or "", name_to_index.get(
        (link.target_name or "").strip())), link.hidden_rows)
            for link in obj.rif_module_links]
    # A module that is not As Listed can link to this one, and goes last.
    listed = {peer for peer, _hidden in rows}
    rows.extend((peer, -1) for peer in sorted(
        name_to_index[name] for name in (visibility or {}).get(obj.name, ())
        if name in name_to_index) if peer not in listed)
    return modules.build_listed_vmdarray(index, rows, door_peers) or None


def _visibility_peers(obj, visibility, name_to_index, index, parents,
                      door_peers):
    """Return the modules this one can see, by index.

    The panel's Links list is authoritative when it has anything to say: it is
    what the author arranged. The parent tree is the fallback, because a level
    built before the list existed still needs a graph.
    """
    linked = (visibility or {}).get(obj.name)
    if linked:
        return sorted(name_to_index[name] for name in linked
                      if name in name_to_index)
    return _linked_peers(index, parents, door_peers)


def _linked_peers(index, parents, door_peers):
    """Return the modules visible from `index`, with doors joined to siblings.

    Parenting declares two spaces connected, and that is enough for rooms.
    A door is different: it sits between spaces and has a single parent, so
    the room on its other side is a sibling and would never list it -- the
    door then exists from one side only. A door is therefore linked to its
    parent AND its siblings, and a sibling lists the door back.
    """
    from . import modules

    peers = modules.linked_modules(index, parents)
    parent = parents[index]

    # Siblings: modules sharing this one's parent.
    siblings = [other for other, other_parent in enumerate(parents)
                if other != index and other_parent is not None
                and other_parent == parent]

    if index in door_peers:
        # A door joins the spaces around it.
        peers = peers + siblings
    else:
        # And a room lists the doorways it can reach through its parent.
        peers = peers + [other for other in siblings if other in door_peers]

    # The parent of a door is a room the door joins; keep it on both sides.
    return list(dict.fromkeys(peers))


def _build_fan_strategy_chunk(obj):
    """Return the AVPSTRAT for a `Fan` strategy on this object."""
    from .chunks.fan import FanStrategyChunk

    # The property is a fraction of full; the file holds per mille. A negative
    # value is written as it stands: the loader keeps the magnitude and flips
    # the wind direction (`Objsetup.cpp:1196-1203`), which is how 37 of retail's
    # 95 fans draw things in instead of pushing them away.
    strength = int(round(getattr(obj, "rif_fan_strength", 1.0) * 100.0))
    return FanStrategyChunk(
        speed_up_seconds=getattr(obj, "rif_fan_speed_seconds", 10.0),
        slow_down_seconds=getattr(obj, "rif_fan_slow_seconds", 10.0),
        strength=strength,
    )


def _build_plat_lift_strategy_chunk(obj):
    """Return the AVPSTRAT for a `PlatLift` strategy on this object."""
    from .chunks.plat_lift import (
        PLAT_LIFT_FLAG_DISABLED, PLAT_LIFT_FLAG_ONE_USE,
        PlatLiftStrategyChunk,
    )

    flags = 0
    if getattr(obj, "rif_plat_lift_disabled", False):
        flags |= PLAT_LIFT_FLAG_DISABLED
    if getattr(obj, "rif_plat_lift_one_use", False):
        flags |= PLAT_LIFT_FLAG_ONE_USE
    # All 74 retail lifts leave the five spare words at zero.
    return PlatLiftStrategyChunk(flags=flags)


def _build_track_strategy_chunk(obj):
    """Return the AVPSTRAT for a `Track` strategy on this module."""
    from .chunks.track import build_track_strategy

    return build_track_strategy()


def _build_door_strategy(obj):
    """Return the DoorStrategyChunk for a module marked as a door."""
    from .chunks.door import (
        DoorStrategyChunk, DOOR_FLAG_HORIZONTAL, DOOR_FLAG_LIFT,
        DOOR_FLAG_LOCKED, DOOR_FLAG_OPEN, DOOR_FLAG_PROXIMITY,
    )

    flags = 0
    if getattr(obj, "rif_module_door_locked", True):
        flags |= DOOR_FLAG_LOCKED
    if getattr(obj, "rif_module_door_proximity", True):
        flags |= DOOR_FLAG_PROXIMITY
    if getattr(obj, "rif_module_door_open", False):
        flags |= DOOR_FLAG_OPEN
    if getattr(obj, "rif_module_door_lift", False):
        flags |= DOOR_FLAG_LIFT
    if getattr(obj, "rif_module_door_horizontal", False):
        flags |= DOOR_FLAG_HORIZONTAL
    return DoorStrategyChunk(
        door_flags=flags,
        open_seconds=float(getattr(obj, "rif_module_door_open_seconds", 1.0)),
        close_seconds=float(getattr(obj, "rif_module_door_close_seconds", 0.5)),
    )


def _build_module_data(spec):
    """Build a MODULEDT chunk from a spec dict.

    Children order follows retail: the adjacency list first, then acoustics and
    the visibility array, with the waypoint volumes last when the module has
    any. A module with no waypoints gets no WAYPOINT child at all, rather than
    an empty one — retail ships both shapes, and omitting it keeps a level
    without navigation identical to before.
    """
    children = [
        AdjacentModuleEntryPointsChunk(spec.get("adjmdlep", [])),
        ModuleAcousticsChunk(*spec.get("modacous", (-1, -1.0, 0))),
    ]
    # Without the chunk the loader gives a module a list with only itself.
    if spec.get("vmdarray", []) is not None:
        children.append(VModuleArrayChunk(spec.get("vmdarray", [])))
    cluster = spec.get("ai_cluster")
    if cluster == "master":
        children.append(AIModuleMasterChunk())
    elif cluster:
        children.append(AIModuleSlaveChunk(cluster["master"]))
    waypoints = spec.get("waypoints")
    if waypoints:
        children.append(WaypointChunk(waypoints))
    # Only when a flag is set: 12335 of retail's 12813 modules carry no
    # MODFLAGS chunk, so writing a zero one would change every level that is
    # currently identical to the shipping data.
    flags = spec.get("module_flags", 0)
    if flags:
        children.append(ModuleFlagChunk(flags))
    return ObjectModuleDataChunk(children)


def _build_bmpnames(texture_paths, texture_sizes=None):
    """Wrap texture paths into a BMPNAMES chunk (never empty).

    Entry ``index`` is the position in ``texture_paths`` plus
    FIRST_BITMAP_INDEX, the number the polygons name, and callers must pass the
    list the polygons were numbered from. Those two used to be derived
    independently -- BMPNAMES from a global list, the polygon index from each
    object's own slot numbering -- so with more than one object the second one
    pointed at the first one's texture.
    """
    if not texture_paths:
        # Never emit an empty BMPNAMES: the loader would then resolve no
        # texture at all and silently drop every polygon to iflag_nolight.
        texture_paths = ["dummy.RIM"]
    if len(texture_paths) > POLY_BITMAP_MASK:
        # A polygon keeps its texture number in 12 bits (POLY_BITMAP_MASK), so
        # numbers run 1..4095. One more texture would be stored as 4096 & 0xFFF,
        # which is 0: the number the original editor crashes on. Refuse instead.
        raise ValueError(
            f"{len(texture_paths)} different textures: a polygon can name at "
            f"most {POLY_BITMAP_MASK}")
    entries = []
    for i, path in enumerate(texture_paths):
        entry = {"index": i + FIRST_BITMAP_INDEX, "name": str(path)}
        # The `d3` word carries the size for an IFF bitmap, which every .RIM
        # is: width in the low half, height in the high half. The exporter used
        # to write a constant 128x128 here, which was true for every shipped
        # level texture and a lie for the other 55 in the archives.
        size = (texture_sizes or {}).get(str(path))
        if size:
            width, height = size
            entry["d3"] = (int(width) & 0xFFFF) | ((int(height) & 0xFFFF) << 16)
        entries.append(entry)
    return BMPNamesChunk(entries)


def _build_avpstart(player_start, player_orientation):
    """Build an AVPSTART chunk (SPECLOBJ child) at the requested pose."""
    bx, by, bz = blender_to_rif_axis(*player_start)
    loc_rif = (meters_to_rif(bx), meters_to_rif(by), meters_to_rif(bz))
    orient_ints = (_convert_orientation_matrix(player_orientation)
                   if player_orientation is not None else None)
    return PlayerStartChunk(location=loc_rif, orientation=orient_ints)


def _needs_global_generator(spawns):
    """Return True when the level has any generator that is not a player spawn.

    A multiplayer spawn needs no spawning budget: the engine places players
    itself. Anything else — a fixed NPC, a weighted generator, or a
    default-enemy generator — is fed by GLOGENDC, and with no budget the level
    stays empty however correct the generator is.
    """
    for spec in spawns or ():
        flags = spec.get("flags")
        if flags is None or not int(flags) & GEN_MULTIPLAYERSTART:
            return True
    return False


def _build_global_generator(global_generator, spawns):
    """Return the GLOGENDC chunk for this level, or None to omit it.

    `global_generator` decides:
        None   auto - write one when the level has any non-player generator
        False  never write one
        dict   write one, using the given fields over the retail defaults
    """
    if global_generator is False:
        return None
    if global_generator is None:
        if not _needs_global_generator(spawns):
            return None
        return GlobalGeneratorDataChunk.from_defaults()
    if isinstance(global_generator, GlobalGeneratorDataChunk):
        return global_generator
    return GlobalGeneratorDataChunk.from_defaults(**global_generator)


def _build_generator_extras(specs):
    """Return one AVPGeneratorExtraChunk per generator that carries settings.

    `AVPGENEX` is a SIBLING of `AVPGENER` inside `SPECLOBJ`, not its child, and
    the engine links the two by comparing names. Writing it anywhere else — or
    under a name that does not match — leaves the generator without settings.

    The settings chunk is written even when every weight is zero. That is not a
    degenerate case: with `ADVANCEDGENERATOR` set and `WeightingTotal == 0` the
    engine falls back to the level's default creature (`Objsetup.cpp:3105`),
    and it can only find the extended settings if the chunk exists. Omitting it
    is what made the mixed generator inert in game.
    """
    extras = []
    for index, spec in enumerate(specs or (), start=1):
        weights = spec.get("weights")
        mission = int(spec.get("mission", 0))
        # A generator with alternate locations needs the extra chunk too, even
        # with no weights and no mission: ALTLOCAT is looked up inside
        # AVPGENEX (`AVPCHUNK.CPP:223-227`), so without it the list is lost.
        alt = _alt_locations_for(spec.get("object"))
        # A generator needs its extra chunk when it has weights OR a mission.
        # The two travel in the same chunk, so a patrol is written through the
        # same object rather than a second one under the same name.
        if weights is None and not mission and alt is None:
            continue
        # The generator name must match the spec's exactly, including the
        # counter `_build_generators` may have appended, so it is resolved the
        # same way here rather than assumed.
        children = []
        if weights is not None:
            children.append(GeneratorExSettingsChunk(
                generation_rate=int(spec.get("generation_rate", 0)),
                gen_rate_increase=int(spec.get("gen_rate_increase", 0)),
                gen_limit=int(spec.get("gen_limit", 0)),
                weights=weights))
        if mission:
            children.append(GeneratorStrategyChunk(
                mission=mission,
                mission_data=compose_mission_data(
                    spec.get("path_id", 0), spec.get("start_object_index", 0)),
                strategy_type=int(spec.get("strategy_type", STRAT_ENEMY))))
        if alt is not None:
            children.append(alt)
        extras.append(AVPGeneratorExtraChunk(
            name=spec.get("_resolved_name") or spec.get("name")
            or f"gen{index}",
            settings=children[0] if len(children) == 1 else None,
            children=children if len(children) > 1 else None,
        ))
    return extras


def _build_generators(spawns):
    """Return one AVPGeneratorChunk per spawn spec, names made unique.

    A spec is a dict with:
        location      (x, y, z) in RIF millimetres, already axis-converted
        orientation   rotation about Y, 4096 units per turn (optional)
        type          0 for a player spawn, 1..9 for a fixed NPC (optional)
        flags         the AVPGENER flag word (optional; defaults to a spawn)
        name          generator name (optional; generated when absent)
        texture_id, sub_type, extra1, extra2   (optional)

    Names must be unique within a level: the engine matches an `AVPGENEX`
    extra-data chunk to its generator by comparing this string, so a duplicate
    would attach the wrong data — or none. Missing names get `gen1`, `gen2`…
    and any collision is resolved by appending a counter, because silently
    writing a duplicate would be worse than a slightly different name.
    """
    if not spawns:
        return []

    chunks = []
    used = set()
    for index, spec in enumerate(spawns, start=1):
        # Distinguish "no name given" from "explicitly empty": one generator in
        # Compound.RIF has an empty name, and rewriting it would change data the
        # engine is happy with. Only a missing name is generated.
        raw_name = spec.get("name")
        name = f"gen{index}" if raw_name is None else str(raw_name)
        if name in used:
            suffix = 2
            while f"{name}_{suffix}" in used:
                suffix += 1
            name = f"{name}_{suffix}"
        used.add(name)
        # Record what was actually written: `_build_generator_extras` links the
        # extra data to this exact string, so a deduplicated name has to travel
        # with the spec or the two halves would disagree.
        spec["_resolved_name"] = name

        flags = spec.get("flags")
        if flags is None:
            flags = generator_flags(multiplayer_start=True)
        chunks.append(AVPGeneratorChunk(
            name=name,
            location=tuple(spec.get("location", (0, 0, 0))),
            orientation=int(spec.get("orientation", 0)),
            npc_type=int(spec.get("type", 0)),
            flags=int(flags),
            texture_id=int(spec.get("texture_id", 0)),
            sub_type=int(spec.get("sub_type", 0)),
            extra1=int(spec.get("extra1", 0)),
            extra2=int(spec.get("extra2", 0)),
        ))
    return chunks


def _build_lightset(name, lights, ambient, include_litscale,
                    runtime_flags=False):
    """Assemble a LIGHTSET chunk.

    Emits only the lights actually passed in. There is deliberately no
    fallback light: an unwanted white light at the origin would light
    characters (they read exactly these chunks) and silently invalidate any
    lighting test. An empty LIGHTSET is still written, because AMBIENCE has
    to reach GlobalAmbience for dynamic objects.

    Note: STDLIGHT entries are not inert. Objsetup.cpp:3425
    SetUpRunTimeLights() turns every STDLIGHT whose local_light_flags has
    LOFlag_Runtime (0x10) and whose position falls inside a module into a real
    LIGHTBLOCK for that module. That is what lights the player and NPCs, since
    only module objects carry ObFlag3_PreLit (comp_map.c:457) and are skipped
    by Avpview.c:170.
    """
    children = [LightSetHeaderChunk(name)]
    if include_litscale:
        children.append(LightScaleChunk())
    children.append(AmbienceChunk(ambient))
    for i, spec in enumerate(lights or ()):
        children.append(_make_stdlight(i, spec, runtime_flags=runtime_flags))
    return LightSetChunk(children)


def _make_stdlight(index, spec, runtime_flags=False):
    """Build one STDLIGHT record from a light spec dict.

    The spec values are all in engine units, produced once by the operator's
    `_collect_scene_lights` so that the STDLIGHT record and the prelight bake
    cannot disagree:
        brightness : 16.16 fixed (ONE_FIXED = 65536 = 1.0)
        spread     : 4096-per-circle (4096 = full 360°)
        range      : RIF millimetres
        colour     : packed 0x00BBGGRR
        location   : RIF millimetres, already axis-converted

    runtime_flags : when True, OR LOFlag_Runtime into local_light_flags so
        SetUpRunTimeLights (Objsetup.cpp:3502) adopts the light. A light that
        brings its own flags from a file keeps them: some have it off on
        purpose, and only shade the walls.
    """
    local_flags = spec.get("local_flags", 0)
    if runtime_flags and "local_flags" not in spec:
        local_flags |= LIGHT_LOCAL_FLAG_RUNTIME
    # The record stores i32, so round rather than trusting a caller that passed
    # floats; a float would otherwise raise deep inside struct.pack.
    location = tuple(int(round(v)) for v in spec.get("location", (0, 0, 0)))
    return StandardLightChunk(
        light_number=index,
        location=location,
        orientation=spec.get("orientation", IDENTITY_MATRIX_16_16),
        brightness=spec.get("brightness", ONE_FIXED),
        spread=spec.get("spread", 4096),
        range=spec.get("range", 20000),
        colour=spec.get("colour", 0x00FFFFFF),
        engine_light_flags=spec.get("engine_flags", 0),
        local_light_flags=local_flags,
    )


def _resolve_bitmap_indices(mesh, texture_paths=None):
    """Return per-material-slot RIF bitmap indices.

    Two ways to decide a slot's texture index, and only one may win:

    * `texture_paths` given — it IS the BMPNAMES list, so a slot's index is the
      position of its material's RIM name inside that list plus
      FIRST_BITMAP_INDEX. Nothing else may influence it. Reading a leftover
      `rif_bitmap_idx` here would let unrelated scene state change the exported
      bytes: a material that once carried 7 made polygons reference index 7
      while BMPNAMES declared 1..3, which the engine cannot resolve and
      therefore stops drawing.
    * `texture_paths` absent — fall back to the per-material property, which is
      a texture number and is written as it is, then to the slot number plus
      FIRST_BITMAP_INDEX, which is what `build_rif_bytes`/`build_rif_multi`
      callers rely on.
    """
    if texture_paths:
        index_of = {}
        for position, path in enumerate(texture_paths):
            index_of.setdefault(str(path), position + FIRST_BITMAP_INDEX)
        result = []
        for slot_idx, mat in enumerate(mesh.materials):
            name = rim_name_for_material(mat)
            number = index_of.get(name, slot_idx + FIRST_BITMAP_INDEX)
            result.append(number & POLY_BITMAP_MASK)
        return result

    result = []
    for slot_idx, mat in enumerate(mesh.materials):
        idx = slot_idx + FIRST_BITMAP_INDEX
        if mat is not None and BITMAP_IDX_PROP in mat:
            try:
                idx = int(mat[BITMAP_IDX_PROP])
            except (TypeError, ValueError):
                pass
        result.append(idx & POLY_BITMAP_MASK)
    return result


def _planar_loop_uvs(verts, indices, normal, low, high, width, height):
    """Return pixel UVs for a polygon of a mesh that carries no UV layer.

    A box projection: the coordinate axes least aligned with the face carry u and
    v, scaled so the shape's bounding box spans the texture once. It is not an
    unwrap, and a wall seen edge-on will look wrong -- but a single texel is worse,
    because the engine then stretches one pixel over the whole face.
    """
    drop = max(range(3), key=lambda axis: abs(normal[axis]))
    first, second = [axis for axis in range(3) if axis != drop]
    span_first = (high[first] - low[first]) or 1
    span_second = (high[second] - low[second]) or 1

    uvs = []
    for index in indices:
        if not 0 <= index < len(verts):
            uvs.append((0.0, 0.0))
            continue
        vertex = verts[index]
        u = (vertex[first] - low[first]) / span_first
        v = (vertex[second] - low[second]) / span_second
        uvs.append((u * width - 0.5, v * height - 0.5))
    return uvs


#: The file stores `Speed` in 16.16, and 65536 is one frame per second (`Kshape.c:2919`).
ANIM_SPEED_SCALE = 65536

#: `txa_flag_interpolate_uvs` and `txa_flag_noloop` (`shape.h:958-962`).
ANIM_FLAG_SMOOTH = 0x00000008
ANIM_FLAG_STOP = 0x00000004


def _uv_layer_named(mesh, name):
    """Return the mesh's UV layer called `name`, or None."""
    if mesh is None or not name:
        return None
    for layer in mesh.uv_layers:
        if layer.name == name:
            return layer
    return None


def _texture_animations_for(obj):
    """Return the object-level texture-animation tracks as plain dictionaries.

    A track names its target material, its untouched Base UV layer and the UV
    layer of each frame after that base. `getattr` keeps the builder usable by
    tests that do not register the add-on's PropertyGroups.
    """
    tracks = getattr(obj, "rif_texanims", None) if obj is not None else None
    if not tracks:
        return []
    result = []
    for track in tracks:
        material = getattr(track, "material", None)
        if material is None:
            continue
        frames = getattr(track, "frames", None)
        if not frames:
            continue
        frame_layers = []
        for frame in frames:
            name = str(getattr(frame, "uv_layer", "") or "")
            if not name:
                frame_layers = []
                break
            frame_layers.append(name)
        if not frame_layers:
            continue
        base_uv = str(getattr(track, "base_uv", "") or "")
        if not base_uv:
            continue
        flags = 0
        if getattr(track, "uv_interpolation", False):
            flags |= ANIM_FLAG_SMOOTH
        if not getattr(track, "loop", True):
            flags |= ANIM_FLAG_STOP
        speed = int(round(float(getattr(track, "speed_fps", 2.0))
                          * ANIM_SPEED_SCALE))
        result.append({
            "material": material,
            "base_uv": base_uv,
            "speed": speed,
            "flags": flags,
            "frame_layers": frame_layers,
        })
    return result


# A quad whose fourth corner is further than this from the plane of the first
# three is written as two triangles. One millimetre, because the file stores
# millimetres and a smaller error is invisible at any distance the game draws.
QUAD_PLANARITY_MM = 1.0

# How close to the lowest or highest surface a horizontal polygon has to be to
# count as that module's floor or ceiling. A module's own height is metres, so a
# fifth of a metre is tight enough to leave ledges alone.
FLOOR_TOLERANCE_MM = 200.0

# Only a shape this wide is a room, and only a room gets its floor turned round.
# A prop's underside is horizontal too, and turning it round would leave a closed
# object with two faces looking the same way. Measured on the footprint's two
# horizontal axes, so a tall thin sign is not mistaken for a room.
ROOM_MIN_FOOTPRINT_MM = 2500.0


def _polygon_normal(verts, indices):
    """Return the unit normal of a polygon, from its first three vertices.

    `verts` are already in file space, so no axis conversion happens here: the
    cross product of the converted edges IS the file-space normal. Returns None
    for a degenerate polygon, and the caller falls back to Blender's normal.
    """
    if len(indices) < 3:
        return None
    first, second, third = (verts[index] for index in indices[:3])
    edge1 = [second[axis] - first[axis] for axis in range(3)]
    edge2 = [third[axis] - first[axis] for axis in range(3)]
    cross = (edge1[1] * edge2[2] - edge1[2] * edge2[1],
             edge1[2] * edge2[0] - edge1[0] * edge2[2],
             edge1[0] * edge2[1] - edge1[1] * edge2[0])
    length = sqrt(cross[0] ** 2 + cross[1] ** 2 + cross[2] ** 2)
    if length <= 0.0:
        return None
    return (cross[0] / length, cross[1] / length, cross[2] / length)


def _polygon_area(verts, indices):
    """Return the area of a polygon in square millimetres, as a fan of triangles."""
    if len(indices) < 3:
        return 0.0
    total = 0.0
    first = verts[indices[0]]
    for index in range(1, len(indices) - 1):
        second = verts[indices[index]]
        third = verts[indices[index + 1]]
        edge1 = [second[axis] - first[axis] for axis in range(3)]
        edge2 = [third[axis] - first[axis] for axis in range(3)]
        cross = (edge1[1] * edge2[2] - edge1[2] * edge2[1],
                 edge1[2] * edge2[0] - edge1[0] * edge2[2],
                 edge1[0] * edge2[1] - edge1[1] * edge2[0])
        total += 0.5 * (cross[0] ** 2 + cross[1] ** 2 + cross[2] ** 2) ** 0.5
    return total


def _quad_deviation(verts, indices):
    """Return how far a quad's fourth corner sits off its first three, in mm.

    A triangle is flat by definition, so anything else returns zero. This is the
    measure retail's own geometry passes: 98.6% of its slanted quads are within
    1 mm of one plane.
    """
    if len(indices) != 4:
        return 0.0
    normal = _polygon_normal(verts, indices)
    if normal is None:
        return 0.0
    first = verts[indices[0]]
    fourth = verts[indices[3]]
    delta = [fourth[axis] - first[axis] for axis in range(3)]
    return abs(sum(delta[axis] * normal[axis] for axis in range(3)))


def _split_quad(indices, uvs, verts):
    """Return two triangles for a quad, cut along its shorter diagonal.

    The shorter diagonal is the usual choice because it keeps the two triangles
    closer to the quad's own shape; either way both are flat, which is the point
    of splitting.
    """
    first = verts[indices[0]]
    second = verts[indices[1]]
    third = verts[indices[2]]
    fourth = verts[indices[3]]

    def distance(left, right):
        return sum((left[axis] - right[axis]) ** 2 for axis in range(3))

    if distance(second, fourth) < distance(first, third):
        order = [1, 2, 3, 0]
        indices = [indices[index] for index in order]
        uvs = [uvs[index] for index in order]
    return (
        [[indices[0], indices[1], indices[2]], [indices[0], indices[2], indices[3]]],
        [[uvs[0], uvs[1], uvs[2]], [uvs[0], uvs[2], uvs[3]]],
    )


def _extract_geometry(mesh, slot_bitmaps, matrix=None, slot_flags=None,
                     slot_sizes=None, split_animated=True, flip_floors=False,
                     texture_animations=None):
    """Return (verts_int, vert_normals, polys, poly_normals, uv_lists, animated).

    `animated` lists the triangles whose material carries a texture animation, with the
    UVs and the frame table the `TEXTANIM` chunk needs. `split_animated=False` turns
    both off, which is what the door leaf and the fragment pieces want: neither
    carries an animation of its own, and a door leaf is vertex-blended into its
    module, so its polygon list must stay as authored.

    `matrix` is the object's rotation and scale, without translation. It must be
    applied here or the geometry ignores a scaled or rotated object while the
    module bounds apply it -- the collision volume and the drawn shape then
    disagree, and a door is walk-through while still triggering from inside the
    volume nobody can see.
    """
    rotation = None
    normal_matrix = None
    reverse_winding = False
    if matrix is not None:
        rotation = matrix.to_3x3()
        # A normal does not transform like a point: the surface normal follows
        # the inverse transpose, and a mirroring transform (negative scale) also
        # reverses the winding the normal has to agree with. Transforming a
        # normal with the object's own matrix is only right for a pure rotation
        # -- with a scale it skews, and with a mirror it comes out backwards.
        # That is not cosmetic: `GetPolygonNormal` hands the STORED normal to
        # the collision code (`Dynamics.c:85-90`), so an inverted normal makes
        # the plane face into the surface and the player falls through it.
        normal_matrix = rotation.inverted_safe().transposed()
        # The winding is left exactly as Blender has it. Reversing it for a
        # mirrored object (det < 0) made those modules lose faces in game, which
        # is how the renderer culls: by the order the vertices are listed, not by
        # the stored normal. So the normal is the inverse-transpose of the
        # rotation and the winding stays put -- for a uniform mirror those agree
        # with what the old `matrix @ normal` produced, which is what looked
        # right, while a non-uniform scale no longer skews the normal.
        reverse_winding = False

    verts_int = []
    vert_normals = []
    for vert in mesh.vertices:
        co = vert.co
        if rotation is not None:
            co = rotation @ co
        bx, by, bz = blender_to_rif_axis(co.x, co.y, co.z)
        verts_int.append((
            meters_to_rif(bx),
            meters_to_rif(by),
            meters_to_rif(bz),
        ))
        n = vert.normal
        if normal_matrix is not None:
            n = normal_matrix @ n
            n.normalize()
        vert_normals.append(blender_to_rif_axis(n.x, n.y, n.z))

    if flip_floors:
        # Only a room's lowest surface is a floor. The caller has already limited
        # this to modules that are not doors; the winding test below is the second
        # guard. A solid prop -- a lift platform is one -- has its underside facing
        # down because that IS the underside:
        # flipping it turned the platform's top face downward and its bottom face
        # upward, so it was drawn and collided with from the wrong side. The
        # winding says which of the two it is: a shell whose faces point inward
        # encloses the room, one whose faces point outward is a solid.
        enclosed = 0.0
        for polygon in mesh.polygons:
            corners = [verts_int[index] for index in polygon.vertices]
            for corner in range(1, len(corners) - 1):
                first, second, third = corners[0], corners[corner], corners[corner + 1]
                enclosed += (
                    first[0] * (second[1] * third[2] - second[2] * third[1])
                    - first[1] * (second[0] * third[2] - second[2] * third[0])
                    + first[2] * (second[0] * third[1] - second[1] * third[0])) / 6.0
        if enclosed > 0.0:
            flip_floors = False

    uv_layer = mesh.uv_layers.active
    shape_bounds = _compute_bounds(verts_int)
    # A floor wound to face downward is a floor the engine refuses to collide
    # with: `DistanceMovedBeforeNRBBHitsPolygon` rejects any polygon whose normal
    # points along the direction of travel (`Dynamics.c:4449-4450`), so a player
    # walking on it travels with the normal instead of against it. Retail's
    # modules all face inward. The lowest horizontal surface of a module can only
    # be its floor, and facing up is the only orientation that works, so the
    # export turns it round and the validator reports it.
    # Axis 1 is the file's vertical: Blender (x, y, z) becomes (x, -z, y).
    floor_level = shape_bounds["min"][1] if flip_floors else None
    ceiling_level = shape_bounds["max"][1] if flip_floors else None
    room_sized = bool(flip_floors
                      and shape_bounds["max"][0] - shape_bounds["min"][0]
                      >= ROOM_MIN_FOOTPRINT_MM
                      and shape_bounds["max"][2] - shape_bounds["min"][2]
                      >= ROOM_MIN_FOOTPRINT_MM)
    polys = []
    poly_normals = []
    uv_lists = []
    animated = []
    animations = [None] * len(mesh.materials)
    slot_uv_layers = [uv_layer] * len(mesh.materials)
    if split_animated and texture_animations:
        valid_animations = []
        material_slots = list(mesh.materials)
        for track in texture_animations:
            material = track.get("material")
            if not any(slot_material is not None
                       and slot_material == material
                       for slot_material in material_slots):
                continue
            base_layer = _uv_layer_named(mesh, track.get("base_uv", ""))
            frame_layers = [_uv_layer_named(mesh, name)
                            for name in track.get("frame_layers", ())]
            layers = [base_layer] + frame_layers
            if (base_layer is None or not frame_layers
                    or any(layer is None or len(layer.data) < len(mesh.loops)
                           for layer in layers)):
                continue
            valid_animations.append((track, base_layer, frame_layers))
        if valid_animations:
            fallback_layer = valid_animations[0][1]
            slot_uv_layers = [fallback_layer] * len(slot_uv_layers)
            for track, base_layer, frame_layers in valid_animations:
                animation = {
                    "speed": track.get("speed", 0),
                    "flags": track.get("flags", 0),
                    "base_layer": base_layer,
                    "frame_layers": frame_layers,
                }
                for slot_index, slot_material in enumerate(mesh.materials):
                    if (slot_material is not None
                            and slot_material == track.get("material")):
                        animations[slot_index] = animation
                        slot_uv_layers[slot_index] = base_layer

    poly_index = 0
    for poly in mesh.polygons:
        indices = list(poly.vertices)
        n = poly.normal
        if normal_matrix is not None:
            n = normal_matrix @ n
            n.normalize()
        # The stored normal comes from Blender's polygon normal, turned by the
        # object's transform. Deriving it from the converted vertices instead
        # (which is what retail's own data looks like) inverted every mirrored
        # object's lighting and collision, because a det < 0 transform reverses
        # the vertex order while Blender's normal already describes the surface
        # the author sees.
        face_normal = blender_to_rif_axis(n.x, n.y, n.z)

        slot = poly.material_index
        animation = animations[slot] if slot < len(animations) else None
        poly_uv_layer = (slot_uv_layers[slot]
                         if slot < len(slot_uv_layers) else uv_layer)

        # A UV layer can exist and still hold nothing: deleting every face of a
        # mesh leaves the layer behind with an empty collection, and indexing it
        # raises IndexError rather than returning zeros. The loop count is the
        # honest test -- the layer is only useful if it covers this mesh's loops.
        if (poly_uv_layer is not None
                and len(poly_uv_layer.data) >= len(mesh.loops)):
            # Converted here, not later: the size belongs to this polygon's own
            # material and `slot` is the only place that is known. One shape can
            # mix a 128x128 wall with a 512x512 floor, so a single size per
            # shape would be wrong for one of them.
            width, height = (slot_sizes[slot]
                             if slot_sizes and slot < len(slot_sizes)
                             else (DEFAULT_UV_PIXELS, DEFAULT_UV_PIXELS))
            loop_uvs = [uv_to_rif_pixels(u, v, width, height)
                        for (u, v) in (tuple(poly_uv_layer.data[li].uv)
                                       for li in poly.loop_indices)]
        else:
            width, height = (slot_sizes[slot]
                             if slot_sizes and slot < len(slot_sizes)
                             else (DEFAULT_UV_PIXELS, DEFAULT_UV_PIXELS))
            loop_uvs = _planar_loop_uvs(verts_int, indices, face_normal,
                                        shape_bounds["min"], shape_bounds["max"],
                                        width, height)

        frame_loop_uvs = [loop_uvs]
        if animation is not None:
            for frame_layer in animation["frame_layers"]:
                frame_loop_uvs.append([
                    uv_to_rif_pixels(u, v, width, height)
                    for (u, v) in (tuple(frame_layer.data[li].uv)
                                   for li in poly.loop_indices)
                ])

        if reverse_winding:
            # After the UVs are read, so both lists turn together: the winding
            # decides which side is the front, and the UVs belong to vertices.
            indices = list(reversed(indices))
            frame_loop_uvs = [list(reversed(frame_uvs))
                              for frame_uvs in frame_loop_uvs]
            loop_uvs = frame_loop_uvs[0]

        if flip_floors:
            heights = [verts_int[index][1] for index in indices]
            up = face_normal[1] > 0.95
            down = face_normal[1] < -0.95

            # The lowest surface can only be a floor (it must face up) and the
            # highest only a ceiling (it must face down). Anything else is left
            # alone: a ledge in the middle of a module is ambiguous, and only the
            # author knows which side the room is on.
            if room_sized and (
                    (down and max(heights) <= floor_level + FLOOR_TOLERANCE_MM)
                    or (up and min(heights) >= ceiling_level - FLOOR_TOLERANCE_MM)):
                indices = list(reversed(indices))
                frame_loop_uvs = [list(reversed(frame_uvs))
                                  for frame_uvs in frame_loop_uvs]
                loop_uvs = frame_loop_uvs[0]
                face_normal = tuple(-value for value in face_normal)

        # A polygon whose slot has no number (a mesh with no material at all)
        # names the first texture in the list, never texture 0.
        bitmap_idx = (slot_bitmaps[slot] if slot < len(slot_bitmaps)
                      else FIRST_BITMAP_INDEX)

        # Three reasons a polygon is written as two or more triangles: it is an
        # n-gon, its material animates (the engine's animation setup writes three
        # UVs per polygon), or it is a QUAD THAT IS NOT FLAT. The last one matters
        # for collision: the engine's plane comes from the stored normal, while
        # "is the point inside the polygon" is answered from the vertices, so a
        # skewed quad reports a plane one of its corners is not on. Retail keeps
        # its quads flat (98.6% of the slanted ones are within 1 mm) and splits
        # the rest, which is exactly what happens here.
        skewed_quad = (len(indices) == 4
                       and _quad_deviation(verts_int, indices) > QUAD_PLANARITY_MM)
        if len(indices) > 4 or (animation is not None
                                and len(indices) == 4):
            triangles = [[indices[0], indices[i], indices[i + 1]]
                         for i in range(1, len(indices) - 1)]
            triangle_uv_frames = [
                [[frame_uvs[0], frame_uvs[i], frame_uvs[i + 1]]
                 for i in range(1, len(indices) - 1)]
                for frame_uvs in frame_loop_uvs
            ]
        elif skewed_quad:
            triangles, _triangle_uvs = _split_quad(
                indices, loop_uvs, verts_int)
            triangle_uv_frames = []
            for frame_uvs in frame_loop_uvs:
                _, split_uvs = _split_quad(indices, frame_uvs, verts_int)
                triangle_uv_frames.append(split_uvs)
        else:
            triangles = [indices]
            triangle_uv_frames = [[frame_uvs]
                                  for frame_uvs in frame_loop_uvs]
        for triangle_number, tri in enumerate(triangles):
            tri_uvs = triangle_uv_frames[0][triangle_number]
            polys.append(_make_poly_record(
                tri, poly_index, bitmap_idx,
                slot_flags[slot] if slot_flags and slot < len(slot_flags)
                else None))
            # The quad's own normal, for every triangle it was split into: the
            # pieces are flat but they belong to one surface, and giving each its
            # own normal made a slightly bent quad shade as a crease.
            poly_normals.append(face_normal)
            uv_lists.append(tri_uvs)
            if animation is not None:
                animated.append({
                    "poly": poly_index,
                    "bitmap": bitmap_idx,
                    "speed": animation["speed"],
                    "flags": animation["flags"],
                    "frames": [
                        # The engine stores the static UV floats and the loader
                        # casts them to int (ProcessUVCoord: `(int)u`). TEXTANIM
                        # is int-only, so it must truncate the same way or exact
                        # half-texel values (e.g. 44.5) round up on some frames
                        # and down on others, changing a frame's width by a pixel.
                        [int(value) for pair in frame_uvs[triangle_number]
                         for value in pair]
                        for frame_uvs in triangle_uv_frames
                    ],
                })
            poly_index += 1

    return verts_int, vert_normals, polys, poly_normals, uv_lists, animated


def _make_poly_record(vert_indices, poly_index, bitmap_idx=FIRST_BITMAP_INDEX,
                      flags=None):
    """Build a polygon record dict, padding vertex list with -1.

    `flags` is `POLY_FLAGS` plus whatever the surface asked for. A lamp's flare
    is one of those bits: `iflag_light_corona` (`shape.h:625`) marks the polygons
    the engine draws as a billboard, and it lives on the polygon rather than the
    shape so one mesh can be part housing and part glow.
    """
    count = len(vert_indices)
    if count < 3 or count > 4:
        raise ValueError(f"Polygon must have 3 or 4 verts, got {count}")
    padded = list(vert_indices) + [-1] * (5 - count)
    colour = ((poly_index & 0xFFFF) << 16) | (bitmap_idx & POLY_BITMAP_MASK)
    return {
        "engine_type": POLY_ENGINE_TYPE,
        "normal_index": poly_index,
        "flags": POLY_FLAGS if flags is None else int(flags),
        "colour": colour,
        "vert_ind": tuple(padded[:5]),
    }


def _compute_bounds(verts_int):
    """Return dict with max=(x,y,z) and min=(x,y,z) int32 tuples."""
    if not verts_int:
        return {"max": (0, 0, 0), "min": (0, 0, 0)}
    xs = [v[0] for v in verts_int]
    ys = [v[1] for v in verts_int]
    zs = [v[2] for v in verts_int]
    return {
        "max": (max(xs), max(ys), max(zs)),
        "min": (min(xs), min(ys), min(zs)),
    }


def _compute_centre(bounds):
    """Return integer midpoint of the axis-aligned bounding box."""
    return tuple(
        (bounds["max"][i] + bounds["min"][i]) // 2
        for i in range(3)
    )


def _compute_radius(verts_int, centre):
    """Return float distance from centre to the farthest vertex."""
    if not verts_int:
        return 0.0
    cx, cy, cz = centre
    return max(
        sqrt((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2)
        for x, y, z in verts_int
    )


def _uv_to_pixels(uv_lists):
    """Convert normalised Blender UVs to RIF texture pixel space."""
    return [
        [uv_to_rif_pixels(u, v) for (u, v) in uvs]
        for uvs in uv_lists
    ]
