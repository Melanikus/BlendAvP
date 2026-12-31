"""Placeable AvP gameplay objects: spawns, NPC generators, navigation.

This module is the **menu skeleton** for the Beta milestone. Every entry can be
placed in the scene and inspected, and each carries the properties the exporter
will eventually write into the RIF. It deliberately contains **no export
logic** — the point is to evaluate whether the menu is convenient to work with
before investing in the writer.

Layout, per the reconnaissance in `context/HANDOFF_S6_F18.md`:

    Add > AvP
      Player Start        single player (AVPSTART) and multiplayer spawns
      NPC Generator       the ten generator types, plus weighted / default
      Navigation          alien waypoints, their links, human patrol paths
      Gameplay            the one global generator data chunk per level

**Category first, then entry.** The first level answers "where does this work",
not "which chunk is it": the alien generator types are split from the
single-player-only ones because a skirmish map can never spawn the latter
(`Objsetup.cpp:2993`).

Menu entries are generated from the `PLACEABLES` table so that every one of them
carries its own descriptive tooltip. Blender takes a menu item's tooltip from
the operator class, so a single parameterised operator would have shown the same
text for every entry — the table exists to avoid exactly that.

`from __future__ import annotations` must NOT be used here: it turns the
property annotations into strings, and Blender registers properties by reading
the annotation value, so the fields would silently never exist. `operators.py`
avoids it for the same reason.
"""
import math
import re
from pathlib import Path

import bpy
from bpy.props import (
    BoolProperty, EnumProperty, IntProperty, PointerProperty, StringProperty,
)

# Marker property: which kind of placeable this object is.
PLACEABLE_PROP = "rif_placeable"

# Legacy marker the export code already looks for when resolving the single
# player start. Kept in sync with operators.py; the new menu entries set it so
# the existing export path keeps finding the spawn without changes.
MARKER_PROP = "rif_marker_type"
PLAYER_START_MARKER = "PLAYER_START"


def is_ai_cluster_module(obj):
    """Return whether `obj` may head or join an AI cluster.

    Used as the `poll` of `rif_ai_master`, so the pointer cannot be aimed at a waypoint
    marker, a door's morph leaf or a fragment piece -- none of which is a module the
    engine could put in `MODULEDT`.

    The three exclusions are the exporter's own rules: a waypoint carries
    `rif_placeable`; a door's first mesh child becomes `SHPMORPH`
    (`builder.py:488-494`); a mesh child of an object with `rif_fragments` becomes a
    piece of `SHPFRAGS` (`builder.py:648`).
    """
    if obj is None or getattr(obj, "type", None) != "MESH":
        return False
    if obj.get(PLACEABLE_PROP) is not None:
        return False
    if getattr(obj, "rif_object_type", "") != "MODULE":
        return False
    if not obj.data.polygons:
        return False
    parent = getattr(obj, "parent", None)
    if parent is not None:
        if getattr(parent, "rif_module_door", False):
            return False
        if getattr(parent, "rif_fragments", False):
            return False
    return True


# Categories, in menu order.
CAT_MODULE = "MODULE"
CAT_PLAYER_START = "PLAYER_START"
CAT_GENERATOR = "GENERATOR"
CAT_NAVIGATION = "NAVIGATION"
CAT_GAMEPLAY = "GAMEPLAY"
CAT_PICKUP = "PICKUP"
CAT_OBJECT = "OBJECT"
CAT_SOUND = "SOUND"
CAT_EFFECTS = "EFFECTS"
CAT_MORPH = "MORPH"

#: The Add > AvP categories, alphabetical by label. The order here is the order
#: the menu draws, so it is kept sorted rather than grouped by what the entries
#: are for: an author looking for "Pickups" scans a list, not a taxonomy.
CATEGORY_LABELS = (
    (CAT_EFFECTS, "Effects"),
    (CAT_GAMEPLAY, "Gameplay"),
    (CAT_GENERATOR, "Generators"),
    (CAT_MODULE, "Modules"),
    (CAT_NAVIGATION, "Navigation"),
    (CAT_OBJECT, "Objects"),
    (CAT_PICKUP, "Pickups"),
    (CAT_PLAYER_START, "Player Start"),
    (CAT_SOUND, "Sound"),
)

# Generator kinds, matching the roles found in retail (`AVPGENER.type` + flags).
KIND_PLAYER_START_SP = "PLAYER_START_SP"
KIND_PLAYER_START_MP = "PLAYER_START_MP"
KIND_NPC = "NPC"
KIND_DEFAULT_ENEMY = "DEFAULT_ENEMY"
KIND_WEIGHTED = "WEIGHTED"
KIND_WAYPOINT = "WAYPOINT"
KIND_PATROL_PATH = "PATROL_PATH"
KIND_GLOBAL_GENERATOR = "GLOBAL_GENERATOR"
# A placed object carrying an AVPSTRAT strategy: not a module.
KIND_PICKUP = "PICKUP"
# Scenery and lights: same strategy 62, same placed-object path, a
# different INANIMATEOBJECT_TYPE.
KIND_OBJECT = "OBJECT"
# A mesh cube with the AvP Object switches preset, so the author starts from
# something that already behaves instead of from a cube with a label.
KIND_SIMPLE_OBJECT = "SIMPLE_OBJECT"
# Shell geometry: a room wound inward, and a door with its module flags on.
KIND_MODULE_ROOM = "MODULE_ROOM"
KIND_MODULE_DOOR = "MODULE_DOOR"
# Presets that make ordinary geometry rather than a placeholder marker.
# They must not carry PLACEABLE_PROP: the AvP Object panel polls on its
# absence, so setting it would hide the panel the author needs.
GEOMETRY_KINDS = (KIND_SIMPLE_OBJECT, KIND_MODULE_ROOM, KIND_MODULE_DOOR)
# Entries that exist so the menu is complete and the shape of the tool is
# visible, but write nothing yet. They are reported as unsupported on
# export rather than dropped in silence.
KIND_PLACEHOLDER = "PLACEHOLDER"
# The far end of an object's track (OBJTRAK2). An empty, not a mesh:
# it marks where movement stops and never reaches the level.
KIND_TRACK_END = "TRACK_END"
# One of the places a "quantum object" may appear (ALTLOCAT). A child of the
# object it belongs to, and never an object of its own in the file: the level
# picks one of these at load and starts the object there instead.
KIND_ALT_LOCATION = "ALT_LOCATION"
KIND_DEATH_VOLUME = "DEATH_VOLUME"
KIND_MISSION_OBJECTIVE = "MISSION_OBJECTIVE"
KIND_AREA_SWITCH = "AREA_SWITCH"
KIND_MULTI_SWITCH = "MULTI_SWITCH"
# The retail LinkSwitch (strategy 61): a virtual gate that fires its one
# target while every linked switch is on.
KIND_LINK_SWITCH = "LINK_SWITCH"
KIND_SELF_DESTRUCT = "SELF_DESTRUCT"
KIND_MESSAGE = "MESSAGE"
KIND_PARTICLE_GENERATOR = "PARTICLE_GENERATOR"
# A SOUNDOB2 emitter, drawn as a wireframe sphere whose size is its range.
KIND_SOUND = "SOUND"

# Empty display type per kind: a generator is a point, a waypoint is a volume.
DISPLAY_BY_KIND = {
    # The single-player start is a point with an orientation: it shares the
    # single-arrow cone of the multiplayer spawn so both player markers read
    # the same in the viewport (the developer asked for one look).
    KIND_PLAYER_START_SP: "CONE",
    KIND_PLAYER_START_MP: "CONE",
    KIND_NPC: "SPHERE",
    KIND_DEFAULT_ENEMY: "SPHERE",
    KIND_WEIGHTED: "SPHERE",
    KIND_WAYPOINT: "CUBE",
    KIND_PATROL_PATH: "CIRCLE",
    KIND_GLOBAL_GENERATOR: "PLAIN_AXES",
    # A sphere reads as "a point in space", which is what the far end of a
    # track is. It has no volume and never reaches the level.
    KIND_TRACK_END: "SPHERE",
    # An alternate location is a point too: the object is what has the volume.
    KIND_ALT_LOCATION: "SPHERE",
}

# The ten `AVPGENER.type` values, with the network eligibility that decides
# which menu group they belong to (`Objsetup.cpp:2993-3034`).
NPC_TYPES = (
    (1, "Alien Drone", "SKIRMISH", "SPHERE"),
    (5, "Predalien", "SKIRMISH", "SPHERE"),
    (8, "Praetorian", "SKIRMISH", "SPHERE"),
    (2, "Predator", "SOLO", "SPHERE"),
    (3, "Facehugger", "SOLO", "SPHERE"),
    (4, "Xenoborg", "SOLO", "SPHERE"),
    (6, "Queen", "SOLO", "CONE"),
    (7, "Marine", "SOLO", "SPHERE"),
    (9, "Sentry Turret", "SOLO", "CONE"),
)

# Race bits, independent of each other (`AVPGENFLAG_AVPGAMEMODE*`).
RACE_MARINE = 0x00000800
RACE_ALIEN = 0x00001000
RACE_PREDATOR = 0x00002000


class RIF_OT_switch_target_add(bpy.types.Operator):
    """Add a target row to the selected switch."""

    bl_idname = "rif.switch_target_add"
    bl_label = "Add target"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        """Append an empty target to the active object's switch."""
        obj = context.active_object
        if obj is None or not hasattr(obj, "rif_placeable"):
            return {"CANCELLED"}
        obj.rif_placeable.switch_targets.add()
        obj.rif_placeable.switch_target_index =             len(obj.rif_placeable.switch_targets) - 1
        return {"FINISHED"}


class RIF_OT_switch_target_remove(bpy.types.Operator):
    """Remove the last target row from the selected switch."""

    bl_idname = "rif.switch_target_remove"
    bl_label = "Remove target"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        """Drop the last target, so the panel and the file stay in step."""
        obj = context.active_object
        if obj is None or not hasattr(obj, "rif_placeable"):
            return {"CANCELLED"}
        targets = obj.rif_placeable.switch_targets
        if not len(targets):
            return {"CANCELLED"}
        targets.remove(len(targets) - 1)
        obj.rif_placeable.switch_target_index = len(targets) - 1
        return {"FINISHED"}


class RIF_ModuleLink(bpy.types.PropertyGroup):
    """One module this module is linked to, by name."""

    target_name: bpy.props.StringProperty(
        name="Module",
        description=(
            "Name of the module to link to. The engine matches on an id "
            "derived from the name, so renaming that object breaks the link"),
        default="")
    # Not on the panel: Convert to AvP Objects fills it from the opened level,
    # and the export writes it back for a list that is As Listed.
    hidden_rows: bpy.props.IntProperty(
        name="Hidden",
        description=(
            "For a door: how many of the rows below it are not drawn while it "
            "is shut. -1 is all of them"),
        default=-1, min=-1)


def _uv_layer_by_name(mesh, name):
    """Return the mesh's UV layer called `name`, or None."""
    if mesh is None or not name:
        return None
    for layer in mesh.uv_layers:
        if layer.name == name:
            return layer
    return None


def _new_animation_uv_layer_name(mesh):
    """Return a free, readable name for a frame's own UV layer."""
    names = {layer.name for layer in mesh.uv_layers}
    number = 1
    while f"RIF_Anim_{number:02d}" in names:
        number += 1
    return f"RIF_Anim_{number:02d}"


def _texture_animation_track(obj, index):
    """Return obj's texture-animation track at `index`, or None."""
    tracks = getattr(obj, "rif_texanims", None)
    if tracks is None or index < 0 or index >= len(tracks):
        return None
    return tracks[index]


def _texture_animation_owner(track, context):
    """Return the object that owns `track`, preferring the active object."""
    candidates = []
    active = getattr(context, "active_object", None)
    if active is not None:
        candidates.append(active)
    candidates.extend(bpy.data.objects)
    for obj in candidates:
        for candidate in getattr(obj, "rif_texanims", ()):
            if candidate.as_pointer() == track.as_pointer():
                return obj
    return None


def _texture_animation_preview_updated(self, context):
    """Select the preview frame's UV layer without touching any UV data."""
    obj = _texture_animation_owner(self, context)
    if obj is None or obj.type != "MESH" or obj.data is None:
        return
    frames = getattr(self, "frames", ())
    index = int(self.preview_frame)
    if index > len(frames):
        # The numeric + on the last frame (count) steps to count + 1; wrap
        # that step to frame 0. Any other overshoot is clamped to the last.
        index = 0 if index == len(frames) + 1 else len(frames)
        self.preview_frame = index
    elif index < 0:
        index = 0
        self.preview_frame = 0
    name = self.base_uv if index == 0 else frames[index - 1].uv_layer
    layer = _uv_layer_by_name(obj.data, name)
    if layer is None:
        return
    obj.data.uv_layers.active = layer
    obj.data.uv_layers.active_render = layer


def _animation_layer_names_in_use(obj, skip_index=-1):
    """Return every UV-layer name a surviving track or frame refers to."""
    used = set()
    for index, track in enumerate(getattr(obj, "rif_texanims", ())):
        if index == skip_index:
            continue
        if getattr(track, "base_uv", ""):
            used.add(track.base_uv)
        for frame in track.frames:
            if getattr(frame, "uv_layer", ""):
                used.add(frame.uv_layer)
    return used


class RIF_OT_anim_track_add(bpy.types.Operator):
    """Start a UV animation track on this object. Pick the material whose triangles will animate and the original Base UV layer."""

    bl_idname = "rif.anim_track_add"
    bl_label = "Add Texture Animation"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        """Add an object-level texture-animation track."""
        obj = context.active_object
        if obj is None or obj.type != "MESH" or obj.data is None:
            self.report({"ERROR"}, "Select a mesh object")
            return {"CANCELLED"}
        mesh = obj.data
        # Preview and Add Frame may have selected a frame's copy as the active
        # editing layer. An existing track already names the original Base UV.
        base_layer = None
        for previous in obj.rif_texanims:
            candidate = _uv_layer_by_name(mesh, previous.base_uv)
            if candidate is not None:
                base_layer = candidate
                break
        if base_layer is None:
            base_layer = mesh.uv_layers.active
        if base_layer is None:
            self.report({"ERROR"}, "The mesh has no UV layer; unwrap it first")
            return {"CANCELLED"}
        material = getattr(obj, "active_material", None)
        if material is None:
            material = next((slot for slot in mesh.materials
                             if slot is not None), None)
        if material is None:
            self.report({"ERROR"}, "This object has no material to animate")
            return {"CANCELLED"}
        if any(getattr(track, "material", None) == material
               for track in obj.rif_texanims):
            self.report({"ERROR"},
                        "This material already has a texture animation on "
                        "this object")
            return {"CANCELLED"}
        track = obj.rif_texanims.add()
        track.material = material
        track.base_uv = base_layer.name
        mesh.uv_layers.active = base_layer
        mesh.uv_layers.active_render = base_layer
        return {"FINISHED"}


class RIF_OT_anim_track_remove(bpy.types.Operator):
    """Remove this track and the UV layers of its frames."""

    bl_idname = "rif.anim_track_remove"
    bl_label = "Remove Texture Animation"
    bl_options = {"REGISTER", "UNDO"}

    track_index: bpy.props.IntProperty(default=-1)

    def execute(self, context):
        """Remove the track and only the UV layers it owns."""
        obj = context.active_object
        track = _texture_animation_track(obj, self.track_index)
        if track is None:
            self.report({"ERROR"}, "No texture animation track to remove")
            return {"CANCELLED"}
        mesh = obj.data
        base_name = track.base_uv
        frame_names = [frame.uv_layer for frame in track.frames
                       if frame.uv_layer]
        obj.rif_texanims.remove(self.track_index)
        still_used = _animation_layer_names_in_use(obj)
        for name in dict.fromkeys(frame_names):
            if name != base_name and name not in still_used:
                layer = _uv_layer_by_name(mesh, name)
                if layer is not None:
                    mesh.uv_layers.remove(layer)
        base_layer = _uv_layer_by_name(mesh, base_name)
        if base_layer is not None:
            mesh.uv_layers.active = base_layer
            mesh.uv_layers.active_render = base_layer
        return {"FINISHED"}


class RIF_OT_anim_frame_add(bpy.types.Operator):
    """Add the next frame as a copy of the previous frame's UV layer, then select it for editing."""

    bl_idname = "rif.anim_frame_add"
    bl_label = "Add Frame"
    bl_options = {"REGISTER", "UNDO"}

    track_index: bpy.props.IntProperty(default=-1)

    def execute(self, context):
        """Copy the previous frame's UV layer into a new editable layer."""
        obj = context.active_object
        track = _texture_animation_track(obj, self.track_index)
        if track is None:
            self.report({"ERROR"}, "No texture animation track to add to")
            return {"CANCELLED"}
        mesh = obj.data
        previous_name = (track.frames[-1].uv_layer if track.frames
                         else track.base_uv)
        name = _new_animation_uv_layer_name(mesh)
        if getattr(obj, "mode", "") == "EDIT":
            # In Edit Mode mesh.uv_layers[].data is empty: the live corners are
            # in the edit-mode bmesh until the edit is flushed. Copy through
            # bmesh instead of from the zero-length mesh-level array.
            import bmesh
            bm = bmesh.from_edit_mesh(mesh)
            previous_layer = bm.loops.layers.uv.get(previous_name)
            if previous_layer is None:
                self.report({"ERROR"},
                            f"The UV layer to copy is missing: "
                            f"{previous_name!r}")
                return {"CANCELLED"}
            mesh.uv_layers.new(name=name)
            bm = bmesh.from_edit_mesh(mesh)
            previous_layer = bm.loops.layers.uv.get(previous_name)
            layer = bm.loops.layers.uv.get(name)
            if previous_layer is None or layer is None:
                self.report({"ERROR"},
                            f"The UV layer to copy is missing: "
                            f"{previous_name!r}")
                return {"CANCELLED"}
            for face in bm.faces:
                for loop in face.loops:
                    loop[layer].uv = loop[previous_layer].uv.copy()
            bmesh.update_edit_mesh(mesh)
            # `layer` above is the bmesh layer handle; selecting a layer needs
            # the RNA MeshUVLoopLayer of the same name.
            layer = _uv_layer_by_name(mesh, name)
        else:
            previous = _uv_layer_by_name(mesh, previous_name)
            if previous is None or len(previous.data) < len(mesh.loops):
                self.report({"ERROR"},
                            f"The UV layer to copy is missing: "
                            f"{previous_name!r}")
                return {"CANCELLED"}
            values = [0.0] * (2 * len(mesh.loops))
            previous.data.foreach_get("uv", values)
            layer = mesh.uv_layers.new(name=name)
            layer.data.foreach_set("uv", values)
        frame = track.frames.add()
        frame.uv_layer = name
        track.preview_frame = len(track.frames)
        mesh.uv_layers.active = layer
        mesh.uv_layers.active_render = layer
        return {"FINISHED"}


class RIF_OT_anim_frame_remove(bpy.types.Operator):
    """Delete this frame and the UV layer that belongs to it. The Base UV layer is never removed."""

    bl_idname = "rif.anim_frame_remove"
    bl_label = "Remove Frame"
    bl_options = {"REGISTER", "UNDO"}

    track_index: bpy.props.IntProperty(default=-1)
    frame_index: bpy.props.IntProperty(default=-1)

    def execute(self, context):
        """Remove a frame (the last one by default) and its own UV layer."""
        obj = context.active_object
        track = _texture_animation_track(obj, self.track_index)
        if track is None or not track.frames:
            self.report({"ERROR"}, "There is no frame to remove")
            return {"CANCELLED"}
        count = len(track.frames)
        index = int(self.frame_index)
        if index < 0 or index >= count:
            index = count - 1
        layer_name = track.frames[index].uv_layer
        track.frames.remove(index)
        track.preview_frame = min(int(track.preview_frame), len(track.frames))
        mesh = obj.data
        still_used = _animation_layer_names_in_use(obj)
        if (layer_name and layer_name != track.base_uv
                and layer_name not in still_used):
            layer = _uv_layer_by_name(mesh, layer_name)
            if layer is not None:
                mesh.uv_layers.remove(layer)
        _texture_animation_preview_updated(track, context)
        return {"FINISHED"}


class RIF_OT_anim_migrate_legacy(bpy.types.Operator):
    """Create object-level texture animations from the old material data, copying the original UV layers."""

    bl_idname = "rif.anim_migrate_legacy"
    bl_label = "Convert Old Texture Animations"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        """Convert every old material animation used in this scene."""
        jobs = []
        for obj in context.scene.objects:
            mesh = getattr(obj, "data", None)
            if obj.type != "MESH" or mesh is None:
                continue
            if not hasattr(obj, "rif_texanims"):
                continue
            seen = set()
            for material in mesh.materials:
                if material is None or material.name in seen:
                    continue
                seen.add(material.name)
                frames = getattr(material, "rif_anim_frames", None)
                if not frames:
                    continue
                if any(getattr(track, "material", None) == material
                       for track in obj.rif_texanims):
                    continue
                jobs.append((obj, material, list(frames)))
        if not jobs:
            self.report({"INFO"}, "No old material texture animations to convert")
            return {"FINISHED"}

        for obj, material, frames in jobs:
            mesh = obj.data
            if mesh.uv_layers.active is None:
                self.report({"ERROR"},
                            f"{obj.name!r}: no UV layer to use as Base UV")
                return {"CANCELLED"}
            if len(frames) < 2:
                self.report({"ERROR"},
                            f"{material.name!r} has fewer than two frames; "
                            "it is not an animation")
                return {"CANCELLED"}
            slots = {index for index, slot in enumerate(mesh.materials)
                     if slot == material}
            for polygon in mesh.polygons:
                if polygon.material_index in slots and len(polygon.vertices) != 3:
                    self.report(
                        {"ERROR"},
                        f"{obj.name!r}: old animation {material.name!r} "
                        "uses a quad or n-gon. Convert needs triangles so the "
                        "result can stay byte-identical")
                    return {"CANCELLED"}

        converted = []
        for obj, material, frames in jobs:
            mesh = obj.data
            base_layer = mesh.uv_layers.active
            base_name = base_layer.name
            base_uvs = [tuple(entry.uv) for entry in base_layer.data]
            slots = {index for index, slot in enumerate(mesh.materials)
                     if slot == material}
            track = obj.rif_texanims.add()
            track.material = material
            track.base_uv = base_name
            track.speed_fps = float(getattr(material, "rif_anim_speed", 2.0))
            track.uv_interpolation = bool(
                getattr(material, "rif_anim_smooth", False))
            track.loop = not bool(getattr(material, "rif_anim_stop", False))
            for frame_number in range(1, len(frames)):
                delta = [float(frames[frame_number].uv[index])
                         - float(frames[0].uv[index]) for index in range(6)]
                values = [value for pair in base_uvs for value in pair]
                for polygon in mesh.polygons:
                    if polygon.material_index not in slots:
                        continue
                    for corner, loop_index in enumerate(polygon.loop_indices):
                        u, v = base_uvs[loop_index]
                        values[2 * loop_index] = u + delta[2 * corner]
                        values[2 * loop_index + 1] = v + delta[2 * corner + 1]
                name = _new_animation_uv_layer_name(mesh)
                layer = mesh.uv_layers.new(name=name)
                layer.data.foreach_set("uv", values)
                frame = track.frames.add()
                frame.uv_layer = name
            mesh.uv_layers.active = mesh.uv_layers.get(base_name)
            mesh.uv_layers.active_render = mesh.uv_layers.get(base_name)
            converted.append(material)

        for material in dict.fromkeys(converted):
            frames = getattr(material, "rif_anim_frames", None)
            if frames:
                frames.clear()
        self.report({"INFO"},
                    f"Converted {len(jobs)} old texture animation(s)")
        return {"FINISHED"}


class RIF_OT_module_link_add(bpy.types.Operator):
    """Append an empty link row to the active module."""

    bl_idname = "rif.module_link_add"
    bl_label = "Add link"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        """Add one row and leave the cursor on it."""
        obj = context.active_object
        if obj is None or not hasattr(obj, "rif_module_links"):
            return {"CANCELLED"}
        obj.rif_module_links.add()
        return {"FINISHED"}


class RIF_OT_module_link_remove(bpy.types.Operator):
    """Drop the last link row from the active module."""

    bl_idname = "rif.module_link_remove"
    bl_label = "Remove link"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        """Remove the last row, so the panel and the file stay in step."""
        obj = context.active_object
        if obj is None or not hasattr(obj, "rif_module_links"):
            return {"CANCELLED"}
        links = obj.rif_module_links
        if not len(links):
            return {"CANCELLED"}
        links.remove(len(links) - 1)
        return {"FINISHED"}


class RIF_OT_module_link_auto(bpy.types.Operator):
    """Fill the link list from the modules whose boxes touch this one.

    The neighbour source is geometry, the way inteng gets one from a visibility
    pass (`autolink_pass.h`): it only looks at what can be reached, not at every
    module in the level. Here that is a box test rather than a render, so a module
    behind a wall but touching it will be linked as well.

    A pair counts as adjacent when their world boxes overlap on at least two axes
    and are no further apart than `TOLERANCE` on the third -- an opening, not a
    corner. Names already in the list are left alone, and existing rows keep their
    order, so the button can be pressed again after adding a module.
    """

    bl_idname = "rif.module_link_auto"
    bl_label = "Auto"
    bl_options = {"REGISTER", "UNDO"}

    #: How far apart two boxes may be on the contact axis and still touch, in metres.
    TOLERANCE = 0.05

    def execute(self, context):
        """Append one row per adjacent module and report what was found."""
        from .operators import _is_module, _prune_stale_links, _world_box

        obj = context.active_object
        if obj is None or not hasattr(obj, "rif_module_links"):
            return {"CANCELLED"}

        # Auto is also the "tidy my list" button: a renamed or deleted module
        # leaves a row that names nothing, and the engine drops it silently.
        valid = {other.name for other in context.scene.objects
                 if _is_module(other)}
        removed = _prune_stale_links([obj], valid)
        box = _world_box(obj)
        if box is None:
            self.report({"WARNING"}, "This module has no geometry to measure")
            return {"CANCELLED"}

        low, high = box
        known = {link.target_name for link in obj.rif_module_links}
        found = []
        for other in context.scene.objects:
            if other is obj or other.name in known:
                continue
            # One definition of "is a module", shared with Link Modules: a
            # marker's mesh is a cube or a sphere, and its `rif_object_type`
            # keeps the default "MODULE", so the type alone is not enough.
            if not _is_module(other):
                continue
            other_box = _world_box(other)
            if other_box is None:
                continue
            o_low, o_high = other_box
            gaps = [min(high[a], o_high[a]) - max(low[a], o_low[a])
                    for a in range(3)]
            # A corner touch gives an overlap on one axis only; an opening gives
            # two, because the modules face each other across the contact axis.
            if sum(1 for gap in gaps if gap > 0.0) < 2:
                continue
            if any(gap < -self.TOLERANCE for gap in gaps):
                continue
            found.append(other.name)

        for name in sorted(found):
            link = obj.rif_module_links.add()
            link.target_name = name
        if found:
            message = f"Linked {len(found)} adjacent module(s)"
        else:
            message = "No adjacent module found"
        if removed:
            message += f", removed {removed} stale link(s)"
        self.report({"INFO"}, message)
        return {"FINISHED"}


class RIF_SwitchTarget(bpy.types.PropertyGroup):
    """One object a switch sends to, named the way the artist named it."""

    target_name: bpy.props.StringProperty(
        name="Object",
        description=(
            "Name of the virtual object to send to -- a kill volume, a mission "
            "objective, another switch. It is the Blender object's name, and "
            "renaming that object breaks this link, because the engine matches "
            "on an id derived from the name"),
        default="")
    # `request` is `(code << 1) | on`. The code is read by the target's own
    # handler, and three kinds of target read it: a mission objective takes a
    # bitmask, a message takes 1 to arm and 2 to arm and show, and a track takes
    # 0, 1 and 2 for start, forward and backward. A death volume and the
    # self destruct ignore it and only look at the on bit.
    target_request: bpy.props.EnumProperty(
        name="Message",
        description=(
            "What to send. 'on' and 'off' are the whole vocabulary for a kill "
            "volume; the numbered codes mean something to a mission objective, "
            "a message or a track, and are ignored by a kill volume. The same "
            "code can mean different things depending on what it is sent to"),
        items=[
            ("1", "on", "Send on. Completes a mission objective, arms a kill "
                        "volume or the self destruct, plays a sound"),
            ("0", "off", "Send off. Disarms, or stops what was running"),
            ("3", "on, code 1",
             "Mission objective: make the objective visible. Message: arm it "
             "without showing it. Track: start forwards"),
            ("5", "on, code 2",
             "Mission objective: make it possible. Message: arm it AND show "
             "the text or the cutscene. Track: start backwards"),
            ("2", "off, code 1",
             "Off, with code 1: a mission objective stops being visible, a "
             "message stops being armed"),
            ("4", "off, code 2", "Off, with code 2"),
            ("13", "on, code 6",
             "On, with code 6. A mission objective becomes possible but is not "
             "completed -- send another on to complete it; a placed lamp "
             "switches to strobe, and other targets behave as with code 0"),
            ("12", "off, code 6",
             "Off, with code 6. A mission objective and a placed lamp ignore it; "
             "other targets treat it like plain off"),
            ("17", "on, code 8",
             "On, with code 8. A placed lamp switches to flicker mode; "
             "switches, kill volumes and self destructions ignore the code, "
             "and a track does not start"),
            ("16", "off, code 8",
             "Off, with code 8. A placed lamp ignores this request -- a code "
             "only changes the light's type, and only when it is turned on; "
             "other targets treat it like plain off"),
        ],
        default="1")


# The four emitter types and the numbers retail uses most for each, from a census
# of all 570 generators in the 63 shipped levels read in the on-disk field order
# (type, flags, time, probability, speed, quantity). Spark uses time and
# probability only -- its speed and quantity are 0 in every one of its 272
# records. Steam, black smoke and flame use speed and quantity only -- their time
# and probability are 0 in every record.
#: Emission settings and the sound each type usually carries. The sound column
#: is the combination retail uses most for that type: sparks are a one-shot
#: crackle, steam a loop with no pitch shift, smoke the same loop pitched down,
#: and fire a low roar.
PARGEN_DEFAULTS = {
    "0": {"frequency": 2.0, "probability": 80, "rate": 0, "speed": 0.0,
          "sound": "sparks.wav", "inner": 5.0, "outer": 15.0,
          "volume": 127, "pitch": 0, "loop": False},
    "1": {"frequency": 0.0, "probability": 0, "rate": 50, "speed": 4.0,
          "sound": "edsteam.wav", "inner": 5.555, "outer": 16.666,
          "volume": 127, "pitch": 0, "loop": True},
    "2": {"frequency": 0.0, "probability": 0, "rate": 100, "speed": 4.0,
          "sound": "edsteam.wav", "inner": 5.0, "outer": 20.0,
          "volume": 63, "pitch": -640, "loop": True},
    "3": {"frequency": 0.0, "probability": 0, "rate": 50, "speed": 10.0,
          "sound": "fireroar.wav", "inner": 5.0, "outer": 30.0,
          "volume": 127, "pitch": 0, "loop": True},
}


def _apply_particle_defaults(settings, _context):
    """Write the emission numbers the chosen type usually carries.

    Spark takes its interval from Frequency and its chance from Probability; the
    other three take the interval from Rate and the speed from Speed, and ignore
    the other two. All four fields are set so that a type switch does not leave a
    number that belongs to the previous type behind.
    """
    chosen = PARGEN_DEFAULTS.get(settings.particle_type)
    if not chosen:
        return
    settings.particle_frequency = chosen["frequency"]
    settings.particle_probability = chosen["probability"]
    settings.particle_quantity = chosen["rate"]
    settings.particle_speed = chosen["speed"]

    # The sound slot is an enum over the level's Sound Directory, so a name the
    # directory does not carry cannot be assigned: the assignment raises and the
    # emitter would keep whatever it had. Leaving it empty is the honest answer.
    from . import sounds

    try:
        settings.particle_sound = chosen["sound"]
    except TypeError:
        settings.particle_sound = sounds.NONE_CHOICE
        return
    settings.particle_sound_outer = chosen["outer"]
    # The table keeps the retail distances in metres; the panel's Inner is a
    # fraction of Outer so it cannot describe a full-volume radius past the
    # falloff edge.
    settings.particle_sound_inner = (float(chosen["inner"]) /
                                      float(chosen["outer"])
                                      if chosen["outer"] else 0.0)
    settings.particle_sound_volume = chosen["volume"]
    settings.particle_sound_pitch = chosen["pitch"]
    settings.particle_sound_loop = chosen["loop"]


def _pickup_variant_items(self, context):
    """Return the variant list for whichever pickup category this is.

    Blender calls this on every draw, so the list follows the category without
    anything having to be reset by hand.
    """
    variants = PICKUP_VARIANTS.get(self.pickup_type)
    if not variants:
        return [("0", "- none -", "This category has one variant")]
    return [(str(number), label, "") for number, label in variants]


#: The weapon codes each of the three type 7 entries may use, split the way
#: `NPCSETUP.CPP:419` splits them, because that is what decides the model: the
#: military codes load `hnpcmarine.RIF`, every other code `hnpc_civvie.RIF`.
#: The aliases (31, 32 to the shotgun, 41 and 91 to the pistol) are left out.
#: Film numbers found in the game's `FMVs` folder, refreshed by the panel. It is
#: module state rather than a property so the enum can see it without Blender
#: having to store a copy: the files are the authority, and a level built on a
#: machine without the game simply offers nothing.
FILM_NUMBERS = []


#: Cache for the film catalogue: the key it was built for, the numbers and the names.
_FILM_CACHE = {"key": None, "numbers": [], "names": {}}


def _stamp(path):
    """Return `(mtime_ns, size)` for `path`, or None when it is not there."""
    try:
        info = path.stat()
    except OSError:
        return None
    return (info.st_mtime_ns, info.st_size)


def _film_catalog(game_directory):
    """Return `(numbers, names)` for the game's films, cached on the file stamps.

    The panel draws on every redraw, so this must not touch the disk beyond two `stat`
    calls: reading and decompressing `language.txt` took 241 ms, which is what made the
    message object feel slow. Keying on the mtimes still notices a reinstalled game.
    """
    if not game_directory:
        FILM_NUMBERS.clear()
        _FILM_CACHE.update(key=None, numbers=[], names={})
        return [], {}

    folder = Path(game_directory) / "FMVs"
    language = Path(game_directory) / "language.txt"
    key = (game_directory, _stamp(folder), _stamp(language))
    if _FILM_CACHE["key"] == key:
        return _FILM_CACHE["numbers"], _FILM_CACHE["names"]

    numbers = _read_film_numbers(folder)
    names = _read_film_names(language)
    _FILM_CACHE.update(key=key, numbers=numbers, names=names)
    FILM_NUMBERS[:] = numbers
    return numbers, names


def _read_film_numbers(folder):
    """Return the sorted film numbers found in `folder`."""
    if not folder.is_dir():
        return []
    pattern = re.compile(r"^message(\d+)\.smk$", re.IGNORECASE)
    numbers = []
    for path in folder.iterdir():
        if not path.is_file():
            continue
        match = pattern.match(path.name)
        if match:
            numbers.append(int(match.group(1)))
    numbers.sort()
    return numbers


def _scan_films(game_directory):
    """Fill `FILM_NUMBERS` from the game's FMVs folder and return how many.

    The films are `FMVs/message<N>.smk`, and the number is also the text index,
    so a film without its entry in the game's own text shows a blank line. The
    scan is deliberately forgiving: no folder, no game, or no files leaves the
    list empty rather than raising, because the field still accepts a number
    typed by hand.
    """
    return len(_film_catalog(game_directory)[0])


def _game_directory(context):
    """Return the add-on's Game Directory, or an empty string."""
    try:
        preferences = context.preferences.addons[__package__].preferences
    except (KeyError, AttributeError):
        return ""
    return (getattr(preferences, "game_directory", "") or "").strip()


def _film_numbers_hint(limit=12):
    """Return the first `limit` film numbers, for the panel's one-line hint."""
    return FILM_NUMBERS[:limit]


def _scan_film_names(game_directory):
    """Return {number: "Level - text"} for the game's own message strings, cached.

    The numbering is the order of the quoted entries, which is what the
    `TEXTSTRING_LEVELMSG_001` tags say, so entry 1 is the first quoted line. The
    level comment above each entry is the part worth showing: it says which
    story beat a film belongs to, which a bare number cannot.
    """
    return _film_catalog(game_directory)[1]


def _message_text(game_directory, number):
    """Return the game's text for a Message number, or None when it is not known.

    The same table the film names come from: entry `number` of language.txt is
    what the engine prints for `message_string` (1-based, 1..449).  The lookup is
    against the cached catalogue, so a redraw costs no disk read or decode.
    """
    if not game_directory:
        return None
    return _scan_film_names(game_directory).get(int(number))


def _read_film_names(source):
    """Return {number: "Level - text"} parsed from the game's text table."""
    names = {}
    if not source.is_file():
        return names
    try:
        from .tools.rif_dump import decompress_rebcrif1, is_rebcrif1

        raw = source.read_bytes()
        text = (decompress_rebcrif1(raw) if is_rebcrif1(raw) else raw)
        lines = text.decode("latin-1").splitlines()
    except (OSError, ValueError, UnicodeDecodeError):
        return names

    number = 0
    level = ""
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("#") and "TEXTSTRING" in stripped:
            # A new entry: the next comment above the text is the level.
            level = ""
            continue
        if stripped.startswith("#") and level == "":
            level = stripped.lstrip("#").strip()
            continue
        if stripped.startswith('"') and stripped.endswith('"'):
            number += 1
            quote = stripped.strip('"')
            names[number] = f"{level} - {quote}" if level else quote
            level = ""
    return names


def _film_items(self=None, context=None):
    """Return the film choices, the empty one first.

    A message without a film must keep working, so index 0 is always offered.
    The rest come from `FMVs/message<N>.smk`; a number whose file is missing
    makes `StartTriggerPlotFMV` return without a word (`smacker.c:273`).
    """
    items = [("0", "None", "No film: the message only prints its text")]
    for number in FILM_NUMBERS:
        items.append((str(number), f"message{number}.smk",
                      f"Plays FMVs/message{number}.smk on every FMV screen "
                      f"in the level at once"))
    return items


class RIF_PlaceableSettings(bpy.types.PropertyGroup):
    """Per-object settings for a placed AvP gameplay object."""

    kind: bpy.props.StringProperty(
        name="Kind",
        description="Which AvP chunk this object becomes on export",
        default=KIND_NPC,
    )
    npc_type: bpy.props.EnumProperty(
        name="NPC Type",
        description=(
            "AVPGENER.type: which creature this entry places. Drone, Predalien "
            "and Praetorian also work in skirmish and co-op; the rest are "
            "single player only and are silently skipped in a network game"
        ),
        items=lambda self, context: _npc_type_items(self),
    )
    sound_wav: bpy.props.EnumProperty(
        name="Sound",
        description=(
            "File played by this emitter, from the game's own library. The "
            "list is ordered so the sounds retail uses most are first; type to "
            "filter it"),
        # Deferred: the callback is defined below this class.
        items=lambda self, context: _sound_items(self, context))
    sound_inner_fraction: bpy.props.FloatProperty(
        name="Inner",
        description=(
            "How much of the sphere is at full volume, as a fraction of its "
            "radius: 0.25 means the nearest quarter is loud and it fades to "
            "silence by the edge. Cannot exceed the radius, which is what the "
            "engine expects"),
        default=0.25, min=0.0, max=1.0, subtype="FACTOR")
    sound_volume: bpy.props.IntProperty(
        name="Volume", description="max_volume, 0 to 127",
        default=127, min=0, max=127)
    sound_pitch: bpy.props.IntProperty(
        name="Pitch",
        description=(
            "Pitch shift in 1/1536ths of an octave: 128 units is one semitone"),
        default=0, min=-100000, max=100000)
    sound_autoplay: bpy.props.BoolProperty(
        name="Autoplay",
        description=(
            "Start playing as soon as the level loads. Off leaves the emitter "
            "silent until a switch turns it on"),
        default=True)
    sound_loop: bpy.props.BoolProperty(
        name="Loop",
        description="Repeat while the player is within range",
        default=True)
    mission: bpy.props.EnumProperty(
        name="Mission",
        description=(
            "What the creatures this generator produces spend their time "
            "doing. Objsetup.cpp:2464 switches on this value. 'Patrol route' is "
            "the only one that needs a route, and the creature will not leave "
            "it"),
        items=[
            ("0", "Default", "Leave the creature's own behaviour alone"),
            ("1", "Wander", "Roam the level"),
            ("2", "Guard", "Hold position"),
            ("3", "Non-combatant", "Civilians: flee rather than fight"),
            ("4", "Local guard", "Guard a small area"),
            ("5", "Patrol route", "Walk a patrol route, back and forth"),
        ],
        default="0")
    patrol_path: bpy.props.EnumProperty(
        name="Route",
        description=(
            "The patrol route to walk. Only used when Mission is 'Patrol "
            "route'. Every point of the route has to lie inside a module, and "
            "this generator has to stand in one of them, or the engine reports "
            "'Error setting up path' and asserts"),
        items=lambda self, context: _patrol_items(self, context))
    # Not drawn in the panel: retail leaves Description Text and Order at 0 in
    # all 31 objectives, and a goal that ends the level never gets to show
    # Complete Text (the statistics screen takes the same frame). The properties
    # stay so old scenes keep exporting whatever they hold.
    objective_description: bpy.props.IntProperty(
        name="Description Text",
        description=(
            "Index into the game's own english.txt, 1-based. 0 means blank, "
            "which is what every retail level uses -- the level's text comes "
            "from its mission file, not from the level"),
        default=0, min=0, max=449)
    objective_complete: bpy.props.IntProperty(
        name="Complete Text",
        description=(
            "Index into english.txt for the completion message; 0 is blank. A "
            "goal that ends the level takes the statistics screen in the same "
            "frame, so the text is never seen -- use a Text Message and a "
            "delayed switch for the goal"),
        default=0, min=0, max=449)
    objective_possible: bpy.props.BoolProperty(
        name="Possible",
        description=(
            "Allow the goal to be completed from the start. With this off the "
            "goal ignores requests until a switch sends it MakePossible "
            "(on, code 6); a plain on then completes it"),
        default=True)
    objective_order: bpy.props.IntProperty(
        name="Order",
        description=(
            "Objectives are sorted by this and the first is used, so with one "
            "objective it does nothing. Retail leaves every one at 0"),
        default=0, min=0, max=1000)
    switch_mode: bpy.props.EnumProperty(
        name="Mode",
        description=(
            "How the switch responds to being triggered. Wait turns it on and leaves "
            "it on, Toggle flips it, and the other three count and use the Duration "
            "below. A Multi or Area Switch is invisible and has nothing to press, so "
            "this is the only place where the autoexec delay -- a timer that starts "
            "with the level -- makes sense"),
        items=[("1", "Wait",
                "Turn on and stay on when triggered, one shot until something sends "
                "it off"),
               ("2", "Toggle",
                "Flip on every request, so the next trigger sends the opposite state"),
               ("0", "Timer",
                "Send on at once, then off when Time runs out: a pulse rather than a "
                "switch"),
               ("4", "Time Delay",
                "Wait Time, then send once. An off request during the countdown "
                "cancels it and sends nothing"),
               ("5", "Time Delay (Autoexec)",
                "The same as Time Delay, but the countdown starts with the level, so "
                "nothing has to trigger it: how a level opens with a message or "
                "starts its machinery")],
        default="1")
    switch_time: bpy.props.FloatProperty(
        name="Duration (s)",
        description=(
            "How long the time-based modes count for, in seconds. Ignored by Wait "
            "and Toggle"),
        default=2.0, min=0.0, max=600.0)
    switch_rest_on: bpy.props.BoolProperty(
        name="Starts On",
        description=(
            "Starts the level with this switch already on (the game's RestState). "
            "Its targets get no 'on' message at load -- only switches that read "
            "its state see it. In Wait, Timer and Time Delay a switch that is "
            "already on ignores the first request: useful as an always-true "
            "condition, but an Area Switch would never react to its volume -- "
            "use Toggle or Time Delay (Autoexec) for that"),
        default=False)
    switch_targets: bpy.props.CollectionProperty(type=RIF_SwitchTarget)
    switch_target_index: bpy.props.IntProperty(default=-1)
    self_destruct_timer: bpy.props.IntProperty(
        name="Countdown (s)",
        description=(
            "Seconds from being armed to the level going up. Retail's five use "
            "0, 62 and 70, so 0 is a legal value and means it fires at once"),
        default=70, min=0, max=100000)
    message_string: bpy.props.IntProperty(
        name="Text Number",
        description=(
            "Index into the game's own english.txt, counting from the level "
            "messages, 1-based. The engine insists on 1 to 449, so 0 is not a "
            "blank message here the way it is for a mission objective -- it is "
            "an assertion. The game's text file lists what each number says"),
        default=1, min=1, max=449)
    message_shown_at_start: bpy.props.BoolProperty(
        name="Armed at Start",
        description=(
            "Whether the message starts active. This does NOT display it: a "
            "message has no per-frame behaviour at all (it appears in "
            "BH_TYPES.C only at init and in the request dispatch), so a switch "
            "has to send it code 2 to show it. What this decides is whether a "
            "switch using the plain code 0 will show it -- that branch tests "
            "active && state, and with this off the message stays silent"),
        default=False)
    particle_type: bpy.props.EnumProperty(
        name="Type",
        description=(
            "The four emitter types, in the engine's own order -- which is not "
            "the obvious one. Spark and Flame light the room as well"),
        items=[("0", "Spark", "Sparks, fifteen at a time, and a flash of light"),
               ("1", "Steam", "Steam, no light"),
               ("2", "Black smoke", "Black smoke, no light"),
               ("3", "Flame", "A flame that lights the room")],
        default="0",
        update=_apply_particle_defaults)
    particle_frequency: bpy.props.FloatProperty(
        name="Frequency (s)",
        description=(
            "Seconds between emissions. SPARK ONLY: the other three take their "
            "interval from Quantity instead, and ignore this"),
        default=2.0, min=0.0, max=600.0)
    particle_quantity: bpy.props.IntProperty(
        name="Rate",
        description=(
            "How many particles per second, for Steam, Black smoke and Flame. "
            "The engine divides the frame by it, so it is a rate and not a "
            "count: a bigger number means MORE particles, and 0 is treated as "
            "1, which is one a second. Spark ignores it and uses Frequency"),
        default=0, min=0, max=65535)
    particle_probability: bpy.props.IntProperty(
        name="Probability (%)",
        description=(
            "Chance of a burst being emitted, 0 to 100. Spark only: the other "
            "three types ignore it"),
        default=80, min=0, max=100)
    particle_speed: bpy.props.FloatProperty(
        name="Speed (m/s)",
        description=(
            "How fast the particles leave. At 0 they stay at the emitter and "
            "pile up on top of each other, which looks like a single particle "
            "however many are being made. Steam, black smoke and flame use it; "
            "a spark has its own random velocity"),
        default=0.0, min=0.0, max=600.0)
    particle_active: bpy.props.BoolProperty(
        name="Active",
        description=(
            "Emit from the start. With this off the emitter waits until a "
            "switch turns it on"),
        default=True)
    particle_sound: bpy.props.EnumProperty(
        name="Sound",
        description=(
            "A sound from the level's Sound Directory. 444 of the game's 570 "
            "emitters have one; '(none)' is a silent emitter. The list is the "
            "same one the Sound object offers, so a file that a placed sound "
            "can play is a file an emitter can play"),
        items=lambda self, context: _sound_items(self, context))
    particle_sound_inner: bpy.props.FloatProperty(
        name="Inner",
        description=(
            "How much of Outer is at full volume, as a fraction: 0.25 means "
            "the nearest quarter is loud and it fades to silence at Outer. "
            "0 is full volume all the way out; 1 never starts fading"),
        default=0.0, min=0.0, max=1.0, subtype="FACTOR")
    particle_sound_outer: bpy.props.FloatProperty(
        name="Outer (m)",
        description=(
            "Distance at which it falls silent. Retail is consistent here: "
            "18.75 m for every emitter in the game"),
        default=18.75, min=0.0, max=600.0)
    particle_sound_loop: bpy.props.BoolProperty(
        name="Loop",
        description=(
            "Repeat while the emitter runs. Steam, fans and lifts loop; a "
            "switch does not"),
        default=True)
    particle_sound_volume: bpy.props.IntProperty(
        name="Volume",
        description="Loudness index, 0 to 127",
        default=127, min=0, max=127)
    particle_sound_pitch: bpy.props.IntProperty(
        name="Pitch",
        description=(
            "Pitch shift in 1/1536ths of an octave: 128 units is one semitone"),
        default=0, min=-6144, max=6144)
    mix_pulse_marine: bpy.props.IntProperty(
        name="Pulse Rifle",
        description=(
            "Relative chance of a marine with this weapon. The engine rolls "
            "against the sum of all fifteen weights, so only the proportions "
            "matter -- 1 and 2 behave like 10 and 20"),
        default=0, min=0, max=1000)
    mix_flame_marine: bpy.props.IntProperty(
        name="Flamethrower",
        description=(
            "Relative chance of a marine with this weapon. The engine rolls "
            "against the sum of all fifteen weights, so only the proportions "
            "matter -- 1 and 2 behave like 10 and 20"),
        default=0, min=0, max=1000)
    mix_smart_marine: bpy.props.IntProperty(
        name="Smartgun",
        description=(
            "Relative chance of a marine with this weapon. The engine rolls "
            "against the sum of all fifteen weights, so only the proportions "
            "matter -- 1 and 2 behave like 10 and 20"),
        default=0, min=0, max=1000)
    mix_sadar_marine: bpy.props.IntProperty(
        name="SADAR",
        description=(
            "Relative chance of a marine with this weapon. The engine rolls "
            "against the sum of all fifteen weights, so only the proportions "
            "matter -- 1 and 2 behave like 10 and 20"),
        default=0, min=0, max=1000)
    mix_grenade_marine: bpy.props.IntProperty(
        name="Grenade Launcher",
        description=(
            "Relative chance of a marine with this weapon. The engine rolls "
            "against the sum of all fifteen weights, so only the proportions "
            "matter -- 1 and 2 behave like 10 and 20"),
        default=0, min=0, max=1000)
    mix_minigun_marine: bpy.props.IntProperty(
        name="Minigun",
        description=(
            "Relative chance of a marine with this weapon. The engine rolls "
            "against the sum of all fifteen weights, so only the proportions "
            "matter -- 1 and 2 behave like 10 and 20"),
        default=0, min=0, max=1000)
    mix_pistol_marine: bpy.props.IntProperty(
        name="Pistol",
        description=(
            "Relative chance of a marine with this weapon. The engine rolls "
            "against the sum of all fifteen weights, so only the proportions "
            "matter -- 1 and 2 behave like 10 and 20"),
        default=0, min=0, max=1000)
    mix_shotgun_civilian: bpy.props.IntProperty(
        name="Shotgun",
        description=(
            "Relative chance of a civilian with this weapon. The engine rolls "
            "against the sum of all fifteen weights, so only the proportions "
            "matter -- 1 and 2 behave like 10 and 20"),
        default=0, min=0, max=1000)
    mix_pistol_civilian: bpy.props.IntProperty(
        name="Pistol",
        description=(
            "Relative chance of a civilian with this weapon. The engine rolls "
            "against the sum of all fifteen weights, so only the proportions "
            "matter -- 1 and 2 behave like 10 and 20"),
        default=0, min=0, max=1000)
    mix_flame_civilian: bpy.props.IntProperty(
        name="Flamethrower",
        description=(
            "Relative chance of a civilian with this weapon. The engine rolls "
            "against the sum of all fifteen weights, so only the proportions "
            "matter -- 1 and 2 behave like 10 and 20"),
        default=0, min=0, max=1000)
    mix_unarmed_civilian: bpy.props.IntProperty(
        name="Unarmed",
        description=(
            "Relative chance of a civilian with this weapon. The engine rolls "
            "against the sum of all fifteen weights, so only the proportions "
            "matter -- 1 and 2 behave like 10 and 20"),
        default=0, min=0, max=1000)
    mix_molotov_civilian: bpy.props.IntProperty(
        name="Molotov",
        description=(
            "Relative chance of a civilian with this weapon. The engine rolls "
            "against the sum of all fifteen weights, so only the proportions "
            "matter -- 1 and 2 behave like 10 and 20"),
        default=0, min=0, max=1000)
    death_damage: bpy.props.IntProperty(
        name="Damage",
        description=(
            "Damage per second. 0 kills outright; anything else is a rate the "
            "player can sometimes survive"),
        default=0, min=0, max=100000)
    death_starts_on: bpy.props.BoolProperty(
        name="On at Start",
        description=(
            "Active when the level loads. Off means the volume does nothing "
            "until a switch turns it on"),
        default=True)
    death_collision_required: bpy.props.BoolProperty(
        name="Only Colliding Targets",
        description=(
            "Only harms targets colliding with something this frame. Leave "
            "this off for a pit: a falling player collides with nothing, so "
            "the volume never sees them"),
        default=False)
    object_mass: bpy.props.IntProperty(
        name="Mass",
        description=(
            "SimpleStrategy.mass in grams. Retail uses 50 for pickups and "
            "40-2000 for furniture; 0 for scenery that cannot be moved"),
        default=50,
        min=0,
        max=1000000,
    )
    object_integrity: bpy.props.IntProperty(
        name="Integrity",
        description=(
            "SimpleStrategy.integrity, roughly 0-21. The top bit is a spares "
            "marker and is added automatically, so the value shown here is the "
            "real one"),
        default=2,
        min=0,
        max=1000,
    )
    object_heavy: bpy.props.BoolProperty(
        name="Small Explosion (hidden)",
        description=(
            "Not shown in the panel, because it never meant what it was called: this "
            "sets bit 0x10 of SimpleStrategy.flags, which is SimStratFlag_SmallExplosion "
            "(Strachnk.hpp:175). The loader turns it into explosionType 1 "
            "(Objsetup.cpp:2135) and the object explodes when destroyed "
            "(PVISIBLE.C:1636-1653). Weight comes from Mass, not from a flag. Kept so "
            "an older .blend keeps exporting the same bytes"),
        default=False,
    )
    pickup_type: bpy.props.IntProperty(
        name="Category",
        description=(
            "INANIMATEOBJECT_TYPE written to AVPSTRAT. Set by the menu entry "
            "that created this object; 2 weapon, 3 ammo, 4 health, 5 armour, "
            "15 field charge"),
        default=0,
        min=0,
    )
    marine_group: bpy.props.EnumProperty(
        name="Group",
        description=(
            "Which of the three type 7 entries placed this creature. It decides "
            "the weapon list and which model's accoutrements apply, so it is set "
            "by the menu entry and not by hand"),
        items=(
            ("marine", "Marine", "Military model, hnpcmarine.RIF"),
            ("civilian", "Civilian", "Civilian model, hnpc_civvie.RIF"),
            ("android", "Android", "Civilian model, sub_type 120"),
        ),
        default="marine",
    )
    weapon_marine: bpy.props.EnumProperty(
        name="Weapon",
        description=(
            "AVPGENER.sub_type for a military marine (Objsetup.cpp:2499). These "
            "are the codes that load hnpcmarine.RIF (NPCSETUP.CPP:419); an "
            "unknown code falls back to the pulse rifle"),
        items=(
            ("0", "Pulse Rifle", "MNPCW_PulseRifle"),
            ("5", "Marine Pistol", "MNPCW_PistolMarine"),
            ("10", "Smartgun", "MNPCW_Smartgun"),
            ("20", "Grenade Launcher", "MNPCW_GrenadeLauncher"),
            ("50", "Flamethrower", "MNPCW_Flamethrower"),
            ("60", "SADAR", "MNPCW_SADAR"),
            ("70", "Minigun", "MNPCW_Minigun"),
        ),
        default="0",
    )
    weapon_civilian: bpy.props.EnumProperty(
        name="Weapon",
        description=(
            "AVPGENER.sub_type for a civilian (Objsetup.cpp:2499). These are the "
            "codes that load hnpc_civvie.RIF (NPCSETUP.CPP:419). A scientist is "
            "a civilian with a different accoutrement, not a kind of its own"),
        items=(
            ("30", "Shotgun", "MNPCW_MShotgun"),
            ("40", "Civilian Pistol", "MNPCW_MPistol"),
            ("80", "Molotov", "MNPCW_MMolotov"),
            ("90", "Scientist", "MNPCW_MPistol with a scientist accoutrement"),
            ("100", "Civilian Flamethrower", "MNPCW_MFlamer"),
            ("110", "Unarmed Civilian", "MNPCW_MUnarmed, no weapon at all"),
        ),
        default="30",
    )
    weapon_android: bpy.props.EnumProperty(
        name="Weapon",
        description=(
            "An android has one code, 120, and its weapon is part of that entry "
            "rather than a separate choice: MNPCW_Android carries a shotgun, "
            "the 'Android shotgun' hierarchy and its own muzzle flash "
            "(Bh_marin.c:648)"),
        items=(("120", "Android (shotgun)",
                "MNPCW_Android: hnpc_civvie with the Android shotgun "
                "hierarchy, 8-round clip"),),
        default="120",
    )
    predator_primary: bpy.props.EnumProperty(
        name="Primary",
        description=(
            "The Predator's main weapon: bits 0-2 of AVPGENER.sub_type "
            "(Objsetup.cpp:2599)"),
        items=(
            ("0", "Pistol", "PNPCW_Pistol"),
            ("1", "Wristblade", "PNPCW_Wristblade"),
            ("2", "Plasma Caster", "PNPCW_PlasmaCaster"),
            ("3", "Staff", "PNPCW_Staff"),
        ),
        default="0",
    )
    predator_secondary: bpy.props.EnumProperty(
        name="Secondary",
        description=(
            "The Predator's backup weapon: bits 3-5 of AVPGENER.sub_type "
            "(Objsetup.cpp:2618). The engine forces the two to differ "
            "(`:2637`), so picking the same one twice gives a wristblade -- or "
            "a pistol, if the primary was a wristblade"),
        items=(
            ("0", "Pistol", "PNPCW_Pistol"),
            ("1", "Wristblade", "PNPCW_Wristblade"),
            ("2", "Plasma Caster", "PNPCW_PlasmaCaster"),
            ("3", "Staff", "PNPCW_Staff"),
        ),
        default="3",
    )
    sub_type: bpy.props.IntProperty(
        name="Weapon / Variant",
        description=(
            "AVPGENER.sub_type. Marine: 0 pulse, 5 pistol, 10 smartgun, "
            "20 grenade, 30-32 shotgun, 40 pistol, 50 flamer, 60 SADAR, "
            "70 minigun, 80 molotov, 100-120 civilian. Predator: low 3 bits "
            "primary, bits 3-5 secondary"
        ),
        default=0,
        min=0,
        max=255,
    )
    pickup_variant: bpy.props.EnumProperty(
        name="Variant",
        description=(
            "Which one of this pickup's kind. The list follows the category, "
            "so a weapon number never appears for a piece of ammo"),
        items=_pickup_variant_items,
    )

    predator_profile: bpy.props.EnumProperty(
        name="Personal Profile",
        description=(
            "Which Predator fights here. AVPGENER.textureID indexes "
            "`predatorCV[]` in Bh_pred.c:153, so this is a combat profile and "
            "not a skin: health, speed, armour, whether it carries the shoulder "
            "cannon, how it paces its shots, and how readily it cloaks. Values "
            "above 4 are clamped, so these five are the whole list. Standard is "
            "the only one retail ships: all 26 placed Predators across the 63 "
            "levels use 0, so the other four are known from the table and never "
            "tested by the game's own data"),
        items=(
            ("0", "Standard",
             "800 health, 8000 speed, armour 200, shoulder cannon, cloaking 2"),
            ("1", "Heavy",
             "1000 health, 7000 speed, armour 500, no cannon, cloaking 4"),
            ("2", "Skirmisher",
             "600 health, 10000 speed, armour 10, cannon, cloaking 8"),
            ("3", "Light",
             "600 health, 8000 speed, armour 200, no cannon, cloaking 2"),
            ("4", "Elite",
             "1000 health, 9000 speed, armour 100, cannon, cloaking 6"),
        ),
        default="0",
    )
    marine_accoutrement: bpy.props.EnumProperty(
        name="Accoutrement",
        description=(
            "Which gear set this creature wears: AVPGENER.textureID reaches "
            "`ChangeToAlternateAccoutrementSet` (Bh_marin.c:1882), which swaps "
            "helmet, armour and face sections and also sets the voice and "
            "whether the model is female. The list follows Weapon/Variant, "
            "because that decides which model is loaded (NPCSETUP.CPP:419): the "
            "military codes use hnpcmarine.RIF with 11 collections, every other "
            "code uses hnpc_civvie.RIF with 19"),
        items=lambda self, context: _accoutrement_items(self),
    )
    texture_id: bpy.props.IntProperty(
        name="Model Variant",
        description=(
            "AVPGENER.textureID, the raw number. The panel shows Personal "
            "Profile or Accoutrement instead, depending on the creature"),
        default=0,
        min=0,
        max=255,
    )
    film: bpy.props.IntProperty(
        name="Film Number",
        description=(
            "A cutscene to play on the level's FMV screens, as the number of "
            "FMVs/message<N>.smk. The number is the message index, because the "
            "engine reads one field for both (bh_mission.c:119): the text line "
            "and the film always come together, and there is no film without a "
            "line. Every FMV screen in the level shows the same film, so two "
            "screens can never play different ones; before and after a film "
            "they show noise the engine generates itself. 0 means no film"),
        default=0,
        min=0,
        max=9999,
    )
    sentry_ammo: bpy.props.IntProperty(
        name="Sentry Ammo",
        description=(
            "Rounds a Sentry Turret carries: the generator's two spare bytes, "
            "read as one number (Objsetup.cpp:2823). The gun spends 30 a "
            "second (AGUN_ROF), so 500 is under twenty seconds of fire. "
            "30000 or more means unlimited. Ignored by every other entry"
        ),
        default=30000,
        min=0,
        max=65535,
    )
    race_marine: bpy.props.BoolProperty(
        name="Marine",
        description=(
            "Marine may use this spawn point. Only meaningful for multiplayer "
            "spawns: the engine ignores race bits on NPC generators"
        ),
        default=True,
    )
    race_alien: bpy.props.BoolProperty(
        name="Alien",
        description=(
            "Alien may use this spawn point. Single player only in retail - "
            "skirmish and coop set maxAlien to 0, so leave this off for "
            "skirmish maps"
        ),
        default=True,
    )
    race_predator: bpy.props.BoolProperty(
        name="Predator",
        description="Predator may use this spawn point",
        default=True,
    )
    inactive: bpy.props.BoolProperty(
        name="Inactive",
        description=(
            "AVPGENFLAG_GENERATORINACTIVE. Stops this generator producing "
            "anything, and nothing in the level can switch it back on"
        ),
        default=False,
    )
    dormant: bpy.props.BoolProperty(
        name="Dormant",
        description=(
            "The creature is placed but starts asleep: ABS_Dormant in "
            "BH_ALIEN.C:704. It wakes when touched or shot, then behaves "
            "normally and never returns to sleep. Writes the same "
            "AVPGENFLAG_GENERATORINACTIVE bit, which for a fixed creature means "
            "dormant rather than disabled"
        ),
        default=False,
    )
    excluded_hard: bpy.props.BoolProperty(
        name="Not on Hard Difficulty",
        description=(
            "AVPGENFLAG_NOTDIFFICULTY*. Retail uses the three difficulty bits "
            "to thin out enemies on easier settings; this is a starter toggle"
        ),
        default=False,
    )
    # `link_target`, `link_oneway` and `link_reversed` used to sit here and were
    # read by nothing: the graph comes from proximity (`rif/waypoints.py`) and
    # `link_entries` writes ALIEN_ONLY on every link, because a link without that
    # bit can never be climbed (`Bh_waypt.c:895`). They implied an authoring the
    # exporter never did, so they are gone.
    patrol_closed: bpy.props.BoolProperty(
        name="Closed Loop",
        description=(
            "PathFlag_LoopPath. When off the patrol path is walked back and "
            "forth rather than looped"
        ),
        default=False,
    )
    mix_drone: bpy.props.IntProperty(
        name="Drone",
        description=(
            "How much of this generator's output should be Alien Drones. "
            "The three values are relative to each other, so 2/1/1 means "
            "half drones and a quarter each of the others"
        ),
        # Zero, like the other fourteen: a generator with no weights falls back
        # to the level's default creature (`Objsetup.cpp:3105`), which is a
        # legitimate setup and what the panel reports.
        default=0,
        min=0,
        max=1000,
    )
    mix_predalien: bpy.props.IntProperty(
        name="Predalien",
        description="Share of this generator's output that should be Predaliens",
        default=0,
        min=0,
        max=1000,
    )
    mix_praetorian: bpy.props.IntProperty(
        name="Praetorian",
        description="Share of this generator's output that should be Praetorians",
        default=0,
        min=0,
        max=1000,
    )
    enemy_kind: EnumProperty(
        name="Default Enemy",
        description=(
            "Which creature a generator with no weights falls back to. Only "
            "matters for a generator whose proportions are all zero"
        ),
        items=(
            ("aliens", "Aliens",
             "Generators without weights spawn alien drones"),
            ("marines", "Marines",
             "Generators without weights spawn marines with pulse rifles"),
        ),
        default="aliens",
    )
    diff_easy: BoolProperty(
        name="Easy",
        description=(
            "This creature appears on Easy. Clearing it sets "
            "AVPGENFLAG_NOTDIFFICULTY1, and the engine drops it when the level "
            "starts on that difficulty (Objsetup.cpp:597, then the filter at "
            ":489). Retail gates facehuggers this way"),
        default=True,
    )
    diff_medium: BoolProperty(
        name="Medium",
        description="This creature appears on Medium (AVPGENFLAG_NOTDIFFICULTY2)",
        default=True,
    )
    diff_hard: BoolProperty(
        name="Hard",
        description=(
            "This creature appears on Hard and Impossible "
            "(AVPGENFLAG_NOTDIFFICULTY3). `create_strategies_from_list` treats "
            "both with the same bit"),
        default=True,
    )
    use_own_rate: BoolProperty(
        name="Use Own Rate",
        description=(
            "AVPGENFLAG_USEOWNRATE. This generator keeps its own speed instead "
            "of the level's NPCs per minute, and climbs by its own increase. "
            "The level's Acceleration stops applying to it"),
        default=False,
    )
    own_rate: IntProperty(
        name="NPCs per Minute",
        description=(
            "GenerationRate for this generator alone. The engine stores it "
            "multiplied by 100, which the exporter does when writing it "
            "(Objsetup.cpp:3068). Read only when Use own rate is on"),
        default=4, min=0, max=100,
    )
    own_rate_increase: IntProperty(
        name="Increase per Minute",
        description=(
            "How much the rate climbs every 60 seconds while Use own rate is on "
            "(BH_GENER.C:194-205)"),
        default=2, min=0, max=100,
    )
    use_own_limit: BoolProperty(
        name="Use Own NPC Limit",
        description=(
            "AVPGENFLAG_USEOWNLIMIT. This generator stops at its own number of "
            "creatures instead of the level's Max NPCs"),
        default=False,
    )
    own_max_npcs: IntProperty(
        name="Max Alive",
        description=(
            "How many creatures this generator may keep alive at once. Read "
            "only when Use own NPC limit is on"),
        default=25, min=0, max=255,
    )
    max_npcs: IntProperty(
        name="Max NPCs",
        description=(
            "Hard cap on how many generated NPCs may be alive at once. The "
            "engine's own default is 25, and retail levels range from 0 to 25"
        ),
        default=25,
        min=0,
        max=255,
    )
    npcs_per_minute: IntProperty(
        name="NPCs per Minute",
        description=(
            "How fast NPCs are generated across the level. Retail uses "
            "anything from 4 to 60; the engine's own default is 4"
        ),
        default=4,
        min=0,
        max=255,
    )
    npc_acceleration: IntProperty(
        name="Acceleration",
        description=(
            "How quickly the generation rate climbs towards the cap over time"
        ),
        default=2,
        min=0,
        max=255,
    )
    hive_state_change_time: IntProperty(
        name="Hive State Change (s)",
        description=(
            "How long the hive spends attacking before it pulls back to "
            "regroup, and vice versa, IN SECONDS. The state flips on this "
            "timer and drives every alien at once: attacking they hunt the "
            "player, regrouping they retreat. Each period is randomised by up "
            "to an eighth, so the swarm does not move like clockwork.\n"
            "32000 (about 8.9 hours, the commonest retail value) effectively "
            "means 'always attacking'. The engine's own default is 60"
        ),
        default=32000,
        min=0,
    )


class _PlaceableSpec:
    """One menu entry: identity, placement, and the properties it presets."""

    def __init__(self, key, label, description, icon, category, kind,
                 npc_type=0, display=None, flags=None, legacy_marker=None,
                 pickup_type=None, object_flags=None, pieces=0,
                 shape_file=None, scale=None):
        self.key = key
        self.label = label
        self.description = description
        self.icon = icon
        self.category = category
        self.kind = kind
        self.npc_type = npc_type
        self.pickup_type = pickup_type
        self.display = display or DISPLAY_BY_KIND.get(kind, "PLAIN_AXES")
        self.flags = dict(flags or {})
        # Switches on the Object rather than on rif_placeable: the object
        # type, the behaviour, the track. Set on the created object.
        self.object_flags = dict(object_flags or {})
        # Mesh children to give a fragmenting preset something to break
        # into. Zero means the object stands alone.
        self.pieces = int(pieces)
        # Model to read from shape_rifs when this entry is used. None
        # means the entry has no model of its own and stays a cube.
        self.shape_file = shape_file
        # Size for the placeholder geometry, in metres. None keeps whatever the
        # creation branch already sets, which is right for a marker.
        self.scale = scale
        # Set on objects the existing export path finds by marker rather than
        # by the new `rif_placeable` property.
        self.legacy_marker = legacy_marker

    @property
    def idname(self):
        """Return the Blender operator id this entry is generated as."""
        return f"object.rif_place_{self.key}"


# The whole menu, as data: one row per entry, each with its own tooltip.
# Retail pickup name -> shape_rifs file, keyed by (INANIMATEOBJECT_TYPE,
# sub_type). Read from every pickup placed in the 63 shipped levels; the file is
# the object name with its trailing digits trimmed, ignoring case.
PICKUP_SHAPES = {
    (2, 0): "Pulse",
    (2, 2): "Smart",
    (2, 3): "flame",
    (2, 5): "SADAR",
    (2, 6): "Grenade",
    (2, 7): "Minigun",
    (2, 22): "Pistol",
    (2, 23): "Skeeter",
    (3, 0): "Pulam",
    (3, 2): "Smrtam01",
    (3, 3): "FLAM01",
    (3, 5): "Rocam01",
    (3, 6): "Grenbx01",
    (3, 7): "Miniamo",
    (3, 8): "Grenband",
    (4, 0): "Medbox01",
    (5, 0): "Armour01",
    (13, 0): "secpass",
    (15, 0): "Pboost",
}


# The variant list a pickup offers, keyed by its INANIMATEOBJECT_TYPE. Every
# entry is (sub_type, label); the number is what reaches the file, the label is
# what an author reads. Weapons and ammunition are `WEAPON_ID` and `AMMO_ID`
# from EQUIPMNT.H, which is why the numbers are not consecutive.
PICKUP_VARIANTS = {
    2: (  # IOT_Weapon
        (0, "Pulse Rifle"),
        (2, "Smartgun"),
        (3, "Flamethrower"),
        (5, "SADAR"),
        (6, "Grenade Launcher"),
        (7, "Minigun"),
        (22, "Marine Pistol"),
        (23, "Frisbee Launcher"),
    ),
    3: (  # IOT_Ammo
        (0, "10mm"),
        (2, "Smartgun"),
        (3, "Flamethrower"),
        (5, "SADAR"),
        (6, "Grenade"),
        (7, "Minigun"),
        (8, "Pulse Grenade"),
    ),
    4: ((0, "Medkit"),),
    5: ((0, "Armour"),),
    6: ((0, "Key"),),
    7: ((0, "Boxed Sentry Gun"),),
    8: ((0, "IR Goggles"),),
    10: ((0, "Data Tape"),),
    11: ((0, "Motion Tracker Upgrade"),),
    12: ((0, "Pheromone Pod"),),
    13: ((0, "Security Pass"),),
    14: ((0, "Destroy Base"),),
    15: ((0, "Field Charge"),),
}


PLACEABLES = (
    _PlaceableSpec(
        "module_room", "Room", (
            "A room as a module: a box with its faces pointing inward, so you "
            "stand inside it. Two materials, floor and the one shared by the "
            "walls and ceiling. Scale it to the size of the space"),
        "MESH_CUBE", CAT_MODULE, KIND_MODULE_ROOM,
        object_flags={"rif_object_type": "MODULE"}),
    _PlaceableSpec(
        "module_door", "Door", (
            "A door module with its door flags on. It morphs open rather than "
            "sliding, so it deforms in place: give it the thickness of the "
            "wall it sits in and shape it as the doorway"),
        "MESH_CUBE", CAT_MODULE, KIND_MODULE_DOOR,
        object_flags={"rif_object_type": "MODULE",
                      "rif_module_door": True,
                      "rif_module_door_open": True}),
    # -- Player Start ------------------------------------------------------
    _PlaceableSpec(
        "player_start_sp", "Single Player", (
            "AVPSTART: where the campaign or single-player level begins. "
            "Carries a full orientation matrix, unlike the multiplayer spawn. "
            "Not required on a skirmish map."),
        "EMPTY_SINGLE_ARROW", CAT_PLAYER_START, KIND_PLAYER_START_SP,
        legacy_marker=PLAYER_START_MARKER),
    _PlaceableSpec(
        "player_start_mp", "Multiplayer Spawn", (
            "AVPGENER with AVPGENFLAG_MULTIPLAYERSTART: one start position per "
            "player slot. Retail maps use 6 of these. Tick the races allowed to "
            "use it; 'Marine + Predator' is the most common combination."),
        "EMPTY_SINGLE_ARROW", CAT_PLAYER_START, KIND_PLAYER_START_MP,
        flags={"race_alien": False}),

    # -- Alien generators, the only ones a skirmish map can use -----------
    _PlaceableSpec(
        "gen_drone", "Alien Drone", (
            "AVPGENER type 1. Spawns wandering drones. Works in every mode: "
            "single player, skirmish and coop."),
        "MESH_UVSPHERE", CAT_GENERATOR, KIND_NPC, npc_type=1),
    _PlaceableSpec(
        "gen_predalien", "Predalien", (
            "AVPGENER type 5. A heavier alien that can also crawl on walls and "
            "ceilings. Works in single player, skirmish and coop."),
        "MESH_UVSPHERE", CAT_GENERATOR, KIND_NPC, npc_type=5),
    _PlaceableSpec(
        "gen_praetorian", "Praetorian", (
            "AVPGENER type 8. Alien guard, tough and slow. Works in single "
            "player, skirmish and coop."),
        "MESH_UVSPHERE", CAT_GENERATOR, KIND_NPC, npc_type=8),
    _PlaceableSpec(
        "gen_predator", "Predator  (single player)", (
            "AVPGENER type 2. Enemy Predator; sub_type selects primary and "
            "secondary weapon. Never spawns in a network game, so it is "
            "useless on a skirmish map."),
        "MESH_UVSPHERE", CAT_GENERATOR, KIND_NPC, npc_type=2),
    _PlaceableSpec(
        "gen_facehugger", "Facehugger  (single player)", (
            "AVPGENER type 3. Hunts the player only. Single player only."),
        "MESH_UVSPHERE", CAT_GENERATOR, KIND_NPC, npc_type=3),
    _PlaceableSpec(
        "gen_xenoborg", "Xenoborg  (single player)", (
            "AVPGENER type 4. Hostile to everything, including other aliens. "
            "Single player only."),
        "MESH_UVSPHERE", CAT_GENERATOR, KIND_NPC, npc_type=4),
    _PlaceableSpec(
        "gen_queen", "Queen  (single player)", (
            "AVPGENER type 6. Alien boss. Single player only."),
        "MESH_CONE", CAT_GENERATOR, KIND_NPC, npc_type=6),
    _PlaceableSpec(
        "gen_marine", "Marine  (single player)", (
            "AVPGENER type 7, military model: pulse rifle, marine pistol, "
            "smartgun, grenade launcher, flamethrower, SADAR or minigun. Single "
            "player only."),
        "MESH_UVSPHERE", CAT_GENERATOR, KIND_NPC, npc_type=7,
        flags={"marine_group": "marine"}),
    _PlaceableSpec(
        "gen_civilian", "Civilian  (single player)", (
            "AVPGENER type 7, civilian model: shotgun, civilian pistol, "
            "molotov, scientist's pistol, civilian flamethrower or unarmed. The "
            "scientist is a civilian with a different accoutrement, not a kind "
            "of its own. Single player only."),
        "MESH_UVSPHERE", CAT_GENERATOR, KIND_NPC, npc_type=7,
        flags={"marine_group": "civilian"}),
    _PlaceableSpec(
        "gen_android", "Android  (single player)", (
            "AVPGENER type 7, civilian model with sub_type 120. Single player "
            "only."),
        "MESH_UVSPHERE", CAT_GENERATOR, KIND_NPC, npc_type=7,
        flags={"marine_group": "android"}),
    _PlaceableSpec(
        "gen_sentry", "Sentry Turret  (single player)", (
            "AVPGENER type 9. Shoots anything not human. Single player only, "
            "so it cannot be used to test a skirmish or coop level."),
        "MESH_CONE", CAT_GENERATOR, KIND_NPC, npc_type=9),

    # -- Generator roles that are not a fixed NPC -------------------------
    _PlaceableSpec(
        "gen_weighted", "NPC Generator", (
            "Spawns several kinds of enemy in proportions you choose, rather "
            "than just one. This is what skirmish and coop maps use for their "
            "bots. Only Alien Drones, Predaliens and Praetorians ever appear "
            "in a network game, so the other kinds are not offered here."),
        "MESH_UVSPHERE", CAT_GENERATOR, KIND_WEIGHTED),

    # -- Navigation --------------------------------------------------------
    _PlaceableSpec(
        "waypoint", "Alien Waypoint", (
            "One node of the aliens' navigation graph, stored in WAYPOINT "
            "under the owning object's MODULEDT. It is a BOX, not a point: the "
            "exporter takes its centre and half-size from this object's "
            "position and scale. Tick 'Alien can crawl here' for wall and "
            "ceiling nodes."),
        "MESH_CUBE", CAT_NAVIGATION, KIND_WAYPOINT),
    _PlaceableSpec(
        "patrol_path", "Patrol Path  (single player)", (
            "AVPPATH2: an ordered list of points a human NPC walks along, with "
            "an optional closed loop. Points may cross module boundaries. Rare "
            "in retail - only 69 exist across 17 levels."),
        "CURVE_PATH", CAT_NAVIGATION, KIND_PATROL_PATH),

    # -- Gameplay ----------------------------------------------------------
    _PlaceableSpec(
        "death_volume", "Kill Volume  (single player)", (
            "Everything inside this box dies. The volume is the object's "
            "bounds, so there is no geometry to model and nothing else to set "
            "but the damage. It only harms creatures and the player -- "
            "scenery inside it is left alone"),
        "MESH_CUBE", CAT_GAMEPLAY, KIND_DEATH_VOLUME),

    _PlaceableSpec(
        "mission_objective", "Mission Objective  (single player)", (
            "Names the level's goal. This does NOT complete the level by "
            "itself: the engine builds a separate completion block for it "
            "(Objsetup.cpp:3329), and a SWITCH has to send that block a "
            "request to finish. One per level -- retail has exactly one in "
            "every mission it ships, and the engine sorts them by order "
            "number. The box only says where the object sits. Switches are "
            "not written yet, so a goal placed now waits for one"),
        "EMPTY_SINGLE_ARROW", CAT_GAMEPLAY, KIND_MISSION_OBJECTIVE),

    _PlaceableSpec(
        "area_switch", "Area Switch  (trigger volume)", (
            "Everything that walks into this box sends a message to the "
            "objects named below. The commonest trigger in the game -- 690 of "
            "them across 40 levels -- and the means of ending a level, opening "
            "a door, or arming a kill volume. Walk into it yourself to test"),
        "MESH_CUBE", CAT_GAMEPLAY, KIND_AREA_SWITCH),

    _PlaceableSpec(
        "multi_switch", "Multi Switch  (logic)", (
            "A switch with no box: other switches drive it, and it drives the "
            "objects named below. This is how a level says 'only do this when "
            "every condition is met', and it is the second commonest trigger "
            "in the game -- 1040 of them across 45 levels. Its usual mode is "
            "Time Delay, because it is a step in a chain rather than "
            "somewhere to walk"),
        "EMPTY_SINGLE_ARROW", CAT_GAMEPLAY, KIND_MULTI_SWITCH),

    _PlaceableSpec(
        "link_switch", "Link Switch  (gate)", (
            "A gate with no trigger of its own: it fires its target while "
            "every linked switch is on, and sends it off again when one drops. "
            "This is the retail LinkSwitch (strategy 61), a virtual object and "
            "always ready -- how a level waits for several things to happen, "
            "such as four levers before a message or four pipes before a "
            "shutter"),
        "EMPTY_SINGLE_ARROW", CAT_GAMEPLAY, KIND_LINK_SWITCH),

    _PlaceableSpec(
        "self_destruct", "Self Destruct  (countdown)", (
            "Arms a countdown that destroys the level -- the escape sequence. A "
            "switch starts it, the same way a switch arms a kill volume, so "
            "point one at this. The timer is how long the player has. A level "
            "may carry more than one"),
        "EMPTY_SINGLE_ARROW", CAT_GAMEPLAY, KIND_SELF_DESTRUCT),

    _PlaceableSpec(
        "message", "Message  (text or cutscene)", (
            "Shows a line of the game's own text, and can start a cutscene -- "
            "the storyline beats, and the mission briefing that appears as the "
            "level loads. A switch sends it code 2 to arm it AND show it; "
            "plain 'on' only arms it. 314 of them across 33 levels"),
        "EMPTY_SINGLE_ARROW", CAT_GAMEPLAY, KIND_MESSAGE),

    _PlaceableSpec(
        "fmv_screen", "FMV Screen", (
            "A square 1.2 m quad whose texture is FMVs\\triggered_plot.RIM. The "
            "engine swaps that texture for the film frames, so every polygon "
            "using it plays at once. The game makes a 128 x 128 surface for a "
            "screen and the film is 128 x 96, so it fills the top 96 rows and "
            "the rest keeps the still image: square, not 4:3. Before and after a "
            "film the screen shows noise the engine generates itself, so there "
            "is nothing to author for the transition. A level holds at most 10 "
            "screens (MAX_NO_FMVTEXTURES) and they all show the same film"),
        "MESH_PLANE", CAT_GAMEPLAY, KIND_SIMPLE_OBJECT,
        object_flags={"rif_object_type": "SIMPLE_OBJECT",
                      "rif_fragments": True,
                      "rif_destructible": True,
                      "rif_integrity": 3,
                      "rif_video_screen": True}),

    _PlaceableSpec(
        "particle_generator", "Particle Generator", (
            "An emitter. It runs only while its module is VISIBLE, which is the "
            "opposite of an enemy generator -- one the player can never see does "
            "nothing, silently. Spark and flame also light the room; steam and "
            "black smoke only emit"),
        "EMPTY_SINGLE_ARROW", CAT_EFFECTS, KIND_PARTICLE_GENERATOR),

    # -- Preconfigured emitters -------------------------------------------
    # The engine has four emitter types and `PARGEN_DEFAULTS` already carries the
    # numbers retail uses for each, so these entries are that mechanism with a
    # menu name: setting `particle_type` fires `_apply_particle_defaults`.
    _PlaceableSpec(
        "particle_spark", "Sparks", (
            "PARGENER type 0: fifteen sparks and a flash of light. Lights the "
            "room as well as emitting, so a few go a long way"),
        "EMPTY_SINGLE_ARROW", CAT_EFFECTS, KIND_PARTICLE_GENERATOR,
        flags={"particle_type": "0"}),
    _PlaceableSpec(
        "particle_steam", "Steam", (
            "PARGENER type 1: a white plume that emits no light. Raise Rate and "
            "Speed for a jet"),
        "EMPTY_SINGLE_ARROW", CAT_EFFECTS, KIND_PARTICLE_GENERATOR,
        flags={"particle_type": "1"}),
    _PlaceableSpec(
        "particle_smoke", "Black Smoke", (
            "PARGENER type 2: dark smoke, no light. Useful behind a fire to "
            "give it something to rise through"),
        "EMPTY_SINGLE_ARROW", CAT_EFFECTS, KIND_PARTICLE_GENERATOR,
        flags={"particle_type": "2"}),
    _PlaceableSpec(
        "particle_flame", "Flame", (
            "PARGENER type 3: fire, and the only other type that lights the "
            "room. Pair it with Black Smoke for a burning room"),
        "EMPTY_SINGLE_ARROW", CAT_EFFECTS, KIND_PARTICLE_GENERATOR,
        flags={"particle_type": "3"}),
    _PlaceableSpec(
        "particle_waterfall", "Waterfall", (
            "A cascade: seven Steam emitters, the centre one the parent and the "
            "rest its children, laid out the way Fall.RIF does its waterfall -- "
            "retail has no waterfall type, the effect is the count and the "
            "spacing. Move the parent and the whole fall follows; raise Rate and "
            "Speed on all seven for a heavier flow"),
        "EMPTY_SINGLE_ARROW", CAT_EFFECTS, KIND_PARTICLE_GENERATOR,
        flags={"particle_type": "1"}),

    _PlaceableSpec(
        "global_generator", "Global Generator Data", (
            "GLOGENDC: one per level. Sets the default enemy kind, the NPC "
            "limit, spawns per minute, and the hive state change time. Placing "
            "a second one is a mistake - the game reads a single chunk."),
        "EMPTY_AXIS", CAT_GENERATOR, KIND_GLOBAL_GENERATOR),
    _PlaceableSpec(
        "pickup_weapon_pulserifle", "Weapon: Pulse Rifle", (
            "IOT_Weapon (2), sub_type 0. Only the eight marine weapons "
            "appear in retail - the Predator and Alien start armed, so no "
            "level places a pickup for them"),
        "MESH_CUBE", CAT_PICKUP, KIND_PICKUP, pickup_type=2,
        flags={"sub_type": 0}, shape_file="Pulse"),
    _PlaceableSpec(
        "pickup_weapon_smartgun", "Weapon: Smartgun", (
            "IOT_Weapon (2), sub_type 2. Only the eight marine weapons "
            "appear in retail - the Predator and Alien start armed, so no "
            "level places a pickup for them"),
        "MESH_CUBE", CAT_PICKUP, KIND_PICKUP, pickup_type=2,
        flags={"sub_type": 2}, shape_file="Smart"),
    _PlaceableSpec(
        "pickup_weapon_flamethrower", "Weapon: Flamethrower", (
            "IOT_Weapon (2), sub_type 3. Only the eight marine weapons "
            "appear in retail - the Predator and Alien start armed, so no "
            "level places a pickup for them"),
        "MESH_CUBE", CAT_PICKUP, KIND_PICKUP, pickup_type=2,
        flags={"sub_type": 3}, shape_file="flame"),
    _PlaceableSpec(
        "pickup_weapon_sadar", "Weapon: SADAR", (
            "IOT_Weapon (2), sub_type 5. Only the eight marine weapons "
            "appear in retail - the Predator and Alien start armed, so no "
            "level places a pickup for them"),
        "MESH_CUBE", CAT_PICKUP, KIND_PICKUP, pickup_type=2,
        flags={"sub_type": 5}, shape_file="SADAR"),
    _PlaceableSpec(
        "pickup_weapon_grenadelauncher", "Weapon: Grenade Launcher", (
            "IOT_Weapon (2), sub_type 6. Only the eight marine weapons "
            "appear in retail - the Predator and Alien start armed, so no "
            "level places a pickup for them"),
        "MESH_CUBE", CAT_PICKUP, KIND_PICKUP, pickup_type=2,
        flags={"sub_type": 6}, shape_file="Grenade"),
    _PlaceableSpec(
        "pickup_weapon_minigun", "Weapon: Minigun", (
            "IOT_Weapon (2), sub_type 7. Only the eight marine weapons "
            "appear in retail - the Predator and Alien start armed, so no "
            "level places a pickup for them"),
        "MESH_CUBE", CAT_PICKUP, KIND_PICKUP, pickup_type=2,
        flags={"sub_type": 7}, shape_file="Minigun"),
    _PlaceableSpec(
        "pickup_weapon_marinepistol", "Weapon: Marine Pistol", (
            "IOT_Weapon (2), sub_type 22. Only the eight marine weapons "
            "appear in retail - the Predator and Alien start armed, so no "
            "level places a pickup for them"),
        "MESH_CUBE", CAT_PICKUP, KIND_PICKUP, pickup_type=2,
        flags={"sub_type": 22}, shape_file="Pistol"),
    _PlaceableSpec(
        "pickup_weapon_frisbee", "Weapon: Frisbee Launcher", (
            "IOT_Weapon (2), sub_type 23. Only the eight marine weapons "
            "appear in retail - the Predator and Alien start armed, so no "
            "level places a pickup for them"),
        "MESH_CUBE", CAT_PICKUP, KIND_PICKUP, pickup_type=2,
        flags={"sub_type": 23}, shape_file="Skeeter"),
    _PlaceableSpec(
        "pickup_ammo_10mm", "Ammo: 10mm Ammo", (
            "IOT_Ammo (3), sub_type 0. 10mm rounds, the commonest ammo retail places"),
        "MESH_CUBE", CAT_PICKUP, KIND_PICKUP, pickup_type=3,
        flags={"sub_type": 0}, shape_file="Pulam"),
    _PlaceableSpec(
        "pickup_ammo_smartgun", "Ammo: Smartgun Ammo", (
            "IOT_Ammo (3), sub_type 2. Smartgun rounds for the smartgun"),
        "MESH_CUBE", CAT_PICKUP, KIND_PICKUP, pickup_type=3,
        flags={"sub_type": 2}, shape_file="Smrtam01"),
    _PlaceableSpec(
        "pickup_ammo_flamethrower", "Ammo: Flamethrower Fuel", (
            "IOT_Ammo (3), sub_type 3. Fuel canisters for the flamethrower"),
        "MESH_CUBE", CAT_PICKUP, KIND_PICKUP, pickup_type=3,
        flags={"sub_type": 3}, shape_file="FLAM01"),
    _PlaceableSpec(
        "pickup_ammo_sadar", "Ammo: SADAR Rockets", (
            "IOT_Ammo (3), sub_type 5. Rockets for the SADAR launcher"),
        "MESH_CUBE", CAT_PICKUP, KIND_PICKUP, pickup_type=3,
        flags={"sub_type": 5}, shape_file="Rocam01"),
    _PlaceableSpec(
        "pickup_ammo_grenade", "Ammo: Grenades", (
            "IOT_Ammo (3), sub_type 6. Grenades for the grenade launcher"),
        "MESH_CUBE", CAT_PICKUP, KIND_PICKUP, pickup_type=3,
        flags={"sub_type": 6}, shape_file="Grenbx01"),
    _PlaceableSpec(
        "pickup_ammo_minigun", "Ammo: Minigun Ammo", (
            "IOT_Ammo (3), sub_type 7. Minigun rounds for the minigun"),
        "MESH_CUBE", CAT_PICKUP, KIND_PICKUP, pickup_type=3,
        flags={"sub_type": 7}, shape_file="Miniamo"),
    _PlaceableSpec(
        "pickup_ammo_pulsegrenade", "Ammo: Pulse Grenades", (
            "IOT_Ammo (3), sub_type 8. Pulse grenades for the pulse rifle"),
        "MESH_CUBE", CAT_PICKUP, KIND_PICKUP, pickup_type=3,
        flags={"sub_type": 8}, shape_file="Grenband"),
    _PlaceableSpec(
        "pickup_health", "Medkit", (
            "IOT_Health (4). sub_type is always 0 in retail - the category "
            "holds a single item"),
        "MESH_CUBE", CAT_PICKUP, KIND_PICKUP, pickup_type=4, shape_file="Medbox01"),
    _PlaceableSpec(
        "pickup_armour", "Armour", (
            "IOT_Armour (5). sub_type is always 0 in retail"),
        "MESH_CUBE", CAT_PICKUP, KIND_PICKUP, pickup_type=5, shape_file="Armour01"),
    _PlaceableSpec(
        "pickup_fieldcharge", "Energy Orb", (
            "IOT_FieldCharge (15) - the Predator's energy pickup. sub_type is "
            "always 0 in retail"),
        "MESH_CUBE", CAT_PICKUP, KIND_PICKUP, pickup_type=15, shape_file="Pboost"),
    _PlaceableSpec(
        "object_reference", "Hudson", (
            "Marine-sized reference cube: 0.6 x 0.6 x 1.8 m, measured from "
            "hnpcmarine.RIF. Stand it next to a door, a corridor or a lift to "
            "judge the scale. Type is No Export, so it never reaches the .rif"),
        "MESH_CUBE", CAT_OBJECT, KIND_SIMPLE_OBJECT,
        object_flags={"rif_object_type": "NO_EXPORT"},
        scale=(0.6, 0.6, 1.8)),
    _PlaceableSpec(
        "object_simple", "Simple Object", (
            "A placed object with every option off: plain decoration, which "
            "is the commonest placed object in the shipped levels. Put the "
            "mesh in the shape you want and switch on what it should do"),
        "MESH_CUBE", CAT_OBJECT, KIND_SIMPLE_OBJECT,
        object_flags={"rif_object_type": "SIMPLE_OBJECT"}),
    _PlaceableSpec(
        "object_lift", "Platform Lift", (
            "A platform lift with a track. Add an End Point and set the "
            "Movement section to it, and the platform travels between the "
            "two"),
        "SORT_ASC", CAT_OBJECT, KIND_SIMPLE_OBJECT,
        object_flags={"rif_object_type": "SIMPLE_OBJECT",
                      "rif_module_plat_lift": True,
                      "rif_track_enabled": True}),
    _PlaceableSpec(
        "object_fan", "Fan", (
            "A fan with a track. It pushes the player away from itself, and "
            "with an End Point it moves along the way as well"),
        "FORCE_FORCE", CAT_OBJECT, KIND_SIMPLE_OBJECT,
        object_flags={"rif_object_type": "SIMPLE_OBJECT",
                      "rif_module_fan": True,
                      "rif_track_enabled": True,
                      # 75 of retail's 95 fans smooth their turn, and with three
                      # sections the spline is what makes the blades read as one
                      # motion rather than three jumps.
                      "rif_track_smoothing": True}),
    _PlaceableSpec(
        "object_lever", "Lever", (
            "A lever with a track: aim at it and press the operate key. Give "
            "it an End Point so the handle moves, and set its Target in the "
            "Switch section to what it should work"),
        "HAND", CAT_OBJECT, KIND_SIMPLE_OBJECT,
        object_flags={"rif_object_type": "SIMPLE_OBJECT",
                      "rif_placed_switch": True,
                      "rif_track_enabled": True}),
    _PlaceableSpec(
        "object_lamp", "Lamp", (
            "A lamp that emits light, using the Bulb model from shape_rifs when "
            "the game folder has it and a cube otherwise. Turn on Light and mark "
            "a material as a corona to give it a flare. Nothing is set up to "
            "break it: a lamp's integrity comes from the lamp code itself, which "
            "never reads Destructible, so breaking is opt-in here"),
        "LIGHT_POINT", CAT_OBJECT, KIND_SIMPLE_OBJECT,
        object_flags={"rif_object_type": "SIMPLE_OBJECT",
                      "rif_placed_light": True},
        shape_file="Bulb_0|Bulb"),
    _PlaceableSpec(
        "object_destructible", "Destructible", (
            "An object that breaks into pieces, with the pieces already there "
            "as children. Set Integrity and an Explosion in the Trigger "
            "section, and a Target if breaking it should do something"),
        "MOD_EXPLODE", CAT_OBJECT, KIND_SIMPLE_OBJECT,
        object_flags={"rif_object_type": "SIMPLE_OBJECT",
                      "rif_fragments": True,
                      "rif_destructible": True,
                      "rif_integrity": 3},
        pieces=3),
    _PlaceableSpec(
        "sound", "Sound", (
            "SOUNDOB2: one emitter. inner_range is at full volume, outer_range "
            "is silence, and the sphere's size shows outer_range. Pick the file "
            "in the panel - the folder it comes from is the level's Sound "
            "Directory, set once for the whole level"),
        "MESH_UVSPHERE", CAT_SOUND, KIND_SOUND),
    # The Effects category's particle entry used to be a placeholder here, so the
    # menu offered two of them: a real emitter under Gameplay and one that
    # exported nothing under Effects. The real one has moved into this category
    # and the placeholder is gone.
    _PlaceableSpec(
        "track_end", "End Point", (
            "Marks where an object's track stops. Point rif_track_end at it and "
            "the run is the distance between them; leave it unused and the "
            "track stands still, which is what a fan wants because its "
            "direction comes from the rotation. An empty, so it adds no "
            "geometry to the level"),
        "MESH_UVSPHERE", CAT_GAMEPLAY, KIND_TRACK_END),
    _PlaceableSpec(
        "alt_location", "Alternate Location", (
            "One of the places its parent object may appear instead of where it "
            "stands. Parent it to that object, add at least two, and the level "
            "picks one at load. An empty, so it adds no geometry to the level"),
        "MESH_UVSPHERE", CAT_GAMEPLAY, KIND_ALT_LOCATION),
    _PlaceableSpec(
        "pickup_security", "Security Pass", (
            "IOT_SpecialPickupObject (13). Models bypass and secpass01. Only "
            "two in retail, but a working pickup"),
        "MESH_CUBE", CAT_PICKUP, KIND_PICKUP, pickup_type=13, shape_file="secpass"),
)


#: The texture every FMV screen points at. Retail uses this one name in all
#: eleven of its screen models, and the engine only looks for the `FMVs` part
#: (`smacker.c:129`), so any name under that folder works.
FMV_TEXTURE = "FMVs\\triggered_plot.RIM"

#: Where the film starts inside the 128-row surface, in Blender's UV terms. The
#: film is 128 by 96 and the engine writes it into rows 0..95 from the top
#: (`SmackerPlayback.cpp:220`), which is Blender's v 1.0 down to 0.25; the 32 rows
#: below keep whatever the still picture had, so a quad that sampled them would
#: show a strip of nothing.
FILM_V_START = 1.0 - 96.0 / 128.0


def _create_fmv_screen(context, spec):
    """Return a square screen with the FMV material and its four quarters.

    A quad and nothing more: the preset is a screen surface, not a monitor, so the
    author drops it into a wall, a desk or a laptop of their own. One polygon means
    there is no question of which face is the screen.
    """
    # Square, because the surface the game makes for a screen is `FMV_SIZE` by
    # `FMV_SIZE` (128 by 128, d3d_render.cpp:58). The film is 128 by 96 and fills
    # the top 96 rows, so a 4:3 quad would stretch the picture and squeeze the
    # rows the film never writes.
    # 4:3, the shape of the picture. The engine's surface is 128 by 128
    # (`FMV_SIZE`, d3d_render.cpp:58) but the film is 128 by 96 and writes only the
    # top 96 rows, so the quad takes the film's proportions and the UVs below cover
    # exactly those rows.
    width, height = 1.2, 0.9
    mesh = bpy.data.meshes.new("FMV Screen")
    mesh.from_pydata([(-width / 2, 0.0, -height / 2),
                      (width / 2, 0.0, -height / 2),
                      (width / 2, 0.0, height / 2),
                      (-width / 2, 0.0, height / 2)],
                     [], [(0, 1, 2, 3)])
    mesh.update()
    # The whole picture, once. Without this layer the exporter writes zero for
    # every corner and the surface samples a single texel.
    _uv_layer(mesh, (0.0, 1.0, FILM_V_START, 1.0))

    mesh.materials.append(_make_fmv_material())

    obj = bpy.data.objects.new("FMV Screen", mesh)
    _add_screen_quarters(context, obj)
    return obj


def _uv_layer(mesh, rect):
    """Give a one-quad mesh a UV layer covering `(u0, u1, v0, v1)`.

    The loops of a single quad follow its four corners in order, which is what
    `from_pydata` built, so the four UVs line up without a lookup table.
    """
    u0, u1, v0, v1 = rect
    layer = mesh.uv_layers.new(name="UVMap")
    for index, uv in enumerate(((u0, v0), (u1, v0), (u1, v1), (u0, v1))):
        layer.data[index].uv = uv
    return layer


def _make_fmv_material():
    """Return the screen material, pointing at the game's `triggered_plot` name.

    The engine decides a polygon is a screen by finding `FMVs` in the image name
    (`smacker.c:129`), and retail's `BMPNAMES` carries exactly this string, so the
    name is the marker. The file itself is not shipped: the game creates a 128 by
    128 surface for the screen and fills it with noise or film. A generated image
    of that size keeps Blender honest about the size and gives the material
    something to show.
    """
    from .rif.texture_library import RIM_PATH_PROP

    material = bpy.data.materials.new("FMV_Screen")
    material.use_backface_culling = True
    material[RIM_PATH_PROP] = FMV_TEXTURE

    image = bpy.data.images.get("triggered_plot")
    if image is None:
        image = bpy.data.images.new("triggered_plot", 128, 128)

    material.use_nodes = True
    tree = material.node_tree
    texture = tree.nodes.new("ShaderNodeTexImage")
    texture.image = image
    texture.location = (-320, 220)
    surface = tree.nodes.get("Principled BSDF")
    if surface is not None:
        tree.links.new(texture.outputs["Color"], surface.inputs["Base Color"])
    return material


def _add_screen_quarters(context, parent):
    """Cut a screen into four quarter children, each keeping its slice of the UV.

    The parent is what the player shoots and these are what is left, which is how
    the exporter reads fragments: a mesh child of an object with `rif_fragments`
    set. Quarters rather than shrunk copies, because a broken pane should look like
    four pieces of one surface -- the built-in `pieces` path copies the whole mesh
    and scales it down, which reads as four small screens.
    """
    corners = [parent.matrix_world @ vertex.co for vertex in parent.data.vertices]
    low_x = min(c.x for c in corners)
    high_x = max(c.x for c in corners)
    low_z = min(c.z for c in corners)
    high_z = max(c.z for c in corners)
    mid_x = (low_x + high_x) / 2
    mid_z = (low_z + high_z) / 2
    y = corners[0].y

    middle_v = FILM_V_START + (1.0 - FILM_V_START) / 2.0
    quarters = (
        (low_x, mid_x, low_z, mid_z, 0.0, 0.5, FILM_V_START, middle_v),
        (mid_x, high_x, low_z, mid_z, 0.5, 1.0, FILM_V_START, middle_v),
        (low_x, mid_x, mid_z, high_z, 0.0, 0.5, middle_v, 1.0),
        (mid_x, high_x, mid_z, high_z, 0.5, 1.0, middle_v, 1.0),
    )
    for index, (x0, x1, z0, z1, u0, u1, v0, v1) in enumerate(quarters):
        mesh = bpy.data.meshes.new(f"{parent.name} piece {index + 1}")
        mesh.from_pydata([(x0, y, z0), (x1, y, z0), (x1, y, z1), (x0, y, z1)],
                         [], [(0, 1, 2, 3)])
        mesh.update()
        _uv_layer(mesh, (u0, u1, v0, v1))
        for material in parent.data.materials:
            mesh.materials.append(material)
        piece = bpy.data.objects.new(f"{parent.name} piece {index + 1}", mesh)
        piece.parent = parent
        # Without this the piece keeps its world coordinates as local ones and is
        # thrown off by the parent's own location the moment it is parented.
        piece.matrix_parent_inverse = parent.matrix_world.inverted()
        context.collection.objects.link(piece)


def _make_waypoint_material():
    """Return a fully transparent material, reused across waypoints.

    A wireframe `display_type` is a viewport-only setting: Render and Material
    Preview ignore it and shade the mesh with its material, which would put a
    solid box over the level being built. An alpha of zero keeps the waypoint
    visible as edges in the viewport and invisible everywhere else.

    The node tree is touched defensively because the alpha socket and the blend
    mode are spelled differently across Blender versions, and a waypoint that
    fails to be made transparent must not stop the operator.
    """
    name = "RIF Waypoint (transparent)"
    existing = bpy.data.materials.get(name)
    if existing is not None:
        return existing
    material = bpy.data.materials.new(name)
    # The viewport colour carries the alpha too, so Solid shading is covered.
    material.diffuse_color = (1.0, 1.0, 1.0, 0.0)
    try:
        material.use_nodes = True
        tree = getattr(material, "node_tree", None)
        for node in getattr(tree, "nodes", []) or []:
            if getattr(node, "type", "") != "BSDF_PRINCIPLED":
                continue
            socket = node.inputs.get("Alpha")
            if socket is not None:
                socket.default_value = 0.0
        # Blender 4.2 moved blending into the render method; older versions use
        # `blend_method`. Set whichever exists and ignore the rest.
        for attribute, value in (("blend_method", "BLEND"),
                                 ("shadow_method", "NONE"),
                                 ("surface_render_method", "BLENDED")):
            if hasattr(material, attribute):
                try:
                    setattr(material, attribute, value)
                except (TypeError, AttributeError):
                    pass
    except Exception:  # noqa: BLE001 - never block creating the waypoint
        pass
    return material


class RIF_PT_module(bpy.types.Panel):
    """Per-module flags, for any mesh in the level."""

    bl_label = "AvP Object"
    bl_idname = "RIF_PT_module"
    bl_space_type = "PROPERTIES"
    bl_region_type = "WINDOW"
    bl_context = "object"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        """Any mesh can be a module; nothing else can."""
        obj = context.active_object
        return obj is not None and obj.type == "MESH" and PLACEABLE_PROP not in obj

    def draw(self, context):
        """Draw the appearance flags and the AI ones, kept apart."""
        obj = context.active_object

        layout = self.layout

        # The type first: it decides which path the engine takes, and therefore
        # which of the sections below can mean anything at all.
        box = layout.box()
        box.label(text="AvP Object", icon="OUTLINER_OB_EMPTY")
        box.prop(obj, "rif_object_type")

        object_type = getattr(obj, "rif_object_type", "MODULE")

        if object_type == "MODULE":
            box = layout.box()
            box.label(text="Appearance", icon="WORLD")
            box.prop(obj, "rif_module_sky")
            box.prop(obj, "rif_module_fog")

            box = layout.box()
            box.label(text="AI Navigation", icon="OUTLINER_OB_ARMATURE")
            box.prop(obj, "rif_module_airduct")
            box.prop(obj, "rif_module_stairs")

            wanted = (obj.rif_ai_master or "").strip()
            master = context.scene.objects.get(wanted) if wanted else None
            if wanted and master is None:
                box.label(text=f"AI cluster: no object named {wanted!r}", icon="ERROR")
            elif master is not None and not is_ai_cluster_module(master):
                box.label(text=f"AI cluster: {wanted!r} is not a module",
                          icon="ERROR")
            elif master is not None:
                box.label(text=f"AI cluster: slave of {wanted}", icon="LINKED")
                box.label(text="Its waypoints are written on the master",
                          icon="INFO")
            else:
                members = sum(1 for other in context.scene.objects
                              if (other.rif_ai_master or "").strip() == obj.name
                              and is_ai_cluster_module(other))
                if members:
                    box.label(text=f"AI cluster: head of {members} module(s)",
                              icon="LINKED")
                else:
                    box.label(text="AI cluster: none (its own AI node)",
                              icon="INFO")
            # A plain text field, the way the Links list works: the field holds the
            # head module's name, and a search widget over the scene's objects was
            # both slower to open and no more accurate.
            box.prop(obj, "rif_ai_master", text="Cluster Head")

            box.label(text="These change how bots move, not how it looks",
                      icon="INFO")

            box = layout.box()
            box.label(text="Links", icon="LINKED")
            for index, link in enumerate(obj.rif_module_links):
                row = box.row(align=True)
                row.prop(link, "target_name", text=f"Module {index + 1}")
            row = box.row(align=True)
            row.operator("rif.module_link_add", icon="ADD")
            row.operator("rif.module_link_auto", icon="SNAP_ON")
            row.operator("rif.module_link_remove", icon="REMOVE")
            box.prop(obj, "rif_links_as_listed")
            if not len(obj.rif_module_links) and not obj.rif_links_as_listed:
                box.label(text="Used when Link Mode is By List", icon="INFO")


            box = layout.box()
            box.label(text="Door", icon="MODIFIER")
            box.prop(obj, "rif_module_door")
            if getattr(obj, "rif_module_door", False):
                inner = box.box()
                # `add_door` (Objsetup.cpp:1910) has two paths and no third: a
                # door with neither flag gets no strategy at all and stays plain
                # geometry. Worse, `add_lift_door` never reads Locked or
                # Horizontal, and `add_prox_door` never reads Open -- so four of
                # the flags are dead on the wrong path. The fields below appear
                # only where the engine reads them, which turns a silent
                # no-op into a visible absence.
                lift = getattr(obj, "rif_module_door_lift", False)
                proximity = getattr(obj, "rif_module_door_proximity", False)
                inner.prop(obj, "rif_module_door_lift")
                inner.prop(obj, "rif_module_door_proximity")
                if lift:
                    inner.prop(obj, "rif_module_door_open")
                elif proximity:
                    # Lift wins over proximity, so these two belong to the
                    # proximity path only.
                    inner.prop(obj, "rif_module_door_locked")
                    inner.prop(obj, "rif_module_door_horizontal")
                if lift or proximity:
                    inner.prop(obj, "rif_module_door_open_seconds")
                    inner.prop(obj, "rif_module_door_close_seconds")
                else:
                    inner.label(
                        text="No path chosen: these stay plain geometry",
                        icon="ERROR")

        elif object_type == "SIMPLE_OBJECT":

            box = layout.box()
            box.label(text="Switch", icon="HAND")
            box.prop(obj, "rif_placed_switch")
            if getattr(obj, "rif_placed_switch", False):
                target = obj.rif_switch_target
                pressed, released = switch_action_names(target)

                inner = box.box()
                inner.prop(obj, "rif_switch_target")
                if target is None:
                    inner.label(text="No target: nothing to send to",
                                icon="ERROR")
                else:
                    inner.label(text=f"Target: {target.name}",
                                icon="OBJECT_DATA")

                # The two actions are always opposites; only the pressed
                # one is chosen, so the panel names the state instead of
                # showing a bit.
                acts = box.box()
                acts.label(text="Actions", icon="PLAY")
                state_one = obj.rif_switch_press_state
                first, second = (pressed, released) if state_one \
                    else (released, pressed)
                # A lever has no key-up event: the second activation is the off one
                # (`bh_binsw.c:575-613`), and in Wait mode it is blocked until something
                # resets the switch (`:547-548`). Calling that "release" was a lie the
                # engine never supported.
                acts.label(text=f"First activation sends:  {first}", icon="FORWARD")
                acts.label(text=f"Second activation sends: {second}", icon="BACK")
                acts.prop(obj, "rif_switch_press_state")
                acts.prop(obj, "rif_switch_extra")
                if target is not None and getattr(
                        target, "rif_track_enabled", False):
                    acts.label(
                        text="Track target: Extra Info 1 runs it forward, "
                             "2 backward", icon="INFO")
                # For a message the number is not free-form: the engine reads it
                # as an instruction, and only one value can make an inactive
                # message appear. Saying so here is cheaper than discovering it in
                # game, where the film simply never starts.
                target_kind = (target.get(PLACEABLE_PROP)
                               if target is not None else None)
                if target_kind == KIND_MESSAGE:
                    if obj.rif_switch_extra == 2:
                        acts.label(text="Message: activate and display",
                                   icon="CHECKMARK")
                    elif obj.rif_switch_extra == 1:
                        acts.label(text="Message: arm only, never displayed",
                                   icon="ERROR")
                    else:
                        acts.label(text="Message: prints only if already active",
                                   icon="ERROR")
                    acts.label(text="A message needs Extra info 2")

                timing = box.box()
                timing.label(text="Behavior", icon="TIME")
                timing.prop(obj, "rif_switch_mode")
                if obj.rif_switch_mode in ("0", "4"):
                    timing.prop(obj, "rif_switch_time")
                # `Security` is not drawn: the check is `securityClearances & (1 <<
                # level)` (`Inventry.c:1446-1453`), the pickup that would grant one
                # has its call commented out (`Inventry.c:114`), the campaign
                # function that would hand them out returns at the top
                # (`gameflow.c:106-107`), and all 1 856 retail switches leave it 0.
                # A slider that can only lock a switch for good is not an option.

                flags = box.box()
                flags.label(text="Flags", icon="OPTIONS")
                flags.prop(obj, "rif_switch_starts_on")
                flags.prop(obj, "rif_switch_off_same")
                flags.prop(obj, "rif_switch_off_none")
            box = layout.box()
            box.label(text="Fragments", icon="MOD_EXPLODE")
            box.prop(obj, "rif_fragments")
            if getattr(obj, "rif_fragments", False):
                inner = box.box()
                pieces = [child for child in obj.children
                          if child.type == "MESH"]
                inner.label(text=f"{len(pieces)} pieces", icon="MESH_DATA")
                if not pieces:
                    inner.label(text="No mesh children to break into",
                                icon="ERROR")
                for child in pieces[:8]:
                    inner.prop(child, "rif_fragment_copies", text=child.name)
                inner.label(text="A piece placed to one side flies that way",
                            icon="INFO")



            box = layout.box()
            box.label(text="Pickup", icon="PACKAGE")
            box.prop(obj, "rif_pickup")
            if getattr(obj, "rif_pickup", False):
                inner = box.box()
                inner.prop(obj, "rif_pickup_kind")
                inner.prop(obj, "rif_pickup_subtype")
                if obj.rif_pickup_kind == "3":
                    # The amount is not in the file: the engine takes it from
                    # TemplateAmmo[ammo].AmmoPerMagazine (Inventry.c:1200), so
                    # one pickup is always one magazine's worth.
                    inner.label(text="Gives one magazine, as fixed by the ammo",
                                icon="INFO")
                elif obj.rif_pickup_kind == "6":
                    inner.label(text="Sets the clearance for switches "
                                "at or below this level", icon="INFO")
            box = layout.box()
            box.label(text="Trigger", icon="FORWARD")
            box.prop(obj, "rif_destructible")
            if getattr(obj, "rif_destructible", False):
                # Destruction is the event these three belong to, so they live
                # with the switch that makes the object destructible at all.
                box.prop(obj, "rif_integrity")
                box.prop(obj, "rif_object_mass")
                if int(getattr(obj, "rif_object_mass", 50)) == 0:
                    box.label(text="Mass 0: it breaks but never moves",
                              icon="INFO")
                if not getattr(obj, "rif_track_enabled", False):
                    box.prop(obj, "rif_trigger_explosion")
                box.prop(obj, "rif_fragment_sound")
                box.operator("object.rif_audition_sound", icon="PLAY",
                             text="Play")
                from . import sounds
                if not getattr(obj, "rif_fragments", False):
                    box.label(text="Needs fragments: without pieces it does not "
                                   "break into anything", icon="INFO")
                elif (getattr(obj, "rif_fragment_sound", "") or "") in (
                        "", sounds.NONE_CHOICE):
                    box.label(text="No sound: the engine plays its own explosion",
                              icon="INFO")
                else:
                    box.label(text="Resolves through the level's Sound Directory",
                              icon="INFO")
                box.prop(obj, "rif_trigger_on_destroy")
                if getattr(obj, "rif_module_fan", False):
                    box.label(
                        text="A fan cannot break: its strategy has no integrity",
                        icon="ERROR")
            box.prop(obj, "rif_trigger_on_pickup")
            if (getattr(obj, "rif_trigger_on_destroy", False)
                    or getattr(obj, "rif_trigger_on_pickup", False)):
                inner = box.box()
                inner.prop(obj, "rif_trigger_target")
                target = obj.rif_trigger_target
                if target is None:
                    inner.label(text="No target: nothing to send to",
                                icon="ERROR")
                else:
                    pressed, released = switch_action_names(target)
                    first, second = (pressed, released) \
                        if obj.rif_trigger_state else (released, pressed)
                    inner.label(text=f"Sends: {first}", icon="FORWARD")
                    inner.prop(obj, "rif_trigger_state",
                               text=f"Send state 1 ({pressed})")
            box = layout.box()
            box.label(text="Platform Lift", icon="SORT_ASC")
            box.prop(obj, "rif_module_plat_lift")
            if getattr(obj, "rif_module_plat_lift", False):
                inner = box.box()
                inner.prop(obj, "rif_plat_lift_disabled")
                inner.prop(obj, "rif_plat_lift_one_use")


            box = layout.box()
            box.label(text="Light", icon="LIGHT_POINT")
            box.prop(obj, "rif_placed_light")
            if getattr(obj, "rif_placed_light", False):
                inner = box.box()
                inner.prop(obj, "rif_light_brightness")
                inner.prop(obj, "rif_light_range")
                inner.prop(obj, "rif_light_colour")
                inner.prop(obj, "rif_light_off_colour")
                inner.prop(obj, "rif_light_swap_colour")
                inner.prop(obj, "rif_light_on_at_start")
                # No mass here: a lamp has no physics body (`add_placed_light`),
                # so a mass field would promise something the engine ignores. No hit
                # count either: off is one hit, on is immunity.
                inner.prop(obj, "rif_light_indestructible")
                if not getattr(obj, "rif_light_indestructible", False):
                    inner.label(text="One hit breaks it", icon="INFO")

                shape = box.box()
                shape.label(text="Behavior", icon="PLAY")
                shape.prop(obj, "rif_light_type")
                shape.prop(obj, "rif_light_on_off_type")

                timing = box.box()
                timing.label(text="Timing", icon="TIME")
                if obj.rif_light_on_off_type == "1":
                    timing.prop(obj, "rif_light_fade_up_ms")
                    timing.prop(obj, "rif_light_fade_down_ms")
                if obj.rif_light_type in ("1", "2"):
                    timing.prop(obj, "rif_light_on_ms")
                    timing.prop(obj, "rif_light_off_ms")
                timing.prop(obj, "rif_light_start_ms")

                coronas = [material for material in obj.data.materials
                           if material is not None
                           and getattr(material,
                                       "rif_material_light_corona", False)]
                if coronas:
                    box.label(text=f"{len(coronas)} corona material(s)",
                              icon="LIGHT_SUN")
            box = layout.box()
            box.label(text="Fan", icon="FORCE_FORCE")
            box.prop(obj, "rif_module_fan")
            if getattr(obj, "rif_module_fan", False):
                inner = box.box()
                # A negative strength is not "weaker": the loader keeps the
                # magnitude and flips the wind direction (`Objsetup.cpp:1196-1203`),
                # which is how 37 of retail's 95 fans draw things in.
                inner.prop(obj, "rif_fan_strength")
                inner.prop(obj, "rif_fan_speed_seconds")
                inner.prop(obj, "rif_fan_slow_seconds")

            if obj.matrix_world.determinant() < 0.0:
                # Visible where the object is selected, not only after an export:
                # a mirrored mesh cannot be drawn and collided correctly at once,
                # so the author has to apply the scale.
                box = layout.box()
                box.label(text="Mirrored Mesh", icon="ERROR")
                box.label(text="Negative scale: apply it, then recalculate normals")

            # A track is not a kind of object, it is a way of carrying one, so
            # every Simple Object may have one. Only when nothing else claims
            # the object does it become a StratTrack; a fan or a lever read
            # the same track from their own tools data.
            _draw_movement(layout, obj)

            # A plain Simple Object is the placed inanimate object the engine
            # allows alternate locations on; a fan, a lift, a lever or anything
            # with a track is not, which `alt_locations_supported` decides.
            if alt_locations_supported(obj):
                _draw_alt_locations(layout, obj)



# `EQUIPMNT.H:57` and `:116`, both numbered from zero with no gaps.
PICKUP_WEAPONS = (
    "Pulse rifle",
    "Auto shotgun",
    "Smartgun",
    "Flamethrower",
    "Plasma gun",
    "SADAR",
    "Grenade launcher",
    "Minigun",
    "Sonic cannon",
    "Beam cannon",
    "Mystery gun",
    "Predator wristblade",
    "Predator pistol",
    "Predator rifle",
    "Predator shoulder cannon",
    "Predator disc",
    "Predator medicomp",
    "Predator staff",
    "Alien claw",
    "Alien grab",
    "Alien spit",
    "Cudgel",
    "Marine pistol",
    "Frisbee launcher",
    "Two pistols",
)

PICKUP_AMMO = (
    "10mm",
    "Shotgun",
    "Smartgun",
    "Flamethrower",
    "Plasma",
    "SADAR",
    "Grenade",
    "Minigun",
    "Pulse grenade",
    "Flare",
    "Fragmentation grenade",
    "Proximity grenade",
    "Particle beam",
    "Sonic pulse",
    "Predator wristblade",
    "Predator pistol",
    "Predator rifle",
    "Predator energy bolt",
    "Predator disc",
    "Alien claw",
    "Alien tail",
    "Alien spit",
    "Autogun",
    "Xenoborg",
    "Facehugger",
)

PICKUP_CLEARANCES = (
    "None",
    "Level 1",
    "Level 2",
    "Level 3",
    "Level 4",
    "Level 5",
)


def pickup_subtype_items(self, context):
    """Return the subtype list for the kind this object is.

    Blender calls this on every draw, so the list follows the Kind without
    anything having to be reset by hand.
    """
    kind = str(getattr(self, "rif_pickup_kind", "2"))

    if kind == "2":
        names = PICKUP_WEAPONS
    elif kind == "3":
        names = PICKUP_AMMO
    elif kind == "6":
        names = PICKUP_CLEARANCES
    else:
        # The kind has nothing to choose between.
        return [("0", "- none -", "This kind has one variant")]

    return [(str(index), name, "") for index, name in enumerate(names)]

# ---- object type ----------------------------------------------------------
# The one switch that decides which path the engine takes. It is authoritative:
# changing it clears the switches that belong to the old type, because a door
# flag on a placed object is not a door, it is a module flag on something the
# module branch never sees.

# `Projload.cpp:2078` picks the branch from the header flag, and every
# strategy lives in exactly one branch (`Objsetup.cpp`):
#   module   StratDoor (50), StratSwitchDoor (59), StratLift (51), Lighting
#   placed   PlatLift (54), SimpleObject, NewSimpleObject (62),
#            Track (72), TrackDestruct (80), Fan (75)
# Track is placed, which is why it gets its own entry rather than living under
# Module -- exported as a module its strategy would never be dispatched.
OBJECT_TYPE_MODULE = "MODULE"
OBJECT_TYPE_SIMPLE = "SIMPLE_OBJECT"
OBJECT_TYPE_NONE = "NO_EXPORT"

TYPE_SWITCHES = {
    OBJECT_TYPE_MODULE: (
        "rif_module_sky", "rif_module_fog", "rif_module_airduct",
        "rif_module_stairs", "rif_module_door",
        "rif_module_door_locked", "rif_module_door_proximity",
        "rif_module_door_open", "rif_module_door_lift",
        "rif_module_door_horizontal",
    ),
    OBJECT_TYPE_SIMPLE: (
        "rif_fragments", "rif_module_plat_lift", "rif_module_fan",
        "rif_plat_lift_disabled", "rif_plat_lift_one_use",
    ),
}


def _on_object_type(self, context):
    """Clear the switches that do not belong to the new type."""
    keep = TYPE_SWITCHES.get(self.rif_object_type, ())
    for group in TYPE_SWITCHES.values():
        for name in group:
            if name not in keep and hasattr(self, name):
                try:
                    setattr(self, name, False)
                except (AttributeError, TypeError):
                    pass


bpy.types.Object.rif_placed_light = bpy.props.BoolProperty(
    name="Emits Light",
    description=(
        "The object is a lamp: it carries a PLOBJLIT record, and the light "
        "comes out of the object's origin, so moving the object moves the "
        "light. A light that has to go out when the lamp is shot must not be "
        "baked into the vertices, which is why every retail lamp is marked "
        "Runtime and NoPreLight"),
    default=False)

bpy.types.Object.rif_light_brightness = bpy.props.FloatProperty(
    name="Brightness",
    description=("Fraction of full brightness. Stored as 16.16, so 1.0 is "
                 "65536 -- the value 461 of the retail lamps use"),
    default=1.0, min=0.0, soft_max=4.0, precision=2)

bpy.types.Object.rif_light_range = bpy.props.FloatProperty(
    name="Range",
    description="How far the light reaches, in meters",
    default=10.0, min=0.1, soft_max=100.0, precision=2)

# A lamp's own strategy numbers. Retail's are 50 g and two hits in 2 843 of its
# 2 846 lamps, and the builder used to read both from properties that never existed.
bpy.types.Object.rif_light_mass = bpy.props.IntProperty(
    name="Mass",
    description=(
        "SimpleStrategy.mass of a lamp, in grams. Retail writes 50, and the engine "
        "ignores it: `add_placed_light` gives a lamp no physics body, so nothing can "
        "push it. Kept only so the record matches retail"),
    default=50, min=0, max=1000000)

bpy.types.Object.rif_light_indestructible = bpy.props.BoolProperty(
    name="Indestructible",
    description=(
        "The lamp cannot be destroyed. Off means one hit is enough, which is what "
        "a breakable lamp wants and what 269 of retail's own lamps do. On writes an "
        "integrity above 20, which the engine reads as indestructible"),
    default=False)

bpy.types.Object.rif_light_colour = bpy.props.FloatVectorProperty(
    name="Color",
    description="Color while the light is on",
    subtype="COLOR", default=(1.0, 1.0, 1.0), min=0.0, max=1.0, size=3)

bpy.types.Object.rif_light_off_colour = bpy.props.FloatVectorProperty(
    name="Off Color",
    description=("Color while the light is off. The engine fades between "
                 "the two, so this is what a dying lamp cools to"),
    subtype="COLOR", default=(0.0, 0.0, 0.0), min=0.0, max=1.0, size=3)

bpy.types.Object.rif_light_swap_colour = bpy.props.BoolProperty(
    name="Off Color Instead Of Dark",
    description=(
        "With it a switch turns the light to its Off Color instead of "
        "darkening it: the engine's SwapColourBright flag (`bh_light.c:956-967`) "
        "keeps the brightness and swaps the colour. Without it a standard off "
        "sets brightness to zero and the Off Color is only where a fade ends"),
    default=False)

bpy.types.Object.rif_light_type = bpy.props.EnumProperty(
    name="Type",
    description=("How the light behaves. Visible in game only -- the "
                 "viewport shows a steady light"),
    items=(
        ("0", "Standard", "Steady light"),
        ("1", "Strobe", "Blinks at a fixed rate"),
        ("2", "Flicker", "Random, like a failing tube"),
    ), default="0")

bpy.types.Object.rif_light_on_off_type = bpy.props.EnumProperty(
    name="Switching",
    description="How the light turns on and off",
    items=(
        ("0", "Standard", "Snaps on and off"),
        ("1", "Fade", "Ramps up and down over time"),
        ("2", "Flicker", "Random switching"),
    ), default="0")

bpy.types.Object.rif_light_on_at_start = bpy.props.BoolProperty(
    name="On at Start",
    description="The lamp is lit when the level loads", default=True)

bpy.types.Object.rif_light_fade_up_ms = bpy.props.IntProperty(
    name="Fade Up",
    description="Milliseconds to reach full brightness", default=0,
    min=0, soft_max=10000)

bpy.types.Object.rif_light_fade_down_ms = bpy.props.IntProperty(
    name="Fade Down",
    description="Milliseconds to reach the off color", default=0,
    min=0, soft_max=10000)

bpy.types.Object.rif_light_on_ms = bpy.props.IntProperty(
    name="On For",
    description="Milliseconds lit in a blink cycle", default=0,
    min=0, soft_max=10000)

bpy.types.Object.rif_light_off_ms = bpy.props.IntProperty(
    name="Off For",
    description="Milliseconds dark in a blink cycle", default=0,
    min=0, soft_max=10000)

bpy.types.Object.rif_light_start_ms = bpy.props.IntProperty(
    name="Start Delay",
    description="Milliseconds before the light starts", default=0,
    min=0, soft_max=10000)

# ---- the corona is a surface, not an object ----------------------------
bpy.types.Material.rif_material_light_corona = bpy.props.BoolProperty(
    name="Light Corona",
    description=(
        "Draw the polygons using this material as a light flare: a billboard "
        "that turns to face the camera and scales with distance. Its position "
        "is the centre of its polygon, so it can sit away from the lamp's "
        "origin. Only one corona per object takes effect, and it does nothing "
        "unless the object is a light"),
    default=False)

# ---- an invisible surface still stops the player ------------------------
bpy.types.Material.rif_material_transparent = bpy.props.BoolProperty(
    name="Transparent",
    description=(
        "iflag_transparent: the polygons are drawn half see-through. The engine "
        "hard-codes the blend at 50 % (`Kshape.c:1390-1393`), so there is no other "
        "value to offer, and they are drawn after everything else, sorted by depth. "
        "A texture whose palette has a key colour also punches holes in them"),
    default=False)

bpy.types.Material.rif_material_two_sided = bpy.props.BoolProperty(
    name="Two-Sided",
    description=(
        "iflag_no_bfc: no back-face culling, so the surface is drawn from both "
        "sides. Glass needs it when the player can walk round it; 30 % of the "
        "transparent polygons in retail's levels set it"),
    default=False)

bpy.types.Material.rif_material_unlit = bpy.props.BoolProperty(
    name="Unlit",
    description=(
        "iflag_nolight: the texture is drawn with its own colours instead of being "
        "lit by the level, which is what fire and glowing panels want"),
    default=False)

bpy.types.Material.rif_material_invisible = bpy.props.BoolProperty(
    name="Invisible",
    description=(
        "iflag_notvis: the polygons are not drawn but still collide. Players, "
        "NPCs and objects stop at them exactly as at a wall, which is how a "
        "level gets a barrier it does not want to show. Bullets are the "
        "exception: `bh_weap.c:1066` sets IgnoresNotVisPolys, so shots pass "
        "straight through"),
    default=False)

# ---- legacy material texture animation data (kept for migration) ----------
class RIF_AnimFrame(bpy.types.PropertyGroup):
    """One frame of a texture animation: a triangle's UVs in normalised space."""

    uv: bpy.props.FloatVectorProperty(
        name="UV",
        description="The three UV corners of the captured triangle, in the same "
                    "order as its vertices",
        size=6, default=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0))


bpy.types.Material.rif_anim_speed = bpy.props.FloatProperty(
    name="Speed (fps)",
    description=(
        "Frames per second. The file stores the speed in 16.16 fixed point, and "
        "65536 there is exactly one frame per second. Retail uses half, one, two, "
        "three and four"),
    default=2.0, min=0.25, max=30.0)

bpy.types.Material.rif_anim_smooth = bpy.props.BoolProperty(
    name="Smooth UVs",
    description=(
        "txa_flag_interpolate_uvs: blend the UV rectangle between frames instead "
        "of snapping. A texture that scrolls wants this; a switch or a lamp that "
        "blinks does not"),
    default=False)

bpy.types.Material.rif_anim_stop = bpy.props.BoolProperty(
    name="Stop at End",
    description=(
        "txa_flag_noloop: play through once and hold the last frame instead of "
        "looping"),
    default=False)

bpy.types.Material.rif_anim_frame_index = bpy.props.IntProperty(
    name="Frame", default=0, min=0)


# ---- object-level texture animation: the original UV is never edited -------
class RIF_TexAnimFrame(bpy.types.PropertyGroup):
    """One frame of an object's texture animation: a full UV layer."""

    uv_layer: bpy.props.StringProperty(
        name="UV Layer",
        description=(
            "The UV layer holding this frame's own UVs. Edit it in the UV "
            "Editor; Base UV is not touched"))


class RIF_TexAnimTrack(bpy.types.PropertyGroup):
    """One texture animation on an object, bound to one material."""

    material: bpy.props.PointerProperty(
        name="Material",
        description=(
            "Material whose triangles this track animates. Other materials "
            "on this object are left alone"),
        type=bpy.types.Material)
    base_uv: bpy.props.StringProperty(
        name="Base UV",
        description=(
            "The original UV layer, used as frame 0 and left untouched. "
            "Frames after 0 live in their own UV layers"),
        default="")
    speed_fps: bpy.props.FloatProperty(
        name="Speed (fps)",
        description=(
            "How many frames play per second. Stored in 16.16 fixed point: "
            "0.5 means one frame every 2 seconds"),
        default=2.0, min=0.25, max=30.0)
    uv_interpolation: bpy.props.BoolProperty(
        name="UV Interpolation",
        description=(
            "Blend the corner UVs smoothly between frames instead of snapping"),
        default=False)
    loop: bpy.props.BoolProperty(
        name="Loop",
        description=(
            "Repeat the sequence. Off plays it once and holds the last frame"),
        default=True)
    frames: bpy.props.CollectionProperty(type=RIF_TexAnimFrame)
    preview_frame: bpy.props.IntProperty(
        name="Preview Frame",
        description=(
            "Which frame the viewport shows. This only selects a UV layer "
            "for preview; export always writes the whole sequence"),
        default=0, min=0,
        update=_texture_animation_preview_updated)


bpy.types.Object.rif_placed_switch = bpy.props.BoolProperty(
    name="Lever",
    description=(
        "A switch the player operates: aim at it and press the operate key. "
        "The engine takes the nearest operable object in front within three "
        "metres and with a clear line of sight (TRIGGERS.C:20-22). Give it a "
        "track and the lever itself moves when pulled"),
    default=False)

bpy.types.Object.rif_switch_target = bpy.props.PointerProperty(
    name="Target",
    description=("What the switch sends its request to. A pointer rather "
                 "than a name, so deleting the target clears the link"),
    type=bpy.types.Object)

bpy.types.Object.rif_switch_press_state = bpy.props.BoolProperty(
    name="First activation sends state 1",
    description=(
        "Send state 1 on the first activation and state 0 on the second. Off sends "
        "state 0 first and state 1 second -- the two are always opposites "
        "(`bh_binsw.c:569` and `:608`). There is no key-up event: the second "
        "activation is the off one, and in Wait mode it is blocked until something "
        "resets the switch. 0 and 1 are not off and on either: each target reads "
        "them its own way, so the two lines above are what matters"),
    default=False)

bpy.types.Object.rif_switch_extra = bpy.props.IntProperty(
    name="Extra Info",
    description=("The bits above the state bit. Carried to the target "
                 "unchanged. A moving target reads it as a direction: 1 runs "
                 "the track forward, 2 runs it backward"),
    default=0, min=0, soft_max=255)

# The lever's own list. `Time delay, autoexec` is not offered: it starts counting when the
# level loads, which a lever cannot use -- nothing presses it, so it would fire once by
# itself and only flip its texture. Retail's four levers are all `Wait`. The virtual
# switches keep the full list, because that is where the engine's own timer lives.
bpy.types.Object.rif_switch_mode = bpy.props.EnumProperty(
    name="Mode",
    description=(
        "How the lever responds to being operated. A lever needs an operator, so the "
        "autoexec time delay -- which starts at level load -- is only offered on an Area "
        "or Multi Switch"),
    items=(
        ("1", "Wait",
         "Act once when a request arrives and stay set until something sends it "
         "off. One press, one effect: a second press does nothing until the lever "
         "is reset (bh_binsw.c:537-646)"),
        ("2", "Toggle",
         "Flip state on every press and send the new state, so the second press "
         "sends the opposite. Starts On decides which state the first press sends "
         "(bh_binsw.c:462-536)"),
        ("0", "Timer",
         "Send the request at once, then the opposite one when Time runs out: the "
         "lever turns itself off after a while (bh_binsw.c:387, :445)"),
        ("4", "Time delay",
         "Send the request only after Time, once. An off request during the "
         "countdown cancels it and sends nothing, so it can be stopped "
         "(bh_binsw.c:683-690)"),
    ), default="1")

bpy.types.Object.rif_switch_time = bpy.props.FloatProperty(
    name="Time (seconds)",
    description=(
        "Seconds used by the timer modes. The engine counts the field in 65536ths of "
        "a second (`Objsetup.cpp:1483`), so the exporter converts. Zero in a timed "
        "mode means it never fires"),
    default=0.0, min=0.0, soft_max=60.0, precision=2)

bpy.types.Object.rif_switch_security = bpy.props.IntProperty(
    name="Security",
    description=(
        "Clearance bit needed to operate it -- not a level: the engine tests "
        "`securityClearances & (1 << value)` (Inventry.c:1446-1453). Not shown in the "
        "panel: in the shipped game nothing can set a clearance, so any value above 0 "
        "locks the switch for good. Zero in all 1 856 retail switches"),
    default=0, min=0, max=31)

bpy.types.Object.rif_switch_starts_on = bpy.props.BoolProperty(
    name="Starts On",
    description=(
        "Starts the level with the lever already on (BinSwitchFlag_StartsOn). "
        "Its target gets no 'on' request at load. In Wait mode a lever that is "
        "already on ignores its first activation"),
    default=False)

bpy.types.Object.rif_switch_off_same = bpy.props.BoolProperty(
    name="Second activation sends the same",
    description=("Send the same request on the second activation instead of the "
                 "opposite one. BinSwitchFlag_OffMessageSame"),
    default=False)

bpy.types.Object.rif_switch_off_none = bpy.props.BoolProperty(
    name="Second activation sends nothing",
    description=("Send no request on the second activation. "
                 "BinSwitchFlag_OffMessageNone"),
    default=False)

bpy.types.Object.rif_destructible = bpy.props.BoolProperty(
    name="Destructible",
    description=(
        "The object can be destroyed. Off means it takes no damage at all, "
        "which is what 2453 of the shipped objects are"),
    default=False)

bpy.types.Object.rif_fragment_sound = bpy.props.EnumProperty(
    name="Sound",
    description=(
        "Sound played where the pieces land when this object breaks, resolved "
        "through the level's Sound Directory. Its list is the game's own, ordered "
        "so the sounds retail uses most come first; type to filter it. With none, "
        "the engine plays its generic explosion instead"),
    # Deferred: `_sound_items` is defined further down. Its first entry is the
    # explicit empty choice, which is what `sounds.NONE_CHOICE` marks.
    items=lambda self, context: _sound_items(self, context))

bpy.types.Object.rif_fragment_sound_wav = bpy.props.StringProperty(
    name="Sound File",
    description=(
        "Sound file carried by the model itself, exactly as its FRGSOUND block "
        "spells it. A model imported from shape_rifs gets this set for it, and it "
        "wins over the Sound list because a retail wav has to reach the file "
        "unchanged even when the scene's Sound Directory does not know the name"),
    default="")


bpy.types.Object.rif_object_mass = bpy.props.IntProperty(
    name="Mass",
    description=(
        "SimpleStrategy.mass in grams: how much a shot pushes this object. 0 keeps "
        "it where it stands. Retail uses 50 for most things and 1000-2000 for "
        "furniture it wants knocked over"),
    default=50, min=0, max=1000000)

bpy.types.Object.rif_integrity = bpy.props.IntProperty(
    name="Integrity",
    description=(
        "How many hits it takes. 20 is the most the engine allows a breakable "
        "object: above that it marks the object indestructible instead, which is why "
        "the slider stops at 20. 0 breaks it on the first hit. Retail's own lamps use "
        "between 0 and 15"),
    default=1, min=0, max=20)

bpy.types.Object.rif_trigger_on_destroy = bpy.props.BoolProperty(
    name="Notify When Destroyed",
    description=("Send the request below once the object is destroyed. "
                 "1388 shipped objects do"),
    default=False)

bpy.types.Object.rif_trigger_on_pickup = bpy.props.BoolProperty(
    name="Notify When Picked Up",
    description=("Send the request below when the object is picked up. "
                 "703 shipped objects do"),
    default=False)

bpy.types.Object.rif_trigger_explosion = bpy.props.EnumProperty(
    name="Explosion",
    description="What it looks like when it goes",
    items=(
        ("0", "None", "No explosion"),
        ("1", "Small", "A barrel going up -- what the retail lamps use"),
        ("2", "Big", "A large blast"),
        ("3", "Molotov", "A burning pool"),
    ), default="0")

bpy.types.Object.rif_trigger_target = bpy.props.PointerProperty(
    name="Target",
    description="What receives the request",
    type=bpy.types.Object)

bpy.types.Object.rif_trigger_state = bpy.props.BoolProperty(
    name="Send State 1",
    description=("The state bit of the request. Its meaning depends on the "
                 "target, so the panel names the action instead"),
    default=False)

bpy.types.Object.rif_pickup = bpy.props.BoolProperty(
    name="Is a Pickup",
    description=(
        "The player can pick this up by touching it. What happens then is "
        "decided by the kind and subtype, not by the trigger"),
    default=False)

bpy.types.Object.rif_pickup_kind = bpy.props.EnumProperty(
    name="Kind",
    description="What the object is (INANIMATEOBJECT_TYPE, PVISIBLE.H:16)",
    items=(
        ("2", "Weapon", "A weapon, with the subtype choosing which"),
        ("3", "Ammo", "Ammunition"),
        ("4", "Health", "A medkit"),
        ("5", "Armour", "Armour"),
        ("6", "Key", "A key card, which sets the security clearance"),
        ("7", "Boxed sentry gun", "A sentry gun in a box"),
        ("8", "IR goggles", "The infrared goggles"),
        ("10", "Data tape", "A mission data tape"),
        ("11", "Motion tracker upgrade", "Upgrades the tracker"),
        ("12", "Pheromone pod", "Lets the Alien command drones"),
        ("13", "Special pickup", "The catch-all used for the security pass"),
        ("14", "Destroy base", "Touching it destroys the base"),
        ("15", "Field charge", "The field charge"),
    ), default="2")

bpy.types.Object.rif_pickup_subtype = bpy.props.EnumProperty(
    name="Subtype",
    description=("Which one of that kind. The list follows the kind, so a "
                 "weapon number never appears for a piece of ammo"),
    items=pickup_subtype_items)

bpy.types.Object.rif_object_type = bpy.props.EnumProperty(
    name="Type",
    description="What this object is to the engine",
    items=(
        (OBJECT_TYPE_MODULE, "Module",
         "Part of the level's shell: rooms, walls and doors. Loaded down the "
         "module path, so it reaches the visibility and AI graphs"),
        (OBJECT_TYPE_NONE, "No Export",
         "Left out of the .rif entirely. For what exists only to help you "
         "build: a scale reference, a marker, a block-out volume"),
        (OBJECT_TYPE_SIMPLE, "Simple Object",
         "A placed object: detail, a pickup, something that breaks, a lift or "
         "a fan. Not part of the shell, so it has no visibility list and no "
         "AI adjacency. With every option off it is plain decoration, which "
         "is the commonest placed object in the shipped levels. Give it a "
         "track and it also moves, which is all the old Track type ever meant"),
    ),
    default=OBJECT_TYPE_MODULE,
    update=_on_object_type,
)


# ---- track (OBJTRAK2) ----------------------------------------------------
# Four strategies read this chunk: Track (72), TrackDestruct (80), Fan (75)
# and PlatLift (54). It belongs to the object rather than to the strategy, so
# the panel groups it with the object instead of with a behaviour.
bpy.types.Object.rif_track_enabled = bpy.props.BoolProperty(
    name="Has a Track",
    description=(
        "Give this object a track. Track, TrackDestruct, Fan and PlatLift "
        "all read it, and Fan does not merely misbehave without one: "
        "Objsetup.cpp:1159 asserts and the level will not load"),
    default=False)

bpy.types.Object.rif_track_end = bpy.props.PointerProperty(
    name="End Point",
    description=(
        "An empty marking where the movement stops. Leave it unset and the "
        "track does not move -- which is what 481 of the 1312 retail "
        "sections do, and what a fan wants: its direction comes from the "
        "rotation, not from the distance"),
    type=bpy.types.Object)

bpy.types.Object.rif_track_seconds = bpy.props.FloatProperty(
    name="Seconds",
    description=(
        "How long the run takes. Stored as 16.16 seconds, the same unit as "
        "the fan's spin-up time. Retail uses 0.25, 0.5, 1, 2, 3, 5, 7 and "
        "10 seconds"),
    default=1.0, min=0.01, soft_max=30.0, precision=2)


def _fan_enables_its_track(self, context):
    """Give a fan the track it cannot work without.

    `add_fan` asserts on a missing track (`Objsetup.cpp:1159`), so a fan without
    one does not merely misbehave -- the level fails to load. Turning the fan on
    therefore turns the track on, and an author who turns the track off later
    gets a warning in the panel instead of a level that will not start.
    """
    if getattr(self, "rif_module_fan", False) and \
            not getattr(self, "rif_track_enabled", False):
        self.rif_track_enabled = True


bpy.types.Object.rif_module_fan = bpy.props.BoolProperty(
    name="Fan",
    description=(
        "Push things away along its track. A fan is a placed object with no "
        "geometry of its own; the wind follows the axle of the turn its track "
        "makes, so Has a track is required as well -- without one the engine "
        "asserts at Objsetup.cpp:1159 and the level will not load"),
    default=False, update=_fan_enables_its_track)

bpy.types.Object.rif_fan_strength = bpy.props.FloatProperty(
    name="Strength",
    description=(
        "Wind strength as a fraction of full, and the sign is the direction. "
        "1.0 pushes and -1.0 pulls at full power"),
    default=1.0, min=-10.0, max=10.0, precision=2)

bpy.types.Object.rif_fan_speed_seconds = bpy.props.FloatProperty(
    name="Spin Up",
    description=(
        "Seconds to reach full speed. Every retail fan uses 10. Stored as "
        "16.16 seconds, which is why the file holds 655360 for this value"),
    default=10.0, min=0.1, soft_max=60.0, precision=2)

bpy.types.Object.rif_track_sections = bpy.props.IntProperty(
    name="Sections",
    description=(
        "How many steps make one turn of a spinning fan. Three sections of 120 "
        "degrees close a circle, which is also the blade symmetry of most fans; "
        "the engine interpolates each step, so Loop reads as continuous motion"),
    default=3, min=1, max=12)

bpy.types.Object.rif_track_turn_degrees = bpy.props.FloatProperty(
    name="Turn",
    description=(
        "Degrees the model turns in one section, about its own axle. The wind "
        "direction is the axis of that same turn, so a fan blows along its "
        "local +Y -- the axis Blender calls forward"),
    default=120.0, min=-360.0, max=360.0, precision=1)

bpy.types.Object.rif_fan_slow_seconds = bpy.props.FloatProperty(
    name="Spin Down",
    description="Seconds to come to rest. Every retail fan uses 10",
    default=10.0, min=0.1, soft_max=60.0, precision=2)

bpy.types.Object.rif_module_plat_lift = bpy.props.BoolProperty(
    name="Platform Lift",
    description=(
        "Rise and fall along its track on demand. Needs Has a track like a "
        "fan does: the movement comes from the track, and the lift only "
        "needs its endpoint"),
    default=False)

bpy.types.Object.rif_plat_lift_disabled = bpy.props.BoolProperty(
    name="Starts Disabled",
    description=(
        "PlatformLiftFlags_Disabled (0x1). 22 of the 74 retail lifts carry "
        "it, so a lift that waits to be switched on is the commoner case"),
    default=False)

bpy.types.Object.rif_plat_lift_one_use = bpy.props.BoolProperty(
    name="One Use",
    description=(
        "PlatformLiftFlags_OneUse (0x2): the lift makes one trip and stops. "
        "Only 2 of the 74 retail lifts set it"),
    default=False)

bpy.types.Object.rif_fragments = bpy.props.BoolProperty(
    name="Breaks into Pieces",
    description=(
        "The object shatters, and its mesh children are the pieces. This "
        "is what the player sees and shoots; it is replaced by the pieces "
        "only when destroyed. Exported as a placed object, because 6575 of "
        "the 6582 fragmenting objects in the shipped levels are placed and "
        "only seven are modules"),
    default=False)

bpy.types.Object.rif_fragment_copies = bpy.props.IntProperty(
    name="Copies",
    description=(
        "How many times this piece appears in the break (FRAGDATA). One is "
        "the default and what the engine assumes when the count is absent"),
    default=1, min=1, soft_max=20)

bpy.types.Object.rif_track_loop = bpy.props.BoolProperty(
    name="Loop",
    description="Start again from the beginning when the end is reached",
    default=False)

bpy.types.Object.rif_track_playing_at_start = bpy.props.BoolProperty(
    name="Moving at Start",
    description="Begin moving as soon as the level loads",
    default=False)

bpy.types.Object.rif_track_loop_back_forth = bpy.props.BoolProperty(
    name="Loop Back and Forth",
    description="Reverse at the end instead of jumping back to the start",
    default=False)

bpy.types.Object.rif_track_smoothing = bpy.props.BoolProperty(
    name="Smooth",
    description="Ease in and out rather than moving at a constant speed",
    default=False)

def _track_sound_items(self, context):
    """Return the sounds a track can use, from the level's own directory.

    Same list the placed-sound picker uses: a name has to resolve through
    `GetSoundForMainRif` or the engine drops the chunk without a word
    (`Objsetup.cpp:191-193`).
    """
    return _sound_items(self, context)


bpy.types.Object.rif_track_sound_start = bpy.props.EnumProperty(
    name="Start Sound",
    description="Plays once when the track starts moving",
    items=lambda self, context: _track_sound_items(self, context))

bpy.types.Object.rif_track_sound_loop = bpy.props.EnumProperty(
    name="Loop Sound",
    description=(
        "Loops while the track moves. Positional: it fades out past the outer "
        "range and starts again when the listener comes back"),
    items=lambda self, context: _track_sound_items(self, context))

bpy.types.Object.rif_track_sound_end = bpy.props.EnumProperty(
    name="End Sound",
    description="Plays once when the track reaches its last section",
    items=lambda self, context: _track_sound_items(self, context))

bpy.types.Object.rif_track_sound_volume = bpy.props.IntProperty(
    name="Volume",
    description="Loudness index, 0 to 127, shared by all three sounds",
    default=127, min=0, max=127)

bpy.types.Object.rif_track_sound_pitch = bpy.props.IntProperty(
    name="Pitch",
    description=(
        "Pitch shift in 1/1536ths of an octave: 128 units is one semitone, "
        "shared by all three sounds"),
    default=0, min=-6144, max=6144)

bpy.types.Object.rif_track_sound_inner = bpy.props.FloatProperty(
    name="Inner Range",
    description=(
        "How much of Outer Range is at full volume, as a 0..1 fraction: "
        "0.25 means the nearest quarter is loud and it fades to silence at "
        "Outer Range. 0 is full volume all the way out; 1 never starts fading"),
    default=0.5, min=0.0, max=1.0, subtype="FACTOR")

bpy.types.Object.rif_track_sound_outer = bpy.props.FloatProperty(
    name="Outer Range",
    description="Distance at which the sound becomes inaudible, in metres",
    default=10.0, min=0.0, soft_max=100.0)

bpy.types.Object.rif_track_object_offset = bpy.props.IntVectorProperty(
    name="Object Offset",
    description=(
        "Shift the object relative to its track, in millimetres. 615 of "
        "retail's 663 tracks leave this at zero, so it is a correction "
        "rather than part of the design"),
    default=(0, 0, 0), subtype="XYZ", size=3)


# ---- alternate locations (ALTLOCAT) --------------------------------------
# A placed object or a generator may carry a list of places it can start in,
# and the level picks one at load (`Objsetup.cpp:355-481`). The places are
# markers parented to the object, so belonging is the hierarchy rather than a
# pointer that could be left pointing at the wrong thing.
bpy.types.Object.rif_alt_group = bpy.props.IntProperty(
    name="Group",
    description=(
        "Objects sharing a group number share one roll, so they move together. "
        "0 rolls on its own. Members should hold the same number of places, or "
        "the shared roll lands on a different entry for each"),
    default=0, min=0, soft_max=255)

def _natural_key(name):
    """Return a sort key that reads the numbers inside a name as numbers.

    Blender names duplicate markers `Alternate Location`, `.001`, `.002`…, and a
    plain string sort puts `.010` before `.002`. The export order is the order
    the game indexes, so it has to follow the numbers an author sees.
    """
    parts = []
    for piece in re.split(r"(\d+)", name):
        if piece.isdigit():
            parts.append((0, int(piece)))
        elif piece:
            parts.append((1, piece))
    return (parts, name)


def alt_location_markers(obj):
    """Return the Alternate Location children of obj, in the order they export.

    There is no index to keep in step: the order is the names', and the exporter
    numbers the entries from zero when it writes them. A name an author renames
    therefore changes the roll's order, which is the price of having no field to
    forget to update.
    """
    markers = [child for child in obj.children
               if child.get(PLACEABLE_PROP) == KIND_ALT_LOCATION]
    return sorted(markers, key=lambda marker: _natural_key(marker.name))


def alt_locations_supported(obj):
    """Return True when the engine would read an ALTLOCAT from this object.

    Only the behaviours that pass the chunk into the quantum roll can use it
    (`Objsetup.cpp:2083`, `:2183`, `:2408-3160`, `:3823`): placed objects and
    screens, NPC and spawning generators, and particle emitters. A fan, a lift,
    a lever, a lamp or anything with a track takes a path that ignores it, so
    the panel offers the list only where it would work.
    """
    settings = getattr(obj, "rif_placeable", None)
    if settings is not None and PLACEABLE_PROP in obj:
        return getattr(settings, "kind", "") in (
            KIND_NPC, KIND_WEIGHTED, KIND_PARTICLE_GENERATOR, KIND_PICKUP)
    if getattr(obj, "rif_object_type", "") != "SIMPLE_OBJECT":
        return False
    if getattr(obj, "rif_module_fan", False):
        return False
    if getattr(obj, "rif_module_plat_lift", False):
        return False
    if getattr(obj, "rif_placed_switch", False):
        return False
    if getattr(obj, "rif_track_enabled", False):
        # A tracked object is a Track or a TrackDestruct, and `add_trackobject`
        # passes no location chunk (`Objsetup.cpp:936`).
        return False
    return True


class RIF_OT_alt_location_select(bpy.types.Operator):
    """Select one of the alternate location markers of the active object."""

    bl_idname = "rif.alt_location_select"
    bl_label = "Select Location"
    bl_options = {"REGISTER", "UNDO"}

    marker: bpy.props.StringProperty(name="Marker")

    def execute(self, context):
        """Make the named marker the active object."""
        marker = bpy.data.objects.get(self.marker)
        if marker is None:
            return {"CANCELLED"}
        for other in context.selected_objects:
            other.select_set(False)
        marker.select_set(True)
        context.view_layer.objects.active = marker
        return {"FINISHED"}


def _draw_alt_locations(layout, obj):
    """Draw the alternate locations of an object, read from its children.

    The list is a report rather than an editor: the markers are real objects, so
    moving one in the viewport is what changes its entry, and the numbers here
    are the ones the file will hold.
    """
    markers = alt_location_markers(obj)
    box = layout.box()
    box.label(text="Alt. Locations", icon="ORIENTATION_GLOBAL")
    box.prop(obj, "rif_alt_group")
    origin = obj.matrix_world.translation
    places = [marker.matrix_world.translation for marker in markers]
    for number, marker in enumerate(markers):
        row = box.row(align=True)
        row.label(text=f"{number}")
        where = places[number]
        # Two entries in one spot make two outcomes of the roll land together,
        # and the list then looks longer than it behaves. The panel says which
        # rows share a place; the validator repeats it after an export.
        duplicate = any((where - other).length <= 0.01
                        for index, other in enumerate(places) if index != number)
        if duplicate:
            row.label(text="", icon="ERROR")
        else:
            row.label(text="")
        op = row.operator("rif.alt_location_select", text=marker.name,
                          emboss=False)
        op.marker = marker.name
        row.label(text=f"{where.x:.1f} {where.y:.1f} {where.z:.1f}")
        row.label(text=f"{math.degrees(marker.matrix_world.to_euler().z):.0f}")
        row.label(text=f"{(where - origin).length:.1f} m")
    if len(markers) < 2:
        # The engine returns the moment it sees fewer than two (`:358`), so a
        # single marker is a field that will never do anything.
        box.label(text="A single location does nothing: add another",
                  icon="ERROR")
    else:
        box.label(text=f"The game picks one of {len(markers)} at load")
    # No Add button: the markers are ordinary placeables from Add > AvP >
    # Gameplay, so the menu is the one way to create them. The hint stays
    # because a panel that lists nothing gives no clue where to look.
    box.label(text="Add them from Add > AvP > Gameplay", icon="INFO")


def _draw_movement(layout, obj):
    """Draw the track a moving object reads.

    Shared by the lever, the fan, the lift and the Track type: all four store the
    same OBJTRAK2, so all four show the same fields in the same order.
    """
    box = layout.box()
    box.label(text="Movement", icon="CURVE_PATH")
    box.prop(obj, "rif_track_enabled")
    if not getattr(obj, "rif_track_enabled", False):
        # No track, no rotation: every one of retail's 95 fans carries an
        # `OBJTRAK2`, and `add_fan` asserts without one (`Objsetup.cpp:1159`).
        # Offering the blades fields here would promise a rotation the export
        # cannot write, so the only thing to say is that the track is missing.
        if getattr(obj, "rif_module_fan", False):
            box.label(text="A fan needs a track: enable Has a track",
                      icon="ERROR")
        return
    inner = box.box()
    inner.prop(obj, "rif_track_end")
    # The platform lift ignores the per-section time as well: its speed is the
    # constant `PLATFORMLIFT_SPEED` (5000 mm/s, `bh_plift.h:51`), not a track
    # setting. Hiding it keeps the panel honest about what the engine reads.
    if not getattr(obj, "rif_module_plat_lift", False):
        inner.prop(obj, "rif_track_seconds")
    if obj.rif_track_end is None:
        inner.label(text="No end point: the track stays put", icon="INFO")
    else:
        # The marker is a position and an orientation: an author who turns it
        # while placing expects the object to arrive turned that way.
        inner.label(text="End point rotation sets the final orientation",
                    icon="INFO")
    if getattr(obj, "rif_module_fan", False):
        # A fan's model spins where it stands, so its track needs no travel --
        # only a step per section. The wind follows the axle, so these two
        # fields are what turns a static marker into a working fan.
        spin = inner.box()
        spin.label(text="Advanced", icon="FORCE_FORCE")
        spin.prop(obj, "rif_track_sections")
        spin.prop(obj, "rif_track_turn_degrees")
    # A platform lift does not run the track controller: `add_platlift` reads
    # only `sections[0]`'s vertical travel and the sounds, and its own state
    # machine moves the platform (`bh_plift.c:41-190`). Showing loop, play-at-
    # start, back-and-forth and smoothing here would offer settings the engine
    # never reads for this object.
    if not getattr(obj, "rif_module_plat_lift", False):
        flags = box.box()
        flags.label(text="Behavior", icon="PLAY")
        flags.prop(obj, "rif_track_loop")
        flags.prop(obj, "rif_track_playing_at_start")
        # The engine's setup_track_controller uses if / else if: Loop wins and
        # loop_backandforth is never set while it is on (Objsetup.cpp:289-292).
        # Hide the setting that the engine would ignore.
        if not getattr(obj, "rif_track_loop", False):
            flags.prop(obj, "rif_track_loop_back_forth")
        flags.prop(obj, "rif_track_smoothing")
    sound = box.box()
    sound.label(text="Sound", icon="SOUND")
    sound.prop(obj, "rif_track_sound_start")
    sound.prop(obj, "rif_track_sound_loop")
    sound.prop(obj, "rif_track_sound_end")
    sound.prop(obj, "rif_track_sound_outer")
    sound.prop(obj, "rif_track_sound_inner")
    sound.prop(obj, "rif_track_sound_volume")
    sound.prop(obj, "rif_track_sound_pitch")
    sound.label(text="Resolves through the level's Sound Directory", icon="INFO")
    advanced = box.box()
    # "Offset" rather than "Advanced": the blades box above already carries that
    # title for a fan, and two boxes with one name in the same section read as a
    # mistake.
    advanced.label(text="Offset", icon="PREFERENCES")
    advanced.prop(obj, "rif_track_object_offset")


def switch_action_names(target):
    """Return (state 1 label, state 0 label) for what this target does.

    `RequestState` reads the low bit of a request as a state and lets each
    target interpret it (`BH_TYPES.C:2180-2400`): a proximity door unlocks on
    1, a platform lift enables on 1, a switch calls it the unusual state. The
    labels here are that table, chosen from what the target object is.
    """
    if target is None:
        return ("State 1", "State 0")
    if getattr(target, "rif_module_door", False):
        if getattr(target, "rif_module_door_lift", False):
            return ("Open", "Close")
        return ("Unlock", "Lock")
    if getattr(target, "rif_module_plat_lift", False):
        return ("Enable", "Disable")
    if getattr(target, "rif_placed_light", False):
        return ("Brighten", "Dim")
    if getattr(target, "rif_placed_switch", False):
        return ("Unusual state", "Rest state")
    if getattr(target, "rif_track_enabled", False):
        # A track reads the state bit as start/stop and the bits above it as a
        # direction (`BH_TYPES.C:2491-2507`), so naming it after a state would
        # hide the only thing that matters.
        return ("Start", "Stop")
    return ("State 1", "State 0")


def _patrol_items(_self, context):
    """Return the scene's patrol routes, named, for the generator's list."""
    # A non-empty identifier: Blender discards an enum row whose id is "".
    # `sounds.NONE_CHOICE` is the same sentinel the sound lists use.
    from .sounds import NONE_CHOICE
    entries = [(NONE_CHOICE, "(none)", "No route chosen")]
    for obj in sorted(context.scene.objects, key=lambda o: o.name):
        if obj.get(PLACEABLE_PROP) == KIND_PATROL_PATH:
            entries.append((obj.name, obj.name, "Walk this route"))
    return entries


def _sound_folder_items(_self, context):
    """Return the env folders as (identifier, label, description).

    Generated from the fastfiles and shipped, so the panel does not have to open
    109 files to fill a dropdown.
    """
    from . import sounds

    # An explicit empty choice, first: an enum with no declared default selects
    # its first item, which would count as a folder the artist never picked.
    entries = [(sounds.NONE_CHOICE, "(none)",
                "Sounds will not resolve without a folder")]
    folders = sounds.folder_list()
    if not folders:
        # No shipped table: the empty entry alone, rather than a folder name
        # that may not exist on this install.
        return entries
    entries.extend((name, name, f"{count} sounds") for name, count in folders)
    return entries


def _sound_items(_self, context):
    """Return (identifier, label, description) for every sound in the library.

    Blender calls this whenever the list is drawn, so it reads the shipped table
    rather than scanning the game: the scan takes minutes, the table takes
    milliseconds. The order is the library's own -- the env catalogue first,
    then most used -- and the counts stay out of the labels.
    """
    # The dashed form is how the add-on imports itself normally; the bare one is
    # what the test harness needs, because it loads this module as a top-level
    # package entry. An ImportError here does not crash a panel -- it makes
    # Blender treat the enum as empty, and every value then fails to assign.
    try:
        from . import sounds
    except ImportError:
        import sounds

    # First, an explicit empty choice; without one Blender selects the first
    # sound in the list, which looks like a deliberate choice and is not.
    entries = [(sounds.NONE_CHOICE, "(none)", "No sound chosen yet")]
    root = sounds.game_root(context)
    if not root:
        return entries + [(sounds.NONE_CHOICE,
                       "(set the game directory in preferences)", "")]
    names = sounds.sound_names(root, sounds.directory_of(context))
    if not names:
        return entries + [(sounds.NONE_CHOICE,
                       "(set Sound Directory for this scene)", "")]
    entries.extend((name, name, f"Play {name}") for name in names)
    return entries


def _warn_shape(operator, spec, reason):
    """Report that an entry could not build its model.

    `operator` is optional, so this can be called from a place that has none;
    the caller still gets its cube either way.
    """
    message = (f"{spec.label}: {reason}. A plain box was placed instead -- set "
               "the Game Directory in the add-on preferences")
    if operator is not None and hasattr(operator, "report"):
        operator.report({"WARNING"}, message)
    else:
        print(f"[RIF] WARNING: {message}")


def _sync_pickup_variant(obj, spec):
    """Point the variant list at the sub_type the entry presets.

    lags sets sub_type, the number the file wants; the panel shows
    pickup_variant, so without this the list sat on its first entry and every
    pickup read as a pulse rifle. The list is a view of the number, so it is set
    from it here rather than repeated in every row of the table.
    """
    if spec.kind != KIND_PICKUP:
        return
    sub_type = getattr(obj.rif_placeable, "sub_type", 0)
    try:
        obj.rif_placeable.pickup_variant = str(sub_type)
    except (TypeError, ValueError):
        # A sub_type the list does not offer: leave the list where it is rather
        # than raising while placing an object.
        pass


def _shape_mesh_for(spec, context, operator=None):
    """Return a mesh read from shape_rifs for this entry, or None.

    `None` means the entry has no model or the file could not be read; the
    caller then keeps the cube. A missing model is reported rather than passed
    over, because the entry still says "Pulse Rifle" and the cube that appears
    instead looks like a bug in the menu rather than a missing file.
    """
    read = _read_shape_for(spec, context, operator)
    if read is None:
        return None
    stem, shape = read
    # One call builds geometry, winding, smoothing, UVs and materials together:
    # doing only the geometry here is what made pickups arrive flat. The stem is
    # the file that was actually found, not the whole candidate list, or the
    # object would be called Bulb_0|Bulb and every material with it.
    return _shape_reader_module().build_mesh(shape, stem, stem=stem)


def _read_shape_for(spec, context, operator=None):
    """Return `(stem, Shape)` read from shape_rifs for this entry, or None.

    The shape is returned whole rather than only its mesh, because a model can
    carry the pieces it breaks into: a pickup must arrive with its fragments and
    its break sound, or it is not the object retail ships.
    """
    if not spec.shape_file:
        return None
    preferences = context.preferences.addons.get(__package__)
    if preferences is None:
        return None
    game_directory = preferences.preferences.game_directory.strip()
    if not game_directory:
        _warn_shape(operator, spec,
                    "no Game Directory is set, so the model could not be read")
        return None

    from pathlib import Path
    import struct

    from .rif import shape_reader

    # `shape_file` may list several names separated by `|`, tried in order.
    # The Lamp asks for `Bulb_0` and falls back to `Bulb`: the shipped data has
    # the second, while an editor's own export may have the first, and one name
    # would make the entry work in one place and not the other.
    folder = Path(game_directory) / "shape_rifs"
    path = None
    for wanted_name in str(spec.shape_file).split("|"):
        candidate_path = folder / f"{wanted_name.strip()}.rif"
        if candidate_path.is_file():
            path = candidate_path
            break
        # Windows does not care about case, so one more try costs nothing.
        if folder.is_dir():
            wanted = candidate_path.name.lower()
            for candidate in folder.iterdir():
                if candidate.name.lower() == wanted:
                    path = candidate
                    break
        if path is not None:
            break
    if path is None:
        if not folder.is_dir():
            _warn_shape(operator, spec, f"no shape_rifs folder in {game_directory}")
        else:
            _warn_shape(operator, spec,
                        f"{spec.shape_file}.rif is not in {folder}")
        return None

    try:
        shapes = shape_reader.read_shapes(path)
    except (OSError, ValueError, struct.error) as exc:
        _warn_shape(operator, spec, f"{path.name} could not be read: {exc}")
        return None
    if not shapes:
        _warn_shape(operator, spec, f"{path.name} holds no usable shape")
        return None

    return path.stem, shapes[0]


def _shape_reader_module():
    """Return the shape reader module, imported here so the top stays Blender-only."""
    from .rif import shape_reader

    return shape_reader


def _add_fragment_pieces(context, parent, shape, stem):
    """Create a model's fragment pieces as hidden children, and mark the parent.

    A retail pickup breaks into the pieces its own model ships with: every
    `shape_rifs` weapon carries `SHPFRAGS`, and the engine only shatters an
    object whose shape has them (`PVISIBLE.C:1734` calls `MakeFragments`, which
    returns without a fragment table and leaves the object to vanish in a puff).
    Importing the model without its pieces is what produced pickups that simply
    disappeared, so this runs as part of placing one: the author is not asked
    about any of it.

    Returns how many pieces were created.
    """
    if not shape.fragments:
        return 0
    reader = _shape_reader_module()
    for index, piece in enumerate(shape.fragments, start=1):
        mesh = reader.build_mesh(piece.shape, f"{stem} piece {index}", stem=stem)
        child = bpy.data.objects.new(mesh.name, mesh)
        context.collection.objects.link(child)
        child.parent = parent
        # FRAGLOCN is in RIF millimetres while the piece's geometry is metres,
        # so the offset takes the same conversion the vertices took. It is the
        # direction the piece flies in, not decoration (`Bh_debri.c:800`).
        child.location = tuple(
            value * 0.001 for value in reader.rif_to_blender(*piece.location))
        child.rif_fragment_copies = piece.copies
        # Hidden with `hide_set`, not `hide_viewport`: an object disabled in the
        # viewport is skipped by the depsgraph, so its world matrix never leaves
        # the origin and every piece would export with a zero offset -- which is
        # the direction the piece flies in. `hide_set` only marks it hidden in
        # this view layer, and the exporter reads children whether shown or not.
        try:
            child.hide_set(True)
        except (AttributeError, RuntimeError):
            child.hide_viewport = True
        child.hide_render = True
    parent.rif_fragments = True
    if shape.fragment_sound:
        # The wav goes into the plain string, not the enum: a retail name has to
        # reach the file unchanged even when the scene's Sound Directory does
        # not know it, which is the whole point of keeping both.
        parent.rif_fragment_sound_wav = shape.fragment_sound
    return len(shape.fragments)


def _add_waterfall_emitters(context, parent):
    """Scatter the extra steam emitters a waterfall is made of, as children.

    `Fall.RIF` builds its waterfall from seven Steam generators placed along the
    drop, all with frequency, speed and quantity at zero -- one slow plume each,
    together reading as falling water. There is no waterfall type in the engine;
    the effect is the count and the spacing.

    The offsets are Fall's own, taken relative to its fourth emitter and divided
    by ten, so the whole thing fits a room instead of the level's 110 m shaft.
    Dividing keeps the shape: a slanted cascade rather than a straight column.
    Coordinates are converted from the file's frame (`x, y, z` -> `x, z, -y`).
    """
    offsets = ((-6.11, -0.08, -0.39), (-2.58, -1.96, -0.79),
               (-2.20, -1.55, -0.78), (0.24, 3.46, 0.80),
               (1.50, 10.86, -0.77), (-1.13, 8.04, -0.01))
    for index, (rif_x, rif_y, rif_z) in enumerate(offsets, start=2):
        child = bpy.data.objects.new(
            f"{parent.name} {index}", None)
        child.empty_display_type = "SINGLE_ARROW"
        child.empty_display_size = 0.5
        child.parent = parent
        child.location = (rif_x, rif_z, -rif_y)
        child[PLACEABLE_PROP] = KIND_PARTICLE_GENERATOR
        child.rif_placeable.kind = KIND_PARTICLE_GENERATOR
        # Type first: setting it fires `_apply_particle_defaults`, so the numbers
        # copied below are the ones that survive.
        child.rif_placeable.particle_type = parent.rif_placeable.particle_type
        child.rif_placeable.particle_frequency = parent.rif_placeable.particle_frequency
        child.rif_placeable.particle_quantity = parent.rif_placeable.particle_quantity
        child.rif_placeable.particle_speed = parent.rif_placeable.particle_speed
        context.collection.objects.link(child)


def _make_operator(spec):
    """Build the operator class for one menu entry.

    A class per entry is what gives each menu item its own tooltip: Blender
    reads the tooltip from the operator, so a single shared operator would show
    one text for every entry.
    """

    def execute(self, context):
        """Create the placeable object and select it.

        A waypoint is a **wireframe cube mesh**. Its volume is functional —
        neighbouring waypoints are linked by how their boxes meet — so the box
        has to be seen and adjusted, but a shaded cube would hide the level
        being built. `display_type = WIRE` draws only the edges, and unlike an
        empty it still has a real `bound_box`, so the exported size needs no
        guesswork about how Blender interprets a display size.
        """
        read = _read_shape_for(spec, context, self)
        if read is not None:
            stem, shape = read
            shape_mesh = _shape_reader_module().build_mesh(shape, stem, stem=stem)
            # A pickup with a model is that mesh plus everything the ordinary
            # path sets. Leaving the marker off made it look like a plain mesh,
            # so the AvP Object panel appeared instead of the AvP Placeable one
            # that belongs to a pickup.
            # Named after the mesh, which carries the file that was found --
            # spec.shape_file may be a candidate list like Bulb_0|Bulb.
            obj = bpy.data.objects.new(shape_mesh.name, shape_mesh)
            context.collection.objects.link(obj)
            obj[PLACEABLE_PROP] = spec.kind
            obj.rif_placeable.kind = spec.kind
            for key, value in spec.object_flags.items():
                setattr(obj, key, value)
            if spec.pickup_type is not None:
                obj.rif_placeable.pickup_type = spec.pickup_type
            for key, value in spec.flags.items():
                setattr(obj.rif_placeable, key, value)
            if spec.scale:
                obj.scale = spec.scale
            _sync_pickup_variant(obj, spec)
            if spec.kind == KIND_PICKUP:
                # The model's own fragments and break sound, so a pickup placed
                # from the menu is the object retail ships rather than one that
                # has to be finished by hand.
                _add_fragment_pieces(context, obj, shape, stem)
            if spec.key == "particle_waterfall":
                _add_waterfall_emitters(context, obj)
            for other in context.selected_objects:
                other.select_set(False)
            obj.select_set(True)
            context.view_layer.objects.active = obj
            return {"FINISHED"}

        if spec.kind == KIND_SOUND:
            # A sphere reads as "a radius", which is what the object is, so the
            # mesh is generated rather than fetched from a Blender operator:
            # that keeps this branch like the others and testable offline.
            segments, rings = 16, 8
            verts = []
            for ring in range(rings + 1):
                phi = math.pi * ring / rings
                for seg in range(segments):
                    theta = 2.0 * math.pi * seg / segments
                    verts.append((math.sin(phi) * math.cos(theta),
                                  math.sin(phi) * math.sin(theta),
                                  math.cos(phi)))
            faces = []
            for ring in range(rings):
                for seg in range(segments):
                    a = ring * segments + seg
                    b = ring * segments + (seg + 1) % segments
                    c = (ring + 1) * segments + (seg + 1) % segments
                    d = (ring + 1) * segments + seg
                    faces.append((a, b, c, d))
            mesh = bpy.data.meshes.new("Sound")
            mesh.from_pydata(verts, [], faces)
            mesh.update()
            obj = bpy.data.objects.new(spec.label.split("  (")[0], mesh)
            obj.display_type = "WIRE"
            # 20 m, the commonest reach in retail: the mesh has a radius of one
            # metre, so the scale in metres is the radius in metres.
            obj.scale = (20.0, 20.0, 20.0)
            mesh.materials.append(_make_waypoint_material())
        elif spec.kind in (KIND_PICKUP, KIND_OBJECT):
            # A pickup is a placed object with its own REBSHAPE, so it has to
            # be a mesh. A small cube stands in until the artist swaps in the
            # real model; the dimensions here are only a placement aid and are
            # not written to the strategy, which carries no size.
            mesh = bpy.data.meshes.new("Pickup")
            verts = [(x, y, z) for x in (-1, 1) for y in (-1, 1)
                     for z in (-1, 1)]
            faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1),
                     (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
            mesh.from_pydata(verts, [], faces)
            mesh.update()
            obj = bpy.data.objects.new(spec.label.split("  (")[0], mesh)
            obj.scale = (0.15, 0.15, 0.15)
        elif spec.kind == KIND_AREA_SWITCH:
            # A box, not a marker: the engine tests this volume, so it is the
            # trigger and not a note about where something is.
            mesh = bpy.data.meshes.new("AreaSwitch")
            verts = [(x, y, z) for x in (-1, 1) for y in (-1, 1)
                     for z in (-1, 1)]
            faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1),
                     (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
            mesh.from_pydata(verts, [], faces)
            mesh.update()
            obj = bpy.data.objects.new(spec.label.split("  (")[0], mesh)
            obj.display_type = "WIRE"
            mesh.materials.append(_make_waypoint_material())
            obj.scale = (2.0, 2.0, 2.0)
        elif spec.kind == KIND_DEATH_VOLUME:
            # A real box: its bounds ARE the volume, so a viewport-only empty
            # would leave nothing to write.
            mesh = bpy.data.meshes.new("KillVolume")
            verts = [(x, y, z) for x in (-1, 1) for y in (-1, 1)
                     for z in (-1, 1)]
            faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1),
                     (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
            mesh.from_pydata(verts, [], faces)
            mesh.update()
            obj = bpy.data.objects.new(spec.label.split("  (")[0], mesh)
            obj.display_type = "WIRE"
            mesh.materials.append(_make_waypoint_material())
            # 4 m on a side, a room-sized trap.
            obj.scale = (2.0, 2.0, 2.0)
        elif spec.kind == KIND_PATROL_PATH:
            # A real curve, not an empty with a curve-shaped display: the
            # control points ARE the route, and the collector reads them.
            curve = bpy.data.curves.new("PatrolPath", type="CURVE")
            curve.dimensions = "3D"
            spline = curve.splines.new("POLY")
            spline.points.add(1)
            for step, handle in enumerate(spline.points):
                handle.co = (float(step) * 8.0, 0.0, 0.0, 1.0)
            obj = bpy.data.objects.new(spec.label.split("  (")[0], curve)
        elif spec.kind == KIND_WAYPOINT:
            mesh = bpy.data.meshes.new("Waypoint")
            verts = [(x, y, z) for x in (-1, 1) for y in (-1, 1)
                     for z in (-1, 1)]
            faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1),
                     (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
            mesh.from_pydata(verts, [], faces)
            mesh.update()
            obj = bpy.data.objects.new(spec.label.split("  (")[0], mesh)
            obj.display_type = "WIRE"
            mesh.materials.append(_make_waypoint_material())
            # 8.5 m on a side. Retail's median waypoint in 	rapped measures
            # 8550 mm, and a smaller volume makes a graph that is technically
            # connected and too sparse to travel along -- the bots stand in it
            # and never leave, which looks like a broken exporter and is not.
            obj.scale = (4.25, 4.25, 4.25)
        elif spec.kind in (KIND_MODULE_ROOM, KIND_MODULE_DOOR):
            mesh = bpy.data.meshes.new(spec.label)
            half = 1.0
            verts = [(x * half, y * half, z * half)
                     for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
            faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1),
                     (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
            mesh.from_pydata(verts, [], faces)
            mesh.update()
            if spec.kind == KIND_MODULE_ROOM:
                # A room's faces look at whoever stands inside it. Flipping is
                # clearer than reversing six winding orders by hand, and it
                # cannot be got wrong one face at a time. A door is a solid slab
                # and keeps the outward winding `from_pydata` gave it: flipping
                # it too made every face of the door leaf point inward, which the
                # engine drew from the wrong side.
                mesh.flip_normals()
            if spec.kind == KIND_MODULE_ROOM:
                # Three surfaces, because a ceiling is not a wall: it is lit                # from below, it is never walked on, and the levels give it its
                # own material. Backface culling is on for all three, matching
                # the rest of the exporter -- the engine draws single-sided
                # polygons with no culling, so leaving it off would show the
                # author the inside of the walls from outside.
                for slot, name in enumerate(("Floor", "Walls", "Ceiling")):
                    material = bpy.data.materials.new(name)
                    material.use_backface_culling = True
                    mesh.materials.append(material)
                # Chosen by position rather than by index: flipping the normals
                # may renumber the faces.
                for polygon in mesh.polygons:
                    height = polygon.center.z
                    if height < 0:
                        polygon.material_index = 0
                    elif height > 0:
                        polygon.material_index = 2
                    else:
                        polygon.material_index = 1
            obj = bpy.data.objects.new(spec.label, mesh)
        elif spec.kind == KIND_SIMPLE_OBJECT:
            mesh = _shape_mesh_for(spec, context)
            if mesh is not None:
                obj = bpy.data.objects.new(spec.shape_file, mesh)
                context.collection.objects.link(obj)
                for key, value in spec.object_flags.items():
                    setattr(obj, key, value)
                for other in context.selected_objects:
                    other.select_set(False)
                obj.select_set(True)
                context.view_layer.objects.active = obj
                return {"FINISHED"}
            if spec.key == "fmv_screen":
                obj = _create_fmv_screen(context, spec)
            else:
                mesh = bpy.data.meshes.new(spec.label)
                half = 0.5
                verts = [(x * half, y * half, z * half)
                         for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
                faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1),
                         (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
                mesh.from_pydata(verts, [], faces)
                mesh.update()
                obj = bpy.data.objects.new(spec.label, mesh)
                for index in range(spec.pieces):
                    # Pieces are children, which is how the exporter reads them:
                    # the parent is what the player shoots, they are what is left.
                    piece = bpy.data.objects.new(
                        f"{spec.label} piece {index + 1}", mesh.copy())
                    piece.parent = obj
                    piece.location = ((index - 1) * 0.6, 0.3, 0.0)
                    piece.scale = (0.35, 0.35, 0.35)
                    context.collection.objects.link(piece)
        else:
            obj = bpy.data.objects.new(spec.label.split("  (")[0], None)
            obj.empty_display_type = spec.display
            obj.empty_display_size = 1.0
        # A preset makes an ordinary object with the switches already set, not
        # a placeable marker: the AvP Object panel polls on PLACEABLE_PROP being
        # absent, so setting it here would hide the very panel the author needs.
        # Every entry in the Objects category is a mesh with
        # `rif_object_type = SIMPLE_OBJECT`, edited in the AvP Object panel:
        # that panel polls on PLACEABLE_PROP being absent, so setting it here
        # would hide the very switches the entry exists to offer. A room or a
        # door is a module and takes the module path instead.
        if spec.kind not in GEOMETRY_KINDS:
            obj[PLACEABLE_PROP] = spec.kind
            obj.rif_placeable.kind = spec.kind
        if spec.legacy_marker is not None:
            obj[MARKER_PROP] = spec.legacy_marker
        obj.rif_placeable.npc_type = str(spec.npc_type)
        if spec.pickup_type is not None:
            obj.rif_placeable.pickup_type = spec.pickup_type
        for key, value in spec.flags.items():
            setattr(obj.rif_placeable, key, value)
        for key, value in spec.object_flags.items():
            setattr(obj, key, value)
        if spec.scale:
            obj.scale = spec.scale
        _sync_pickup_variant(obj, spec)
        context.collection.objects.link(obj)
        if spec.key == "particle_waterfall":
            _add_waterfall_emitters(context, obj)

        for other in context.selected_objects:
            other.select_set(False)
        obj.select_set(True)
        context.view_layer.objects.active = obj
        return {"FINISHED"}

    return type(
        f"RIF_OT_place_{spec.key}",
        (bpy.types.Operator,),
        {
            "__doc__": spec.description,
            "bl_idname": spec.idname,
            "bl_label": spec.label,
            "bl_description": spec.description,
            "bl_options": {"REGISTER", "UNDO"},
            "execute": execute,
        },
    )


# One generated operator class per table row, keyed for the menu to look up.
PLACEABLE_OPERATORS = {spec.key: _make_operator(spec) for spec in PLACEABLES}


#: `AVPGENER.type` values that place one creature at level load rather than
#: spawning: `Objsetup.cpp:2983` sends them to `add_alien`, which reads the
#: inactive flag as "start `ABS_Dormant`" instead of "do not run".
DORMANT_NPC_TYPES = (1, 5, 8)

#: Order the groups appear in. `budget` is the level-wide data, which decides
#: what every generator below it may produce, so it sits above them all.
#: `preset` holds the named emitters, which belong below the plain Particle
#: Generator they are shortcuts for.
#: Order of the sections inside a category. A group missing from this tuple sorts
#: above every other one, which is how a stray entry used to jump to the top of the
#: menu, so every group a category can produce has to be listed here.
GROUP_ORDER = ("key", "orb", "ammo", "weapon", "sustain",
               "budget", "preset", "generator", "alien", "solo")

#: `INANIMATEOBJECT_TYPE` to the section it belongs in, for the Pickups menu. The
#: security pass and the energy orb are one of a kind, so each gets its own rule;
#: weapons and ammunition are the long lists; a medkit, armour and the field charge
#: are the things that top the player up.
PICKUP_GROUPS = {
    13: "key",      # IOT_SpecialPickupObject -- Security Pass
    15: "orb",      # IOT_FieldCharge -- Energy Orb
    3: "ammo",      # IOT_Ammo
    2: "weapon",    # IOT_Weapon
    4: "sustain",   # IOT_Health -- Medkit
    5: "sustain",   # IOT_Armour
}


def _entry_group(spec):
    """Return which group a menu entry belongs to.

    Three kinds share one category and behave differently: a generator keeps
    producing enemies, a fixed alien is one creature that can start asleep, and
    the rest are single player only. The label suffix is what says the last one,
    because it is also the only place the user sees it.
    """
    if spec.category == CAT_EFFECTS:
        # The named emitters are shortcuts for the plain entry above them, so
        # they come after it, below a rule.
        return "any" if spec.key == "particle_generator" else "preset"
    if spec.category == CAT_PICKUP:
        return PICKUP_GROUPS.get(spec.pickup_type, "weapon")
    if spec.category != CAT_GENERATOR:
        return "solo" if "(single player)" in spec.label else "any"
    if spec.kind == KIND_GLOBAL_GENERATOR:
        # The level-wide budget, not a placement: it belongs above the generators
        # because it is what gives them a rate and a ceiling.
        return "budget"
    if spec.npc_type == 0:
        return "generator"
    if spec.npc_type in DORMANT_NPC_TYPES:
        return "alien"
    return "solo"


#: What a weight-table generator can actually produce: the three aliens
#: `BH_GENER.C` has `CreateAlienDynamic` calls for. Marines come from the weights
#: too, but each is a weapon variant rather than a type, so they are not listed
#: here -- `Default Enemy` decides whether marines appear at all.
GENERATOR_NPC_TYPES = ("0", "1", "5", "8")


#: `sub_type` codes that load the military marine. `NPCSETUP.CPP:419` lists them;
#: every other code loads the civilian, and the two models carry different
#: `HSETCOLL` sets, so one accoutrement list cannot serve both.
MILITARY_MARINE_CODES = (0, 5, 10, 20, 50, 60, 70)

#: The marine weapon codes, one entry per distinct outcome. `Objsetup.cpp:2499`
#: maps several codes onto one weapon (31 and 32 to the shotgun, 41 and 91 to the
#: civilian pistol), and nothing else reads `sub_type`, so the aliases are left
#: out rather than shown as separate choices.
MARINE_WEAPONS = (
    ("0", "Pulse Rifle", "Military model, pulse rifle"),
    ("5", "Marine Pistol", "Military model, pistol"),
    ("10", "Smartgun", "Military model, smartgun"),
    ("20", "Grenade Launcher", "Military model, grenade launcher"),
    ("30", "Shotgun", "Civilian model, shotgun"),
    ("40", "Civilian Pistol", "Civilian model, pistol"),
    ("50", "Flamethrower", "Military model, flamethrower"),
    ("60", "SADAR", "Military model, rocket launcher"),
    ("70", "Minigun", "Military model, minigun"),
    ("80", "Molotov", "Civilian model, molotov"),
    ("100", "Civilian Flamethrower", "Civilian model, flamethrower"),
    ("110", "Unarmed Civilian", "Civilian model, no weapon"),
    ("120", "Android", "Civilian model, android"),
)

#: The Predator weapon bits: `sub_type & 7` is the primary and `>> 3 & 7` the
#: secondary (`Objsetup.cpp:2599` and `:2618`). Values 4..7 fall to the default,
#: which is the pistol, so only four are offered.
PREDATOR_WEAPONS = (
    ("0", "Pistol", "PNPCW_Pistol"),
    ("1", "Wristblade", "PNPCW_Wristblade"),
    ("2", "Plasma Caster", "PNPCW_PlasmaCaster"),
    ("3", "Staff", "PNPCW_Staff"),
)

#: `hnpcmarine.RIF` names its collections 2..10, so `num_shape_collections` is 11
#: (`Projload.cpp:732`). Index 0 is caught by `Projload.cpp:1687` and means
#: "random"; 1 has no chunk, so the array entry is zero and nothing changes.
MILITARY_ACCOUTREMENTS = (
    ("2", "Officer"), ("3", "Marine 2"), ("4", "Marine 3"), ("5", "Captain"),
    ("6", "Officer 2"), ("7", "Officer 3"), ("8", "Hat"),
    ("9", "Smart Gunner"), ("10", "Smart Gunner 2"),
)

#: `hnpc_civvie.RIF` names its collections 2..18, so `num_shape_collections` is 19.
CIVILIAN_ACCOUTREMENTS = (
    ("2", "Female with jacket"), ("3", "Male with comm set"),
    ("4", "Female generic"), ("5", "Male with cap and comm"),
    ("6", "Male crew cut"), ("7", "Female with comm"),
    ("8", "Female, jacket and hat"), ("9", "Female, jacket and black T"),
    ("10", "Male, jacket and black T"), ("11", "Female, black T"),
    ("12", "Male face 2"), ("13", "Male face 3"),
    ("14", "Female face 2"), ("15", "Female face 3"),
    ("16", "Scientist 1"), ("17", "Scientist 2"), ("18", "Scientist 3"),
)


def _accoutrement_items(settings):
    """Return the accoutrement list that fits the model this entry will load.

    The two marine models keep separate sets of `HSETCOLL` chunks, so an index
    means a different face depending on which one is loaded. Offering the wrong
    list would let an author pick 16 on a military marine and get nothing.
    """
    group = getattr(settings, "marine_group", "marine")
    named = (MILITARY_ACCOUTREMENTS if group == "marine"
             else CIVILIAN_ACCOUTREMENTS)
    return (("0", "Random",
             "The game picks one of the named sets (Projload.cpp:1687)"),
            ("1", "No change",
             "An index the file does not define leaves the model as loaded"),
            ) + tuple((value, label, f"HSETCOLL {value}, '{label}'")
                      for value, label in named)


def _npc_type_items(settings):
    """Return the NPC Type list that fits the object it is drawn on.

    A fixed creature can be any of the nine. A spawning generator cannot make a
    Queen or a Sentry Turret at all, so offering them would be offering a choice
    that silently does nothing.
    """
    all_items = [
        ("0", "None (a generator)", "AVPGENER.type 0: no fixed creature, "
         "the entry spawns enemies instead"),
        ("1", "Alien Drone", "AVPGENER.type 1: skirmish, co-op and single "
         "player"),
        ("2", "Predator", "AVPGENER.type 2: single player only"),
        ("3", "Facehugger", "AVPGENER.type 3: single player only"),
        ("4", "Xenoborg", "AVPGENER.type 4: single player only"),
        ("5", "Predalien", "AVPGENER.type 5: skirmish, co-op and single "
         "player"),
        ("6", "Queen", "AVPGENER.type 6: single player only"),
        ("7", "Marine", "AVPGENER.type 7: single player only, weapon chosen "
         "by Sub Type"),
        ("8", "Praetorian", "AVPGENER.type 8: skirmish, co-op and single "
         "player"),
        ("9", "Sentry Turret", "AVPGENER.type 9: single player only"),
    ]
    kind = getattr(settings, "kind", "")
    if kind in (KIND_DEFAULT_ENEMY, KIND_WEIGHTED):
        return [item for item in all_items if item[0] in GENERATOR_NPC_TYPES]
    return all_items


def _draw_category(layout, category):
    """Draw one category's entries, grouped and alphabetical within each group."""
    entries = sorted(
        (spec for spec in PLACEABLES if spec.category == category),
        key=lambda spec: (GROUP_ORDER.index(_entry_group(spec))
                          if _entry_group(spec) in GROUP_ORDER else -1,
                          spec.label.lower()))
    previous_group = None
    for spec in entries:
        group = _entry_group(spec)
        if previous_group is not None and group != previous_group:
            layout.separator()
        previous_group = group
        layout.operator(spec.idname, text=spec.label, icon=spec.icon)


def _make_category_menu(category, label):
    """Build the submenu class for one category."""

    def draw(self, context):
        """List this category's placeable entries."""
        _draw_category(self.layout, category)

    return type(
        f"RIF_MT_add_{category.lower()}",
        (bpy.types.Menu,),
        {
            "__doc__": f"AvP {label} objects.",
            "bl_idname": f"RIF_MT_add_{category.lower()}",
            "bl_label": label,
            "draw": draw,
        },
    )


CATEGORY_MENUS = {category: _make_category_menu(category, label)
                  for category, label in CATEGORY_LABELS}


_SWITCH_KIND_LABELS = {
    KIND_AREA_SWITCH: "Area Switch",
    KIND_MULTI_SWITCH: "Multi Switch",
    KIND_LINK_SWITCH: "Link Switch",
    "LEVER": "Lever",
}


def switch_contributors(gate, context):
    """Return [(object, kind)] of the switches that target `gate`.

    Retail wires a gate the other way round: each switch that is a condition
    sends its target at the Link Switch, and the 61 record's `LinkedSwitches`
    is exactly that set -- all 121 retail gates agree, with no gate waiting for
    a switch that never targets it. The list is derived from the scene, so a
    renamed object keeps its place. Only switches count: an Area, Multi or Link
    Switch placeable whose `switch_targets` names the gate, or a Lever whose
    target points at it. The request code on the row is ignored, because the
    engine ignores requests sent to an always-on gate (`BH_LNKSW.C:388-393`).
    """
    contributors = []
    scene = getattr(context, "scene", None)
    for other in getattr(scene, "objects", ()) or ():
        if other == gate:
            continue
        kind = other.get(PLACEABLE_PROP)
        if kind in (KIND_AREA_SWITCH, KIND_MULTI_SWITCH, KIND_LINK_SWITCH):
            settings = getattr(other, "rif_placeable", None)
            if settings is None:
                continue
            if any(entry.target_name.strip() == gate.name
                   for entry in settings.switch_targets):
                contributors.append((other, kind))
        elif getattr(other, "rif_placed_switch", False):
            target = getattr(other, "rif_switch_target", None)
            if target is not None and target.name == gate.name:
                contributors.append((other, "LEVER"))
    contributors.sort(key=lambda item: item[0].name)
    return contributors


def _draw_switch_targets(layout, settings, kind):
    """Draw the Targets box every switch shares; return it."""
    targets = layout.box()
    targets.label(text="Targets", icon="LINKED")
    row = targets.row(align=True)
    row.operator("rif.switch_target_add", icon="ADD", text="Add")
    row.operator("rif.switch_target_remove", icon="REMOVE", text="Remove")
    for target in settings.switch_targets:
        row = targets.row(align=True)
        row.prop(target, "target_request", text="")
        row.prop(target, "target_name", text="")
    if settings.switch_targets:
        # The count lives here rather than in the title: a heading that
        # changes with the data is not a heading.
        targets.label(
            text=f"{len(settings.switch_targets)} target(s)", icon="INFO")
    elif kind == KIND_LINK_SWITCH:
        targets.label(text="A Link Switch with no target does nothing",
                      icon="INFO")
    else:
        targets.label(text="A switch with no targets does nothing", icon="INFO")
    if kind == KIND_LINK_SWITCH:
        targets.label(
            text="A Link Switch sends to one target -- the first row",
            icon="INFO")
    return targets


class RIF_PT_placeable(bpy.types.Panel):
    """Properties of the selected AvP gameplay object."""

    bl_idname = "RIF_PT_placeable"
    bl_label = "AvP Placeable"
    bl_space_type = "PROPERTIES"
    bl_region_type = "WINDOW"
    bl_context = "object"

    @classmethod
    def poll(cls, context):
        """Show only when an AvP placeable is selected."""
        obj = context.active_object
        return obj is not None and PLACEABLE_PROP in obj

    def draw(self, context):
        """Draw the fields that matter for the selected object's kind."""
        layout = self.layout
        obj = context.active_object
        settings = obj.rif_placeable
        kind = settings.kind

        layout.label(text=f"Kind: {kind}", icon="OBJECT_DATAMODE")

        if kind in (KIND_PLAYER_START_MP,):
            box = layout.box()
            box.label(text="Species", icon="ARMATURE_DATA")
            row = box.row(align=True)
            row.prop(settings, "race_marine", toggle=True)
            row.prop(settings, "race_alien", toggle=True)
            row.prop(settings, "race_predator", toggle=True)
            box.label(text="Alien is off in skirmish (maxAlien = 0)",
                      icon="INFO")

        if kind == KIND_NPC:
            # Only a fixed creature has these. A spawning generator forces its
            # type to 0 and takes its weapon from a weight, so both fields used
            # to sit there doing nothing.
            # Civilian and Android are type 7 as well, so `npc_type` would read
            # "Marine" on them and say nothing. Marine itself keeps it, because
            # there the value is the entry's own identity.
            if not (int(settings.npc_type) == 7
                    and getattr(settings, "marine_group", "") in
                    ("civilian", "android")):
                layout.prop(settings, "npc_type")
            if int(settings.npc_type) in (2, 7):
                # `sub_type` means two different things: a single weapon code
                # for a marine and a bitfield of two weapons for a Predator,
                # where bits 0-2 are the primary and 3-5 the secondary
                # (Objsetup.cpp:2499, :2599, :2618). One field cannot say both.
                if int(settings.npc_type) == 2:
                    layout.prop(settings, "predator_primary")
                    layout.prop(settings, "predator_secondary")
                else:
                    group = getattr(settings, "marine_group", "marine")
                    layout.prop(settings, {
                        "marine": "weapon_marine",
                        "civilian": "weapon_civilian",
                        "android": "weapon_android",
                    }.get(group, "weapon_marine"))
                # `textureID` means two different things and only reaches two
                # creatures: `add_marine` (Objsetup.cpp:2432) uses it as an
                # accoutrement index, `add_predator` (:2596) as the combat profile
                # `predatorCV[]`. `add_alien` never reads it, and the other
                # creatures have no variant at all.
                if int(settings.npc_type) == 2:
                    layout.prop(settings, "predator_profile")
                else:
                    layout.prop(settings, "marine_accoutrement")
            difficulty = layout.box()
            difficulty.label(text="Difficulty", icon="SORT_ASC")
            row = difficulty.row(align=True)
            row.prop(settings, "diff_easy", toggle=True)
            row.prop(settings, "diff_medium", toggle=True)
            row.prop(settings, "diff_hard", toggle=True)
            if not (settings.diff_easy or settings.diff_medium
                    or settings.diff_hard):
                # All three set means every difficulty drops the creature, which
                # is the same as not placing it at all.
                difficulty.label(text="Never appears on any difficulty",
                                 icon="ERROR")
            if int(settings.npc_type) == 7:
                # `Mission` is read only by `add_marine` (`Objsetup.cpp:2462`);
                # `add_alien` never mentions it, and the other creatures have
                # their own behaviour instead. A route picker on a Drone was a
                # field nothing could act on, and choosing one that does not
                # start in the route trips the engine's own `GLOBALASSERT`.
                box = layout.box()
                box.label(text="Behavior", icon="OPTIONS")
                box.prop(settings, "mission")
                if settings.mission == "5":
                    # Only a patrol reads a route, so it is offered only then:
                    # a picker that is ignored is worse than no picker.
                    box.prop(settings, "patrol_path")
                    if not settings.patrol_path:
                        box.label(text="A patrol needs a route",
                                  icon="ERROR")
            # The same flag means "disabled" to a generator and "asleep" to a
            # fixed creature, so the entry that created the object decides the
            # label. `npc_type` is what separates the two.
            box = layout.box()
            if (getattr(settings, "kind", "") == KIND_NPC
                    and int(getattr(settings, "npc_type", 0))
                    in DORMANT_NPC_TYPES):
                box.prop(settings, "dormant")
            else:
                box.prop(settings, "inactive")
            # `Not on hard difficulty` is not drawn: it writes
            # AVPGENFLAG_NOTDIFFICULTY3, a bit the game defines and never reads.
            # Only placed objects honour the difficulty bits, through the
            # separate OBJECT_FLAG_NOTDIFFICULTY set.
            # `npc_type` is an enum, so its identifier is a string: comparing it
            # to the number 9 was always false and the turret's ammo field
            # quietly disappeared when the property became an enum.
            if (getattr(settings, "kind", "") == KIND_NPC
                    and int(getattr(settings, "npc_type", 0)) == 9):
                # The turret's only ammunition is this field: the engine takes
                # it from the generator's spare bytes and overrides its own
                # default, so leaving it at zero leaves the gun empty.
                box.prop(settings, "sentry_ammo")

        if kind == KIND_WEIGHTED:
            # The fifteen weights belong to THIS object: it is the one that
            # writes a GENEXSET. They were drawn under Global Generator Data,
            # which carries the budget and no weights at all, so the panel was
            # editing fields on a marker that the engine never reads them from.
            box = layout.box()
            box.label(text="Spawn Weights", icon="MESH_UVSPHERE")
            box.label(text="The engine rolls against the sum", icon="INFO")
            box.label(text="Aliens")
            for field in ("mix_drone", "mix_predalien", "mix_praetorian"):
                box.prop(settings, field)
            box.label(text="Marines")
            for field in ("mix_pulse_marine", "mix_flame_marine",
                          "mix_smart_marine", "mix_sadar_marine",
                          "mix_grenade_marine", "mix_minigun_marine",
                          "mix_pistol_marine"):
                box.prop(settings, field)
            box.label(text="Civilians")
            for field in ("mix_shotgun_civilian", "mix_pistol_civilian",
                          "mix_flame_civilian", "mix_unarmed_civilian",
                          "mix_molotov_civilian"):
                box.prop(settings, field)
            if not any(getattr(settings, f)
                       for f in ("mix_drone", "mix_predalien",
                                 "mix_praetorian", "mix_pulse_marine")):
                # Not an error: `Objsetup.cpp:3105` gives a weightless generator
                # the level's default creature, which is a legitimate setup.
                box.label(text="No weights: the level's default creature",
                          icon="INFO")

            timing = layout.box()
            timing.label(text="Timing", icon="TIME")
            timing.prop(settings, "use_own_rate")
            column = timing.column()
            column.enabled = settings.use_own_rate
            column.prop(settings, "own_rate")
            column.prop(settings, "own_rate_increase")
            timing.prop(settings, "use_own_limit")
            column = timing.column()
            column.enabled = settings.use_own_limit
            column.prop(settings, "own_max_npcs")

        if kind == KIND_MISSION_OBJECTIVE:
            box = layout.box()
            box.label(text="Mission Objective", icon="CHECKMARK")
            box.prop(settings, "objective_possible")
            # `objective_complete` is not drawn: the goal ends the level in the
            # same frame, so the text is never seen. Retail sends it as a Text
            # Message and delays the goal (Time Delay). Old scenes still write
            # their stored value.
            if not settings.objective_possible:
                box.label(text='Starts impossible: send "on, code 6" first, then "on"',
                          icon="INFO")
            box.label(text="One objective per level", icon="INFO")
            # Said in the panel, not only in the tooltip: an objective that
            # never completes looks like a broken export, and the missing
            # piece is a switch.
            box.label(text="Needs a switch to complete it", icon="ERROR")

        if kind in (KIND_AREA_SWITCH, KIND_MULTI_SWITCH):
            # The targets are what the switch is for, so they come first; the
            # behavior is how it decides to send them.
            _draw_switch_targets(layout, settings, kind)

            box = layout.box()
            box.label(text="Behavior", icon="TIME")
            box.prop(settings, "switch_mode")
            if settings.switch_mode in ("0", "4", "5"):
                box.prop(settings, "switch_time")
            box.prop(settings, "switch_rest_on")

        if kind == KIND_LINK_SWITCH:
            box = layout.box()
            box.label(text="Link Switch", icon="TRIA_RIGHT")
            box.label(text="Always ready: the linked switches are the condition",
                      icon="INFO")
            _draw_switch_targets(layout, settings, kind)

            links = layout.box()
            links.label(text="Linked Switches", icon="LINKED")
            contributors = switch_contributors(obj, context)
            if contributors:
                for other, kind in contributors:
                    row = links.row(align=True)
                    row.label(
                        text=f"{other.name}  ({_SWITCH_KIND_LABELS[kind]})",
                        icon="LINKED")
                links.label(
                    text=f"{len(contributors)} linked switch(es)", icon="INFO")
                links.label(
                    text="Derived from the switches that target this one",
                    icon="INFO")
                links.label(
                    text="Fires its target while every one of them is on",
                    icon="INFO")
            else:
                links.label(
                    text="No switch targets this gate yet", icon="INFO")
                links.label(
                    text="Empty: fires its target at once",
                    icon="INFO")

        if kind == KIND_SELF_DESTRUCT:
            box = layout.box()
            box.label(text="Self Destruct", icon="ERROR")
            box.prop(settings, "self_destruct_timer")
            box.label(text="Needs a switch to arm it", icon="INFO")

        if kind == KIND_MESSAGE:
            box = layout.box()
            box.label(text="Message", icon="INFO")
            box.prop(settings, "message_string")
            game_directory = _game_directory(context)
            # Show what the number selects, from the game's own language.txt.
            # The catalogue is the one the film names come from (cached on the
            # file stamps), so a redraw only does a dictionary lookup.  With a
            # Film Number set that number replaces the text index below, so the
            # message number is not what would be printed then.
            if not settings.film:
                text = _message_text(game_directory, int(settings.message_string))
                if text:
                    box.label(text=text[:78], icon="TEXT")
            box.prop(settings, "message_shown_at_start")
            # A film and a text line share one field in the file, so the film
            # number replaces the text index rather than adding to it.
            box.prop(settings, "film")
            # The enum that would have offered these could not register, so the
            # list is shown as a hint and the number is typed. It is scanned
            # once per session: the folder is the authority and the artist can
            # install another copy of the game without reopening Blender.
            if _scan_films(game_directory):
                shown = ", ".join(str(n) for n in _film_numbers_hint())
                box.label(text=f"Films in the game: {shown}", icon="FILE_MOVIE")
                # The game's own text table is the only description a film has:
                # `message25.smk` says nothing, but the line and the level it
                # belongs to do. Only looked up once a film is chosen -- the table
                # is cached, but there is no reason to ask for it otherwise.
                name = (_scan_film_names(game_directory).get(int(settings.film))
                        if settings.film else None)
                if name:
                    box.label(text=name[:78], icon="TEXT")
            elif game_directory:
                box.label(text="No FMVs folder in the Game Directory",
                          icon="ERROR")
            if settings.film:
                box.label(text="The text line goes with the film", icon="INFO")
                box.label(text="Every FMV screen shows the same film",
                          icon="INFO")
            # Said in the panel, because the name of the field suggests the
            # opposite and the engine will not show anything on its own.
            box.label(text="A switch shows it, with code 2", icon="ERROR")


        if kind == KIND_PARTICLE_GENERATOR:
            box = layout.box()
            box.label(text="Particle Generator", icon="PARTICLES")
            # The emitter is directional: the engine rotates every particle's
            # velocity by this object's own rotation, so where the arrow points
            # is where the sparks go. Said here because nothing on screen shows
            # it and the field has no widget of its own.
            box.label(text="Particles leave along the object's rotation",
                      icon="ORIENTATION_GLOBAL")
            box.prop(settings, "particle_type")
            if settings.particle_type == "0":
                box.prop(settings, "particle_frequency")
                box.prop(settings, "particle_probability")
            else:
                box.prop(settings, "particle_quantity")
            box.prop(settings, "particle_speed")
            box.prop(settings, "particle_active")

            sound = layout.box()
            sound.label(text="Sound", icon="SPEAKER")
            sound.prop(settings, "particle_sound")
            # Imported here and not at the top of draw: an unconditional
            # relative import runs for every kind of object, and the tests load
            # this module standalone, where there is no package to be relative
            # to. _sound_items has always imported it lazily for that reason.
            from . import sounds

            if settings.particle_sound != sounds.NONE_CHOICE:
                # The same button a placed sound offers, and the same operator:
                # it reads whichever field the object's kind uses.
                sound.prop(settings, "particle_sound_outer")
                sound.prop(settings, "particle_sound_inner")
                sound.prop(settings, "particle_sound_volume")
                sound.prop(settings, "particle_sound_pitch")
                sound.prop(settings, "particle_sound_loop")
                sound.operator("object.rif_audition_sound", icon="PLAY",
                               text="Play")
            if settings.particle_type in ("0", "3"):
                box.label(text="This one lights the room", icon="INFO")
            if settings.particle_type == "0" and settings.particle_probability == 0:
                box.label(text="0% means almost never", icon="ERROR")
            if settings.particle_speed <= 0:
                # Every particle stays put and they overlap, so the result reads
                # as one particle no matter how many are made.
                box.label(text="Speed 0 piles them up: looks like one",
                          icon="ERROR")

        if kind == KIND_DEATH_VOLUME:
            box = layout.box()
            box.label(text="Kill Volume", icon="ERROR")
            box.prop(settings, "death_damage")
            if settings.death_damage == 0:
                box.label(text="0 kills outright", icon="INFO")
            box.prop(settings, "death_starts_on")
            box.prop(settings, "death_collision_required")
            box.label(text="The object's bounds are the volume", icon="INFO")

        if kind == KIND_GLOBAL_GENERATOR:
            box = layout.box()
            box.label(text="Spawning Budget", icon="OPTIONS")
            box.prop(settings, "max_npcs")
            box.prop(settings, "npcs_per_minute")
            # `BH_GENER.C:189` turns the whole generator system off when the
            # rate is zero, and nothing in the game says so -- the level simply
            # has no enemies. Said here, where the number is typed, as well as
            # by the validator, which only speaks once the level is exported.
            if settings.npcs_per_minute <= 0:
                box.label(text="0 switches every generator off",
                          icon="ERROR")
            if settings.max_npcs <= 0:
                box.label(text="0 lets nothing spawn at all", icon="ERROR")
            box.prop(settings, "npc_acceleration")
            box.prop(settings, "hive_state_change_time")

            box = layout.box()
            box.label(text="Default Creature",
                      icon="ARMATURE_DATA")
            box.prop(settings, "enemy_kind")
            box = layout.box()
            box.label(text="Global", icon="ERROR")
            box.label(text="The game reads a single GLOGENDC")

        if kind == KIND_WAYPOINT:
            box = layout.box()
            box.label(text="Volume", icon="CUBE")

        if kind == KIND_SOUND:
            box = layout.box()
            box.label(text="Sound", icon="SPEAKER")
            box.prop(settings, "sound_wav", text="")
            # The radius is the object's size, so it is reported rather than
            # typed: scale the sphere in the viewport and this follows.
            scale = obj.matrix_world.to_scale()
            radius = (abs(scale.x) + abs(scale.y) + abs(scale.z)) / 3.0
            box.label(text=f"Outer range: {radius * 1000.0:.0f} mm "
                           f"(the sphere's size)")
            box.prop(settings, "sound_inner_fraction")
            box.prop(settings, "sound_volume")
            box.prop(settings, "sound_pitch")
            row = box.row(align=True)
            row.prop(settings, "sound_autoplay")
            row.prop(settings, "sound_loop")
            box.operator("object.rif_audition_sound", icon="PLAY", text="Play")

        if kind in (KIND_PICKUP, KIND_OBJECT):
            # The fields SimpleStrategy carries that nothing exposed until now.
            box = layout.box()
            box.label(text="Placed Object", icon="CUBE")
            if kind == KIND_PICKUP:
                box.prop(settings, "pickup_variant")
            box.prop(settings, "object_mass")
            box.prop(settings, "object_integrity")
            # `object_heavy` is not drawn: it writes bit 0x10 of the strategy flags,
            # which is `SimStratFlag_SmallExplosion` (`Strachnk.hpp:175`), so ticking
            # it made the object explode when destroyed. No retail pickup carries an
            # explosion bit -- the flamethrower and its fuel explode because the
            # engine sets the type itself (`PVISIBLE.C:1192`, `:1209`). The property
            # stays so old .blend files export the same bytes they always did.

        if kind == KIND_PATROL_PATH:
            layout.prop(settings, "patrol_closed")

        # Offered only where the engine reads the chunk: a fan, a lift or a
        # track takes a path that ignores it, so showing the list there would
        # promise a behaviour the export cannot write.
        if alt_locations_supported(obj):
            _draw_alt_locations(layout, obj)


def menu_draw(self, context):
    """Draw the AvP submenu: categories, then the existing helper entries."""
    layout = self.layout
    # Alphabetical, because a menu is looked at far more often than it is
    # reasoned about, and a fixed order means the eye can learn where things are.
    for category, label in sorted(CATEGORY_LABELS, key=lambda row: row[1]):
        layout.menu(CATEGORY_MENUS[category].bl_idname, text=label,
                    icon="COLLECTION_NEW")


class RIF_PT_material_avp(bpy.types.Panel):
    """AvP properties of a material, on the Material tab.

    Kept separate from the object panel because the corona is a property of the
    surface, not of the object: one mesh can be part housing and part glow, and
    the engine asks the polygon, not the object, which it is.
    """

    bl_label = "AvP Material"
    bl_idname = "RIF_PT_material_avp"
    bl_space_type = "PROPERTIES"
    bl_region_type = "WINDOW"
    bl_context = "material"

    @classmethod
    def poll(cls, context):
        """Only shown when a material is being edited."""
        return context.material is not None

    def draw(self, context):
        """Draw the surface flags this format understands."""
        material = context.material
        layout = self.layout

        box = layout.box()
        box.label(text="Light Corona", icon="LIGHT_SUN")
        box.prop(material, "rif_material_light_corona")
        if getattr(material, "rif_material_light_corona", False):
            box.label(text="Drawn as a flare that faces the camera",
                      icon="INFO")
            box.label(text="Its position is the center of its polygon",
                      icon="INFO")
            box.label(text="Needs a light on the object to do anything",
                      icon="INFO")

        box = layout.box()
        box.label(text="Invisible Barrier", icon="MOD_MASK")
        box.prop(material, "rif_material_invisible")
        if getattr(material, "rif_material_invisible", False):
            box.label(text="Not drawn, but still solid", icon="INFO")
            box.label(text="Players and NPCs stop at it; bullets pass through",
                      icon="INFO")

        box = layout.box()
        box.label(text="Surface", icon="IMAGE_RGB_ALPHA")
        invisible = bool(getattr(material, "rif_material_invisible", False))
        if invisible:
            box.label(text="Invisible: nothing is drawn, so nothing to blend",
                      icon="INFO")
        else:
            box.prop(material, "rif_material_transparent")
            if getattr(material, "rif_material_transparent", False):
                box.label(text="Blended at 50 %: the engine has no other value",
                          icon="INFO")
            box.prop(material, "rif_material_two_sided")
            box.prop(material, "rif_material_unlit")

class RIF_PT_world_audio(bpy.types.Panel):
    """Audio settings for the current level, kept on the scene's World.

    The folder belongs to the level rather than to the add-on, and a .blend can
    hold several scenes, so the World -- which is stored per scene -- is where
    it goes. The audio itself lives in the game's shared fastfile, so any of the
    listed folders works and a custom level needs none of its own.
    """

    bl_label = "AvP Level Settings"
    bl_idname = "RIF_PT_world_audio"
    bl_space_type = "PROPERTIES"
    bl_region_type = "WINDOW"
    bl_context = "world"

    @classmethod
    def poll(cls, context):
        """Only meaningful once the scene has a World to store it on."""
        return context.scene.world is not None

    def draw(self, context):
        """Draw the folder, and say what happens without one."""
        from .sounds import SOUND_DIRECTORY_PROP

        layout = self.layout
        world = context.scene.world
        layout.use_property_split = True
        layout.use_property_decorate = False
        layout.prop(world, SOUND_DIRECTORY_PROP)
        if not getattr(world, SOUND_DIRECTORY_PROP, ""):
            layout.label(text="Sounds will not resolve without a folder",
                         icon="ERROR")

        box = layout.box()
        box.label(text="Sky", icon="WORLD")
        box.prop(world, "rif_sky_colour")
        box.prop(world, "rif_stars_in_sky")

        box = layout.box()
        box.label(text="Abilities", icon="OUTLINER_OB_ARMATURE")
        box.prop(world, "rif_predator_grappling_hook")
        box.prop(world, "rif_marine_jetpack")
        box.label(text="The other weapons are always available", icon="INFO")


class RIF_PT_texture_animation(bpy.types.Panel):
    """Animated UVs for one material on this object."""

    bl_label = "AvP Texture Animation"
    bl_idname = "RIF_PT_texture_animation"
    bl_space_type = "PROPERTIES"
    bl_region_type = "WINDOW"
    bl_context = "object"
    bl_options = {"DEFAULT_CLOSED"}
    bl_description = "Animated UVs for one material on this object."

    @classmethod
    def poll(cls, context):
        """Every mesh can carry an object-level texture animation."""
        obj = context.active_object
        return obj is not None and obj.type == "MESH"

    def draw(self, context):
        """Draw the object-level tracks and their frame UV layers."""
        layout = self.layout
        obj = context.active_object
        tracks = getattr(obj, "rif_texanims", ())
        if not tracks:
            layout.label(text="No texture animation on this object", icon="INFO")
        for index, track in enumerate(tracks):
            box = layout.box()
            box.prop(track, "material")
            box.prop(track, "base_uv")
            box.prop(track, "speed_fps")
            box.prop(track, "uv_interpolation")
            box.prop(track, "loop")
            frames = track.frames
            box.label(
                text=f"{len(frames) + 1} frame(s): Base UV + {len(frames)} layer(s)",
                icon="INFO")
            if frames:
                if int(track.preview_frame) > len(frames):
                    track.preview_frame = len(frames)
                box.prop(track, "preview_frame")
            for frame_number, frame in enumerate(frames, start=1):
                row = box.row(align=True)
                row.prop(frame, "uv_layer", text=f"Frame {frame_number}")
            row = box.row(align=True)
            add = row.operator("rif.anim_frame_add", icon="ADD",
                               text="Add Frame")
            add.track_index = index
            take = row.operator("rif.anim_frame_remove", icon="REMOVE",
                                text="Remove Frame")
            take.track_index = index
            take.frame_index = (int(track.preview_frame) - 1
                                if track.preview_frame > 0 else -1)
            remove = box.operator(
                "rif.anim_track_remove", text="Remove Texture Animation",
                icon="X")
            remove.track_index = index
        layout.operator("rif.anim_track_add", text="Add Texture Animation",
                        icon="ADD")
        if any(getattr(mat, "rif_anim_frames", None)
               for mat in bpy.data.materials):
            layout.operator("rif.anim_migrate_legacy", icon="IMPORT")


CLASSES = (
    RIF_AnimFrame,
    RIF_TexAnimFrame,
    RIF_TexAnimTrack,
    RIF_OT_anim_track_add,
    RIF_OT_anim_track_remove,
    RIF_OT_anim_frame_add,
    RIF_OT_anim_frame_remove,
    RIF_OT_anim_migrate_legacy,
    RIF_PT_texture_animation,
    RIF_PT_module,
    # Before the settings that carry a collection of them.
    RIF_SwitchTarget,
    RIF_ModuleLink,
    RIF_OT_module_link_add,
    RIF_OT_module_link_auto,
    RIF_OT_module_link_remove,
    RIF_OT_switch_target_add,
    RIF_OT_switch_target_remove,
    RIF_OT_alt_location_select,
    RIF_PlaceableSettings,
    RIF_PT_placeable,
    *PLACEABLE_OPERATORS.values(),
    *CATEGORY_MENUS.values(),
    RIF_PT_world_audio,
    # The corona is a surface, so it lives on the Material tab.
    RIF_PT_material_avp,
)


def register_placeables():
    """Register the placeable objects, their menus and their properties."""
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    # Registered here rather than at module scope: the collection needs
    # RIF_ModuleLink to have an rna type, which only exists once the class
    # above has been registered. At module scope it fails to register and every
    # following test sees an Object without the property.
    bpy.types.Object.rif_module_links = bpy.props.CollectionProperty(
        type=RIF_ModuleLink,
        description=(
            "Modules this one is linked to, used when Link Mode is By List. A "
            "link is mutual: the engine derives the visibility graph from the "
            "tree, so a one-sided entry still joins both ways"))
    bpy.types.Object.rif_links_as_listed = bpy.props.BoolProperty(
        name="As Listed",
        description=(
            "Export these links just as they stand here, in any Link Mode: in "
            "this order, and only from this module to the others. Convert to "
            "AvP Objects turns this on"),
        default=False)
    # Same reason: RIF_AnimFrame has no rna type until it is registered.
    bpy.types.Material.rif_anim_frames = bpy.props.CollectionProperty(
        type=RIF_AnimFrame,
        description=(
            "Frames of a UV animation for this material, captured from a triangle "
            "that uses it. Frame 0 is the resting pose; the exporter writes the "
            "others as offsets from it"))
    bpy.types.Object.rif_texanims = bpy.props.CollectionProperty(
        type=RIF_TexAnimTrack,
        description=(
            "Texture animation tracks on this object. Each track belongs to a "
            "material; frame 0 is the Base UV layer and later frames live in "
            "their own UV layers, so the original UV is never edited"))
    # The sound folder belongs to the level, and a .blend holds several scenes,
    # so it lives on the World rather than in the addon preferences.
    bpy.types.World.rif_sky_colour = bpy.props.FloatVectorProperty(
        name="Sky",
        description=(
            "The level's sky, as a colour: the engine has no sky texture, it "
            "fills the void with this. Retail's commonest value is a very dark "
            "grey, 30 of 255, which is what this default is"),
        subtype="COLOR", size=3, min=0.0, max=1.0,
        default=(0.0129, 0.0129, 0.0129))
    bpy.types.World.rif_stars_in_sky = bpy.props.BoolProperty(
        name="Stars",
        description=(
            "Scatter a starfield across the sky. Retail sets it on 25 of its "
            "57 levels"),
        default=False)
    bpy.types.World.rif_predator_grappling_hook = bpy.props.BoolProperty(
        name="Grappling Hook",
        description=(
            "Give the Predator its grappling hook. Off by default, and off in "
            "the engine's own defaults -- it changes how the race plays more "
            "than the other weapons do"),
        default=False)
    bpy.types.World.rif_marine_jetpack = bpy.props.BoolProperty(
        name="Marine Jetpack",
        description="Give the Marine a jetpack",
        default=False)
    bpy.types.World.rif_sound_directory = bpy.props.EnumProperty(
        name="Sound Directory",
        description=(
            "Folder this level's sounds come from. The audio itself is in the "
            "shared common.ffl, so any folder works - a level that sets none "
            "has sounds that cannot resolve"),
        items=lambda self, context: _sound_folder_items(self, context),
    )
    # Per-module flags, read from the engine rather than guessed. Kept on the
    # object because that is what the engine checks.
    bpy.types.Object.rif_module_sky = bpy.props.BoolProperty(
        name="Open Sky",
        description=(
            "This module is under open sky. The engine draws the sky only when "
            "a module the player is standing in carries this, so without it the "
            "sky colour in World > AvP Level Settings does nothing. Note that a "
            "starfield, if enabled for the level, replaces the clouds rather "
            "than joining them"),
        default=False)
    bpy.types.Object.rif_module_fog = bpy.props.BoolProperty(
        name="Fog",
        description="Fog fills this module",
        default=False)
    bpy.types.Object.rif_ai_master = bpy.props.StringProperty(
        name="Cluster Head",
        description=(
            "Name of the module that heads the AI cluster this one belongs to. A "
            "cluster is several modules the engine treats as ONE AI node: one entry in "
            "its navigation graph, one waypoint list, one set of entry points to its "
            "neighbours. Leave it empty and this module is its own node, which is what "
            "92% of retail objects are. Stored by name, like the Links list, so a "
            "renamed or deleted head leaves a stale entry: the panel and Validate "
            "Level both report it"),
        default="")
    bpy.types.Object.rif_module_airduct = bpy.props.BoolProperty(
        name="Air Duct",
        description=(
            "An air duct. Aliens always crawl here, the far AI treats it as a "
            "duct rather than a room, and the clearance a bot needs is halved "
            "-- which is what lets one fit through a space the player cannot"),
        default=False)
    bpy.types.Object.rif_module_stairs = bpy.props.BoolProperty(
        name="Stairs",
        description=(
            "Stairs. The engine makes a bot here walk straight at its target "
            "and ignore waypoints, because it otherwise snags on the small "
            "polygons of a staircase. The engine's own comment calls this a "
            "hack, so mark only actual staircases"),
        default=False)
    bpy.types.Object.rif_video_screen = bpy.props.BoolProperty(
        name="Video Screen",
        description=(
            "Makes this object an I_BehaviourVideoScreen, the only type that "
            "reaches `add_videoscreen` (Objsetup.cpp:2092). That is what lets the "
            "film be heard as well as seen: its volume comes from the nearest "
            "video screen (FmvCutscenes.cpp:98), so an object of any other type "
            "plays the film in silence. A screen cannot also light the room -- the "
            "engine gives an object one strategy, and the video screen's light "
            "code is unreachable -- so put a placed light beside it for light"),
        default=False)
    bpy.types.Object.rif_module_door = bpy.props.BoolProperty(
        name="Door",
        description=(
            "This module is a door. The engine moves it along the shape it "
            "already has, so the geometry is the door and the strategy only "
            "says how it behaves"),
        default=False)
    bpy.types.Object.rif_module_door_locked = bpy.props.BoolProperty(
        name="Locked",
        description=(
            "Takes the locked path (Objsetup.cpp:1831), so the door sits still "
            "until a switch opens it. A locked door does not react to the player "
            "walking up to it; that is what Proximity is for, and it only works "
            "on an unlocked door"),
        default=True)
    bpy.types.Object.rif_module_door_proximity = bpy.props.BoolProperty(
        name="Opens on Approach",
        description=(
            "Opens when something comes near (Objsetup.cpp:1919). This is the "
            "branch taken when Locked is OFF; a locked door ignores it. 136 of "
            "the 417 retail doors carry this bit alongside Locked, where it "
            "takes effect only once the door is unlocked"),
        default=True)
    bpy.types.Object.rif_module_door_open = bpy.props.BoolProperty(
        name="Starts Open",
        description=(
            "The door begins in the open state. Objsetup.cpp:1870 reads this "
            "bit as exactly that: state = I_door_open when it is set, I_door "
            "when it is not. Only 6 of the 417 retail doors set it"),
        default=False)
    # This is `DoorFlag_Lift`. The name is kept in the tooltip because the flag
    # in the file still says Lift, but the label does not: the flag selects the
    # path with no proximity test, and a door is a module that only morphs in
    # place, so nothing rides a car and nothing lifts.
    bpy.types.Object.rif_module_door_lift = bpy.props.BoolProperty(
        name="Switch Only",
        description=(
            "DoorFlag_Lift (Objsetup.cpp:1915). Opened only by RequestState from "
            "a switch, a trigger or a lift: this path has no proximity test, so "
            "the player can never open the door by walking up to it. Despite the "
            "flag's name the door does not ride a car, because a door is a "
            "module and only morphs in place between its open and closed shapes. "
            "This is the only path that honours Starts open, and it wins over "
            "Opens on approach; Locked and Horizontal are ignored here. 215 of "
            "the 417 retail doors take this path"),
        default=False)
    bpy.types.Object.rif_module_door_horizontal = bpy.props.BoolProperty(
        name="Horizontal",
        description=(
            "The door lies flat, like a hatch (Objsetup.cpp:1836). Only 6 of "
            "the 417 retail doors carry it"),
        default=False)
    bpy.types.Object.rif_module_door_open_seconds = bpy.props.FloatProperty(
        name="Open Time (s)",
        description=(
            "How long it takes to open. Retail uses 1.0 for 74 per cent of "
            "its doors. The field is one byte of tenths, so 25.5 s is the "
            "ceiling"),
        default=1.0, min=0.0, max=25.5)
    bpy.types.Object.rif_module_door_close_seconds = bpy.props.FloatProperty(
        name="Close Time (s)",
        description=(
            "How long it takes to close. Retail uses 0.5 for 89 per cent of "
            "its doors"),
        default=0.5, min=0.0, max=25.5)
    bpy.types.Object.rif_placeable = bpy.props.PointerProperty(
        type=RIF_PlaceableSettings)


def unregister_placeables():
    """Undo everything register_placeables() did."""
    del bpy.types.Object.rif_texanims
    del bpy.types.Material.rif_anim_frames
    del bpy.types.World.rif_sound_directory
    del bpy.types.Object.rif_placeable
    # The module flags, in the reverse order to their creation.
    del bpy.types.Object.rif_module_sky
    del bpy.types.Object.rif_module_fog
    del bpy.types.Material.rif_material_unlit
    del bpy.types.Material.rif_material_two_sided
    del bpy.types.Material.rif_material_transparent
    del bpy.types.Object.rif_object_mass
    # The fragment sound carried by an imported model, beside the enum the
    # author picks from.
    del bpy.types.Object.rif_fragment_sound_wav
    del bpy.types.Object.rif_light_indestructible
    del bpy.types.Object.rif_light_mass
    del bpy.types.Object.rif_ai_master
    del bpy.types.Object.rif_links_as_listed
    del bpy.types.Object.rif_module_airduct
    del bpy.types.Object.rif_module_stairs
    del bpy.types.Object.rif_video_screen
    del bpy.types.Object.rif_module_door
    del bpy.types.Object.rif_module_door_locked
    del bpy.types.Object.rif_module_door_proximity
    del bpy.types.Object.rif_module_door_open
    del bpy.types.Object.rif_module_door_lift
    del bpy.types.Object.rif_module_door_horizontal
    del bpy.types.Object.rif_module_door_open_seconds
    del bpy.types.Object.rif_module_door_close_seconds
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
