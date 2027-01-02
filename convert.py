"""Turn a level opened with BlendRIF into objects this add-on can export.

BlendRIF leaves what it read from the file on each object, in Custom Properties
whose names start with `avp_`. The settings here are Blender properties whose
names start with `rif_`. Convert to AvP Objects fills in the second from the
first.

Only the Custom Properties are read, so a scene saved earlier converts too, and
BlendRIF does not have to be installed.

Materials need nothing: BlendRIF already writes the texture's name into
`RIM_PATH`, the property the export reads (`rif/texture_library.py`).
"""
from collections import Counter

import bpy
from mathutils import Matrix

from .placeables import (MARKER_PROP, OBJECT_TYPE_MODULE, OBJECT_TYPE_NONE,
                         OBJECT_TYPE_SIMPLE, PLAYER_START_MARKER)
from .rif import lighting as rif_lighting
from .rif.builder import OBJECT_FLAGS_PROP
from .rif.chunks.module import (MODULE_FLAG_AIRDUCT, MODULE_FLAG_FOG,
                                MODULE_FLAG_SKY, MODULE_FLAG_STAIRS)
from .rif.types import meters_to_rif

# What has been converted on an object, as words with a space between. An object
# is converted once: after that its settings are the user's, and pressing the
# button again must not put the file's values back over them.
CONVERTED_PROP = "rif_converted"

# OBJHEAD1's flag for a placed object. Any other mesh in the file is a module:
# the game asks for this flag alone (`Projload.cpp`, where it counts the
# modules), and 170 modules of the shipped levels have no flag at all.
OBJECT_FLAG_PLACED = 0x00000400

MODULE_SWITCHES = (
    (MODULE_FLAG_AIRDUCT, "rif_module_airduct"),
    (MODULE_FLAG_STAIRS, "rif_module_stairs"),
    (MODULE_FLAG_SKY, "rif_module_sky"),
    (MODULE_FLAG_FOG, "rif_module_fog"),
)

# The Power BlendRIF gives a light of full brightness.
IMPORTED_FULL_POWER_W = 100.0

# Meshes BlendRIF makes from a shape that has no place of its own in the level:
# the pieces of something that breaks, the shut shape of a door, and shapes the
# file only names. Exported as they are, each would stand in the level as a room.
SHAPES_WITHOUT_A_PLACE = ("fragment", "morph", "named_resource")

# What BlendRIF opens only when its box is ticked: the box, in the order they
# have in its window, and the names it gives to what the box lets in.
BOXES_OFF_BY_DEFAULT = (
    ("Import Waypoints", ("waypoint",)),
    ("Import Morph", ("morph",)),
    ("Import Fragments", ("fragment",)),
    ("Import Switches", ("switch",)),
    ("Import Kill Zones", ("kill_zone",)),
    ("Import Objectives", ("message", "mission_objective", "self_destruct")),
    ("Import Alt. Locations", ("alt_location",)),
    ("Import Particle Generators", ("particle_generator",)),
)


# The bits of a door's strategy (`DoorFlags`), and the switch for each.
DOOR_SWITCHES = (
    (0x01, "rif_module_door_locked"),
    (0x02, "rif_module_door_proximity"),
    (0x04, "rif_module_door_open"),
    (0x08, "rif_module_door_lift"),
    (0x10, "rif_module_door_horizontal"),
)

# What the game gives a module that has a second shape and no strategy
# (`Objsetup.cpp`, where `add_prox_door` is called without one): it opens when
# somebody comes near, takes a second to open and half a second to shut.
# Nearly half of the doors in the shipped levels are of this kind.
DOOR_WITHOUT_STRATEGY = (0x02, 10, 5)

# Why a module with a second shape is left as it is, and the words for it.
DOORS_LEFT = (
    ("door with a switch of its own", "worked by a switch of their own"),
    ("door with another behavior", "with a behavior that is not a door's"),
    ("door with more than two shapes", "with more than two shapes"),
    ("door without its shut shape",
     "whose shut shape was not opened (Import Morph in BlendRIF)"),
    ("door with no second shape",
     "with a door's behavior and no second shape in the file"),
    ("door whose shut shape does not fit", "whose shut shape does not fit"),
)


def convert_objects(objects):
    """Convert `objects`; return `(done, names_kept, waiting)`.

    `done` counts meshes by the type they got, and the rest by what they are.
    `names_kept` lists the objects that could not have their own name back.
    `waiting` counts what the file had that is not converted yet, by the name
    BlendRIF gives it.
    """
    done = Counter()
    names_kept = []
    waiting = Counter()
    for obj in objects:
        kind = obj.get("avp_type")
        if obj.type == "MESH" and ("avp_obj_flags" in obj
                                   or kind in SHAPES_WITHOUT_A_PLACE):
            if _first_time(obj, "type"):
                done[_convert_type(obj, kind)] += 1
                if not _give_name_back(obj):
                    names_kept.append(obj.name)
            if "avp_strat_type" in obj and obj.get("avp_strat_name") != "door":
                waiting["behavior"] += 1
        elif "avp_decal_id" in obj:
            # A stain on a wall, shown as a small mesh of its own.
            if (_first_time(obj, "type")
                    and not obj.is_property_set("rif_object_type")):
                obj.rif_object_type = OBJECT_TYPE_NONE
            waiting["decal"] += 1
        elif kind == "light" and obj.type == "LIGHT":
            if _first_time(obj, "light"):
                _convert_light(obj)
                done["light"] += 1
        elif kind == "player_start":
            if _first_time(obj, "start"):
                _convert_player_start(obj)
                done["start"] += 1
        elif kind is not None:
            waiting[str(kind).replace("_", " ")] += 1
    # A link is a name, so every object needs its own name back first.
    levels = _meshes_by_level(objects)
    without, hiding = _convert_links(levels)
    _convert_ai_groups(levels)
    if without:
        waiting["module link list"] = without
    doors, not_doors = _convert_doors(objects)
    if doors:
        done["door"] = doors
    waiting.update(not_doors)
    if hiding:
        # Only a door can be open, so what any other module hides is drawn.
        by_name = {obj.name: obj for obj in objects}
        # Rows of a list from the file only: a row added by hand starts as -1.
        hiders = {link.target_name for obj in objects
                  if obj.type == "MESH" and obj.rif_links_as_listed
                  for link in obj.rif_module_links if link.hidden_rows}
        not_a_door = sum(1 for name in hiders if name in by_name
                         and not by_name[name].rif_module_door)
        if not_a_door:
            done["hiding modules"] = not_a_door
    return done, names_kept, waiting


# What BlendRIF keeps of a level's settings on the level's main collection, and
# the switch of the World for each.
WORLD_SWITCHES = (
    ("avp_env_avpenvir_stars_in_sky", "rif_stars_in_sky"),
    ("avp_env_avpenvir_predator_grappling_hook", "rif_predator_grappling_hook"),
    ("avp_env_avpenvir_marine_jetpack", "rif_marine_jetpack"),
)
SKY_COLOUR = tuple(f"avp_env_avpenvir_sky_{name}"
                   for name in ("red", "green", "blue"))
# What the game takes for each channel when the file has no record of the sky.
SKY_WITHOUT_RECORD = 200


def _set_general_light(world, value):
    """Make the World's background give the general light a level had.

    The export takes the general light from the World's Color and Strength.
    Blender's own World is a grey that makes 13 of 255, and most shipped levels
    have none at all, so a level left with it comes out brighter everywhere.
    The file counts 256 to one step of 255.
    """
    tree = world.node_tree if world.use_nodes else None
    for node in (tree.nodes if tree is not None else ()):
        if node.type == "BACKGROUND":
            node.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
            node.inputs["Strength"].default_value = max(
                0, min(255, round(value / 256))) / 255.0
            return True
    return False


def _has_rooms(main):
    """True for the main collection of a level.

    The file of a creature or a weapon has a name and a general light as well,
    and may be opened beside a level. It has no module, and every level has.
    """
    return any("avp_obj_flags" in obj
               and obj.get("avp_type") not in SHAPES_WITHOUT_A_PLACE
               and not int(obj["avp_obj_flags"]) & OBJECT_FLAG_PLACED
               for obj in main.all_objects)


def convert_level_settings(scene):
    """Give the World the sky, the abilities and the general light of the level.

    The export takes them from the scene's World. Without this every opened
    level goes out with the same dark grey sky, no stars, no grappling hook, no
    jetpack and the general light of Blender's own World. A World has one set of
    them, so with two levels in the scene none is taken.

    Returns what the World was given, as words, or nothing. A World without a
    Background node cannot take the general light.
    """
    world = scene.world
    levels = [main for main in scene.collection.children_recursive
              if "avp_env_level_name" in main and _has_rooms(main)]
    if world is None or len(levels) != 1 or not _first_time(world, "level"):
        return ()
    level = levels[0]

    def to_linear(byte):
        """Return the colour value Blender keeps for a byte of the file."""
        value = max(0, min(255, int(byte))) / 255.0
        return (value / 12.92 if value <= 0.04045
                else ((value + 0.055) / 1.055) ** 2.4)

    world.rif_sky_colour = [to_linear(level.get(name, SKY_WITHOUT_RECORD))
                            for name in SKY_COLOUR]
    for theirs, ours in WORLD_SWITCHES:
        setattr(world, ours, bool(level.get(theirs, 0)))
    given = ("sky", "abilities")
    if "avp_env_ambience_value" in level and _set_general_light(
            world, int(level["avp_env_ambience_value"])):
        given += ("general light",)
    return given


def boxes_not_ticked(objects):
    """Return the boxes of BlendRIF that nothing in the scene came from.

    BlendRIF does not say which were ticked, so the level may as well have
    nothing of that kind.
    """
    # Some fragments are opened without the box. Those have no parent.
    kinds = {obj.get("avp_type") for obj in objects
             if obj.get("avp_type") != "fragment" or "avp_frag_parent" in obj}
    return [box for box, names in BOXES_OFF_BY_DEFAULT
            if kinds.isdisjoint(names)]


def _first_time(item, step):
    """True the first time a step is asked for on an object or its data."""
    steps = str(item.get(CONVERTED_PROP, "")).split()
    if step in steps:
        return False
    item[CONVERTED_PROP] = " ".join([*steps, step])
    return True


def _convert_type(obj, kind):
    """Say what an object is to the engine, and return that type.

    Module is the default, so without this every lamp, pickup and loose piece
    goes out as a room. A type somebody has already chosen is left alone.
    """
    if "avp_obj_flags" in obj:
        obj[OBJECT_FLAGS_PROP] = int(obj["avp_obj_flags"])
    if obj.is_property_set("rif_object_type"):
        return obj.rif_object_type
    if kind in SHAPES_WITHOUT_A_PLACE:
        obj.rif_object_type = OBJECT_TYPE_NONE
    elif not int(obj["avp_obj_flags"]) & OBJECT_FLAG_PLACED:
        obj.rif_object_type = OBJECT_TYPE_MODULE
        # A Custom Property is a signed number and the air duct is the top bit,
        # so the value can be negative. The test on single bits still holds.
        flags = int(obj.get("avp_mod_flags", 0))
        for flag, name in MODULE_SWITCHES:
            setattr(obj, name, bool(flags & flag))
    else:
        obj.rif_object_type = OBJECT_TYPE_SIMPLE
    return obj.rif_object_type


def _level_of(objects):
    """Return `{object name: the name of its level's main collection}`.

    Two levels in one scene use the same names and numbers. The main
    collection of a level carries its name, and that tells them apart.
    """
    return {obj.name: main.name for main in bpy.data.collections
            if "avp_env_level_name" in main for obj in main.all_objects}


def _convert_doors(objects):
    """Make a door of every module that has a second shape.

    In the file a door is a module with two shapes. Its own shape is the door
    open. The second is the door shut, and BlendRIF opens it as a mesh of its
    own when Import Morph is ticked, in the same place and with the same
    corners. That mesh becomes the child the export writes back as the second
    shape, and the module gets the Door switch with what its strategy says.

    Returns how many doors were made, and a count by reason of the doors that
    were not.
    """
    level_of = _level_of(objects)
    # A shut shape goes to the module that has its name as it is written. Only
    # when no module has, the capitals are left out of the comparison. One
    # shipped level has a "Door" and a "door", and each has its own shape.
    named = {(level_of.get(obj.name), str(obj.get("avp_tag", "")))
             for obj in objects if obj.type == "MESH" and "avp_obj_flags" in obj}
    shut = {}
    shut_any_case = {}
    for obj in objects:
        if obj.type == "MESH" and obj.get("avp_type") == "morph":
            level = level_of.get(obj.name)
            name = str(obj.get("avp_morph_parent", ""))
            if (level, name) in named:
                shut.setdefault((level, name), []).append(obj)
            else:
                shut_any_case.setdefault((level, name.lower()), []).append(obj)
    opened = {level for level, _name in (*shut, *shut_any_case)}
    doors = 0
    waiting = Counter()
    for obj in objects:
        if (obj.type != "MESH" or "avp_obj_flags" not in obj
                or obj.rif_object_type != OBJECT_TYPE_MODULE):
            continue
        level = level_of.get(obj.name)
        name = str(obj.get("avp_tag", ""))
        shapes = (shut.get((level, name))
                  or shut_any_case.get((level, name.lower()), ()))
        strategy = obj.get("avp_strat_name")
        if not shapes:
            if strategy == "door":
                # Three shipped modules have a door's strategy and one shape.
                # Where the level has shut shapes, Import Morph was ticked.
                waiting["door with no second shape" if level in opened
                        else "door without its shut shape"] += 1
            continue
        if "avp_strat_type" in obj and strategy != "door":
            # Something else moves it, and the add-on has no setting for that.
            waiting["door with a switch of its own"
                    if obj.get("avp_switch_kind") == "switch_door"
                    else "door with another behavior"] += 1
            continue
        if len(shapes) > 1:
            waiting["door with more than two shapes"] += 1
            continue
        if not _first_time(obj, "door"):
            continue
        leaf = shapes[0]
        if (len(leaf.data.vertices) != len(obj.data.vertices)
                or any(child.type == "MESH" for child in obj.children)):
            waiting["door whose shut shape does not fit"] += 1
            continue
        flags, opens, shuts = DOOR_WITHOUT_STRATEGY
        if strategy == "door":
            flags = int(obj.get("avp_door_flags", 0))
            opens = int(obj.get("avp_door_time_open", 0))
            shuts = int(obj.get("avp_door_time_close", 0))
        obj.rif_module_door = True
        for flag, name in DOOR_SWITCHES:
            setattr(obj, name, bool(flags & flag))
        # The file counts in tenths of a second.
        obj.rif_module_door_open_seconds = opens / 10.0
        obj.rif_module_door_close_seconds = shuts / 10.0
        place = leaf.matrix_world.copy()
        leaf.parent = obj
        leaf.matrix_world = place
        doors += 1
    return doors, waiting


def _meshes_by_level(objects):
    """Return the meshes that stand in the file, as one list for each level.

    They name each other by `avp_index`, and two levels in one scene use the same
    numbers. The main collection of a level carries its name, and that tells
    them apart.
    """
    level_of = _level_of(objects)
    levels = {}
    for obj in objects:
        if obj.type == "MESH" and "avp_obj_flags" in obj and "avp_index" in obj:
            levels.setdefault(level_of.get(obj.name), []).append(obj)
    return list(levels.values())


def _convert_links(levels):
    """Give each module its list of the modules seen from it.

    The numbers in `avp_visible_modules` are the `avp_index` of other modules
    of the same level.

    Returns how many modules have no list because their level was opened with a
    BlendRIF that did not keep them. A level that has lists can hold a module
    without one: from there only the module itself is seen. The second number is
    how many modules see a door that hides others while it is shut.
    """
    without = hiding = 0
    for meshes in levels:
        rooms = [obj for obj in meshes
                 if obj.rif_object_type == OBJECT_TYPE_MODULE]
        if not any("avp_visible_modules" in obj for obj in rooms):
            without += len(rooms)
            continue
        by_number = {int(obj["avp_index"]): obj for obj in meshes}
        for obj in rooms:
            if _first_time(obj, "links"):
                _fill_links(obj, by_number)
                hiding += any(link.hidden_rows
                              for link in obj.rif_module_links)
    return without, hiding


def _fill_links(obj, by_number):
    """Fill one module's Links from its Custom Properties, unless it has some.

    The file says at a door where in the list the game goes on while that door
    is shut. A place in the list is wrong as soon as a row is added above it, so
    the row keeps how many rows are skipped instead.
    """
    if len(obj.rif_module_links):
        return
    obj.rif_links_as_listed = True
    seen = [by_number.get(int(number))
            for number in obj.get("avp_visible_modules", ())]
    go_on = [int(place) for place in obj.get("avp_visible_branches", ())]
    for row, other in enumerate(seen):
        if other is None:
            continue
        link = obj.rif_module_links.add()
        link.target_name = other.name
        place = go_on[row] if row < len(go_on) else 0
        if place >= len(seen):
            link.hidden_rows = -1
        else:
            link.hidden_rows = sum(
                peer is not None for peer in seen[row + 1:place])


def _convert_ai_groups(levels):
    """Put the modules that are one place to the AI together again.

    The file marks one module as the head, and each other module of the group
    keeps the head's number. Here it keeps the head's name, in Cluster Head.
    """
    for meshes in levels:
        heads = {int(obj["avp_index"]): obj for obj in meshes
                 if "avp_aimod_master" in obj}
        for obj in meshes:
            head = heads.get(int(obj.get("avp_aimod_slave", -1)))
            if (head is not None and obj.rif_object_type == OBJECT_TYPE_MODULE
                    and _first_time(obj, "group") and not obj.rif_ai_master):
                obj.rif_ai_master = head.name


def _convert_light(obj):
    """Give a light the Power and the reach that export as the file had them.

    The two add-ons put full brightness at a different Power, so a light left as
    it is comes out at a seventh. The Power is scaled and not set, which keeps a
    light the user has made brighter or darker since. Lights can share their
    data, and that is scaled once.
    """
    data = obj.data
    if _first_time(data, "light"):
        data.energy = rif_lighting.brightness_to_power(
            data.energy / IMPORTED_FULL_POWER_W * rif_lighting.ONE_FIXED)
    # BlendRIF keeps the reach as the distance where Blender stops the light.
    # The export asks for it in a Custom Property, in millimetres, and gives
    # every light without one the same reach.
    obj["rif_range"] = meters_to_rif(data.cutoff_distance)
    # Whether it shades the walls, moving things or both, and whether it shines.
    for ours, theirs in (("rif_light_engine_flags", "avp_engine_flags"),
                         ("rif_light_local_flags", "avp_local_flags")):
        if theirs in obj:
            obj[ours] = int(obj[theirs])


def _convert_player_start(obj):
    """Make BlendRIF's arrow the marker the export looks for.

    BlendRIF up to 1.8.9 turned the arrow the other way round: the file's matrix
    has forward in its third row, and it was read from the third column. A start
    that faces left in the game faced right in the scene, so it is turned back.
    Later versions turn it right and leave `avp_forward_from_row` on it.
    """
    obj[MARKER_PROP] = PLAYER_START_MARKER
    if obj.get("avp_forward_from_row"):
        return
    place, turn, size = obj.matrix_world.decompose()
    obj.matrix_world = Matrix.LocRotScale(place, turn.inverted(), size)


def _give_name_back(obj):
    """Give an object the name it has in the file; return False if it cannot.

    BlendRIF puts the file's name in front, and drops the letters it does not
    allow in a name. The export writes the Blender name, and the game finds the
    target of a switch by a number made from that name.
    """
    wanted = obj.get("avp_tag")
    if not wanted or obj.name == wanted:
        return True
    before = obj.name
    obj.name = wanted
    if obj.name == wanted:
        return True
    # Another object has it, or it is too long for Blender.
    obj.name = before
    return False


def _summary(done, waiting):
    """Return what was converted, and what was not, in one line."""
    counts = [(done[OBJECT_TYPE_MODULE], "module(s)"),
              (done["door"], "door(s)"),
              (done[OBJECT_TYPE_SIMPLE], "simple object(s)"),
              (done["light"], "light(s)"),
              (done["start"], "player start(s)")]
    parts = ["Converted: " + (", ".join(
        f"{count} {name}" for count, name in counts if count) or "nothing new")]
    if done["level settings"]:
        parts.append("The World has the level's sky"
                     + (", abilities and general light"
                        if done["general light"] else " and abilities"))
    if done[OBJECT_TYPE_NONE]:
        parts.append(f"{done[OBJECT_TYPE_NONE]} object(s) set to No Export")
    if done[OBJECT_TYPE_MODULE] or done[OBJECT_TYPE_SIMPLE]:
        # BlendRIF keeps these on the faces, in `avp_poly_flags`. The export
        # asks the material for them and does not read the faces.
        parts.append("Surfaces that were transparent, two-sided, unlit, "
                     "invisible or a light corona are now ordinary: set that "
                     "again in Material Properties")
    if done["hiding modules"]:
        parts.append(f"{done['hiding modules']} module(s) hide others in the "
                     "file and are not doors here, so the modules behind "
                     "them are drawn as well")
    if waiting["module link list"]:
        parts.append("The modules are NOT linked, so in the game only the "
                     "module you stand in is drawn. This version of BlendRIF "
                     "does not keep which modules are seen from which; a "
                     "newer one does")
    doors_left = [f"{waiting[kind]} {words}"
                  for kind, words in DOORS_LEFT if waiting[kind]]
    if doors_left:
        parts.append("Doors left as plain modules: " + ", ".join(doors_left))
    others = sorted((kind, count) for kind, count in waiting.items()
                    if kind not in dict(DOORS_LEFT))
    if others:
        parts.append("Not converted: " + ", ".join(
            f"{count} {kind}(s)" for kind, count in others))
    return ". ".join(parts)


class RIF_OT_convert_objects(bpy.types.Operator):
    """Make a level opened with BlendRIF editable and ready to export"""

    bl_idname = "object.rif_convert_objects"
    bl_label = "Convert to AvP Objects"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        """Convert the scene and report what was left."""
        from .operators import _report

        done, names_kept, waiting = convert_objects(
            list(context.scene.objects))
        given = convert_level_settings(context.scene)
        if given:
            done["level settings"] = 1
            done["general light"] = int("general light" in given)
        if not done and not waiting:
            if any(CONVERTED_PROP in obj for obj in context.scene.objects):
                _report(self, {"INFO"},
                        "Everything from BlendRIF is already converted")
            else:
                _report(self, {"WARNING"},
                        "Nothing here was opened with BlendRIF")
            return {"CANCELLED"}
        if names_kept:
            _report(self, {"WARNING"},
                    f"{len(names_kept)} object(s) keep the name BlendRIF gave "
                    f"them, because their own name is taken or too long: "
                    + ", ".join(names_kept[:4]))
        boxes = boxes_not_ticked(context.scene.objects)
        if boxes:
            _report(self, {"WARNING"},
                    "The level may hold more than was opened. BlendRIF leaves "
                    "these out unless their box is ticked: "
                    + ", ".join(boxes))
        # A warning, because every opened level loses something.
        _report(self, {"WARNING"}, _summary(done, waiting))
        return {"FINISHED"}
