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

from .placeables import (OBJECT_TYPE_MODULE, OBJECT_TYPE_NONE,
                         OBJECT_TYPE_SIMPLE)
from .rif.chunks.module import (MODULE_FLAG_AIRDUCT, MODULE_FLAG_FOG,
                                MODULE_FLAG_SKY, MODULE_FLAG_STAIRS)

# What has been converted on an object, as words with a space between. An object
# is converted once: after that its settings are the user's, and pressing the
# button again must not put the file's values back over them.
CONVERTED_PROP = "rif_converted"

# OBJHEAD1's flag for a module. Any other mesh in the file is a placed object.
OBJECT_FLAG_MODULE = 0x00000200

MODULE_SWITCHES = (
    (MODULE_FLAG_AIRDUCT, "rif_module_airduct"),
    (MODULE_FLAG_STAIRS, "rif_module_stairs"),
    (MODULE_FLAG_SKY, "rif_module_sky"),
    (MODULE_FLAG_FOG, "rif_module_fog"),
)

# Meshes BlendRIF makes from a shape that has no place of its own in the level:
# the pieces of something that breaks, the open shape of a door, and shapes the
# file only names. Exported as they are, each would stand in the level as a room.
SHAPES_WITHOUT_A_PLACE = ("fragment", "morph", "named_resource")


def convert_objects(objects):
    """Convert `objects`; return `(done, names_kept, waiting)`.

    `done` counts the objects by the type they got. `names_kept` lists the
    objects that could not have their own name back. `waiting` counts what the
    file had that is not converted yet, by the name BlendRIF gives it.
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
            if "avp_strat_type" in obj:
                waiting["behavior"] += 1
        elif kind is not None:
            waiting[str(kind).replace("_", " ")] += 1
    return done, names_kept, waiting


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
    if obj.is_property_set("rif_object_type"):
        return obj.rif_object_type
    if kind in SHAPES_WITHOUT_A_PLACE:
        obj.rif_object_type = OBJECT_TYPE_NONE
    elif int(obj["avp_obj_flags"]) & OBJECT_FLAG_MODULE:
        obj.rif_object_type = OBJECT_TYPE_MODULE
        # A Custom Property is a signed number and the air duct is the top bit,
        # so the value can be negative. The test on single bits still holds.
        flags = int(obj.get("avp_mod_flags", 0))
        for flag, name in MODULE_SWITCHES:
            setattr(obj, name, bool(flags & flag))
    else:
        obj.rif_object_type = OBJECT_TYPE_SIMPLE
    return obj.rif_object_type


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
    parts = [f"Converted {done[OBJECT_TYPE_MODULE]} module(s) and "
             f"{done[OBJECT_TYPE_SIMPLE]} simple object(s)"]
    if done[OBJECT_TYPE_NONE]:
        parts.append(f"{done[OBJECT_TYPE_NONE]} set to No Export")
    if waiting:
        parts.append("Not converted: " + ", ".join(
            f"{count} {kind}" for kind, count in sorted(waiting.items())))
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
        if not done and not waiting:
            _report(self, {"WARNING"},
                    "Nothing here was opened with BlendRIF")
            return {"CANCELLED"}
        if names_kept:
            _report(self, {"WARNING"},
                    f"{len(names_kept)} object(s) keep the name BlendRIF gave "
                    f"them, because their own name is taken or too long: "
                    + ", ".join(names_kept[:4]))
        _report(self, {"WARNING"} if waiting else {"INFO"},
                _summary(done, waiting))
        return {"FINISHED"}
