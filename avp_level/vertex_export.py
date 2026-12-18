# SPDX-License-Identifier: GPL-3.0-or-later

"""Module vertex or UV export; every unrelated source byte stays intact."""

from array import array
import base64
import hashlib
import math
import os
import shutil
import struct
import sys
import tempfile

import bpy
from mathutils import Matrix, Vector

from .avp_fields import game_marker, classify, read_edits
from .geometry import quat_to_mat
from .geometry import extract_polygons
from .level_validation import read_level, check_geometry_range
from .material_copies import counted_name
from .parsers.shapes import OBJHEAD_OFF_POS, parse_objhead1
from .raw_rif import MAX_RIF_BYTES, source_from_text, walk_tree, reader_boundary
from .session_log import report as _report
from .utils import log


def _array_bytes(values):
    if sys.byteorder != "little":
        values.byteswap()
    return values.tobytes()


def coordinate_bytes(mesh):
    values = array("f", [0]) * (len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", values)
    return _array_bytes(values)


def mesh_signature(mesh, include_uv=True, include_material=True, counts=None, material_count=None,
                   include_uv_names=True, uv_names=None):
    """Identify topology/UV/material changes separately from moved vertices."""
    digest = hashlib.sha256()
    counts = counts or (len(mesh.vertices), len(mesh.edges), len(mesh.polygons), len(mesh.loops))
    digest.update(struct.pack("<4I", *counts))
    for collection, property_name, width, count in (
        (mesh.edges, "vertices", 2, counts[1]), (mesh.loops, "vertex_index", 1, counts[3]),
        (mesh.polygons, "loop_total", 1, counts[2]), (mesh.polygons, "material_index", 1, counts[2]),
    ):
        if property_name == "material_index" and not include_material:
            continue
        values = array("i", [0]) * (len(collection) * width)
        collection.foreach_get(property_name, values)
        digest.update(_array_bytes(values[:count * width]))
    if not include_uv_names:
        # without the names, the number of UV maps must still count: an added or removed map is a change (whole_shape names it)
        digest.update(struct.pack("<I", len(mesh.uv_layers)))
    for index, layer in enumerate(mesh.uv_layers):
        if include_uv_names:
            name = uv_names[index] if uv_names is not None and index < len(uv_names) else layer.name
            digest.update(name.encode("utf-8") + b"\0")
        if include_uv:
            values = array("f", [0]) * (len(layer.data) * 2)
            layer.data.foreach_get("uv", values)
            digest.update(_array_bytes(values[:counts[3] * 2]))
    if include_material:
        # each slot by the level material it stands for: Blender's copy of one (a pasted module's ".003") counts as that one
        # (material_copies.py), so a copy is never a change of material
        for material in list(mesh.materials)[:material_count]:
            digest.update(counted_name(material).encode("utf-8") + b"\0")
    return digest.hexdigest()


def topology_signature_matches(mesh, saved, counts=None):
    """Compare topology without UV names while accepting older saved imports."""
    signature = saved.get("topology_signature_without_uv_names")
    if signature is not None:
        return mesh_signature(mesh, include_uv=False, include_material=False, counts=counts,
                              include_uv_names=False) == signature
    # Older imports hash the one UV layer created by geometry.py as "UVMap".
    return mesh_signature(mesh, include_uv=False, include_material=False, counts=counts,
                          uv_names=("UVMap",)) == saved.get("topology_signature")


def uv_signature_matches(mesh, saved, counts=None, material_count=None):
    """Compare UV-independent mesh data without treating a UV-layer rename as a material edit."""
    signature = saved.get("uv_signature_without_uv_names")
    if signature is not None:
        return mesh_signature(mesh, include_uv=False, counts=counts, material_count=material_count,
                              include_uv_names=False) == signature
    legacy = saved.get("uv_signature")
    if legacy is None:
        return False
    return mesh_signature(mesh, include_uv=False, counts=counts, material_count=material_count,
                          uv_names=("UVMap",)) == legacy


def baseline(obj):
    coordinates = coordinate_bytes(obj.data)
    encoded = base64.b64encode(coordinates).decode("ascii")
    return {
        "coordinates": [encoded[i:i + 256] for i in range(0, len(encoded), 256)],
        "signature": mesh_signature(obj.data),
        "mesh_counts": [len(obj.data.vertices), len(obj.data.edges),
                        len(obj.data.polygons), len(obj.data.loops)],
        "matrix": [value for row in obj.matrix_world for value in row],
        "modifiers": [(modifier.name, modifier.type) for modifier in obj.modifiers],
        "uv_signature": mesh_signature(obj.data, include_uv=False),
        "uv_signature_without_uv_names": mesh_signature(obj.data, include_uv=False, include_uv_names=False),
        "uv_coordinates": _encoded_uvs(obj.data),
        "uv_mapping": list(obj.data.get("avp_blender_plugin_uv_mapping", ())),
        "topology_signature": mesh_signature(obj.data, include_uv=False, include_material=False),
        "topology_signature_without_uv_names": mesh_signature(
            obj.data, include_uv=False, include_material=False, include_uv_names=False),
        "material_names": [counted_name(material) for material in obj.data.materials],   # as mesh_signature counts them
        "material_indices": [polygon.material_index for polygon in obj.data.polygons],
    }


def _uv_bytes(mesh):
    if len(mesh.uv_layers) != 1:
        raise ValueError("UV export requires the original single UVMap layer")
    values = array("f", [0]) * (len(mesh.loops) * 2)
    mesh.uv_layers[0].data.foreach_get("uv", values)
    return _array_bytes(values)


def _encoded_uvs(mesh):
    encoded = base64.b64encode(_uv_bytes(mesh)).decode("ascii")
    return [encoded[i:i + 256] for i in range(0, len(encoded), 256)]


def baseline_coordinates(saved, vertex_count, label, key="coordinates", width=12):
    parts = saved[key]
    expected_length = ((vertex_count * width + 2) // 3) * 4
    if (not isinstance(parts, list)
            or any(not isinstance(part, str) or not 1 <= len(part) <= 256 for part in parts)
            or sum(len(part) for part in parts) != expected_length):
        raise ValueError(f"{label}: invalid preserved vertex coordinates")
    return base64.b64decode("".join(parts), validate=True)


def _texel(value, size, flip=False):
    if not isinstance(size, int) or size <= 0:
        raise ValueError("Preserved UV texture size is invalid")
    reason = "UV texel is not finite or is past the furthest the game keeps (\u00b116,777,216)"
    if not math.isfinite(value):
        raise ValueError(reason)
    try:
        value = round(((1 - value) if flip else value) * size - 0.5)
        packed = struct.pack("<f", value)
    except (OverflowError, struct.error) as error:
        raise ValueError(reason) from error
    stored = struct.unpack("<f", packed)[0]
    if not math.isfinite(stored) or not -16777216 <= stored <= 16777216:
        raise ValueError(reason)
    return packed


def _update_uvs(original, result, shape, obj, saved, base=None, sizes=None):
    """Write the moved UVs. `base` is the UV state the moves are measured from (the import's, or with texture picks the
    pick-adjusted one); `sizes` gives the new image size of each picked source polygon, whose UVs are in that image's space."""
    mesh = obj.data
    initial = base if base is not None else baseline_coordinates(saved, len(mesh.loops), obj.name,
                                                                 "uv_coordinates", 8)
    current = _uv_bytes(mesh)
    mapping = saved["uv_mapping"]
    if not isinstance(mapping, list) or len(mapping) != len(mesh.loops) * 5:
        raise ValueError(f"{obj.name}: missing preserved UV mapping; re-import the level")
    uv_nodes = [node for node in shape.children or () if node.identifier == b"SHPUVCRD"]
    if len(uv_nodes) != 1:
        raise ValueError(f"{obj.name}: missing or ambiguous SHPUVCRD")
    uv_node = uv_nodes[0]
    from .geometry import extract_uvs
    lists = extract_uvs(original[uv_node.offset + 12:uv_node.offset + uv_node.size])
    offsets = {}
    position = uv_node.offset + 16
    for index, pairs in enumerate(lists):
        position += 4
        for corner in range(len(pairs)):
            offsets[index, corner] = position
            position += 8
    proposals = {}
    changed = set()
    for loop, (before, after) in enumerate(zip(struct.iter_unpack("<2f", initial),
                                              struct.iter_unpack("<2f", current))):
        polygon, index, corner, width, height = mapping[loop * 5:loop * 5 + 5]
        if sizes and str(polygon) in sizes:
            width, height = sizes[str(polygon)]
        key = index, corner
        if key not in offsets:
            if before != after:
                raise ValueError(f"{obj.name}: polygon {polygon} has no editable stored UV")
            continue
        if before != after:
            packed = b"".join(
                _texel(after[axis], size, flip=axis == 1) if before[axis] != after[axis]
                else original[offsets[key] + axis * 4:offsets[key] + axis * 4 + 4]
                for axis, size in enumerate((width, height)))
            changed.add(key)
        else:
            packed = original[offsets[key]:offsets[key] + 8]
        proposals.setdefault(key, set()).add(packed)
    writes = 0
    for key in sorted(changed):
        if len(proposals[key]) != 1:
            raise ValueError(f"{obj.name}: shared UV list {key[0]} corner {key[1]} disagrees; edit all linked corners together")
        packed = next(iter(proposals[key]))
        position = offsets[key]
        if packed == original[position:position + 8]:
            raise ValueError(f"{obj.name}: UV list {key[0]} corner {key[1]} rounds to no texel change")
        result[position:position + 8] = packed
        writes += 1
        log.info("UV export %s: SHPUVCRD list %s corner %s at byte %s -> %s; no stored derived fields changed",
                 obj.name, *key, position, struct.unpack("<2f", packed))
    return writes


def _unit_normal(vector, label):
    normal = vector.normalized()
    if not all(math.isfinite(value) for value in normal) or normal.length == 0:
        raise ValueError(f"{label}: the edit collapses a polygon; no valid unit normal")
    return normal


def _newell(points):
    normal = [0.0, 0.0, 0.0]
    for index, point in enumerate(points):
        following = points[(index + 1) % len(points)]
        normal[0] += (point.y - following.y) * (point.z + following.z)
        normal[1] += (point.z - following.z) * (point.x + following.x)
        normal[2] += (point.x - following.x) * (point.y + following.y)
    return Vector(normal)


def _covering_radius(points, centre=(0, 0, 0)):
    distance = max(math.sqrt(sum((point[i] - centre[i]) ** 2 for i in range(3)))
                   for point in points)
    packed = struct.pack("<f", distance)
    radius = struct.unpack("<f", packed)[0]
    if radius < distance:
        bits = struct.unpack("<I", packed)[0] + 1
        radius = struct.unpack("<f", struct.pack("<I", bits))[0]
    check_geometry_range((radius,), "Rebuilt shape radius", radius=True)
    return radius


def _update_derived_geometry(original, result, shape, moved_index, label):
    def required(identifier):
        matches = [node for node in shape.children or () if node.identifier == identifier]
        if len(matches) != 1:
            raise ValueError(f"{label}: missing or ambiguous {identifier.decode()} for geometry editing")
        return matches[0]

    vertex_node = required(b"SHPRAWVT")
    polygon_node = required(b"SHPPOLYS")
    pn_node = required(b"SHPPNORM")
    vn_node = required(b"SHPVNORM")
    header = required(b"SHPHEAD1")
    points = list(struct.iter_unpack("<3i", result[vertex_node.offset + 12:vertex_node.offset + vertex_node.size]))
    check_geometry_range(points[moved_index], f"{label} vertex {moved_index}")
    polygons = extract_polygons(original[polygon_node.offset + 12:polygon_node.offset + polygon_node.size])
    if (any(node.identifier == b"SHPMRGDT" for node in shape.children or ())
            and any(poly["normal_index"] != poly["poly_idx"] for poly in polygons)):
        raise ValueError(f"{label}: merged geometry needs canonical polygon-normal indices")
    if (pn_node.size - 12) // 12 != len(polygons) or (vn_node.size - 12) // 12 != len(points):
        raise ValueError(f"{label}: preserved normal counts disagree with geometry")
    affected = [poly for poly in polygons if moved_index in poly["verts"]]
    if not affected:
        raise ValueError(f"{label}: the moved vertex is not used by any polygon")
    normal_uses = {}
    for poly in polygons:
        normal_uses.setdefault(poly["normal_index"], []).append(poly["poly_idx"])
    updated_normals = {}
    touched_vertices = set()
    for poly in affected:
        index = poly["normal_index"]
        if len(normal_uses[index]) != 1:
            raise ValueError(f"{label}: shared polygon-normal slots cannot be changed independently")
        if not 0 <= index < len(polygons):
            raise ValueError(f"{label}: invalid polygon-normal index")
        polygon_points = [Vector(points[corner]) for corner in poly["verts"]]
        old = Vector(struct.unpack_from("<3f", original, pn_node.offset + 12 + index * 12))
        normal = (polygon_points[1] - polygon_points[0]).cross(polygon_points[2] - polygon_points[0])
        if old.length == 0:
            normal = _newell(polygon_points)
            log.warning("%s polygon %s: old normal was zero; using Newell with positive census winding",
                        label, poly["poly_idx"])
        elif normal.length == 0:
            normal = _newell(polygon_points)
            log.info("%s polygon %s: degenerate first three corners; using Newell",
                     label, poly["poly_idx"])
        normal = _unit_normal(normal, f"{label} polygon {poly['poly_idx']}")
        if sum(normal[i] * old[i] for i in range(3)) < 0:
            normal.negate()
        struct.pack_into("<3f", result, pn_node.offset + 12 + index * 12, *normal)
        updated_normals[index] = normal
        touched_vertices.update(poly["verts"])
    vertex_sums = {vertex: Vector((0, 0, 0)) for vertex in touched_vertices}
    for poly in polygons:
        neighbours = touched_vertices.intersection(poly["verts"])
        if not neighbours:
            continue
        normal = Vector(struct.unpack_from("<3f", result, pn_node.offset + 12 + poly["normal_index"] * 12))
        for vertex in neighbours:
            vertex_sums[vertex] += normal
    for vertex, normal in sorted(vertex_sums.items()):
        if normal.length == 0:
            log.warning("%s vertex %s: adjacent normals cancel; writing the zero average", label, vertex)
        else:
            normal.normalize()
        if not all(math.isfinite(value) for value in normal):
            raise ValueError(f"{label}: invalid averaged vertex normal")
        struct.pack_into("<3f", result, vn_node.offset + 12 + vertex * 12, *normal)

    bounds = struct.unpack_from("<6i", original, header.offset + 48)
    old_radius = struct.unpack_from("<f", original, header.offset + 44)[0]
    point = points[moved_index]
    centre_nodes = [node for node in shape.children or () if node.identifier == b"SHPCENTR"]
    outside = (any(point[i] < bounds[i * 2 + 1] or point[i] > bounds[i * 2] for i in range(3))
               or math.sqrt(sum(value * value for value in point)) > old_radius)
    if len(centre_nodes) == 1:
        old_centre = struct.unpack_from("<3i", original, centre_nodes[0].offset + 12)
        old_centre_radius = struct.unpack_from("<f", original, centre_nodes[0].offset + 24)[0]
        outside = outside or math.sqrt(sum((point[i] - old_centre[i]) ** 2 for i in range(3))) > old_centre_radius
    if outside:
        centre_node = required(b"SHPCENTR")
        extents = tuple(value for axis in range(3)
                        for value in (max(bounds[axis * 2], point[axis]),
                                      min(bounds[axis * 2 + 1], point[axis])))
        struct.pack_into("<f", result, header.offset + 44,
                         max(old_radius, _covering_radius([point])))
        struct.pack_into("<6i", result, header.offset + 48, *extents)
        struct.pack_into("<f", result, centre_node.offset + 24,
                         max(old_centre_radius, _covering_radius([point], old_centre)))
    check_geometry_range(struct.unpack_from("<6i", result, header.offset + 48),
                         f"{label} rebuilt SHPHEAD1 extents")
    check_geometry_range((struct.unpack_from("<f", result, header.offset + 44)[0],),
                         f"{label} SHPHEAD1 radius", radius=True)
    for centre_node in centre_nodes:
        check_geometry_range((struct.unpack_from("<f", result, centre_node.offset + 24)[0],),
                             f"{label} SHPCENTR radius", radius=True)
    log.info("%s derived fields: polygon normals %s; vertex normals %s; bounds/radii grown=%s; stored centre and baked SHPVTINT unchanged",
             label, sorted(updated_normals), sorted(touched_vertices), outside)


def _check_scaled_bounds(decoded, header, position, environment_scale):
    """The edited shape's radius and extents, on their own and placed in the world, must stay inside the game's signed range."""
    bounds = struct.unpack_from("<6i", decoded, header.offset + 48)
    radius = struct.unpack_from("<f", decoded, header.offset + 44)[0]
    if radius * environment_scale >= 2147483648:
        raise ValueError("The edited shape's scaled radius exceeds the game's signed range")
    for i, bound in enumerate(bounds):
        if (not -2147483648 <= bound * environment_scale < 2147483648
                or not -2147483648 <= (bound + position[i // 2]) * environment_scale < 2147483648):
            raise ValueError("The edited module's scaled local/world bounds exceed the game's signed range")


def _origin_move(obj, saved, initial, current, scale):
    """The centre edit. Return the object's new origin in the world (a Blender vector) when moving the origin is ALL that changed:
    the rotation and scale are the saved ones, and every vertex moved by exactly the opposite amount, so the shape stands
    where it stood. Return None for anything else (a moved object, or a moved origin with other edits)."""
    values = saved["matrix"]
    if (not isinstance(values, list) or len(values) != 16
            or not all(isinstance(value, (int, float)) and math.isfinite(value) for value in values)):
        return None
    before = Matrix([values[row * 4:row * 4 + 4] for row in range(4)])
    after = obj.matrix_world
    if any(abs(after[row][column] - before[row][column]) > 1e-6 for row in range(3) for column in range(3)):
        return None
    if tuple(after[3]) != (0.0, 0.0, 0.0, 1.0) or tuple(before[3]) != (0.0, 0.0, 0.0, 1.0):
        return None
    delta = Vector((after[0][3] - before[0][3], after[1][3] - before[1][3], after[2][3] - before[2][3]))
    try:
        local = before.to_3x3().inverted() @ delta
    except ValueError:
        return None
    if len(initial) != len(current) or len(current) == 0 or len(current) % 12 or not all(math.isfinite(value) for value in local):
        return None
    old = array("f")
    new = array("f")
    old.frombytes(initial)
    new.frombytes(current)
    if sys.byteorder != "little":
        old.byteswap()
        new.byteswap()
    # Float noise is allowed (a quarter of a game unit, or the float's own rounding at large coordinates), no more.
    tolerance = max(0.25 * scale, 4e-7 * max(max(abs(value) for value in old), max(abs(value) for value in new)))
    if max(abs(value) for value in local) <= tolerance:
        return None
    for index, value in enumerate(new):
        if not math.isfinite(value) or abs((value - old[index]) + local[index % 3]) > tolerance:
            return None
    return Vector((after[0][3], after[1][3], after[2][3]))


def _recentre_shape(original, result, shape, object_header, placement, origin, scale, label):
    """Write the moved centre. The game measures a shape from its object's position, so the new centre is the Blender origin, in
    whole game units: the object's position becomes that point and every vertex moves by the same amount the other way, so
    the shape stays where it was. Only a shape with no rotation is done: with a rotation the vertices would need rounding.
    Returns what the final range check and the log need."""
    if not all(abs(value) < 1e-6 for value in placement.quat[:3]) or abs(abs(placement.quat[3]) - 1.0) > 1e-6:
        raise ValueError(f"{label}: moving the centre of a rotated shape is not supported yet")
    # Blender's X, Y, Z are the game's X, Z, -Y (the import's axis swap, undone)
    game = (origin.x / scale, -origin.z / scale, origin.y / scale)
    if not all(math.isfinite(value) and abs(value) <= 16777216 for value in game):
        raise ValueError(f"{label}: the new centre is further out than the game keeps (16,777,216 units)")
    position_offset = object_header.offset + 12 + OBJHEAD_OFF_POS
    old_position = struct.unpack_from("<3i", original, position_offset)
    shift = tuple(round(game[axis]) - old_position[axis] for axis in range(3))
    if shift == (0, 0, 0):
        raise ValueError(f"{label}: the new centre is the same game point as the old one")
    children = {node.identifier: [] for node in shape.children or ()}
    for node in shape.children or ():
        children[node.identifier].append(node)
    for identifier in (b"SHPRAWVT", b"SHPHEAD1"):
        if len(children.get(identifier, ())) != 1:
            raise ValueError(f"{label}: missing or ambiguous {identifier.decode()} for a centre edit")
    if len(children.get(b"SHPCENTR", ())) > 1:
        raise ValueError(f"{label}: ambiguous SHPCENTR for a centre edit")
    vertex_node = children[b"SHPRAWVT"][0]
    header = children[b"SHPHEAD1"][0]
    points = [tuple(point[axis] - shift[axis] for axis in range(3))
              for point in struct.iter_unpack("<3i", original[vertex_node.offset + 12:vertex_node.offset + vertex_node.size])]
    if not points:
        raise ValueError(f"{label}: the shape has no vertices")
    position = tuple(old_position[axis] + shift[axis] for axis in range(3))
    bounds = struct.unpack_from("<6i", original, header.offset + 48)
    new_bounds = tuple(bounds[index] - shift[index // 2] for index in range(6))
    # Every number is checked before the first one is written
    check_geometry_range([value for point in points for value in point] + list(position) + list(new_bounds), f"{label} moved centre")
    radius = _covering_radius(points)
    for index, point in enumerate(points):
        struct.pack_into("<3i", result, vertex_node.offset + 12 + index * 12, *point)
    struct.pack_into("<3i", result, position_offset, *position)
    struct.pack_into("<6i", result, header.offset + 48, *new_bounds)
    struct.pack_into("<f", result, header.offset + 44, radius)
    for centre_node in children.get(b"SHPCENTR", ()):
        centre = struct.unpack_from("<3i", original, centre_node.offset + 12)
        moved = tuple(centre[axis] - shift[axis] for axis in range(3))
        check_geometry_range(moved, f"{label} moved SHPCENTR")
        struct.pack_into("<3i", result, centre_node.offset + 12, *moved)
    return header, position, label, shift


def _is_copy_name(name, original):
    """True when `name` is what Blender calls a copy of `original` (Shift+D, Ctrl+C / Ctrl+V): the same name and .001, .002 ..."""
    rest = name[len(original):] if name.startswith(original) else ""
    return len(rest) >= 4 and rest[0] == "." and rest[1:].isascii() and rest[1:].isdecimal()


def _copy_refusal(first, second, node, raw):
    """The words that stop Export when two objects stand for one object of the level: a copy keeps its original's link to the level,
    and Export can't add an object to a level. They say which one is the copy, why nothing was saved, and what to do about it. "Module"
    is door_morph.is_module's rule. Only a door's closed pose is ever opened by the game, so the pose's name is offered only when the
    level object both copies stand for is a door (door_morph._kind_of's rule, read on that one chunk; the review's NIT 3)."""
    from .avp_fields import classify
    from .door_morph import POSE_SUFFIX, is_module
    try:
        module = node is not None and is_module(raw, node)
    except (ValueError, struct.error):
        module = False   # no readable placement header: no module, so no closed pose is offered
    try:
        door = module and classify(node, raw) == "door"
    except (ValueError, struct.error, KeyError, IndexError):
        door = False   # its strategy can't be read: no closed pose is offered
    kind, add = ("module", "a module") if module else ("placed object", "an object")
    if _is_copy_name(first.name, second.name) or _is_copy_name(second.name, first.name):
        copy, original = (first, second) if _is_copy_name(first.name, second.name) else (second, first)
        words = (f"Nothing was saved: {copy.name} is a copy of {original.name} (both stand for one {kind} of the level), and Export "
                 f"can't add {add} to a level. Delete {copy.name}")
        if door:
            words += f"; or, if it is meant as {original.name}'s closed pose (a door's second shape), rename it {original.name}{POSE_SUFFIX}"
        return words
    # a copy given a name of its own: the names can't tell which one is the copy, so both are named
    words = (f"Nothing was saved: {first.name} and {second.name} stand for one {kind} of the level, so one of them is a copy, and "
             f"Export can't add {add} to a level. Delete the copy")
    if door:
        words += (f"; or, if the copy is meant as a door's closed pose, rename it {first.name}{POSE_SUFFIX} if it is the copy of "
                  f"{first.name}, or {second.name}{POSE_SUFFIX} if it is the copy of {second.name}")
    return words


def export_bytes(scene, text):
    """The bytes to save: one module vertex, stored module UVs and RIM texture picks (together, any of them), or new geometry on its own."""
    from .light_export import plan_lights
    from .session_log import write
    _checked_source(text)   # before any edit is read
    plan = plan_lights(scene, text)
    data = _export(scene, text, plan)[0]
    if plan.skipped:
        message = "Skipped edits: " + "; ".join(dict.fromkeys(plan.skipped))
        log.warning(message)
        write("WARNING", message)
    return data


@reader_boundary("REBINFF2 export")
def _export(scene, text, light_plan=None):
    """Returns the bytes and the module objects whose edits they hold (the ones that need their snapshot refreshed afterwards)."""
    original, tree, record = _checked_source(text)
    # Parts of the source the reader can't read are left as they are (their bytes are copied through unchanged); the bytes
    # saved are checked last, after every writer (vertex, UV, texture, door, light and field edits, bitmap names), so no
    # path can write inside such a part or make another part unreadable.
    unread_before = []
    read_level(original, skipped=unread_before)
    def finish(data, objects):
        from .texture_import import apply_bitmap_names
        saved = apply_bitmap_names(text, data)
        _check_unread_kept(original, tree, unread_before, saved)
        return saved, objects
    # the chunks the reader named ("shape N" / "object N": the Nth REBSHAPE / RBOBJECT of the level)
    order = {kind: [n.offset for n in tree.children or () if n.identifier == ident]
             for kind, ident in (("shape", b"REBSHAPE"), ("object", b"RBOBJECT"))}
    unread_shapes, unread_objects = set(), set()
    for item in unread_before:
        kind, _, number = item["name"].partition(" ")
        number = number.split(" ", 1)[0]
        if kind in order and number.isdigit() and 0 < int(number) <= len(order[kind]):
            (unread_shapes if kind == "shape" else unread_objects).add(order[kind][int(number) - 1])
    from .light_export import plan_lights
    if light_plan is None:
        light_plan = plan_lights(scene, text, original, tree, record)
    placements = record.get("placements")
    if not isinstance(placements, dict):
        raise ValueError("Re-import this level with the vertex-export version first")
    scale = record.get("scale")
    if not isinstance(scale, (int, float)) or not math.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid preserved import scale")
    bpy.context.view_layer.update()
    nodes = {node.offset: node for node in walk_tree(tree)}
    collections = [collection for collection in bpy.data.collections
                   if collection.get("avp_blender_plugin_source_text") == text.name]
    if len(collections) != 1:
        raise ValueError("The preserved level collection is missing or duplicated")
    from .level_sync import export_line, held_outside, held_words, kept_line, kept_words, stale_line, stale_words
    for obj in held_outside(scene, text):
        light_plan.skipped.append(export_line(obj, held_words(obj)))
    for obj in collections[0].all_objects:
        if kept_words(obj) and obj.get("avp_blender_plugin_source_text") == text.name:
            light_plan.warnings.append(kept_line(obj))
    for obj in collections[0].all_objects:
        if obj.type == 'MESH' and obj.get("avp_blender_plugin_source_text") != text.name:
            light_plan.skipped.append(f"{obj.name}: separate new objects are not exportable; add geometry in Edit Mode")
    objects = {}
    pose_objects = []     # a door's stored second pose, edited in place
    new_poses = []        # (door, copy named <door>_MORPH): a second pose to add
    from . import door_morph
    for obj in scene.objects:
        if obj.get("avp_blender_plugin_source_text") != text.name:
            continue
        if obj.type != 'MESH':
            if obj in light_plan.objects:
                continue
            if held_words(obj):
                light_plan.skipped.append(export_line(obj, held_words(obj)))
                continue
            if obj.get("avp_blender_plugin_data_chunk_offset") is not None:
                node = nodes.get(obj["avp_blender_plugin_data_chunk_offset"])
                if node is None:
                    raise ValueError(f"{obj.name}: invalid game-data marker")
                if node.identifier in (b"VIOBJECT", b"SOUNDOB2", b"AVPCABLE", b"PARGENER", b"AVPSTART", b"PLACHIER"):
                    name, location, half = game_marker(original, node, scale)
                    expected = Matrix.LocRotScale(Vector(location), None, Vector(half))
                    if obj.parent is not None or obj.constraints or obj.matrix_basis != expected:
                        label = {"area_switch": "area", "damage_volume": "damage-volume",
                                 "self_destruct": "self-destruct", "message": "message",
                                 "mission": "mission", "sound": "sound", "cable": "cable",
                                 "particle": "particle", "start": "player-start",
                                 "hierarchy": "placed-hierarchy", "binary_switch": "binary-switch",
                                 "multi_switch": "multi-target-switch",
                                 "linked_switch": "linked-switch"}[classify(node, original)]
                        light_plan.skipped.append(f"{obj.name}: editing {label} markers is not supported")
                else:
                    offset = node.offset + (16 if node.identifier == b"STDLIGHT" else 12)
                    x, y, z = struct.unpack_from("<3i", original, offset)
                    if tuple(obj.location) != tuple(Vector((x * scale, z * scale, -y * scale))):
                        light_plan.skipped.append(f"{obj.name}: moving game markers is not supported")
            continue
        obj.update_from_editmode()
        if door_morph.is_pose_object(obj):
            if held_words(obj):
                light_plan.skipped.append(export_line(obj, held_words(obj)))
            else:
                pose_objects.append(obj)
            continue
        offset = obj.get("avp_blender_plugin_object_chunk_offset")
        if offset is None and obj.get("avp_blender_plugin_type") == "morph":
            continue   # the importer's study copy of a morph target ("Import Morph"), not part of the level
        if isinstance(offset, int) and offset in objects:
            # TWO OBJECTS ON ONE PLACEMENT: one is a copy (Shift+D and Ctrl+C / Ctrl+V keep the module's placement). A copy of a door
            # named <door>_MORPH (any letter case) is a second pose to add
            other = objects[offset]
            if door_morph.pose_name_matches(other.name, obj.name):
                new_poses.append((other, obj))
                continue
            if door_morph.pose_name_matches(obj.name, other.name):
                objects[offset] = obj
                new_poses.append((obj, other))
                continue
            # a copy named as a pose that pairs with no door: skipped by name, saying the closest door and why (the owner, 11-29: "let's
            # make it smart to tell you that"); the other one is the module, and the rest of the level is still written
            for copy, module in ((obj, other), (other, obj)):
                words = door_morph.unpaired_pose_words(copy)
                if words is not None:
                    light_plan.skipped.append(f"{copy.name}: {words}")
                    objects[offset] = module
                    break
            else:
                # any other copy: nothing is saved, and the words say what to do (_copy_refusal; a closed pose is offered for a door only)
                raise ValueError(_copy_refusal(obj, other, nodes.get(offset), original))
            continue
        if not isinstance(offset, int) or str(offset) not in placements:
            raise ValueError(f"{obj.name}: missing preserved placement")
        objects[offset] = obj
    if {str(offset) for offset in objects} != set(placements):
        raise ValueError("Imported geometry was added or removed; vertex-only export cannot save that")

    result = bytearray(light_plan.raw)
    changes = []
    recentred = []
    uv_writes = 0
    texture_writes = 0
    edited_geometry = None
    rebuilt = {}     # whole_shape.py: the modules rebuilt whole from their meshes ("export the shape as it is", the owner 11-22)
    prepend = {}
    morph_writes = 0
    edited_objects = []
    from .new_geometry import has_additions
    from . import game_shape_copy
    from . import whole_shape
    from . import track_export
    copies = game_shape_copy.Copies(original, tree, record)   # the game's shapes copied for an edit (entry 37b)
    # An object whose place or turn is keyed is a track object (track_export.py): its matrix is the track's at this frame, not a move,
    # so it is judged as unmoved here and its motion is written as its track
    regular_pending = any(
        not held_words(obj) and not stale_words(obj)
        and not has_additions(obj.data, placements[str(offset)])
        and not whole_shape.needs_rebuild(obj, placements[str(offset)])
        and (mesh_signature(obj.data) != placements[str(offset)]["signature"]
             or obj.get("avp_blender_plugin_texture_edits")
             or ((track_export.plays_as_track(obj, nodes[offset]) or [value for row in obj.matrix_world for value in row] == placements[str(offset)]["matrix"])
                 and coordinate_bytes(obj.data) != baseline_coordinates(
                     placements[str(offset)], len(obj.data.vertices), obj.name)))
        for offset, obj in objects.items())
    for offset, obj in objects.items():
        saved = placements[str(offset)]
        if not isinstance(saved, dict) or not {"signature", "matrix", "modifiers", "coordinates"} <= saved.keys():
            raise ValueError(f"{obj.name}: incomplete vertex baseline; re-import the level")
        if offset not in nodes or nodes[offset].identifier != b"RBOBJECT":
            raise ValueError(f"{obj.name}: invalid preserved object chunk")
        if held_words(obj):
            # SYNC FROM LEVEL FILE held it (changed both in the level file and in Blender): the file's bytes stay until it is settled
            light_plan.skipped.append(export_line(obj, held_words(obj)))
            continue
        if stale_words(obj):
            # the level file changed its shape after Blender showed it: the mesh shown is the old one, so its edits are not written
            if (mesh_signature(obj.data) != saved["signature"] or obj.get("avp_blender_plugin_texture_edits")
                    or coordinate_bytes(obj.data) != baseline_coordinates(saved, len(obj.data.vertices), obj.name)):
                light_plan.skipped.append(stale_line(obj))
            continue
        kind = game_shape_copy.game_shape(original, nodes[offset], nodes.get(obj.get("avp_blender_plugin_shape_chunk_offset")))
        if kind is not None and game_shape_copy.edited(obj, saved):
            # A GAME'S SHAPE (a pickup, a weapon, a lamp, a monitor: game_shape_copy.py says how one is recognised): many objects and
            # every later insert of that thing use it, so an edit is written only as this object's own copy, and only on the mapper's
            # Yes. Otherwise nothing of this object is written, the rest of the level is, and the words say why
            answer = obj.get(game_shape_copy.ANSWER)
            if obj.get("avp_blender_plugin_shape_chunk_offset") in unread_shapes or offset in unread_objects:
                light_plan.skipped.append(f"{obj.name}: its level data can't be read, so it is kept unchanged and saved as it was")
            elif answer == game_shape_copy.NO:
                light_plan.skipped.append(f"{obj.name}: not written: you answered No to copying it ({kind}); the rest of the level is saved")
            elif answer != game_shape_copy.YES:
                light_plan.skipped.append(f"{obj.name}: not written: it uses {kind}, so its edit is written only as a copy of its own, "
                                          "and the copy question has no answer yet")
            else:
                try:
                    light_plan.warnings.append(copies.add(scene, obj, result, kind))
                except ValueError as error:
                    light_plan.skipped.append(f"{obj.name}: its copy can't be written ({error}); it is kept as it was")
                else:
                    edited_objects.append(obj)   # its layout changed: the refresh refuses it and says to import the saved file again
            continue
        growing = has_additions(obj.data, saved)
        # an object with new faces is asked further down, after the door branch and every skip, where a refusal skips it by name
        if not growing and whole_shape.needs_rebuild(obj, saved):
            # EXPORT THE SHAPE AS IT IS: welded, extruded, cut or deleted geometry that the older paths can't take; its shape and its
            # baked light colours are written again from the mesh, as one set (whole_shape.py says what it keeps and what it refuses)
            if obj.get("avp_blender_plugin_shape_chunk_offset") in unread_shapes or offset in unread_objects:
                light_plan.skipped.append(f"{obj.name}: its level data can't be read, so it is kept unchanged and saved as it was")
                continue
            _, written, words = whole_shape.plan(scene, obj)
            rebuilt.update(written)
            light_plan.warnings.append(words)
            edited_objects.append(obj)   # its layout changed: the refresh refuses it and says to import the saved file again
            continue
        # new faces are written whole from the mesh, its texture picks and UVs with it, so neither is asked of a growing object here
        uv_changed = not growing and mesh_signature(obj.data) != saved["signature"]
        texture_changed = not growing and bool(obj.get("avp_blender_plugin_texture_edits"))
        uv_base = uv_sizes = None
        if texture_changed:
            if ("topology_signature" not in saved
                    or not topology_signature_matches(obj.data, saved)):
                light_plan.skipped.append(f"{obj.name}: topology changed; texture edits skipped")
                continue
            # A picked polygon's UVs are kept in its new texture's space, so a UV move is the difference to that state
            from .texture_picker import texture_state
            picks, uv_base, uv_sizes = texture_state(obj, saved)
            uv_changed = _uv_bytes(obj.data) != uv_base
        elif uv_changed and not uv_signature_matches(obj.data, saved):
            light_plan.skipped.append(f"{obj.name}: topology or manual material assignment changed")
            continue
        if obj.data.shape_keys is not None:
            light_plan.skipped.append(f"{obj.name}: shape-key edits are not supported")
            continue
        old_count = saved["mesh_counts"][0] if growing else len(obj.data.vertices)
        initial = baseline_coordinates(saved, old_count, obj.name)
        current = coordinate_bytes(obj.data)
        if [[modifier.name, modifier.type] for modifier in obj.modifiers] != saved["modifiers"]:
            light_plan.skipped.append(f"{obj.name}: changed modifiers ignored; base mesh exported")
            light_plan.preserved_state.setdefault(obj, set()).add("modifiers")
        origin_move = None
        if (obj not in light_plan.moved_meshes and not track_export.plays_as_track(obj, nodes[offset])
                and [value for row in obj.matrix_world for value in row] != saved["matrix"]):
            # A moved object is refused. The one move the export keeps is the centre: the origin moved and the mesh moved
            # the opposite way, so nothing changed in the world.
            if not (growing or uv_changed or texture_changed):
                origin_move = _origin_move(obj, saved, initial, current, scale)
            if origin_move is None:
                light_plan.skipped.append(f"{obj.name}: object transform ignored; source placement retained")
                light_plan.preserved_state.setdefault(obj, set()).add("matrix")
            elif regular_pending:
                light_plan.skipped.append(f"{obj.name}: recentre must be exported separately from vertex/UV/texture edits")
                continue
        if initial == current and not uv_changed and not texture_changed and not growing:
            continue
        if len(initial) != len(current) and not growing:
            raise ValueError(f"{obj.name}: vertex count changed")
        object_node = nodes[offset]
        if obj.get("avp_blender_plugin_shape_chunk_offset") in unread_shapes or offset in unread_objects:
            # never edit what can't be read: its bytes are copied through as they were
            light_plan.skipped.append(f"{obj.name}: its level data can't be read, so it is kept unchanged and saved as it was")
            continue
        door_shape = nodes.get(obj.get("avp_blender_plugin_shape_chunk_offset"))
        if (door_shape is not None and door_shape.identifier == b"REBSHAPE" and door_morph.morph_container(door_shape) is not None
                and door_morph.is_module(original, object_node)):
            if obj.get("avp_blender_plugin_morph_preview", -1) != -1 or "avp_blender_plugin_morph_factor" in obj:
                # the mesh shows a stored pose (a preview or a Play under way), not the mapper's edit of the first pose
                light_plan.skipped.append(f"{obj.name}: a door pose is being previewed or played; click Base shape first "
                                          "(mesh edits on doors or placed objects are not exported while it shows)")
                continue
            if growing or uv_changed or texture_changed or origin_move is not None:
                light_plan.skipped.append(f"{obj.name}: a morph door exports vertex moves only (no new geometry, UV, texture or centre edits)")
                continue
            written = door_morph.export_first_pose(original, result, tree, nodes, objects, obj, saved, object_node, door_shape, scale)
            if written:
                morph_writes += 1
                edited_objects.append(obj)
            continue
        if classify(object_node, original) != "module":
            light_plan.skipped.append(f"{obj.name}: mesh edits on doors or placed objects are not supported")
            continue
        shape_offset = obj.get("avp_blender_plugin_shape_chunk_offset")
        if shape_offset not in nodes or nodes[shape_offset].identifier != b"REBSHAPE":
            raise ValueError(f"{obj.name}: invalid preserved shape link")
        if sum(o.get("avp_blender_plugin_shape_chunk_offset") == shape_offset for o in objects.values()) != 1:
            light_plan.skipped.append(f"{obj.name}: shared shape changes are not supported")
            continue
        shape = nodes[shape_offset]
        if any(n.identifier in (b"SHPEXTFL", b"SHPMORPH", b"ANIMSEQU") for n in shape.children or ()):
            light_plan.skipped.append(f"{obj.name}: external/morph/animated shape changes are not supported")
            continue
        vertex_nodes = [n for n in shape.children or () if n.identifier == b"SHPRAWVT"]
        header_nodes = [n for n in object_node.children or () if n.identifier == b"OBJHEAD1"]
        shape_headers = [n for n in shape.children or () if n.identifier == b"SHPHEAD1"]
        if len(vertex_nodes) != 1 or len(header_nodes) != 1 or len(shape_headers) != 1:
            raise ValueError(f"{obj.name}: incomplete preserved geometry")
        vertices = vertex_nodes[0]
        if (vertices.size - 12) // 12 != old_count:
            raise ValueError(f"{obj.name}: rendered vertices differ from the preserved shape")
        header = header_nodes[0]
        placement = parse_objhead1(original[header.offset + 12:header.offset + header.size])
        if placement is None:
            raise ValueError(f"{obj.name}: invalid object header")
        if struct.unpack_from("<i", original, shape_headers[0].offset + 32)[0] != placement.shape_id:
            raise ValueError(f"{obj.name}: object and preserved shape disagree")
        references = [child for node in tree.children or () if node.identifier == b"RBOBJECT"
                      for child in node.children or () if child.identifier == b"OBJHEAD1"
                      and struct.unpack_from("<i", original, child.offset + 68)[0] == placement.shape_id]
        if len(references) != 1:
            light_plan.skipped.append(f"{obj.name}: source shape shared by other placements")
            continue
        if growing:
            # NEW FACES on a plain module that passed every skip above: written whole from the mesh, as a reshaped module is. Its
            # refusal names it, nothing of it is written, and the rest of the level still exports
            try:
                _, written, words = whole_shape.plan(scene, obj)
            except ValueError as error:
                light_plan.skipped.append(f"{obj.name}: its new faces can't be written ({error}); it is kept as it was")
                continue
            rebuilt.update(written)
            light_plan.warnings.append(words)
            edited_objects.append(obj)   # its layout changed: the refresh refuses it and says to import the saved file again
            continue
        if texture_changed or uv_changed:
            if any(n.identifier == b"TEXTANIM" for n in shape.children or ()):
                light_plan.skipped.append(f"{obj.name}: animated texture changes are not supported")
                continue
        # MORE THAN ONE POINT MOVED, nothing added or taken away (the owner's Stranded_base3a, 11-28 23:46: Export refused "exactly one moved
        # vertex"): the vertex path below writes one moved point, so the module is written whole from its mesh, as a reshaped one is, its
        # texture picks and UVs with it (the whole writer takes each face's material and UVs). Only HERE: past the door branch and every skip
        # above (asked first, 0c7de98 took morph doors, previewing doors and placed objects to the whole writer, whose refusal stopped the
        # whole export: Vasquez's MUST 1 on 1959c98), and BEFORE the in-place texture and UV writes below (30a9507 came after them, so a
        # refused module was saved half edited while its words said it was kept: Vasquez's MUST on ee849fa). A centre move is not this:
        # every point moved the other way, and the recentre below writes it. The writer's own refusals are said by name, nothing of the module
        # is written, and the rest of the level still exports
        if origin_move is None and sum(1 for was, now in zip(struct.iter_unpack("<3f", initial), struct.iter_unpack("<3f", current))
                                       if was != now) > 1:
            try:
                _, written, words = whole_shape.plan(scene, obj)
            except ValueError as error:
                light_plan.skipped.append(f"{obj.name}: its moved points can't be written ({error}); it is kept as it was")
                continue
            rebuilt.update(written)
            light_plan.warnings.append(words)
            edited_objects.append(obj)   # its layout changed: the refresh refuses it and says to import the saved file again
            continue
        if texture_changed or uv_changed or initial != current:
            edited_objects.append(obj)
        # A texture pick, UV moves and a vertex move each write their own bytes, so one export takes all of them.
        if texture_changed:
            from .texture_picker import update_texture_bytes
            texture_writes += update_texture_bytes(original, result, shape, obj, picks)
        if uv_changed:
            uv_writes += _update_uvs(original, result, shape, obj, saved, uv_base, uv_sizes)
        if origin_move is not None:
            if recentred:
                light_plan.skipped.append(f"{obj.name}: recentre limited to one shape per export")
                edited_objects.remove(obj)
                continue
            recentred.append(_recentre_shape(original, result, shape, header, placement, origin_move, scale, obj.name))
            continue
        inverse_rotation = quat_to_mat(*placement.quat).inverted()
        for index, (before, after) in enumerate(zip(struct.iter_unpack("<3f", initial),
                                                  struct.iter_unpack("<3f", current))):
            if before == after:
                continue
            if any(not math.isfinite(value) for value in after):
                raise ValueError(f"{obj.name}: vertex {index} is not finite")
            baseline_matrix = Matrix([saved["matrix"][index:index + 4] for index in range(0, 16, 4)])
            delta = baseline_matrix.to_3x3() @ (Vector(after) - Vector(before))
            game_delta = inverse_rotation @ Vector((delta.x / scale, -delta.z / scale, delta.y / scale))
            position = vertices.offset + 12 + index * 12
            old = struct.unpack_from("<3i", original, position)
            new = tuple(old[i] + round(game_delta[i]) for i in range(3))
            if new == old:
                raise ValueError(f"{obj.name}: vertex {index} movement rounds to no integer game-unit change")
            if any(not -2147483648 <= value <= 2147483647 for value in new):
                raise ValueError(f"{obj.name}: vertex {index} exceeds signed game coordinate range")
            changes.append((obj.name, index, position, old, new))
            if len(changes) > 1:
                raise ValueError("This testable case exports exactly one moved vertex; undo other vertex moves")
            struct.pack_into("<3i", result, position, *new)
            _update_derived_geometry(original, result, shape, index, obj.name)
            edited_geometry = shape_headers[0], placement
    for pose in pose_objects:
        if door_morph.export_stored_pose(original, result, nodes, objects, record, pose, scale, light_plan.skipped, light_plan.warnings):
            morph_writes += 1
            edited_objects.append(pose)
    for door, copy in new_poses:
        made = door_morph.export_new_pose(original, tree, nodes, objects, record, door, copy, scale, light_plan.skipped,
                                          light_plan.warnings)
        if made:
            prepend[made[0]] = made[1]
            light_plan.new_poses.append(f"{door.name}'s closed pose written from {copy.name}")
    if prepend and (changes or uv_writes or texture_writes or recentred or morph_writes or copies.chunks):
        raise ValueError("Export a new second pose on its own: undo or export the vertex, UV, texture and geometry edits first")
    if len(prepend) > 1:
        raise ValueError("Export one new second pose at a time")
    if recentred and (changes or uv_writes or texture_writes):
        raise ValueError("Export a moved centre separately from vertex, UV and texture edits; undo one edit family first")
    from .raw_rif import replace_payloads
    # THE TRACKS (track_export.py): a family of their own, merged here with the others; only two edits on one chunk are refused
    track_payloads, track_prepend, track_edited = track_export.plan_tracks(scene, original, tree, record, text,
                                                                           light_plan.skipped, light_plan.warnings)
    if set(track_payloads) & set(rebuilt) or set(track_prepend) & set(prepend):
        raise ValueError("A track and another edit change the same part of the level; export them one at a time")
    edited_objects.extend(obj for obj in track_edited if obj not in edited_objects)
    copy_payloads, copy_after = copies.finish(result)
    if set(copy_payloads) & (set(rebuilt) | set(track_payloads)):
        raise ValueError("A copied game shape and another edit change the same part of the level; export them one at a time")
    payloads = {**rebuilt, **track_payloads, **copy_payloads}
    prepend = {**prepend, **track_prepend}
    decoded = (replace_payloads(bytes(result), tree, payloads, prepend, copy_after) if payloads or prepend or copy_after
               else bytes(result))
    scan = read_level(decoded, skipped=[])   # the saved bytes' own check is _check_unread_kept, in finish()
    if recentred:
        header, position, label, shift = recentred[0]
        _check_scaled_bounds(decoded, header, position, scan.environment_scale)
        log.info("Centre export moved %s's origin by %s game units; the object's position and every vertex, the extents, the radius and "
                 "the stored centre moved with it; the shape stays where it was in the world", label, shift)
        return finish(decoded, edited_objects)
    if changes:
        header, placement = edited_geometry
        _check_scaled_bounds(decoded, header, placement.pos, scan.environment_scale)
        log.info("Vertex export changed %s vertex %s at byte %s: %s -> %s; derived normals/bounds updated; no size/offset fields changed", *changes[0])
        return finish(decoded, edited_objects)
    if (uv_writes or texture_writes or rebuilt or prepend or morph_writes or track_payloads or copy_after or light_plan.changed
            or record.get("custom_textures")):
        return finish(decoded, edited_objects)
    # No edits: the file as it came (its compressed copy, checked against the source in _checked_source), or the source
    raw_file = _stored_compressed(record, original)
    return (raw_file if raw_file is not None else original), []


def _stored_compressed(record, original):
    """The stored compressed original, or None without one; refused when it is out of bounds or decodes to anything but `original`."""
    encoded_file = record.get("compressed_file")
    if encoded_file is None:
        return None
    # its length read from the text first: no decode of anything longer than a level can be (the Tao 3 bounds pass)
    if (not isinstance(encoded_file, list) or not all(isinstance(part, str) for part in encoded_file)
            or sum(len(part) for part in encoded_file) > ((MAX_RIF_BYTES + 2) // 3) * 4):
        raise ValueError("Preserved compressed file exceeds bounds")
    raw_file = base64.b64decode("".join(encoded_file), validate=True)
    if not 12 <= len(raw_file) <= MAX_RIF_BYTES:
        raise ValueError("Preserved compressed file exceeds bounds")
    from .rif_loader import load_rif_auto
    if load_rif_auto(raw_file) != original:
        raise ValueError("Preserved compressed file disagrees with decoded source")
    return raw_file


def _checked_source(text):
    """The stored source, checked before anything else of an export runs (light and field edits included): its digest, its
    framing and size bounds (source_from_text: read_tree, MAX_RIF_BYTES), and its stored compressed copy. Every byte an
    export passes through comes from this source."""
    original, tree, record = source_from_text(text)
    _stored_compressed(record, original)
    return original, tree, record


def _part_index(item):
    """("shape" | "object", n) for a part the reader named "shape n of the level" / "object n of the level"; None otherwise."""
    kind, _, rest = str(item.get("name", "")).partition(" ")
    number = rest.split(" ", 1)[0]
    if kind in ("shape", "object") and number.isdigit() and int(number) > 0:
        return kind, int(number)
    return None


def _top_parts(tree):
    return {kind: [node for node in tree.children or () if node.identifier == ident]
            for kind, ident in (("shape", b"REBSHAPE"), ("object", b"RBOBJECT"))}


def _check_unread_kept(original, tree, unread_before, data):
    """The saved bytes' last check: every part the reader could not read is in them exactly as it was, byte for byte, at its
    place among the level's shapes and objects, and no other part became unreadable. Anything else refuses the export."""
    if data == original:
        return
    from .raw_rif import read_tree
    from .rif_loader import load_rif_auto
    decoded = data if data[:8] == b"REBINFF2" else load_rif_auto(data)
    if decoded is None:
        raise ValueError("The saved level could not be read back; nothing was saved")
    saved_tree = read_tree(decoded)
    before, after = _top_parts(tree), _top_parts(saved_tree)
    unread = {_part_index(item): item for item in unread_before if _part_index(item) is not None}
    for (kind, number), item in unread.items():
        if number > len(before[kind]):
            continue
        old = before[kind][number - 1]
        new = after[kind][number - 1] if len(after[kind]) == len(before[kind]) else None
        if new is None or decoded[new.offset:new.offset + new.size] != original[old.offset:old.offset + old.size]:
            raise ValueError(f"The export would change {item['name']}, which can't be read; nothing was saved")
    unread_after = []
    read_level(decoded, skipped=unread_after)
    for item in unread_after:
        if _part_index(item) not in unread:
            raise ValueError(f"The export would make {item['name']} unreadable ({item['reason']}); nothing was saved")


def suggested_export_path(source_path):
    source = os.path.abspath(bpy.path.abspath(source_path))
    stem = os.path.splitext(os.path.basename(source))[0]
    return os.path.join(os.path.dirname(source), stem + "-edit.rif")


def _backup_once(target):
    backup = target + ".bak"
    if os.path.lexists(backup):
        if not os.path.isfile(backup):
            raise ValueError(f"Backup path is not a file: {backup}")
        return backup, False
    temporary = None
    created = False
    try:
        with tempfile.NamedTemporaryFile(dir=os.path.dirname(target), prefix=".avp-rif-",
                                         suffix=".bak.tmp", delete=False) as stream:
            temporary = stream.name
            with open(target, "rb") as original:
                shutil.copyfileobj(original, stream)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            # Both publish a complete backup without replacing an existing one.
            if os.name == "nt":
                os.rename(temporary, backup)
            else:
                os.link(temporary, backup)
            created = True
        except FileExistsError:
            if not os.path.isfile(backup):
                raise ValueError(f"Backup path is not a file: {backup}")
        if created:
            log.info("RIF backup made: %s", backup)
        return backup, created
    finally:
        if temporary is not None and os.path.exists(temporary):
            os.unlink(temporary)


def _write_level(target, data):
    temporary = None
    backup, created = None, False
    try:
        with tempfile.NamedTemporaryFile(dir=os.path.dirname(target), prefix=".avp-rif-",
                                         suffix=".tmp", delete=False) as stream:
            temporary = stream.name
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        if os.path.lexists(target):
            backup, created = _backup_once(target)
        os.replace(temporary, target)
        return backup, created
    finally:
        if temporary is not None and os.path.exists(temporary):
            os.unlink(temporary)


class EXPORT_OT_avp_blender_plugin(bpy.types.Operator):
    bl_idname = "export_scene.avp_blender_plugin"
    bl_label = "Export AVP_BlenderPlugin RIF"
    bl_description = ("Save validated lights with module geometry, UVs, existing-texture assignments or one moved vertex; "
                      "with no level loaded, the selected textured mesh as a shape")
    filepath: bpy.props.StringProperty(subtype='FILE_PATH')
    # used only with no level loaded: exporting the selected mesh as a shape (shape_export.py)
    game_folder: bpy.props.StringProperty(
        name="Game folder", subtype='DIR_PATH',
        description="Shape export: the game's folder, whose graphics folder takes the picture. Empty: the folder that holds shape_rifs")
    overwrite_texture: bpy.props.BoolProperty(
        name="Overwrite picture", default=False,
        description="Shape export: replace a different picture of the same name")
    as_shape: bpy.props.BoolProperty(options={'HIDDEN', 'SKIP_SAVE'})
    filter_glob: bpy.props.StringProperty(default="*.rif", options={'HIDDEN'})
    check_existing: bpy.props.BoolProperty(default=True, options={'HIDDEN'})
    source_text: bpy.props.StringProperty(options={'HIDDEN'})

    def _source(self, context):
        from .raw_rif import legacy_data_present, REIMPORT_MESSAGE, SOURCE_PROPERTY
        name = self.source_text
        if not name and legacy_data_present(context.scene, context.object):
            if context.object is None or not context.object.get("avp_blender_plugin_source_text"):
                if context.object is not None or not context.scene.get(SOURCE_PROPERTY):
                    raise ValueError(REIMPORT_MESSAGE)
        if not name and context.object is not None:
            name = context.object.get("avp_blender_plugin_source_text", "")
        if not name:
            from .raw_rif import SOURCE_PROPERTY
            sources = context.scene.get(SOURCE_PROPERTY)
            if sources is not None and len(sources) == 1:
                name = next(iter(sources.values()))
        text = bpy.data.texts.get(name) if name else None
        if text is None:
            raise ValueError("Select an imported object from the level to export")
        return text

    def draw(self, context):
        if self.as_shape:
            self.layout.prop(self, "game_folder")
            self.layout.prop(self, "overwrite_texture")

    def _export_shape(self, context):
        from .shape_export import export_shape
        restore_edit_mode = context.mode == 'EDIT_MESH'
        try:
            if not self.filepath:
                raise ValueError("Choose the export file path")
            # the mesh as edited: edit mode's changes reach the object only on leaving it
            if restore_edit_mode:
                bpy.ops.object.mode_set(mode='OBJECT')
            said = export_shape(context, self.filepath, self.game_folder, self.overwrite_texture, _write_level)
        except (ValueError, RuntimeError, OSError, struct.error) as error:
            log.error("Shape export failed: %s: %s", self.filepath, error)
            _report(self, {'ERROR'}, f"{os.path.basename(self.filepath)}: {error}")
            return {'CANCELLED'}
        finally:
            if restore_edit_mode and context.mode != 'EDIT_MESH':
                bpy.ops.object.mode_set(mode='EDIT')
        _report(self, {'INFO'}, said)
        return {'FINISHED'}

    def invoke(self, context, event):
        from .shape_export import level_present, suggested_name, the_mesh
        self.as_shape = not level_present()
        if self.as_shape:
            try:
                obj = the_mesh(context)   # said now, not after a file name has been chosen
            except ValueError as error:
                _report(self, {'ERROR'}, str(error))
                return {'CANCELLED'}
            self.filepath = suggested_name(obj) + ".rif"
            context.window_manager.fileselect_add(self)
            return {'RUNNING_MODAL'}
        try:
            text = self._source(context)
            self.source_text = text.name
            raw, tree, record = source_from_text(text)
            filepath = record.get("filepath")
            if not isinstance(filepath, str) or not filepath:
                raise ValueError("Stored RIF source has no valid file path; re-import the level")
            self.filepath = suggested_export_path(filepath)
        except ValueError as error:
            log.error("RIF export source: %s", error)
            _report(self, {'ERROR'}, str(error))
            return {'CANCELLED'}
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        from .shape_export import level_present
        if not level_present():
            return self._export_shape(context)
        restore_edit_mode = context.mode == 'EDIT_MESH'
        try:
            if not self.filepath:
                raise ValueError("Choose the export file path")
            if not self.filepath.lower().endswith(".rif"):
                raise ValueError("Choose a file with the .rif extension")
            text = self._source(context)
            target = os.path.abspath(bpy.path.abspath(self.filepath))
            # UV RNA arrays are unavailable while Blender owns an edit mesh.
            if restore_edit_mode:
                bpy.ops.object.mode_set(mode='OBJECT')
            from .light_export import plan_lights, finish_light_export
            _checked_source(text)   # before any edit is read
            light_plan = plan_lights(context.scene, text)
            custom_textures = bool(source_from_text(text)[2].get("custom_textures"))
            data, edited = _export(context.scene, text, light_plan)
            backup, created = _write_level(target, data)
            # an edit kept over the level file's change by Sync is written now: the mark that says so is done
            from .level_sync import KEPT
            for obj in context.scene.objects:
                if KEPT in obj and obj.get("avp_blender_plugin_source_text") == text.name:
                    del obj[KEPT]
            # The file is saved: what was saved is now the starting point, so the next edit needs no re-import.
            refresh_warning = ""
            if edited or light_plan.changed or custom_textures:
                from .export_refresh import refresh_after_export
                try:
                    refresh_after_export(text, data, edited, light_plan=light_plan, saved_to=target)
                    if light_plan.changed:
                        finish_light_export(text, light_plan.saved_edits)
                except (ValueError, RuntimeError, OSError, KeyError, IndexError, struct.error) as error:
                    log.error("Snapshot refresh after export failed: %s", error)
                    refresh_warning = f"; to keep editing, re-import the saved file ({error})"
        except (ValueError, RuntimeError, OSError, struct.error) as error:
            log.error("RIF export failed: %s: %s", self.filepath, error)
            _report(self, {'ERROR'}, f"{os.path.basename(self.filepath)}: {error}")
            return {'CANCELLED'}
        finally:
            if restore_edit_mode and context.mode != 'EDIT_MESH':
                bpy.ops.object.mode_set(mode='EDIT')
        backup_report = ""
        if backup is not None:
            action = "backup made" if created else "first backup kept"
            backup_report = f"; {action}: {os.path.basename(backup)}"
        for warning in light_plan.warnings:
            _report(self, {'WARNING'}, warning)
        if light_plan.skipped:
            _report(self, {'WARNING'}, "Skipped edits: " + "; ".join(dict.fromkeys(light_plan.skipped)))
        _report(self, {'WARNING' if refresh_warning else 'INFO'},
                f"Saved {os.path.basename(target)}{backup_report}; module vertex, UV or texture export"
                f"{'; light edits saved' if light_plan.changed else ''}"
                f"{'; custom texture names saved' if custom_textures else ''}"
                f"{''.join('; ' + pose for pose in light_plan.new_poses)}"
                f"{'; no exportable changes' if not edited and not light_plan.changed and not custom_textures and not light_plan.new_poses else ''}"
                f"{refresh_warning}")
        return {'FINISHED'}


def menu_export(self, context):
    self.layout.operator(EXPORT_OT_avp_blender_plugin.bl_idname, text="Aliens vs Predator RIF (geometry / textures)")
