# SPDX-License-Identifier: GPL-3.0-or-later
# Written 2026-12-14 for the AvP port.

"""Export one textured mesh, with no level in the .blend, as a shape file Open Inteng can place.

WHO READS THE FILE. The game never opens a shape file. Open Inteng looks for <name>.rif in its shape folders (ShapeFolder=, the
game's Tools\\shape_rifs and shape_rifs) and copies the shape into the open level. So the file holds what its importer asks for:
one REBSHAPE, and a REBENVDT with the shape's picture list (BMPNAMES) and its name (RIFFNAME).

THE PICTURE is a RIM, the game's own texture file, at <game>\\graphics\\Custom\\<name>\\<name>.RIM: the mesh's Base Color picture,
at most 512 x 512 and 256 colours.

THE MESH IS HOSTILE INPUT. Every limit is checked before anything is written, and a refusal writes nothing.
"""

import collections
import heapq
import logging
import math
import os
import re
from array import array

import bmesh
import bpy

log = logging.getLogger("avp_blender_plugin.shape_export")

MAX_POINTS = 10000           # the game refuses a shape with more (maxrotpts, 3dc/avp/win95/system.h)
MAX_POLYGONS = 32768         # the game reads a polygon's texture-coordinate list number as a signed 16-bit half (chunk_shape.cpp)
MAX_FILE_BYTES = 4 * 1024 * 1024   # Open Inteng's importer takes no bigger shape file
MAX_CORNERS = 1_000_000      # a mesh past this is refused before any work is done on it
MAX_MILLIMETRES = 1_000_000  # a point at most 1 km from the object's origin: far past any level, far inside 32-bit numbers
MAX_UV = 1000.0              # how often the picture may repeat across a face
MAX_SOURCE_SIDE = 4096       # reading a bigger picture would take over 256 MB of memory
SMALLEST_SIDE, LARGEST_SIDE = 16, 512   # what the game's own textures and Open Inteng's imports use
COLOURS = 256
NAME = re.compile(r"[A-Za-z0-9_-]{1,63}")   # Open Inteng takes no other shape file name
DEVICES = {"CON", "PRN", "AUX", "NUL"} | {f"{port}{n}" for port in ("COM", "LPT") for n in range(1, 10)}


def level_present():
    """True when the .blend holds an imported level (or an old add-on's data): Export then means the level's export."""
    from .raw_rif import SOURCE_PROPERTY, legacy_data_present
    if any(scene.get(SOURCE_PROPERTY) or legacy_data_present(scene) for scene in bpy.data.scenes):
        return True
    return any(obj.get("avp_blender_plugin_source_text") or legacy_data_present(bpy.context.scene, obj) for obj in bpy.data.objects)


def suggested_name(obj):
    """A file name Open Inteng takes, made from the object's name."""
    name = re.sub(r"[^A-Za-z0-9_-]+", "_", obj.name if obj is not None else "").strip("_")[:63]
    return name if name and name.upper() not in DEVICES else "shape"


def the_mesh(context):
    chosen = [obj for obj in context.selected_objects if obj.type == "MESH"]
    if not chosen and context.object is not None and context.object.type == "MESH":
        chosen = [context.object]
    if len(chosen) != 1:
        raise ValueError(f"Select one mesh to export as a shape ({len(chosen)} are selected)")
    return chosen[0]


# ------------------------------------------------------------------ the mesh

def _checked_mesh(context, obj):
    """A temporary mesh of obj as it is seen (modifiers, rotation, scale; not its place), welded and in triangles.

    The caller removes it.
    """
    graph = context.evaluated_depsgraph_get()
    mesh = bpy.data.meshes.new_from_object(obj.evaluated_get(graph), depsgraph=graph)
    try:
        if len(mesh.loops) > MAX_CORNERS:
            raise ValueError(f"This mesh has {len(mesh.polygons):,} faces: far too many for one shape. Add a Decimate modifier and export again")
        turn = obj.matrix_world.to_3x3()
        if not all(math.isfinite(value) for row in turn for value in row):
            raise ValueError("The object's rotation or scale is not a number")
        values = array("f", [0.0]) * (len(mesh.vertices) * 3)
        mesh.vertices.foreach_get("co", values)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("A point of the mesh is not a number")
        mesh.transform(turn.to_4x4())
        if turn.determinant() < 0:   # a mirrored object: its faces would look inwards
            mesh.flip_normals()
        mesh.vertices.foreach_get("co", values)
        if any(not abs(value) * 1000 <= MAX_MILLIMETRES for value in values):
            raise ValueError("The mesh is too big: a point is more than 1 km from the object's origin. Scale the object down")
        _weld_and_triangulate(mesh)
        _check_counts(mesh)
        _check_uvs(mesh)
    except Exception:
        bpy.data.meshes.remove(mesh)
        raise
    return mesh


def _weld_and_triangulate(mesh):
    """Points at the same millimetre become one (the file keeps texture coordinates per face, so no seam needs its own point),
    every face becomes triangles, and what has no area goes."""
    work = bmesh.new()
    try:
        work.from_mesh(mesh)
        for vert in work.verts:
            vert.co = [round(value * 1000) / 1000 for value in vert.co]
        bmesh.ops.remove_doubles(work, verts=work.verts[:], dist=0.0001)
        bmesh.ops.triangulate(work, faces=work.faces[:])
        flat = [face for face in work.faces if not face.calc_area() > 1e-10]
        bmesh.ops.delete(work, geom=flat, context="FACES")
        bmesh.ops.delete(work, geom=[vert for vert in work.verts if not vert.link_faces], context="VERTS")
        work.normal_update()
        work.to_mesh(mesh)
    finally:
        work.free()
    mesh.update()


def _check_counts(mesh):
    points, faces = len(mesh.vertices), len(mesh.polygons)
    if not faces:
        raise ValueError("The mesh has no faces")
    if points > MAX_POINTS or faces > MAX_POLYGONS:
        ratio = max(0.01, math.floor(95 * min(MAX_POINTS / points, MAX_POLYGONS / faces)) / 100)
        raise ValueError(f"This mesh has {points:,} points and {faces:,} triangles. The game takes at most {MAX_POINTS:,} points and "
                         f"{MAX_POLYGONS:,} triangles in one shape. Add a Decimate modifier with a Ratio of about {ratio:.2f} and export again")


def _check_uvs(mesh):
    layer = mesh.uv_layers.active
    if layer is None or len(layer.data) < len(mesh.loops):
        raise ValueError("The mesh has no UV map, so the picture can't be placed on it: unwrap it first")
    if not all(abs(value) <= MAX_UV for item in layer.data for value in item.uv):   # also refuses what is not a number
        raise ValueError(f"A UV coordinate is not a number within {MAX_UV:g} repeats of the picture")


# ------------------------------------------------------------------ the picture

def the_picture(obj, mesh):
    """The one Base Color picture of the one material the mesh's faces use."""
    used = sorted({face.material_index for face in mesh.polygons})
    materials = {mesh.materials[index] if index < len(mesh.materials) else None for index in used}
    if len(materials) > 1:
        raise ValueError(f"A shape takes one material and one picture; this mesh's faces use {len(materials)}")
    material = next(iter(materials), None)
    image = _base_colour_image(material)
    if image is None:
        raise ValueError(f"{obj.name} needs a material with a picture (an Image Texture) on its Base Color")
    width, height = image.size
    if not (0 < width <= MAX_SOURCE_SIDE and 0 < height <= MAX_SOURCE_SIDE):
        raise ValueError(f"The picture {image.name} is {width} x {height}: it must be 1 to {MAX_SOURCE_SIDE} a side "
                         "(0 x 0 means its file is missing)")
    return image


def _base_colour_image(material):
    """The first picture wired into Base Color; with no Principled shader, the material's first picture."""
    tree = material.node_tree if material is not None and material.use_nodes else None
    if tree is None:
        return None
    shader = next((node for node in tree.nodes if node.type == "BSDF_PRINCIPLED"), None)
    if shader is None:
        nodes = list(tree.nodes)
    else:
        nodes = [link.from_node for link in shader.inputs["Base Color"].links]
    seen = set()
    while nodes and len(seen) < 64:
        node = nodes.pop(0)
        if node.name in seen:
            continue
        seen.add(node.name)
        if node.type == "TEX_IMAGE" and node.image is not None:
            return node.image
        nodes += [link.from_node for pin in node.inputs for link in pin.links]
    return None


def rim_size(width, height):
    """The size the picture is stored at: at most 512 a side, the width a multiple of 16."""
    scale = min(1.0, LARGEST_SIDE / max(width, height))
    wide = min(LARGEST_SIDE, max(SMALLEST_SIDE, round(width * scale / 16) * 16))
    high = min(LARGEST_SIDE, max(SMALLEST_SIDE, round(height * scale)))
    return wide, high


def _colours_of(image, width, height):
    """The picture at width x height as 0xRRGGBB numbers, top row first. See-through parts are stored solid."""
    # the picture as it is now in Blender, painted and unsaved too (Image.copy() would forget that paint)
    across, down = image.size
    channels = image.channels
    values = array("f", [0.0]) * (across * down * channels)
    image.pixels.foreach_get(values)
    linear = image.is_float
    if channels != 4:
        second, third = (1, 2) if channels >= 3 else (0, 0)
        values = array("f", [value for at in range(0, len(values), channels)
                             for value in (values[at], values[at + second], values[at + third], 1.0)])
    if (across, down) != (width, height):
        work = bpy.data.images.new(".avp-shape-picture", across, down, alpha=True, float_buffer=linear)
        try:
            work.pixels.foreach_set(values)
            work.scale(width, height)
            values = array("f", [0.0]) * (width * height * 4)
            work.pixels.foreach_get(values)
        finally:
            bpy.data.images.remove(work)

    def byte(value):
        if not value > 0:   # also what is not a number
            return 0
        if linear:          # a float picture holds light amounts; the game wants what a screen shows
            value = 12.92 * value if value <= 0.0031308 else 1.055 * value ** (1 / 2.4) - 0.055
        return 255 if value >= 1 else int(value * 255 + 0.5)

    colours = []
    for row in range(height - 1, -1, -1):   # Blender's first row is the bottom one
        for at in range(row * width * 4, (row + 1) * width * 4, 4):
            colours.append(byte(values[at]) << 16 | byte(values[at + 1]) << 8 | byte(values[at + 2]))
    return colours


def reduce_colours(colours, most=COLOURS):
    """The same picture in at most `most` colours, by median cut: the box of colours that spreads furthest over most pixels is
    cut in two at its middle pixel, until there are `most` boxes; each box becomes its average."""
    counts = collections.Counter(colours)
    if len(counts) <= most:
        return colours

    def measured(box, order):
        spreads = []
        for shift in (16, 8, 0):
            values = [colour >> shift & 255 for colour, _ in box]
            spreads.append((max(values) - min(values), shift))
        spread, shift = max(spreads)
        return (-spread * sum(count for _, count in box), order, shift, box)

    boxes = [measured(list(counts.items()), 0)]
    done = []
    order = 1
    while boxes and len(boxes) + len(done) < most:
        _, _, shift, box = heapq.heappop(boxes)
        if len(box) < 2:
            done.append(box)
            continue
        box.sort(key=lambda entry: (entry[0] >> shift & 255, entry[0]))
        half, running, cut = sum(count for _, count in box) / 2, 0, 1
        for cut, (_, count) in enumerate(box[:-1], 1):
            running += count
            if running >= half:
                break
        for part in (box[:cut], box[cut:]):
            heapq.heappush(boxes, measured(part, order))
            order += 1

    becomes = {}
    for box in done + [entry[3] for entry in boxes]:
        total = sum(count for _, count in box)
        average = 0
        for shift in (16, 8, 0):
            average |= (sum((colour >> shift & 255) * count for colour, count in box) + total // 2) // total << shift
        for colour, _ in box:
            becomes[colour] = average
    return [becomes[colour] for colour in colours]


def _rim_bytes(image, width, height):
    from .image_codec import encode_rim
    rgba = bytearray()
    for colour in reduce_colours(_colours_of(image, width, height)):
        rgba += bytes((colour >> 16, colour >> 8 & 255, colour & 255, 255))
    return encode_rim(width, height, bytes(rgba))[0]


# ------------------------------------------------------------------ the shape file

def _rif_bytes(mesh, name, picture_size):
    from ..rif import builder
    from ..rif.chunks.environment import (BMPNamesChunk, BMPNamesExtraDataChunk, BMPNamesVersionChunk,
                                                 EnvironmentDataChunk, EnvironmentHeaderChunk, RIFNameChunk)
    from ..rif.chunks.root import GodFatherChunk, RIFVersionChunk

    slots = max(1, len(mesh.materials))
    shape = builder._build_shape_chunk(mesh, name, 1, [0] * slots, recentre=True, slot_flags=[builder.POLY_FLAGS] * slots,
                                       slot_sizes=[picture_size] * slots)
    placed = builder._build_object_chunk(
        name=name, location_rif=(0, 0, 0), orientation_rif=(0.0, 0.0, 0.0, 1.0), index_num=0, shape_id_no=1,
        num_vertices=len(mesh.vertices), module_data=None, prelight_intensities=[builder.PRELIGHT_WHITE] * len(mesh.vertices))
    # one picture, number 0, named from the game's graphics folder; the last word holds its size
    pictures = BMPNamesChunk([{"index": 0, "name": f"Custom\\{name}\\{name}.RIM",
                               "d3": picture_size[0] | picture_size[1] << 16}])
    about = EnvironmentDataChunk([EnvironmentHeaderChunk(), RIFNameChunk(name), pictures, BMPNamesExtraDataChunk(),
                                  BMPNamesVersionChunk()])
    return GodFatherChunk([RIFVersionChunk(0), shape, placed, about]).serialize()


# ------------------------------------------------------------------ where the files go

def _game_folder(target, chosen):
    """The game's folder: the one asked for, or the one whose shape_rifs (or Tools\\shape_rifs) the .rif goes into."""
    from .texture_import import _resolve_root
    if not chosen:
        folder = os.path.dirname(target)
        if os.path.basename(folder).lower() != "shape_rifs":
            raise ValueError("Say where the game is: set Game folder in the export window (the picture goes into its graphics "
                             "folder), or save the .rif into the game folder's shape_rifs")
        chosen = os.path.dirname(folder)
        if os.path.basename(chosen).lower() == "tools":
            chosen = os.path.dirname(chosen)
    root = _resolve_root(chosen, False)
    if not any(os.path.isdir(os.path.join(root, part)) for part in ("graphics", "avp_rifs", "fastfile")):
        raise ValueError(f"{chosen} is not a game folder: it holds no graphics, avp_rifs or fastfile folder")
    return root


def _picture_target(root, name):
    """<root>/graphics/Custom/<name>/<name>.RIM, refused if anything on the way down is a link to somewhere else."""
    path = root
    for part in ("graphics", "Custom", name, name + ".RIM"):
        path = os.path.join(path, part)
        if os.path.islink(path) or os.path.isjunction(path):
            raise ValueError(f"{path} is a link: the picture is not written through it")
    if os.path.lexists(path) and not os.path.isfile(path):
        raise ValueError(f"{path} is not a file")
    return path


def _missing_folders(path):
    """The folders writing path would have to make, the deepest first: what a failed export takes away again."""
    missing, folder = [], os.path.dirname(path)
    while not os.path.isdir(folder):
        missing.append(folder)
        folder = os.path.dirname(folder)
    return missing


def _take_back(made):
    for path in made:
        try:
            os.rmdir(path) if os.path.isdir(path) else os.unlink(path)
        except OSError as error:
            log.warning("Shape export: could not remove %s: %s", path, error)


def export_shape(context, filepath, game_folder, overwrite_picture, write_file):
    """Exports the selected mesh. write_file(path, bytes) is the level export's own writer: whole or not at all, and a file that
    was there is kept as .bak.

    Returns what to tell the user; raises ValueError, having written nothing, for anything that can't be a shape.
    """
    obj = the_mesh(context)
    target = os.path.abspath(bpy.path.abspath(filepath))
    name, ending = os.path.splitext(os.path.basename(target))
    if ending.lower() != ".rif":
        raise ValueError("Choose a file with the .rif extension")
    if not NAME.fullmatch(name) or name.upper() in DEVICES:
        raise ValueError("Name the shape with plain letters, digits, _ or - (at most 63): Open Inteng takes no other name")
    if not os.path.isdir(os.path.dirname(target)) or os.path.islink(target):
        raise ValueError("Choose a file in a folder that exists, and not a link")

    mesh = _checked_mesh(context, obj)
    try:
        image = the_picture(obj, mesh)
        root = _game_folder(target, bpy.path.abspath(game_folder) if game_folder else "")
        picture = _picture_target(root, name)
        size = rim_size(*image.size)
        data = _rif_bytes(mesh, name, size)
        if len(data) > MAX_FILE_BYTES:
            raise ValueError(f"The shape file would be {len(data):,} bytes, over the {MAX_FILE_BYTES:,} Open Inteng takes. "
                             "Add a Decimate modifier and export again")
        points, faces = len(mesh.vertices), len(mesh.polygons)
        spans = [max(v.co[axis] for v in mesh.vertices) - min(v.co[axis] for v in mesh.vertices) for axis in range(3)]
    finally:
        bpy.data.meshes.remove(mesh)

    pixels = _rim_bytes(image, *size)
    same = False
    if os.path.isfile(picture):
        with open(picture, "rb") as stream:
            same = stream.read(len(pixels) + 1) == pixels
        if not same and not overwrite_picture:
            raise ValueError(f"{picture} is already there with another picture: tick Overwrite picture, or give the shape "
                             "another name")
    made = []
    try:
        if not same:
            new = not os.path.lexists(picture)
            made = _missing_folders(picture)
            os.makedirs(os.path.dirname(picture), exist_ok=True)
            write_file(picture, pixels)
            if new:
                made = [picture] + made
        write_file(target, data)
    except (OSError, ValueError):
        _take_back(made)
        raise
    log.info("Shape exported: %s (%d points, %d triangles), picture %s", target, points, faces, picture)
    return (f"Saved {os.path.basename(target)} ({points:,} points, {faces:,} triangles, "
            f"{spans[0]:.2f} x {spans[1]:.2f} x {spans[2]:.2f} m) and {os.path.relpath(picture, root)} ({size[0]} x {size[1]}). "
            "In Open Inteng: Object Placement > Create > With shape > Choose")
