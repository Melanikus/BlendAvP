# SPDX-License-Identifier: GPL-3.0-or-later

"""Blender's copies of a level material ARE that material, in every export path (Dietrich, 2026-11-29; the owner: "we need to dedupe
textures"): a door pose's texture check (door_morph.pose_texture_words: his BaseHub_MORPH), mesh_signature and the import snapshot
(vertex_export), the whole-shape writer, the texture picker and new geometry; and "Use the original textures" (avp_panels.py) gives the
slots back their originals.

Copying a module with Ctrl+C / Ctrl+V gives the copy new copies of the module's materials AND of their pictures, named <material>.001,
.002 ... (measured in Blender 5.2 on his Stranded: "..._dropshipbay01t.003", its picture "...dropshipbay01t.rim.003"; Shift+D, with
Blender's own settings, shares the materials instead). They show the same game texture, so no export may take one for a change to a
module, or write a new texture for it. A material counts as its original when all three hold:
  - its name is the original's name with Blender's ".NNN" after it;
  - both show the same game texture: the import's TEX_PATH_PROP (the .rim the material was made from), the same on both;
  - their pictures are the same: the same size and the same pixels (a copy he painted on is a texture of his own, and stays itself).
Anything else is itself. Untextured (flat colour) materials have no game texture to compare, and stay themselves (the owner's spec is the
textures; Bishop, 11-29: "Leave untextured copies as they are unless he asks").
"""

from array import array
import re

import bpy

from .image_codec import MAX_IMAGE_BYTES, dimensions
from .materials import TEX_PATH_PROP

_COPY_NAME = re.compile(r"(?P<original>.+)\.\d{3,}")   # Blender numbers a copy .001, .002 ... and on past .999
_MOST_STEPS = 16   # a copy of a copy ("x.001.001") is followed back at most this far (each step makes the name 4 letters shorter anyway)


def _picture(material):
    """A material's one picture (its one image texture node's image), or None for none or for several. (Its node tree is read as it is:
    Material.use_nodes is to go in Blender 6.0, which says so in 5.2, and every material then has its node tree.)"""
    tree = material.node_tree
    images = [node.image for node in tree.nodes if node.type == 'TEX_IMAGE' and node.image is not None] if tree is not None else []
    return images[0] if len(images) == 1 else None


def same_picture(first, second):
    """True when two images hold the same picture: the same image, or the same size and the same pixels.

    Two packed images neither of which was painted on since it was loaded (is_dirty) hold the same pixels when their packed bytes are the
    same (a pasted copy carries its original's packed file byte for byte): those bytes are compared, which is far quicker than the pixels.
    Otherwise the pixels themselves are.

    BOUNDED (Vasquez's LOW, 11-29): only a picture no bigger than the add-on reads a level texture at all (image_codec.dimensions: each side
    at most 2048, at most 1M pixels; at most 4 channels; a packed file at most MAX_IMAGE_BYTES) is compared. A bigger one is no level
    texture, so a material holding one is itself, and no pixel array of it is ever made (16,384 a side would be two arrays of 1 GiB)."""
    if first == second:
        return True
    if tuple(first.size) != tuple(second.size) or first.channels != second.channels or not 0 < first.channels <= 4:
        return False
    try:
        dimensions(int(first.size[0]), int(first.size[1]))
    except ValueError:
        return False
    packed = first.packed_file is not None and second.packed_file is not None
    if packed and max(first.packed_file.size, second.packed_file.size) > MAX_IMAGE_BYTES:
        return False
    if (packed and not first.is_dirty and not second.is_dirty
            and first.packed_file.size == second.packed_file.size and first.packed_file.data == second.packed_file.data):
        return True
    count = first.size[0] * first.size[1] * first.channels
    one, other = array("f", [0.0]) * count, array("f", [0.0]) * count
    first.pixels.foreach_get(one)
    second.pixels.foreach_get(other)
    return one == other


def original_of(material):
    """The level material that `material` is Blender's copy of (the module's own, from the import); `material` itself when it is no copy
    of one; None for an empty slot."""
    for _ in range(_MOST_STEPS):
        if material is None:
            return None
        match = _COPY_NAME.fullmatch(material.name)
        texture = material.get(TEX_PATH_PROP)
        if match is None or not isinstance(texture, str) or not texture:
            return material
        original = bpy.data.materials.get(match.group("original"))
        if original is None or original.get(TEX_PATH_PROP) != texture:
            return material
        mine, theirs = _picture(material), _picture(original)
        if mine is None or theirs is None or not same_picture(mine, theirs):
            return material
        material = original
    return material


def counted_name(material):
    """The name a slot's material counts as, everywhere a module is compared with its import or written: its original's for Blender's
    copy of one, its own otherwise; "" for an empty slot."""
    original = original_of(material)
    return original.name if original is not None else ""


def counted_saved_name(name):
    """A material name kept in a module's import snapshot, as counted_name counts it now (the snapshot keeps the names the module had)."""
    material = bpy.data.materials.get(name) if isinstance(name, str) and name else None
    return counted_name(material) if material is not None else name


def copies_in(meshes):
    """[(mesh, slot, copy, original)] for every slot of `meshes` that holds Blender's copy of a level material."""
    found = []
    for mesh in meshes:
        for slot, material in enumerate(mesh.materials):
            original = original_of(material)
            if original is not None and original is not material:
                found.append((mesh, slot, material, original))
    return found
