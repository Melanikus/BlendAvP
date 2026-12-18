# SPDX-License-Identifier: GPL-3.0-or-later
# Written 2026-12-12 for the AvP port.
"""A GAME'S SHAPE, COPIED FOR THE ONE OBJECT A MAPPER EDITED (entry 37b of the add-on's orders; the lead's ruling (A) of 2026-12-12).

WHAT A GAME'S SHAPE IS (game_shape, below): the shape of a PLACED object (its OBJHEAD1 flag 0x400) that is LINKED to the game's own shape
file (its REBSHAPE holds an SHPEXTFL: the shape file's name and the list of its pictures). Pickups, weapons, lamps and monitors are made
this way, and one such shape is usually drawn for many objects (in Genshd1 one lamp's shape is used by 27). The game makes one copy of it
for all of them (SHPHEAD1 flag 0x1000; projload.cpp:2145 at avpx 5e1598d5). So an edit written into it would change every one of them,
and every later insert of that thing.

WHAT THE MAPPER IS ASKED (addendum 2 of entry 37; the question itself is entry 37c): "This is a map shape, like a pickup, weapon, light,
monitor. ... Continue?". The answer is kept on the object, as ANSWER: "yes" or "no". Export writes an edited game object only on "yes".
Without an answer, or on "no", nothing of that object is written, the rest of the level is, and Export's words name it.

WHAT "YES" WRITES (Copies): the object's own new shape, rebuilt from its mesh (whole_shape.plan in copy mode), after the level's last shape:
- its number is one past the level's highest: the game keeps its shapes in a list by that number, and an object's number must name one
  (mishchnk.cpp:520-577);
- no link to the shape file (no SHPEXTFL) and no "one copy for all" flag: the game makes it for this object alone (projload.cpp:2185-
  2240). A copied shape therefore no longer takes the shape file's later changes (the add-on's notes say so);
- its list of object names (in SHPHEAD1) is this object's name;
- its pictures are the level's own. A shape with a list numbers its pictures by that list, a plain shape by the level's list, BMPNAMES
  (chunk_load.cpp, setup_tex_conv_array). Each picture the copy draws with is found in BMPNAMES (the same file, the same flags) or added
  there after the last entry: the shape list's own entry, with the next free number. The game loads both the same way (LoadPictureItNames
  with the entry's name and flags; a list entry with the whole-path flag, ChunkBMPFlag_IFF, uses its name as it is);
- the pieces it breaks into (SHPFRAGS) are carried, their pictures renumbered the same way: the game makes them with the shape's own
  numbering (chunk_load.cpp:1397-1460);
- the object's header names the new number, and its baked light colours are rebuilt for its points (whole_shape);
- everything else, the original shape, every other object and AvPx's AVPXDATA among it, byte for byte.

WHAT IT REFUSES, in words, writing nothing of that object: animated pictures (TEXTANIM), a door's poses and the rest whole_shape refuses
(among it the polygon change list, SHPPCINF: the game never reads it, but a copy rebuilt from the mesh would leave it describing the
old polygons);
a texture picked with the picker; a picture named by the shape file's folder instead of its whole path; a picture the level already lists
with other settings; a polygon whose picture number the shape's own list doesn't name; a new picture in a level that has textures added
with the picker (both would take the same numbers). Each is a later card.
"""

import struct

from .config import OBJECT_FLAG_PLACED_OBJECT as PLACED

ANSWER = "avp_blender_plugin_game_shape_copy"   # on the object: the mapper's answer to the copy question
YES = "yes"
NO = "no"
ONE_FOR_ALL = 0x1000          # SHPHEAD1 flags: one copy of the shape for every object that uses it (projload.cpp:2145)
WHOLE_PATH = 0x01000000       # a picture entry named by its whole path under the game's pictures (ChunkBMPFlag_IFF)
NOT_BY_NUMBER = 0x8000        # a textured polygon's colour with this bit set names no picture number (copy_to_shapeheader)
POLYGON_SIZE = 36             # one SHPPOLYS polygon: type, normal, flags, colour, then 5 corners
COLOUR_AT = 12                # ...its colour: the UV list's number in the high 16 bits, the picture's in the low 15
RECORD_HEAD = 20              # a picture entry: flags, number, version, priority, transparency; then its name
MAX_PICTURE = 32767           # the most a polygon's 15 bits can name (bitmap_names.cpp refuses more)
HEADER_NAMES_AT = 64          # SHPHEAD1: the count of object names, after flags, user, number, counts, radius, box and version
OBJECT_NAME_AT = 60           # OBJHEAD1: the object's name
OBJECT_SHAPE_AT = 56          # OBJHEAD1: the number of the shape it uses


def _payload(raw, node):
    return raw[node.offset + 12:node.offset + node.size]


def _one(node, identifier):
    """The node's one direct part of that kind (the game's lookup_single_child), or None."""
    found = [part for part in node.children or () if part.identifier == identifier]
    return found[0] if len(found) == 1 else None


def game_shape(raw, object_node, shape):
    """Words naming the game's shape an object uses, or None when it isn't one: a placed object (OBJHEAD1 flag 0x400) whose shape is
    linked to a shape file (an SHPEXTFL in its REBSHAPE). Read from the level's bytes, never from Blender."""
    if object_node is None or shape is None or object_node.identifier != b"RBOBJECT" or shape.identifier != b"REBSHAPE":
        return None
    head = _one(object_node, b"OBJHEAD1")
    link = _one(shape, b"SHPEXTFL")
    if head is None or link is None or head.size < 16:
        return None
    if not struct.unpack_from("<i", raw, head.offset + 12)[0] & PLACED:
        return None
    name = _one(link, b"RIFFNAME")
    file = _payload(raw, name).split(b"\0", 1)[0][:64].decode("ascii", "replace") if name is not None else ""
    return f"a game's shape, linked to the shape file {file}" if file else "a game's shape, linked to a shape file"


def pictures(data, label):
    """A picture list (BMPNAMES, or a shape's BMPLSTST) read strictly, as (its entries, where its last one ends): each entry is (flags,
    number, name, the entry's own bytes). Every count and size from the file is checked before it is used (Tao 3)."""
    if len(data) < 4:
        raise ValueError(f"{label} has no count")
    count = struct.unpack_from("<I", data)[0] & 0xFFFF
    if count > (len(data) - 4) // (RECORD_HEAD + 4):
        raise ValueError(f"{label} counts more pictures than it holds")
    entries, numbers, at = [], set(), 4
    for _ in range(count):
        flags, number = struct.unpack_from("<Ii", data, at)
        if not 0 <= number <= MAX_PICTURE or number in numbers:
            raise ValueError(f"{label} has a picture number out of range or twice ({number})")
        end = data.find(b"\0", at + RECORD_HEAD)
        if end < 0:
            raise ValueError(f"{label}: a picture's name has no end")
        size = RECORD_HEAD + ((end - at - RECORD_HEAD + 4) & ~3)     # its name, its zero byte, up to 3 more (chunk.hpp StepPastName)
        if at + size > len(data):
            raise ValueError(f"{label} is cut short")
        name = data[at + RECORD_HEAD:end]
        if not name or not name.isascii():
            raise ValueError(f"{label}: a picture's name isn't plain letters")
        entries.append((flags, number, name, data[at:at + size]))
        numbers.add(number)
        at += size
    return entries, at


def own_pictures(raw, shape, label):
    """The shape's own picture list (its SHPEXTFL's BMPLSTST) as {number: (flags, name, the entry's bytes)}, read strictly; None when it
    has none, and then its polygons number the level's pictures (the game's setup_tex_conv_array)."""
    link = _one(shape, b"SHPEXTFL")
    if link is None:
        return None
    lists = [part for part in link.children or () if part.identifier == b"BMPLSTST"]
    if not lists:
        return None
    if len(lists) > 1:
        raise ValueError(f"{label}: its shape lists its pictures twice")
    entries, _ = pictures(_payload(raw, lists[0]), f"{label}: its shape's picture list")
    return {number: (flags, name, record) for flags, number, name, record in entries}


def edited(obj, saved):
    """True when the object's mesh is not what the import made: a point moved, a point or face added or taken away, a UV or material
    changed, a texture picked. The same questions Export asks of a module, from the object's import snapshot."""
    from .new_geometry import has_additions
    from .vertex_export import baseline_coordinates, coordinate_bytes, mesh_signature
    from .whole_shape import needs_rebuild
    mesh = obj.data
    counts = saved.get("mesh_counts")
    if not isinstance(counts, list) or len(counts) != 4 or len(mesh.vertices) != counts[0]:
        return True
    return bool(has_additions(mesh, saved) or needs_rebuild(obj, saved) or mesh_signature(mesh) != saved.get("signature")
                or obj.get("avp_blender_plugin_texture_edits")
                or coordinate_bytes(mesh) != baseline_coordinates(saved, len(mesh.vertices), obj.name))


class Copies:
    """The copies one Export writes, in the order it makes them: numbers given in turn past the level's highest shape, and each picture
    added to the level's list once."""

    def __init__(self, raw, tree, record):
        self.raw, self.tree = raw, tree
        self.custom_textures = bool(record.get("custom_textures"))
        self.shapes = [node for node in tree.children or () if node.identifier == b"REBSHAPE"]
        self.chunks = []          # each copy's whole REBSHAPE, in order
        self.payloads = {}        # chunk offset -> new payload: the edited objects' headers and light colours
        self.added = []           # the pictures added to the level's list: (flags, number, name, the entry's bytes)
        self._next = None         # the next copy's number
        self._level = None        # (the level's BMPNAMES node, its entries, where its last entry ends)

    def _number(self, label):
        if self._next is None:
            numbers = []
            for shape in self.shapes:
                head = _one(shape, b"SHPHEAD1")
                if head is None or head.size < 12 + HEADER_NAMES_AT + 4:
                    raise ValueError(f"{label}: a shape of the level has no header to number the copy by")
                numbers.append(struct.unpack_from("<i", self.raw, head.offset + 32)[0])
            self._next = max(numbers) + 1
        if not 0 <= self._next <= 0x7FFFFFFF:
            raise ValueError(f"{label}: the level's shape numbers leave no number for a copy")
        return self._next

    def _level_pictures(self, label):
        if self._level is None:
            from .raw_rif import walk_tree
            lists = [node for node in walk_tree(self.tree) if node.identifier == b"BMPNAMES"]
            if len(lists) != 1:
                raise ValueError(f"{label}: the level has {len(lists)} picture lists (BMPNAMES), not one")
            entries, end = pictures(_payload(self.raw, lists[0]), "the level's picture list (BMPNAMES)")
            self._level = (lists[0], entries, end)
        return self._level

    def _level_number(self, flags, name, record, label):
        """The number the level's list gives this picture: its entry for the same file with the same flags, or a new entry added."""
        words = name.decode("ascii")
        if not flags & WHOLE_PATH:
            raise ValueError(f"{label}: its picture {words} is named by its shape file's folder, not by its whole path")
        node, entries, end = self._level_pictures(label)
        for level_flags, number, level_name, _ in entries + self.added:
            if level_name.lower() == name.lower():
                if level_flags != flags:
                    raise ValueError(f"{label}: the level already lists its picture {words} with other settings")
                return number
        if self.custom_textures:
            raise ValueError(f"{label}: its picture {words} would be added to a level that has textures added with the picker")
        if end != node.size - 12:
            raise ValueError(f"{label}: the level's picture list has bytes after its last picture")
        number = max([number for _, number, _, _ in entries + self.added], default=-1) + 1
        if number > MAX_PICTURE or len(entries) + len(self.added) >= 0xFFFF:
            raise ValueError(f"{label}: the level's picture list is full")
        self.added.append((flags, number, name, record[:4] + struct.pack("<i", number) + record[8:]))
        return number

    def _renumbered(self, polygons, own, label):
        """SHPPOLYS bytes with each textured polygon's picture taken from the shape's own numbering to the level's."""
        from .whole_shape import TEXTURED
        polygons = bytearray(polygons)
        if len(polygons) % POLYGON_SIZE:
            raise ValueError(f"{label}: its polygons don't divide into whole polygons")
        for index in range(len(polygons) // POLYGON_SIZE):
            at = index * POLYGON_SIZE
            colour = struct.unpack_from("<I", polygons, at + COLOUR_AT)[0]
            if struct.unpack_from("<i", polygons, at)[0] not in TEXTURED or colour & NOT_BY_NUMBER:
                continue
            if colour & 0x7FFF not in own:
                raise ValueError(f"{label}: its polygon {index} draws with picture {colour & 0x7FFF}, which its shape's own list "
                                 "doesn't name")
            flags, name, record = own[colour & 0x7FFF]
            struct.pack_into("<I", polygons, at + COLOUR_AT, (colour & 0xFFFF0000) | self._level_number(flags, name, record, label))
        return bytes(polygons)

    def add(self, scene, obj, result, kind):
        """Rebuilds obj's shape as its own copy (whole_shape in copy mode) and keeps it for finish(); returns Export's words. `result`
        is the level as Export has it so far (a light's move is in it). Raises ValueError, in words, keeping nothing of this object."""
        from . import whole_shape
        label = obj.name
        source, replacements, _ = whole_shape.plan(scene, obj, copy=True)
        own = own_pictures(source.raw, source.shape, label)
        polygons_node = source.fields[b"SHPPOLYS"]
        polygons = replacements.get(polygons_node.offset, source.payload(b"SHPPOLYS"))
        pieces = _one(source.shape, b"SHPFRAGS")
        piece_polygons = {}       # a piece's SHPPOLYS offset -> its renumbered polygons
        added_before = len(self.added)
        try:
            # ---- each textured polygon's picture, the shape's and its pieces', from the shape's own numbering to the level's (with
            # no own list they are the level's already)
            if own is not None:
                polygons = self._renumbered(polygons, own, label)
                if pieces is not None:
                    for piece in pieces.children or ():
                        if piece.identifier != b"SUBSHAPE":
                            continue
                        for part in piece.children or ():
                            if part.identifier == b"SHPPOLYS":
                                piece_polygons[part.offset] = self._renumbered(_payload(source.raw, part), own, f"{label}'s piece")
            # ---- its header: the new number, no "one copy for all", this object's name as its list of names
            number = self._number(label)
            head = bytearray(replacements[source.fields[b"SHPHEAD1"].offset])
            if len(head) < HEADER_NAMES_AT + 4:
                raise ValueError(f"{label}: its shape's header is cut short")
            struct.pack_into("<i", head, 0, struct.unpack_from("<i", head)[0] & ~ONE_FOR_ALL)
            struct.pack_into("<i", head, 20, number)
            object_head = _one(source.object_node, b"OBJHEAD1")
            data = bytearray(result[object_head.offset + 12:object_head.offset + object_head.size])
            end = data.find(b"\0", OBJECT_NAME_AT)
            if len(data) < OBJECT_NAME_AT or end < 0:
                raise ValueError(f"{label}: its object's name can't be read")
            names = struct.pack("<i", 1) + bytes(data[OBJECT_NAME_AT:end]) + b"\0"
            head = bytes(head[:HEADER_NAMES_AT]) + names + b"\0" * (-(HEADER_NAMES_AT + len(names)) % 4)
            struct.pack_into("<i", data, OBJECT_SHAPE_AT, number)
        except ValueError:
            del self.added[added_before:]
            raise
        # ---- the copy, whole: the original's parts but the link, each rebuilt one written in
        parts = []
        for part in source.shape.children:
            if part.identifier == b"SHPEXTFL":
                continue
            if part is pieces:
                parts.append(whole_shape._rebuilt(source.raw, part, piece_polygons))
                continue
            if part.offset == source.fields[b"SHPHEAD1"].offset:
                body = head
            elif part.offset == polygons_node.offset:
                body = bytes(polygons)
            elif part.offset in replacements:
                body = replacements[part.offset]
            else:
                parts.append(source.raw[part.offset:part.offset + part.size])
                continue
            parts.append(part.identifier + struct.pack("<i", len(body) + 12) + body)
        body = b"".join(parts)
        self.chunks.append(b"REBSHAPE" + struct.pack("<i", len(body) + 12) + body)
        self.payloads[object_head.offset] = bytes(data)
        for part in source.object_node.children or ():
            if part.identifier == b"SHPVTINT" and part.offset in replacements:
                self.payloads[part.offset] = replacements[part.offset]
        self._next = number + 1
        return (f"{obj.name}: its edit is written as its own copy of {kind} (shape {number}); every other object keeps the original, "
                "and the copy no longer takes the shape file's changes")

    def finish(self, result):
        """({chunk offset: new payload}, {chunk offset: chunks put right after it}) for replace_payloads: the edited objects' headers
        and light colours, the level's picture list with its added entries, and the copies after the level's last shape."""
        if not self.chunks:
            return {}, {}
        payloads = dict(self.payloads)
        if self.added:
            node = self._level[0]
            data = bytearray(result[node.offset + 12:node.offset + node.size])
            count = struct.unpack_from("<I", data)[0]
            struct.pack_into("<I", data, 0, (count & 0xFFFF0000) | ((count & 0xFFFF) + len(self.added)))
            data += b"".join(record for _, _, _, record in self.added)
            payloads[node.offset] = bytes(data)
        return payloads, {self.shapes[-1].offset: b"".join(self.chunks)}
