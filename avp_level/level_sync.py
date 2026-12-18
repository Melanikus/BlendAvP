# Written 2026-12-04 for the AvP port.
"""SYNC FROM LEVEL FILE: the level's .rif is read again into the .blend's saved copy of the level, and Blender's own edits are kept.

Three versions of the level meet here:
- the SAVED COPY: the level as the .blend keeps it (as it was imported, or as it was last exported);
- the FILE: the level's .rif as it is on disk now (changed by another editor, by AvPx's riders, by hand);
- BLENDER'S EDITS: exactly what Export would write today, worked out by Export's own planner in memory (nothing is written).

Each part of the level (a chunk) is followed from the saved copy into the file and into Export's result, so a part that moved along
(something put in front of it) is still the same part. Then, part by part:
- changed only in the file: the file's version is taken, and Blender is shown it where Blender shows that part (a track's keys and
  ticks, a lamp or a marker's place, an object's place, an object's shape, built again as the import builds it: shape_rebuild.py);
- changed only in Blender: Blender's edit is kept, and the next Export writes it onto the file's version;
- changed on both sides: nothing is chosen. The object is HELD: the file's bytes are kept, Blender's edit is kept, it is named in the
  report with what changed, and Export leaves it as the file has it, and says so, until it is settled.
A track is two things, its keys and its ticks: the keys from one side and the ticks from the other is a merge, said by name.

The file is outside input. It is read by the same checked reader the import uses (rif_loader.read_level_file, load_rif_auto,
level_validation.read_level, raw_rif.read_tree), and a file that is missing, damaged or not a level is refused before anything is
changed. The whole Sync is one undo step.
"""

from contextlib import contextmanager
from dataclasses import dataclass, field
import base64
import functools
import hashlib
import json
import math
import os
import struct
import textwrap

import bpy
from mathutils import Matrix, Vector

from .door_morph import PROP_OWNER, PROP_TARGET
from .level_validation import read_level
from .parsers.shapes import parse_objhead1
from .raw_rif import MAX_RECORD_WORDS, MAX_TEXT_BYTES, read_blend_json, read_tree, source_from_text, walk_tree
from .rif_loader import load_rif_auto, read_level_file
from . import track_math as tm
from .track_import import PROP, TICKS, fingerprint, game_track, track_owner, pose_matrix
from .utils import log

HELD = "avp_blender_plugin_sync_held"                # on a held object: why it is held, in words
HELD_KINDS = "avp_blender_plugin_sync_held_kinds"    # on a held object: what each side changed, as a list of words (see _Hold)
HELD_FILE = "avp_blender_plugin_sync_held_file"      # on a held object: the level file's change, in words, for the Keep question
HELD_MATRIX = "avp_blender_plugin_sync_held_matrix"  # on a held object the file moved: its Blender place for the file's place
KEPT = "avp_blender_plugin_sync_kept"                # on an object whose own edit was kept over the file's: the file's change, in words
HELD_LEVEL = "avp_blender_plugin_sync_held_level"    # on a held object taken out of the level (its part was removed from the file)
HELD_REMOVED_EDITS = "avp_blender_plugin_sync_removed_edits"   # on such an object: its own "removed <key>" held panel edits (JSON)
STALE = "avp_blender_plugin_sync_stale"              # on an object whose shape the file changed and Sync couldn't build again:
                                                     # Blender still shows the old one
HELD_EDITS = "sync_held_edits"                       # in the level's record: panel edits held, keyed as the Edits Text keys them
SOURCE = "avp_blender_plugin_source_text"
EDITS_TEXT = "avp_blender_plugin_edits_text"
# the panel edits' text is at most this long (avp_fields reads no more), so every held edit and every note of an object's own held
# edits (HELD_REMOVED_EDITS) comes from at most this much: a longer one was not written by Sync
MAX_EDITS_BYTES = 1024 * 1024
LINKS = ("avp_blender_plugin_object_chunk_offset", "avp_blender_plugin_shape_chunk_offset",
         "avp_blender_plugin_data_chunk_offset", PROP_TARGET, PROP_OWNER)
OBJECT_LINK, SHAPE_LINK, DATA_LINK = LINKS[:3]
_TICK_BITS = tm.TICK_FLAGS
_WORDS = {b"SHPRAWVT": "points", b"SHPPOLYS": "faces", b"SHPUVCRD": "UVs", b"SHPVNORM": "normals", b"SHPPNORM": "normals",
          b"SHPHEAD1": "shape header", b"SHPCENTR": "centre", b"SHPVTINT": "baked light", b"OBJHEAD1": "place",
          b"STDLIGHT": "light", b"PLOBJLIT": "light", b"OBJTRAK2": "track", b"SHPMORPH": "door poses", b"SUBSHAPE": "door pose"}
_ignoring_holds = [0]


# --- holds, as Export reads them ---------------------------------------------------------------------------------------------------

@contextmanager
def holds_ignored():
    """While Sync works out Blender's edits, Export's planner runs as if nothing were held, so a held object's own edit is seen too."""
    _ignoring_holds[0] += 1
    try:
        yield
    finally:
        _ignoring_holds[0] -= 1


def held_words(obj):
    """Why the object is held (Export leaves it as the level file has it), or None when it isn't."""
    if _ignoring_holds[0]:
        return None
    words = obj.get(HELD)
    return words if isinstance(words, str) and words else None


def stale_words(obj):
    words = obj.get(STALE)
    return words if isinstance(words, str) and words else None


def kept_words(obj):
    """The level file's change that the object's own edit was kept over, or None."""
    words = obj.get(KEPT)
    return words if isinstance(words, str) and words else None


def kept_line(obj):
    """Export's line for an object whose edit was kept over the level file's change."""
    return f"{obj.name}: Blender's edit was kept over {kept_words(obj)}, so this Export writes Blender's edit there"


def export_line(obj, words):
    """Export's "Skipped edits" line for a held object."""
    return f"{obj.name}: held by Sync from level file ({words}), so Export leaves it as the level file has it until it is settled"


def stale_line(obj):
    return f"{obj.name}: {stale_words(obj)}, so its mesh edits are not exported; import the level again to edit its mesh"


def held_outside(scene, text):
    """Held objects taken out of the level (their part was removed from the file): Export still names them."""
    return [obj for obj in scene.objects if obj.get(HELD_LEVEL) == text.name and held_words(obj)]


# --- reading the level file ----------------------------------------------------------------------------------------------------------

def _level_file(record):
    """(path, the file's bytes, its decoded level, its chunk tree, the parts the reader can't read, its shapes and objects as the
    import reads them). Refused in words, before anything is changed, for a path that isn't a .rif on this computer, a file that isn't
    there, and a file the import would refuse."""
    path = record.get("level_file") or record.get("filepath")
    if not isinstance(path, str) or not path.strip():
        raise ValueError("The level keeps no file path to read again; import the level again; nothing was changed")
    full = os.path.abspath(bpy.path.abspath(path))
    # the path comes from the .blend, and a .blend can come from anyone: a network path would make Windows send this computer's
    # login to that machine just to look at the file, so only a file on this computer is read
    if full.startswith("\\\\") or full.startswith("//"):
        raise ValueError(f"Sync reads a level file on this computer only, not on a network path: {full}; nothing was changed")
    if os.path.splitext(full)[1].lower() != ".rif":
        raise ValueError(f"The level's stored path is not a .rif file: {full}; nothing was changed")
    if not os.path.isfile(full):
        raise ValueError(f"The level file is not there: {full}; nothing was changed")
    try:
        file_raw = read_level_file(full)
        decoded = load_rif_auto(file_raw)
        if decoded is None:
            raise ValueError("Unknown format")
        unread = []
        scan = read_level(decoded, skipped=unread)
        tree = read_tree(decoded)
    except OSError as error:
        raise ValueError(f"The level file can't be read: {full} ({error.strerror or error}); nothing was changed") from error
    except (ValueError, struct.error, IndexError, KeyError, OverflowError) as error:
        raise ValueError(f"The level file is refused, as the import refuses it: {full} ({error}); nothing was changed") from error
    return full, file_raw, decoded, tree, unread, scan


# --- following each part of the level from one version to another ----------------------------------------------------------------------

def _identity(raw, node):
    """What a part is called, so it is found again after something moved it along: an object by its name, a shape by its number,
    anything else by its kind (and, below, by how many of that kind come before it)."""
    if node.identifier == b"RBOBJECT":
        for child in node.children or ():
            if child.identifier == b"OBJHEAD1":
                head = parse_objhead1(raw[child.offset + 12:child.offset + child.size])
                if head is not None and head.tag:
                    return (b"RBOBJECT", head.tag)
                break
    elif node.identifier == b"REBSHAPE":
        for child in node.children or ():
            if child.identifier == b"SHPHEAD1" and child.size >= 36:
                return (b"REBSHAPE", struct.unpack_from("<i", raw, child.offset + 32)[0])
    return (node.identifier,)


def _keyed(raw, node):
    seen, keyed = {}, []
    for child in node.children or ():
        identity = _identity(raw, child)
        count = seen.get(identity, 0)
        seen[identity] = count + 1
        keyed.append((identity + (count,), child))
    return keyed


@dataclass
class _Side:
    """One version of the level (the file, or Export's result) against the saved copy. Every set holds saved-copy offsets."""
    raw: bytes
    nodes: dict
    match: dict = field(default_factory=dict)       # saved offset: this version's offset of the same part
    leaves: set = field(default_factory=set)        # parts whose bytes differ (parts with no parts of their own)
    structure: set = field(default_factory=set)     # parts whose list of parts differs (one added, removed or put in another order)
    removed: set = field(default_factory=set)       # parts this version doesn't have
    added: list = field(default_factory=list)       # (saved offset of the part it is in, this version's node)


def _compare(saved, saved_tree, raw, tree):
    side = _Side(raw, {node.offset: node for node in walk_tree(tree)})
    stack = [(saved_tree, tree)]
    while stack:
        mine, theirs = stack.pop()
        side.match[mine.offset] = theirs.offset
        same = saved[mine.offset:mine.offset + mine.size] == raw[theirs.offset:theirs.offset + theirs.size]
        if same and (mine.children is None) == (theirs.children is None):
            # the same bytes are the same parts, each the same distance along
            shift = theirs.offset - mine.offset
            for node in walk_tree(mine):
                side.match[node.offset] = node.offset + shift
            continue
        if mine.children is None or theirs.children is None:
            side.leaves.add(mine.offset)
            continue
        my_parts, their_parts = _keyed(saved, mine), _keyed(raw, theirs)
        if [key for key, _ in my_parts] != [key for key, _ in their_parts]:
            side.structure.add(mine.offset)
        theirs_by_key = dict(their_parts)
        for key, child in my_parts:
            other = theirs_by_key.get(key)
            if other is None:
                side.removed.add(child.offset)
            else:
                stack.append((child, other))
        mine_keys = {key for key, _ in my_parts}
        side.added.extend((mine.offset, child) for key, child in their_parts if key not in mine_keys)
    return side


def _touches(side, skip):
    """(kind, saved offset) for every difference, leaving out the parts in `skip` (the played tracks, which have rules of their own)."""
    return ([("leaf", offset) for offset in side.leaves if offset not in skip]
            + [("structure", offset) for offset in side.structure]
            + [("removed", offset) for offset in side.removed if offset not in skip])


def _hits(span, touch, nodes):
    """True when a difference reaches a part spanning `span` (start, end) of the saved copy. A changed list of parts reaches only what
    is inside it: a part added in front of everything does not reach the parts it moved along."""
    kind, offset = touch
    start, end = offset, offset + nodes[offset].size
    if kind == "structure":
        return span[0] <= start < span[1]
    return start < span[1] and span[0] < end


def _part_words(touches, nodes):
    words = []
    for kind, offset in touches:
        identifier = nodes[offset].identifier
        word = _WORDS.get(identifier, identifier.decode("ascii", "replace").strip("\0"))
        word = {"structure": f"{word} parts", "removed": f"{word} removed", "unread": f"{word} unreadable"}.get(kind, word)
        if word not in words:
            words.append(word)
    return ", ".join(words[:6]) + (", and more" if len(words) > 6 else "")


# --- the tracks ------------------------------------------------------------------------------------------------------------------------

def _flags_at(raw, node):
    """Where the track's flags word is, or None for a track too short to hold one."""
    count = struct.unpack_from("<i", raw, node.offset + 12)[0]
    at = node.offset + 16 + count * 76
    return at if 0 <= count and at + 4 <= node.offset + node.size else None


def _without_flags(raw, node):
    at = _flags_at(raw, node)
    body = raw[node.offset + 12:node.offset + node.size]
    if at is None:
        return body, None
    start = at - node.offset - 12
    return body[:start] + body[start + 4:], struct.unpack_from("<I", raw, at)[0]


def _head(raw, object_node):
    heads = [child for child in object_node.children or () if child.identifier == b"OBJHEAD1"]
    if len(heads) != 1:
        return None
    return parse_objhead1(raw[heads[0].offset + 12:heads[0].offset + heads[0].size])


def _moved_rest(saved_raw, file_raw, object_node, file_node, scale, rest):
    """The object's Blender place for the file's place, worked out from where it was (its saved matrix and the saved copy's place);
    None when the place is the same or can't be read."""
    old, new = _head(saved_raw, object_node), _head(file_raw, file_node)
    if old is None or new is None or (tuple(old.pos), tuple(old.quat)) == (tuple(new.pos), tuple(new.quat)):
        return None
    qx, qy, qz, qw = new.quat
    return pose_matrix(new.pos, (qw, qx, qy, qz), old, scale, rest)


def _ticks_of(obj):
    return sum(flag for name, flag, _ in TICKS if obj.get(name, False))


@dataclass
class _Track:
    obj: object
    record: dict
    rest: object = None        # the object's new Blender place, when the file moved it
    action: str = ""           # "", "rekey" (from the file), "merge_ticks" (keys kept), "merge_keys" (ticks kept), "removed"
    file_flags: int = 0


# --- a held object, and what each side changed ---------------------------------------------------------------------------------------

# The words a hold keeps in HELD_KINDS. The level file's side: "keys", "ticks" (a track), "track_removed", "place", "light", "marker",
# "shape" (its mesh), "other", "removed" (its part is gone), "unread" (its part can't be read), "edit" (a panel edit waits). Blender's
# side, so a settle button keeps what only Blender changed: "mine_keys", "mine_ticks", "mine_shape"; and the file's other half of a
# track: "file_keys", "file_ticks".
_PLACE_IDS = {b"OBJHEAD1"}
_LIGHT_IDS = {b"STDLIGHT", b"PLOBJLIT"}
_MARKER_IDS = {b"VIOBJECT", b"SOUNDOB2", b"AVPCABLE", b"PARGENER", b"AVPSTART", b"PLACHIER", b"AVPGENER"}


@dataclass
class _Hold:
    words: list = field(default_factory=list)
    kinds: set = field(default_factory=set)
    file_words: list = field(default_factory=list)
    matrix: object = None      # 16 numbers: the object's Blender place for the file's place, when the file moved it

    @property
    def text(self):
        return "; ".join(self.words)


def _kinds(touches, nodes):
    """What the level file changed in an object's parts, as hold kinds."""
    kinds = set()
    for _, offset in touches:
        identifier = nodes[offset].identifier
        if identifier in _PLACE_IDS:
            kinds.add("place")
        elif identifier in _LIGHT_IDS:
            kinds.add("light")
        elif identifier in _MARKER_IDS:
            kinds.add("marker")
        elif identifier.startswith(b"SHP") or identifier in (b"REBSHAPE", b"SUBSHAPE"):
            kinds.add("shape")
        else:
            kinds.add("other")
    return kinds


def _read_kinds(obj):
    try:
        kinds = read_blend_json(obj.get(HELD_KINDS) or "[]", MAX_RECORD_WORDS)
    except ValueError:
        kinds = []
    return {kind for kind in kinds if isinstance(kind, str)} if isinstance(kinds, list) else set()


def _read_matrix(obj):
    values = obj.get(HELD_MATRIX)
    values = list(values) if values is not None and hasattr(values, "__len__") and not isinstance(values, str) else None
    return _numbers(values, 16)


def _held_file(obj):
    words = obj.get(HELD_FILE)
    return words if isinstance(words, str) else ""


def _set_hold(obj, held):
    """Writes a hold onto the object, added to one it already has from an earlier Sync."""
    kinds = _read_kinds(obj) | held.kinds
    file_words = [words for words in _held_file(obj).split(" and ") if words]
    for words in held.file_words:
        if words not in file_words:
            file_words.append(words)
    obj[HELD] = held.text
    obj[HELD_KINDS] = json.dumps(sorted(kinds))
    obj[HELD_FILE] = " and ".join(file_words)
    if held.matrix is not None:
        obj[HELD_MATRIX] = list(held.matrix)
    if KEPT in obj:
        del obj[KEPT]


def _clear_hold(obj):
    for name in (HELD, HELD_KINDS, HELD_FILE, HELD_MATRIX, HELD_LEVEL, HELD_REMOVED_EDITS):
        if name in obj:
            del obj[name]


# --- the Sync ------------------------------------------------------------------------------------------------------------------------

def _matrix(values):
    return Matrix([values[row * 4:row * 4 + 4] for row in range(4)])


def _flat(matrix):
    return [value for row in matrix for value in row]


def _int(value):
    return value if isinstance(value, int) and not isinstance(value, bool) else None


# --- what a .blend keeps, checked before anything changes ----------------------------------------------------------------------------
# A .blend can come from anyone. Sync, Take and Keep each have a line before which nothing is changed; every value from the .blend that
# the code after that line reads is checked here, before it, so a crafted .blend is refused in words with nothing changed, never left
# half synced.

_MOST_FPS = 120              # the import's own bounds for the frame rate a track is keyed at (operator.py, animation_fps)
_MOST_FRAME = 1048574        # Blender's last frame (MAXFRAME)


def _numbers(values, count):
    """`values` as a list of `count` finite numbers, or None for anything else."""
    if not isinstance(values, (list, tuple)) or len(values) != count:
        return None
    if not all(isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) for value in values):
        return None
    return list(values)


def _saved_place(placements, offset, name):
    """The object's Blender place as the level's record keeps it (16 numbers), or None when the record keeps none for it. Refused in
    words when the record keeps something else there."""
    place = placements.get(str(offset)) if offset is not None else None
    if place is None:
        return None
    values = _numbers(place.get("matrix"), 16) if isinstance(place, dict) else None
    if values is None:
        raise ValueError(f"{name}: the level's record keeps a place for it that is not 16 numbers; import the level again; "
                         "nothing was changed")
    return values


def _track_record(obj):
    """The object's track record, read and checked: refused in words when it isn't a record, or when its frame rate or its first frame
    isn't one a track can be keyed at."""
    words = obj.get(PROP)
    try:
        record = read_blend_json(words, MAX_RECORD_WORDS) if isinstance(words, str) else None
    except ValueError:
        record = None
    if not isinstance(record, dict):
        raise ValueError(f"{obj.name}: its track record can't be read; import the level again; nothing was changed")
    fps, frame_zero = record.get("fps", 60), record.get("frame_zero", 0)
    if _int(fps) is None or not 1 <= fps <= _MOST_FPS:
        raise ValueError(f"{obj.name}: its track record keeps a frame rate that isn't 1 to {_MOST_FPS}; nothing was changed")
    if (not isinstance(frame_zero, (int, float)) or isinstance(frame_zero, bool) or not math.isfinite(frame_zero)
            or abs(frame_zero) > _MOST_FRAME):
        raise ValueError(f"{obj.name}: its track record keeps a first frame Blender doesn't have; nothing was changed")
    return record


def _moved_record(record, nodes, moved_to):
    """A copy of a track record (a dict) with its chunk and object links moved to where the new level file has them."""
    moved = dict(record)
    for part in ("chunk", "object"):
        if _int(moved.get(part)) in nodes and moved_to(moved[part]) is not None:
            moved[part] = moved_to(moved[part])
    return moved


def _checked_scale(record):
    scale = record.get("scale")
    if not isinstance(scale, (int, float)) or isinstance(scale, bool) or not math.isfinite(scale) or scale <= 0:
        raise ValueError("The level's record keeps no import scale Sync can use; import the level again; nothing was changed")
    return scale


def _held_edits(record):
    held = record.get(HELD_EDITS)
    if held is None:
        return {}
    if not isinstance(held, dict):
        raise ValueError("The level's record keeps its held panel edits in a form Sync can't read; nothing was changed")
    return dict(held)


def _keying(obj, record, placements, object_at, frame_start):
    """What keying the object's track again from the level file reads, checked now. `object_at` is where its object will be."""
    current = _track_record(obj)
    return _Keying(object_at=object_at, rest=_saved_place(placements, object_at, obj.name), fps=current.get("fps", 60),
                   frame_zero=current.get("frame_zero", frame_start), scale=_checked_scale(record))


@dataclass
class _Keying:
    """Everything keying an object's track again from the level file reads, checked before anything changes."""
    object_at: int     # its object's chunk (None: the link isn't a number, so the track isn't played here)
    rest: list         # its Blender place at the file's place, 16 numbers (None: the record keeps none)
    fps: int
    frame_zero: float
    scale: float


class _Line:
    """Whether the work has crossed its "nothing has been changed" line."""
    crossed = False


def _before_the_line(work):
    """Sync, Take and Keep: a value of the .blend the checks above didn't foresee, met before the line, refuses the work in words. After
    the line it is a bug (the checks must foresee everything read there), and it is raised as it is."""
    @functools.wraps(work)
    def guarded(*args):
        line = _Line()
        try:
            return work(*args, line)
        except (TypeError, AttributeError, KeyError, IndexError, OverflowError, struct.error) as error:
            if line.crossed:
                raise
            raise ValueError(f"The .blend keeps a value this can't use ({type(error).__name__}: {error}); import the level again; "
                             "nothing was changed") from error
    return guarded


@_before_the_line
def sync_level(scene, text, mark):
    """Sync the level kept in `text` from its level file. Returns the report's lines; ValueError (nothing changed) when it is refused."""
    from .avp_fields import classify, clear_display_cache, game_marker, read_edits
    from .geometry import SHAPE_TOKEN_PROPERTY, SOURCE_SHAPE_ATTRIBUTE, shape_token
    from .light_export import _initial_location, _world, plan_lights
    from .shape_rebuild import NotRebuilt, Rebuilds, as_imported
    from .vertex_export import _checked_source, _export

    saved, saved_tree, record = _checked_source(text)
    path, file_raw, raw, tree, unread, scan = _level_file(record)
    level = [obj for obj in bpy.data.objects if obj.get(SOURCE) == text.name]
    already_held = [obj for obj in level if held_words(obj)] + held_outside(scene, text)
    if raw == saved:
        return [f"{os.path.basename(path)}: already in step with the level kept in Blender; nothing changed"] + [
            f"{obj.name}: still held ({held_words(obj)})" for obj in already_held]

    # BLENDER'S EDITS: what Export would write now, from the saved copy (Export's own refusal refuses the Sync, in Export's words)
    try:
        with holds_ignored():
            plan = plan_lights(scene, text, saved, saved_tree, record)
            exported = _export(scene, text, plan)[0]
        exported = exported if exported[:8] == b"REBINFF2" else load_rif_auto(exported)
        exported_tree = read_tree(exported)
    except (ValueError, struct.error, IndexError, KeyError, TypeError, AttributeError, OverflowError) as error:
        raise ValueError(f"Sync needs to know what Export would write, and Export refuses now ({error}); nothing was changed") from error

    nodes = {node.offset: node for node in walk_tree(saved_tree)}
    in_file = _compare(saved, saved_tree, raw, tree)
    in_blender = _compare(saved, saved_tree, exported, exported_tree)
    scale = _checked_scale(record)
    placements = record.get("placements") if isinstance(record.get("placements"), dict) else {}
    poses = record.get("poses") if isinstance(record.get("poses"), dict) else {}

    def span(offset):
        return (offset, offset + nodes[offset].size)

    def links(obj):
        return [span(value) for value in (_int(obj.get(name)) for name in LINKS) if value in nodes]

    holds = {}     # object: _Hold

    def hold(obj, words, kinds, file_words, matrix=None):
        held = holds.setdefault(obj, _Hold())
        if words not in held.words:
            held.words.append(words)
        held.kinds |= set(kinds)
        if file_words not in held.file_words:
            held.file_words.append(file_words)
        if matrix is not None:
            held.matrix = matrix

    # THE TRACKS: keys and ticks, each from its own side
    tracks, track_nodes = [], set()
    for obj in level:
        words = obj.get(PROP)
        try:
            track_record = read_blend_json(words, MAX_RECORD_WORDS) if isinstance(words, str) else None
        except ValueError:
            track_record = None
        if not isinstance(track_record, dict) or _int(track_record.get("chunk")) not in nodes:
            continue
        node = nodes[track_record["chunk"]]
        if node.identifier != b"OBJTRAK2":
            continue
        track_nodes.add(node.offset)
        tracks.append(_Track(obj, track_record))
    for track in tracks:
        obj, node = track.obj, nodes[track.record["chunk"]]
        saved_body, saved_flags = _without_flags(saved, node)
        blender_keys = obj.get(PROP + "_fingerprint") != fingerprint(obj, ticks=_int(track.record.get("flags")) or 0)
        blender_ticks = saved_flags is not None and _ticks_of(obj) != saved_flags & _TICK_BITS
        object_offset = _int(obj.get(OBJECT_LINK))
        file_at = in_file.match.get(node.offset)
        if file_at is None or object_offset not in in_file.match:
            if blender_keys or blender_ticks:
                hold(obj, "its track was removed from the level file and changed in Blender", {"track_removed"},
                     "the level file's removal of its track")
            else:
                track.action = "removed"
            continue
        file_node = in_file.nodes[file_at]
        file_body, file_flags = _without_flags(raw, file_node)
        saved_rest = _saved_place(placements, object_offset, obj.name)
        if object_offset in nodes and saved_rest is not None:
            track.rest = _moved_rest(saved, raw, nodes[object_offset], in_file.nodes[in_file.match[object_offset]], scale,
                                     _matrix(saved_rest))
        file_keys = file_body != saved_body or file_flags is None or saved_flags is None or track.rest is not None
        file_ticks = not file_keys and file_flags != saved_flags
        file_ticks_differ = (file_flags is not None and saved_flags is not None
                             and (file_flags ^ saved_flags) & _TICK_BITS != 0 and _ticks_of(obj) != file_flags & _TICK_BITS)
        track.file_flags = file_flags or 0
        if not (file_keys or file_ticks or (file_flags != saved_flags)):
            continue
        reasons, kinds, file_words = [], set(), []
        if file_keys and blender_keys:
            reasons.append("its keys were changed both in the level file and in Blender")
            kinds.add("keys")
            file_words.append("the level file's keys of its track")
        if blender_ticks and file_ticks_differ:
            reasons.append("its ticks were changed both in the level file and in Blender")
            kinds.add("ticks")
            file_words.append("the level file's ticks of its track")
        if reasons:
            kinds |= {name for name, changed in (("mine_keys", blender_keys), ("mine_ticks", blender_ticks),
                                                 ("file_keys", file_keys), ("file_ticks", file_ticks_differ)) if changed}
            hold(obj, "; ".join(reasons), kinds, " and ".join(file_words),
                 _flat(track.rest) if track.rest is not None else None)
        elif file_keys:
            track.action = "merge_keys" if blender_ticks else "rekey"
        elif blender_keys:
            track.action = "merge_ticks"
        else:
            track.action = "rekey"

    # EVERY OTHER PART: a part changed on both sides holds every object it belongs to
    file_touch = _touches(in_file, track_nodes)
    blender_touch = _touches(in_blender, track_nodes)
    file_order = {kind: [node.offset for node in tree.children or () if node.identifier == identifier]
                  for kind, identifier in (("shape", b"REBSHAPE"), ("object", b"RBOBJECT"))}
    back = {mine: theirs for theirs, mine in ((saved_at, file_at) for saved_at, file_at in in_file.match.items())}
    for item in unread:
        kind, _, number = str(item.get("name", "")).partition(" ")
        number = number.split(" ", 1)[0]
        if kind in file_order and number.isdigit() and 0 < int(number) <= len(file_order[kind]):
            saved_at = back.get(file_order[kind][int(number) - 1])
            if saved_at is not None:
                file_touch.append(("unread", saved_at))
    for obj in level:
        spans = links(obj)
        if not spans or obj in holds:
            continue
        mine = [touch for touch in blender_touch if any(_hits(s, touch, nodes) for s in spans)]
        if not mine:
            continue
        theirs = [touch for touch in file_touch if any(_hits(s, touch, nodes) for s in spans)]
        if not theirs:
            continue
        mine_kinds = {"mine_shape"} if _kinds(mine, nodes) & {"shape", "other"} else set()
        if any(kind == "removed" for kind, offset in theirs if any(s[0] >= offset and s[1] <= offset + nodes[offset].size
                                                                   for s in spans)):
            hold(obj, f"it was removed from the level file and changed in Blender ({_part_words(mine, nodes)})", {"removed"} | mine_kinds,
                 "the level file's removal of it")
        elif any(kind == "unread" for kind, _ in theirs):
            hold(obj, f"its part of the level file can't be read now, and it was changed in Blender ({_part_words(mine, nodes)})",
                 {"unread"} | mine_kinds, "its part of the level file, which can't be read now")
        else:
            hold(obj, f"it was changed both in the level file ({_part_words(theirs, nodes)}) and in Blender "
                      f"({_part_words(mine, nodes)})", _kinds(theirs, nodes) | mine_kinds,
                 f"the level file's change to its {_part_words(theirs, nodes)}")

    # PANEL EDITS (the Edits Text): one on a part the file changed is held, with every object that part belongs to
    edits = read_edits(text)
    held_edits = _held_edits(record)
    file_touch_all = _touches(in_file, set()) + [touch for touch in file_touch if touch[0] == "unread"]
    kept_edits, edits_held_now = {}, {}
    for key, value in edits.items():
        offset, _, code = key.partition(":")
        offset = int(offset) if offset.isdecimal() else None
        if offset not in nodes:
            raise ValueError(f"The panel edit {key} names no part of the level; nothing was changed")
        if any(_hits(span(offset), touch, nodes) for touch in file_touch_all):
            edits_held_now[key] = value
            for obj in level:
                if any(s[0] < span(offset)[1] and span(offset)[0] < s[1] for s in links(obj)):
                    hold(obj, f"its {code.replace('_', ' ')} was set in Blender and its part was changed in the level file", {"edit"},
                         f"the level file's change to the part its {code.replace('_', ' ')} is set on")
        else:
            kept_edits[key] = value

    # a part changed on both sides that no held object or held edit stands for can't be kept apart: the Sync is refused
    held_spans = [s for obj in holds for s in links(obj)] + [span(int(key.partition(":")[0])) for key in edits_held_now]
    root = saved_tree.offset

    def same_both_sides(offset):
        """Both sides made the very same change to one part: nothing to choose."""
        if offset not in in_blender.match or offset not in in_file.match:
            return False
        mine_at, theirs_at = in_blender.match[offset], in_file.match[offset]
        return (exported[mine_at:mine_at + in_blender.nodes[mine_at].size]
                == raw[theirs_at:theirs_at + in_file.nodes[theirs_at].size])

    for mine in blender_touch:
        if mine == ("structure", root):
            continue   # a part added to or removed from the level itself reaches nothing else: each side's own parts say what
        for theirs in file_touch:
            if theirs == ("structure", root):
                continue
            collide = _hits(span(mine[1]), theirs, nodes) or _hits(span(theirs[1]), mine, nodes)
            if collide and mine == theirs and mine[0] == "leaf" and same_both_sides(mine[1]):
                collide = False
            if collide and not any(_hits(s, mine, nodes) for s in held_spans):
                part = nodes[mine[1]]
                raise ValueError(f"{part.identifier.decode('ascii', 'replace')} at byte {part.offset} of the level kept in Blender was "
                                 "changed both in the level file and in Blender, and no object of the level stands for it, so Sync "
                                 "can't keep both apart; nothing was changed")

    # A SHAPE THE FILE CHANGED, untouched in Blender: Blender still shows the old one (its mesh edits wait for a re-import)
    stale = {}
    for node in saved_tree.children or ():
        if node.identifier != b"REBSHAPE" or node.offset not in in_file.match:
            continue
        if not any(_hits(span(node.offset), touch, nodes) for touch in file_touch_all if touch[0] != "structure" or touch[1] != 0):
            continue
        for obj in level:
            if obj in holds:
                continue
            if obj.get(SHAPE_LINK) == node.offset or (_int(obj.get(PROP_TARGET)) in nodes
                                                      and _hits(span(node.offset), ("leaf", obj[PROP_TARGET]), nodes)):
                stale[obj] = "its shape was changed in the level file after Blender showed it"

    # REMOVED FROM THE FILE: the object leaves the level (Blender keeps it, in a collection of its own)
    removed = []
    for obj in level:
        primary = next((value for value in (_int(obj.get(name)) for name in (OBJECT_LINK, DATA_LINK, PROP_TARGET)) if value in nodes),
                       None)
        if primary is not None and primary not in in_file.match:
            removed.append(obj)

    # PLACES THE FILE CHANGED: a lamp, a marker or an object untouched in Blender is shown where the file has it
    moves = {}            # object: its new matrix_world (or, for a marker, its new matrix_basis)
    light_matrices = {}   # object: its new light baseline
    new_placements = {}   # saved offset: new matrix (flattened)
    for obj in level:
        if obj in holds or obj in removed:
            continue
        data_at = _int(obj.get(DATA_LINK))
        node = nodes.get(data_at)
        if obj.type != 'MESH' and node is not None and data_at in in_file.match:
            file_node = in_file.nodes[in_file.match[data_at]]
            if saved[node.offset:node.offset + node.size] == raw[file_node.offset:file_node.offset + file_node.size]:
                continue
            try:
                if node.identifier == b"STDLIGHT":
                    # Export writes a lamp at the file's place plus how far Blender moved it from where it was shown; a lamp
                    # not moved in Blender is shown at the file's new place, or the next Export would write the old place back
                    before = struct.unpack_from("<3i", saved, node.offset + 16)
                    after = struct.unpack_from("<3i", raw, file_node.offset + 16)
                    if before == after or obj.matrix_world.translation != _initial_location(obj, saved, node, record):
                        continue
                    delta = _world(after, scale) - _world(before, scale)
                    matrix = obj.matrix_world.copy()
                    matrix.translation = matrix.translation + delta
                    moves[obj] = matrix
                    if obj.get("avp_blender_plugin_light_matrix") is not None:
                        baseline = _matrix(list(obj["avp_blender_plugin_light_matrix"]))
                        baseline.translation = baseline.translation + delta
                        light_matrices[obj] = baseline
                elif node.identifier == b"AVPGENER":
                    before = struct.unpack_from("<3i", saved, node.offset + 12)
                    after = struct.unpack_from("<3i", raw, file_node.offset + 12)
                    if before != after and tuple(obj.location) == tuple(_world(before, scale)):
                        matrix = obj.matrix_basis.copy()
                        matrix.translation = _world(after, scale)
                        moves[obj] = ("basis", matrix)
                elif node.identifier in (b"VIOBJECT", b"SOUNDOB2", b"AVPCABLE", b"PARGENER", b"AVPSTART", b"PLACHIER"):
                    _, location, half = game_marker(saved, node, scale)
                    if obj.parent is None and obj.matrix_basis == Matrix.LocRotScale(Vector(location), None, Vector(half)):
                        _, location, half = game_marker(raw, file_node, scale)
                        moves[obj] = ("basis", Matrix.LocRotScale(Vector(location), None, Vector(half)))
            except (ValueError, struct.error, IndexError, KeyError, TypeError):
                continue   # the file's marker can't be read: Blender keeps showing the old place, and Export never writes markers
            continue
        object_at = _int(obj.get(OBJECT_LINK))
        saved_place = placements.get(str(object_at)) if object_at is not None else None
        if (obj.type != 'MESH' or obj.get(PROP_TARGET) is not None or not isinstance(saved_place, dict)
                or object_at not in in_file.match or nodes.get(object_at) is None):
            continue
        rest = _matrix(_saved_place(placements, object_at, obj.name))
        moved = _moved_rest(saved, raw, nodes[object_at], in_file.nodes[in_file.match[object_at]], scale, rest)
        if moved is None:
            continue
        new_placements[object_at] = _flat(moved)
        if obj.get(PROP):
            continue   # a track object: keyed again from the file at its new place (below)
        if _flat(obj.matrix_world) != saved_place["matrix"]:
            hold(obj, "it was moved both in the level file and in Blender", {"place"}, "the level file's new place of it",
                 _flat(moved))
            del new_placements[object_at]
            continue
        moves[obj] = moved
        for pose in level:
            if pose.get(PROP_OWNER) == object_at and pose.get(PROP_TARGET) is not None:
                moves[pose] = moved

    # A HELD LAMP the file moved: where Blender would show it at the file's place (Take shows it there; Keep makes it the baseline,
    # so the next Export writes the lamp where Blender has it)
    for obj, held in holds.items():
        data_at = _int(obj.get(DATA_LINK))
        node = nodes.get(data_at)
        if obj.type == 'MESH' or node is None or node.identifier != b"STDLIGHT" or data_at not in in_file.match:
            continue
        file_node = in_file.nodes[in_file.match[data_at]]
        before = struct.unpack_from("<3i", saved, node.offset + 16)
        after = struct.unpack_from("<3i", raw, file_node.offset + 16)
        if before == after:
            continue
        try:
            start = _initial_location(obj, saved, node, record)
        except ValueError:
            continue
        baseline = obj.get("avp_blender_plugin_light_matrix")
        matrix = _matrix(list(baseline)) if baseline is not None else obj.matrix_world.copy()
        matrix.translation = start + _world(after, scale) - _world(before, scale)
        held.kinds.add("light")
        if obj.matrix_world.translation != start:
            held.kinds.add("mine_light")   # Blender moved this one; a lamp's other object, unmoved, stays unmoved when it is kept
        held.matrix = _flat(matrix)

    # THE NEW RECORD, worked out whole before anything changes
    def moved_to(offset):
        return in_file.match.get(offset) if offset in nodes else None

    record_placements = {}
    for key, value in placements.items():
        at = moved_to(int(key)) if key.isdecimal() else None
        if at is not None:
            if int(key) in new_placements and isinstance(value, dict):
                value = dict(value, matrix=new_placements[int(key)])
            record_placements[str(at)] = value
    record_poses = {}
    for key, value in poses.items():
        at = moved_to(int(key)) if key.isdecimal() else None
        if at is not None:
            record_poses[str(at)] = value
    new_edits = {}
    for key, value in kept_edits.items():
        offset, _, code = key.partition(":")
        new_edits[f"{in_file.match[int(offset)]}:{code}"] = value
    # a held panel edit follows its part like every other link; one whose part is gone is kept under "removed", so it is never lost
    new_held = {}
    removed_edits = {}   # held object taken out of the level: the "removed <key>" edits that are its own, so Take can drop them
    for key, value in list(held_edits.items()) + list(edits_held_now.items()):
        offset, _, code = key.partition(":")
        at = moved_to(int(offset)) if offset.isdecimal() else None
        new_key = f"{at}:{code}" if at is not None else key if key.startswith("removed ") else f"removed {key}"
        new_held[new_key] = value
        if at is None and not key.startswith("removed ") and offset.isdecimal():
            for obj in removed:
                if obj in holds and any(start <= int(offset) < end for start, end in links(obj)):
                    removed_edits.setdefault(obj, []).append(new_key)
    held_edits = new_held
    encoded = base64.b64encode(raw).decode("ascii")
    new_record = dict(record, raw=[encoded[i:i + 256] for i in range(0, len(encoded), 256)],
                      sha256=hashlib.sha256(raw).hexdigest(), placements=record_placements, poses=record_poses)
    if held_edits:
        new_record[HELD_EDITS] = held_edits
    else:
        new_record.pop(HELD_EDITS, None)
    if file_raw != raw:
        compressed = base64.b64encode(file_raw).decode("ascii")
        new_record["compressed_file"] = [compressed[i:i + 256] for i in range(0, len(compressed), 256)]
    else:
        new_record.pop("compressed_file", None)
    edits_content = json.dumps(new_edits, indent=0)
    if len(edits_content) > MAX_EDITS_BYTES:
        raise ValueError("The panel edits would grow past their size limit; nothing was changed")
    import_id = record.get("import_id")
    tokens = {}
    if isinstance(import_id, str):
        for node in saved_tree.children or ():
            if node.identifier == b"REBSHAPE" and moved_to(node.offset) not in (None, node.offset):
                tokens[shape_token(import_id, node.offset)] = shape_token(import_id, moved_to(node.offset))

    # the tracks keyed again from the file below: what that reads from the .blend, checked now
    file_nodes = {node.offset: node for node in walk_tree(tree)}
    keyings = {}
    for track in tracks:
        if track.action in ("rekey", "merge_keys") and track.obj not in holds and track.obj not in removed:
            object_at = _int(track.obj.get(OBJECT_LINK))
            if object_at in nodes and moved_to(object_at) is not None:
                object_at = moved_to(object_at)   # where the links below move it
            keyings[id(track)] = _keying(track.obj, record, record_placements, object_at, scene.frame_start)   # a _Track can't be hashed

    # A SHAPE ONLY THE FILE CHANGED is built again, as the import builds it (shape_rebuild.py), into the new record's placements. It is
    # the last step before the line: a refusal from here on removes every mesh built so far (discard), so nothing is left changed.
    file_objects = {offset: number for number, offset in enumerate(file_order["object"])}
    rebuilds, rebuilt = Rebuilds(), []

    def rebuild(obj):
        """Build the object's shape again from the level file. None when it is built; otherwise the words why it can't be."""
        object_at, shape_at = _int(obj.get(OBJECT_LINK)), _int(obj.get(SHAPE_LINK))
        saved_place = placements.get(str(object_at)) if object_at is not None else None
        if obj.type != 'MESH' or obj.get(PROP_TARGET) is not None or obj.get(PROP_OWNER) is not None:
            return "it is one of a door's poses"
        if obj.get(PROP):
            return "it plays a track"
        if object_at not in in_file.match or shape_at not in in_file.match or not isinstance(saved_place, dict):
            return "its object or its shape can't be followed into the level file"
        if any(node.identifier == b"SHPMORPH" for top in (nodes[shape_at], in_file.nodes[in_file.match[shape_at]])
               for node in walk_tree(top)):
            return "it is a door with poses"
        if not as_imported(obj, saved_place):
            return "its mesh was changed in Blender too (an edit Export doesn't write), and that edit is kept"
        number = file_objects.get(in_file.match[object_at])
        head = scan.all_obj_headers[number] if number is not None and number < len(scan.all_obj_headers) else None
        file_shape = in_file.nodes[in_file.match[shape_at]]
        heads = [child for child in file_shape.children or () if child.identifier == b"SHPHEAD1" and child.size >= 36]
        found = [index for index, header in enumerate(scan.shape_headers)
                 if header is not None and head is not None and header.file_id_num == head.shape_id]
        if (head is None or len(heads) != 1 or len(found) != 1
                or struct.unpack_from("<i", raw, heads[0].offset + 32)[0] != head.shape_id):
            return "its object or its shape in the level file can't be read now, or its object names another shape"
        shape = scan.shapes[found[0]]
        if shape.ext_fl is not None:
            return "it is a linked game shape (a pickup, a weapon: its look comes from its own shape file)"
        modifiers = saved_place.get("modifiers")
        if not isinstance(modifiers, list):
            return "the level's record keeps its modifiers in a form this can't use"
        rest = new_placements.get(object_at) or _saved_place(placements, object_at, obj.name)
        try:
            placement = rebuilds.build(obj, record, scan, head, shape, number, scale,
                                       shape_token(record.get("import_id"), in_file.match[shape_at]), _matrix(rest), modifiers)
        except NotRebuilt as why:
            return str(why)
        record_placements[str(in_file.match[object_at])] = placement
        return None

    try:
        for obj in list(stale):
            if obj in holds or obj in removed:
                continue
            why = rebuild(obj)
            if why is None:
                rebuilt.append(obj)
                del stale[obj]
            else:
                stale[obj] = f"{stale[obj]}, and Sync can't build it again here: {why}"
        content = json.dumps(new_record, indent=0)
        if len(content) > MAX_TEXT_BYTES:
            raise ValueError("The level kept in Blender would grow past its size limit; nothing was changed")
    except BaseException:
        rebuilds.discard()
        raise

    # ---- nothing has been changed before this line; from here on, every change is made ----
    mark.crossed = True

    words = []
    for obj in level:
        for name in LINKS:
            value = _int(obj.get(name))
            if value in nodes and moved_to(value) is not None:
                obj[name] = moved_to(value)
        if SHAPE_LINK in obj and _int(obj.get(SHAPE_LINK)) in nodes and moved_to(obj[SHAPE_LINK]) is None:
            del obj[SHAPE_LINK]
            stale.setdefault(obj, "its shape was removed from the level file or numbered again")
        if obj.get(PROP):
            try:
                track_record = read_blend_json(obj[PROP], MAX_RECORD_WORDS)
                if isinstance(track_record, dict):
                    obj[PROP] = json.dumps(_moved_record(track_record, nodes, moved_to))
            except ValueError:
                pass   # no record (the tracks loop above read it the same way): nothing here is a track
        if obj.type == 'MESH' and tokens:
            if _int(obj.get(SHAPE_TOKEN_PROPERTY)) in tokens:
                obj[SHAPE_TOKEN_PROPERTY] = tokens[obj[SHAPE_TOKEN_PROPERTY]]
            attribute = obj.data.attributes.get(SOURCE_SHAPE_ATTRIBUTE)
            if attribute is not None and attribute.domain == 'FACE' and attribute.data_type == 'INT':
                values = [0] * len(attribute.data)
                attribute.data.foreach_get("value", values)
                if any(value in tokens for value in values):
                    attribute.data.foreach_set("value", [tokens.get(value, value) for value in values])
    text.clear()
    text.write(content)
    _write_edits(text, new_edits)
    clear_display_cache()

    # each rebuilt object takes its new mesh now, after the links above moved its tokens (the new mesh already has its new one)
    rebuilds.put_in_place()
    for obj in rebuilt:
        if STALE in obj:
            del obj[STALE]   # an older Sync's words: Blender now shows the file's shape
    for obj, held in holds.items():
        _set_hold(obj, held)
    for obj, words_stale in stale.items():
        if obj not in holds:
            obj[STALE] = words_stale

    if removed:
        collections = [c for c in bpy.data.collections if c.get(SOURCE) == text.name]
        name = f"{collections[0].name if collections else text.name} removed from the file"
        aside = bpy.data.collections.get(name) or bpy.data.collections.new(name)
        if aside.name not in scene.collection.children:
            scene.collection.children.link(aside)
        for obj in removed:
            for owner in list(obj.users_collection):
                owner.objects.unlink(obj)
            aside.objects.link(obj)
            for name_ in LINKS + (SOURCE, PROP, PROP + "_fingerprint", STALE):
                if name_ in obj:
                    del obj[name_]
            if obj in holds:
                obj[HELD_LEVEL] = text.name
                if obj in removed_edits:
                    obj[HELD_REMOVED_EDITS] = json.dumps(sorted(set(removed_edits[obj])))

    bpy.context.view_layer.update()

    def depth(obj):
        count = 0
        while obj.parent is not None:
            obj, count = obj.parent, count + 1
        return count

    # parents first: a child set after its parent lands where it is set, never moved a second time by its parent
    for obj in sorted(moves, key=depth):
        matrix = moves[obj]
        if isinstance(matrix, tuple):
            obj.matrix_basis = matrix[1]
        else:
            obj.matrix_world = matrix
        bpy.context.view_layer.update()
    for obj, matrix in light_matrices.items():
        obj["avp_blender_plugin_light_matrix"] = _flat(matrix)
    bpy.context.view_layer.update()
    for obj in level:
        # a lamp riding on an object the file moved keeps its own light baseline where it now is
        if (obj.type == 'LIGHT' and obj.parent in moves and obj not in holds and obj not in light_matrices
                and obj.get("avp_blender_plugin_light_matrix") is not None):
            obj["avp_blender_plugin_light_matrix"] = _flat(obj.matrix_world)

    # the tracks: keyed again from the file, or merged, the rest of the level's tracks charged to the level's budget first
    from .track_import import _play
    keyed = [track for track in tracks if track.action in ("rekey", "merge_keys") and track.obj not in holds]
    budget = tm.TrackBudget()
    for track in tracks:
        if track in keyed or track.action == "removed":
            continue
        chunk = _int(_moved_record(track.record, nodes, moved_to).get("chunk")) if track.obj.get(PROP) else None
        if chunk in file_nodes:
            try:
                budget.take(game_track(raw, file_nodes[chunk]).total_time())
            except (ValueError, struct.error, IndexError):
                pass
    track_words, rekeyed = [], 0
    for track in tracks:
        obj = track.obj
        if obj in holds or obj in removed:
            continue
        if track.action == "removed":
            del obj[PROP]
            if PROP + "_fingerprint" in obj:
                del obj[PROP + "_fingerprint"]
            if obj.animation_data is not None:
                obj.animation_data.action = None
            words.append(f"{obj.name}: its track was removed in the level file, so its keys were taken away")
        elif track.action == "merge_ticks":
            for name, flag, _ in TICKS:
                obj[name] = bool(track.file_flags & flag)
            track.record = _moved_record(track.record, nodes, moved_to)   # as the links loop above wrote it: read before the line
            track.record["flags"] = track.file_flags | tm.FLAG_QUAT_SORTED
            obj[PROP] = json.dumps(track.record)
            words.append(f"{obj.name}: its ticks were taken from the file, its keys kept from Blender")
        elif track.action in ("rekey", "merge_keys"):
            mine = {name: bool(obj.get(name, False)) for name, _, _ in TICKS}
            keying = keyings[id(track)]
            owner = track_owner(raw, file_nodes, obj) if keying.object_at is not None else None
            if owner is None or keying.rest is None:
                track_words.append(f"{obj.name}: its track in the level file is not played here, so Blender still shows the old one")
                continue
            if _play(obj, raw, owner, _matrix(keying.rest), scale, keying.fps, keying.frame_zero, track_words, budget) is None:
                continue
            rekeyed += 1
            if track.action == "merge_keys":
                for name, value in mine.items():
                    obj[name] = value
                words.append(f"{obj.name}: its keys were taken from the file, its ticks kept from Blender")
    words += track_words

    # THE REPORT: what was synced, then each held thing and why
    changed = {}
    for node in saved_tree.children or ():
        at = in_file.match.get(node.offset)
        if at is not None and saved[node.offset:node.offset + node.size] != raw[at:at + in_file.nodes[at].size]:
            kind = {b"RBOBJECT": "object", b"REBSHAPE": "shape"}.get(node.identifier, "other part")
            changed[kind] = changed.get(kind, 0) + 1
    added = [child for parent, child in in_file.added if parent == saved_tree.offset]
    summary = ", ".join(f"{count} {kind}{'s' if count != 1 else ''}" for kind, count in changed.items()) or "no part"
    lines = [f"Synced from {path}: {summary} changed in the file; {rekeyed} track(s) keyed again from it; "
             f"{len(added)} part(s) added, {len(removed)} object(s) removed"]
    lines += words
    for obj in moves:
        if obj.get(PROP_TARGET) is None:
            lines.append(f"{obj.name}: shown at the level file's new place")
    for obj in rebuilt:
        lines.append(f"{obj.name}: its shape was taken from the level file and built again, as the import builds it")
    for obj, words_stale in stale.items():
        if obj not in holds:
            lines.append(f"{obj.name}: {words_stale}; import the level again to edit its mesh")
    if added:
        names = []
        for child in added[:10]:
            identity = _identity(raw, child)
            names.append(f"object {identity[1]}" if identity[0] == b"RBOBJECT" else f"shape {identity[1]}" if identity[0] == b"REBSHAPE"
                         else identity[0].decode("ascii", "replace"))
        lines.append(f"Added in the level file, not shown in Blender until the level is imported again: {', '.join(names)}"
                     + (f" and {len(added) - 10} more" if len(added) > 10 else ""))
    for obj in removed:
        lines.append(f"{obj.name}: removed from the level file, so it was taken out of the level (it is in \"{aside.name}\")")
    if removed or any(_identity(raw, child)[0] == b"RBOBJECT" for child in added):
        lines.append("An object renamed in the level file reads as removed and added")
    for key in edits_held_now:
        lines.append(f"Panel edit {key}: held, its part was changed in the level file; it is kept and not exported until settled")
    for obj, held in holds.items():
        lines.append(f"{obj.name}: held: {held.text}. The file's version and Blender's edit are both kept; Export leaves it as the "
                     "level file has it until it is settled with Take the file's version or Keep Blender's edit")
    for obj in already_held:
        if obj not in holds:
            lines.append(f"{obj.name}: still held ({held_words(obj)})")
    for line in lines:
        log.info("Sync from level file: %s", line)
    return lines


def _write_edits(text, edits):
    """The level's panel edits, written as avp_fields.set_field writes them (a new Text, then the old one removed)."""
    old_name = text.get(EDITS_TEXT)
    old_text = bpy.data.texts.get(old_name) if old_name else None
    if not edits:
        if old_name is not None:
            del text[EDITS_TEXT]
        if old_text is not None and old_text.get(SOURCE) == text.name:
            bpy.data.texts.remove(old_text)
        return
    edit_text = bpy.data.texts.new(text.name + "_Edits")
    try:
        edit_text.use_fake_user = True
        edit_text[SOURCE] = text.name
        edit_text.write(json.dumps(edits, indent=0))
    except RuntimeError:
        bpy.data.texts.remove(edit_text)
        raise
    text[EDITS_TEXT] = edit_text.name
    if old_text is not None and old_text.get(SOURCE) == text.name:
        bpy.data.texts.remove(old_text)


# --- settling a held object --------------------------------------------------------------------------------------------------------
# A held object waits for one of two buttons. Neither guesses: each does what its name says, to the held object and to every held object
# that shares a part of the level with it (a door and its poses, a lamp and its fixture), and the report names each one.
# TAKE THE FILE'S VERSION: Blender's edit of it is dropped, and Blender shows the level file's version where it can (a track keyed again,
#   a place, a lamp). A mesh can't be shown again without an import, so its edits stop being exported, said by name.
# KEEP BLENDER'S EDIT: the next Export writes Blender's edit over the level file's change, and says so by name.
# An object REMOVED FROM THE LEVEL FILE has nowhere for Keep to write; Take (asked first) takes it out of the level, never deleting it.

def _settle_group(scene, obj):
    """The held object and every held object sharing a part of the level with it."""
    # DEBT (the review's NIT 5): each redraw of the held list walks every object here once per held object, O(held x objects); one walk
    # grouped by LINKS value would do. Small on Genshd1 (672 objects); slow only with thousands of objects and many holds
    if not held_words(obj):
        raise ValueError(f"{obj.name} is not held by Sync from level file; there is nothing to settle")
    links = {_int(obj.get(name)) for name in LINKS} - {None}
    text_name = obj.get(SOURCE) or obj.get(HELD_LEVEL)
    group = [obj]
    for other in scene.objects:
        if other is not obj and held_words(other) and (other.get(SOURCE) or other.get(HELD_LEVEL)) == text_name:
            if links & ({_int(other.get(name)) for name in LINKS} - {None}):
                group.append(other)
    text = bpy.data.texts.get(text_name) if isinstance(text_name, str) else None
    if text is None:
        raise ValueError(f"{obj.name}: its level is not kept in this .blend any more; nothing was changed")
    return group, text


def _removed(obj):
    """True for a held object whose part was removed from the level file (Sync took it out of the level)."""
    return isinstance(obj.get(HELD_LEVEL), str)


def _removed_edits(obj):
    """The "removed <key>" held panel edits Sync noted as this object's own when it took it out of the level; checked, since the
    .blend may have been crafted: refused, before anything changes, when it is not a short JSON list of keys."""
    value = obj.get(HELD_REMOVED_EDITS)
    if value is None:
        return []
    try:
        keys = read_blend_json(value, MAX_EDITS_BYTES)
        if not isinstance(keys, list) or not all(isinstance(key, str) and key.startswith("removed ") for key in keys):
            raise ValueError
    except ValueError:
        raise ValueError(f"{obj.name}: its note of its held panel edits can't be read; it stays held, nothing was changed") from None
    return keys


def _refusals(group):
    """Why each button can't settle this group: (Take's words, Keep's words), None for a button that can. One rule for the buttons,
    the panel that draws them, and the question asked before them."""
    take = keep = None
    for other in group:
        kinds = _read_kinds(other)
        if take is None and not _removed(other) and other.type != 'MESH' and kinds & {"shape", "other"}:
            take = (f"{other.name}: the level file's version of it can't be shown in Blender without importing the level again; "
                    "import the level again, or Keep Blender's edit")
        if keep is None and (kinds & {"removed", "unread", "track_removed"} or _removed(other)):
            keep = (f"{other.name}: its part of the level file is gone or can't be read, so there is nowhere to write Blender's "
                    "edit of it; Take the file's version, or import the level again")
    return take, keep


def settle_refusals(scene, obj):
    """(why Take can't settle the held object, why Keep can't), None for a button that can. Nothing is changed."""
    return _refusals(_settle_group(scene, obj)[0])


def held_objects(scene):
    """Every held object of the scene, by name: the held list. One taken out of the level (removed from the file) is in it too."""
    return sorted((obj for obj in scene.objects if held_words(obj)), key=lambda obj: obj.name)


def take_question(scene, obj):
    """The words Take asks before it settles a group with an object removed from the level file; None when it needs no question."""
    group, _ = _settle_group(scene, obj)
    gone = [other for other in group if _removed(other)]
    if not gone:
        return None
    names = ", ".join(other.name for other in gone)
    places = ", ".join(dict.fromkeys(f"\"{c.name}\"" for other in gone for c in other.users_collection)) or "no collection"
    return (f"Take the level file's version of {names}? The level file removed it, so it leaves the level: Export stops naming "
            f"it, and Blender's edit of it is not exported. The object itself stays in Blender (in {places}); delete it there if it "
            "is not needed.")


def _record_content(record):
    """The level's record as its Text keeps it; refused, before anything changes, when it would grow past its size limit."""
    content = json.dumps(record, indent=0)
    if len(content) > MAX_TEXT_BYTES:
        raise ValueError("The level kept in Blender would grow past its size limit; nothing was changed")
    return content


def _write_record(text, content):
    from .avp_fields import clear_display_cache
    text.clear()
    text.write(content)
    clear_display_cache()


def _spans_of(group, nodes):
    return [(value, value + nodes[value].size) for obj in group for value in (_int(obj.get(name)) for name in LINKS) if value in nodes]


def _edits_of(held_edits, spans):
    """The held panel edits on the group's parts."""
    mine = {}
    for key, value in held_edits.items():
        offset, _, _ = key.partition(":")
        if offset.isdecimal() and any(start <= int(offset) < end for start, end in spans):
            mine[key] = value
    return mine


def _track_budget(scene, raw, nodes, skip):
    """The level's track budget, already charged for every played track but `skip`'s."""
    budget = tm.TrackBudget()
    for other in scene.objects:
        if other is skip or not other.get(PROP):
            continue
        try:
            chunk = _int(read_blend_json(other[PROP], MAX_RECORD_WORDS).get("chunk"))
        except (ValueError, AttributeError):
            continue
        if chunk in nodes and nodes[chunk].identifier == b"OBJTRAK2":
            try:
                budget.take(game_track(raw, nodes[chunk]).total_time())
            except (ValueError, struct.error, IndexError):
                pass
    return budget


def _file_ticks(obj, raw, nodes):
    """The level file's ticks of the object's track (the saved copy is the file's version since the Sync), or None."""
    try:
        chunk = _int(read_blend_json(obj.get(PROP) or "{}", MAX_RECORD_WORDS).get("chunk"))
    except (ValueError, AttributeError):
        return None
    if chunk not in nodes or nodes[chunk].identifier != b"OBJTRAK2":
        return None
    return _without_flags(raw, nodes[chunk])[1]


def _set_ticks(obj, flags):
    for name, flag, _ in TICKS:
        obj[name] = bool(flags & flag)
    track_record = read_blend_json(obj[PROP], MAX_RECORD_WORDS)   # read the same way, and checked, before the line (_track_record)
    track_record["flags"] = flags | tm.FLAG_QUAT_SORTED
    obj[PROP] = json.dumps(track_record)


def _key_from_file(scene, obj, raw, nodes, keying, words):
    """Keys the object's track again from the level file's version; False (in words) when it can't be played here."""
    from .track_import import _play
    owner = track_owner(raw, nodes, obj) if keying.object_at is not None else None
    if owner is None or keying.rest is None:
        words.append(f"{obj.name}: its track in the level file is not played here, so Blender still shows its own keys")
        return False
    return _play(obj, raw, owner, _matrix(keying.rest), keying.scale, keying.fps, keying.frame_zero, words,
                 _track_budget(scene, raw, nodes, obj)) is not None


def _settle_keying(scene, obj, record, placements):
    """Take and Keep: what keying the object's track again reads, checked before the line. Its Blender place at the file's place is
    the one Sync held for it, or else the one the record keeps."""
    keying = _keying(obj, record, placements, _int(obj.get(OBJECT_LINK)), scene.frame_start)
    held = _read_matrix(obj)
    if held is not None:
        keying.rest = held
    return keying


@_before_the_line
def take_file_version(scene, obj, mark):
    """TAKE THE FILE'S VERSION of a held object. Returns the report's lines; ValueError (nothing changed) when it is refused."""
    from .avp_fields import game_marker
    from .light_export import _position_record, _world
    from .vertex_export import _checked_source

    group, text = _settle_group(scene, obj)
    refused, _ = _refusals(group)
    if refused:
        raise ValueError(refused + "; it stays held, nothing was changed")
    raw, tree, record = _checked_source(text)
    nodes = {node.offset: node for node in walk_tree(tree)}
    kinds = {other: _read_kinds(other) for other in group}
    gone = {other for other in group if _removed(other)}
    held_edits = _held_edits(record)
    dropped = _edits_of(held_edits, _spans_of(group, nodes))
    for other in gone:
        dropped.update({key: held_edits[key] for key in _removed_edits(other) if key in held_edits})
    placements = dict(record.get("placements")) if isinstance(record.get("placements"), dict) else {}
    scale = _checked_scale(record)

    # what the work after the line reads from the .blend, checked now; and the new record, worked out whole
    matrices, keyings, lamp_places = {}, {}, {}
    for other in group:
        if other not in gone:
            matrices[other] = _read_matrix(other)
    for other, matrix in matrices.items():
        object_at = _int(other.get(OBJECT_LINK))
        if matrix is not None and other.type == 'MESH' and isinstance(placements.get(str(object_at)), dict):
            # the saved copy has the file's place now: its Blender place is the file's, for a track's keys too
            placements[str(object_at)] = dict(placements[str(object_at)], matrix=matrix)
    for other in matrices:
        kind = kinds[other]
        if "track_removed" not in kind and kind & {"keys", "ticks"} and other.get(PROP):
            keyings[other] = _settle_keying(scene, other, record, placements)
        if "light" in kind and other.type != 'MESH' and matrices[other] is None \
                and other.get("avp_blender_plugin_light_matrix") is None:
            node = nodes.get(_int(other.get(DATA_LINK)))
            if node is not None:
                try:
                    lamp_places[other] = _world(struct.unpack_from("<3i", raw, _position_record(raw, node)), scale)
                except (ValueError, struct.error, IndexError, KeyError) as error:
                    raise ValueError(f"{other.name}: the level's version of its lamp can't be read ({error}); "
                                     "it stays held, nothing was changed") from error
    for key in dropped:
        del held_edits[key]
    new_record = dict(record, placements=placements)
    if held_edits:
        new_record[HELD_EDITS] = held_edits
    else:
        new_record.pop(HELD_EDITS, None)
    content = _record_content(new_record)

    # ---- nothing has been changed before this line ----
    mark.crossed = True
    lines, words = [], []
    for other in group:
        kind = kinds[other]
        if other in gone:
            # the level file removed it: the file's version is "not in the level". Sync already took it out of the level; Take ends its
            # hold, so Export stops naming it. The object itself is kept, never deleted. Its own held panel edits (the "removed" keys
            # Sync noted on it) were dropped from the record above.
            places = ", ".join(f"\"{c.name}\"" for c in other.users_collection) or "no collection"
            words.append(f"{other.name}: removed from the level file, so it is no longer part of the level and Blender's edit of it "
                         f"is not exported; the object stays in Blender (in {places}); delete it there if it is not needed")
            continue
        matrix = matrices[other]
        if "track_removed" in kind and other.get(PROP):
            del other[PROP]
            if PROP + "_fingerprint" in other:
                del other[PROP + "_fingerprint"]
            if other.animation_data is not None:
                other.animation_data.action = None
        elif other in keyings:
            flags = _file_ticks(other, raw, nodes)
            if "keys" in kind or ("file_keys" in kind and "mine_keys" not in kind):
                mine = {name: bool(other.get(name, False)) for name, _, _ in TICKS}
                if _key_from_file(scene, other, raw, nodes, keyings[other], words) and "ticks" not in kind \
                        and "mine_ticks" in kind:
                    for name, value in mine.items():
                        other[name] = value   # only Blender changed the ticks: they stay Blender's
            elif flags is not None:
                # only Blender changed the keys, or no one: the keys stay Blender's. When Blender's keys are the ones the track was
                # keyed with, the track is now the file's as it is, so Export writes it back untouched
                keyed_with = _int(read_blend_json(other[PROP], MAX_RECORD_WORDS).get("flags")) or 0   # checked: _settle_keying
                untouched = other.get(PROP + "_fingerprint") == fingerprint(other, ticks=keyed_with)
                _set_ticks(other, flags)
                if untouched:
                    other[PROP + "_fingerprint"] = fingerprint(other)
        if matrix is not None and other.type == 'MESH':
            object_at = _int(other.get(OBJECT_LINK))
            if not other.get(PROP):
                other.matrix_world = _matrix(matrix)
            for pose in scene.objects:
                if pose.get(PROP_OWNER) == object_at and pose.get(PROP_TARGET) is not None and pose.get(SOURCE) == text.name:
                    pose.matrix_world = _matrix(matrix)
        if "light" in kind and other.type != 'MESH':
            if matrix is not None:
                place = other.matrix_world.copy()
                place.translation = _matrix(matrix).translation
                other.matrix_world = place
                if other.get("avp_blender_plugin_light_matrix") is not None:
                    other["avp_blender_plugin_light_matrix"] = matrix
            elif other in lamp_places:
                place = other.matrix_world.copy()
                place.translation = lamp_places[other]
                other.matrix_world = place
        if "marker" in kind and other.type != 'MESH' and other.parent is None:
            node = nodes.get(_int(other.get(DATA_LINK)))
            if node is not None:
                try:
                    _, location, half = game_marker(raw, node, scale)
                    other.matrix_basis = Matrix.LocRotScale(Vector(location), None, Vector(half))
                except (ValueError, struct.error, IndexError, KeyError, TypeError):
                    words.append(f"{other.name}: the level file's marker can't be read, so Blender still shows the old place")
        if "unread" in kind or (other.type == 'MESH' and kind & {"shape", "other", "mine_shape"}):
            if other.get(SOURCE) == text.name:
                other[STALE] = "the level file's version of its shape was taken over Blender's mesh edits"
                words.append(f"{other.name}: Blender still shows its own mesh, and its mesh edits are no longer exported; "
                             "import the level again to see the level file's shape")
        bpy.context.view_layer.update()
    _write_record(text, content)
    for other in group:
        _clear_hold(other)
        if KEPT in other:
            del other[KEPT]
    names = ", ".join(other.name for other in group if other not in gone)
    if names:
        lines.append(f"{names}: the level file's version was taken; Blender's edit of it was dropped"
                     + (f" (with {len(dropped)} held panel edit(s))" if dropped else ""))
    lines += words
    for line in lines:
        log.info("Sync from level file: %s", line)
    return lines


def keep_question(scene, obj):
    """The words the Keep button asks before it keeps Blender's edit; ValueError, before any question, when Keep can't settle it."""
    group, _ = _settle_group(scene, obj)
    _, refused = _refusals(group)
    if refused:
        raise ValueError(refused + "; it stays held, nothing was changed")
    names = ", ".join(other.name for other in group)
    file_words = " and ".join(dict.fromkeys(words for other in group for words in _held_file(other).split(" and ")
                                            if words)) or "the level file's change"
    question = f"Keep Blender's edit of {names}? The next Export writes it over {file_words}."
    if any("place" in _read_kinds(other) for other in group):
        question += " Export doesn't write a moved object, so the level file keeps its new place."
    return question


@_before_the_line
def keep_blender_edit(scene, obj, mark):
    """KEEP BLENDER'S EDIT of a held object: the next Export writes it over the level file's change. Returns the report's lines;
    ValueError (nothing changed) when there is nowhere to write it."""
    from .avp_fields import read_edits
    from .vertex_export import _checked_source

    group, text = _settle_group(scene, obj)
    _, refused = _refusals(group)
    if refused:
        raise ValueError(refused + "; it stays held, nothing was changed")
    raw, tree, record = _checked_source(text)
    nodes = {node.offset: node for node in walk_tree(tree)}
    kinds = {other: _read_kinds(other) for other in group}
    held_edits = _held_edits(record)
    restored = _edits_of(held_edits, _spans_of(group, nodes))
    edits = read_edits(text)
    placements = dict(record.get("placements")) if isinstance(record.get("placements"), dict) else {}
    file_words = {other: _held_file(other) or "the level file's change" for other in group}

    # what the work after the line reads from the .blend, checked now; and the new record and edits, worked out whole
    matrices = {other: _read_matrix(other) for other in group}
    for other, matrix in matrices.items():
        if matrix is not None and other.type == 'MESH':
            # the saved copy has the file's place now: its Blender place for it is the file's place, which a track's keys are written
            # from too; a module's own move stays shown, and Export says it retains the file's place
            object_at = _int(other.get(OBJECT_LINK))
            if isinstance(placements.get(str(object_at)), dict):
                placements[str(object_at)] = dict(placements[str(object_at)], matrix=matrix)
    keyings = {other: _settle_keying(scene, other, record, placements) for other in group
               if other.get(PROP) and kinds[other] & {"keys", "ticks"}}
    for key, value in restored.items():
        del held_edits[key]
        edits[key] = value
    new_record = dict(record, placements=placements)
    if held_edits:
        new_record[HELD_EDITS] = held_edits
    else:
        new_record.pop(HELD_EDITS, None)
    content = _record_content(new_record)
    if restored and len(json.dumps(edits, indent=0)) > MAX_EDITS_BYTES:
        raise ValueError("The panel edits would grow past their size limit; it stays held, nothing was changed")

    # ---- nothing has been changed before this line ----
    mark.crossed = True
    words = []
    for other in group:
        kind = kinds[other]
        matrix = matrices[other]
        if "light" in kind and other.type != 'MESH' and matrix is not None:
            # Export writes a lamp at the file's place plus how far it was moved from its baseline: the one Blender moved gets the
            # file's place as its baseline, so Blender's place is written; one Blender didn't move is kept where it is, unmoved
            other["avp_blender_plugin_light_matrix"] = matrix if "mine_light" in kind else _flat(other.matrix_world)
        if other in keyings:
            flags = _file_ticks(other, raw, nodes)
            if "keys" in kind and "ticks" not in kind and "file_ticks" in kind and "mine_ticks" not in kind and flags is not None:
                _set_ticks(other, flags)       # only the file changed the ticks: they are the file's
            elif "ticks" in kind and "keys" not in kind and "file_keys" in kind and "mine_keys" not in kind:
                mine = {name: bool(other.get(name, False)) for name, _, _ in TICKS}
                if _key_from_file(scene, other, raw, nodes, keyings[other], words):
                    for name, value in mine.items():
                        other[name] = value    # only the file changed the keys: they are the file's, the ticks stay Blender's
    _write_record(text, content)
    if restored:
        _write_edits(text, edits)
    for other in group:
        _clear_hold(other)
        other[KEPT] = file_words[other]
    names = ", ".join(other.name for other in group)
    lines = [f"{names}: Blender's edit was kept; the next Export writes it over {file_words[obj]}"] + words
    for line in lines:
        log.info("Sync from level file: %s", line)
    return lines


# --- the button ----------------------------------------------------------------------------------------------------------------------

def _source_text(context, name):
    from .raw_rif import SOURCE_PROPERTY
    if not name and context.object is not None:
        name = context.object.get(SOURCE, "")
    if not name:
        sources = context.scene.get(SOURCE_PROPERTY)
        if sources is not None and len(sources) == 1:
            name = next(iter(sources.values()))
    text = bpy.data.texts.get(name) if name else None
    if text is None:
        raise ValueError("Select an imported object of the level to sync")
    return text


class AVP_BLENDER_PLUGIN_OT_sync_from_level(bpy.types.Operator):
    bl_idname = "avp_blender_plugin.sync_from_level"
    bl_label = "Sync from level file"
    bl_description = ("Read the level's .rif file again, keeping Blender's own edits; a part changed both in the file and in Blender is "
                      "held and named, never chosen")
    bl_options = {'REGISTER', 'UNDO'}
    source_text: bpy.props.StringProperty(options={'HIDDEN'})

    def invoke(self, context, event):
        try:
            text = _source_text(context, self.source_text)
            self.source_text = text.name
            path = source_from_text(text)[2]
            path = path.get("level_file") or path.get("filepath", "")
        except ValueError as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        return context.window_manager.invoke_confirm(
            self, event, title="Sync from level file",
            message=f"Read {path} again into this level? Blender's edits are kept; a part changed on both sides is held and named.")

    def execute(self, context):
        try:
            if context.mode != 'OBJECT':
                bpy.ops.object.mode_set(mode='OBJECT')
            text = _source_text(context, self.source_text)
            lines = sync_level(context.scene, text)
        except (ValueError, RuntimeError, OSError, struct.error) as error:
            log.error("Sync from level file refused: %s", error)
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        held = any(": held:" in line or "still held" in line for line in lines)
        self.report({'WARNING' if held else 'INFO'}, "; ".join(lines))
        return {'FINISHED'}


def _held_object(context, name):
    obj = bpy.data.objects.get(name) if name else context.object
    if obj is None:
        raise ValueError("Select the held object to settle")
    return obj


def _wrapped(layout, words, icon):
    for number, line in enumerate(textwrap.wrap(words, 64, break_long_words=False, break_on_hyphens=False)):
        layout.label(text=line, icon=icon if number == 0 else 'BLANK1')


def draw_settle(layout, scene, obj):
    """A held object's reason and its two settle buttons, each greyed out with its reason in words when it can't settle the object.
    Drawn in the object's own AvP panel and in the held list."""
    try:
        take, keep = settle_refusals(scene, obj)
    except ValueError as error:
        _wrapped(layout, str(error), 'ERROR')
        return
    _wrapped(layout, f"Held by Sync: {held_words(obj)}", 'ERROR')
    row = layout.row()
    for operator, text, icon, refused in (
            ("avp_blender_plugin.sync_take_file", "Take the file's version", 'IMPORT', take),
            ("avp_blender_plugin.sync_keep_blender", "Keep Blender's edit", 'CHECKMARK', keep)):
        cell = row.row()
        cell.enabled = refused is None
        cell.operator(operator, text=text, icon=icon).object_name = obj.name
    if _removed(obj):
        _wrapped(layout, "Removed from the level file: Take takes it out of the level (the object stays in Blender)", 'INFO')
    for refused in (take, keep):
        if refused:
            _wrapped(layout, refused, 'INFO')


class AVP_BLENDER_PLUGIN_OT_sync_take_file(bpy.types.Operator):
    bl_idname = "avp_blender_plugin.sync_take_file"
    bl_label = "Take the file's version"
    bl_description = ("Settle a held object: drop Blender's edit of it and take the level file's version (with every held object "
                      "sharing its part of the level)")
    bl_options = {'REGISTER', 'UNDO'}
    object_name: bpy.props.StringProperty(options={'HIDDEN'})

    def invoke(self, context, event):
        # an object removed from the level file leaves the level when its file version is taken: asked first
        try:
            obj = _held_object(context, self.object_name)
            self.object_name = obj.name
            question = take_question(context.scene, obj)
        except ValueError as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        if question is None:
            return self.execute(context)
        return context.window_manager.invoke_confirm(self, event, title="Take the file's version", message=question)

    def execute(self, context):
        try:
            if context.mode != 'OBJECT':
                bpy.ops.object.mode_set(mode='OBJECT')
            lines = take_file_version(context.scene, _held_object(context, self.object_name))
        except (ValueError, RuntimeError, OSError, struct.error) as error:
            log.error("Take the file's version refused: %s", error)
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        self.report({'INFO'}, "; ".join(lines))
        return {'FINISHED'}


class AVP_BLENDER_PLUGIN_OT_sync_keep_blender(bpy.types.Operator):
    bl_idname = "avp_blender_plugin.sync_keep_blender"
    bl_label = "Keep Blender's edit"
    bl_description = ("Settle a held object: keep Blender's edit of it, and the next Export writes it over the level file's change "
                      "(with every held object sharing its part of the level)")
    bl_options = {'REGISTER', 'UNDO'}
    object_name: bpy.props.StringProperty(options={'HIDDEN'})

    def invoke(self, context, event):
        try:
            obj = _held_object(context, self.object_name)
            self.object_name = obj.name
            question = keep_question(context.scene, obj)
        except ValueError as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        return context.window_manager.invoke_confirm(self, event, title="Keep Blender's edit", message=question)

    def execute(self, context):
        try:
            if context.mode != 'OBJECT':
                bpy.ops.object.mode_set(mode='OBJECT')
            lines = keep_blender_edit(context.scene, _held_object(context, self.object_name))
        except (ValueError, RuntimeError, OSError, struct.error) as error:
            log.error("Keep Blender's edit refused: %s", error)
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        self.report({'WARNING'}, "; ".join(lines))
        return {'FINISHED'}


classes = (AVP_BLENDER_PLUGIN_OT_sync_from_level, AVP_BLENDER_PLUGIN_OT_sync_take_file, AVP_BLENDER_PLUGIN_OT_sync_keep_blender)
