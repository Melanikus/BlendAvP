# SPDX-License-Identifier: GPL-3.0-or-later

"""Tracks written back on Export, with only the sections the game needs (Frost, 2026-11-22; the owner: "so I can edit anims/create anims (if
I added a keyframe and moved it already exports as a track object)", "fewest that match"; new tracks "wait for a trigger").

- A track as imported (track_import.py) whose keys, loop modifiers and ticks are untouched is written back byte for byte: nothing is done.
- An edited track: the object's KEY poses (each key's frame, played in Blender with scene.frame_set so constraints count, and turned back
  into the game's place and turn, the inverse of track_import.pose_matrix), plus only the frames between keys where Blender's own turn has
  gone 60 degrees, so a big turn goes Blender's way. The owner's keys are the poses and the game interpolates between them ("only the
  necessary in and out: game/inteng interpolates"). track_math.fit chooses the fewest sections whose play by the GAME's own interpolation
  passes within 0.5 mm and 0.1 degree of every one (0.5 mm, so rounding the pivots to whole game units keeps it within 1 mm). A track from the
  level keeps its own offset from its pivot, so a door's arc stays one section. A track that was smooth is fitted smooth, unless linear
  needs fewer sections (the result says why). The ticks give the flags, every other bit the source had is kept, and bit 31 is always set
  (the game's reader would otherwise rewrite the turns as an old track's). The start time is the scene's first frame. Blender's ease
  between keys is not followed (the game can't ease inside a section): the report says so.
- A NEW track (an object that moves in Blender and has no track): the game's own kinds that play one get an OBJTRAK2 added; a plain or
  simple placed object becomes a Track object (strategy 72, the editor's own new-strategy bytes: model MakeNewStrategy, 32 bytes, kind at +8)
  with one. Its ticks start off: no Playing at start, no Loop (the owner: wait for a trigger). A module, or an object the game moves its own
  way (a door, a lift, a light...), is refused by name.
- An object of the level is found only by its chunk offset, which a copy (Shift+D, Ctrl+C / Ctrl+V) carries over. A copy named
  <door>_MORPH is the door's closed pose: the door keeps its keys, and the pose copy's own keys are named and not exported. For any other
  copy, when keys would be written for an object that shares its offset, every object on that offset is refused by name and nothing is
  written for it (the keys would otherwise land on the original). A keyed mesh that isn't one of the level's objects is named too: its
  keys are not exported. The rest of the level still exports.
- What the game demands of what is written, at avpx 0de2af86 and in Rebellion's game: sections take at least 65 (a 0 hangs Rebellion's
  game), at most 5825 a track, pivots inside the level (|x|, |y|, |z| <= 2^24, chunk.hpp CheckPlace), unit turns.
"""

from __future__ import annotations

import math
import struct

from mathutils import Matrix, Vector

from . import track_math as tm
from .avp_fields import classify
from .door_morph import pose_name_matches
from .geometry import quat_to_mat
from .level_sync import held_words
from .raw_rif import MAX_RECORD_WORDS, read_blend_json, walk_tree
from .track_import import (PROP, TICKS, TRACK_KINDS, _AXIS, fingerprint, game_track, iter_fcurves, placement)

TRANSFORM_PATHS = {"location", "rotation_quaternion", "rotation_euler", "rotation_axis_angle", "scale", "delta_location",
                   "delta_rotation_quaternion", "delta_rotation_euler", "delta_scale"}
PLAIN_KINDS = {"object", "simple", "legacy_simple"}   # placed objects (no strategy, or a simple object, 62 or 53) that can become a Track object
FARTHEST = 1 << 24                          # chunk.hpp FarthestPlace
WRITE_MM = 0.5                              # the fit's own tolerance, so the pivots' rounding to whole units stays inside 1 mm
NEW_TRACK_STRATEGY = struct.pack("<8i", 0, 0, 72, 0, 0, 0, 0, 0)


def moving(obj):
    """True when the object's place, turn or size is keyed: it is a track object in Blender, and Export doesn't judge it as moved."""
    action = obj.animation_data.action if obj.animation_data else None
    return action is not None and any(fc.data_path in TRANSFORM_PATHS and len(fc.keyframe_points) for fc in iter_fcurves(action))


def plays_as_track(obj, node):
    """True when Export takes the object's keys as its track, so its matrix is the track's at this frame and not a move: keyed, and not a
    module. A module's keys are never written (a module can't move in the game), so its move is judged as any module's, and a module moved
    is said to be (Vasquez's SHOULD 1 on 8a373eb: it lost its move with no word)."""
    return moving(obj) and not any(c.identifier == b"MODULEDT" for c in walk_tree(node))


def flags_of(obj, kept=0):
    """The flags to write: the object's four ticks, every other bit the source track had (`kept`), and always FLAG_QUAT_SORTED, so the
    game reads the turns exactly as written (without it its reader rewrites them as an old-form track's)."""
    ticks = sum(flag for name, flag, _ in TICKS if obj.get(name, False))
    return ticks | (kept & ~tm.TICK_FLAGS & 0xFFFFFFFF) | tm.FLAG_QUAT_SORTED


def eases(obj):
    """True when a key of the object's motion eases in or out (Blender's default Bezier): the game can't ease inside a section."""
    return any(kp.interpolation not in ('LINEAR', 'CONSTANT') for fc in iter_fcurves(obj.animation_data.action)
               if fc.data_path in TRANSFORM_PATHS for kp in fc.keyframe_points[:-1])


def _ease_words(obj, track):
    return ("; Blender eases between its keys, but the game moves at a steady speed from key to key: set the keys Linear "
            "(Key > Interpolation Mode) to see it in Blender as the game plays it") if eases(obj) else ""


def _key_span(obj):
    frames = [kp.co[0] for fc in iter_fcurves(obj.animation_data.action) if fc.data_path in TRANSFORM_PATHS for kp in fc.keyframe_points]
    return min(frames), max(frames)


def game_pose(matrix, head, scale, rest):
    """The game's (place, turn) for the object's Blender matrix: track_import.pose_matrix backwards."""
    relative = matrix @ rest.inverted()
    rotation = relative.to_3x3()
    rotation = Matrix([row.normalized() for row in rotation.transposed()]).transposed()   # drop any rounding off a pure turn
    to_blender = lambda point: (_AXIS @ Vector(point)) * scale
    place = _AXIS.inverted() @ ((relative.to_translation() + rotation @ to_blender(head.pos)) / scale)
    turn_matrix = _AXIS.inverted() @ rotation @ _AXIS @ quat_to_mat(*head.quat)
    return tuple(place), tm.quat_from_matrix([list(row) for row in turn_matrix])


ROTATION_STEP = 60.0   # degrees between kept frames along Blender's own turn, so the game's short-way slerp follows its direction


def _samples(scene, obj, head, scale, rest, fps, first, last):
    """The object's KEY poses: the owner's keys are the poses, and the game interpolates between them ("only the necessary in and out:
    game/inteng interpolates, so something moving in one axis doesn't need multiple keyframes, and if it's rotating it only needs enough
    frames to not gimbal"). Between two keys, only the frames where Blender's own turn has gone ROTATION_STEP degrees since the last kept
    one are added, so a turn of any size between keys goes the way Blender shows. A baked motion (a key on every frame) is every frame."""
    keys = sorted({kp.co[0] for fc in iter_fcurves(obj.animation_data.action) if fc.data_path in TRANSFORM_PATHS
                   for kp in fc.keyframe_points if first <= kp.co[0] <= last})

    def pose_at(frame):
        whole = int(math.floor(frame))
        scene.frame_set(whole, subframe=frame - whole)
        return game_pose(obj.matrix_world.copy(), head, scale, rest)

    def time_of(frame):
        return int(round((frame - first) * tm.FIXED / fps))

    out = []
    for at, following in zip(keys, keys[1:] + [None]):
        place, turn = pose_at(at)
        out.append((time_of(at), place, turn))
        if following is None:
            break
        kept = turn
        frame = math.floor(at) + 1
        while frame < following:
            between_place, between_turn = pose_at(frame)
            if tm.angle_degrees(kept, between_turn) >= ROTATION_STEP:
                out.append((time_of(frame), between_place, between_turn))
                kept = between_turn
            frame += 1
    return out


def payload(track):
    """OBJTRAK2's bytes (chunk_object.hpp:374-421): the count, 76 bytes a section, then flags and start time."""
    parts = [struct.pack("<i", len(track.sections))]
    for s in track.sections:
        pivots = [tuple(int(round(v)) for v in p) for p in (s.pivot_start, s.pivot_end, s.offset)]
        if any(abs(v) > FARTHEST for p in pivots for v in p):
            raise ValueError("a place on its track is outside the level (the game allows 2^24 from its middle)")
        parts.append(struct.pack("<4f", *tm.quat_to_file(tm.qnormal(s.quat_start))) + struct.pack("<4f", *tm.quat_to_file(tm.qnormal(s.quat_end)))
                     + struct.pack("<3i", *pivots[0]) + struct.pack("<3i", *pivots[1]) + struct.pack("<3i", *pivots[2])
                     + struct.pack("<2i", s.time, 0))
    parts.append(struct.pack("<Ii", track.flags & 0xFFFFFFFF, track.timer_start))
    return b"".join(parts)


def _fitted(scene, obj, head, scale, rest, flags, smooth, hint_times, frame_zero, budget, offset=tm.ZERO):
    fps = scene.render.fps / scene.render.fps_base
    # THE RATE first: the frames are what is sampled, so with the rate at most the import's own (track_math.MOST_FPS), the seconds below bound
    # them too (Vasquez's MEDIUM 1 on 1959c98: fps_base 0.00001 let keys 300,000 frames apart read as a twentieth of a second)
    if not 1 <= fps <= tm.MOST_FPS:
        raise ValueError(f"the scene runs at {fps:g} frames a second; a track is written from a scene of 1 to {tm.MOST_FPS} frames a second")
    first, last = _key_span(obj)
    if last <= first:
        raise ValueError("its keys don't span any time")
    if last - first > tm.MOST_TRACK_SECONDS * tm.MOST_FPS:
        raise ValueError(f"its keys are {last - first:.0f} frames apart, more than the {tm.MOST_TRACK_SECONDS * tm.MOST_FPS} a track may span")
    # HOW LONG, before any frame is sampled (Vasquez's MEDIUM on 8a373eb, its export half): his motion is sampled frame by frame between
    # his keys, so keys far apart would be sampled for as long. A track may last as long as one is played (track_math.MOST_TRACK_SECONDS),
    # and the level's written tracks share its budget (budget, track_math.TrackBudget)
    seconds = (last - first) / fps
    if seconds > tm.MOST_TRACK_SECONDS:
        raise ValueError(f"its keys span {seconds:.0f} s, more than the {tm.MOST_TRACK_SECONDS} s a track may last")
    if not budget.take(int(seconds * tm.FIXED)):
        raise ValueError(f"the level's tracks already take all but {budget.left:.0f} s of the {tm.MOST_LEVEL_TRACK_SECONDS} s written for "
                         "one level")
    samples = _samples(scene, obj, head, scale, rest, fps, first, last)
    hint = [min(range(len(samples)), key=lambda k: abs(samples[k][0] - t)) for t in hint_times] if hint_times else None
    track = tm.fit(samples, smooth=smooth, flags=flags, millimetres=WRITE_MM, hint=hint, offset=offset)
    track.flags = (flags & ~tm.FLAG_SMOOTH) | (track.flags & tm.FLAG_SMOOTH)
    track.timer_start = max(0, min(track.total_time(), int(round((frame_zero - first) * tm.FIXED / fps))))
    return track


def _scale_words(obj, rest):
    """The report's words when the object's keys scale it: a game track only moves and turns an object, so its scale isn't in the track
    (Bishop's rule, 11-29: what can't be exported is said, never dropped silently). Empty when no key scales it."""
    rest_scale = rest.to_scale()
    for fc in iter_fcurves(obj.animation_data.action):
        if fc.data_path not in ("scale", "delta_scale"):
            continue
        still = rest_scale[fc.array_index] if fc.data_path == "scale" else 1.0
        if any(abs(kp.co[1] - still) > 1e-4 * max(1.0, abs(still)) for kp in fc.keyframe_points):
            return "; its scale keys are not exported (a game track only moves and turns an object)"
    return ""


def _would_write(obj):
    """True when the track export would write something for the object: keys on an object with no track, or a track from the level whose
    keys, loop modifiers or ticks were touched (an untouched one is written back exactly as it was, so nothing is written)."""
    record_words = obj.get(PROP)
    if record_words is None:
        return moving(obj)
    return obj.get(PROP + "_fingerprint") != fingerprint(obj)


def _shared_offsets(level_meshes, skipped):
    """(the chunk offsets whose objects get no track, the names of door pose copies that never get one); every refusal is named.

    An object of the level is found only by its chunk offset, and a copy (Shift+D, or Ctrl+C / Ctrl+V) carries the offset of the object it
    was copied from, so keys on any of them would land on that one object of the level."""
    sharing = {}
    for obj in level_meshes:
        offset = obj.get("avp_blender_plugin_object_chunk_offset")
        if isinstance(offset, int):
            sharing.setdefault(offset, []).append(obj)
    refused, poses = set(), set()
    for offset, group in sharing.items():
        if len(group) < 2:
            continue
        # THE RULE. A copy named <door>_MORPH (as Export pairs them, door_morph.pose_name_matches) is that door's closed pose: Export
        # writes only its shape, into the door, and the copy is never an object of its own in the level. So the door keeps its keys, and
        # the pose copy's own keys are named and never written (they would land on the door). Any other copy can't be told apart from the
        # object it was copied from, so when keys would be written for any of them, none of them gets a track and every one is named.
        for obj in group:
            door = next((other for other in group if other is not obj and pose_name_matches(other.name, obj.name)), None)
            if door is None:
                continue
            poses.add(obj.name)
            if moving(obj) and _would_write(obj):
                skipped.append(f"{obj.name}: it is {door.name}'s closed pose (a copy of it), which has no track of its own, so its keys "
                               "are not exported")
        rest = [obj for obj in group if obj.name not in poses]
        if len(rest) < 2 or not any(_would_write(obj) for obj in rest):
            continue
        refused.add(offset)
        names = [obj.name for obj in rest]
        for obj in rest:
            others = ", ".join(name for name in names if name != obj.name)
            skipped.append(f"{obj.name}: it is one object of the level with {others} (one is a copy of the other), so its keys are not "
                           "exported and that object is kept as it was; delete the copy to give it a track")
    return refused, poses


def plan_tracks(scene, original, tree, record, text, skipped, warnings):
    """({chunk offset: new payload}, {object chunk offset: chunk bytes to put in front of its children}, [objects whose layout changed])."""
    nodes = {node.offset: node for node in walk_tree(tree)}
    scale = record.get("scale")
    placements = record.get("placements", {})
    payloads, prepend, edited = {}, {}, []
    current = scene.frame_current, scene.frame_subframe
    budget = tm.TrackBudget()   # the seconds of track this level's export may sample (_fitted)
    meshes = sorted((obj for obj in scene.objects if obj.type == 'MESH'), key=lambda o: o.name)
    refused, poses = _shared_offsets([obj for obj in meshes if obj.get("avp_blender_plugin_source_text") == text.name], skipped)
    try:
        for obj in meshes:
            if obj.get("avp_blender_plugin_source_text") != text.name:
                # a mesh that isn't one of this level's objects has no place in the level to hold a track: said, never dropped unsaid
                if moving(obj):
                    skipped.append(f"{obj.name}: it is not one of the level's objects, so its keys are not exported")
                continue
            offset = obj.get("avp_blender_plugin_object_chunk_offset")
            if obj.name in poses or (isinstance(offset, int) and offset in refused):
                continue   # a door's pose copy, or an object named in _shared_offsets: nothing is written for it
            node = nodes.get(offset)
            if held_words(obj):
                continue   # held by Sync from level file: its track stays as the level file has it (vertex_export names it)
            record_words = obj.get(PROP)
            if record_words is None and not moving(obj):
                continue
            if node is None or node.identifier != b"RBOBJECT" or not isinstance(placements.get(str(offset)), dict):
                continue
            if record_words is not None and obj.get(PROP + "_fingerprint") == fingerprint(obj):
                continue   # untouched: its track is written back exactly as it was
            heads = [c for c in node.children or () if c.identifier == b"OBJHEAD1"]
            tracks = [c for c in node.children or () if c.identifier == b"OBJTRAK2"]
            if len(heads) != 1:
                skipped.append(f"{obj.name}: its placement can't be read, so its motion is not exported")
                continue
            head = placement(original, heads[0])
            rest = Matrix([placements[str(offset)]["matrix"][row * 4:row * 4 + 4] for row in range(4)])
            kind = classify(node, original)
            is_module = any(c.identifier == b"MODULEDT" for c in walk_tree(node))
            if record_words is not None:
                if not moving(obj):
                    skipped.append(f"{obj.name}: its keys were removed; its track is kept as it was (the game needs one for a "
                                   f"{kind.replace('_', ' ')})")
                    continue
                # the record is the file's own data, so it is checked (a review's LOW 2 on 8a373eb: a bogus one stopped the whole export;
                # the Tao 3 bounds pass: so did one nested past what Python's JSON reader can go down)
                try:
                    saved = read_blend_json(record_words, MAX_RECORD_WORDS)
                except ValueError:
                    saved = None
                chunk = saved.get("chunk") if isinstance(saved, dict) else None
                old_node = nodes.get(chunk) if isinstance(chunk, int) else None
                if old_node is None or old_node.identifier != b"OBJTRAK2":
                    skipped.append(f"{obj.name}: its track's record names no track in the level, so its keys are not exported")
                    continue
                try:
                    old = game_track(original, old_node)
                except ValueError as error:
                    skipped.append(f"{obj.name}: its track in the level can't be read ({error}), so its keys are not exported")
                    continue
                hint, total = [0], 0
                for section in old.sections:
                    total += section.time
                    hint.append(total)
                # the level's own offset from the pivot (a door round its hinge), when all its sections agree on one: an arc stays one section
                offsets = {section.offset for section in old.sections}
                try:
                    track = _fitted(scene, obj, head, scale, rest, flags_of(obj, old.flags), bool(obj.get(TICKS[3][0], False)),
                                    hint, saved.get("frame_zero", scene.frame_start), budget,
                                    offset=offsets.pop() if len(offsets) == 1 else tm.ZERO)
                    written = payload(track)
                except (ValueError, struct.error) as error:   # struct.error: a number the chunk can't hold (Vasquez's LOW 1 on 8a373eb)
                    # said by name, and the rest of the level still exports (Bishop's rule, 11-29)
                    skipped.append(f"{obj.name}: its keys can't be written as a game track ({error}); its track is kept as it was")
                    continue
                payloads[saved["chunk"]] = written
                words = f"{obj.name}: its track written again, {len(track.sections)} section(s) (it had {len(old.sections)})"
                warnings.append(words + (f"; {track.note}" if track.note else "") + _ease_words(obj, track) + _scale_words(obj, rest))
                edited.append(obj)
                continue
            # a NEW track
            if is_module:
                skipped.append(f"{obj.name}: a module can't move in the game; its keys are not exported (make it a placed object in "
                               "Open Inteng to animate it)")
                continue
            if kind not in TRACK_KINDS | PLAIN_KINDS:
                skipped.append(f"{obj.name}: the game moves a {kind.replace('_', ' ')} its own way, so its keys are not exported")
                continue
            if tracks:
                skipped.append(f"{obj.name}: it has a track the game doesn't play for it; its keys are not exported")
                continue
            try:
                track = _fitted(scene, obj, head, scale, rest, flags_of(obj), bool(obj.get(TICKS[3][0], False)), None, scene.frame_start,
                                budget)
                written = payload(track)
            except (ValueError, struct.error) as error:   # struct.error: a number the chunk can't hold (Vasquez's LOW 1 on 8a373eb)
                skipped.append(f"{obj.name}: its keys can't be written as a game track ({error}); not exported")
                continue
            chunk = b"OBJTRAK2" + struct.pack("<i", 12 + len(written)) + written
            added = chunk
            if kind in PLAIN_KINDS:
                strategies = [c for c in walk_tree(node) if c.identifier == b"AVPSTRAT"]
                if strategies:
                    payloads[strategies[0].offset] = NEW_TRACK_STRATEGY
                else:
                    strategy = b"AVPSTRAT" + struct.pack("<i", 12 + len(NEW_TRACK_STRATEGY)) + NEW_TRACK_STRATEGY
                    added = b"OBJPRJDT" + struct.pack("<i", 12 + len(strategy)) + strategy + chunk
                warnings.append(f"{obj.name}: now a Track object, {len(track.sections)} section(s); it waits for a trigger unless "
                                "Playing at start is ticked" + (f"; {track.note}" if track.note else "") + _ease_words(obj, track)
                                + _scale_words(obj, rest))
            else:
                warnings.append(f"{obj.name}: its new track, {len(track.sections)} section(s)" + (f"; {track.note}" if track.note else "")
                                + _ease_words(obj, track) + _scale_words(obj, rest))
            prepend[node.offset] = added
            edited.append(obj)
    finally:
        scene.frame_set(current[0], subframe=current[1])
    return payloads, prepend, edited
