# SPDX-License-Identifier: GPL-3.0-or-later

"""Level tracks, played 1:1 on their own objects (Frost, 2026-11-22; the owner: "I wanted those played ... and I wanted a 1-1 time conversion
based on track/anim length into blender keyframes so I can edit anims/create anims").

Which objects: the ones the game gives a track to play (avpx object_setup.cpp at 0de2af86, the same in Rebellion's game): track objects
(strategy 72), destructible tracks (80), fans (75), and binary, multi, area and link switches (52, 66, 68, 61). Never a module (the game
plays no module's track), and never a platform lift (54): the game reads only its travel from its one section and moves it itself at its own
speed (bh_platform_lift.cpp), so a lift's travel is a panel field, not keys.

What is keyed: the object's own location and rotation (quaternion), LINEAR, at the game's time: frame = the scene's start + (time - the
track's start time) x fps / 65536, so the scene's first frame shows each object where the game first puts it (bh_track.cpp:141 places a
track object at its track's start the moment it is made). The keys are the track's section boundaries, and only those extra frames
Blender's straight keys need to stay within 1 mm and 0.1 degree of the game (an arc round an offset pivot, slerp's steady speed, the smooth
spline): track_math.choose_keys. Loop is a Cycles modifier (repeat), back-and-forth a mirrored one.

How a game pose becomes the object's matrix: a level object's mesh is imported already turned and placed (shape_processor.py: each point is
turned by geometry.quat_to_mat of its OBJHEAD1 turn, moved to its place, axis-swapped and scaled), so its imported matrix W0 is its rest. When
the game shows it at place P turned by R (the track's turn, which the game treats exactly as the object's own), every point moves as
  world = T(B(P)) . (A R Rp^-1 A^-1) . T(-B(Pp)) . W0
with Pp, Rp the OBJHEAD1 place and turn, A the axis swap and B a game place in Blender (A, then the import scale). At rest it is W0.

The record on the object (PROP, JSON) keeps the track's chunk, its flags and start time, and a fingerprint of the keys as imported, so an
Export that finds them unchanged writes the track's bytes back exactly as they were (track_export.py).
"""

from __future__ import annotations

import hashlib
import json

import bpy
from mathutils import Matrix, Vector

from . import track_math as tm
from .avp_fields import classify
from .geometry import quat_to_mat
from .parsers.level_track import parse_objtrak2
from .parsers.shapes import parse_objhead1
from .raw_rif import source_from_text, walk_tree
from .utils import log

TRACK_KINDS = {"track", "destruct_track", "fan", "binary_switch", "multi_switch", "area_switch", "linked_switch"}
PROP = "avp_blender_plugin_track"
# The four ticks of inteng's own Track Properties dialog (Open Inteng's editor_main.cpp:3160), with the flag each one is
TICKS = (
    ("avp_blender_plugin_track_loop", tm.FLAG_LOOP, "Loop Track"),
    ("avp_blender_plugin_track_back_and_forth", tm.FLAG_BACK_AND_FORTH, "Loop back and forth"),
    ("avp_blender_plugin_track_playing_at_start", tm.FLAG_PLAYING_AT_START, "Playing at start"),
    ("avp_blender_plugin_track_smooth", tm.FLAG_SMOOTH, "Use Track Smoothing"),
)
_AXIS = Matrix(((1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, -1.0, 0.0)))   # utils.apply_axis: (x, y, z) -> (x, z, -y)


def iter_fcurves(action):
    from .char_baker import _iter_action_fcurves
    return _iter_action_fcurves(action)


def track_owner(raw, nodes, obj):
    """(object chunk, OBJTRAK2 chunk, OBJHEAD1 chunk) when the game plays this object's track; None otherwise."""
    node = nodes.get(obj.get("avp_blender_plugin_object_chunk_offset"))
    if node is None or node.identifier != b"RBOBJECT":
        return None
    if any(child.identifier == b"MODULEDT" for child in walk_tree(node)):
        return None
    if classify(node, raw) not in TRACK_KINDS:
        return None
    tracks = [child for child in node.children or () if child.identifier == b"OBJTRAK2"]
    heads = [child for child in node.children or () if child.identifier == b"OBJHEAD1"]
    if len(tracks) != 1 or len(heads) != 1:
        return None
    return node, tracks[0], heads[0]


def game_track(raw, track_node):
    """The OBJTRAK2 as track_math's Track, its turns in the file's sense. ValueError for one the game would refuse."""
    level = parse_objtrak2(raw[track_node.offset + 12:track_node.offset + track_node.size])
    if level is None or not level.sections or len(level.sections) != level.num_sections:
        raise ValueError("its track can't be read")
    sections = []
    flags = level.flags & 0xFFFFFFFF
    # an old-form track: the game's reader turns each turn into today's form first (track_math.FLAG_QUAT_SORTED), and so does this
    upgrade = (lambda q: tm.upgrade_old_turn(q)) if not flags & tm.FLAG_QUAT_SORTED else (lambda q: q)
    for s in level.sections:
        if s.time_for_section < tm.SHORTEST_SECTION:
            raise ValueError(f"a section takes {s.time_for_section}, under the game's {tm.SHORTEST_SECTION}")
        sections.append(tm.Section(quat_start=tm.qnormal(tm.quat_from_file(upgrade(s.quat_start))),
                                   quat_end=tm.qnormal(tm.quat_from_file(upgrade(s.quat_end))),
                                   pivot_start=tuple(s.pivot_start), pivot_end=tuple(s.pivot_end), offset=tuple(s.object_offset),
                                   time=s.time_for_section))
    track = tm.Track(sections=sections, flags=flags | tm.FLAG_QUAT_SORTED, timer_start=level.timer_start)
    tm.check_length(track)   # before anything samples it: a level's section time is any int32 (Vasquez's MEDIUM on 8a373eb)
    return track


def placement(raw, head_node):
    head = parse_objhead1(raw[head_node.offset + 12:head_node.offset + head_node.size])
    if head is None:
        raise ValueError("its placement can't be read")
    return head


def pose_matrix(place, turn, head, scale, rest):
    """The object's Blender matrix when the game shows it at `place` turned by `turn` (game units; a file-sense (w, x, y, z) turn)."""
    w, x, y, z = turn
    rotation = _AXIS @ quat_to_mat(x, y, z, w) @ quat_to_mat(*head.quat).inverted() @ _AXIS.inverted()
    to_blender = lambda point: (_AXIS @ Vector(point)) * scale
    return (Matrix.Translation(to_blender(place)) @ rotation.to_4x4() @ Matrix.Translation(-to_blender(head.pos)) @ rest)


def fingerprint(obj, ticks=None):
    """Every key, its interpolation and the loop modifiers of the object's motion, plus its ticks: the same after an Export only if
    nothing about its track was touched. `ticks` (a flags word) takes the ticks from it instead of from the object: Sync from level
    file asks whether the KEYS were touched by fingerprinting them with the ticks the track was keyed with."""
    parts = []
    action = obj.animation_data.action if obj.animation_data else None
    if action is not None:
        for fc in iter_fcurves(action):
            if fc.data_path not in ("location", "rotation_quaternion", "rotation_euler", "rotation_axis_angle", "scale",
                                    "delta_location", "delta_rotation_quaternion", "delta_rotation_euler", "delta_scale"):
                continue
            keys = [(round(kp.co[0], 6), round(kp.co[1], 9), kp.interpolation) for kp in fc.keyframe_points]
            mods = [(m.type, getattr(m, "mode_before", ""), getattr(m, "mode_after", "")) for m in fc.modifiers]
            parts.append((fc.data_path, fc.array_index, keys, mods))
    parts.sort()
    ticks = ([bool(obj.get(name, False)) for name, _, _ in TICKS] if ticks is None
             else [bool(ticks & flag) for _, flag, _ in TICKS])
    return hashlib.sha256(json.dumps([parts, ticks, obj.rotation_mode]).encode()).hexdigest()


def key_track(obj, track, head, scale, rest, fps, frame_zero):
    """Keys the object's location and rotation to play `track` 1:1. Returns how many frames were keyed."""
    samples = tm.track_samples(track, fps)
    times = [s[0] for s in samples]
    matrices = [pose_matrix(place, turn, head, scale, rest) for _, place, turn in samples]
    places = [tuple(m.to_translation()) for m in matrices]
    turns = [tuple(m.to_quaternion()) for m in matrices]
    boundaries, total = [], 0
    for section in track.sections:
        total += section.time
        if total in times:
            boundaries.append(times.index(total))
    keys, turns = tm.choose_keys(times, places, turns, required=boundaries, units_per_mm=scale)
    rest_scale = rest.to_scale()
    obj.rotation_mode = 'QUATERNION'
    if obj.animation_data is None:
        obj.animation_data_create()
    action = bpy.data.actions.new(f"{obj.name} track")
    obj.animation_data.action = action
    for k in keys:
        frame = frame_zero + (times[k] - track.timer_start) * fps / tm.FIXED
        obj.location = places[k]
        obj.rotation_quaternion = turns[k]
        obj.scale = rest_scale
        obj.keyframe_insert("location", frame=frame)
        obj.keyframe_insert("rotation_quaternion", frame=frame)
    for fc in iter_fcurves(action):
        for kp in fc.keyframe_points:
            kp.interpolation = 'LINEAR'
        if track.flags & (tm.FLAG_LOOP | tm.FLAG_BACK_AND_FORTH):
            cycles = fc.modifiers.new('CYCLES')
            mode = 'REPEAT' if track.flags & tm.FLAG_LOOP else 'MIRROR'
            cycles.mode_before = cycles.mode_after = mode
    for name, flag, _ in TICKS:
        obj[name] = bool(track.flags & flag)
    return len(keys)


def _saved_rest(placements, node):
    """The object's matrix as the level's record keeps it (its place at import, or at the last Export), or None."""
    saved = placements.get(str(node.offset))
    if not isinstance(saved, dict) or len(saved.get("matrix", ())) != 16:
        return None
    return Matrix([saved["matrix"][row * 4:row * 4 + 4] for row in range(4)])


def _play(obj, raw, owner, rest, scale, fps, frame_zero, words, budget):
    """Keys one object's track and writes its record. Returns the frame its track ends at, or None when its track can't be played. `budget`
    (track_math.TrackBudget) is the level's: a track that doesn't fit what's left is not played, in words."""
    node, track_node, head_node = owner
    try:
        track = game_track(raw, track_node)
        head = placement(raw, head_node)
    except ValueError as error:
        words.append(f"{obj.name}: its track is not played here: {error}")
        return None
    if not budget.take(track.total_time()):
        words.append(f"{obj.name}: its track is not played here: the level's tracks already take all but {budget.left:.0f} s of the "
                     f"{tm.MOST_LEVEL_TRACK_SECONDS} s played on one level")
        return None
    count = key_track(obj, track, head, scale, rest, fps, frame_zero)
    obj[PROP] = json.dumps({"chunk": track_node.offset, "object": node.offset, "flags": track.flags,
                            "timer_start": track.timer_start, "fps": fps, "frame_zero": frame_zero,
                            "sections": len(track.sections), "smooth": track.smooth, "keys": count})
    obj[PROP + "_fingerprint"] = fingerprint(obj)
    return frame_zero + (track.total_time() - track.timer_start) * fps / tm.FIXED


def _set_scene_time(scene, fps, longest, words):
    """The scene runs at the tracks' rate, long enough for the longest, from its first frame."""
    if scene.render.fps != fps or scene.render.fps_base != 1.0:
        words.append(f"Scene frame rate set to {fps} a second, the rate the tracks are keyed at")
    scene.render.fps = fps
    scene.render.fps_base = 1.0
    scene.frame_end = max(scene.frame_end, int(longest + 0.999))
    scene.frame_set(scene.frame_start)


def import_tracks(scene, text, collection, fps):
    """Plays every track the game would play, on its own object. Returns (objects keyed, [words for the report])."""
    raw, tree, record = source_from_text(text)
    scale = record.get("scale")
    placements = record.get("placements", {})
    nodes = {node.offset: node for node in walk_tree(tree)}
    frame_zero = scene.frame_start
    keyed, words, longest = 0, [], 0
    budget = tm.TrackBudget()
    for obj in sorted(collection.all_objects, key=lambda o: o.name):
        if obj.type != 'MESH' or obj.get("avp_blender_plugin_pose_target") is not None:
            continue
        owner = track_owner(raw, nodes, obj)
        if owner is None:
            continue
        rest = _saved_rest(placements, owner[0])
        if rest is None:
            continue
        end = _play(obj, raw, owner, rest, scale, fps, frame_zero, words, budget)
        if end is not None:
            keyed += 1
            longest = max(longest, end)
    if keyed:
        _set_scene_time(scene, fps, longest, words)
    log.info(f"  Level tracks played on their objects: {keyed}")
    return keyed, words


def _has_own_motion(obj):
    """Keys, NLA strips or drivers on the object that aren't a track we keyed: someone's own animation."""
    data = obj.animation_data
    return data is not None and (data.action is not None or len(data.nla_tracks) > 0 or len(data.drivers) > 0)


def play_on_open(scene, fps):
    """A level imported and saved by an older add-on, opened now: plays its tracks from the level kept in the file, with no re-import (the
    owner, 2026-11-29: "everything must work on new versions on already saved .blends"). Left alone, and said so:
      - an object already keyed by this (its record is on it): nothing is keyed twice;
      - an object with keys, NLA strips or drivers of its own: that's someone's animation, never touched;
      - an object moved since the level's record was made (imported, or last exported): keying it from the record's place would put it
        back where it was.
    One log line says what was keyed and what was left alone. Returns (keyed, already, [own animation], [moved], [words])."""
    keyed, already, own, moved, words, longest = 0, 0, [], [], [], 0
    by_source = {}
    for obj in scene.objects:
        name = obj.get("avp_blender_plugin_source_text")
        if obj.type == 'MESH' and name and obj.get("avp_blender_plugin_pose_target") is None:
            by_source.setdefault(name, []).append(obj)
    for name, objects in sorted(by_source.items()):
        text = bpy.data.texts.get(name)
        if text is None:
            continue
        raw, tree, record = source_from_text(text)
        scale, placements = record.get("scale"), record.get("placements", {})
        nodes = {node.offset: node for node in walk_tree(tree)}
        budget = tm.TrackBudget()   # each level its own
        for obj in sorted(objects, key=lambda o: o.name):
            owner = track_owner(raw, nodes, obj)
            if owner is None:
                continue
            if obj.get(PROP):
                already += 1
                continue
            if _has_own_motion(obj):
                own.append(obj.name)
                continue
            rest = _saved_rest(placements, owner[0])
            if rest is None:
                continue
            # where it is now, from its own place, turn and size: matrix_basis, not matrix_world, which a file just opened hasn't worked
            # out yet (in load_post every matrix_world read as no move at all: measured 11-29 on an alpha.5 Genshd1). A parent or a
            # constraint puts it somewhere else than that, so it counts as moved too
            if (obj.parent is not None or len(obj.constraints) > 0
                    or any(abs(a - b) > 1e-5 for row_now, row_then in zip(obj.matrix_basis, rest) for a, b in zip(row_now, row_then))):
                moved.append(obj.name)
                continue
            end = _play(obj, raw, owner, rest, scale, fps, scene.frame_start, words, budget)
            if end is not None:
                keyed += 1
                longest = max(longest, end)
    if keyed:
        _set_scene_time(scene, fps, longest, words)
    if keyed or already or own or moved:
        log.info(f"Level tracks played on opening {bpy.path.basename(bpy.data.filepath)}: {keyed} keyed; {already} already keyed; "
                 f"{len(own)} with keys of their own, left alone ({', '.join(own) or 'none'}); {len(moved)} moved since the level was "
                 f"imported or exported, left alone ({', '.join(moved) or 'none'})")
    return keyed, already, own, moved, words


def opening_report(result):
    """The lines shown to him when a file opens (Vasquez's SHOULD 2 on 8a373eb: a changed frame rate was said only in the log): what was
    keyed and left alone, and every word play_on_open said (a frame rate set, a track not played). Empty when there is nothing new to say:
    a file whose tracks were all keyed before opens quietly."""
    keyed, already, own, moved, words = result
    if not (keyed or own or moved or words):
        return []
    lines = [f"Level tracks played on opening: {keyed} keyed, {already} already keyed"]
    if own:
        lines.append(f"Left alone, with keys of their own: {', '.join(own)}")
    if moved:
        lines.append(f"Left alone, moved since the level was imported or exported: {', '.join(moved)}")
    return lines + list(words)
