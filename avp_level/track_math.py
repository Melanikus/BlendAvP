# SPDX-License-Identifier: GPL-3.0-or-later

"""The game's track (OBJTRAK2) math, in plain Python, and the fitter that writes the fewest sections that match a motion.

Everything here mirrors the game's own code at avpx 0de2af86, which is the same code Rebellion's AvP_Classic.exe runs (its track setup
FUN_004aac40, preprocess FUN_004ebec0, per-frame FUN_004eb630, spline FUN_004eae70; the team's design note blendavp-tracks-design.md):

- A track is a list of SECTIONS. Each has two turns (quaternions), a pivot that moves from pivot_start to pivot_end, the object's offset
  from the pivot, and how long it takes, in 16.16 fixed-point seconds (65536 is one second).
- LINEAR (the usual way): within a section the pivot moves in a straight line at constant speed, and the turn is a SLERP at constant
  angular speed that always goes THE SHORT WAY (track.cpp:459-468 negates the end when the two disagree in sign). So one section can turn
  less than 180 degrees, and nothing eases in or out inside a section. The object sits at pivot + turn x offset (track.cpp:355-380).
- SMOOTH (flag 0x8, and only with 3 or more sections, object_setup.cpp:345): the place is a uniform Catmull-Rom spline through the
  sections' pivot starts (the offset is ignored), and the turn is squad (track.cpp:597-717).
- The file stores each quaternion as x, y, z, w; the game uses its conjugate (object_setup.cpp:293-300), as it does for an object's own
  turn, and the importer turns both the same way (geometry.quat_to_mat). Linear slerp gives the same turn either way; squad is done here
  on the game's conjugates, exactly as the game does, and turned back.

Quaternions here are (w, x, y, z) tuples of floats, in the FILE's sense. Places are (x, y, z) in game units (millimetres).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

FIXED = 65536                 # one second, and one, in the game's 16.16 numbers
SHORTEST_SECTION = 65         # chunk_object.cpp (AvPx refuses shorter; Rebellion's game hangs on 0)
MOST_SECTIONS = 5825          # one 1 MiB pool block of 180-byte sections (mempool.cpp); more crashes Rebellion's game
# HOW LONG A TRACK MAY BE, here (Vasquez's MEDIUM on 8a373eb, 2026-11-29): a track is sampled at every frame of its length, at import and
# on every .blend opened, and a level's section time is any int32 (32,767 s). One such section took about 2 minutes and 0.8 GB; 4,096 of
# them never finish, so a crafted level would hang Blender as it opens. MEASURED 11-29 over the 663 stock tracks: the longest but two is
# 54 s (Genshd1 radar01/02), the 99th percentile 40 s, the median 3 s; two outliers, Temple_M distant (20,008.5 s) and Furyall outsideA
# (5,000.7 s), are not played here, in words, and their bytes are written back as they are. The stock level with the most played seconds
# is Area52, 402 s. So a track may last 600 s, and a level's played tracks 1,200 s in all: opening is then a few seconds at worst
MOST_TRACK_SECONDS = 600
MOST_LEVEL_TRACK_SECONDS = 1200
# The most frames a second a track is keyed or written at: the import's own top rate (operator.py's FPS, 1 to 120). A track is written from
# a scene's frames, one by one between keys, and Blender takes a rate up to 32,767 with a base down to 0.00001 (3.28e9 a second: Vasquez,
# measured on 1959c98), so the seconds above bound the frames only with the rate bounded too: then a track is at most 72,000 frames
MOST_FPS = 120
# Degrees a section may turn: under the game's 180 (it always turns the short way). Rebellion's own tracks turn up to that: of the 1,312
# sections in the 663 stock tracks, 196 turn over 120, 48 over 175, the largest under 180 is 179.829 (Vaults HDRSWCH) and two are exactly
# 180 (measured 2026-11-29 with track_import.game_track). At 120, a re-fitted stock track came back split (Genshd1 RAMP-01AB's 173.15).
# Past the limit's own margin, the direction is held by the in-between samples every fit checks (and Export keeps one at least every 60
# degrees of turn), so a section can't take the long way round unseen
MOST_TURN_IN_A_SECTION = 179.9
FLAG_LOOP = 0x1
FLAG_PLAYING_AT_START = 0x2
FLAG_BACK_AND_FORTH = 0x4
FLAG_SMOOTH = 0x8
TICK_FLAGS = FLAG_LOOP | FLAG_PLAYING_AT_START | FLAG_BACK_AND_FORTH | FLAG_SMOOTH
# A track WITHOUT this bit holds its turns in an older form: the game's reader rewrites both turns of every section, then sets it
# (avpx 0de2af86 win95/chunk_object.cpp:1045-1062; Open Inteng's UpgradeOldTrack does the same). Every stock track has it (663 of 663), and
# every track written here gets it, so the game reads the turns exactly as written.
FLAG_QUAT_SORTED = 0x80000000
TOLERANCE_MM = 1.0            # the owner's "fewest that match": every frame within 1 mm ...
TOLERANCE_DEGREES = 0.1       # ... and 0.1 degree of what Blender shows


# ---- quaternions (w, x, y, z)

def qdot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]


def qneg(q):
    return (-q[0], -q[1], -q[2], -q[3])


def qconj(q):
    return (q[0], -q[1], -q[2], -q[3])


def qnormal(q):
    length = math.sqrt(qdot(q, q))
    if length == 0:
        raise ValueError("A turn of no length")
    return (q[0] / length, q[1] / length, q[2] / length, q[3] / length)


def qmul(a, b):
    """The Hamilton product, as the game's MulQuat (hmodel.cpp:2566)."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + bw * ax + ay * bz - az * by,
            aw * by + bw * ay + az * bx - ax * bz,
            aw * bz + bw * az + ax * by - ay * bx)


def rotate(q, v):
    """v turned by q, as the matrix geometry.quat_to_mat makes from the same quaternion."""
    w, x, y, z = q
    vx, vy, vz = v
    return ((1 - 2 * (y * y + z * z)) * vx + 2 * (x * y - w * z) * vy + 2 * (x * z + w * y) * vz,
            2 * (x * y + w * z) * vx + (1 - 2 * (x * x + z * z)) * vy + 2 * (y * z - w * x) * vz,
            2 * (x * z - w * y) * vx + 2 * (y * z + w * x) * vy + (1 - 2 * (x * x + y * y)) * vz)


def quat_from_file(xyzw):
    x, y, z, w = xyzw
    return (w, x, y, z)


def upgrade_old_turn(xyzw):
    """An old-form turn (a track without FLAG_QUAT_SORTED) in today's form, as the game's reader makes it (chunk_object.cpp:1048-1052)."""
    x, y, z, w = xyzw
    return (-w, x, y, -z)


def quat_to_file(q):
    w, x, y, z = q
    return (x, y, z, w)


def quat_from_matrix(m):
    """The unit quaternion of a 3x3 rotation (rows), the inverse of rotate()/quat_to_mat."""
    trace = m[0][0] + m[1][1] + m[2][2]
    if trace > 0:
        s = math.sqrt(trace + 1.0) * 2
        q = (0.25 * s, (m[2][1] - m[1][2]) / s, (m[0][2] - m[2][0]) / s, (m[1][0] - m[0][1]) / s)
    elif m[0][0] > m[1][1] and m[0][0] > m[2][2]:
        s = math.sqrt(1.0 + m[0][0] - m[1][1] - m[2][2]) * 2
        q = ((m[2][1] - m[1][2]) / s, 0.25 * s, (m[0][1] + m[1][0]) / s, (m[0][2] + m[2][0]) / s)
    elif m[1][1] > m[2][2]:
        s = math.sqrt(1.0 + m[1][1] - m[0][0] - m[2][2]) * 2
        q = ((m[0][2] - m[2][0]) / s, (m[0][1] + m[1][0]) / s, 0.25 * s, (m[1][2] + m[2][1]) / s)
    else:
        s = math.sqrt(1.0 + m[2][2] - m[0][0] - m[1][1]) * 2
        q = ((m[1][0] - m[0][1]) / s, (m[0][2] + m[2][0]) / s, (m[1][2] + m[2][1]) / s, 0.25 * s)
    return qnormal(q)


def angle_degrees(a, b):
    """How far apart two turns are, the short way, in degrees."""
    d = abs(qdot(qnormal(a), qnormal(b)))
    return math.degrees(2 * math.acos(min(1.0, d)))


def _slerp_weights(cosine, t):
    if cosine >= 65500 / FIXED:   # BasicSlerp's own threshold (track.cpp): close turns are blended in a straight line
        return 1 - t, t
    omega = math.acos(max(-1.0, min(1.0, cosine)))
    sine = math.sin(omega)
    return math.sin((1 - t) * omega) / sine, math.sin(t * omega) / sine


def game_slerp(a, b, t):
    """A section's turn at t (0..1): the short way, at constant angular speed (TrackSlerp and its preprocess, track.cpp:69-131, 459-492)."""
    t = min(1.0, max(0.0, t))
    if qdot(a, b) < 0:
        b = qneg(b)
    cosine = qdot(a, b)
    if cosine >= 1.0:   # the same turn: the game keeps omega 0 and blends straight
        p, q = 1 - t, t
    else:
        omega = math.acos(cosine)
        sine = math.sin(omega)
        p, q = (math.sin((1 - t) * omega) / sine, math.sin(t * omega) / sine) if sine else (1 - t, t)
    return qnormal(tuple(p * a[i] + q * b[i] for i in range(4)))


def basic_slerp(a, b, t):
    """The game's BasicSlerp (track.cpp:721-760), the one squad uses: the short way, and a straight blend when the two are very close."""
    t = min(1.0, max(0.0, t))
    if qdot(a, b) <= 0:
        b = qneg(b)
    p, q = _slerp_weights(qdot(a, b), t)
    return qnormal(tuple(p * a[i] + q * b[i] for i in range(4)))


def _qlog(q):
    """LnQuat (track.cpp): a unit quaternion's logarithm, purely imaginary."""
    w, x, y, z = q
    if x == 0 and y == 0 and z == 0:
        return (0.0, 0.0, 0.0, 0.0)
    theta = math.acos(max(-1.0, min(1.0, w)))
    m = math.sqrt(x * x + y * y + z * z)
    return (0.0, x / m * theta, y / m * theta, z / m * theta)


def _qexp(q):
    """ExpPurelyImaginaryQuat (track.cpp)."""
    _, x, y, z = q
    m = math.sqrt(x * x + y * y + z * z)
    if m == 0:
        return (1.0, 0.0, 0.0, 0.0)
    s = math.sin(m)
    return qnormal((math.cos(m), x / m * s, y / m * s, z / m * s))


def _control(q0, q1, q2):
    """MakeControlQuat (track.cpp): q1 x exp(-(ln(q1^-1 q2) + ln(q1^-1 q0)) / 4)."""
    a = qconj(q1)
    b, c = _qlog(qnormal(qmul(a, q2))), _qlog(qnormal(qmul(a, q0)))
    return qnormal(qmul(q1, _qexp((0.0, -(b[1] + c[1]) / 4, -(b[2] + c[2]) / 4, -(b[3] + c[3]) / 4))))


def catmull_rom(p0, p1, p2, p3, u):
    """SmoothTrackPosition (track.cpp:686-703): the uniform Catmull-Rom from p1 (u 0) to p2 (u 1)."""
    out = []
    for i in range(3):
        a = -p0[i] + 3 * p1[i] - 3 * p2[i] + p3[i]
        b = 2 * p0[i] - 5 * p1[i] + 4 * p2[i] - p3[i]
        c = -p0[i] + p2[i]
        out.append((a * u ** 3 + b * u ** 2 + c * u) / 2 + p1[i])
    return tuple(out)


# ---- tracks

@dataclass
class Section:
    quat_start: tuple
    quat_end: tuple
    pivot_start: tuple
    pivot_end: tuple
    offset: tuple
    time: int


@dataclass
class Track:
    sections: list
    flags: int = 0
    timer_start: int = 0
    note: str = ""   # why the fitter wrote it as it did, when that isn't what was asked (said in the export report)
    _smooth: list = field(default=None, repr=False, compare=False)

    @property
    def smooth(self):
        return bool(self.flags & FLAG_SMOOTH) and len(self.sections) >= 3

    def total_time(self):
        return sum(section.time for section in self.sections)


def section_pose(section, u):
    """A LINEAR section's (place, turn) at u (0..1)."""
    turn = game_slerp(section.quat_start, section.quat_end, u)
    pivot = tuple(section.pivot_start[i] + (section.pivot_end[i] - section.pivot_start[i]) * u for i in range(3))
    turned = rotate(turn, section.offset)
    return tuple(pivot[i] + turned[i] for i in range(3)), turn


def _prepare_smooth(track):
    """Preprocess_Smooth_Track_Controller (track.cpp:597-679), on the game's conjugate turns."""
    sections = track.sections
    n = len(sections)
    starts = [qconj(s.quat_start) for s in sections]
    ends = [qconj(s.quat_end) for s in sections]
    ps = [s.pivot_start for s in sections]
    pe = [s.pivot_end for s in sections]
    prepared = []
    for i in range(n):
        if i == 0:
            prev, p = starts[0], (ps[0], ps[0], ps[1], ps[2])
        elif i == n - 1:
            prev, p = starts[i - 1], (ps[i - 1], ps[i], pe[i], pe[i])
        elif i == n - 2:
            prev, p = starts[i - 1], (ps[i - 1], ps[i], ps[i + 1], pe[i + 1])
        else:
            prev, p = starts[i - 1], (ps[i - 1], ps[i], ps[i + 1], ps[i + 2])
        prepared.append([prev, p])
    controls = []
    for i in range(n):
        prev = prepared[i][0]
        if qdot(prev, starts[i]) < 0:
            starts[i] = qneg(starts[i])
        if qdot(starts[i], ends[i]) < 0:
            ends[i] = qneg(ends[i])
        controls.append(_control(prev, starts[i], ends[i]))
    result = []
    for i in range(n):
        end_control = controls[i + 1] if i < n - 1 else ends[i]
        result.append((prepared[i][1], starts[i], ends[i], controls[i], end_control))
    return result


def _smooth_pose(prepared, i, u):
    p, start, end, start_control, end_control = prepared[i]
    q1 = basic_slerp(start, end, u)
    q2 = basic_slerp(start_control, end_control, u)
    q3 = basic_slerp(q1, q2, min(1.0, max(0.0, 2 * u * (1 - u))))
    return catmull_rom(*p, u), qconj(q3)


def track_pose(track, time):
    """The object's (place, turn) at `time` (16.16 seconds from the track's start), played once forwards, as the game plays it."""
    if not track.sections:
        raise ValueError("A track needs at least one section")
    time = max(0, min(time, track.total_time()))
    start = 0
    for i, section in enumerate(track.sections):
        if time <= start + section.time or i == len(track.sections) - 1:
            u = (time - start) / section.time
            if track.smooth:
                if track._smooth is None:
                    track._smooth = _prepare_smooth(track)
                return _smooth_pose(track._smooth, i, u)
            return section_pose(section, u)
        start += section.time
    raise AssertionError("unreachable")


# ---- the fitter

def _continuous(turns):
    """The same turns, each sign chosen to agree with the one before, so a section between two of them goes the way Blender went."""
    out = [turns[0]]
    for turn in turns[1:]:
        out.append(qneg(turn) if qdot(out[-1], turn) < 0 else turn)
    return out


ZERO = (0.0, 0.0, 0.0)


def _linear_section(samples, i, j, offset=ZERO):
    """A linear section from sample i to sample j. With an offset the object sits `offset` from a pivot (turned with it), as the game's
    own tracks often do (a door round its hinge): the pivot is the place less the turned offset, so an arc round a still pivot is one section."""
    (ti, pi, qi), (tj, pj, qj) = samples[i], samples[j]
    oi, oj = rotate(qi, offset), rotate(qj, offset)
    return Section(quat_start=qi, quat_end=qj, pivot_start=tuple(pi[a] - oi[a] for a in range(3)),
                   pivot_end=tuple(pj[a] - oj[a] for a in range(3)), offset=tuple(float(v) for v in offset), time=tj - ti)


def _linear_fits(samples, i, j, millimetres, degrees, offset=ZERO):
    # (a millionth of a degree over is still the limit: a turn of exactly 120 measures 120.0000001 in floats)
    if angle_degrees(samples[i][2], samples[j][2]) > MOST_TURN_IN_A_SECTION + 1e-6:
        return False
    section = _linear_section(samples, i, j, offset)
    t0 = samples[i][0]
    for k in range(i + 1, j):
        place, turn = section_pose(section, (samples[k][0] - t0) / section.time)
        if math.dist(place, samples[k][1]) > millimetres or angle_degrees(turn, samples[k][2]) > degrees:
            return False
    return True


def _smooth_track(samples, knots, flags):
    sections = [_linear_section(samples, knots[k], knots[k + 1]) for k in range(len(knots) - 1)]
    return Track(sections=sections, flags=flags | FLAG_SMOOTH)


def _worst(track, samples, millimetres, degrees):
    """The sample the track misses by the most (as a share of the tolerance), and by how much; 0 if every sample is within."""
    worst, where = 0.0, None
    t0 = samples[0][0]
    for k, (time, place, turn) in enumerate(samples):
        got_place, got_turn = track_pose(track, time - t0)
        miss = max(math.dist(got_place, place) / millimetres, angle_degrees(got_turn, turn) / degrees)
        if miss > worst:
            worst, where = miss, k
    return worst, where


def _fit_linear(samples, last, flags, millimetres, degrees, offset=ZERO):
    """The longest linear section from each sample that still fits: gallop out, then halve back."""
    boundaries = [0]
    i = 0
    while i < last:
        good, step = i + 1, 1
        while good + step <= last and _linear_fits(samples, i, good + step, millimetres, degrees, offset):
            good += step
            step *= 2
        bad = min(good + step, last + 1)
        while bad - good > 1:
            middle = (good + bad) // 2
            if _linear_fits(samples, i, middle, millimetres, degrees, offset):
                good = middle
            else:
                bad = middle
        boundaries.append(good)
        i = good
    return Track(sections=[_linear_section(samples, boundaries[k], boundaries[k + 1], offset) for k in range(len(boundaries) - 1)],
                 flags=flags & ~FLAG_SMOOTH)


def fit(samples, smooth=False, flags=0, millimetres=TOLERANCE_MM, degrees=TOLERANCE_DEGREES, most_sections=MOST_SECTIONS, hint=None,
        offset=ZERO):
    """The fewest sections whose play, by the game's own interpolation, stays within the tolerance of every sample.

    samples: (time in 16.16 seconds, place, turn) at every frame of the motion, times rising. Sections start and end on samples, so the
    times add up exactly. LINEAR: the longest section from each sample that still fits (galloping, then halving), turns under
    MOST_TURN_IN_A_SECTION. SMOOTH: knots are added where the game's spline misses most, then any knot it can do without is taken out.
    Refused (ValueError) above most_sections, or if a section would be shorter than the game allows.
    """
    if len(samples) < 2:
        raise ValueError("A track needs a start and an end")
    if any(samples[k + 1][0] <= samples[k][0] for k in range(len(samples) - 1)):
        raise ValueError("A track's times must rise")
    turns = _continuous([qnormal(turn) for _, _, turn in samples])
    samples = [(time, tuple(float(c) for c in place), turn) for (time, place, _), turn in zip(samples, turns)]
    last = len(samples) - 1
    # linear sections keep the object's offset from its pivot (a track from the level keeps its own); the game's smooth spline ignores
    # any offset (track.cpp:686-703), so a smooth track is fitted on the places themselves
    track = _fit_linear(samples, last, flags, millimetres, degrees, offset)
    if smooth and last >= 3:
        # The game's spline passes through every knot, but halves the speed at the first and last (it repeats the end pivot, track.cpp:
        # 610-627), so a steady motion needs dense knots at its ends. Start from the track's own knots (the hint: an unchanged smooth track
        # comes back as it was), add a knot where the spline misses most, then take out every knot it can do without.
        knots = sorted({k for k in (hint or ()) if 0 <= k <= last} | {0, last})
        while len(knots) < 4:
            gaps = [(knots[n + 1] - knots[n], n) for n in range(len(knots) - 1)]
            width, n = max(gaps)
            if width < 2:
                break
            knots = sorted(set(knots) | {knots[n] + width // 2})
        if len(knots) >= 4:
            for _ in range(last + 1):
                worst, where = _worst(_smooth_track(samples, knots, flags), samples, millimetres, degrees)
                if worst <= 1.0 or where is None or where in knots:
                    break
                knots = sorted(set(knots) | {where})
            for knot in list(knots[1:-1]):
                if len(knots) <= 4:
                    break
                trial = [k for k in knots if k != knot]
                if _worst(_smooth_track(samples, trial, flags), samples, millimetres, degrees)[0] <= 1.0:
                    knots = trial
            candidate = _smooth_track(samples, knots, flags)
            if _worst(candidate, samples, millimetres, degrees)[0] <= 1.0 and len(candidate.sections) <= len(track.sections):
                track = candidate
            else:
                track.note = (f"was smooth; the game's smooth spline needs {len(candidate.sections)} sections for this motion, linear "
                              f"{len(track.sections)}, so it is written linear")
        else:
            track.note = "was smooth; under 4 samples the game plays it linear, so it is written linear"
    if len(track.sections) > most_sections:
        raise ValueError(f"This motion needs {len(track.sections)} sections; the game holds at most {most_sections} in a track")
    if any(section.time < SHORTEST_SECTION for section in track.sections):
        raise ValueError(f"A section would take under {SHORTEST_SECTION} sixty-five-thousandths of a second, shorter than the game allows")
    return track


def blender_lerp(a, b, t):
    """How Blender plays two LINEAR quaternion keys: each of the four numbers in a straight line, then made a unit turn (not a slerp)."""
    return qnormal(tuple(a[i] + (b[i] - a[i]) * t for i in range(4)))


def choose_keys(times, places, turns, required=(), units_per_mm=1.0, millimetres=TOLERANCE_MM, degrees=TOLERANCE_DEGREES):
    """The frames to key so that Blender's LINEAR keys (places in a straight line, turns as blender_lerp) stay within the tolerance of a
    motion sampled at every frame. `required` frames are always keyed (a track's own section boundaries, the natural places to edit);
    between them, the longest stretch that still fits, as fit() does. Places in Blender units, `units_per_mm` of them to a millimetre.
    Returns the indices to key, and the turns with each sign chosen to agree with the one before (Blender lerps the four numbers, so a
    sign flip between two keys would go the long way round)."""
    turns = _continuous([qnormal(turn) for turn in turns])
    last = len(times) - 1
    limit = millimetres * units_per_mm

    def fits(i, j):
        span = times[j] - times[i]
        for k in range(i + 1, j):
            t = (times[k] - times[i]) / span
            place = tuple(places[i][a] + (places[j][a] - places[i][a]) * t for a in range(3))
            if math.dist(place, places[k]) > limit or angle_degrees(blender_lerp(turns[i], turns[j], t), turns[k]) > degrees:
                return False
        return True

    stops = sorted({0, last} | {k for k in required if 0 <= k <= last})
    keys = [0]
    for start, stop in zip(stops, stops[1:]):
        i = start
        while i < stop:
            good, step = i + 1, 1
            while good + step <= stop and fits(i, good + step):
                good += step
                step *= 2
            bad = min(good + step, stop + 1)
            while bad - good > 1:
                middle = (good + bad) // 2
                if fits(i, middle):
                    good = middle
                else:
                    bad = middle
            keys.append(good)
            i = good
    return keys, turns


def check_length(track):
    """ValueError, in words, for a track longer than a track may be here (MOST_TRACK_SECONDS). Its sections' times are summed, nothing
    sampled, so a hostile length costs nothing to refuse."""
    total = track.total_time()
    if total > MOST_TRACK_SECONDS * FIXED:
        raise ValueError(f"it lasts {total / FIXED:.0f} s, more than the {MOST_TRACK_SECONDS} s a track is played here")


class TrackBudget:
    """The seconds of track one level may still play (MOST_LEVEL_TRACK_SECONDS in all): take() says whether a track of that length fits,
    and takes it when it does."""

    def __init__(self, seconds=MOST_LEVEL_TRACK_SECONDS):
        self.left = seconds

    def take(self, total_time):
        seconds = total_time / FIXED
        if seconds > self.left:
            return False
        self.left -= seconds
        return True


def track_samples(track, fps):
    """(time, place, turn) at every frame of a track played once, for drawing it in Blender and for checking. Refused first (check_length)
    for a track longer than one may be here, so no caller can sample an unbounded length."""
    check_length(track)
    total = track.total_time()
    frames = int(math.floor(total * fps / FIXED))
    times = [int(round(k * FIXED / fps)) for k in range(frames + 1)]
    if times[-1] != total:
        times.append(total)
    return [(time,) + track_pose(track, time) for time in times]
