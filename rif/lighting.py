"""The light stored on the walls of a level.

The game does not work out the light of a level's walls while it runs. The
level's file holds a colour for every corner (the SHPVTINT chunk), and the
loader copies it into the shape. The game's original level editor worked those
colours out from the lamps, and this module does the same sum, so a level that
is opened and exported again comes close to the light it had.

The sum was read from the original editor's program and checked against the
colours stored in the game's own levels. For one corner and one lamp:

    nothing, when the corner is further away than the lamp's range
    brightness
      x the fade with distance    cos(distance / range x 90 degrees)
      x the fade in the cone      cos(angle / half the cone x 90 degrees)
      x the angle of the surface  cos(angle to the lamp), nothing behind it

The flags of a lamp say which of these count (see LIGHT_FLAG_ below). The lamps
add up. The level's general light is a floor under them and is not added. One
lamp gives a corner its own colour at most, however strong it is.

Units
=====

* positions and ranges: RIF millimetres (Blender metres x 1000)
* brightness: 16.16 fixed point, ``ONE_FIXED = 65536`` means 1.0
* colours: 0..255 per channel

Not modelled: shadows. A few lamps of the game's levels throw them.
"""
from __future__ import annotations

import math

from .types import blender_to_rif_axis, meters_to_rif

ONE_FIXED = 65536

# Packed SHPVTINT layout: bits 0..7 blue, 8..15 green, 16..23 red.
PRELIGHT_BLACK = 0x00000000
PRELIGHT_WHITE = 0x00FFFFFF

# --- Blender <-> engine light calibration ---------------------------------
#
# The two renderers disagree about both falloff and units, so the mapping has
# to be derived rather than guessed.
#
# Blender, for a surface facing a lamp of P watts at distance d:
#
#     irradiance = P / (4*pi*d^2)          (linear, 1.0 == white)
#
# The engine, from Kshape.c:2205-2243 with the vertex normal pointing at the
# light so the dot-product term is 1:
#
#     accumulation += MUL_FIXED(idot, colour_scale)      where
#     idot          = MUL_FIXED(brightness * (R - d) / R, ONE_FIXED)
#     colour_scale  = 255 * 257 = 65535
#     pixel         = accumulation >> 8
#
# With a white light at full colour that collapses to
#
#     pixel = brightness * (R - d) / R / 256
#
# so a pixel value of 255 needs `brightness * (R - d) / R = 65536`: the
# engine's brightness is the surface irradiance expressed as 65536 per unit.
# Setting that against Blender's irradiance gives the conversion, and the
# linear `(R - d) / R` term is left to the engine — forcing it to follow an
# inverse square as well would apply the falloff twice.
#
#     brightness = 65536 * P / (4*pi*r0^2)
#
# r0 is the distance at which the two scales are compared. It is THE exposure
# knob for the whole exporter, and it has to sit where Blender's wattages and
# the engine's 16-bit range overlap: `brightness` is clamped to 32767 because
# the engine shifts it left 16 and divides by the range, so a lamp whose
# (P / r0^2) is too large simply clips and stops responding to Power.
#
# `LightBright` is documented as "0->1 Fixed Point" (prototyp.h:772), so the
# engine's brightness is 16.16 fixed point where ONE_FIXED == 1.0 — the same
# scale as ONE_FIXED everywhere else. Retail Battle.RIF ships brightness 65536
# on its lights, confirming it. The earlier belief that the field is clamped
# to 32767 was wrong and made every exported light half as bright as it should
# be.
#
# The mapping from Blender watts was MEASURED rather than derived, because the
# engine's 16.16 shifts truncate at every step and hand-derivation is easy to
# get wrong. `scratch/probe_brightness.py` runs the real bake and gives, for a
# vertex whose normal faces the light:
#
#     pixel = brightness * (R - d) / R / one_unit
#
# where one unit of brightness (ONE_FIXED) is a whole 0-255 pixel step per
# unit of the linear ramp. Anchoring the intent the artist can reason about
#
#     500 W at 5 m  ->  128/255 (mid-grey)
#
# fixes the watts-to-brightness constant, and everything else follows
# proportionally:
#
#      125 W -> brightness  8192  -> ~32/255 at 5 m, dim but visible
#      250 W -> brightness 16384  -> ~64/255
#      500 W -> brightness 32768  -> ~128/255
#     1000 W -> brightness 65536  -> ONE_FIXED, the engine's own ceiling
#     2000 W -> clamped; lower Power or brighten via rif_range
#
# That is how the game lights moving things. The light stored on the walls
# (`bake_vertex_intensities`) is brighter for the same lamp: 500 W at 5 m, with
# the usual reach of 25 m, gives about 172/255 there.
#
# Power stays proportional up to ONE_FIXED. A darker level should lower
# BLENDER_REFERENCE_POWER_W rather than push Power up.
BLENDER_REFERENCE_POWER_W = 500.0
BLENDER_REFERENCE_DISTANCE_M = 5.0

# Brightness per watt per metre^2, derived from the MEASURED relation
# (`scratch/probe_brightness.py`):
#
#     pixel = brightness * (R - d) / R / PIXEL_DIVISOR,  PIXEL_DIVISOR ~= 364
#
# So mid-grey at the anchor needs brightness ~46600 there (46600 / 364 = 128):
#   brightness = K * P / d^2   =>   K = 46600 * 5^2 / 500
_PIXEL_DIVISOR = 364.0
_ANCHOR_PIXEL = 128.0

_WATTS_DISTANCE_TO_BRIGHTNESS = (
    (_ANCHOR_PIXEL * _PIXEL_DIVISOR) * (BLENDER_REFERENCE_DISTANCE_M ** 2)
    / BLENDER_REFERENCE_POWER_W)

# The strongest light an author can make: ONE_FIXED (1.0). The game itself takes
# more. 258 lights of its levels are stronger, up to 2.0, and a light opened
# from a level may keep the strength its file had.
BRIGHTNESS_CEILING = ONE_FIXED


# Falloff radius used when a light does not carry `rif_range`. The engine needs
# an explicit range because its falloff is linear and reaches zero there.
# Blender's own `shadow_soft_size` is NOT used for this: it defaults to 0.25 m
# and describes shadow softness, not reach — using it left rooms unlit.
DEFAULT_LIGHT_RANGE_MM = 25000


# The flags of a light (`engine_light_flags` in STDLIGHT) that the original
# level editor reads when it works out the light it stores on the walls.
LIGHT_FLAG_RANGE_COSINE = 0x001    # weaker with distance, along a cosine
LIGHT_FLAG_CONE_FADE = 0x002       # weaker towards the edge of its cone
LIGHT_FLAG_ALL_ROUND = 0x004       # shines all round; without it, in a cone
LIGHT_FLAG_NO_ANGLE = 0x080        # the angle of the surface does not count
LIGHT_FLAG_RANGE_LINEAR = 0x100    # weaker with distance, in a straight line
LIGHT_FLAG_SOFT_ANGLE = 0x200      # the game's own soft angle rule

# A light drawn in Blender has no flags. It gets the ones most lights of the
# shipped levels have: 0x7, without the cone for a point light.
LIGHT_FLAGS_POINT = LIGHT_FLAG_ALL_ROUND | LIGHT_FLAG_RANGE_COSINE
LIGHT_FLAGS_SPOT = LIGHT_FLAG_RANGE_COSINE | LIGHT_FLAG_CONE_FADE


def light_strength(flags, distance, light_range, cos_surface,
                   cos_cone=None, cone_half_angle=None):
    """Return how much of a light reaches a vertex, from 0 to 1 and above.

    The distance is the true one, and a light without the all-round flag
    shines in a cone only.

    flags           : the light's `engine_light_flags`
    distance        : from the light to the vertex
    light_range     : where the light ends, in the same unit
    cos_surface     : cosine of the angle between the vertex normal and the
                      direction to the light
    cos_cone        : cosine of the angle between the light's direction and the
                      direction to the vertex, or None for a light that has no
                      direction
    cone_half_angle : from the middle of the cone to its edge, in radians
    """
    if distance > light_range:
        return 0.0
    strength = 1.0
    if not flags & LIGHT_FLAG_ALL_ROUND and cos_cone is not None:
        if cos_cone < math.cos(cone_half_angle):
            return 0.0
        if flags & LIGHT_FLAG_CONE_FADE and cone_half_angle > 0.0:
            part = min(1.0, math.acos(min(1.0, cos_cone)) / cone_half_angle)
            strength *= math.cos(part * math.pi / 2.0)
    if flags & LIGHT_FLAG_RANGE_LINEAR:
        strength *= (light_range - distance) / light_range
    elif flags & LIGHT_FLAG_RANGE_COSINE:
        strength *= math.cos(distance / light_range * math.pi / 2.0)
    angle = 1.0 if flags & LIGHT_FLAG_NO_ANGLE else cos_surface
    if flags & LIGHT_FLAG_SOFT_ANGLE:
        angle = 0.125 if angle <= 0.0 else (1.0 + angle) / 2.0
    return max(0.0, angle * strength)


def bake_vertex_intensities(vertices, normals, lights,
                            base_colour: int = PRELIGHT_BLACK):
    """Work out the light stored on the vertices of one object.

    vertices : (x, y, z) positions in RIF millimetres, in the same space as
        the lights
    normals  : (x, y, z) unit normals, one per vertex and in the same order
    lights   : dicts, each with
            location        (x, y, z) in RIF millimetres
            colour          packed 0x00RRGGBB, default white
            brightness      16.16 fixed point, default ONE_FIXED (1.0)
            range           RIF millimetres, default 20000
            direction       optional (x, y, z) axis of the cone
            spot_cos_outer  with `direction`: the cosine of the cone's half
                            angle
            engine_flags    the flags it had in the file it was opened from.
                            Without them a light is taken as most lights of the
                            shipped levels are (`LIGHT_FLAGS_POINT`, or
                            `LIGHT_FLAGS_SPOT` when it has a direction)

    `base_colour` is the level's general light. A vertex never gets less than
    that, and the lights are not added to it: the larger of the two counts.

    Returns a list of packed 0x00RRGGBB ints, one per vertex.
    """
    base = ((base_colour >> 16) & 255, (base_colour >> 8) & 255,
            base_colour & 255)
    prepared = []
    for light in lights:
        colour = light.get("colour", PRELIGHT_WHITE)
        brightness = int(light.get("brightness", ONE_FIXED)) / ONE_FIXED
        light_range = int(light.get("range", 20000))
        if light_range <= 0 or brightness == 0 or colour == 0:
            continue
        direction = light.get("direction")
        flags = light.get("engine_flags")
        if flags is None:
            flags = (LIGHT_FLAGS_POINT if direction is None
                     else LIGHT_FLAGS_SPOT)
        half_angle = math.acos(max(-1.0, min(1.0, float(
            light.get("spot_cos_outer", 1.0)))))
        prepared.append((
            tuple(light.get("location", (0, 0, 0))),
            tuple((colour >> shift) & 255 for shift in (16, 8, 0)),
            brightness, light_range, int(flags), direction, half_angle))

    out = []
    for i, (vx, vy, vz) in enumerate(vertices):
        nx, ny, nz = normals[i] if i < len(normals) else (0.0, 0.0, 0.0)
        total = [0.0, 0.0, 0.0]
        for (lx, ly, lz), colour, brightness, light_range, flags, \
                direction, half_angle in prepared:
            dx, dy, dz = lx - vx, ly - vy, lz - vz
            distance = math.sqrt(dx * dx + dy * dy + dz * dz)
            if distance > light_range:
                continue
            length = distance or 1.0
            dx, dy, dz = dx / length, dy / length, dz / length
            cos_cone = None
            if direction is not None:
                cos_cone = -(dx * direction[0] + dy * direction[1]
                             + dz * direction[2])
            strength = min(1.0, brightness * light_strength(
                flags, distance, light_range, nx * dx + ny * dy + nz * dz,
                cos_cone, half_angle))
            if strength:
                for channel in range(3):
                    total[channel] += strength * colour[channel]
        red, green, blue = (min(255, int(max(total[channel], base[channel])))
                            for channel in range(3))
        out.append((red << 16) | (green << 8) | blue)
    return out


def location_to_rif(meters) -> tuple:
    """Convert a Blender world location in metres to RIF millimetres.

    Provided for callers holding positions already converted by the builder
    (`builder._make_stdlight` does its own conversion, so the operator passes
    Blender metres through untouched and only the baker uses this).
    """
    x, y, z = meters
    bx, by, bz = blender_to_rif_axis(x, y, z)
    return (meters_to_rif(bx), meters_to_rif(by), meters_to_rif(bz))


def direction_to_rif(direction) -> tuple:
    """Rotate a Blender direction vector into RIF space, keeping it unit length.

    Uses the same rotation as positions but without the metre scaling, since a
    direction carries no length. The result is normalised again so rounding
    cannot skew the cone test. Accepts either a plain (x, y, z) triple or a
    Blender vector, which exposes x/y/z attributes rather than unpacking.
    """
    if hasattr(direction, "x"):
        x, y, z = direction.x, direction.y, direction.z
    else:
        x, y, z = direction
    bx, by, bz = blender_to_rif_axis(x, y, z)
    length = (bx * bx + by * by + bz * bz) ** 0.5
    if length < 1e-12:
        return (0.0, 0.0, 0.0)
    return (bx / length, by / length, bz / length)


# The engine stores light angles in "spread" units where a full circle is
# 4096 (the same convention as its sine/cosine tables).
SPREAD_PER_CIRCLE = 4096.0


def angle_to_spread(radians: float) -> int:
    """Convert an opening angle in radians to the engine's spread units."""
    return int(round(float(radians) / (2.0 * math.pi) * SPREAD_PER_CIRCLE))


def energy_to_brightness(energy: float) -> int:
    """Convert a Blender light energy (1.0 == engine 1.0) to 16.16 fixed."""
    return max(0, int(round(float(energy) * ONE_FIXED)))


def power_to_brightness(watts: float, light_range_mm: int = None,
                        ceiling: int = BRIGHTNESS_CEILING) -> int:
    """Convert a Blender light's Power (watts) to engine 16.16 brightness.

    Brightness is 16.16 fixed point where ONE_FIXED is 1.0 (`prototyp.h:772`),
    and it behaves as `watts / distance^2` scaled by a constant chosen so that
    `BLENDER_REFERENCE_POWER_W` at `BLENDER_REFERENCE_DISTANCE_M` reads as
    mid-grey (see the calibration note above). The engine's own linear ramp
    supplies the distance falloff, so `light_range_mm` is accepted for
    signature stability but does not enter the value.

    The result is clamped to `ceiling`: `BRIGHTNESS_CEILING` (ONE_FIXED, i.e.
    1.0) unless the light came from a level that had it stronger.
    """
    watts = float(watts or 0.0)
    if watts <= 0.0:
        return 0
    distance = float(BLENDER_REFERENCE_DISTANCE_M or 1.0)
    value = _WATTS_DISTANCE_TO_BRIGHTNESS * watts / (distance * distance)
    return max(0, min(int(round(value)), ceiling))


def effective_brightness(watts: float, light_range_mm: int,
                         ceiling: int = BRIGHTNESS_CEILING) -> int:
    """Return the brightness stored in STDLIGHT, clamped to the ceiling.

    Kept separate from `power_to_brightness` so callers (and the calibration
    tool) can tell a light that is merely bright from one that had to be
    clamped.
    """
    return power_to_brightness(watts, light_range_mm, ceiling)


def world_ambient_colour(world_colour, world_strength) -> int:
    """Pack Blender's World color and strength into 0x00RRGGBB ambient.

    `world_colour` is the linear (r, g, b) triple from World > Color and
    `world_strength` the World > Strength multiplier. Their product is the
    level's general light: no vertex gets less than this.
    """
    strength = float(world_strength)
    out = 0
    for value in world_colour:
        channel = float(value) * strength
        channel = max(0.0, min(1.0, channel))
        out = (out << 8) | int(round(channel * 255.0))
    return out


def world_ambient_level(world_colour, world_strength, maximum: int = 255) -> int:
    """Ambience value for the LIGHTSET AMBIENCE chunk, from the same inputs.

    AMBIENCE is a single 0..255 scalar: Objsetup.cpp:3469 copies it into
    GlobalAmbience and VDB_Ambience, and the D3D paths clamp dynamic objects
    against GlobalAmbience. Static geometry does not read it — it starts from
    the SHPVTINT colour instead — so the two should be kept consistent.
    """
    packed = world_ambient_colour(world_colour, world_strength)
    luminance = (0.2126 * ((packed >> 16) & 255)
                 + 0.7152 * ((packed >> 8) & 255)
                 + 0.0722 * (packed & 255))
    return max(0, min(maximum, int(round(luminance))))


def colour_to_packed(rgb) -> int:
    """Convert a linear 0..1 or 0..255 RGB triple to packed 0x00RRGGBB."""
    out = 0
    for value in rgb:
        channel = value * 255.0 if value <= 1.0 else value
        channel = max(0, min(255, int(round(channel))))
        out = (out << 8) | channel
    return out


# Blender's "Temperature" is a blackbody colour in Kelvin; 6500 K is the
# neutral default. This is the standard Tanner Helland approximation, which
# agrees with Blender's own blackbody table to within a couple of percent
# over 1000-40000 K — close enough for a 1999 renderer with 8-bit colour.
_NEUTRAL_KELVIN = 6500.0


def kelvin_rgb(kelvin: float) -> tuple:
    """Return a normalised (r, g, b) blackbody colour for a temperature."""
    temperature = max(1000.0, min(40000.0, float(kelvin))) / 100.0
    if temperature <= 66.0:
        red = 255.0
        green = 99.4708025861 * math.log(temperature) - 161.1195681661
    else:
        red = 329.698727446 * ((temperature - 60.0) ** -0.1332047592)
        green = 288.1221695283 * ((temperature - 60.0) ** -0.0755148492)
    if temperature >= 66.0:
        blue = 255.0
    elif temperature <= 19.0:
        blue = 0.0
    else:
        blue = 138.5177312231 * math.log(temperature - 10.0) - 305.0447927307
    return (max(0.0, min(1.0, red / 255.0)),
            max(0.0, min(1.0, green / 255.0)),
            max(0.0, min(1.0, blue / 255.0)))


def temperature_tint(kelvin: float) -> tuple:
    """Return the colour multiplier for a temperature, 1.0 at 6500 K.

    Normalising by the neutral temperature keeps a light at the default
    setting unchanged, so enabling Temperature only adds a cast — it never
    silently rescales brightness.
    """
    r, g, b = kelvin_rgb(kelvin)
    nr, ng, nb = kelvin_rgb(_NEUTRAL_KELVIN)
    return (r / nr if nr else 1.0,
            g / ng if ng else 1.0,
            b / nb if nb else 1.0)


def light_colour(rgb, temperature=None, use_temperature=False) -> tuple:
    """Return the final (r, g, b) for a Blender light, in 0..1.

    Blender's viewport tints a lamp by its Temperature when Use Temperature is
    on, and 6500 K is neutral. The output has to stay in 0..1 because
    `colour_to_packed` expands anything up to 1.0 into 0..255, so the product
    is normalised by its own maximum instead of clipping — otherwise a warm
    tint would dim the light rather than colour it.
    """
    colour = tuple(float(v) for v in rgb)
    if use_temperature and temperature:
        tint = temperature_tint(temperature)
        colour = tuple(c * t for c, t in zip(colour, tint))
    peak = max(colour) if colour else 0.0
    if peak > 1.0:
        colour = tuple(c / peak for c in colour)
    return tuple(max(0.0, min(1.0, c)) for c in colour)

