"""Vertex lighting bake and spot-cone tests."""

import math

from tests.tests_functions_library import (
    _clear_scene,
    _cubes_at,
    _ensure_module_stub_properties,
    _ensure_trigger_properties,
    _find_chunk,
    _make_cube,
    _read_i32,
    _read_u32,
    bpy,
    build_rif_level,
    load_operators,
    load_package_module,
    rif_lighting,
    test,
)


@test(order=52)
def test_bake_no_lights_passes_base_through():
    """With no lights the base colour is returned unchanged."""
    for base in (0x00000000, 0x00FFFFFF, 0x00204060):
        out = rif_lighting.bake_vertex_intensities(
            [(100, -200, 300)], [(0.0, 0.0, 1.0)], [], base_colour=base)
        assert out == [base], hex(out[0])


@test(order=53)
def test_bake_falloff_is_monotonic():
    """A vertex further from the light is never brighter."""
    lights = [{"location": (0, 0, 0), "colour": 0xFFFFFF,
               "brightness": rif_lighting.ONE_FIXED, "range": 20000}]
    values = [
        rif_lighting.bake_vertex_intensities(
            [(d, 0, 0)], [(-1.0, 0.0, 0.0)], lights, base_colour=0)[0]
        for d in (500, 2000, 5000, 10000, 19000)
    ]
    assert all(values[i] >= values[i + 1] for i in range(len(values) - 1)), \
        [hex(v) for v in values]


@test(order=54)
def test_bake_out_of_range_contributes_nothing():
    """A light beyond its own range leaves only the base colour."""
    lights = [{"location": (100000, 0, 0), "range": 1000,
               "brightness": rif_lighting.ONE_FIXED, "colour": 0xFFFFFF}]
    out = rif_lighting.bake_vertex_intensities(
        [(0, 0, 0)], [(1.0, 0.0, 0.0)], lights, base_colour=0x00000000)
    assert out == [0], hex(out[0])


@test(order=55)
def test_bake_facing_vertex_beats_facing_away():
    """Normals pointing at the light receive more light than those away."""
    lights = [{"location": (0, 0, 0), "range": 20000,
               "brightness": rif_lighting.ONE_FIXED, "colour": 0xFFFFFF}]
    facing = rif_lighting.bake_vertex_intensities(
        [(5000, 0, 0)], [(-1.0, 0.0, 0.0)], lights, base_colour=0)[0]
    away = rif_lighting.bake_vertex_intensities(
        [(5000, 0, 0)], [(1.0, 0.0, 0.0)], lights, base_colour=0)[0]
    assert facing > away, (hex(facing), hex(away))


@test(order=57)
def test_level_writes_baked_intensities_verbatim():
    """object_intensities reach SHPVTINT byte-for-byte."""
    obj = _make_cube()
    num_verts = len(obj.data.vertices)
    baked = [0x00112233 + i for i in range(num_verts)]
    data = build_rif_level([obj], "lvl", include_prelight=True,
                           object_intensities=[baked])
    idx, size = _find_chunk(data, "SHPVTINT")
    assert idx > 0, "SHPVTINT missing"
    count = _read_i32(data, idx + 12 + 12)
    assert count == num_verts, f"count {count} != {num_verts}"
    written = [_read_u32(data, idx + 12 + 16 + 4 * i) for i in range(count)]
    assert written == baked, (written[:4], baked[:4])


@test(order=62)
def test_bake_spot_cone_limits_the_light():
    """A spot lights only inside its cone; the engine has no cone code."""
    half = 0.5236 / 2                      # 30 degrees full angle
    spot = {
        "location": (0, 0, 0), "colour": 0xFFFFFF,
        "brightness": rif_lighting.power_to_brightness(1000.0),
        "range": 25000, "direction": (0.0, 0.0, 1.0),
        "spot_cos_outer": math.cos(half),
    }
    # Directly ahead (inside the cone) versus straight behind (outside it).
    inside = rif_lighting.bake_vertex_intensities(
        [(0, 0, 1000)], [(0.0, 0.0, -1.0)], [spot], base_colour=0)[0]
    outside = rif_lighting.bake_vertex_intensities(
        [(0, 0, -1000)], [(0.0, 0.0, 1.0)], [spot], base_colour=0)[0]
    assert inside > 0, "the cone centre must be lit"
    assert outside == 0, f"outside the cone got {hex(outside)}"

    # An omni light at the same spot does reach the point behind it.
    omni = {k: v for k, v in spot.items()
            if k not in ("direction", "spot_cos_outer")}
    behind_omni = rif_lighting.bake_vertex_intensities(
        [(0, 0, -1000)], [(0.0, 0.0, 1.0)], [omni], base_colour=0)[0]
    assert behind_omni > 0, "an omni light should still reach behind itself"


def _near(got, want):
    """True when two strengths are the same to a thousandth."""
    return abs(got - want) < 1e-3


@test(order=260)
def test_light_fades_with_distance_as_its_flags_say():
    """Half way to its range: cosine 0.707, straight line 0.5, no flag 1."""
    strength = rif_lighting.light_strength
    all_round = rif_lighting.LIGHT_FLAG_ALL_ROUND
    cosine = strength(all_round | rif_lighting.LIGHT_FLAG_RANGE_COSINE,
                      500.0, 1000.0, 1.0)
    linear = strength(all_round | rif_lighting.LIGHT_FLAG_RANGE_LINEAR,
                      500.0, 1000.0, 1.0)
    plain = strength(all_round, 500.0, 1000.0, 1.0)
    assert _near(cosine, math.cos(math.pi / 4)), cosine
    assert _near(linear, 0.5), linear
    assert _near(plain, 1.0), plain
    assert strength(all_round | 1, 1000.5, 1000.0, 1.0) == 0.0
    print(f"    cosine {cosine:.3f}, linear {linear:.3f}, none {plain:.3f}")


@test(order=261)
def test_light_gives_nothing_to_a_surface_turned_away():
    """The angle counts in full, and a surface turned away stays dark."""
    strength = rif_lighting.light_strength
    all_round = rif_lighting.LIGHT_FLAG_ALL_ROUND
    assert _near(strength(all_round, 10.0, 1000.0, 1.0), 1.0)
    assert _near(strength(all_round, 10.0, 1000.0, 0.5), 0.5)
    assert strength(all_round, 10.0, 1000.0, -0.2) == 0.0
    # 0x80 leaves the angle out; 0x200 is the game's soft rule.
    no_angle = all_round | rif_lighting.LIGHT_FLAG_NO_ANGLE
    soft = all_round | rif_lighting.LIGHT_FLAG_SOFT_ANGLE
    assert _near(strength(no_angle, 10.0, 1000.0, -0.2), 1.0)
    assert _near(strength(soft, 10.0, 1000.0, 0.5), 0.75)
    assert _near(strength(soft, 10.0, 1000.0, -0.2), 0.125)


@test(order=262)
def test_light_without_the_all_round_flag_shines_in_its_cone():
    """Outside the cone nothing; with 0x2 weaker towards the edge."""
    strength = rif_lighting.light_strength
    half = math.radians(60.0)
    inside = strength(0, 10.0, 1000.0, 1.0, math.cos(math.radians(59.0)), half)
    outside = strength(0, 10.0, 1000.0, 1.0, math.cos(math.radians(61.0)),
                       half)
    faded = strength(rif_lighting.LIGHT_FLAG_CONE_FADE, 10.0, 1000.0, 1.0,
                     math.cos(math.radians(30.0)), half)
    assert _near(inside, 1.0) and outside == 0.0, (inside, outside)
    # Half way from the middle to the edge: the cosine of 45 degrees.
    assert _near(faded, math.cos(math.pi / 4)), faded
    # The all-round flag switches the cone off, and so does having no direction.
    assert _near(strength(rif_lighting.LIGHT_FLAG_ALL_ROUND, 10.0, 1000.0,
                          1.0, math.cos(math.radians(61.0)), half), 1.0)
    assert _near(strength(0, 10.0, 1000.0, 1.0), 1.0)


@test(order=263)
def test_bake_takes_the_larger_of_light_and_general_light():
    """Lights add up; the general light is a floor and is not added."""
    all_round = rif_lighting.LIGHT_FLAG_ALL_ROUND
    vertices = [(0, 0, 0), (0, 0, 0)]
    normals = [(0.0, 0.0, 1.0), (0.0, 0.0, -1.0)]

    def lamp(colour, brightness=rif_lighting.ONE_FIXED):
        return {"location": (0, 0, 100), "range": 1000, "colour": colour,
                "brightness": brightness, "engine_flags": all_round}

    facing, away = rif_lighting.bake_vertex_intensities(
        vertices, normals, [lamp(0x804020)], base_colour=0x202020)
    assert facing == 0x804020, hex(facing)
    assert away == 0x202020, hex(away)
    # Two lights add up, and stop at full light; half brightness is half.
    doubled, = rif_lighting.bake_vertex_intensities(
        vertices[:1], normals[:1], [lamp(0x804020), lamp(0x804020)])
    halved, = rif_lighting.bake_vertex_intensities(
        vertices[:1], normals[:1],
        [lamp(0x804020, rif_lighting.ONE_FIXED // 2)])
    assert doubled == 0xFF8040, hex(doubled)
    assert halved == 0x402010, hex(halved)


@test(order=264)
def test_bake_gives_a_light_drawn_in_blender_the_usual_flags():
    """No flags: a point light fades along the cosine, a spot has its cone."""
    half_way = [(0, 0, 0)]
    up = [(0.0, 0.0, 1.0)]
    point = {"location": (0, 0, 500), "range": 1000, "colour": 0xFFFFFF}
    value, = rif_lighting.bake_vertex_intensities(half_way, up, [point])
    assert value == 0xB4B4B4, hex(value)   # 255 x cos 45 degrees = 180
    spot = dict(point, direction=(0.0, 0.0, -1.0),
                spot_cos_outer=math.cos(math.radians(30.0)))
    under, = rif_lighting.bake_vertex_intensities(half_way, up, [spot])
    beside, = rif_lighting.bake_vertex_intensities(
        [(400, 0, 0)], up, [spot])
    assert under == 0xB4B4B4, hex(under)
    assert beside == 0, hex(beside)


@test(order=265)
def test_bake_leaves_out_a_light_marked_as_shining_while_the_game_runs():
    """Such a light is not stored on the walls too, or it would count twice."""
    operators = load_operators()
    obj = _make_cube()
    obj.location = (3.0, 0.0, 0.0)
    bpy.context.view_layer.update()
    light = {"location": (3_400, -900, 700), "range": 6_000,
             "brightness": rif_lighting.ONE_FIXED, "colour": 0xFFC080}
    marked = dict(light, local_flags=operators.LIGHT_LOCAL_FLAG_NO_PRELIGHT)
    vertices, normals = operators._object_world_geometry(obj)

    lit, = operators._bake_object_lights([obj], [light, marked], 0x101010)
    assert lit == rif_lighting.bake_vertex_intensities(
        vertices, normals, [light], base_colour=0x101010)
    # A corner turned away from the light: the general light and no more.
    assert 0x101010 in lit and set(lit) != {0x101010}, lit
    dark, = operators._bake_object_lights([obj], [marked], 0x101010)
    assert set(dark) == {0x101010}, dark


@test(order=266)
def test_one_light_gives_a_corner_at_most_its_full_colour():
    """A light stronger than 1.0 reaches further, but is never whiter."""
    strong = {"location": (0, 0, 0), "range": 1000, "colour": 0x804020,
              "brightness": rif_lighting.ONE_FIXED * 3 // 2,
              "engine_flags": (rif_lighting.LIGHT_FLAG_ALL_ROUND
                               | rif_lighting.LIGHT_FLAG_RANGE_LINEAR)}
    near, middle = rif_lighting.bake_vertex_intensities(
        [(0, 0, -100), (0, 0, -500)], [(0.0, 0.0, 1.0)] * 2, [strong])
    assert near == 0x804020, hex(near)         # 1.5 x 0.9, held at 1
    assert middle == 0x603018, hex(middle)     # 1.5 x 0.5
    # Two lights still add up beyond one light's colour.
    both, = rif_lighting.bake_vertex_intensities(
        [(0, 0, -100)], [(0.0, 0.0, 1.0)], [strong, strong])
    assert both == 0xFF8040, hex(both)


@test(order=267)
def test_bake_counts_a_lamp_object_only_when_the_file_says_so():
    """A lamp on an object is stored on the walls only without the 0x40 mark.

    It then always has the soft angle and the straight fade, whatever its own
    flags say. A lamp made in Blender shines while the game runs, so its light
    is not stored.
    """
    _ensure_trigger_properties()
    operators = load_operators()
    wall = _make_cube()
    bpy.ops.mesh.primitive_cube_add(size=0.2, location=(0.0, 0.0, 2.0))
    lamp = bpy.context.active_object
    lamp.rif_placed_light = True
    lamp.rif_light_colour = (1.0, 0.5, 0.0)
    lamp.rif_light_brightness = 0.5
    lamp.rif_light_range = 6.0
    bpy.context.view_layer.update()

    made_here = operators._collect_object_lamps([wall, lamp])
    dark, = operators._bake_object_lights([wall], made_here, 0)
    assert set(dark) == {0}, [hex(value) for value in dark]

    lamp["rif_light_engine_flags"] = 0x807
    lamp["rif_light_local_flags"] = 0x10
    from_file = operators._collect_object_lamps([wall, lamp])
    lit, = operators._bake_object_lights([wall], from_file, 0)
    vertices, normals = operators._object_world_geometry(wall)
    assert lit == rif_lighting.bake_vertex_intensities(vertices, normals, [{
        "location": (0, -2000, 0), "range": 6000, "colour": 0xFF8000,
        "brightness": rif_lighting.ONE_FIXED // 2,
        "engine_flags": 0x807 | rif_lighting.LIGHT_FLAG_SOFT_ANGLE
        | rif_lighting.LIGHT_FLAG_RANGE_LINEAR}]), [hex(v) for v in lit]
    assert max(lit) > 0, lit

    # The file gets the lamp with the two flag numbers it came with.
    builder = load_package_module("rif.builder")
    chunk = builder._placed_light_for(lamp)
    assert chunk.engine_light_flags == 0x807, hex(chunk.engine_light_flags)
    assert chunk.local_light_flags == 0x10, hex(chunk.local_light_flags)


@test(order=268)
def test_a_door_is_lit_shut():
    """The walls of a door get the light they have when it is shut.

    A door is two meshes, the open one and its child, the shut one. The game
    stores one light for both, and the original editor worked it out shut.
    """
    _ensure_module_stub_properties()
    operators = load_operators()
    door, shut = _cubes_at([(0.0, 0.0, 0.0), (0.0, 0.0, 3.0)])
    shut.parent = door
    bpy.context.view_layer.update()
    light = {"location": (400, -4000, 300), "range": 5000, "colour": 0xFFFFFF}

    lit_open, lit_shut = operators._bake_object_lights(
        [door, shut], [light], 0)
    assert lit_open != lit_shut

    door.rif_module_door = True
    as_door, _leaf = operators._bake_object_lights([door, shut], [light], 0)
    assert as_door == lit_shut, [hex(value) for value in as_door]

    # A child with another number of corners cannot be the shut shape: the
    # export writes no movement for it, so the door is lit as it stands.
    shut.data.vertices.add(1)
    as_wall, _leaf = operators._bake_object_lights([door, shut], [light], 0)
    assert as_wall == lit_open, [hex(value) for value in as_wall]


@test(order=269)
def test_a_light_of_an_opened_level_keeps_its_strength():
    """258 lights of the shipped levels are stronger than 1.0, up to 2.0.

    One of them may stay as strong as its file had it, and no stronger. A light
    drawn in Blender still stops at 1.0.
    """
    operators = load_operators()
    _clear_scene()
    data = bpy.data.lights.new(name="Strong", type="POINT")
    lamp = bpy.data.objects.new("Strong", data)
    bpy.context.collection.objects.link(lamp)
    bpy.context.view_layer.update()
    one = rif_lighting.ONE_FIXED
    watts_for_one = (one / rif_lighting._WATTS_DISTANCE_TO_BRIGHTNESS
                     * rif_lighting.BLENDER_REFERENCE_DISTANCE_M ** 2)

    def strength(part):
        data.energy = watts_for_one * part
        spec, = operators._collect_scene_lights(bpy.context, 25.0)[0]
        return spec["brightness"] / one

    assert _near(strength(1.5), 1.0), strength(1.5)
    lamp["avp_brightness"] = one * 3 // 2
    assert _near(strength(1.5), 1.5), strength(1.5)
    assert _near(strength(1.2), 1.2), strength(1.2)
    assert _near(strength(9.0), 1.5), strength(9.0)
    # A weak light of a file can be made brighter, up to 1.0 as any other.
    lamp["avp_brightness"] = one // 4
    assert _near(strength(0.8), 0.8), strength(0.8)
    assert _near(strength(9.0), 1.0), strength(9.0)


@test(order=323)
def test_a_placed_object_stores_the_general_light_only():
    """The game adds its lights to a placed object while it runs.

    With the lights stored as well the object is lit twice, and with nothing
    stored it is black where no light reaches it. A pickup of the Add menu is
    handed in apart from the rest and gets the same.
    """
    operators = load_operators()
    _ensure_module_stub_properties()
    wall, thing, pickup = _cubes_at([(0, 0, 0)] * 3)
    thing.rif_object_type = "SIMPLE_OBJECT"
    light = {
        "location": (0, -2000, 0), "brightness": rif_lighting.ONE_FIXED,
        "range": 20000, "colour": 0xFFFFFF}
    baked = operators._bake_object_lights(
        [wall, thing], [light], 0x101010, [pickup])
    assert len(baked) == 3, len(baked)
    assert max(baked[0]) > 0x101010, [hex(value) for value in baked[0]]
    assert set(baked[1]) == {0x101010}, [hex(value) for value in baked[1]]
    assert set(baked[2]) == {0x101010}, [hex(value) for value in baked[2]]
