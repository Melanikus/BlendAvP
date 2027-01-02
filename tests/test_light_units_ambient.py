"""Light units, brightness, and ambient tests."""


from tests.tests_functions_library import (
    _find_chunk,
    _make_cube,
    _read_i32,
    bpy,
    build_rif_level,
    load_operators,
    rif_lighting,
    test,
)


@test(order=37)
def test_ambience_value_roundtrip():
    """AMBIENCE carries the ambient argument in 16.16, as the engine reads it.

    `Avpview.c:641` does `GlobalAmbience = VDB_Ambience >> 8`, so a payload equal
    to the plain 0..255 level arrives as zero. The test asserts the shift rather
    than the raw number, which is what it used to do.
    """
    obj = _make_cube()
    data = build_rif_level([obj], "lvl", ambient=200)
    idx, size = _find_chunk(data, "AMBIENCE")
    assert idx > 0, "AMBIENCE missing"
    assert size == 16, f"AMBIENCE size should be 16, got {size}"
    ambience = _read_i32(data, idx + 12)
    assert ambience == 200 << 8, f"ambience = {ambience}"
    assert ambience >> 8 == 200, f"engine would read {ambience >> 8}"


@test(order=58)
def test_bake_uses_world_space_not_local():
    """Geometry away from the origin must be lit where the light actually is.

    Regression test: the baker was handed object-LOCAL vertices while the lights
    were in world space, so an object standing away from the origin only lit up
    where it crossed point 0,0,0. In game that read as "the point light only
    bakes into point 0,0,0", while runtime lighting of the player looked correct.
    """
    operators = load_operators()

    obj = _make_cube()
    # Move the object 10 m along X, then light it where it now stands.
    obj.location = (10.0, 0.0, 0.0)
    bpy.context.view_layer.update()

    verts, normals = operators._object_world_geometry(obj)
    xs = sorted(v[0] for v in verts)
    assert xs[0] >= 9 * 1000, f"vertices are not in world space: {xs[:3]}"

    # A light beside the object must produce a non-zero intensity.
    light = {"location": (12_500, 0, 0), "range": 20_000,
             "brightness": rif_lighting.ONE_FIXED, "colour": 0xFFFFFF}
    baked = operators._bake_object_lights([obj], [light], 0)
    assert baked[0], "the baker returned nothing"
    assert any(v != 0 for v in baked[0]), \
        "a light standing beside the object lit nothing"


@test(order=59)
def test_collected_light_positions_are_rif_millimetres():
    """A collected light spec must be in RIF millimetres, like the vertices.

    Regression test: the spec carried Blender metres, so a lamp 10.5 m away
    looked 10.5 units from the origin while SHPRAWVT vertices are in
    millimetres. The baker compares the two directly, so only geometry within a
    few millimetres of the RIF origin was lit — "the light bakes only into point
    0,0,0" even after the object transform was handled correctly.
    """
    operators = load_operators()

    light_data = bpy.data.lights.new(name="LampData", type="POINT")
    light_data.energy = 1000.0
    light_data.color = (1.0, 1.0, 1.0)
    lamp = bpy.data.objects.new("Lamp", light_data)
    bpy.context.collection.objects.link(lamp)
    lamp.location = (2.0, 3.0, 4.0)
    bpy.context.view_layer.update()

    lights, _skipped, _dark = operators._collect_scene_lights(bpy.context, 25.0)
    assert lights, "no light collected"
    location = lights[0]["location"]
    # blender_to_rif_axis maps (x, y, z) -> (x, -z, y), then metres -> mm.
    assert location == (2000, -4000, 3000), location
    assert all(isinstance(v, int) for v in location), \
        f"locations must be ints for the i32 STDLIGHT record: {location}"


@test(order=64)
def test_power_to_brightness_scales_linearly_below_the_ceiling():
    """Below the ceiling, brightness is proportional to Blender's Power.

    `LightBright` is documented as "0->1 Fixed Point" (prototyp.h:772), so the
    engine cannot represent more than ONE_FIXED; the exporter clamps there.
    """
    one = rif_lighting.power_to_brightness(125.0)
    two = rif_lighting.power_to_brightness(250.0)
    assert two == 2 * one, (one, two)
    assert rif_lighting.power_to_brightness(0.0) == 0
    assert one < rif_lighting.BRIGHTNESS_CEILING


@test(order=65)
def test_power_to_brightness_clamps_at_one_fixed():
    """A very bright lamp saturates at ONE_FIXED rather than overflowing."""
    assert rif_lighting.power_to_brightness(1e9) == rif_lighting.ONE_FIXED
    assert rif_lighting.BRIGHTNESS_CEILING == rif_lighting.ONE_FIXED
    raw = rif_lighting.power_to_brightness(100000.0)
    assert raw == rif_lighting.BRIGHTNESS_CEILING


@test(order=66)
def test_brightness_anchor_is_mid_grey_and_brighter_on_a_wall():
    """The documented anchor must light a surface, and not burn it out.

    This is the regression test for "the room is black in-game". The anchor
    states that BLENDER_REFERENCE_POWER_W at BLENDER_REFERENCE_DISTANCE_M
    reads as roughly half scale where the game lights a moving thing. Stored
    on a wall the same lamp is brighter, and still below full light.
    """
    watts = rif_lighting.BLENDER_REFERENCE_POWER_W
    metres = rif_lighting.BLENDER_REFERENCE_DISTANCE_M
    brightness = rif_lighting.effective_brightness(
        watts, rif_lighting.DEFAULT_LIGHT_RANGE_MM)
    assert brightness < rif_lighting.BRIGHTNESS_CEILING, \
        "the anchor must not already be clipped"
    light_range = rif_lighting.DEFAULT_LIGHT_RANGE_MM
    # The game's sum for a moving thing that faces the lamp: a straight line
    # to the end of the range, and five eighths of it.
    moving = (255 * brightness / rif_lighting.ONE_FIXED
              * (light_range - metres * 1000) / light_range * 0.625)
    assert 80 <= moving <= 160, f"anchor gave {moving}/255, expected mid-grey"
    light = {"location": (0, 0, 0), "colour": 0xFFFFFF,
             "brightness": brightness, "range": light_range}
    value = rif_lighting.bake_vertex_intensities(
        [(int(metres * 1000), 0, 0)], [(-1.0, 0.0, 0.0)], [light],
        base_colour=0)[0]
    level = (value >> 8) & 255
    assert moving < level < 255, f"anchor gave {level}/255 on a wall"


@test(order=67)
def test_world_ambient_uses_colour_and_strength():
    """World colour is scaled by World strength and packed as 0x00RRGGBB."""
    assert rif_lighting.world_ambient_colour((1.0, 1.0, 1.0), 1.0) == 0xFFFFFF
    assert rif_lighting.world_ambient_colour((1.0, 1.0, 1.0), 0.0) == 0x000000
    packed = rif_lighting.world_ambient_colour((0.0, 0.0, 1.0), 1.0)
    assert packed == 0x0000FF, hex(packed)
    grey = rif_lighting.world_ambient_colour((0.5, 0.5, 0.5), 1.0)
    assert (grey >> 16) == ((grey >> 8) & 255) == (grey & 255)
    assert rif_lighting.world_ambient_level((1.0, 1.0, 1.0), 0.5) == 128


@test(order=68)
def test_level_without_lights_writes_no_stdlight():
    """No lights passed means no STDLIGHT at all.

    A fabricated fallback light used to be written here. It lit the player and
    NPCs by itself (they read exactly these chunks) and silently invalidated
    lighting tests, so the LIGHTSET must stay empty instead.
    """
    obj = _make_cube()
    data = build_rif_level([obj], "lvl", include_prelight=True)
    assert b"LIGHTSET" in data, "LIGHTSET itself is still required"
    assert _find_chunk(data, "STDLIGHT")[0] < 0, \
        "a level with no lights must not gain one"
    assert b"AMBIENCE" in data, "AMBIENCE still has to reach the engine"
