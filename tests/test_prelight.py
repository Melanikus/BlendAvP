"""Prelight flag and SHPVTINT tests."""


from tests.tests_functions_library import (
    _ensure_module_stub_properties,
    _find_all_chunks,
    _find_chunk,
    _make_cube,
    _make_cubes,
    _read_i32,
    _read_u32,
    _shphead1_of,
    build_rif_bytes,
    build_rif_level,
    test,
)


@test(order=41)
def test_prelight_on_keeps_shape_flags_clear():
    """SHPHEAD1.flags must be 0 when prelight is on.

    ShapeFlag_PreLit (shape.h:421) and SHAPE_FLAG_EXTERNALFILE
    (SHPCHUNK.HPP:15) are both 0x00001000. Writing the bit made
    Projload.cpp:1974 treat our level shapes as imported shapes, so no
    module was registered and the level rendered empty. Prelight is
    activated by the SHPVTINT chunk instead (Projload.cpp:1455).
    """
    obj = _make_cube()
    data = build_rif_level([obj], "lvl", include_prelight=True)
    idx, _size = _shphead1_of(data)
    flags = _read_i32(data, idx + 12)
    assert not (flags & 0x00001000), \
        f"SHAPE_FLAG_EXTERNALFILE / ShapeFlag_PreLit must stay clear, " \
        f"flags = 0x{flags:08X}"
    assert not (flags & 0x01), "ShapeFlag_3DS_AxisFlip must not be set"
    assert _find_chunk(data, "SHPVTINT")[0] > 0, \
        "prelight must still travel in a SHPVTINT chunk"


@test(order=42)
def test_prelight_off_clears_shape_flags():
    """Without prelight the only flag left is RECENTRED.

    The shape is still recentred -- every module the exporter writes is -- so
    SHAPE_FLAG_RECENTRED (0x2000) belongs on it whether or not prelight data is
    written. What must never appear is the prelight/external-file bit 0x1000.
    """
    obj = _make_cube()
    data = build_rif_level([obj], "lvl", include_prelight=False)
    idx, _size = _shphead1_of(data)
    flags = _read_i32(data, idx + 12)
    assert flags == 0x00002000, f"flags = 0x{flags:08X}"
    assert flags & 0x00001000 == 0, f"flags = 0x{flags:08X}"
    assert _find_chunk(data, "SHPVTINT")[0] < 0, "SHPVTINT must be absent"


@test(order=43)
def test_exported_flags_never_set_the_external_file_bit():
    """No export path may raise SHAPE_FLAG_EXTERNALFILE (0x1000).

    This is the regression test for the flag collision: bit 0x1000 sends
    level shapes down Projload.cpp:1974 (imported shape), where the loader
    uses a stale object pointer and never calls copy_to_module().
    """
    obj = _make_cube()
    for kwargs in ({"include_prelight": True}, {"include_prelight": False}):
        data = build_rif_level([obj], "lvl", **kwargs)
        idx, _size = _shphead1_of(data)
        flags = _read_i32(data, idx + 12)
        assert flags & 0x00001000 == 0, \
            f"flags 0x{flags:08X} raises SHAPE_FLAG_EXTERNALFILE ({kwargs})"
    data = build_rif_bytes(obj.data, object_name=obj.name)
    idx, _size = _find_chunk(data, "SHPHEAD1")
    flags = _read_i32(data, idx + 12)
    assert flags & 0x00001000 == 0, f"single-mesh flags 0x{flags:08X}"


@test(order=44)
def test_shape_flags_override_zero_is_honoured():
    """shape_flags_override=0 must win over include_prelight.

    This is diagnostic step D1 from HANDOFF_S6_F7. The operator used to
    collapse a 0 override to None (`value or None`), so D1 was untestable.
    """
    obj = _make_cube()
    data = build_rif_level([obj], "lvl", include_prelight=True,
                           shape_flags_override=0)
    idx, _size = _shphead1_of(data)
    flags = _read_i32(data, idx + 12)
    assert flags == 0, f"flags = 0x{flags:08X}"


@test(order=45)
def test_shpvtint_emitted_by_default():
    """Level mode emits exactly one SHPVTINT per RBOBJECT."""
    objs = _make_cubes(2)
    data = build_rif_level(objs, "lvl", include_prelight=True)
    svic = _find_all_chunks(data, "SHPVTINT")
    robj = _find_all_chunks(data, "RBOBJECT")
    assert len(robj) == 2, f"expected 2 RBOBJECT, got {len(robj)}"
    assert len(svic) == 2, f"expected 2 SHPVTINT, got {len(svic)}"


@test(order=46)
def test_shpvtint_absent_when_prelight_off():
    """No SHPVTINT is written when prelight is disabled."""
    obj = _make_cube()
    data = build_rif_level([obj], "lvl", include_prelight=False)
    assert _find_chunk(data, "SHPVTINT")[0] < 0, "SHPVTINT must be absent"


@test(order=47)
def test_shpvtint_num_vertices_matches_shphead1():
    """SHPVTINT.num_vertices equals the linked SHPHEAD1.num_verts.

    VertexIntensity_Standard_Opt indexes Global_EID_IPtr[] by vertex number
    without a bounds check, so a mismatch reads past the array.
    """
    obj = _make_cube()
    data = build_rif_level([obj], "lvl", include_prelight=True)
    hdr_idx, hdr_size = _shphead1_of(data)
    num_verts = _read_i32(data, hdr_idx + 12 + 24)
    svic_idx, svic_size = _find_chunk(data, "SHPVTINT")
    assert svic_idx > 0, "SHPVTINT missing"
    light_set = data[svic_idx + 12:svic_idx + 20]
    assert light_set == b"NORMALLT", f"light set = {light_set!r}"
    count = _read_i32(data, svic_idx + 12 + 12)
    assert count == num_verts, f"count {count} != num_verts {num_verts}"
    body = (svic_size - 12) - 16
    assert body == 4 * num_verts, f"intensity body = {body}"


@test(order=48)
def test_prelight_colour_packs_rgb_correctly():
    """prelight_colour is written as packed 0x00RRGGBB per vertex."""
    obj = _make_cube()
    data = build_rif_level([obj], "lvl", include_prelight=True,
                           prelight_colour=0x00804020)
    svic_idx, _size = _find_chunk(data, "SHPVTINT")
    first = _read_u32(data, svic_idx + 12 + 16)
    assert first == 0x00804020, f"intensity[0] = 0x{first:08X}"


@test(order=322)
def test_a_placed_object_of_an_opened_level_stores_no_light():
    """The game lights a placed object itself and adds what the file stores.

    An opened room keeps its stored light: the lamps of the level do not
    reach a room while the game runs.
    An object drawn in Blender is not changed.
    """
    _ensure_module_stub_properties()
    for flags, kind, stored in ((0x500, "SIMPLE_OBJECT", 1),
                                (0x300, "MODULE", 2),
                                (None, "SIMPLE_OBJECT", 2)):
        room, thing = _make_cubes(2)
        thing.rif_object_type = kind
        if flags is not None:
            thing["avp_obj_flags"] = flags
        data = build_rif_level([room, thing], "lvl", include_prelight=True)
        found = len(_find_all_chunks(data, "SHPVTINT"))
        assert found == stored, f"{flags} {kind}: {found} lists of light"
