"""Tests of Convert to AvP Objects: a level opened with BlendRIF, made ready
to export.
"""
import struct

from mathutils import Matrix, Vector

from tests.tests_functions_library import (
    _all_chunk_payloads,
    _clear_scene,
    _cubes_at,
    _ensure_link_properties,
    _ensure_module_stub_properties,
    _find_chunk,
    _make_cube,
    _read_i32,
    _vmdarray_peers,
    bpy,
    build_rif_level,
    load_operators,
    rif_lighting,
    test,
)


@test(order=270)
def test_the_player_start_keeps_its_heading_and_no_tilt():
    """AVPSTART's matrix turns with the marker, about the vertical only.

    The third row is where the player looks, in the file's axes (x right, y
    down, z forward). A quarter turn to the left looks along Blender's -X.
    """
    operators = load_operators()
    _clear_scene()
    room = _make_cube()
    start = bpy.data.objects.new("Start", None)
    start[operators.MARKER_PROP] = operators.PLAYER_START_MARKER
    bpy.context.collection.objects.link(start)

    def matrix(turn):
        """Return AVPSTART's nine numbers with the marker turned like this."""
        start.rotation_euler = turn
        bpy.context.view_layer.update()
        data = build_rif_level(
            [room], "lvl", player_start=(0.0, 0.0, 0.0),
            player_orientation=operators._resolve_player_orientation(
                bpy.context))
        at, _size = _find_chunk(data, "AVPSTART")
        return [round(_read_i32(data, at + 24 + 4 * i) / 65536.0, 3) + 0.0
                for i in range(9)]

    identity = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    quarter = 1.5707963
    assert matrix((0.0, 0.0, 0.0)) == identity
    assert matrix((quarter, 0.0, 0.0)) == identity, "a tipped arrow tilts"
    turned = matrix((0.0, 0.0, quarter))
    print(f"    a quarter turn: {turned}")
    assert turned[6:] == [-1.0, 0.0, 0.0], turned
    assert turned[3:6] == [0.0, 1.0, 0.0], turned


# ------------------------------------------------ convert to AvP objects

def _load_convert():
    """Return the add-on's `convert` module, with the properties it fills in."""
    import importlib

    operators = load_operators()
    for name in ("rif_module_airduct", "rif_module_stairs", "rif_module_sky",
                 "rif_module_fog"):
        if not hasattr(bpy.types.Object, name):
            setattr(bpy.types.Object, name,
                    bpy.props.BoolProperty(default=False))
    return importlib.import_module(f"{operators.__package__}.convert")


def _opened_cube(name, **props):
    """Return a cube carrying the Custom Properties BlendRIF would leave."""
    bpy.ops.mesh.primitive_cube_add(size=1.0)
    obj = bpy.context.active_object
    obj.name = name
    for key, value in props.items():
        obj[key] = value
    return obj


@test(order=271)
def test_convert_tells_modules_from_placed_objects_and_loose_shapes():
    """Bit 0x400 of OBJHEAD1's flags is a placed object; without it, a module.

    The game asks for that bit alone, so an object with no bit at all is a
    module to it. A loose piece has the flags of the object it belongs to, so
    its type has to be asked first. A mesh of the user's own has no `avp_`
    property and stays.
    """
    convert = _load_convert()
    _clear_scene()
    room = _opened_cube("Lvl_Room", avp_obj_flags=0x300, avp_tag="Room",
                        avp_mod_flags=-0x80000000 | 0x20000000)
    crate = _opened_cube("Lvl_Crate", avp_obj_flags=0x500, avp_tag="Crate")
    bare = _opened_cube("Lvl_Bare", avp_obj_flags=0, avp_tag="Bare")
    piece = _opened_cube("Lvl_Room_frag0", avp_obj_flags=0x300,
                         avp_tag="Room_frag0", avp_type="fragment")
    leaf = _opened_cube("Lvl_Room_morph0", avp_tag="Room_morph0",
                        avp_type="morph")
    own = _opened_cube("Own")
    chosen = _opened_cube("Lvl_Chosen", avp_obj_flags=0x300)
    chosen.rif_object_type = "NO_EXPORT"

    done, names_kept, waiting = convert.convert_objects(
        list(bpy.context.scene.objects))
    assert room.rif_object_type == "MODULE" and room.name == "Room"
    assert room.rif_module_airduct and room.rif_module_sky
    assert not room.rif_module_stairs and not room.rif_module_fog
    assert crate.rif_object_type == "SIMPLE_OBJECT", crate.rif_object_type
    assert bare.rif_object_type == "MODULE", bare.rif_object_type
    assert piece.rif_object_type == leaf.rif_object_type == "NO_EXPORT"
    assert not own.is_property_set("rif_object_type") and own.name == "Own"
    assert chosen.rif_object_type == "NO_EXPORT", "a chosen type was replaced"
    assert dict(done) == {"MODULE": 2, "SIMPLE_OBJECT": 1, "NO_EXPORT": 3}, done
    assert not names_kept and not waiting, (names_kept, waiting)
    print(f"    {dict(done)}")


def _object_flags(data):
    """Return `{name: flags}` from every OBJHEAD1."""
    found = {}
    at = data.find(b"OBJHEAD1")
    while at >= 0:
        size = _read_i32(data, at + 8)
        name = data[at + 72:at + size].split(b"\0")[0].decode("ascii")
        found[name] = _read_i32(data, at + 12)
        at = data.find(b"OBJHEAD1", at + size)
    return found


@test(order=272)
def test_converted_objects_keep_who_gets_them():
    """An object goes out with the flags it came with.

    0x43FC00 leaves an object out at one difficulty, and the usual number
    would put it in every game. A module that came with 0 keeps 0, and it is
    written as a module, with no strategy of a placed object. Flags that no
    longer fit the type are not used.
    """
    convert = _load_convert()
    _clear_scene()
    room = _opened_cube("Lvl_Room", avp_obj_flags=0x300, avp_tag="Room")
    rack = _opened_cube("Lvl_Rack", avp_obj_flags=0x43FC00, avp_tag="Rack")
    unused = _opened_cube("Lvl_Unused", avp_obj_flags=0, avp_tag="Unused")
    changed = _opened_cube("Lvl_Changed", avp_obj_flags=0x200,
                           avp_tag="Changed")
    own = _opened_cube("Own")
    objects = [room, rack, unused, changed, own]
    convert.convert_objects(objects)
    changed.rif_object_type = own.rif_object_type = "SIMPLE_OBJECT"
    data = build_rif_level(objects, "lvl")
    flags = _object_flags(data)
    assert flags == {"Room": 0x300, "Rack": 0x43FC00, "Unused": 0,
                     "Changed": 0xFC00, "Own": 0xFC00}, flags
    # One strategy for each of the three placed objects, none for the modules.
    assert data.count(b"AVPSTRAT") == 3, data.count(b"AVPSTRAT")


@test(order=273)
def test_the_floor_of_a_room_from_a_file_is_not_turned():
    """The lowest face of an opened room keeps the way it looks.

    A room drawn in Blender still gets its floor turned up.
    """
    convert = _load_convert()

    def upward(room):
        """Return how many faces of the exported room look up (-Y in the file)."""
        data = build_rif_level([room], "lvl", include_prelight=False)
        at, size = _find_chunk(data, "SHPPNORM")
        return sum(struct.unpack_from("<3f", data, offset)[1] < -0.9
                   for offset in range(at + 12, at + size, 12))

    found = {}
    for name, props in (("Drawn", {}), ("Lvl_Opened", {"avp_obj_flags": 0x200})):
        _clear_scene()
        room = _opened_cube(name, **props)
        # A box seen from inside, but for the floor, which looks down.
        room.data.transform(Matrix.Scale(8.0, 4))
        room.data.flip_normals()
        for face in room.data.polygons:
            if face.center.z < -1.0:
                face.flip()
        room.data.update()
        convert.convert_objects([room])
        found[name] = upward(room)
    assert found["Drawn"] > 0 and found["Lvl_Opened"] == 0, found


@test(order=274)
def test_convert_keeps_the_brightness_and_reach_of_a_light():
    """A converted light exports the numbers its Custom Properties came with.

    BlendRIF sets 100 W for full brightness (65536) and keeps the reach as the
    cut-off distance. The two lamps share their data, which is scaled once.
    """
    convert = _load_convert()
    operators = load_operators()
    _clear_scene()
    data = bpy.data.lights.new("Lvl_light", "POINT")
    data.energy = 28446 / 65536.0 * 100.0
    data.cutoff_distance = 6.9
    for name in ("Lvl_light_000", "Lvl_light_001"):
        lamp = bpy.data.objects.new(name, data)
        lamp["avp_type"] = "light"
        bpy.context.collection.objects.link(lamp)
    before, _skipped, _dark = operators._collect_scene_lights(bpy.context, 25.0)
    assert before[0]["brightness"] < 4100 and before[0]["range"] == 25000, before

    for _press in range(2):
        convert.convert_objects(list(bpy.context.scene.objects))
        lights, _skipped, _dark = operators._collect_scene_lights(
            bpy.context, 25.0)
        assert [(light["brightness"], light["range"]) for light in lights] \
            == [(28446, 6900)] * 2, lights
    print(f"    {before[0]['brightness']} -> {lights[0]['brightness']}")


@test(order=275)
def test_a_converted_light_keeps_its_flags():
    """A light from a file keeps its flags, and 0x40 keeps it off the walls.

    0x10 lets a light reach moving things. A lamp placed in Blender gets it, a
    light that came without it does not.
    """
    convert = _load_convert()
    operators = load_operators()
    _clear_scene()
    cube = _make_cube()
    for name, flags in (("Lvl_baked", 0x01), ("Lvl_live", 0x51), ("Own", None)):
        lamp = bpy.data.objects.new(name, bpy.data.lights.new(name, "POINT"))
        lamp.data.energy = 100.0
        lamp.data.cutoff_distance = 20.0
        lamp.location = (0.0, 0.0, 4.0)
        if flags is not None:
            lamp["avp_type"] = "light"
            lamp["avp_engine_flags"] = 0x800
            lamp["avp_local_flags"] = flags
        bpy.context.collection.objects.link(lamp)
    bpy.context.view_layer.update()
    convert.convert_objects(list(bpy.context.scene.objects))
    lights, _skipped, _dark = operators._collect_scene_lights(bpy.context, 25.0)
    data = build_rif_level([cube], "lvl", lights=lights,
                           emit_runtime_lights=True)
    found = []
    at = data.find(b"STDLIGHT")
    while at >= 0:
        found.append(struct.unpack_from("<2i", data, at + 12 + 68))
        at = data.find(b"STDLIGHT", at + 8)
    assert sorted(found) == [(0, 0x10), (0x800, 0x01), (0x800, 0x51)], found

    live = [light for light in lights if light["name"] == "Lvl_live"]
    baked = [light for light in lights if light["name"] == "Lvl_baked"]
    dark = operators._bake_object_lights([cube], [], 0)
    assert operators._bake_object_lights([cube], live, 0) == dark
    assert operators._bake_object_lights([cube], baked, 0) != dark


@test(order=276)
def test_convert_makes_the_arrow_the_player_start():
    """The arrow becomes the marker, and is turned round once.

    BlendRIF shows a start that looks along Blender's -X as one along +X.
    """
    convert = _load_convert()
    operators = load_operators()
    _clear_scene()
    arrow = bpy.data.objects.new("Lvl_pstart_000", None)
    arrow["avp_type"] = "player_start"
    arrow.location = (1.0, 2.0, 3.0)
    arrow.rotation_euler = (0.0, 0.0, -1.5707963)
    bpy.context.collection.objects.link(arrow)
    bpy.context.view_layer.update()
    assert operators._resolve_player_start(bpy.context) is None

    for _press in range(2):
        convert.convert_objects([arrow])
        bpy.context.view_layer.update()
        assert operators._resolve_player_start(bpy.context) == (1.0, 2.0, 3.0)
        looks = (operators._resolve_player_orientation(bpy.context)
                 @ Vector((0.0, 1.0, 0.0)))
        assert (looks - Vector((-1.0, 0.0, 0.0))).length < 1e-5, looks


@test(order=277)
def test_convert_leaves_an_arrow_alone_that_already_faces_right():
    """BlendRIF 1.8.10 and later turns the arrow itself, and marks it."""
    convert = _load_convert()
    operators = load_operators()
    _clear_scene()
    arrow = bpy.data.objects.new("Lvl_pstart_000", None)
    arrow["avp_type"] = "player_start"
    arrow["avp_forward_from_row"] = True
    arrow.rotation_euler = (0.0, 0.0, -1.5707963)
    bpy.context.collection.objects.link(arrow)
    bpy.context.view_layer.update()
    convert.convert_objects([arrow])
    bpy.context.view_layer.update()
    looks = (operators._resolve_player_orientation(bpy.context)
             @ Vector((0.0, 1.0, 0.0)))
    assert (looks - Vector((1.0, 0.0, 0.0))).length < 1e-5, looks


@test(order=278)
def test_converting_again_keeps_the_users_changes():
    """The second press touches nothing it has already converted."""
    convert = _load_convert()
    _clear_scene()
    room = _opened_cube("Lvl_Room", avp_obj_flags=0x300, avp_tag="Room",
                        avp_mod_flags=0x20000000)
    convert.convert_objects([room])
    room.name = "Kitchen"
    room.rif_module_sky = False
    room.rif_object_type = "SIMPLE_OBJECT"
    done, _names_kept, _waiting = convert.convert_objects([room])
    assert not done, done
    assert room.name == "Kitchen" and not room.rif_module_sky
    assert room.rif_object_type == "SIMPLE_OBJECT", room.rif_object_type


@test(order=279)
def test_convert_reports_a_taken_name_and_what_it_leaves():
    """A name somebody else has is reported, and so is every kind left over."""
    convert = _load_convert()
    _clear_scene()
    _opened_cube("Room")
    room = _opened_cube("Lvl_Room", avp_obj_flags=0x300, avp_tag="Room",
                        avp_strat_type=1)
    sound = bpy.data.objects.new("Lvl_sound", None)
    sound["avp_type"] = "sound"
    bpy.context.collection.objects.link(sound)

    _done, names_kept, waiting = convert.convert_objects(
        list(bpy.context.scene.objects))
    assert room.name == "Lvl_Room" and names_kept == ["Lvl_Room"], names_kept
    assert waiting == {"behavior": 1, "sound": 1}, waiting


def _opened_rooms(seen):
    """Return cubes as BlendRIF leaves modules, one per (modules, branches)."""
    rooms = []
    for number, lists in enumerate(seen):
        room = _opened_cube(f"Lvl_Room{number}", avp_obj_flags=0x200,
                            avp_tag=f"Room{number}", avp_index=number + 10)
        if lists:
            room["avp_visible_modules"], room["avp_visible_branches"] = lists
        rooms.append(room)
    return rooms


def _visible(objs, mode="OUTLINER"):
    """Return {name: [(name, branch), ...] or None} as an export writes it."""
    operators = load_operators()
    data = build_rif_level(objs, "lvl",
                           visibility=operators._visibility_links(objs, mode))
    result = {}
    lists = iter(_all_chunk_payloads(data, "VMDARRAY"))
    for obj, module in zip(objs, _all_chunk_payloads(data, "MODULEDT")):
        result[obj.name] = None
        if b"VMDARRAY" in module:
            payload = next(lists)
            rows = [struct.unpack_from("<2i", payload, 4 + 16 * row)
                    for row in range(struct.unpack_from("<i", payload)[0])]
            result[obj.name] = [(objs[peer].name, branch)
                                for peer, branch in rows]
    return result


@test(order=280)
def test_a_converted_level_draws_the_modules_its_file_lists():
    """Same modules, same order, one way only, and none for a lone module."""
    _ensure_link_properties()
    _ensure_module_stub_properties()
    convert = _load_convert()
    _clear_scene()
    # Module 99 is not in the file. The door is Room1: shut, the game goes on
    # at the fourth place, which is Room3.
    rooms = _opened_rooms([([11, 99, 12, 13, 12], [3, 0, 0, 0, 0]),
                           ([10], [0]), None, ([11], [1])])
    done, _names_kept, waiting = convert.convert_objects(rooms)
    said = convert._summary(done, waiting)
    assert "1 module(s) hide others" in said, said

    assert _visible(rooms) == {
        "Room0": [("Room1", 0), ("Room2", 0), ("Room3", 0), ("Room2", 0)],
        "Room1": [("Room0", 0)], "Room2": None, "Room3": [("Room1", 0)]}
    # Until Room1 is a door nothing can open it, so it must not hide anything.
    rooms[1].rif_module_door = True
    listed = _visible(rooms)
    print(f"    {listed}")
    assert listed["Room0"] == [("Room1", 2), ("Room2", 0), ("Room3", 0),
                               ("Room2", 0)], listed
    assert listed["Room3"] == [("Room1", 1)], listed


@test(order=281)
def test_two_opened_levels_keep_their_links_apart():
    """Both levels count their modules from the same number.

    BlendRIF spreads one level over several collections inside its main one, so
    a door does not share a collection with the rooms beside it.
    """
    _ensure_link_properties()
    _ensure_module_stub_properties()
    convert = _load_convert()
    _clear_scene()
    levels = []
    for name in ("First", "Second"):
        main = bpy.data.collections.new(name)
        main["avp_env_level_name"] = name
        bpy.context.scene.collection.children.link(main)
        rooms = _opened_rooms([([11], [0]), ([10], [0])])
        for kind, room in zip(("Shapes", "Doors"), rooms):
            room["avp_tag"] = name + kind
            part = bpy.data.collections.new(name + kind)
            main.children.link(part)
            for old in list(room.users_collection):
                old.objects.unlink(room)
            part.objects.link(room)
        levels.extend(rooms)
    try:
        convert.convert_objects(levels)
        found = {room.name: [link.target_name for link in room.rif_module_links]
                 for room in levels}
    finally:
        for name in ("First", "Second"):
            for part in ("Shapes", "Doors", ""):
                bpy.data.collections.remove(bpy.data.collections[name + part])
    assert found == {"FirstShapes": ["FirstDoors"],
                     "FirstDoors": ["FirstShapes"],
                     "SecondShapes": ["SecondDoors"],
                     "SecondDoors": ["SecondShapes"]}, found


@test(order=282)
def test_a_module_built_later_joins_a_converted_level():
    """A link from a new module goes both ways, and hides nothing it should not."""
    _ensure_link_properties()
    _ensure_module_stub_properties()
    convert = _load_convert()
    _clear_scene()
    rooms = _opened_rooms([([11, 12], [1, 0]), ([10], [0]), ([10], [0])])
    rooms[1].rif_module_door = True
    convert.convert_objects(rooms)
    new = _opened_cube("New")
    new.rif_module_links.add().target_name = "Room0"

    listed = _visible(rooms + [new], "LIST")
    print(f"    {listed}")
    assert listed["Room0"] == [("Room1", 0), ("Room2", 0), ("New", 0)], listed
    assert listed["New"] == [("Room0", 0)], listed
    assert listed["Room1"] == [("Room0", 0)], listed

    # A list the user has changed is not filled in again.
    rooms[0].rif_module_links.remove(0)
    convert.convert_objects(rooms)
    assert len(rooms[0].rif_module_links) == 1


@test(order=283)
def test_a_listed_module_whose_name_ends_in_a_space_is_still_found():
    """One shipped module has such a name, and others list it."""
    _ensure_link_properties()
    _ensure_module_stub_properties()
    convert = _load_convert()
    _clear_scene()
    rooms = _opened_rooms([([11], [0]), ([10], [0])])
    rooms[1]["avp_tag"] = "Gate "
    convert.convert_objects(rooms)
    assert rooms[1].name == "Gate ", repr(rooms[1].name)
    assert _visible(rooms) == {"Room0": [("Gate ", 0)],
                               "Gate ": [("Room0", 0)]}, _visible(rooms)


@test(order=291)
def test_the_modules_of_an_ai_group_stay_together():
    """The file keeps the number of the head; the export needs its name."""
    _ensure_link_properties()
    _ensure_module_stub_properties()
    convert = _load_convert()
    _clear_scene()
    rooms = _opened_rooms([None] * 4)
    rooms[2]["avp_aimod_master"] = True
    rooms[0]["avp_aimod_slave"] = 12
    rooms[1]["avp_aimod_slave"] = 12
    # A placed object can carry the number too, and the game does not read it.
    rooms[3]["avp_aimod_slave"] = 12
    rooms[3]["avp_obj_flags"] = 0x400
    convert.convert_objects(rooms)
    assert [room.rif_ai_master for room in rooms] == ["Room2", "Room2", "", ""]
    data = build_rif_level(rooms[:3], "lvl")
    assert len(_all_chunk_payloads(data, "AIMODMAS")) == 1
    assert _all_chunk_payloads(data, "AIMODSLA") == [struct.pack("<i", 2)] * 2

    # A module the user takes out of the group is not put back.
    rooms[0].rif_ai_master = ""
    convert.convert_objects(rooms)
    assert rooms[0].rif_ai_master == ""


@test(order=290)
def test_an_as_listed_module_leaves_out_what_is_not_a_module():
    """A Simple Object that an As Listed list names is not written into it.

    The loader skips an entry that names no module (`Projload.cpp:2336-2338`),
    and the rows after a door are counted without it.
    """
    _ensure_link_properties()
    operators = load_operators()
    first, second, crate = _cubes_at(
        [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 0.0)])
    crate.scale = (0.2, 0.2, 0.2)
    crate.rif_object_type = "SIMPLE_OBJECT"
    first.rif_links_as_listed = True
    for name in (crate.name, second.name):
        first.rif_module_links.add().target_name = name
    second.rif_module_links.add().target_name = first.name
    bpy.context.view_layer.update()
    objs = [first, second, crate]
    data = build_rif_level(
        objs, "lvl", visibility=operators._visibility_links(objs, "LIST"))
    assert _vmdarray_peers(data) == [[1], [0]], _vmdarray_peers(data)


@test(order=284)
def test_convert_says_when_a_level_came_without_its_lists():
    """An older BlendRIF keeps no lists, and that is reported, not guessed."""
    _ensure_link_properties()
    convert = _load_convert()
    _clear_scene()
    rooms = _opened_rooms([None, None])
    _done, _names_kept, waiting = convert.convert_objects(rooms)
    assert waiting == {"module link list": 2}, waiting
    assert not any(room.rif_links_as_listed for room in rooms)
    said = convert._summary(_done, waiting)
    assert "The modules are NOT linked" in said, said
    # A level that came with its lists gets no such line.
    _clear_scene()
    done, _names_kept, waiting = convert.convert_objects(
        _opened_rooms([([11], [0]), ([10], [0])]))
    assert "NOT linked" not in convert._summary(done, waiting)


@test(order=285)
def test_a_decal_is_not_exported_as_a_module():
    """BlendRIF shows each stain on a wall as a small mesh with no file flags."""
    convert = _load_convert()
    _clear_scene()
    stain = _opened_cube("Lvl_decal_0000", avp_decal_id=1)
    mine = _opened_cube("Mine")
    done, _names_kept, waiting = convert.convert_objects([stain, mine])
    assert stain.rif_object_type == "NO_EXPORT", stain.rif_object_type
    assert mine.rif_object_type == "MODULE", mine.rif_object_type
    assert waiting == {"decal": 1}, waiting
    assert not done, done


@test(order=286)
def test_the_convert_button_names_the_boxes_that_were_off():
    """BlendRIF leaves eight kinds out unless their box is ticked."""
    convert = _load_convert()
    _clear_scene()
    room = _opened_cube("Lvl_Room", avp_obj_flags=0x300, avp_tag="Room")
    assert len(convert.boxes_not_ticked([room])) == 8
    pieces = _opened_cube("Lvl_Named", avp_type="fragment")
    assert "Import Fragments" in convert.boxes_not_ticked([room, pieces])
    pieces["avp_frag_parent"] = "Room"
    lever = _opened_cube("Lvl_Lever", avp_obj_flags=0x500, avp_type="switch")
    goal = _opened_cube("Lvl_Goal", avp_type="message")
    left = convert.boxes_not_ticked([room, pieces, lever, goal])
    assert left == ["Import Waypoints", "Import Morph", "Import Kill Zones",
                    "Import Alt. Locations",
                    "Import Particle Generators"], left


@test(order=287)
def test_the_convert_button_says_what_it_found():
    """Three answers: converted, already converted, nothing from BlendRIF."""
    import contextlib
    import io

    convert = _load_convert()
    _clear_scene()
    bpy.utils.register_class(convert.RIF_OT_convert_objects)

    def press():
        """Press the button and return its result and what it printed."""
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            result = bpy.ops.object.rif_convert_objects()
        return result, said.getvalue()

    try:
        _opened_cube("Own")
        result, said = press()
        assert result == {"CANCELLED"}, result
        assert "Nothing here was opened with BlendRIF" in said, said
        _opened_cube("Lvl_Room", avp_obj_flags=0x300, avp_tag="Room")
        result, said = press()
        assert result == {"FINISHED"} and "1 module(s)" in said, said
        assert "may hold more" in said and "Import Switches" in said, said
        result, said = press()
        assert "already converted" in said, said
        assert result == {"CANCELLED"}, result
    finally:
        bpy.utils.unregister_class(convert.RIF_OT_convert_objects)


def _ensure_door_properties():
    """Give `bpy.types.Object` the door settings the add-on registers."""
    _ensure_link_properties()
    _ensure_module_stub_properties()
    for name in ("locked", "proximity", "open", "lift", "horizontal"):
        if not hasattr(bpy.types.Object, f"rif_module_door_{name}"):
            setattr(bpy.types.Object, f"rif_module_door_{name}",
                    bpy.props.BoolProperty(default=name in ("locked",
                                                            "proximity")))
    for name, default in (("open_seconds", 1.0), ("close_seconds", 0.5)):
        if not hasattr(bpy.types.Object, f"rif_module_door_{name}"):
            setattr(bpy.types.Object, f"rif_module_door_{name}",
                    bpy.props.FloatProperty(default=default))


def _opened_door(name, **props):
    """Return a module and its shut shape, as BlendRIF opens a door."""
    room = _opened_cube(f"Lvl_{name}", avp_obj_flags=0x200, avp_tag=name,
                        **props)
    shut = _opened_cube(f"Lvl_{name}_morph0", avp_tag=f"{name}_morph0",
                        avp_type="morph", avp_morph_parent=name,
                        avp_morph_index=0)
    # The shut shape: the same corners, the top ones a metre lower.
    for vertex in shut.data.vertices:
        if vertex.co.z > 0:
            vertex.co.z -= 1.0
    return room, shut


def _door_strategies(data):
    """Return `(flags, open tenths, close tenths)` of every door strategy."""
    found = []
    for payload in _all_chunk_payloads(data, "AVPSTRAT"):
        if struct.unpack_from("<i", payload, 8)[0] == 50:
            found.append((struct.unpack_from("<i", payload, 20)[0],
                          payload[24], payload[25]))
    return found


@test(order=301)
def test_convert_makes_a_door_of_a_module_with_a_second_shape():
    """No strategy in the file: the game opens it on approach, 1 s and 0.5 s."""
    _ensure_door_properties()
    convert = _load_convert()
    _clear_scene()
    room, shut = _opened_door("Gate")
    place = shut.matrix_world.copy()
    done, _names_kept, waiting = convert.convert_objects([room, shut])
    bpy.context.view_layer.update()
    assert done["door"] == 1 and not waiting, (done, waiting)
    assert room.rif_module_door and room.rif_module_door_proximity
    assert not room.rif_module_door_locked and not room.rif_module_door_lift
    assert not room.rif_module_door_open
    assert not room.rif_module_door_horizontal
    assert room.rif_module_door_open_seconds == 1.0
    assert room.rif_module_door_close_seconds == 0.5
    assert shut.parent == room and shut.matrix_world == place
    assert "1 door(s)" in convert._summary(done, waiting)

    data = build_rif_level([room, shut], "lvl")
    assert data.count(b"OBJHEAD1") == 1, "the shut shape went out as a module"
    assert data.count(b"SHPMORPH") == 1 and data.count(b"SUBSHAPE") == 1
    assert _door_strategies(data) == [(0x02, 10, 5)], _door_strategies(data)


@test(order=303)
def test_a_converted_door_keeps_what_its_strategy_says():
    """Locked, worked by a switch, two seconds to open, the game's own time to shut."""
    _ensure_door_properties()
    convert = _load_convert()
    _clear_scene()
    room, shut = _opened_door("Gate", avp_strat_type=50, avp_strat_name="door",
                              avp_door_flags=0x19, avp_door_time_open=20,
                              avp_door_time_close=0)
    done, _names_kept, waiting = convert.convert_objects([room, shut])
    assert done["door"] == 1 and not waiting, (done, waiting)
    assert room.rif_module_door_locked and room.rif_module_door_lift
    assert room.rif_module_door_horizontal
    assert not room.rif_module_door_proximity
    assert not room.rif_module_door_open
    assert _door_strategies(build_rif_level([room, shut], "lvl")) == [
        (0x19, 20, 0)]

    # The settings are the user's from now on.
    room.rif_module_door_locked = False
    done, _names_kept, waiting = convert.convert_objects([room, shut])
    assert not done["door"] and not room.rif_module_door_locked, done


@test(order=304)
def test_convert_leaves_what_it_cannot_make_a_door_of():
    """No shut shape, three shapes, or a strategy that is not a door's."""
    _ensure_door_properties()
    convert = _load_convert()
    _clear_scene()
    # Opened without Import Morph: the strategy is there, the shape is not.
    bare = _opened_cube("Lvl_Bare", avp_obj_flags=0x200, avp_tag="Bare",
                        avp_strat_type=50, avp_strat_name="door",
                        avp_door_flags=0x02)
    triple, _shut = _opened_door("Triple")
    _opened_cube("Lvl_Triple_morph1", avp_tag="Triple_morph1",
                 avp_type="morph", avp_morph_parent="Triple",
                 avp_morph_index=1)
    switched, _shut = _opened_door("Switched", avp_strat_type=59,
                                   avp_type="switch",
                                   avp_switch_kind="switch_door")
    done, _names_kept, waiting = convert.convert_objects(
        list(bpy.context.scene.objects))
    assert not done["door"], done
    assert not (bare.rif_module_door or triple.rif_module_door
                or switched.rif_module_door)
    # Other doors of the level have their shut shapes, so Import Morph was
    # ticked and this one has none in the file.
    assert dict(waiting) == {"door with no second shape": 1,
                             "door with more than two shapes": 1,
                             "door with a switch of its own": 1,
                             "behavior": 1}, dict(waiting)
    said = convert._summary(done, waiting)
    assert ("Doors left as plain modules: 1 worked by a switch of their own, "
            "1 with more than two shapes, 1 with a door's behavior and no "
            "second shape in the file") in said, said
    assert "Not converted: 1 behavior(s)" in said, said

    # No shut shape in the whole level: Import Morph was not ticked.
    _clear_scene()
    _opened_cube("Lvl_Bare", avp_obj_flags=0x200, avp_tag="Bare",
                 avp_strat_type=50, avp_strat_name="door", avp_door_flags=0x02)
    done, _names_kept, waiting = convert.convert_objects(
        list(bpy.context.scene.objects))
    assert dict(waiting) == {"door without its shut shape": 1}, dict(waiting)
    assert "Import Morph in BlendRIF" in convert._summary(done, waiting)


@test(order=300)
def test_convert_gives_the_world_the_sky_and_abilities_of_the_level():
    """The export writes them back as the file had them, and once only."""
    operators = load_operators()
    convert = _load_convert()
    from rif.chunks.environment_settings import unpack_bits

    for name in ("rif_stars_in_sky", "rif_predator_grappling_hook",
                 "rif_marine_jetpack"):
        if not hasattr(bpy.types.World, name):
            setattr(bpy.types.World, name,
                    bpy.props.BoolProperty(default=False))
    if not hasattr(bpy.types.World, "rif_sky_colour"):
        bpy.types.World.rif_sky_colour = bpy.props.FloatVectorProperty(
            subtype="COLOR", size=3, min=0.0, max=1.0,
            default=(0.0129, 0.0129, 0.0129))
    _clear_scene()
    scene = bpy.context.scene
    scene.world = bpy.data.worlds.new("Sky")
    scene.world.use_nodes = True
    level = bpy.data.collections.new("Lvl")
    scene.collection.children.link(level)
    level["avp_env_level_name"] = "Lvl"
    level.objects.link(_opened_rooms([None])[0])
    for name, value in (("sky_red", 30), ("sky_green", 30), ("sky_blue", 60),
                        ("stars_in_sky", 1), ("predator_grappling_hook", 1),
                        ("marine_jetpack", 0)):
        level[f"avp_env_avpenvir_{name}"] = value
    # 256 to one step of 255, so this is 3.
    level["avp_env_ambience_value"] = 655
    # A creature opened beside it. Its file has a name and a light, but no room.
    creature = bpy.data.collections.new("Marine")
    scene.collection.children.link(creature)
    creature["avp_env_level_name"] = "Marine"
    creature["avp_env_ambience_value"] = 25600
    creature.objects.link(_opened_cube("Marine_Body", avp_obj_flags=0x400))
    try:
        # A World without a Background node takes all but the general light.
        bare = bpy.data.worlds.new("Bare")
        bare.use_nodes = True
        for node in list(bare.node_tree.nodes):
            if node.type == "BACKGROUND":
                bare.node_tree.nodes.remove(node)
        whole = scene.world
        scene.world = bare
        given = convert.convert_level_settings(scene)
        assert given == ("sky", "abilities"), given
        scene.world = whole
        assert convert.convert_level_settings(scene) == (
            "sky", "abilities", "general light")
        general = rif_lighting.world_ambient_level(
            *operators._world_color_strength(bpy.context))
        assert general == 3, general
        settings = operators._envir_settings(bpy.context)
        assert settings["sky_colour"] == (30, 30, 60), settings
        bits = unpack_bits(settings["bits"])
        assert bits["stars_in_sky"] and bits["predator_grappling_hook"], bits
        assert not bits["marine_jetpack"], bits
        # The user's from now on.
        scene.world.rif_stars_in_sky = False
        assert not convert.convert_level_settings(scene)
        assert not scene.world.rif_stars_in_sky
        # Two levels: whose sky would it be?
        del scene.world[convert.CONVERTED_PROP]
        other = bpy.data.collections.new("Other")
        scene.collection.children.link(other)
        other["avp_env_level_name"] = "Other"
        other.objects.link(_opened_cube("Other_Room", avp_obj_flags=0x200))
        assert not convert.convert_level_settings(scene)
        # Six files of the game have no record of their sky. The game then takes
        # a light grey, no stars and no extras. Their general light is there.
        bpy.data.collections.remove(other)
        for name in [key for key in level.keys() if "avpenvir" in key]:
            del level[name]
        level["avp_env_ambience_value"] = 2048
        assert convert.convert_level_settings(scene) == (
            "sky", "abilities", "general light")
        general = rif_lighting.world_ambient_level(
            *operators._world_color_strength(bpy.context))
        assert general == 8, general
        settings = operators._envir_settings(bpy.context)
        assert settings["sky_colour"] == (200, 200, 200), settings
        bits = unpack_bits(settings["bits"])
        assert not bits["stars_in_sky"] and not bits["marine_jetpack"], bits
    finally:
        for collection in (level, creature, bpy.data.collections.get("Other")):
            if collection is not None:
                bpy.data.collections.remove(collection)


@test(order=302)
def test_doors_whose_names_differ_only_in_capitals_are_told_apart():
    """Each gets its own shut shape, and a name in other capitals still fits."""
    _ensure_door_properties()
    convert = _load_convert()
    _clear_scene()
    upper, upper_shut = _opened_door("Gate")
    lower, lower_shut = _opened_door("gate")
    other, other_shut = _opened_door("Hatch")
    other_shut["avp_morph_parent"] = "HATCH"
    # A module that has no second shape must not take the one of a module
    # whose name is the same but for its capitals.
    plain = _opened_cube("Lvl_Lock", avp_obj_flags=0x200, avp_tag="Lock")
    locked, locked_shut = _opened_door("lock")
    done, _names_kept, waiting = convert.convert_objects(
        list(bpy.context.scene.objects))
    assert done["door"] == 4 and not waiting, (done, waiting)
    assert upper_shut.parent == upper and lower_shut.parent == lower
    assert other_shut.parent == other
    assert locked_shut.parent == locked and not plain.rif_module_door
