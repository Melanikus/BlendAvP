"""Shared helpers and test framework for the BlendAvP Blender suite.

Tests live in the ``test_*.py`` domain modules. This module owns the
package loader, scene and chunk helpers, UI stand-ins, the registration
decorator, and the runner. It deliberately defines no test cases.
"""
import os
import struct
import sys
import time
import traceback
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace


def _locate_rif_package():
    """Make `import rif` resolve regardless of how this script is launched.

    Tries, in order:
      1. Plain import — works when cwd or sys.path already has rif_exporter/.
      2. __file__-relative — works with `blender --background --python`.
      3. Installed addon lookup via addon_utils — works from the Text Editor
         when the extension is installed and enabled (the normal workflow).
      4. Blender's user/system addon script paths.

    Returns the directory that was added to sys.path, or None on failure.
    """
    # 1. Already importable?
    try:
        import rif  # noqa: F401
        return "(already on sys.path)"
    except ImportError:
        pass

    # 2. __file__-relative (real filesystem script).
    here = None
    try:
        here = os.path.dirname(os.path.abspath(__file__))
    except NameError:
        here = None
    if here and os.path.basename(here) == "tests":
        root = os.path.dirname(here)
        if os.path.isdir(os.path.join(root, "rif")):
            if root not in sys.path:
                sys.path.insert(0, root)
            return root

    # 3. Installed addon lookup (Blender Text Editor workflow).
    try:
        import addon_utils
        for mod in addon_utils.modules():
            short = mod.__name__.split(".")[-1].lower()
            if short != "rif_exporter":
                continue
            pkg_dir = os.path.dirname(os.path.abspath(mod.__file__))
            if os.path.isdir(os.path.join(pkg_dir, "rif")):
                if pkg_dir not in sys.path:
                    sys.path.insert(0, pkg_dir)
                return pkg_dir
    except Exception:
        pass

    # 4. Fallback: scan Blender's addon script paths.
    try:
        import bpy
        for base in bpy.utils.script_paths(subdir="addons"):
            cand = os.path.join(base, "rif_exporter")
            if os.path.isdir(os.path.join(cand, "rif")):
                if cand not in sys.path:
                    sys.path.insert(0, cand)
                return cand
    except Exception:
        pass

    return None


_RIF_PATH = _locate_rif_package()
if _RIF_PATH is None:
    print("=" * 72)
    print("FATAL: could not locate the 'rif' package.")
    print("Install and enable the RIF Exporter extension first, or run this")
    print("script from the command line with:")
    print("  blender --background --python tests/run_tests_from_disk.py")
    print("=" * 72)
    sys.exit(1)

try:
    import bpy
    from mathutils import Matrix, Quaternion, Vector
    HAS_BPY = True
except ImportError:
    bpy = None
    Quaternion = None
    HAS_BPY = False

# Directory name of the add-on, used to import it as a package. Derived from the
# file's own path rather than hard-coded: the folder has been renamed once
# already (`avp_rif_exporter` became `BlendAvP`), and a literal here silently
# turned every operator-based test into a skip.
_TESTS_FILE = os.path.abspath(__file__)
_PACKAGE_DIR = os.path.dirname(os.path.dirname(_TESTS_FILE))
_PARENT_DIR = os.path.dirname(_PACKAGE_DIR)
PACKAGE_NAME = os.path.basename(_PACKAGE_DIR)


class SkipTest(Exception):
    """Raised by tests that cannot run in the current environment."""


def load_package_module(relative_name):
    """Import one of the add-on's modules fresh from disk.

    A long-lived Blender session keeps `rif.builder` and friends in
    `sys.modules`, so editing them on disk has no effect on the running
    interpreter — the tests keep exercising the OLD code and report failures
    that were already fixed.

    The module is loaded as a **top-level** module with the add-on directory on
    `sys.path`, not as `avp_rif_exporter.rif.builder`. Going through the package
    does not work: `import a.b.c` consults the parent package's attribute before
    `sys.modules`, so a stale parent hands back the OLD module, and dropping the
    parents would re-execute `avp_rif_exporter/__init__.py`, which imports
    `operators` and registers the add-on a second time. Importing `rif.builder`
    directly avoids both problems, and `rif` is importable as a top-level
    package anyway — that is how `_locate_rif_package` sets things up.

    Every fresh `rif.*` module shares one `sys.modules` entry, so the copies the
    tests hold stay mutually consistent.
    """
    import importlib

    for directory in (_PARENT_DIR, _PACKAGE_DIR):
        if directory not in sys.path:
            sys.path.insert(0, directory)

    # Drop the whole top-level package so nothing stale survives; importing the
    # requested module then pulls its dependencies from disk again.
    for cached in list(sys.modules):
        if cached == "rif" or cached.startswith("rif."):
            sys.modules.pop(cached, None)
    importlib.invalidate_caches()
    return importlib.import_module(relative_name)


def load_operators():
    """Return this add-on's `operators` module.

    `operators` uses relative imports (`from .rif.types import ...`), so it only
    imports as a submodule of the add-on package.

    Inside Blender the add-on may already be imported, and then its live module
    must be reused: importing a second copy would make the tests compare results
    produced by different module objects. The match has to be on the package
    name, not just the final component — Blender itself ships `cycles.operators`,
    and matching on `.operators` alone handed the tests that module, which then
    failed with "module 'cycles.operators' has no attribute ...".
    """
    import importlib

    wanted = f"{PACKAGE_NAME}.operators"
    if wanted in sys.modules:
        return sys.modules[wanted]
    for name, module in list(sys.modules.items()):
        if name == "operators" and getattr(module, "__package__", None) == PACKAGE_NAME:
            return module
        if name.endswith(".operators") and \
                getattr(module, "__package__", None) == PACKAGE_NAME:
            return module

    for directory in (_PARENT_DIR, _PACKAGE_DIR):
        if directory not in sys.path:
            sys.path.insert(0, directory)
    for candidate in (wanted, "operators"):
        try:
            return importlib.import_module(candidate)
        except ImportError:
            continue
    raise SkipTest("cannot import the add-on's operators module")


def load_validator():
    """Return this add-on's `validator` package.

    The package is imported under the add-on's package name, so the rule
    modules and the operator class are the same objects the add-on uses.
    """
    import importlib

    wanted = f"{PACKAGE_NAME}.validator"
    if wanted in sys.modules:
        return sys.modules[wanted]
    for directory in (_PARENT_DIR, _PACKAGE_DIR):
        if directory not in sys.path:
            sys.path.insert(0, directory)
    return importlib.import_module(wanted)


def load_validator_module(relative_name):
    """Return one validator submodule, for example `"checks.objects"`."""
    import importlib

    validator = load_validator()
    return importlib.import_module(f"{validator.__name__}.{relative_name}")


# Modules are imported fresh from disk so the tests never measure stale code
# left in `sys.modules` by a long-lived Blender session (see
# `load_package_module`). This must come after that helper is defined.
_builder = load_package_module("rif.builder")
_types = load_package_module("rif.types")
rif_lighting = load_package_module("rif.lighting")

build_rif_bytes = _builder.build_rif_bytes
build_rif_multi = _builder.build_rif_multi
build_rif_level = _builder.build_rif_level
_convert_orientation = _builder._convert_orientation
POLY_BITMAP_MASK = _builder.POLY_BITMAP_MASK
POLY_UV_HI_MASK = _builder.POLY_UV_HI_MASK
BITMAP_IDX_PROP = _builder.BITMAP_IDX_PROP

blender_to_rif_axis = _types.blender_to_rif_axis
rif_to_blender_axis = _types.rif_to_blender_axis
meters_to_rif = _types.meters_to_rif
uv_to_rif_pixels = _types.uv_to_rif_pixels
RIF_UNITS_PER_METER = _types.RIF_UNITS_PER_METER
DEFAULT_UV_PIXELS = _types.DEFAULT_UV_PIXELS

# ------------------------------------------------------------------ framework

_TESTS = []
_TEST_NAMES = set()


def test(fn=None, *, order=None):
    """Register a test at an explicit, stable execution position."""
    def register(function):
        if function.__name__ in _TEST_NAMES:
            raise RuntimeError(f"duplicate test name: {function.__name__}")
        _TEST_NAMES.add(function.__name__)
        if order is not None:
            function._rif_test_order = order
        _TESTS.append(function)
        return function

    if fn is None:
        return register
    return register(fn)


CHUNK_HEADER_BYTES = 12
MP_SPAWN_FLAGS = 0x48002801        # MULTIPLAYERSTART | ADVANCED | marine | predator
NPC_FLAGS = 0x00003801             # the commonest fixed-NPC flag word in retail

# ------------------------------------------------------------------ helpers

def _clear_scene():
    """Remove all objects and mesh/material data from the current scene.

    Order matters. Objects go first while the depsgraph is coherent: removing a
    mesh that an object still references, then the object, is what makes Blender
    tear down render batches for a datablock that is mid-draw, and the symptom is
    a crash inside `DRW_cache_free_old_batches` / `DEG_iterator_objects_next`
    with no Python frames — which is a Blender bug, not a test failure.
    """
    if bpy is None:
        return
    for obj in list(bpy.data.objects):
        try:
            bpy.data.objects.remove(obj, do_unlink=True)
        except (ReferenceError, RuntimeError):
            pass
    for mesh in list(bpy.data.meshes):
        try:
            bpy.data.meshes.remove(mesh)
        except (ReferenceError, RuntimeError):
            pass
    for mat in list(bpy.data.materials):
        try:
            bpy.data.materials.remove(mat)
        except (ReferenceError, RuntimeError):
            pass

    # Flush the dependency graph once, after the batch of removals, instead of
    # once per datablock.
    try:
        bpy.context.view_layer.update()
    except (AttributeError, RuntimeError):
        pass


def _make_cube(name="Cube", size=1.0, location=(0.0, 0.0, 0.0)):
    """Create a cube mesh object; return the object."""
    _clear_scene()
    bpy.ops.mesh.primitive_cube_add(size=size, location=location)
    obj = bpy.context.active_object
    obj.name = name
    return obj


def _make_cubes(count, prefix="Cube"):
    """Create N cubes at spaced X locations; return them in order."""
    _clear_scene()
    objs = []
    for i in range(count):
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(i * 2.0, 0, 0))
        obj = bpy.context.active_object
        obj.name = f"{prefix}{i}"
        objs.append(obj)
    return objs


def _new_cube_mesh(name="CubeMesh"):
    """Return a new cube mesh datablock without clearing the scene.

    `_make_cube` clears everything first, so it cannot be used to build several
    objects in one test. This creates just the mesh, leaving the caller free to
    make as many objects as it needs.
    """
    bpy.ops.mesh.primitive_cube_add(size=1.0)
    created = bpy.context.active_object
    mesh = created.data
    mesh.name = name
    bpy.data.objects.remove(created, do_unlink=True)
    return mesh


def _new_quad_mesh(name, corners=None):
    """Return a one-quad mesh; default is the unit square in the XY plane."""
    if corners is None:
        corners = ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
                   (1.0, 1.0, 0.0), (0.0, 1.0, 0.0))
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(corners, [], [(0, 1, 2, 3)])
    mesh.update()
    return mesh


def _make_plate(name="Plate", dims=(2.0, 0.1, 0.3)):
    """Create an asymmetric plate at origin; return the object."""
    _clear_scene()
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, 0))
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = dims
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    return obj


def _find_chunk(data, ident):
    """Return (index, total_size) for the first occurrence of ident."""
    marker = ident.encode("ascii").ljust(8, b"\0")
    idx = data.find(marker)
    if idx < 0:
        return -1, 0
    size = struct.unpack_from("<I", data, idx + 8)[0]
    return idx, size


def _find_all_chunks(data, ident):
    """Return list of (index, total_size) for every occurrence of ident."""
    marker = ident.encode("ascii").ljust(8, b"\0")
    results = []
    pos = 0
    while True:
        idx = data.find(marker, pos)
        if idx < 0:
            break
        size = struct.unpack_from("<I", data, idx + 8)[0]
        results.append((idx, size))
        pos = idx + 8
    return results


def _walk_chunks(data, start=0, end=None):
    """Yield (identifier, payload_start, payload_end) for every chunk in a range.

    A flat scan cannot tell a shape's own children from the next shape's, so
    tests that compare a vertex list with its polygon list need the nesting.
    """
    if end is None:
        end = len(data)
    offset = start
    while offset + CHUNK_HEADER_BYTES <= end:
        ident = data[offset:offset + 8].rstrip(b"\x00").decode("latin-1")
        size = struct.unpack_from("<I", data, offset + 8)[0]
        if size < CHUNK_HEADER_BYTES or offset + size > end:
            return
        yield ident, offset + CHUNK_HEADER_BYTES, offset + size
        yield from _walk_chunks(data, offset + CHUNK_HEADER_BYTES, offset + size)
        offset += size


def _chunk_payload(data, ident):
    """Return payload bytes of the first matching chunk."""
    idx, size = _find_chunk(data, ident)
    if idx < 0:
        return b""
    return data[idx + CHUNK_HEADER_BYTES:idx + size]


def _all_chunk_payloads(data, ident):
    """Return the payload bytes of every matching chunk.

    `_find_all_chunks` reports the chunk HEADER offset and its total size, so
    the payload starts 12 bytes in. Slicing `data[start:start + span]` instead
    includes the identifier and the size field, which shifts every record by
    four bytes and turns the following chunk's header into record data — the
    reader then reports nonsense indices and vertex numbers rather than a
    structural error.
    """
    return [data[start + CHUNK_HEADER_BYTES:start + span]
            for start, span in _find_all_chunks(data, ident)]


def _read_i32(data, off):
    return struct.unpack_from("<i", data, off)[0]


def _read_u32(data, off):
    return struct.unpack_from("<I", data, off)[0]


def _read_f32(data, off):
    return struct.unpack_from("<f", data, off)[0]


def _read_i32x3(data, off):
    return struct.unpack_from("<3i", data, off)


def _shphead1_bounds(payload):
    """Extract (max_xyz, min_xyz) from SHPHEAD1 payload."""
    max_xyz = (_read_i32(payload, 36), _read_i32(payload, 44),
               _read_i32(payload, 52))
    min_xyz = (_read_i32(payload, 40), _read_i32(payload, 48),
               _read_i32(payload, 56))
    return max_xyz, min_xyz


def _objhead1_location(payload):
    """Extract (x, y, z) location from OBJHEAD1 payload (offset 20)."""
    return _read_i32x3(payload, 20)


def _decode_poly_colour(colour):
    """Reproduce the community importer's uv_idx decoder."""
    if colour & POLY_UV_HI_MASK:
        return ((colour & POLY_UV_HI_MASK) << 4) | (colour >> 16)
    return colour >> 16


def _iter_poly_records(shppolys_payload):
    """Yield (engine, normal_idx, flags, colour, vert_ind) per 36-byte record."""
    count = len(shppolys_payload) // 36
    for i in range(count):
        off = i * 36
        yield (
            _read_i32(shppolys_payload, off),
            _read_i32(shppolys_payload, off + 4),
            _read_i32(shppolys_payload, off + 8),
            _read_u32(shppolys_payload, off + 12),
            struct.unpack_from("<5i", shppolys_payload, off + 16),
        )


def _iter_uv_records(uv_payload):
    """Yield list of (u, v) lists — one per poly."""
    num = _read_u32(uv_payload, 0)
    off = 4
    for _ in range(num):
        count = _read_u32(uv_payload, off)
        off += 4
        uvs = []
        for _ in range(count):
            u = _read_f32(uv_payload, off)
            v = _read_f32(uv_payload, off + 4)
            uvs.append((u, v))
            off += 8
        yield uvs


def _shphead1_of(data, shape_index=0):
    """Return the (index, size) of the Nth SHPHEAD1 in the buffer."""
    hits = _find_all_chunks(data, "SHPHEAD1")
    assert len(hits) > shape_index, "SHPHEAD1 not found"
    return hits[shape_index]


def _reference_vertex_intensity(vertex, normal, lights, base_colour,
                                light_scale=rif_lighting.ONE_FIXED):
    """Independent port of Kshape.c::VertexIntensity_Standard_Opt.

    Written straight from the C so a typo in rif/lighting.py cannot hide
    behind the same typo here. ``shrd`` is ``(a*b) // 65536`` — floor
    division — and ``DIV_FIXED`` keeps the full 32-bit ``a << 16``.
    """
    def shrd(a, b):
        return (a * b) // 65536

    def trunc_div(a, b):
        q = abs(a) // abs(b)
        return q if (a < 0) == (b < 0) else -q

    def wrap32(value):
        value &= 0xFFFFFFFF
        return value - 0x100000000 if value >= 0x80000000 else value

    blue_i = (base_colour & 255) * 257
    green_i = ((base_colour >> 8) & 255) * 257
    red_i = ((base_colour >> 16) & 255) * 257

    vx, vy, vz = vertex
    nx, ny, nz = normal
    for light in lights:
        lx, ly, lz = light["location"]
        rng = light.get("range", 20000)
        bright = light.get("brightness", rif_lighting.ONE_FIXED)
        colour = light.get("colour", 0xFFFFFF)

        tlx, tly, tlz = lx - vx, ly - vy, lz - vz
        dx, dy, dz = abs(tlx), abs(tly), abs(tlz)
        if dx > dy:
            dist = dx + ((dy + dz) >> 2) if dx > dz else dz + ((dy + dx) >> 2)
        else:
            dist = dy + ((dx + dz) >> 2) if dy > dz else dz + ((dx + dy) >> 2)
        if dist >= rng:
            continue

        bor = trunc_div(bright << 16, rng)
        idot = shrd(rng - dist, bor)
        if dist > 0:
            dot = (shrd(int(round(nx * rif_lighting.ONE_FIXED)), tlx)
                   + shrd(int(round(ny * rif_lighting.ONE_FIXED)), tly)
                   + shrd(int(round(nz * rif_lighting.ONE_FIXED)), tlz))
            if dot > 0:
                idot = (trunc_div(wrap32(idot * dot), dist) + idot // 4) // 2
            else:
                idot //= 8

        red_i += shrd(idot, ((colour >> 16) & 255) * 257)
        green_i += shrd(idot, ((colour >> 8) & 255) * 257)
        blue_i += shrd(idot, (colour & 255) * 257)

    return ((min(red_i >> 8, 255) << 16)
            | (min(green_i >> 8, 255) << 8)
            | min(blue_i >> 8, 255))


def _sources_under_package():
    """Return every .py file in the add-on, for the icon scan."""
    root = Path(_PACKAGE_DIR)
    return [p for p in root.rglob("*.py") if "__pycache__" not in p.parts]


class _PanelHost:
    """Minimal `self` for calling a panel's draw() outside Blender's UI."""

    def __init__(self, layout):
        self.layout = layout


class _RecordingLayout:
    """Stand-in for a UILayout that records calls and checks icon names."""

    def __init__(self, record_icons=False):
        self.calls = []
        self.record_icons = record_icons
        self._valid_icons = None
        if record_icons:
            function = bpy.types.UILayout.bl_rna.functions["label"]
            self._valid_icons = {item.identifier
                                 for item in function.parameters["icon"]
                                 .enum_items}

    def reset(self):
        """Forget the recorded calls, keeping the icon set."""
        self.calls = []

    def _check_icon(self, icon):
        if icon is None or not self._valid_icons:
            return
        assert icon in self._valid_icons, \
            f"draw() used an icon Blender does not have: {icon!r}"

    def label(self, text="", icon=None, **_kwargs):
        """Record a label, checking its icon."""
        self._check_icon(icon)
        self.calls.append(("label", text))

    def prop(self, data, name, **_kwargs):
        """Record a property, forcing the field to resolve."""
        if isinstance(name, str):
            getattr(data, name)   # raises when the field does not exist
        self.calls.append(("prop", name))

    def box(self):
        """Return a nested layout that records into the same list."""
        return self

    def row(self, **_kwargs):
        """Return a nested layout that records into the same list."""
        return self

    def column(self, **_kwargs):
        """Return a nested layout that records into the same list."""
        return self

    def separator(self, **_kwargs):
        """Record a separator."""
        self.calls.append(("separator", None))

    def operator(self, idname="", text="", icon=None, **_kwargs):
        """Record an operator entry, checking its icon."""
        self._check_icon(icon)
        self.calls.append(("operator", idname))

    def menu(self, idname="", text="", icon=None, **_kwargs):
        """Record a submenu entry, checking its icon."""
        self._check_icon(icon)
        self.calls.append(("menu", idname))


class _ReportRecorder:
    """Minimal operator stand-in that records report() calls."""

    def __init__(self):
        self.reports = []

    def report(self, levels, message):
        """Record one report call."""
        self.reports.append((tuple(levels), message))

    def warnings(self):
        """Return the messages reported at WARNING level."""
        return [m for levels, m in self.reports if "WARNING" in levels]


class _FakeExportSettings:
    """Stands in for the export operator, which Blender will not let us create.

    `RIF_OT_export()` raises "bpy_struct.__new__(struct): expected a single
    argument" in real Blender — the offline stub allowed it, so this is another
    place the stub was more permissive than Blender. The layout lives in a
    module-level function precisely so it can be exercised with this stand-in.
    """

    def __init__(self, mode="LEVEL", custom_name=False):
        self.export_mode = mode
        self.link_mode = "OUTLINER"
        self.use_custom_name = custom_name
        self.level_name = "custom"
        self.global_scale = 1.0
        self.override_shape_flags = False
        self.shape_flags_override = 0
        self.export_selected_only = False


def _draw_export(module, mode, custom_name=False):
    """Return the property names the export layout draws for one mode."""
    layout = _RecordingLayout(record_icons=True)
    module._draw_export_settings(
        layout, _FakeExportSettings(mode, custom_name=custom_name))
    return [name for kind, name in layout.calls if kind == "prop"]


def _export_rna():
    """Return the export operator's settings, keyed by identifier.

    Two things have to be right, and both cost a round of debugging:

    * the class must be registered, or `bpy.ops.export_scene.rif` does not
      resolve at all;
    * the settings are NOT in `cls.bl_rna.properties`. That is the RNA of the
      operator *type* and lists only base fields (`bl_idname`, `bl_options`, …)
      even after registration. They live behind the operator itself, via
      `bpy.ops.export_scene.rif.get_rna_type().properties`.
    """
    operators = load_operators()
    cls = operators.RIF_OT_export
    if not cls.is_registered:
        bpy.utils.register_class(cls)
    rna = bpy.ops.export_scene.rif.get_rna_type()
    return {prop.identifier: prop for prop in rna.properties}


def _vmdarray_peers(data):
    """Return the peer indices listed by each VMDARRAY, in file order."""
    result = []
    for payload in _all_chunk_payloads(data, "VMDARRAY"):
        count = struct.unpack_from("<I", payload, 0)[0]
        result.append([struct.unpack_from("<4i", payload, 4 + 16 * k)[0]
                       for k in range(count)])
    return result


def _adjmdlep_entries(data):
    """Return [(peer, flags, (x, y, z)), ...] for each ADJMDLEP."""
    result = []
    for payload in _all_chunk_payloads(data, "ADJMDLEP"):
        count = struct.unpack_from("<I", payload, 0)[0]
        entries = []
        for k in range(count):
            index, flags = struct.unpack_from("<2i", payload, 4 + 20 * k)
            point = struct.unpack_from("<3i", payload, 12 + 20 * k)
            entries.append((index, flags, point))
        result.append(entries)
    return result


def _title_case(phrase):
    """Return the Title Case form of a phrase, by the panel's text contract."""
    small = {"a", "an", "and", "as", "at", "but", "by", "for", "from", "in",
             "into", "nor", "of", "on", "onto", "or", "per", "the", "to", "up",
             "via", "with"}
    acronyms = {"AI", "AvP", "FMV", "NPC", "RIM", "UV", "SMK", "RIF", "HUD", "ID"}
    words = phrase.split()
    last = len(words) - 1
    result = []
    for index, word in enumerate(words):
        bare = word.strip("()[]")
        if bare.upper() in acronyms:
            result.append(word.replace(bare, bare.upper()))
        elif 0 < index < last and word.lower() in small:
            result.append(word.lower())
        elif word[:1].isupper() or not word[:1].isalpha():
            result.append(word)
        else:
            result.append(word[:1].upper() + word[1:])
    return " ".join(result)


def _ensure_trigger_properties():
    """Register the destruction fields the strategy reads, as the addon does."""
    if not hasattr(bpy.types.Object, "rif_destructible"):
        bpy.types.Object.rif_destructible = bpy.props.BoolProperty(default=False)
    if not hasattr(bpy.types.Object, "rif_integrity"):
        bpy.types.Object.rif_integrity = bpy.props.IntProperty(default=1)
    if not hasattr(bpy.types.Object, "rif_trigger_explosion"):
        bpy.types.Object.rif_trigger_explosion = bpy.props.StringProperty(
            default="0")
    if not hasattr(bpy.types.Object, "rif_fragment_sound"):
        bpy.types.Object.rif_fragment_sound = bpy.props.StringProperty(
            default="")
    if not hasattr(bpy.types.Object, "rif_object_mass"):
        bpy.types.Object.rif_object_mass = bpy.props.IntProperty(default=50)
    if not hasattr(bpy.types.Object, "rif_video_screen"):
        bpy.types.Object.rif_video_screen = bpy.props.BoolProperty(default=False)
    if not hasattr(bpy.types.Object, "rif_light_indestructible"):
        bpy.types.Object.rif_light_indestructible = bpy.props.BoolProperty(
            default=False)


def _strategy_fields(chunk):
    """Return (strategy_type, type_id, mass, integrity) from an AVPSTRAT chunk."""
    payload = chunk.payload()
    integrity = _read_i32(payload, 32) & 0x7FFFFFFF
    return (_read_i32(payload, 8), _read_i32(payload, 20),
            _read_i32(payload, 28), integrity)


def _ensure_surface_properties():
    """Give `bpy.types.Material` the surface flags the addon registers."""
    for name in ("rif_material_transparent", "rif_material_two_sided",
                 "rif_material_unlit", "rif_material_invisible"):
        if not hasattr(bpy.types.Material, name):
            setattr(bpy.types.Material, name, bpy.props.BoolProperty(default=False))


def _ensure_anim_properties():
    """Give `bpy.types.Object` the object-level animation properties."""
    if hasattr(bpy.types.Object, "rif_texanims"):
        return

    class _TestAnimFrame(bpy.types.PropertyGroup):
        """One frame: the name of its own UV layer."""

        uv_layer: bpy.props.StringProperty(default="")

    class _TestAnimTrack(bpy.types.PropertyGroup):
        """One object-level track bound to a material."""

        material: bpy.props.PointerProperty(type=bpy.types.Material)
        base_uv: bpy.props.StringProperty(default="")
        speed_fps: bpy.props.FloatProperty(default=2.0)
        uv_interpolation: bpy.props.BoolProperty(default=False)
        loop: bpy.props.BoolProperty(default=True)
        frames: bpy.props.CollectionProperty(type=_TestAnimFrame)
        preview_frame: bpy.props.IntProperty(default=0)

    bpy.utils.register_class(_TestAnimFrame)
    bpy.utils.register_class(_TestAnimTrack)
    bpy.types.Object.rif_texanims = bpy.props.CollectionProperty(
        type=_TestAnimTrack)


def _copy_uv_layer(obj, name, shift=(0.0, 0.0)):
    """Return a new UV layer holding the active layer plus a (u, v) shift."""
    source = obj.data.uv_layers.active
    values = [0.0] * (2 * len(obj.data.loops))
    source.data.foreach_get("uv", values)
    for index in range(0, len(values), 2):
        values[index] += shift[0]
        values[index + 1] += shift[1]
    layer = obj.data.uv_layers.new(name=name)
    layer.data.foreach_set("uv", values)
    return layer


def _animated_cube(frame_shifts, speed=2.0, uv_interpolation=False, loop=True):
    """Return a cube with an object-level track and one layer per given frame."""
    _ensure_anim_properties()
    _ensure_surface_properties()
    _ensure_trigger_properties()
    obj = _make_cube()
    material = bpy.data.materials.new("Animated")
    material.use_nodes = True
    obj.data.materials.clear()
    obj.data.materials.append(material)
    base = obj.data.uv_layers.active
    track = obj.rif_texanims.add()
    track.material = material
    track.base_uv = base.name
    track.speed_fps = speed
    track.uv_interpolation = uv_interpolation
    track.loop = loop
    for number, shift in enumerate(frame_shifts, start=1):
        layer = _copy_uv_layer(obj, f"RIF_Anim_{number:02d}", shift)
        frame = track.frames.add()
        frame.uv_layer = layer.name
    return obj, material, track


def _anim_records(payload):
    """Parse a TEXTANIM payload into `(poly, num_verts, sequences)` tuples."""
    count = _read_i32(payload, 0)
    at = 4
    records = []
    for _ in range(count):
        poly = _read_i32(payload, at)
        num_seq = _read_i32(payload, at + 8)
        num_verts = _read_i32(payload, at + 12)
        at += 24
        sequences = []
        for _seq in range(num_seq):
            speed = _read_i32(payload, at)
            flags = _read_i32(payload, at + 4)
            num_frames = _read_i32(payload, at + 8)
            at += 20
            textures = [_read_i32(payload, at + 4 * index)
                        for index in range(num_frames)]
            at += 4 * num_frames
            uvs = [_read_i32(payload, at + 4 * index)
                   for index in range(num_frames * 6)]
            at += 24 * num_frames
            sequences.append({"speed": speed, "flags": flags,
                              "num_frames": num_frames,
                              "textures": textures, "uvs": uvs})
        records.append((poly, num_verts, sequences))
    return records


def _ensure_link_properties():
    """Give `bpy.types.Object` the Links collection the addon normally registers."""
    if hasattr(bpy.types.Object, "rif_module_links"):
        return

    class _TestModuleLink(bpy.types.PropertyGroup):
        """Stand-in for the addon's link entry, which the panel edits by name."""

        target_name: bpy.props.StringProperty()
        hidden_rows: bpy.props.IntProperty(default=-1, min=-1)

    bpy.utils.register_class(_TestModuleLink)
    bpy.types.Object.rif_module_links = bpy.props.CollectionProperty(
        type=_TestModuleLink)
    bpy.types.Object.rif_links_as_listed = bpy.props.BoolProperty(
        default=False)


def _ensure_module_stub_properties():
    """Register the module properties the cluster filter reads.

    The harness imports the package instead of enabling the addon, so these do not
    exist; a stand-in with the same name and default is enough for the filter.
    """
    if not hasattr(bpy.types.Object, "rif_object_type"):
        bpy.types.Object.rif_object_type = bpy.props.StringProperty(
            default="MODULE")
    if not hasattr(bpy.types.Object, "rif_module_door"):
        bpy.types.Object.rif_module_door = bpy.props.BoolProperty(default=False)
    if not hasattr(bpy.types.Object, "rif_fragments"):
        bpy.types.Object.rif_fragments = bpy.props.BoolProperty(default=False)


def _ensure_ai_master_property():
    """Give `bpy.types.Object` the cluster field the addon normally registers.

    The tests import the package by path instead of enabling the addon, so none of the
    `rif_*` properties exist. Production code reads them with `getattr` and a default,
    which is why that never mattered; a value has to be set, so the field has to exist.
    It holds the master's NAME, like the Links list.
    """
    if not hasattr(bpy.types.Object, "rif_ai_master"):
        bpy.types.Object.rif_ai_master = bpy.props.StringProperty(default="")


def _register_test_classes(*classes):
    """Register Blender classes for one test and return the new registrations.

    Tests that load a fresh copy of `placeables` deal with fresh Python class
    objects. The caller gets back only the classes it actually registered, so
    its `finally` block can undo exactly that work and leave an add-on's own
    registration alone.
    """
    registered = []
    for cls in classes:
        if not cls.is_registered:
            bpy.utils.register_class(cls)
            registered.append(cls)
    return registered


def _unregister_test_classes(registered):
    """Undo only the class registrations returned by _register_test_classes."""
    for cls in reversed(list(registered)):
        if cls.is_registered:
            bpy.utils.unregister_class(cls)


@contextmanager
def _placeable_environment(placeables):
    """Yield RIF_PlaceableSettings with its classes and pointer installed."""
    missing = object()
    previous = getattr(bpy.types.Object, "rif_placeable", missing)
    group = placeables.RIF_PlaceableSettings
    registered = _register_test_classes(placeables.RIF_SwitchTarget, group)
    try:
        bpy.types.Object.rif_placeable = bpy.props.PointerProperty(type=group)
        yield group
    finally:
        if previous is missing:
            if hasattr(bpy.types.Object, "rif_placeable"):
                del bpy.types.Object.rif_placeable
        else:
            bpy.types.Object.rif_placeable = previous
        _unregister_test_classes(registered)


def _set_placeable(obj, kind, placeables, *, with_settings=True):
    """Set the marker property, and by default the settings kind too."""
    obj[placeables.PLACEABLE_PROP] = kind
    if with_settings:
        obj.rif_placeable.kind = kind
    return obj


def _new_placeable_marker(name, kind, placeables, *, collection=None,
                          with_settings=True):
    """Create and link an empty placeable marker and return it."""
    obj = bpy.data.objects.new(name, None)
    target = bpy.context.collection if collection is None else collection
    target.objects.link(obj)
    return _set_placeable(obj, kind, placeables, with_settings=with_settings)


def _alt_location_marker(owner, name, placeables,
                         location=(0.0, 0.0, 0.0)):
    """Create a parented Alternate Location marker under owner."""
    marker = _new_placeable_marker(
        name, placeables.KIND_ALT_LOCATION, placeables, with_settings=False)
    marker.parent = owner
    marker.matrix_parent_inverse.identity()
    marker.location = location
    return marker


def _stand_in(**attributes):
    """Return a mutable attribute bag for tests that only set fields."""
    return SimpleNamespace(**attributes)


def _waypoint_marker(name, location, size=0.4):
    """Return a mesh object marked as an AvP waypoint marker.

    `_collect_waypoints` reads the box from the mesh and the centre from
    `matrix_world`, so a plain cube with the placeable property is enough.
    """
    placeables = load_package_module("placeables")
    half = size / 2.0
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(
        [(-half, -half, -half), (half, -half, -half), (half, half, -half),
         (-half, half, -half), (-half, -half, half), (half, -half, half),
         (half, half, half), (-half, half, half)],
        [], [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4),
             (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)])
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.location = location
    obj[placeables.PLACEABLE_PROP] = placeables.KIND_WAYPOINT
    bpy.context.view_layer.update()
    return obj


def _cubes_at(locations):
    """Create one unit cube per location; return them in order.

    _make_cube clears the scene, so building a multi-object level with it
    destroys each previous cube. Both cubes come from one _make_cubes call,
    then get moved, and the depsgraph is updated so matrix_world reflects the
    new positions.
    """
    objs = _make_cubes(len(locations))
    for obj, location in zip(objs, locations):
        obj.location = location
    bpy.context.view_layer.update()
    return objs


def _make_fragment_pair():
    """Return (parent, piece) ready for the fragment export path."""
    _ensure_module_stub_properties()
    parent, piece = _cubes_at([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)])
    parent.rif_fragments = True
    piece.parent = parent
    return parent, piece


def _module_world_boxes(data):
    """Return [(origin, (min), (max))] per module, in world RIF mm.

    Origin comes from OBJHEAD1, bounds from SHPHEAD1, paired through
    shape_id_no. Used to prove that a change of representation leaves the
    module exactly where it was.
    """
    shapes = {}
    for payload in _all_chunk_payloads(data, "SHPHEAD1"):
        file_id = struct.unpack_from("<i", payload, 20)[0]
        bounds = struct.unpack_from("<6i", payload, 36)
        shapes[file_id] = ((bounds[1], bounds[3], bounds[5]),
                           (bounds[0], bounds[2], bounds[4]))
    out = []
    for payload in _all_chunk_payloads(data, "OBJHEAD1"):
        origin = struct.unpack_from("<3i", payload, 20)
        shape_id = struct.unpack_from("<i", payload, 56)[0]
        low, high = shapes[shape_id]
        out.append((origin,
                    tuple(origin[a] + low[a] for a in range(3)),
                    tuple(origin[a] + high[a] for a in range(3))))
    return out


def _suspend_viewport_shading():
    """Switch viewports to a shading mode that keeps no render batches.

    Returns a list of (space, previous_type) to hand back to
    `_restore_viewport_shading`.

    The suite creates and deletes hundreds of objects in a few seconds. In
    RENDERED or MATERIAL shading each one builds GPU render batches, and tearing
    those down while the viewport draws crashes Blender inside
    `DRW_cache_free_old_batches` / `DEG_iterator_objects_next` with no Python
    frame in the report. WIREFRAME keeps no such cache, so the churn becomes
    harmless. Blender in background mode has no viewports and this is a no-op.
    """
    saved = []
    try:
        windows = bpy.context.window_manager.windows
    except AttributeError:
        return saved
    for window in windows:
        for area in getattr(window.screen, "areas", []):
            if area.type != "VIEW_3D":
                continue
            for space in area.spaces:
                if getattr(space, "type", None) != "VIEW_3D":
                    continue
                try:
                    previous = space.shading.type
                    space.shading.type = "WIREFRAME"
                    saved.append((space, previous))
                except (AttributeError, TypeError):
                    continue
    return saved


def _restore_viewport_shading(saved):
    """Put each viewport's original shading mode back."""
    for space, previous in saved:
        try:
            space.shading.type = previous
        except (AttributeError, ReferenceError, TypeError):
            pass


def _ensure_fragment_sound_property():
    """Give `bpy.types.Object` the fields the importer fills in.

    The addon registers `rif_fragment_sound` as an enum and
    `rif_fragment_sound_wav` as the plain string beside it; the tests import the
    package by path, so a stand-in of each is registered here. The string stand-in
    is enough for both, because the builder only ever reads them as text.
    """
    if not hasattr(bpy.types.Object, "rif_fragment_sound"):
        bpy.types.Object.rif_fragment_sound = bpy.props.StringProperty(default="")
    if not hasattr(bpy.types.Object, "rif_fragment_sound_wav"):
        bpy.types.Object.rif_fragment_sound_wav = bpy.props.StringProperty(
            default="")
    if not hasattr(bpy.types.Object, "rif_fragment_copies"):
        bpy.types.Object.rif_fragment_copies = bpy.props.IntProperty(default=1)


def _shape_rifs_folder():
    """Return the installed shape_rifs folder, or None when the game is absent."""
    import os

    root = os.environ.get("RIF_EXPORTER_ROOT") or os.getcwd()
    folder = os.path.join(root, "game", "Aliens versus Predator Classic",
                          "shape_rifs")
    return folder if os.path.isdir(folder) else None


def _write_png(path, colour):
    """Write a 1x1 PNG at `path` with the given RGBA bytes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    image = bpy.data.images.new(path.stem + "_src", width=1, height=1, alpha=True)
    image.pixels = [value / 255.0 for value in colour]
    image.filepath_raw = str(path)
    image.file_format = "PNG"
    image.save()
    bpy.data.images.remove(image)


def _image_filepath(material):
    """Return the resolved file a material's image node points at, or ''."""
    node = next((entry for entry in material.node_tree.nodes
                 if entry.type == "TEX_IMAGE"), None)
    image = node.image if node is not None else None
    if image is None or not image.filepath:
        return ""
    return str(Path(bpy.path.abspath(image.filepath)).resolve())


def _ensure_track_properties():
    """Give `bpy.types.Object` the track fields the builder reads."""
    import bpy as _bpy

    defaults = {
        "rif_track_enabled": _bpy.props.BoolProperty(default=False),
        "rif_track_loop": _bpy.props.BoolProperty(default=False),
        "rif_track_playing_at_start": _bpy.props.BoolProperty(default=False),
        "rif_track_loop_back_forth": _bpy.props.BoolProperty(default=False),
        "rif_track_smoothing": _bpy.props.BoolProperty(default=False),
        "rif_track_seconds": _bpy.props.FloatProperty(default=1.0),
        "rif_track_object_offset": _bpy.props.FloatVectorProperty(size=3),
        "rif_track_end": _bpy.props.PointerProperty(type=_bpy.types.Object),
        "rif_module_fan": _bpy.props.BoolProperty(default=False),
        "rif_track_sections": _bpy.props.IntProperty(default=3),
        "rif_track_turn_degrees": _bpy.props.FloatProperty(default=120.0),
        "rif_fan_strength": _bpy.props.FloatProperty(default=1.0),
        "rif_fan_speed_seconds": _bpy.props.FloatProperty(default=10.0),
        "rif_fan_slow_seconds": _bpy.props.FloatProperty(default=10.0),
    }
    for name, prop in defaults.items():
        if not hasattr(_bpy.types.Object, name):
            setattr(_bpy.types.Object, name, prop)


def _fan_wind_direction(start, end):
    """Port of `GetFanWindDirection` (Objsetup.cpp:1120-1153) on runtime quats.

    `start` and `end` are `(x, y, z, w)` file quats; the conversion the loader
    does (negate x, y and z) is applied here, so the result is the world vector
    `Dynamics.c` pushes objects along.
    """
    import math

    def mul(a, b):
        return int(a * b / 65536)

    def trunc_div(a, b):
        quotient = abs(a) // abs(b)
        return quotient if (a >= 0) == (b >= 0) else -quotient

    def runtime(quat):
        x, y, z, w = quat
        return (int(-x * 65536), int(-y * 65536), int(-z * 65536),
                int(w * 65536))

    x1, y1, z1, w1 = runtime(start)
    x2, y2, z2, w2 = runtime(end)
    t1 = mul(z1 - y1, y2 - z2)
    t2 = mul(-w1 + x1, w2 + x2)
    t3 = mul(-w1 - x1, y2 + z2)
    t4 = mul(z1 + y1, w2 - x2)
    t5 = mul(z1 - x1, x2 - y2)
    t6 = mul(z1 + x1, x2 + y2)
    t7 = mul(-w1 + y1, w2 - z2)
    t8 = mul(-w1 - y1, w2 + z2)
    s = t6 + t7 + t8
    t = trunc_div(t5 + s, 2)
    vx, vy, vz = t2 + t - s, t3 + t - t8, t4 + t - t7
    if t1 + t - t6 > 0:
        vx, vy, vz = -vx, -vy, -vz
    length = math.sqrt(vx * vx + vy * vy + vz * vz)
    assert length > 1e-9, "zero-length wind direction"
    return (round(vx / length, 3), round(vy / length, 3), round(vz / length, 3))


def _ensure_alt_properties():
    """Give `bpy.types.Object` the alternate location fields the builder reads."""
    if not hasattr(bpy.types.Object, "rif_alt_group"):
        bpy.types.Object.rif_alt_group = bpy.props.IntProperty(default=0)
    for name, default in (("rif_module_fan", False),
                          ("rif_track_enabled", False),
                          ("rif_module_plat_lift", False),
                          ("rif_placed_switch", False)):
        if not hasattr(bpy.types.Object, name):
            setattr(bpy.types.Object, name,
                    bpy.props.BoolProperty(default=default))


def _rim_rgba(width, height, transparent=()):
    """Return top-down RGBA8 bytes, with holes where (x, y) is in transparent."""
    out = bytearray()
    for y in range(height):
        for x in range(width):
            if (x, y) in transparent:
                out += bytes((0, 0, 0, 0))
            else:
                out += bytes((x * 20 % 256, y * 40 % 256, 90, 255))
    return bytes(out)


def run_all():
    """Run all registered tests, printing PASS/FAIL/SKIP per test.

    Deliberately does NOT call _clear_scene() in a finally block: deleting
    Blender objects that may still be referenced by a running operator can
    trigger an access violation in MSVCP140.dll. Each test helper does its
    own scene cleanup at the start instead.

    Viewport shading is suspended for the duration because the object churn
    otherwise crashes Blender while it draws; see `_suspend_viewport_shading`.
    """
    if not HAS_BPY:
        print("bpy not importable — run this script inside Blender.")
        return False

    # The tests import the package by path rather than enabling the addon, so the
    # object properties the addon registers do not exist. Production code reads them
    # defensively; a pointer has to be set, so it has to be registered.
    _ensure_ai_master_property()

    saved_shading = _suspend_viewport_shading()

    passed = 0
    failed = 0
    skipped = 0
    start = time.time()

    ordered = sorted(_TESTS, key=lambda fn: (
        getattr(fn, "_rif_test_order", sys.maxsize), fn.__name__))
    for test_fn in ordered:
        name = test_fn.__name__
        try:
            test_fn()
            print(f"  PASS  {name}")
            passed += 1
        except SkipTest as exc:
            print(f"  SKIP  {name}: {exc}")
            skipped += 1
        except AssertionError as exc:
            print(f"  FAIL  {name}: {exc}")
            failed += 1
        except Exception as exc:
            print(f"  ERROR {name}: {exc}")
            traceback.print_exc()
            failed += 1

    duration = time.time() - start
    total = len(_TESTS)
    _restore_viewport_shading(saved_shading)
    print(f"\n{passed}/{total} passed, {failed} failed, "
          f"{skipped} skipped ({duration:.2f}s)")
    return failed == 0
