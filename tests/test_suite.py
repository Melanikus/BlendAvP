"""Load every test module and run the suite in its original order.

This module contains no tests itself. It can be imported by
``run_tests_from_disk.py`` or run directly in Blender.
"""
import sys
from pathlib import Path

_PACKAGE_ROOT = Path(__file__).resolve().parent.parent
if str(_PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(_PACKAGE_ROOT))

from tests import tests_functions_library as _library  # noqa: E402
from tests import (  # noqa: E402, F401
    test_format_shape_header,
    test_format_uv_bitmap,
    test_geometry_winding,
    test_format_axes_multi,
    test_format_env_chunks,
    test_format_export_scope,
    test_light_chunks,
    test_prelight,
    test_light_bake,
    test_light_units_ambient,
    test_player_starts,
    test_generator_export,
    test_global_generator,
    test_alt_locations,
    test_ui_placeable_panels,
    test_ui_menus_icons,
    test_ui_export_text,
    test_ai_clusters,
    test_ai_adjacency,
    test_modules_visibility_links,
    test_modules_parenting,
    test_texture_flags_slots,
    test_texture_animation,
    test_texture_library,
    test_fragment_shapes,
    test_sounds,
    test_switch_targets,
    test_destructibles,
    test_tracks_fans_pargenda,
    test_rim_io,
    test_validator_module_rules,
    test_validator_output_rules,
    test_validator_scene_scope,
    test_validator_switch_rules,
    test_validator_mission_objectives,
    test_convert,
)

run_all = _library.run_all


if __name__ == "__main__":
    ok = run_all()
    try:
        import bpy
        _headless = bpy.app.background
    except Exception:
        _headless = True
    if _headless:
        sys.exit(0 if ok else 1)
