# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 AdiJager

"""AVP_BlenderPlugin, a fork of AdiJager's BlendRIF.

An Extensions install (Blender 5.2+) takes everything from
blender_manifest.toml, which sits next to this file, so there is no
bl_info dictionary here: the manifest is the single source of metadata
(see the manual, "Converting a Legacy Add-on into an Extension").

All imports inside the package are relative, so the module works both as
`avp_blender_plugin` (legacy install) and as
`bl_ext.<repository>.avp_blender_plugin` (extensions install) without
referring to either name.
"""

import bpy

from . import operator as _operator
from . import avp_panels as _panels
from . import avp_lighting as _lighting
from .avp_fields import clear_display_cache
from .vertex_export import EXPORT_OT_avp_blender_plugin, menu_export
from . import texture_picker as _textures
from . import uv_texture_picker as _uv_textures
from . import texture_import as _texture_import
from . import session_log as _session_log
from . import level_sync as _level_sync

classes = (_operator.classes + _panels.classes + _lighting.classes + _textures.classes
           + _uv_textures.classes + _texture_import.classes + (EXPORT_OT_avp_blender_plugin,)
           + _level_sync.classes)


def _play_saved_tracks():
    """A level saved by an older add-on plays its tracks when opened (track_import.play_on_open), as the import's "Animate Level Tracks"
    says: the import dialog's last settings (its default when it hasn't been used: on, 60 frames a second). Anything that goes wrong is
    logged, and the file stays open as it was."""
    settings = bpy.context.window_manager.operator_properties_last("import_scene.avp_blender_plugin")
    animate = True if settings is None else settings.animate_objects
    fps = 60 if settings is None else settings.animation_fps
    if not animate:
        return
    from .track_import import opening_report, play_on_open
    from .utils import log
    report = []
    for scene in bpy.data.scenes:
        try:
            result = play_on_open(scene, fps)
            for words in result[4]:
                log.warning(words)
            report += opening_report(result)
        except (ValueError, RuntimeError, KeyError, TypeError) as error:
            log.error("Level tracks on opening, scene %s: %s", scene.name, error)
            report.append(f"Level tracks on opening, scene {scene.name}: {error}")
    if report:
        _show_on_screen("Level tracks", report)


def _show_on_screen(title, lines):
    """A pop-up with the lines, where he sees them (Vasquez's SHOULD 2 on 8a373eb: they were only in the console log), once the opened
    file's window is up. A run without a window (background) has none to show."""
    if bpy.app.background:
        return
    # at most 20 lines on the screen (Vasquez's NIT on 1959c98: a level with many tracks would fill it); the rest are in the console's log
    shown = list(lines[:20]) + ([f"and {len(lines) - 20} more in the console"] if len(lines) > 20 else [])

    def show():
        window_manager = bpy.context.window_manager
        if window_manager is not None and window_manager.windows:
            window_manager.popup_menu(lambda menu, _context: [menu.layout.label(text=line[:200]) for line in shown], title=title, icon='INFO')
        return None

    bpy.app.timers.register(show, first_interval=0.5)


@bpy.app.handlers.persistent
def _clear_sources_after_load(*args):
    _panels.stop_door_playback(restore=False)
    _lighting.clear_viewports()
    clear_display_cache()
    _textures.clear_previews()
    _texture_import.clear_root_approvals()
    _uv_textures.start()
    _play_saved_tracks()


def register():
    """Register operators, object panels and import/export menu entries."""
    # the log lives in the add-on's own user folder, and the add-on is the package this folder sits in
    _session_log.start(__package__.rpartition(".")[0])
    _session_log.watch_operators(classes)
    for c in classes:
        bpy.utils.register_class(c)
    bpy.types.Scene.avp_blender_plugin_assign_image_dropdown = bpy.props.BoolProperty(
        name="Assign from the image drop-down", default=True,
        description="Picking this level's RIM image in the UV header assigns it to selected whole source polygons")
    bpy.types.Scene.avp_blender_plugin_auto_repeat_image = bpy.props.BoolProperty(
        name="Auto Repeat Image for tiled faces", default=True,
        description="Enable UV Repeat Image for selected imported polygons whose UVs extend outside 0..1; never disable it")
    bpy.types.Scene.avp_blender_plugin_follow_face_texture = bpy.props.BoolProperty(
        name="UV editor follows the selected face's texture", default=True,
        description="Show the active selected face's RIM image without assigning a texture; leave the view unchanged without an active face")
    _uv_textures.start()
    bpy.types.TOPBAR_MT_file_import.append(_operator.menu_func_import)
    bpy.types.TOPBAR_MT_file_export.append(menu_export)
    bpy.app.handlers.load_post.append(_clear_sources_after_load)


def unregister():
    """Undo everything register() set up."""
    _panels.stop_door_playback()
    for scene in bpy.data.scenes:
        try:
            _lighting.remove_preview(scene)
        except ValueError as error:
            _lighting.log.error("AvP lighting-preview cleanup: %s", error)
    _lighting.clear_viewports()
    _uv_textures.stop()
    _textures.clear_previews()
    _texture_import.clear_root_approvals()
    bpy.types.TOPBAR_MT_file_import.remove(_operator.menu_func_import)
    bpy.types.TOPBAR_MT_file_export.remove(menu_export)
    bpy.app.handlers.load_post.remove(_clear_sources_after_load)
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
    del bpy.types.Scene.avp_blender_plugin_assign_image_dropdown
    del bpy.types.Scene.avp_blender_plugin_auto_repeat_image
    del bpy.types.Scene.avp_blender_plugin_follow_face_texture
    clear_display_cache()
    _session_log.stop()


if __name__ == "__main__":
    register()
