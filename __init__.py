"""Aliens vs Predator RIF Exporter — Blender Extension entry point."""
from . import avp_level, i18n, operators


def register():
    """Register all addon operators and menus."""
    operators.register()
    # Opening an existing level, keeping its copy in the .blend, Sync, and the export that writes only what changed.
    avp_level.register()
    # Translations last: a language table is only useful once the interface it
    # describes exists, and registering it first would have nothing to name.
    i18n.register()


def unregister():
    """Unregister all addon operators and menus."""
    i18n.unregister()
    avp_level.unregister()
    operators.unregister()
