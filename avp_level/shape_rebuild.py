# Written 2026-12-12 for the AvP port.
"""A SHAPE ONLY THE LEVEL FILE CHANGED, BUILT AGAIN: Sync from level file shows the file's new shape in Blender as the import shows it.

Another editor (or AvPx, or a hand) changed a shape in the level file, and Blender didn't: Sync builds that object's mesh again the way
the import built it (shape_processor.process_shape, with the options the import recorded), in the object's own place.
What it never does, so nothing is read or made that the import didn't read or make:
- read the disk: a texture comes only from the images the import loaded (the level's record names them). A texture the .blend hasn't
  loaded refuses the rebuild of that object, and Blender keeps showing the old shape, said in words;
- make or change a material: each face takes a material the .blend already has (the object's own first), or the rebuild is refused;
- lose Blender's own work: an object whose mesh was changed in Blender (even an edit Export doesn't write) is never rebuilt;
- change anything before Sync's "nothing has been changed" line: the new mesh is built on a temporary object, in a collection no
  scene shows, and removed again (discard) if the Sync is refused. Only after the line does the object take it (put_in_place).
"""

import bpy

from .config import BITMAP_MODES, PivotMode
from .geometry import mark_source_shape
from .material_copies import counted_name
from .memory_textures import MemoryTextures, game_path
from .shape_processor import ImportContext, process_shape
from .textures import TextureResolution

OPTIONS = "import_options"                            # in the level's record: what the import built its meshes with
MISSING_MARK = "avp_blender_plugin_missing_texture"   # geometry.build_mesh's mark on a missing texture's material
TEXTURE_EDITS = "avp_blender_plugin_texture_edits"    # on an object: textures picked in Blender (texture_picker.py)


class NotRebuilt(Exception):
    """The object's shape can't be built again here; its words say why."""


def recorded_options(record):
    """The import's options a shape is built again with, checked (a .blend can come from anyone). NotRebuilt when there are none."""
    options = record.get(OPTIONS)
    if options is None or not isinstance(record.get("import_id"), str):
        raise NotRebuilt("it was imported by an add-on older than this rebuild")
    if (not isinstance(options, dict) or not isinstance(options.get("base"), str) or not 0 < len(options["base"]) <= 255
            or options.get("bitmap_mode") not in {mode[0] for mode in BITMAP_MODES}
            or not isinstance(options.get("import_materials"), bool) or not isinstance(options.get("auto_smooth"), bool)):
        raise NotRebuilt("the level's record keeps import options this can't use")
    return options


def as_imported(obj, saved):
    """True when the object's mesh is exactly what its record's baseline says (nothing changed in Blender, not even an edit Export
    doesn't write): only then may it be replaced."""
    from .vertex_export import baseline_coordinates, coordinate_bytes, mesh_signature
    if obj.data.shape_keys is not None or obj.get(TEXTURE_EDITS) or mesh_signature(obj.data) != saved.get("signature"):
        return False
    try:
        return coordinate_bytes(obj.data) == baseline_coordinates(saved, len(obj.data.vertices), obj.name)
    except (ValueError, KeyError, TypeError):
        return False


class _LoadedTextures(MemoryTextures):
    """The textures the import loaded, and no other. A texture the level's record doesn't name is "not found", as at an import without
    it; geometry.build_mesh then asks for its missing-texture material. Nothing is read from the disk."""

    def __init__(self, names):
        # MemoryTextures' own start looks through the game's packs on the disk: not called, on purpose
        self.root, self.entries, self.names, self.memory, self.images = "", {}, {}, 0, {}
        for key, name in (names.items() if isinstance(names, dict) else ()):
            image = bpy.data.images.get(name) if isinstance(key, str) and isinstance(name, str) else None
            if image is not None and image.packed_file is not None:   # the import packs every image it loads
                self.images[key] = image

    def resolve(self, name, raw_name, stats):
        key = game_path(raw_name or name)
        if key not in self.images:
            raise ValueError(f"Texture not loaded in this .blend: {key}")
        return TextureResolution(image=self.images[key], source_path=key, via="memory")


def _shows(material, image):
    tree = material.node_tree
    return tree is not None and any(node.type == 'TEX_IMAGE' and node.image == image for node in tree.nodes)


class _KeptMaterials(dict):
    """geometry.build_mesh's material cache, standing in for materials.get_material: every face takes a material the .blend already
    has (one of the object's own first, then the one of that name), and one that would have to be made refuses the rebuild. The cache
    always answers, so get_material's own body never runs: no material is made, and none is changed."""

    def __init__(self, own, marks):
        super().__init__()
        self.own = [material for material in own if material is not None]
        self.marks = marks   # each material handed out: its missing-texture mark before, put back by Rebuilds

    def __contains__(self, key):
        return True

    def __getitem__(self, key):
        name, _, _, image = key   # (name, png, colour, image), as get_material keys its cache
        for material in self.own + [bpy.data.materials.get(name)]:
            if material is None:
                continue
            if image is not None:
                # a texture's material: one showing that very image (the object's own may carry a name made unique at its import)
                if not _shows(material, image) or (material not in self.own and counted_name(material) != name):
                    continue
            elif counted_name(material) != name:
                continue
            self.marks.setdefault(material, material.get(MISSING_MARK))
            return material
        raise NotRebuilt("its shape in the level file now uses a texture or material this .blend doesn't have")


class Rebuilds:
    """The meshes one Sync builds again, each on a temporary object until the line is crossed."""

    def __init__(self):
        self.made = []      # (the level's object, the temporary object holding its new mesh)
        self.marks = {}     # material: its missing-texture mark before (build_mesh writes one on a missing texture's material)
        self.collection = None

    def build(self, obj, record, scan, head, shape, number, scale, token, rest, modifiers):
        """Build obj's shape again from the level file: `head` is its object there (number `number` among the file's objects), `shape`
        its shape, `rest` its Blender place for the file's place, `token` its shape's new token. Returns its new vertex baseline (the
        record's placement for it, with the saved `modifiers`); NotRebuilt, in words, when it can't be built, with nothing left made."""
        from .operator import _USE_ROTATION, _UV_INT16
        from .vertex_export import baseline
        options = recorded_options(record)
        try:
            to_place = rest.inverted()
        except ValueError:
            raise NotRebuilt("the level's record keeps a place for it that can't be undone") from None
        if self.collection is None:
            self.collection = bpy.data.collections.new("AvP Sync rebuild (temporary)")
        ctx = ImportContext(
            base=options["base"], scale=scale, bmp_names=scan.bmp_names, tex_idx=_LoadedTextures(record.get("texture_images")),
            bm_mode=options["bitmap_mode"], uv_int16_mode=_UV_INT16, mat_cache=_KeptMaterials(obj.data.materials, self.marks),
            matchimg_index=scan.matchimg_index, rif_index={}, ext_cache={}, ext_stats=None,
            # built in world space (no centre), then put in the object's own frame below: how the import centred it doesn't matter
            pivot_mode=PivotMode.NONE, use_rotation=_USE_ROTATION, clrlookp_table=scan.clrlookp_table,
            placed_positions=scan.placed_positions, all_objects=scan.all_obj_headers, level_hint=scan.level_name,
            import_materials=options["import_materials"])
        before = set(bpy.data.meshes)
        try:
            name = process_shape(shape, head, number, ctx, self.collection)
        except (NotRebuilt, ValueError, RuntimeError, KeyError) as error:
            for mesh in set(bpy.data.meshes) - before:
                if mesh.users == 0:
                    bpy.data.meshes.remove(mesh)
            if isinstance(error, NotRebuilt):
                raise
            raise NotRebuilt(f"its shape in the level file can't be shown ({error})") from error
        holder = self.collection.objects.get(name) if name else None
        if holder is None:
            raise NotRebuilt("its shape in the level file has no face Blender can show")
        self.made.append((obj, holder))
        mesh = holder.data
        mesh.transform(to_place @ holder.matrix_basis)   # world space, then the object's own: it keeps its place
        mesh.update()
        if options["auto_smooth"]:
            mesh.shade_smooth()   # what the import's Auto Smooth does to a mesh (its modifier is on the object, and stays)
        mark_source_shape(holder, token)
        return dict(baseline(holder), matrix=[value for row in rest for value in row], modifiers=modifiers)

    def put_in_place(self):
        """After the line: each object takes its new mesh, keeping the old mesh's name when nothing else uses the old one."""
        for obj, holder in self.made:
            old, mesh = obj.data, holder.data
            obj.data = mesh
            bpy.data.objects.remove(holder)
            if old.users == 0:
                name = old.name
                bpy.data.meshes.remove(old)
                mesh.name = name
        self.made = []
        self._finish()

    def discard(self):
        """The Sync was refused: every mesh built is removed, so nothing is left changed."""
        for _, holder in self.made:
            mesh = holder.data
            bpy.data.objects.remove(holder)
            if mesh.users == 0:
                bpy.data.meshes.remove(mesh)
        self.made = []
        self._finish()

    def _finish(self):
        # a missing texture's mark is put back as it was: the rebuild never changes a material
        for material, mark in self.marks.items():
            if mark is None:
                if MISSING_MARK in material:
                    del material[MISSING_MARK]
            elif material.get(MISSING_MARK) != mark:
                material[MISSING_MARK] = mark
        self.marks = {}
        if self.collection is not None:
            bpy.data.collections.remove(self.collection)
            self.collection = None
