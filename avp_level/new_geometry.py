# SPDX-License-Identifier: GPL-3.0-or-later

"""New geometry on an imported module: whether a mesh has any. Its faces are written by whole_shape.py, the module rebuilt whole."""


def has_additions(mesh, saved):
    counts = saved.get("mesh_counts")
    return (isinstance(counts, list) and len(counts) == 4
            and all(type(value) is int and value >= 0 for value in counts)
            and (len(mesh.vertices) > counts[0] or len(mesh.polygons) > counts[2]
                 or len(mesh.loops) > counts[3]))
