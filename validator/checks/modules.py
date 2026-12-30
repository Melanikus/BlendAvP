"""Module layout, visibility link, and AI cluster rules."""


def _module_layout_problems(context, objs, hierarchy, visibility=None):
    """Return a list of things wrong with the level's modules, worst first.

    One source of truth: the export warnings and the Validate Level command
    both read this, so they can never drift apart. An empty list means the
    layout is one the engine expects.
    """
    from ..validator_functions_library import _module_meshes, _world_box
    from ..collector_adapter import _has_generators
    # A Simple Object is not a module: it is a mesh with the placed-object
    # switches on it, kept out of the placeable-marker system so the AvP Object
    # panel stays available. `_gather_meshes` cannot tell the two apart, so the
    # filter belongs here rather than there.
    objs = _module_meshes(objs)

    problems = []
    count = len(objs)
    if count < 2:
        # A lone module is a legitimate level: the engine loads it and the room
        # is visible, which is all a block-out needs. The caveat below only
        # matters when something has to spawn, so it is reported when the scene
        # actually holds a generator -- warning on every fresh scene that has one
        # module said "this is wrong" about work in progress.
        if _has_generators(context):
            problems.append(
                f"Only one module. The engine will not create an NPC while the "
                f"generator's module is visible, and with a single module every "
                f"generator is always visible -- so Mixed Enemy and Default "
                f"Enemy can never spawn. Add a second module so the generator "
                f"can sit in one and be out of sight of the other")
        return problems

    # Either way of linking counts. The Outliner tree is one, each module's
    # Links list is the other, and a level that used only the second was being
    # told it had linked nothing.
    linked = {name for name, peers in (visibility or {}).items() if peers}
    if not hierarchy and len(linked) < 2:
        problems.append(
            f"{count} modules and no links, so no module names any other and "
            f"each one renders on its own: you will see only the room you stand "
            f"in. Link them either by parenting in the Outliner or by filling "
            f"in each module's Links list, and leave a generator's module "
            f"unlinked so it stays out of sight")

    if visibility is not None and linked and len(linked) < count:
        lonely = sorted(obj.name for obj in objs if obj.name not in linked)
        if lonely:
            problems.append(
                "These modules are linked to nothing and will only ever be "
                "visible from inside themselves: "
                + ", ".join(lonely[:4])
                + ". Add them to a Links list, or parent them")

    # Module boxes overlapping is normal: a connector is built to sit inside the
    # corridor it joins, and on a level that plays correctly five pairs overlap
    # by 37% of the smaller box. Reporting that was reporting the content as a
    # defect, so the check is gone. Only modules that touch nothing are named.
    boxes = [(obj.name, _world_box(obj)) for obj in objs]
    boxes = [(name, box) for name, box in boxes if box is not None]
    isolated = []
    for index, (name, box) in enumerate(boxes):
        low, high = box
        touches = False
        for other, (other_name, other_box) in enumerate(boxes):
            if index == other:
                continue
            o_low, o_high = other_box
            gaps = [min(high[a], o_high[a]) - max(low[a], o_low[a])
                    for a in range(3)]
            if any(gap < -0.001 for gap in gaps):
                continue
            touches = True
        if not touches:
            isolated.append(name)

    if isolated:
        problems.append(
            "Modules touch nothing, so the player falls into empty space beside "
            "them: " + ", ".join(isolated[:4]))
    return problems


def _visibility_link_problems(context, objs, hierarchy):
    """Return what is wrong with the Links lists, worst first.

    `VMDARRAY` is the visibility script the engine runs for a module, and the exporter
    builds it from these names. A name that no longer matches a module is dropped
    silently (`_visibility_links`), so a stale entry costs the author a room that never
    draws from its neighbour, with nothing in the level to point at the cause.
    """
    from ..validator_functions_library import _module_meshes
    from ...placeables import PLACEABLE_PROP
    from ...rif.ai_clusters import master_map, node_of

    objs = _module_meshes(objs)
    exported = {obj.name for obj in objs}
    in_scene = {obj.name: obj for obj in context.scene.objects}
    master_of = master_map(objs)
    # `_build_hierarchy` returns None when nothing is parented, so the Outliner test
    # below has to treat that as "no neighbours" rather than as an error.
    hierarchy = hierarchy or {}
    problems = []

    # Links are made symmetric by `_visibility_links`, so a module named by someone
    # else already has visibility even with an empty list of its own. Checking only the
    # outgoing list would warn about every module on the far side of a one-way entry.
    named_by_someone = set()
    for obj in objs:
        for link in getattr(obj, "rif_module_links", ()):
            name = (link.target_name or "").strip()
            if name:
                named_by_someone.add(name)

    for obj in objs:
        seen = set()
        for link in getattr(obj, "rif_module_links", ()):
            name = (link.target_name or "").strip()
            if not name:
                continue
            if name in seen:
                if getattr(obj, "rif_links_as_listed", False):
                    continue
                problems.append(
                    f"{obj.name!r} lists {name!r} twice. The file would carry a "
                    f"duplicate entry, which retail also does, so this is tidying "
                    f"rather than a fault")
                continue
            seen.add(name)

            other = in_scene.get(name)
            if other is None:
                problems.append(
                    f"{obj.name!r} links to {name!r}, which is not in the scene. "
                    f"The link is dropped without a word and the module loses that "
                    f"part of its visibility")
            elif name not in exported:
                problems.append(
                    f"{obj.name!r} links to {name!r}, which is not exported as a "
                    f"module"
                    + (" (it is a placeable)" if other.get(PLACEABLE_PROP) else "")
                    + ". The engine would never see the link")
            elif ((getattr(other, "rif_ai_master", "") or "").strip()
                  and node_of(master_of, objs.index(other))
                  != node_of(master_of, objs.index(obj))):
                problems.append(
                    f"{obj.name!r} links to {name!r}, which belongs to another AI "
                    f"cluster. Visibility is per module, so the link works, but the "
                    f"AI already treats that cluster as one room")

        # No list entry and no Outliner neighbour: the module sees only itself. Legal,
        # and a module that is genuinely alone should stay that way -- but it is also
        # what an unfinished level looks like.
        if (not seen and obj.name not in named_by_someone
                and obj.name not in hierarchy
                and not any(parent == obj.name for parent in hierarchy.values())):
            problems.append(
                f"{obj.name!r} has no visibility links and no Outliner neighbours, "
                f"so it is drawn only while the player stands inside it")

    return problems


def _ai_cluster_problems(context, objs):
    """Return what is wrong with the scene's AI clusters, worst first.

    The master is stored by name, so a rename or a deletion leaves a name that matches
    nothing. The loader drops such a slave without a word (`wpchunk.cpp:540-570`), which
    means the level loads and behaves as if no cluster had been asked for -- so this is
    the only place the author finds out.
    """
    from ...placeables import PLACEABLE_PROP, is_ai_cluster_module

    exported = {obj.name: obj for obj in objs}
    in_scene = {obj.name: obj for obj in context.scene.objects}
    problems = []

    for obj in objs:
        wanted = (getattr(obj, "rif_ai_master", "") or "").strip()
        if not wanted:
            continue
        if wanted == obj.name:
            problems.append(
                f"{obj.name!r} names itself as its cluster head, which the "
                f"loader refuses")
            continue

        master = in_scene.get(wanted)
        if master is None:
            problems.append(
                f"{obj.name!r} names {wanted!r} as its cluster head, and no "
                f"object of this scene has that name. The link is dropped without a "
                f"word and the module stays its own AI node")
            continue
        if wanted not in exported:
            problems.append(
                f"{obj.name!r} names {wanted!r} as its cluster head, but that "
                f"object is not exported as a module")
            continue
        if not is_ai_cluster_module(master):
            why = ("a placeable" if master.get(PLACEABLE_PROP) is not None
                   else "a child of a door or of a fragmenting object"
                   if getattr(master, "parent", None) is not None
                   else "not a module")
            problems.append(
                f"{obj.name!r} names {wanted!r} as its cluster head, but that "
                f"object cannot be a module: it is {why}")
            continue
        head_of_master = (getattr(master, "rif_ai_master", "") or "").strip()
        if head_of_master:
            problems.append(
                f"{obj.name!r} names {wanted!r} as its cluster head, but "
                f"{wanted!r} is itself a slave of {head_of_master!r}. A cluster head "
                f"cannot be a member, and the engine would drop the link")

    return problems
