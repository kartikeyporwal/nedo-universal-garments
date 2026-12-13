"""Mesh preparation for the textured OmniFabric examples, in metres, Y up."""

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve
import trimesh


def panels(path):
    groups = {}
    scene = trimesh.load_scene(path)
    for node in scene.graph.nodes_geometry:
        transform, name = scene.graph[node]
        mesh = scene.geometry[name]
        mat = getattr(mesh.visual, "material", None)
        if getattr(mat, "baseColorTexture", None) is None:
            continue
        role = "bottom" if ("garment_lower_" in mat.name or mat.name.startswith("short")) else "top"
        groups.setdefault(role, []).append(
            (trimesh.transform_points(mesh.vertices, transform), mesh.faces, mesh.visual.uv, mat)
        )
    if not groups:
        raise ValueError(f"No textured panels in {path}")
    for role, parts in groups.items():
        yield ("dress" if len(groups) == 1 and role == "top" else role), weld(parts)


def weld(parts):
    vertices, faces, uv, materials = zip(*parts)
    xyz = np.vstack(vertices)
    offsets = np.cumsum([0] + list(map(len, vertices)))
    triangles = np.vstack([f + off for f, off in zip(faces, offsets)])
    # CLO exports contain coincident seam vertices and sometimes small seam gaps.
    # Only close gaps at open panel edges. Two draped surfaces touching
    # in their interiors must remain separate (e.g. sleeve against chest).
    tree = cKDTree(xyz)
    i, j = tree.query_pairs(0.00005, output_type="ndarray").T
    if any("upper" in m.name or "lower_" in m.name for m in materials):
        shared = csr_matrix((np.ones(len(i)), (i, j)), shape=(len(xyz),) * 2)
        _, initial = connected_components(shared, directed=False)
        edges = initial[triangles[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)]
        edge, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
        rim = np.isin(initial, edge[counts == 1])
        a, b = tree.query_pairs(0.0015, output_type="ndarray").T
        match = rim[a] & rim[b]
        i, j = np.r_[i, a[match]], np.r_[j, b[match]]
    graph = csr_matrix((np.ones(len(i)), (i, j)), shape=(len(xyz),) * 2)
    n, ids = connected_components(graph, directed=False)
    points = np.column_stack([np.bincount(ids, x) / np.bincount(ids) for x in xyz.T])
    mesh = trimesh.Trimesh(points, ids[triangles], process=False)
    keep = mesh.nondegenerate_faces() & mesh.unique_faces()
    mesh.update_faces(keep)
    # Discard overlapping seam slivers before passing triangles to NeDO.
    count = np.bincount(mesh.edges_unique_inverse)
    if count.max() > 2:
        order = np.argsort(-mesh.area_faces)
        used = np.zeros_like(count)
        original = np.flatnonzero(keep)
        edge_ids = mesh.edges_unique_inverse.reshape(-1, 3)
        for row in order:
            edges = edge_ids[row]
            if np.any(used[edges] == 2):
                keep[original[row]] = False
            else:
                used[edges] += 1
        mesh = trimesh.Trimesh(points, ids[triangles[keep]], process=False)
    if len(np.unique(mesh.faces)) != n:
        raise ValueError("Isolated fabric vertices")
    images = {mat.name: mat.baseColorTexture for mat in materials}
    labels = np.repeat([list(images).index(mat.name) for mat in materials], list(map(len, faces)))
    return mesh, dict(
        ids=ids,
        uv=np.vstack(uv),
        triangles=triangles[keep],
        labels=labels[keep],
        images=list(images.values()),
    )


def boundaries(mesh):
    edges = mesh.edges[np.bincount(mesh.edges_unique_inverse)[mesh.edges_unique_inverse] == 1]
    nxt = dict(edges)
    loops = []
    while nxt:
        start = next(iter(nxt))
        loop = [start]
        while loop[-1] in nxt:
            loop.append(nxt.pop(loop[-1]))
        if len(loop) > 10 and loop[-1] == start:
            loops.append(np.array(loop[:-1]))
    return sorted(loops, key=lambda loop: mesh.vertices[loop, 1].mean())


def ring(mesh, loop, center, u, v):
    # Orient each open boundary using its incident face winding, preserving UV phase.
    p = mesh.vertices[loop]
    d = np.linalg.norm(np.roll(p, -1, axis=0) - p, axis=1)
    angle = 2 * np.pi * (np.cumsum(d) - d) / d.sum()
    axes = np.array([u, v])
    basis = np.column_stack((np.cos(angle), np.sin(angle)))
    a, _, b = np.linalg.svd(basis.T @ (p - p.mean(0)) @ axes.T)
    rotation = a @ np.diag([1, np.sign(np.linalg.det(a @ b))]) @ b
    return center + basis @ rotation @ axes


def layout(mesh, role):
    detected = mesh.metadata.get("openings")
    loops = list(detected.values()) if detected else boundaries(mesh)
    if len(loops) != {"skirt": 2, "bottom": 3, "jacket": 3}.get(role, 4):
        raise ValueError(f"Cannot identify {role} openings: {[len(loop) for loop in loops]}")
    v = mesh.vertices
    pos = np.zeros_like(v)
    hood = False
    if role == "jacket":
        left, right, front = loops
        # Trace from the back of the collar around the open placket and hem.
        border = v[front]
        back = np.argmax(border[:, 1] - 0.35 * border[:, 2])
        front = np.roll(front, -back)
        border = v[front]
        steps = np.linalg.norm(np.roll(border, -1, axis=0) - border, axis=1)
        arc = (np.cumsum(steps) - steps) / steps.sum()
        height = np.clip(np.ptp(border[:, 1]) * 0.88, 0.34, 0.68)
        hem_y = 0.548 - height
        theta = np.linspace(-np.pi / 2, 1.22, 40)
        collar = np.column_stack(
            [0.128 * np.cos(theta), np.full(40, 0.575), 0.109 * np.sin(theta) - 0.05]
        )
        theta = np.linspace(1.35, -np.pi / 2, 64)
        hem = np.column_stack([0.195 * np.cos(theta), np.full(64, hem_y), 0.17 * np.sin(theta) - 0.025])
        side = np.vstack([collar, [0.045, 0.38, 0.161], [0.044, 0.24, 0.147], hem])
        outline = np.vstack([side, side[-2::-1] * [-1, 1, 1]])
        t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(outline, axis=0), axis=1))]
        pos[front] = np.column_stack([np.interp(arc, t / t[-1], c) for c in outline.T])
        for sign, loop in zip([-1, 1], [left, right]):
            width = np.clip(0.9 * np.linalg.norm(v[loop].mean(0) - [0, 1.41, 0]), 0.26, 0.54)
            pos[loop] = ring(
                mesh, loop, [sign * width, 0.466, -0.062], [0, 0.084, 0], [0, 0, -sign * 0.084]
            )
        anchors = []
    elif role == "skirt":
        hem, waist = loops
        length = np.clip(v[waist, 1].mean() - v[hem, 1].mean(), 0.15, 0.94)
        radius = np.clip(np.ptp(v[hem], axis=0).max() * 0.45, 0.18, 0.36)
        pos[hem] = ring(
            mesh, hem, [0, 0.145 - 0.9 * length, -0.03], [radius, 0, 0], [0, 0, -radius * 0.86]
        )
        pos[waist] = ring(mesh, waist, [0, 0.145, -0.025], [0.143, 0, 0], [0, 0, 0.109])
        anchors = waist[::2]
    elif role == "bottom":
        left, right, waist = loops
        legs = sorted([left, right], key=lambda loop: v[loop, 0].mean())
        hem = 0.145 - 0.88 * (v[waist, 1].mean() - v[legs[0], 1].mean())
        pos[waist] = ring(mesh, waist, [0, 0.145, -0.025], [0.143, 0, 0], [0, 0, 0.109])
        for side, loop in zip([-1, 1], legs):
            pos[loop] = ring(mesh, loop, [side * 0.092, hem, -0.047], [0.084, 0, 0], [0, 0, -0.093])
        anchors = waist[::2]
    else:
        neck = loops[-1]
        hem = loops[0] if detected else max(loops[:-1], key=len)
        a, b = [loop for loop in loops[:-1] if loop is not hem]
        arms = sorted([a, b], key=lambda loop: v[loop, 0].mean())
        y = 0.105 if role == "top" else 0.46 - 0.9 * (1.32 - v[hem, 1].mean())
        r = 0.176 if role == "top" else max(0.18, np.ptp(v[hem, 0]) * 0.42)
        pos[hem] = ring(mesh, hem, [0, y, -0.025], [r, 0, 0], [0, 0, -r * 0.85])
        pos[neck] = ring(mesh, neck, [0, 0.551, -0.05], [0.097, 0, 0], [0, 0, 0.09])
        hood = v[neck, 1].mean() > 1.48
        if hood:
            pos[neck] = ring(mesh, neck, [0, 0.642, 0.093], [0.10, 0, 0], [0, -0.12, 0])
        length = 0.16 + 0.9 * max(0, 1.335 - 0.5 * (v[a, 1].mean() + v[b, 1].mean()))
        if detected:
            # A T-posed sleeve extends sideways instead of downwards.
            span = 0.5 * abs(v[b, 0].mean() - v[a, 0].mean())
            length = np.clip(max(length, 0.91 * span), 0.16, 0.54)
        if 0.21 < length < 0.27:
            length = 0.29
        cuff = np.interp(length, [0.18, 0.46], [0.08, 0.052])
        for side, loop in zip([-1, 1], arms):
            pos[loop] = ring(
                mesh, loop, [side * length, 0.466, -0.062], [0, cuff, 0], [0, 0, -side * cuff]
            )
        anchors = []
    fixed = np.concatenate(loops)
    free = np.setdiff1d(np.arange(len(v)), fixed)
    i, j = mesh.edges_unique.T
    w = 1 / np.maximum(mesh.edges_unique_length, 0.006)
    adj = csr_matrix((w, (i, j)), shape=(len(v),) * 2)
    adj = adj + adj.T
    avg = diags(1 / np.asarray(adj.sum(1)).ravel()) @ adj
    lap = diags(np.ones(len(v))) - avg
    pos[free] = spsolve(lap[free][:, free], (avg @ pos)[free])
    return pos, free, avg, anchors, hood


def envelope(p, bottom, hood):
    """Approximate T pose with smooth unions of elliptical tubes."""
    x, y, z = p.T
    if bottom:
        # The inside seams need space even when the thighs are almost touching.
        pelvis = np.sqrt((x * 0.77) ** 2 + (z + 0.032) ** 2 + np.minimum(y - 0.022, 0) ** 2) - 0.117
        legs = (
            np.sqrt(((np.abs(x) - 0.092) * 1.14) ** 2 + (z + 0.047) ** 2 + np.maximum(y, 0) ** 2) - 0.093
        )
        a, b = pelvis, legs
    else:
        radius = np.interp(
            y, [-0.45, 0.10, 0.28, 0.39, 0.48, 0.56], [0.196, 0.15, 0.107, 0.126, 0.11, 0.09]
        )
        a = (
            np.sqrt(
                (x * np.interp(y, [0, 0.2, 0.36], [0.81, 0.84, 0.94])) ** 2
                + (z + np.interp(y, [0.15, 0.36, 0.55], [0.025, 0.022, 0.05])) ** 2
            )
            - radius
        )
        b = np.hypot(y - 0.466, z + 0.062) - np.interp(abs(x), [0.17, 0.46], [0.079, 0.052])
        if hood:
            a = np.minimum(
                np.sqrt((x * 0.9) ** 2 + ((y - 0.64) * 0.78) ** 2 + (z + 0.04) ** 2) - 0.135,
                np.where(y < 0.55, a, np.hypot(a, np.maximum(y - 0.55, 0))),
            )
    return np.minimum(a, b) - 0.012 * np.maximum(0, 1 - np.abs(a - b) / 0.048) ** 2


def inflate(mesh, role):
    p, free, avg, anchors, hood = layout(mesh, role)
    # Expand the harmonic embedding towards a rounded T pose, redistributing
    # samples tangentially to avoid bunching at branch points.
    f = mesh.faces
    scatter = csr_matrix(
        (np.ones(f.size), (f.ravel(), np.repeat(np.arange(len(f)), 3))), shape=(len(p), len(f))
    )
    # Dense fabric needs a slower expansion to keep the sleeve interiors open.
    dense = "openings" in mesh.metadata and len(p) > 7000
    for _ in range(420 if dense else 240):
        a, b, c = p[f].transpose(1, 0, 2)
        normal = scatter @ np.cross(b - a, c - a)
        normal = avg @ (avg @ normal)
        if dense or role == "top" and np.ptp(p[:, 0]) > 0.8:
            normal = avg @ (avg @ normal)
        normal /= np.maximum(1e-12, np.linalg.norm(normal, axis=1, keepdims=True))
        gap = envelope(p, role == "bottom", hood)
        if role == "jacket":
            gap -= 0.032
        smooth = avg @ p - p
        smooth -= 0.14 * normal * (normal * smooth).sum(1, keepdims=True)
        speed = 0.00125 if dense else 0.003
        update = 0.85 * smooth - normal * np.clip(gap[:, None] * 0.35, -speed, speed)
        p[free] += update[free]
    if role not in ("bottom", "skirt"):
        anchors = [
            np.linalg.norm(p - [s * 0.112, 0.538, z], axis=1).argmin()
            for s in [-1, 1]
            for z in [-0.09, -0.04]
        ]
    return p, np.unique(anchors)


def project(body, mesh, points):
    """Resolve initial body contact and spread corrections to adjacent nodes."""
    tree = cKDTree(body.triangles_center)
    i, j = mesh.edges_unique.T
    mat = csr_matrix((np.ones(len(i)), (i, j)), shape=(len(points),) * 2)
    mat = mat + mat.T
    avg = diags(1 / np.asarray(mat.sum(1)).ravel()) @ mat
    for _ in range(12):
        # Restrict expensive point/triangle tests to nearby body faces.
        ids = tree.query(points, k=16)[1]
        q = trimesh.triangles.closest_point(
            body.triangles[ids.ravel()], np.repeat(points, 16, axis=0)
        ).reshape(len(ids), 16, 3)
        delta = points[:, None, :] - q
        best = np.argmin((delta * delta).sum(2), axis=1)
        rows = np.arange(len(ids))
        n = body.face_normals[ids[rows, best]]
        gap = (delta[rows, best] * n).sum(1)
        if gap.min() > 0.003:
            break
        move = n * np.maximum(0.006 - gap[:, None], 0)
        points += 0.55 * move + 0.45 * (avg @ move)
    return points


def combine(parts, body):
    xyz, rest, faces, labels, anchors = [], [], [], [], []
    skin = {}
    offset = 0
    count = 0
    for i, (role, (mesh, display)) in enumerate(parts):
        points, pins = inflate(mesh, role)
        points = project(body, mesh, points)
        xyz.append(points)
        scale = np.full(3, 0.91)
        if role == "bottom" and np.ptp(mesh.vertices[:, 1]) > 0.75:
            scale[1] = 0.82  # keep the trouser cuffs above the heels
        rest.append(mesh.vertices * scale)
        faces.append(mesh.faces + offset)
        labels.append(np.full(len(points), i))
        anchors.append(pins + offset)
        for j, image in enumerate(display["images"]):
            tri = display["triangles"][display["labels"] == j]
            unique, local = np.unique(tri, return_inverse=True)
            skin[f"ids{count}"] = display["ids"][unique] + offset
            skin[f"uv{count}"] = display["uv"][unique]
            skin[f"triangles{count}"] = local.reshape(-1, 3)
            skin[f"image{count}"] = np.asarray(image.convert("RGB"))
            count += 1
        offset += len(mesh.vertices)
    skin["count"] = count
    skin["faces"] = np.vstack(faces)
    return (
        trimesh.Trimesh(np.vstack(rest), skin["faces"], process=False),
        skin,
        np.vstack(xyz),
        np.concatenate(anchors),
        np.concatenate(labels),
    )


def smpl_start(data, reference):
    """Register the example SMPL T pose to a motion's torso without changing its frames."""
    if not np.array_equal(reference["body_triangles"], data["body_triangles"]):
        raise ValueError("Expected the same SMPL topology as the ballet example")
    v = reference["vertices"][0].astype(float)
    # SMPL fingertip landmarks establish the lateral axis, head and ankles the vertical.
    center = (v[2445] + v[5905]) / 2
    x = v[2445] - v[5905]
    x /= np.linalg.norm(x)
    up = v[v[:, 1] > 1.22].mean(0) - v[(v[:, 1] < -0.12) & (v[:, 1] > -0.21)].mean(0)
    z = np.cross(x, up)
    z /= np.linalg.norm(z)
    local = (v - center) @ np.column_stack([x, np.cross(z, x), z])
    torso = (abs(local[:, 0]) < 0.17) & (local[:, 1] > -0.54) & (local[:, 1] < -0.12)
    goal = data["vertices"][0, : len(v)]
    a, b = local[torso], goal[torso]
    u, _, vt = np.linalg.svd((a - a.mean(0)).T @ (b - b.mean(0)))
    rot = u @ np.diag([1, 1, np.sign(np.linalg.det(u @ vt))]) @ vt
    origin = b.mean(0) - a.mean(0) @ rot
    start = data["vertices"][0].copy()
    start[: len(v)] = local @ rot + origin
    # Use garment fitting coordinates for the initial clearance pass.
    scale = 1.26
    offset = np.array([0.01, -0.466 * scale, 0.114])
    normalized = (local - offset) / scale
    return normalized, start, scale, rot, offset @ rot + origin
