"""Convert open, sewn clothing surfaces to the mesh and appearance format used by NeDO."""

from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
import trimesh

FORMATS = {".glb", ".gltf", ".obj", ".ply", ".off", ".stl"}
UNITS = {"m": 1.0, "cm": 0.01, "mm": 0.001, "in": 0.0254}
KINDS = ("auto", "top", "dress", "pants", "skirt", "jacket")


def _surface(mesh):
    visual = mesh.visual
    mat = getattr(visual, "material", None)
    image = getattr(mat, "baseColorTexture", None)
    if image is None:
        image = getattr(mat, "image", None)
    uv = getattr(visual, "uv", None)
    if image is not None and uv is not None and np.isfinite(uv).all():
        return np.asarray(uv), image
    color = getattr(mat, "main_color", None)
    if color is None and visual.kind in ("vertex", "face"):
        color = np.median(visual.vertex_colors, axis=0)
    if color is None:
        color = [51, 127, 150]
    return np.zeros((len(mesh.vertices), 2)), Image.new("RGB", (4, 4), tuple(map(int, color[:3])))


def _weld(xyz, faces, tolerance):
    # OBJ and STL often duplicate every triangle corner. Collapse exact
    # duplicates first to keep radius queries linear in the mesh size.
    points, ids = np.unique(xyz, axis=0, return_inverse=True)
    ids = ids.ravel()
    if tolerance > 0:
        # Duplicate triangles would otherwise hide a real seam by making
        # its edges look like interior edges.
        triangles = np.unique(np.sort(ids[faces], axis=1), axis=0)
        triangles = triangles[(np.diff(triangles, axis=1) > 0).all(axis=1)]
        edges = triangles[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
        unique, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
        rim = np.unique(unique[counts == 1])
        a, b = rim[cKDTree(points[rim]).query_pairs(tolerance, output_type="ndarray")].T
        # Never collapse an existing mesh edge to close a gap.
        existing = set(map(tuple, unique.tolist()))
        valid = np.array([(int(i), int(j)) not in existing for i, j in zip(a, b)], dtype=bool)
        graph = csr_matrix((np.ones(valid.sum()), (a[valid], b[valid])), shape=(len(points),) * 2)
        _, groups = connected_components(graph, directed=False)
        points = np.column_stack([np.bincount(groups, x) / np.bincount(groups) for x in points.T])
        ids = groups[ids]
    return points, ids


def _loops(mesh):
    edges = mesh.edges[np.bincount(mesh.edges_unique_inverse)[mesh.edges_unique_inverse] == 1]
    nxt = dict(edges)
    if len(nxt) != len(edges):
        raise ValueError("branched boundary")
    loops = []
    while nxt:
        start = next(iter(nxt))
        loop = [start]
        while loop[-1] in nxt:
            loop.append(nxt.pop(loop[-1]))
        if loop[-1] != start:
            raise ValueError("broken boundary")
        loops.append(np.array(loop[:-1]))
    return loops


def _perimeter(p):
    return np.linalg.norm(p - np.roll(p, 1, axis=0), axis=1).sum()


def _identify(mesh, kind, up):
    loops = _loops(mesh)
    v = mesh.vertices.view(np.ndarray)
    # Ignore pinholes, but report only genuine boundary cycles as openings.
    loops = [loop for loop in loops if _perimeter(v[loop]) > 0.045]
    if len(loops) not in (2, 3, 4):
        raise ValueError(f"{len(loops)} usable openings")
    centers = np.array([v[loop].mean(0) for loop in loops])
    sizes = np.array([_perimeter(v[loop]) for loop in loops])
    if len(loops) == 2:
        waist = int(sizes.argmin())
        if up != "auto" or max(sizes) / min(sizes) < 1.1:
            waist = int(centers[:, 1].argmax())
        order = [1 - waist, waist]
        names = ["hem", "waist"]
        role = "skirt"
    else:
        # Matching cuffs have similar circumferences and a midpoint near
        # the garment's centerline. Choose them independently of sampling density.
        def score(pair):
            i, j = pair
            others = np.delete(centers, [i, j], axis=0)
            width = np.linalg.norm(centers[i] - centers[j])
            midpoint = (centers[i] + centers[j]) / 2
            axis = others.mean(0) - midpoint
            asymmetry = abs((centers[i] - centers[j]) @ axis) / max(width * np.linalg.norm(axis), 1e-8)
            return (
                abs(np.log(sizes[i] / sizes[j]))
                + asymmetry
                + 0.2 * (sizes[i] + sizes[j]) / max(width, 0.05)
            )

        i, j = min(combinations(range(len(loops)), 2), key=score)
        rest = [k for k in range(len(loops)) if k not in (i, j)]
        if len(loops) == 3:
            waist = rest[0]
            if kind == "jacket" or (
                kind == "auto" and sizes[waist] > 1.6 and np.ptp(v[loops[waist], 1]) > 0.25
            ):
                # An open jacket has a single continuous collar, front and hem.
                order = [i, j, waist]
                names = ["arm_left", "arm_right", "front"]
                role = "jacket"
            else:
                order = [i, j, waist]
                names = ["leg_left", "leg_right", "waist"]
                role = "bottom"
        else:
            neck, hem = sorted(rest, key=lambda k: sizes[k])
            if up != "auto":
                neck, hem = sorted(rest, key=lambda k: -centers[k, 1])
            order = [hem, i, j, neck]
            names = ["hem", "arm_left", "arm_right", "neck"]
            length = np.linalg.norm(centers[neck] - centers[hem])
            role = "dress" if length > 0.62 else "top"
    requested = "bottom" if kind == "pants" else kind
    if kind != "auto":
        if requested != role and {requested, role} != {"top", "dress"}:
            raise ValueError(f"{kind} does not match {len(loops)} openings")
        role = requested
    low = centers[order[:2]].mean(0) if role == "bottom" else centers[order[0]]
    high = centers[order[-1]]
    if role == "jacket":
        border = v[loops[order[-1]]]
        high = border[border[:, 1] > border[:, 1].max() - 0.06].mean(0)
        low = border[border[:, 1] < border[:, 1].min() + 0.06].mean(0)
    axis = high - low
    if np.linalg.norm(axis) < 0.10:
        raise ValueError("openings do not define a garment axis")
    if up == "auto":
        # Prefer an upright model axis to avoid introducing a tilt from an asymmetric hem.
        y = np.eye(3)[np.argmax(abs(axis))]
        y *= np.sign(y @ axis)
    else:
        y = np.array([0.0, 1.0, 0.0])
    if len(loops) > 2:
        x = centers[j] - centers[i]
        if x[np.argmax(abs(x))] < 0:
            x = -x
    else:
        x = np.eye(3)[np.argmin(abs(y))]
    z = np.cross(x, y)
    if np.linalg.norm(z) < 1e-6:
        raise ValueError("ambiguous lateral axis")
    z /= np.linalg.norm(z)
    rot = np.column_stack((np.cross(y, z), y, z))
    v = (v - high) @ rot
    if len(loops) > 2:
        a, b = (0, 1) if role in ("bottom", "jacket") else (1, 2)
        if v[loops[order[a]], 0].mean() > v[loops[order[b]], 0].mean():
            order[a], order[b] = order[b], order[a]
    openings = {k: loops[idx] for k, idx in zip(names, order)}
    # The incident face winding on an upper rim points down for outward fabric.
    rim = v[openings[names[-1]]]
    if role == "jacket":
        # Orient the slit toward +Z using the topmost quarter of the border.
        collar = rim[:, 1] > rim[:, 1].max() - 0.10
        if rim[collar, 2].mean() > rim[:, 2].mean():
            v[:, [0, 2]] *= -1
            openings["arm_left"], openings["arm_right"] = openings["arm_right"], openings["arm_left"]
        cuff = v[openings["arm_right"]]
        reverse = np.cross(cuff, np.roll(cuff, -1, axis=0)).sum(0)[0] > 0
    else:
        reverse = np.cross(rim, np.roll(rim, -1, axis=0)).sum(0)[1] > 0
    if reverse:
        mesh.invert()
        openings = {k: loop[::-1] for k, loop in openings.items()}
    hood = (
        role in ("dress", "top") and np.ptp(rim[:, 1]) > 0.18 and np.ptp(rim[:, 1]) > np.ptp(rim[:, 2])
    )
    v[:, 1] += 1.04 if role in ("bottom", "skirt") else (1.54 if hood else 1.41)
    mesh.vertices = v
    mesh.metadata["openings"] = openings
    return role


def load_garments(path, kind="auto", units="auto", up="auto", weld_mm=1.5):
    """Return fitted-input components and a serializable detection report."""
    path = Path(path)
    if path.suffix.lower() not in FORMATS:
        raise ValueError(f"Export {path.name} as OBJ, GLB, glTF, PLY, STL or OFF")
    scene = trimesh.load_scene(path, process=False)
    vertices = []
    faces = []
    coords = []
    images = []
    image_ids = {}
    labels = []
    offset = 0
    for node in scene.graph.nodes_geometry:
        matrix, key = scene.graph[node]
        part = scene.geometry[key]
        if not isinstance(part, trimesh.Trimesh) or not len(part.faces):
            continue
        points = trimesh.transform_points(part.vertices, matrix)
        if not np.isfinite(points).all():
            raise ValueError(f"Non-finite coordinates in {path}")
        uv, image = _surface(part)
        # Several panel primitives may share one image. Preserve UV seams
        # while storing and uploading the texture only once.
        if id(image) not in image_ids:
            image_ids[id(image)] = len(images)
            images.append(image)
        labels.append(np.full(len(part.faces), image_ids[id(image)]))
        vertices.append(points)
        faces.append(part.faces + offset)
        coords.append(uv)
        offset += len(points)
    if not faces:
        raise ValueError(f"No triangle meshes in {path}")
    xyz = np.vstack(vertices)
    faces = np.vstack(faces)
    uv = np.vstack(coords)
    labels = np.concatenate(labels)
    if units == "auto":
        extent = max(np.ptp(p, axis=0).max() for p in vertices)
        units = "mm" if extent > 250 else ("cm" if extent > 5 else "m")
    xyz *= UNITS[units]
    if up != "auto":
        axis = np.eye(3)["xyz".index(up[-1])] * (-1 if up.startswith("-") else 1)
        xyz = trimesh.transform_points(xyz, trimesh.geometry.align_vectors(axis, [0, 1, 0]))
    points, ids = _weld(xyz, faces, weld_mm / 1000)
    raw = trimesh.Trimesh(points, ids[faces], process=False)
    keep = raw.nondegenerate_faces(height=1e-6) & raw.unique_faces()
    faces, labels = faces[keep], labels[keep]
    if not len(faces):
        raise ValueError(f"{path}: all triangles are degenerate")
    raw.update_faces(keep)
    report = dict(file=str(path), units=units, removed_faces=int((~keep).sum()), ignored=[], pieces=[])
    components = trimesh.graph.connected_components(
        raw.face_adjacency, nodes=np.arange(len(faces)), min_len=1
    )
    found = []
    for rows in components:
        if len(rows) < 24:
            report["removed_faces"] += len(rows)
            continue
        sim, local = np.unique(ids[faces[rows]], return_inverse=True)
        mesh = trimesh.Trimesh(points[sim], local.reshape(-1, 3), process=False)
        try:
            if mesh.is_watertight:
                raise ValueError("closed solid or avatar")
            if np.linalg.matrix_rank(mesh.vertices - mesh.centroid, tol=1e-6) < 3:
                raise ValueError("flat panel or floor")
            if not mesh.is_winding_consistent:
                trimesh.repair.fix_winding(mesh)
            role = _identify(mesh, kind, up)
        except ValueError as exc:
            report["ignored"].append(dict(faces=len(rows), reason=str(exc)))
            continue
        # Restore corner UVs after winding repair without merging texture islands.
        corners = faces[rows]
        index = (ids[corners][:, None, :] == sim[mesh.faces][:, :, None]).argmax(2)
        source = np.take_along_axis(corners, index, axis=1)
        unique, tri = np.unique(source, return_inverse=True)
        mats, lab = np.unique(labels[rows], return_inverse=True)
        display = dict(
            ids=np.searchsorted(sim, ids[unique]),
            triangles=tri.reshape(-1, 3),
            uv=uv[unique],
            labels=lab,
            images=[images[k] for k in mats],
        )
        found.append((role, (mesh, display)))
        report["pieces"].append(
            dict(
                role=role,
                vertices=len(sim),
                faces=len(rows),
                openings={k: len(loop) for k, loop in mesh.metadata["openings"].items()},
            )
        )
    if not found:
        reasons = ", ".join(sorted({r["reason"] for r in report["ignored"]}))
        raise ValueError(
            f"{path}: no supported garment ({reasons or 'too few triangles'}). "
            "Use a sewn single surface, check units and seam tolerance."
        )
    return found, report
