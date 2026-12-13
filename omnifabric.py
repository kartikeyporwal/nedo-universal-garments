"""Fit textured OmniFabric clothing to a moving NeDO body."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.sparse import csr_matrix
import trimesh
import yaml
from omni_fit import panels, combine, smpl_start

ROOT = Path(__file__).resolve().parent
SETTLE = 0.6
MOTIONS = ["rumba", "kick", "ballet", "jump", "two-layers", "basketball", "breakdancing"]


def read_dress(path):
    scene = trimesh.load_scene(path)
    panels = [
        g
        for g in scene.dump()
        if getattr(getattr(g.visual, "material", None), "baseColorTexture", None) is not None
    ]
    if not panels or len({g.visual.material.name for g in panels}) != 1:
        raise ValueError("Expected a single textured dress")
    # Keep separate UV vertices for display but join shared seams for physics.
    xyz = np.vstack([g.vertices for g in panels])
    uv = np.vstack([g.visual.uv for g in panels])
    offsets = np.cumsum([0] + [len(g.vertices) for g in panels])
    triangles = np.vstack([g.faces + offset for g, offset in zip(panels, offsets)])
    _, first, ids = np.unique(xyz.round(6), axis=0, return_index=True, return_inverse=True)
    mesh = trimesh.Trimesh(xyz[first], ids[triangles], process=False)
    keep = mesh.nondegenerate_faces() & mesh.unique_faces()
    mesh.update_faces(keep)
    if len(np.unique(mesh.faces)) != len(mesh.vertices):
        raise ValueError("Isolated vertices in dress")
    texture = panels[0].visual.material.baseColorTexture.convert("RGB")
    return mesh, dict(ids=ids, uv=uv, triangles=triangles[keep], image=np.asarray(texture))


def align(mesh):
    openings = sorted(
        (loop[:-1].mean(0) for loop in mesh.outline().discrete if len(loop) > 10), key=lambda p: p[1]
    )
    if len(openings) != 4:
        raise ValueError("Expected hem, two armholes and neckline")
    hem, a, b, _ = openings
    across = b - a if b[0] > a[0] else a - b
    if np.linalg.norm(across) > 0.4 or min(a[1], b[1]) < 1.24:
        raise ValueError("This fit requires a sleeveless dress")
    x = across / np.linalg.norm(across)
    z = np.cross(x, [0.0, 1.0, 0.0])
    z /= np.linalg.norm(z)
    # Both target motions start in the same metre-scale T pose.
    basis = np.column_stack((x, np.cross(z, x), z))
    center = (a + b) / 2
    rest = (mesh.vertices - center) @ basis * 0.91
    initial = rest.copy()
    # Recenter the skirt independently of the shoulders, leaving the rest shape intact.
    lower_shift = (hem - center) @ basis * 0.91
    blend = np.clip(-rest[:, 1:2] / 0.38, 0, 1)
    initial[:, [0, 2]] -= blend * lower_shift[[0, 2]]
    initial[:, 2] += 0.045 * blend[:, 0]
    initial += [0, 0.453, -0.065]
    return rest, initial


def fit(mesh, points, body):
    # Smoothly distribute the displacement needed for clearance over adjacent vertices.
    edges = mesh.edges
    adj = csr_matrix((np.ones(len(edges)), edges.T), shape=(len(points), len(points)))
    adj = adj.multiply(1 / np.asarray(adj.sum(axis=1))).tocsr()
    for iteration in range(9):
        closest, _, face = body.nearest.on_surface(points)
        normal = body.face_normals[face]
        gap = np.einsum("ij,ij->i", points - closest, normal)
        if gap.min() > 0.005 or iteration == 8:
            break
        delta = normal * np.maximum(0.009 - gap[:, None], 0)
        points += 0.55 * delta + 0.45 * (adj @ delta)
    if gap.min() < 0:
        raise ValueError(f"Initial fit still intersects body by {-gap.min():.4f} m")
    return points


def prepare(path, motion, folder, pose_template=None, seconds=None, *, garments=None):
    data = dict(np.load(ROOT.parent / "nedo-examples" / motion / "body.npz"))
    times = data["timestamps"] - data["timestamps"][0]
    if seconds is not None:
        end = np.searchsorted(times, seconds + 1e-6)
        if end < 2:
            raise ValueError("Duration must include at least two frames")
        times = times[:end]
        data["vertices"] = data["vertices"][:end]
    smpl = motion not in ("rumba", "kick")
    start = data["vertices"][0]
    normalized = start
    if smpl:
        with np.load(ROOT.parent / "nedo-examples/ballet/body.npz") as reference:
            normalized, start, scale, rot, origin = smpl_start(data, reference)
    body = trimesh.Trimesh(normalized, data["body_triangles"], process=False)

    # Keep the original drape when armholes already match the T pose.
    direct = path.stem in ("s01", "s04", "s05")
    long_pants = path.stem in ("o01", "o02")
    if garments is not None:
        long_pants = any(role == "bottom" and mesh.extents[1] > 0.75 for role, (mesh, _) in garments)
        mesh, display, points, anchors, labels = combine(garments, body)
        if not np.isfinite(points).all():
            raise ValueError("Fitting produced invalid positions. Check the garment openings and units.")
        rest = mesh.vertices
    elif direct and not smpl:
        if path.stem == "s04" and pose_template is None:
            pose_template = path.with_name("s01.glb")
        mesh, display = read_dress(path)
        labels = np.zeros(len(mesh.vertices), dtype=int)
        rest, points = align(mesh)
        if pose_template:
            # Transfer only initial coordinates across identical sewing patterns.
            # The selected dress still supplies rest lengths, faces and texture.
            template, source = read_dress(pose_template)
            if not np.array_equal(display["triangles"], source["triangles"]) or not np.allclose(
                display["uv"], source["uv"], atol=1e-6
            ):
                raise ValueError("Template does not share this dress's panel layout")
            _, first = np.unique(display["ids"], return_index=True)
            mapping = source["ids"][first]
            if len(np.unique(mapping)) != len(template.vertices) or not np.array_equal(
                mapping[display["ids"]], source["ids"]
            ):
                raise ValueError("Template does not share this dress's seams")
            points = align(template)[1][mapping]
        points = fit(mesh, points, body)
        # Retain the straps with two soft attachments on each shoulder.
        anchors = []
        for side in [-1, 1]:
            for depth in [-0.09, -0.04]:
                target = [side * 0.108, 0.53, depth]
                anchors.append(np.linalg.norm(points - target, axis=1).argmin())
        anchors = np.unique(anchors)
    else:
        if pose_template:
            raise ValueError("Pose templates only apply to matching sleeveless dresses")
        mesh, display, points, anchors, labels = combine(panels(path), body)
        rest = mesh.vertices
    print(
        "Initial edge ratio percentiles:",
        np.percentile(
            np.linalg.norm(np.diff(points[mesh.edges_unique], axis=1)[:, 0], axis=1)
            / np.maximum(1e-8, np.linalg.norm(np.diff(rest[mesh.edges_unique], axis=1)[:, 0], axis=1)),
            [1, 50, 99, 100],
        ),
    )
    if smpl:
        points = points * scale @ rot + origin
        rest = rest * scale
        body = trimesh.Trimesh(start, data["body_triangles"], process=False)
    near, _, face = body.nearest.on_surface(points[anchors])
    bary = trimesh.triangles.points_to_barycentric(body.triangles[face], near)
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(
        folder / "garment.npz",
        rest=rest,
        cloth_positions=points,
        cloth_velocities=np.zeros_like(points),
        triangles=mesh.faces,
        component_id=labels,
        cloth_vertex_ids=anchors,
        body_vertex_ids=body.faces[face],
        barycentric=bary,
        local_offset=np.tile([0, 0, 0.006], (len(face), 1)),
    )
    transition = 1.2 if smpl and motion != "ballet" else 0.0
    np.savez_compressed(folder / "appearance.npz", **display, skip=SETTLE + transition, smpl=smpl)
    # Hold the reference pose, then interpolate into the first recorded pose.
    u = np.arange(36) / 36 if transition else np.empty(0)
    blend = (0.5 - 0.5 * np.cos(np.pi * u))[:, None, None]
    warm = start + blend * (data["vertices"][0] - start)
    data["vertices"] = np.vstack((start[None], warm.astype("f"), data["vertices"]))
    data["timestamps"] = np.r_[0.0, SETTLE + u * transition, times + SETTLE + transition]
    np.savez(folder / "body.npz", **data)
    plan = yaml.safe_load((ROOT / "examples/configs/rumba.yaml").read_text())
    plan.pop("stitch_stiffness")
    plan.update(
        base_config=os.path.relpath(ROOT / "config.yaml", folder),
        sequence=".",
        attachment_stiffness=400.0,
        save_stride=10,
    )
    plan["material"].update(tri_ke=32.0, tri_ka=50.0, edge_ke=0.0005)
    plan["solver"].update(iterations=16, query_radius=0.012, filter_rings=2)
    if motion == "kick" or long_pants:
        # Resolve the fast leg swing at twice the time resolution.
        plan["physics"]["dt"] = 1 / 600
        plan["save_stride"] = 20
        plan["solver"]["iterations"] = 20
    (folder / "scene.yaml").write_text(yaml.safe_dump(plan))
    print(f"Prepared {path.name} on {motion} with {len(points)} vertices", flush=True)


def render(folder, size=800):
    import json

    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
    import imageio_ffmpeg
    import pyvista as pv

    data = np.load(folder / "simulation/rollout.npz")
    if json.loads(str(data["metadata_json"]))["status"] != "complete":
        raise RuntimeError("Incomplete NeDO simulation")
    with (folder / "simulation/metrics.jsonl").open() as log:
        metrics = [json.loads(line) for line in log]
    if any(row["bad_edge_fraction"] > 0 for row in metrics):
        print("Warning: NeDO reported overstretched edges. Inspect the video for distortion.")
    skin = np.load(folder / "appearance.npz")
    cloth, bodies = data["positions"], data["body_positions"]
    faces = skin["faces"] if "count" in skin else skin["ids"][skin["triangles"]]
    if not np.array_equal(faces, data["faces"]):
        raise ValueError("Texture topology does not match simulation")
    smpl = bool(skin.get("smpl", False))
    frames = np.flatnonzero(data["times"] >= float(skin.get("skip", SETTLE)) - 1e-7)
    plot = pv.Plotter(off_screen=True, window_size=(size, size))
    plot.ren_win.SetMultiSamples(0)
    plot.set_background("#e9e7e4", top="#fdfcfb")

    def surface(points, faces):
        return pv.PolyData(points, np.column_stack((np.full(len(faces), 3), faces)).ravel())

    human = surface(bodies[0], data["body_faces"])
    plot.add_mesh(human, color="#aeb8c4", ambient=0.32, specular=0.08)
    layers = []
    for suffix in range(int(skin["count"])) if "count" in skin else [""]:
        ids = skin[f"ids{suffix}"]
        garment = surface(cloth[0, ids], skin[f"triangles{suffix}"])
        garment.active_texture_coordinates = skin[f"uv{suffix}"].astype("f")
        texture = pv.numpy_to_texture(skin[f"image{suffix}"])
        texture.repeat = True
        texture.interpolate = True
        plot.add_mesh(garment, texture=texture, ambient=0.46, diffuse=0.65)
        layers.append((garment, ids))
    plot.enable_parallel_projection()
    plot.camera.parallel_scale = 1.23 if smpl else 0.98
    video = folder / "dressed.mp4"
    writer = imageio_ffmpeg.write_frames(
        str(video),
        (size, size),
        fps=1 / float(data["dt"]),
        codec="libx264",
        quality=9,
        macro_block_size=1,
    )
    writer.send(None)
    try:
        for i in frames:
            human.points = bodies[i]
            for garment, ids in layers:
                garment.points = cloth[i, ids]
            for obj in [human, *(layer[0] for layer in layers)]:
                obj.compute_normals(cell_normals=False, consistent_normals=False, inplace=True)
            center = np.median(bodies[i], axis=0)
            if smpl:
                human_points = bodies[i, :6890]
                center = (human_points.min(0) + human_points.max(0)) / 2
            else:
                center[1] = 0
            plot.camera_position = [center + [0.65, 0.2, 3], center, (0, 1, 0)]
            plot.reset_camera_clipping_range()
            plot.render()
            writer.send(np.ascontiguousarray(plot.screenshot(return_img=True)[:, :, :3]))
    finally:
        writer.close()
        plot.close()
    print(video)


def simulate(folder):
    os.environ.setdefault("TRITON_CACHE_DIR", str(ROOT / ".cache/triton"))
    os.environ.setdefault("WARP_CACHE_PATH", str(ROOT / ".cache/warp"))
    subprocess.run(
        [
            sys.executable,
            ROOT / "infer.py",
            "--config",
            folder / "scene.yaml",
            "--weights",
            ROOT / "checkpoints/2026-12-05.pt",
            "--output",
            folder / "simulation",
        ],
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("garments", nargs="+", type=Path, help="One or more GLB outfits")
    parser.add_argument("--motion", choices=MOTIONS, default="rumba")
    parser.add_argument("--seconds", type=float, help="Simulate the first N seconds of the motion")
    parser.add_argument("--stage", choices=["prepare", "simulate", "render", "all"], default="all")
    parser.add_argument(
        "--pose-template", type=Path, help="Initial drape from an identical sewing pattern"
    )
    parser.add_argument("--size", type=int, default=800, help="Square render resolution, multiple of 16")
    parser.add_argument("--output", type=Path, help="Run directory or parent directory for a batch")
    args = parser.parse_args()
    if args.size <= 0 or args.size % 16:
        parser.error("--size must be a positive multiple of 16")
    if args.pose_template and len(args.garments) != 1:
        parser.error("--pose-template requires a single outfit")
    runs = {}
    for path in args.garments:
        folder = args.output
        if not folder or len(args.garments) > 1:
            folder = (folder or ROOT / "outputs") / f"omni-{path.stem}-{args.motion}"
        folder = folder.resolve()
        if folder in runs:
            parser.error(f"Duplicate output directory {folder}")
        if args.stage != "render" and (folder / "simulation").exists():
            parser.error(f"{folder} already has a simulation. Use --stage render or a new --output.")
        if args.stage in ("prepare", "all") and not path.is_file():
            parser.error(f"Missing input file {path}")
        runs[folder] = path
    for folder, path in runs.items():
        if args.stage in ("all", "prepare"):
            prepare(path, args.motion, folder, args.pose_template, args.seconds)
        if args.stage in ("all", "simulate"):
            simulate(folder)
        if args.stage in ("all", "render"):
            render(folder, args.size)


if __name__ == "__main__":
    main()
