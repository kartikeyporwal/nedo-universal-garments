"""CPU tests for garment detection, topology, texture mapping and scene preparation."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
import trimesh

from garment_import import load_garments
from omni_fit import inflate
from omnifabric import ROOT, prepare


def skirt(n=36, rows=15):
    # Duplicate the seam vertices, as an authoring tool would for the UV cut.
    height, angle = np.meshgrid(np.linspace(0, 1, rows), np.linspace(0, 2 * np.pi, n + 1), indexing="ij")
    radius = 0.24 - 0.092 * height
    vertices = np.stack([radius * np.cos(angle), height * 0.55, radius * np.sin(angle)], axis=2).reshape(
        -1, 3
    )
    faces = []
    for row in range(rows - 1):
        for i in range(n):
            a = row * (n + 1) + i
            b = a + n + 1
            faces.extend([[a, b, a + 1], [a + 1, b, b + 1]])
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    uv = np.column_stack((angle.ravel() / (2 * np.pi), height.ravel()))
    mesh.visual = trimesh.visual.TextureVisuals(uv=uv, image=Image.new("RGB", (8, 8), (245, 128, 36)))
    return mesh


class ImportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_scene_removes_avatar_preserves_uv_seam_and_transform(self):
        source = trimesh.Scene()
        source.add_geometry(skirt(), transform=np.diag([1.2, 1.2, 1.2, 1.0]))
        source.add_geometry(trimesh.creation.icosphere())
        path = self.root / "s01.glb"
        source.export(path)
        pieces, report = load_garments(path)
        self.assertEqual(len(pieces), 1)
        role, (mesh, display) = pieces[0]
        self.assertEqual(role, "skirt")
        self.assertAlmostEqual(mesh.extents[1], 0.66, places=5)
        self.assertEqual(len(mesh.vertices), 36 * 15)
        self.assertEqual(len(display["ids"]), 37 * 15)
        self.assertEqual(report["ignored"][0]["reason"], "closed solid or avatar")
        np.testing.assert_array_equal(display["ids"][display["triangles"]], mesh.faces)
        self.assertEqual(display["images"][0].getpixel((0, 0)), (245, 128, 36))
        points, pins = inflate(mesh, role)
        self.assertTrue(np.isfinite(points).all())
        self.assertTrue(np.isin(pins, mesh.metadata["openings"]["waist"]).all())

    def test_untextured_formats_and_units(self):
        for ext in ["obj", "ply", "off", "stl"]:
            with self.subTest(ext=ext):
                mesh = skirt()
                mesh.visual = trimesh.visual.ColorVisuals(mesh)
                mesh.apply_scale(1000)
                mesh.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
                mesh.invert()
                path = self.root / f"unnamed.{ext}"
                mesh.export(path)
                pieces, report = load_garments(path)
                self.assertEqual(report["units"], "mm")
                self.assertEqual(pieces[0][0], "skirt")
                self.assertAlmostEqual(pieces[0][1][0].extents[1], 0.55, places=4)

    def test_four_openings_without_names_or_textures(self):
        for length, expected in [(0.8, "dress"), (0.48, "top")]:
            mesh = skirt()
            mesh.vertices[:, 1] *= length / 0.55
            # Cut a pair of opposing armholes into the upper rings.
            x, y, z = mesh.triangles_center.T
            holes = (abs(x) < 0.06) & (y > length * 0.62) & (y < length * 0.90)
            mesh.update_faces(~holes)
            mesh.remove_unreferenced_vertices()
            mesh.visual = trimesh.visual.ColorVisuals(mesh)
            path = self.root / "pants.obj"
            mesh.export(path)
            pieces, report = load_garments(path)
            self.assertEqual(pieces[0][0], expected)
            self.assertEqual(
                set(report["pieces"][0]["openings"]), {"hem", "arm_left", "arm_right", "neck"}
            )

    def test_duplicate_faces_and_near_seam(self):
        mesh = skirt()
        mesh.vertices[::37, 2] += 0.0003
        mesh.faces = np.vstack([mesh.faces, mesh.faces[:4]])
        path = self.root / "unnamed.obj"
        mesh.export(path)
        parts, report = load_garments(path)
        self.assertEqual(report["removed_faces"], 4)
        self.assertEqual(len(parts[0][1][0].vertices), 36 * 15)

    def test_rejects_solids_and_incompatible_role(self):
        path = self.root / "pants.glb"
        trimesh.creation.icosphere().export(path)
        with self.assertRaisesRegex(ValueError, "closed solid"):
            load_garments(path)
        skirt().export(path)
        with self.assertRaisesRegex(ValueError, "does not match"):
            load_garments(path, kind="top")

    @unittest.skipUnless(
        (ROOT.parent / "nedo-examples/rumba/body.npz").exists(), "requires local motions"
    )
    def test_prepare(self):
        path = self.root / "o01.glb"
        skirt().export(path)
        pieces, _ = load_garments(path)
        out = self.root / "scene"
        prepare(path, "rumba", out, seconds=0.2, garments=pieces)
        with np.load(out / "garment.npz") as cloth, np.load(out / "body.npz") as body:
            self.assertTrue(np.isfinite(cloth["cloth_positions"]).all())
            self.assertTrue((np.diff(body["timestamps"]) > 0).all())
            np.testing.assert_allclose(cloth["barycentric"].sum(1), 1, atol=1e-6)
            self.assertLess(cloth["body_vertex_ids"].max(), body["vertices"].shape[1])
