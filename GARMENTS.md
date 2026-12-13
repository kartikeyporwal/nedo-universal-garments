# NeDO Universal Garments

Fit clothing from local mesh files to the animated human bodies in the NeDO examples. The importer uses mesh connectivity and boundary geometry, so files do not need specific material names, textures, a skeleton or a bundled mannequin.

## Setup

From this repository, follow the [NeDO installation and example data instructions](README.md#installation), then install the garment and rendering dependencies in that environment.

```bash
python -m pip install -e '.[garments,render]'
```

Inspection runs on CPU without example data. Preparation needs the sibling directory `../nedo-examples`. Simulation needs a CUDA GPU and `checkpoints/2026-12-05.pt`. Rendering uses PyVista and imageio-ffmpeg.

## Inspect a file

```bash
python simulate.py --garment dress.glb --stage inspect
```

Read the detected role, opening vertex counts, units and discarded geometry before a long simulation. A dress should have a hem, two arm openings and a neckline. If only a skirt was found in a complete outfit, check whether the top is disconnected or has thickness.

## Simulate

```bash
python simulate.py --garment dress.glb --motion ballet --seconds 3 --output outputs/my-dress
python simulate.py --garments shirt.obj trousers.ply jacket.glb --motion rumba --output outputs/my-outfit
```

Use a new output directory for each run. Multiple paths make **one outfit**. A single file can contain several pieces. For best results, start with a single garment, check a short clip, then add layers. Use `--seconds` for a preview or omit it to simulate the complete recording.

The available human motions are `rumba`, `kick`, `ballet`, `jump`, `two-layers`, `basketball` and `breakdancing`. The SMPL motions use a shared reference pose from the ballet example. The converter fits in that pose, then transitions to the recorded body. Videos omit the fitting period.

To run separate stages or repeat the render, use the same output folder.

```bash
python simulate.py --garment skirt.stl --units mm --up z --stage prepare --output outputs/skirt
python simulate.py --stage simulate --output outputs/skirt
python simulate.py --stage render --size 560 --output outputs/skirt
python check_omnifabric.py outputs/skirt
```

The directory contains the detection report in `import.json`, scene inputs in `garment.npz`, `body.npz`, `appearance.npz` and `scene.yaml`, simulation data in `simulation/` and the video in `dressed.mp4`. The checker verifies the saved geometry, texture indices and video length. Review its contact and stretch measurements alongside the video.

## What the fitter recognizes

| Boundary pattern | Interpretation |
| --- | --- |
| Two rings | Skirt waist and hem |
| Waist plus two similar cuffs | Shorts or trousers |
| Two sleeve openings and a long continuous outer edge | Open-front jacket |
| Hem, neckline and two arm openings | Top or dress, including some hooded styles |

The fitter matches paired openings, normalizes orientation, places the borders around a reference pose, and expands the intervening surface around the torso and limbs. Shoulder and waistband attachments follow triangles on the animated body. The original mesh supplies scaled rest lengths. Separate rendering indices preserve UV cuts across welded seams. Base-color textures are used when present. Untextured meshes use a solid color.

- Use OBJ, GLB, glTF, PLY, STL or OFF. Keep external textures and glTF buffers beside their files. Export FBX as GLB first.
- Use sewn, single-surface clothing. Closed solids, including thick shells, flat patterns and small disconnected fragments are skipped. Duplicate and degenerate faces are removed. A mesh with no usable openings is rejected.
- `--units m`, `cm`, `mm` or `in` overrides the size estimate. `--up y`, `--up z` or `--up=-z` overrides orientation. These options apply to all files in the outfit.
- `--kind top`, `dress`, `skirt`, `pants` or `jacket` overrides the role for a single file with compatible openings. Use `--weld-mm 0` to join only exactly coincident vertices. The default 1.5 mm can bridge small seam gaps but can also join adjacent folds. It cannot sew arbitrary patterns.
- The supported arrangement is one dress or a top and bottom, optionally with one jacket. Layer fitting is experimental. Unusual poses, very dense or coarse meshes, asymmetric cuts, accessories and physical dimensions outside adult human scale can produce wrong classifications, clipping or stretching. This tool uses common simulation material settings and does not infer physical properties from fabric appearance.

## Validation

```bash
python -m unittest discover -s tests -v
```

The CPU suite builds synthetic garments and scenes. The preparation test skips when the local rumba motion is absent. During development, short CUDA trials used clothing exported from the NeDO example scenes to OBJ, GLB, PLY and STL. A three-piece trial combined a separate PLY top, OBJ trousers and an open OBJ jacket. These examples test import and fitting across sources and formats. They do not cover every cut or motion.

For the original collection-specific presets and batch conversion of independent outfits, see [OmniFabric](OMNIFABRIC.md).
