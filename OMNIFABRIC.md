# OmniFabric clothing on NeDO human motions

This workflow uses the ten OmniFabric presets. For other mesh files and multi-file outfits, use the [general garment importer](GARMENTS.md). Local videos and audit results are generated in `outputs/` and are excluded from Git.

Run these commands from the nedo repository. The supplied workspace has .venv, 3d_clothes_examples and nedo-examples alongside it. Inference requires CUDA and uses checkpoints/2026-12-05.pt. The converter calls infer.py without changing NeDO or retraining the model.

## Run one outfit

```bash
../.venv/bin/python omnifabric.py ../3d_clothes_examples/o03.glb \
  --motion jump --seconds 3 --output outputs/my-jump
```

Open outputs/my-jump/dressed.mp4. Omit --seconds to use the full motion. The renderer trims the settling period and uses the saved simulation frame rate. To re-render a completed simulation without CUDA, repeat the command with --stage render. Set --size 560 for a smaller video. The default is 800 pixels square.

## Run the collection

```bash
../.venv/bin/python omnifabric.py ../3d_clothes_examples/*.glb \
  --motion rumba --output outputs/my-collection
../.venv/bin/python check_omnifabric.py outputs/my-collection/omni-*/
```

For multiple GLBs the script creates one subdirectory per outfit. Keep the same file list, motion and output path across stages. Use a new output directory for a fresh simulation. The command also supports separate --stage prepare, --stage simulate and --stage render passes. If a batch stops, run the remaining files individually with each one's run directory as --output.

Each run stores the prepared NeDO body and garment NPZ files, scene.yaml, appearance.npz, the simulation directory and dressed.mp4. The audit checks completion, finite positions, UV indices, face coverage and video frame counts. Its contact and stretch columns show peaks at solver logging intervals, so they cannot rule out intersections between samples.

## Tested combinations

| Motion | Outfit | Source motion tested |
| --- | --- | --- |
| rumba | o01–o04 and s01–s06 | Full 4.84 seconds |
| kick | s04 | Full 4.84 seconds |
| ballet | o03 | First 4 seconds |
| jump, two-layers, basketball, breakdancing | o03 | First 3 seconds each |

The movement comparison uses the first three seconds of each clip. The breakdancing example starts with a standing pose. The two-layers sequence supplies the stair-climbing body motion. The GLB replaces the example clothing in each case.

Full videos are in outputs/omni-<outfit>-<motion>/dressed.mp4. These are development runs made while tuning the converter. Their saved inputs preserve the exact fit used for each video. Fresh conversions can differ slightly as the seam and smoothing logic evolved.

## Fitting assumptions

- The fitter reads the textured panels of these ten metre-scale, Y-up GLBs. It joins seams for simulation and preserves separate texture coordinates per material. It uses material labels and opening geometry to recognize upper and lower garments. o04 uses three textures across two garments.
- Sleeves, the hood and trouser legs are placed around a reference body before the solver takes over. Shoulder and waistband attachments follow body triangles. Long trousers use a shorter vertical rest scale to clear the heels. The kick and long-trouser presets use smaller time steps.
- On rumba and kick the s01, s04 and s05 presets use their original sleeveless geometry. For s04 keep s01.glb alongside it. The matching pattern supplies initial coordinates while s04 supplies the rest mesh and print. The --pose-template option overrides this starting pattern for matching sleeveless dresses.
- Other human motions use the shared SMPL topology and the ballet T pose. A 0.6-second hold and, where needed, a 1.2-second transition precede the recorded motion. These frames are excluded from the video.
- This workflow targets the supplied GLBs and human motions. Arbitrary meshes, other body topologies and additional stacked layers may need new fitting rules. Base-color textures are preserved. Material stiffness and friction are simulation settings, not measured fabric properties.

## Known limitations

In the ten rumba runs the highest logged body contact depth was 3.87 mm. NeDO briefly flagged 0.00413% of edges in o01. The o03 basketball clip reached 15.62 mm of body contact depth and 0.02239% flagged edges. Inspect fast motion for clipping. The other motion tests cover selected segments and do not validate every garment and motion pairing.
