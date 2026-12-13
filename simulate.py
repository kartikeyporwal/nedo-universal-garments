"""Inspect, fit and simulate sewn garment meshes from local 3D files."""

import argparse
import json
from pathlib import Path

from garment_import import KINDS, UNITS, load_garments
from omnifabric import MOTIONS, prepare, render, simulate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--garment", "--garments", dest="files", type=Path, nargs="+", default=[])
    parser.add_argument("--motion", choices=MOTIONS, default="rumba")
    parser.add_argument(
        "--kind", choices=KINDS, default="auto", help="Override classification for one garment"
    )
    parser.add_argument("--up", choices=["auto", "x", "y", "z", "-x", "-y", "-z"], default="auto")
    parser.add_argument("--units", choices=["auto", *UNITS], default="auto")
    parser.add_argument("--weld-mm", type=float, default=1.5, help="Maximum gap between sewn boundaries")
    parser.add_argument("--output", type=Path, help="New run directory")
    parser.add_argument(
        "--stage", choices=["inspect", "prepare", "simulate", "render", "all"], default="all"
    )
    parser.add_argument("--seconds", type=float)
    parser.add_argument("--size", type=int, default=800)
    args = parser.parse_args()
    if args.stage in ("inspect", "prepare", "all") and not args.files:
        parser.error("--garment or --garments is required when importing meshes")
    if args.stage != "inspect" and not args.output:
        parser.error("--output is required except for inspection")
    if args.size <= 0 or args.size % 16 or not 0 <= args.weld_mm <= 5:
        parser.error("Use an image size divisible by 16 and a seam tolerance between 0 and 5 mm")
    if args.kind != "auto" and len(args.files) != 1:
        parser.error("--kind applies to a single file")
    folder = args.output.resolve() if args.output else None
    if folder and folder.exists() and not folder.is_dir():
        parser.error("Output must be a directory")
    if args.stage in ("all", "prepare") and folder.exists() and any(folder.iterdir()):
        parser.error("Choose an empty output directory or resume with --stage simulate or render")
    if args.stage in ("inspect", "prepare", "all"):
        pieces = []
        reports = []
        try:
            for path in args.files:
                parts, report = load_garments(path, args.kind, args.units, args.up, args.weld_mm)
                print(json.dumps(report, indent=2), flush=True)
                pieces.extend(parts)
                reports.append(report)
            if args.stage == "inspect":
                return
            roles = [role for role, _ in pieces]
            base = [role for role in roles if role != "jacket"]
            if roles.count("jacket") > 1 or (
                len(base) > 1 and sorted(base) not in (["bottom", "top"], ["skirt", "top"])
            ):
                parser.error(
                    f"Overlapping regions {roles}: choose a top and lower garment or a dress, optionally with a jacket"
                )
            prepare(args.files[0], args.motion, folder, seconds=args.seconds, garments=pieces)
            (folder / "import.json").write_text(json.dumps(reports, indent=2))
        except (ValueError, FileNotFoundError) as exc:
            parser.error(str(exc))
    if args.stage in ("all", "simulate"):
        if not (folder / "scene.yaml").is_file():
            parser.error("Use --stage prepare to create a scene first.")
        if (folder / "simulation").exists():
            parser.error("A simulation already exists here. Choose another folder or --stage render.")
        simulate(folder)
    if args.stage in ("all", "render"):
        if not (folder / "simulation/rollout.npz").is_file():
            parser.error("No rollout found. Run --stage simulate first.")
        render(folder, args.size)


if __name__ == "__main__":
    main()
