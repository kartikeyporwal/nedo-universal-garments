"""Audit NeDO rollouts, texture indexing, and encoded video lengths."""

import argparse
import csv
import json
from pathlib import Path
import sys

import imageio_ffmpeg
import numpy as np


def audit(folder):
    sim = folder / "simulation"
    result = json.loads((sim / "result.json").read_text())
    if result["status"] != "complete" or result["steps"] != result["total_steps"]:
        raise ValueError(f"Incomplete simulation in {folder}")
    with np.load(folder / "appearance.npz") as skin, np.load(sim / "rollout.npz") as rollout:
        cloth = rollout["positions"]
        body = rollout["body_positions"]
        if not np.isfinite(cloth).all() or not np.isfinite(body).all():
            raise ValueError(f"Non-finite positions in {folder}")
        suffixes = range(int(skin["count"])) if "count" in skin else [""]
        faces = []
        for s in suffixes:
            ids = skin[f"ids{s}"]
            uv = skin[f"uv{s}"]
            if (
                ids.min() < 0
                or ids.max() >= cloth.shape[1]
                or len(ids) != len(uv)
                or not np.isfinite(uv).all()
            ):
                raise ValueError(f"Invalid UV mapping in {folder}")
            faces.append(ids[skin[f"triangles{s}"]])

        def ordered(rows):
            return rows[np.lexsort(rows.T)]

        if not np.array_equal(ordered(np.vstack(faces)), ordered(rollout["faces"])):
            raise ValueError(f"Appearance does not cover simulation in {folder}")
        frames = int((rollout["times"] >= float(skin.get("skip", 0.6)) - 1e-7).sum())
        pieces = len(np.unique(rollout["component_id"]))
    count, duration = imageio_ffmpeg.count_frames_and_secs(str(folder / "dressed.mp4"))
    if frames != count or count == 0:
        raise ValueError(f"Expected {frames} video frames in {folder}, found {count}")
    metrics = [json.loads(line) for line in (sim / "metrics.jsonl").read_text().splitlines()]
    return dict(
        run=folder.name,
        pieces=pieces,
        textures=len(faces),
        steps=result["steps"],
        frames=frames,
        video_seconds=round(duration, 2),
        peak_contact_mm=round(max(r["body_max_depth_mm"] for r in metrics), 3),
        peak_bad_edges_pct=round(max(r["bad_edge_fraction"] for r in metrics) * 100, 5),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    args = parser.parse_args()
    rows = [audit(f) for f in args.folders]
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
