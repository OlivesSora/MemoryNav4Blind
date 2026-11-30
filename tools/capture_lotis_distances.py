"""Recompute LoTIS distances and optional projections for archived camera frames."""

import argparse
import csv
import json
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "memory_nav" / "analysis" / "lotis_deviation_cross_route"
RUNS = (
    ("B7→杀猪粉", "intent-lotis-9cc1kl1x_b7_shazhufen", "b7_baiweiji", "20261126_154445_frames_b7_shazhufen"),
    ("村委会→市场", "intent-lotis-nmyit8iq_cunweihui_market", "cunweihui_market", "20261126_151257_frames_cunweihui_market"),
    ("华润→地铁站", "intent-lotis-4mwqp9e1_huarun_subway", "huarun_SubwayC", "20261126_162255_frames_huarun_subway"),
    ("B8→B7", "lotis-20261125-174104-8VGP4R_b8_b7", "b8_b7", "20261125_174101_frames_b8_b7"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--output", type=Path, default=REPORT / "distance_replay")
    parser.add_argument("--lotis-dir", type=Path, default=ROOT.parent / "lotis")
    parser.add_argument("--run", choices=[run[1] for run in RUNS])
    parser.add_argument("--with-projections", action="store_true", help="Also save per-keyframe image coordinates")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    source = args.lotis_dir.resolve()
    sys.path.insert(0, str(source))
    import numpy as np
    from PIL import Image
    import torch
    from lotis.localizer import TrajectoryLocalizer
    from lotis.memory_nav import list_image_files

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    localizer = TrajectoryLocalizer.from_checkpoint(
        source / "final_model.pth", source / "final_config.yaml", device=device,
        dinov3_weights=str(source / "model_cache/dinov3_vitb16_pretrain.pth"),
        dinov3_repo=str(source / "dinov3"), use_amp=False,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    for _, run, route, frames in RUNS:
        if args.run and run != args.run:
            continue
        archive = REPORT / "routes" / run / "timeline.csv"
        with archive.open(encoding="utf-8-sig", newline="") as stream:
            images = [row["image"] for row in csv.DictReader(stream)]
        reference = list_image_files(ROOT / "memory_nav" / "routes" / route / "images")
        if len(reference) > localizer.max_seq_len:
            reference = [reference[i] for i in np.linspace(0, len(reference) - 1, localizer.max_seq_len, dtype=int)]
        metadata = {"reference": [path.name for path in reference], "device": device}
        if args.with_projections:
            metadata["projections"] = True
        output = args.output / f"{run}.jsonl"
        previous = output.read_text(encoding="utf-8").splitlines() if output.exists() else []
        if previous and json.loads(previous[0]) != metadata:
            raise ValueError(f"Reference keyframes or inference device changed for {run}")
        done = [json.loads(line)["image"] for line in previous[1:]]
        if done != images[:len(done)]:
            raise ValueError(f"Captured frames are out of order for {run}")
        if len(done) == len(images):
            print(f"{run}: {len(done)}/{len(images)} cached", flush=True)
            continue

        print(f"{run}: {len(done)}/{len(images)} on {device}", flush=True)
        reference_images = []
        for path in reference:
            with Image.open(path) as image:
                reference_images.append(image.convert("RGB"))
        encoding = localizer.encode_trajectory(reference_images)
        with output.open("a", encoding="utf-8", buffering=1) as stream:
            if not previous:
                stream.write(json.dumps(metadata) + "\n")
            for start in range(len(done), len(images), args.batch_size):
                batch = images[start:start + args.batch_size]
                queries = [ROOT / "video_output" / frames / name for name in batch]
                results = localizer.localize(queries, encoding)
                for name, result in zip(batch, results, strict=True):
                    if result.distances is None or len(result.distances) != len(reference):
                        raise ValueError(f"Missing complete LoTIS distances for {run}/{name}")
                    distances = [float(d) if np.isfinite(d) else None for d in result.distances]
                    record = {"image": name, "distances": distances}
                    if args.with_projections:
                        record["coords"] = [
                            [float(value) if np.isfinite(value) else None for value in pair]
                            for pair in result.coords
                        ]
                    stream.write(json.dumps(record) + "\n")
                if start // args.batch_size % 10 == 0 or start + len(batch) == len(images):
                    print(f"{run}: {start + len(batch)}/{len(images)}", flush=True)


if __name__ == "__main__":
    main()
