"""Evaluate either released checkpoint; shared RGB a.py metrics, no image exports."""

import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from config import PRESETS
from data import EventDataset
from model import CMSDFNet
from utils.metrics import image_metrics
from utils.checkpoint import load_weights


def main():
    """Parse options and run the test workflow."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=PRESETS, required=True)
    parser.add_argument("--test-h5", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--device", default="cuda:0" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    if args.workers < 0:
        parser.error("workers must be nonnegative")
    device = torch.device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if "settings" in checkpoint and checkpoint["settings"]["dataset"] != args.dataset:
        raise ValueError("Checkpoint dataset does not match --dataset")
    model = CMSDFNet(3, 6, 48).to(device).eval()
    load_weights(model, checkpoint)
    ds = EventDataset(
        args.test_h5,
        crop_size=None,
        dataset=args.dataset,
        scale=PRESETS[args.dataset]["scale"],
    )
    loader = DataLoader(ds, batch_size=1, num_workers=args.workers, shuffle=False)
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    with torch.inference_mode():
        for index, (b, c, p, gt) in enumerate(tqdm(loader, desc="Testing")):
            b, c, p, gt = [x.to(device) for x in (b, c, p, gt)]
            height, width = b.shape[-2:]
            padding = (0, -width % 4, 0, -height % 4)
            b, c, p = [F.pad(x, padding, mode="replicate") for x in (b, c, p)]
            pred = model(c, p, b)[:, :, :height, :width].clamp(0, 1)
            rows.append(dict(index=index, **image_metrics(pred[0], gt[0])))
    with (args.output / "per_image.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=["index", "PSNR", "SSIM"])
        writer.writeheader()
        writer.writerows(rows)
    report = dict(
        dataset=args.dataset,
        checkpoint=str(args.checkpoint.resolve()),
        test_h5=str(args.test_h5.resolve()),
        samples=len(rows),
        **{key: float(np.mean([row[key] for row in rows])) for key in ("PSNR", "SSIM")}
    )
    (args.output / "summary.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(report)


if __name__ == "__main__":
    main()
