"""Strict-load supplied checkpoints and perform synthetic 224x224 inference.

This checks architecture compatibility, not restoration quality on real data.
"""

import argparse
import hashlib
import json
from pathlib import Path
import torch
from model import CMSDFNet
from utils.checkpoint import load_weights


def main():
    """Parse options and run the verify checkpoints workflow."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", nargs="+", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--report", type=Path, default=Path("checkpoint_validation.json")
    )
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(10)
    device = torch.device(args.device)
    inputs = (
        torch.rand(1, 6, 224, 224, device=device),
        torch.randn(1, 6, 224, 224, device=device),
        torch.rand(1, 3, 224, 224, device=device),
    )
    records = []
    for path in args.checkpoints:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        model = CMSDFNet(3, 6, 48).to(device).eval()
        load_weights(model, checkpoint)
        with torch.inference_mode():
            output = model(*inputs)
        if tuple(output.shape) != (1, 3, 224, 224) or not torch.isfinite(output).all():
            raise RuntimeError("Invalid model output")
        digest = hashlib.sha256()
        with path.open("rb") as file:
            for block in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(block)
        record = dict(
            checkpoint=path.name,
            sha256=digest.hexdigest(),
            strict_load=True,
            state_entries=len(model.state_dict()),
            parameters=sum((p.numel() for p in model.parameters())),
            input_shapes=[list(x.shape) for x in inputs],
            output_shape=list(output.shape),
            finite=True,
        )
        records.append(record)
        print(record, flush=True)
    args.report.write_text(
        json.dumps(dict(checks=records, real_dataset_evaluated=False), indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
