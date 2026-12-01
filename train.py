"""Train CMSDFNet on GoPro or REBlur with a shared evaluation protocol."""

import argparse
import csv
import json
from pathlib import Path
import random
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from config import PRESETS
from data import EventDataset
from model import CMSDFNet
from losses import GoProLoss, REBlurLoss
from utils.metrics import image_metrics
from utils.checkpoint import load_weights, save_checkpoint


def seed_worker(worker_id):
    """Seed a data-loading worker from its PyTorch seed."""
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def validate(model, loader, criterion, device):
    """Evaluate validation images with the shared PSNR/SSIM protocol."""
    model.eval()
    loss_sum = psnr_sum = ssim_sum = 0.0
    count = 0
    with torch.inference_mode():
        for b, c, p, gt in tqdm(loader, desc="Validation"):
            b, c, p, gt = [x.to(device) for x in (b, c, p, gt)]
            pred = model(c, p, b).clamp(0, 1)
            loss_sum += float(criterion(pred, gt)[0]) * len(b)
            for output, target in zip(pred, gt):
                metrics = image_metrics(output, target)
                psnr_sum += metrics["PSNR"]
                ssim_sum += metrics["SSIM"]
                count += 1
    return (loss_sum / count, psnr_sum / count, ssim_sum / count)


def main():
    """Parse options and run the train workflow."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=PRESETS, required=True)
    parser.add_argument("--train-h5", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--device", default="cuda:0" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=10)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--pretrained", type=Path, help="GoPro initialization for REBlur fine-tuning"
    )
    args = parser.parse_args()
    if args.dataset == "reblur" and (not args.resume) and (args.pretrained is None):
        parser.error(
            "REBlur training requires --pretrained with GoPro weights (or --resume)"
        )
    if (
        args.workers < 0
        or args.batch_size < 1
        or (args.epochs is not None and args.epochs < 1)
    ):
        parser.error("Invalid worker/batch/epoch count")
    preset = PRESETS[args.dataset]
    epochs = args.epochs or preset["epochs"]
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device(args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    latest, best_path = [
        args.output / name for name in ("latest_checkpoint.pth", "best_model.pth")
    ]
    if args.resume and (not latest.is_file()):
        raise FileNotFoundError(latest)
    if not args.resume and (latest.exists() or best_path.exists()):
        raise FileExistsError("Existing checkpoints: use --resume or another --output")
    import h5py

    with h5py.File(args.train_h5, "r") as file:
        indices = list(range(len(file["blur"])))
    random.Random(args.seed).shuffle(indices)
    n_val = int(0.1 * len(indices))
    if not 0 < n_val < len(indices):
        raise ValueError("Insufficient images for 90/10 split")
    datasets = [
        EventDataset(
            args.train_h5,
            ids,
            is_train=training,
            crop_size=256,
            dataset=args.dataset,
            scale=preset["scale"],
        )
        for ids, training in ((indices[n_val:], True), (indices[:n_val], False))
    ]
    loaders = [
        DataLoader(
            ds,
            batch_size=args.batch_size,
            shuffle=i == 0,
            num_workers=args.workers,
            pin_memory=True,
            persistent_workers=args.workers > 0,
            worker_init_fn=seed_worker,
            generator=torch.Generator().manual_seed(args.seed),
        )
        for i, ds in enumerate(datasets)
    ]
    train_loader, val_loader = loaders
    model = CMSDFNet(3, 6, 48).to(device)
    if args.pretrained is not None and (not args.resume):
        load_weights(
            model, torch.load(args.pretrained, map_location="cpu", weights_only=False)
        )
    criterion = (
        GoProLoss(perceptual_weight=0.001)
        if args.dataset == "gopro"
        else REBlurLoss(psnr_weight=0.25, perceptual_weight=0.001, ssim_weight=0.5)
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=preset["lr"],
        weight_decay=preset["weight_decay"],
        betas=(0.9, 0.99),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs * len(train_loader), eta_min=1e-07
    )
    settings = dict(
        dataset=args.dataset,
        train_h5=str(args.train_h5.resolve()),
        epochs=epochs,
        batch_size=args.batch_size,
        seed=args.seed,
        scale=preset["scale"],
        train_indices=indices[n_val:],
        val_indices=indices[:n_val],
    )
    start, best = (1, float("inf"))
    best_scores = dict(PSNR=-float("inf"), SSIM=-float("inf"))
    if args.resume:
        checkpoint = torch.load(latest, map_location="cpu", weights_only=False)
        if checkpoint.get("settings") != settings:
            raise ValueError("Resume configuration/split differs")
        load_weights(model, checkpoint)
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        start, best = (checkpoint["epoch"] + 1, checkpoint["best_val_loss"])
        best_scores = checkpoint.get("best_scores") or best_scores
    (args.output / "config.json").write_text(
        json.dumps(settings, indent=2), encoding="utf-8"
    )
    for epoch in range(start, epochs + 1):
        model.train()
        total = 0.0
        bar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}")
        for b, c, p, gt in bar:
            b, c, p, gt = [x.to(device, non_blocking=True) for x in (b, c, p, gt)]
            pred = model(c, p, b).clamp(0, 1)
            loss, rec, percep = criterion(pred, gt)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            total += float(loss.detach())
            bar.set_postfix(
                loss=f"{float(loss.detach()):.4f}", lr=optimizer.param_groups[0]["lr"]
            )
        val_loss, psnr, ssim = validate(model, val_loader, criterion, device)
        improved = (
            val_loss < best if args.dataset == "gopro" else psnr > best_scores["PSNR"]
        )
        improved_ssim = ssim > best_scores["SSIM"]
        best = min(best, val_loss)
        best_scores = dict(
            PSNR=max(psnr, best_scores["PSNR"]), SSIM=max(ssim, best_scores["SSIM"])
        )
        save_checkpoint(
            latest, model, optimizer, scheduler, epoch, best, settings, best_scores
        )
        if improved:
            save_checkpoint(
                best_path,
                model,
                optimizer,
                scheduler,
                epoch,
                best,
                settings,
                best_scores,
            )
        if args.dataset == "reblur" and improved_ssim:
            save_checkpoint(
                args.output / "best_ssim_model.pth",
                model,
                optimizer,
                scheduler,
                epoch,
                best,
                settings,
                best_scores,
            )
        row = dict(
            epoch=epoch,
            train_loss=total / len(train_loader),
            val_loss=val_loss,
            PSNR=psnr,
            SSIM=ssim,
        )
        path = args.output / "metrics.csv"
        exists = path.exists()
        with path.open("a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(row))
            if not exists:
                writer.writeheader()
            writer.writerow(row)
        print(row, flush=True)


if __name__ == "__main__":
    main()
