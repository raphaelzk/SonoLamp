"""Train 5-fold patient-grouped single-quadrant UBM teachers and assemble out-of-fold logits.

Each fold teacher is a ResNet-50 trained on 4 patient-grouped folds of radial UBM scans
(224 x 352) and predicts logits for the held-out fold. The assembled table (ubm_oof.pt)
is used by train_angle.py for cross-modal knowledge distillation.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from sonolamp.constants import UBM_QUADRANT_HW
from sonolamp.datasets import (
    UBMQuadrantDataset,
    compute_angle_class_weights,
    load_angle_records,
    patient_fold,
)
from sonolamp.losses import get_device, seed_worker, set_seed
from sonolamp.metrics import compute_angle_metrics
from sonolamp.models import UBMQuadrantTeacher


@torch.no_grad()
def predict_ubm_logits(
    model: UBMQuadrantTeacher,
    dataset: UBMQuadrantDataset,
    device: torch.device,
    batch_size: int,
    num_workers: int,
) -> torch.Tensor:
    model.eval()
    out = torch.zeros(len(dataset.records), 4, 3, dtype=torch.float32)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )
    use_amp = device.type == "cuda"
    for x, _, q_idx, eye_idx in loader:
        x = x.to(device, non_blocking=True)
        q_idx = q_idx.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits, _ = model(x, q_idx)
        logits_cpu = logits.float().cpu()
        for j in range(len(eye_idx)):
            out[int(eye_idx[j]), int(q_idx[j])] = logits_cpu[j]
    return out


def train_one_fold(args: argparse.Namespace, fold: int, train_records, val_records, device: torch.device) -> Path:
    fold_dir = Path(args.output_dir) / f"fold{fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    oof_path = fold_dir / "oof_logits.pt"

    tr_recs = [r for r in train_records if patient_fold(r.case_id, args.n_folds, args.fold_seed) != fold]
    ho_recs = [r for r in train_records if patient_fold(r.case_id, args.n_folds, args.fold_seed) == fold]
    if not tr_recs or not ho_recs:
        raise ValueError(f"Fold {fold} has empty train ({len(tr_recs)}) or held-out ({len(ho_recs)}) split.")

    set_seed(args.seed + fold)
    class_weights = compute_angle_class_weights(tr_recs).to(device)
    model = UBMQuadrantTeacher(pretrained=not args.no_pretrained).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    train_ds = UBMQuadrantDataset(tr_recs, train=True, hw=UBM_QUADRANT_HW)
    val_ds = UBMQuadrantDataset(val_records, train=False, hw=UBM_QUADRANT_HW)
    ho_ds = UBMQuadrantDataset(ho_recs, train=False, hw=UBM_QUADRANT_HW)

    val_targets = np.array([r.angle_targets for r in val_records], dtype=np.int64)
    ho_targets = np.array([r.angle_targets for r in ho_recs], dtype=np.int64)

    gen = torch.Generator().manual_seed(args.seed + fold)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        generator=gen,
        num_workers=args.num_workers,
        worker_init_fn=seed_worker,
        pin_memory=(device.type == "cuda"),
        drop_last=len(train_ds) >= args.batch_size,
    )

    steps_per_epoch = max(len(train_loader), 1)
    use_amp = args.amp and device.type == "cuda"
    best_f1 = -1.0
    best_ckpt = fold_dir / "best.pt"

    for epoch in range(args.epochs):
        model.train()
        t0 = time.time()
        loss_sum, n_seen = 0.0, 0
        for step, (x, targets, q_idx, _) in enumerate(train_loader):
            progress = epoch + step / steps_per_epoch
            if progress < args.warmup_epochs:
                lr = args.lr * (progress / max(args.warmup_epochs, 1e-6))
            else:
                denom = max(args.epochs - args.warmup_epochs, 1e-6)
                lr = args.lr * 0.5 * (1.0 + math.cos(math.pi * (progress - args.warmup_epochs) / denom))
            for group in optimizer.param_groups:
                group["lr"] = lr

            x = x.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            q_idx = q_idx.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits, _ = model(x, q_idx)
            loss = F.cross_entropy(
                logits.float(),
                targets,
                weight=class_weights,
                label_smoothing=args.label_smoothing,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            bs = targets.size(0)
            loss_sum += float(loss.item()) * bs
            n_seen += bs

        val_logits = predict_ubm_logits(model, val_ds, device, args.batch_size * 2, args.num_workers)
        val_probs = torch.softmax(val_logits, dim=-1).numpy()
        val_metrics = compute_angle_metrics(val_targets, val_probs)
        f1 = val_metrics["quadrant_macro_f1"]
        if f1 > best_f1:
            best_f1 = f1
            torch.save({"model": model.state_dict(), "epoch": epoch + 1, "val_metrics": val_metrics}, best_ckpt)
        print(
            f"[fold {fold}] epoch {epoch + 1}/{args.epochs} "
            f"loss={loss_sum / max(n_seen, 1):.4f} val_f1={f1:.4f} best={best_f1:.4f} "
            f"({time.time() - t0:.1f}s)",
            flush=True,
        )

    best_state = torch.load(best_ckpt, map_location="cpu", weights_only=False)["model"]
    model.load_state_dict(best_state)
    oof_logits = predict_ubm_logits(model, ho_ds, device, args.batch_size * 2, args.num_workers)
    ho_metrics = compute_angle_metrics(ho_targets, torch.softmax(oof_logits, dim=-1).numpy())
    torch.save(
        {
            "keys": [r.key for r in ho_recs],
            "logits": oof_logits,
            "fold": fold,
            "heldout_metrics": ho_metrics,
        },
        oof_path,
    )
    print(f"[fold {fold}] saved OOF logits to {oof_path} (heldout macro-F1={ho_metrics['quadrant_macro_f1']:.4f})")
    return oof_path


def assemble_oof_table(output_dir: Path, train_records, n_folds: int, fold_seed: int) -> Path:
    pos = {r.key: i for i, r in enumerate(train_records)}
    logits = torch.full((len(train_records), 4, 3), float("nan"), dtype=torch.float32)
    folds = torch.tensor([patient_fold(r.case_id, n_folds, fold_seed) for r in train_records], dtype=torch.long)

    for k in range(n_folds):
        payload = torch.load(output_dir / f"fold{k}" / "oof_logits.pt", map_location="cpu", weights_only=False)
        rows = [pos[key] for key in payload["keys"]]
        if any(int(folds[i]) != k for i in rows):
            raise ValueError(f"Fold {k} contains records belonging to another fold.")
        logits[rows] = payload["logits"].float()

    if torch.isnan(logits).any():
        raise ValueError("Missing OOF predictions for one or more training eyes.")

    y_true = np.array([r.angle_targets for r in train_records], dtype=np.int64)
    oof_metrics = compute_angle_metrics(y_true, torch.softmax(logits, dim=-1).numpy())
    out_path = output_dir / "ubm_oof.pt"
    torch.save(
        {
            "keys": [r.key for r in train_records],
            "logits": logits,
            "fold": folds,
            "n_folds": n_folds,
            "fold_seed": fold_seed,
            "oof_metrics": oof_metrics,
        },
        out_path,
    )
    (output_dir / "ubm_oof_metrics.json").write_text(json.dumps(oof_metrics, indent=2) + "\n", encoding="utf-8")
    print(f"Assembled OOF table: {out_path} (macro-F1={oof_metrics['quadrant_macro_f1']:.4f})")
    return out_path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train 5-fold UBM quadrant teachers and build OOF logit table.")
    p.add_argument("--train-csv", type=str, default="data/train.csv")
    p.add_argument("--val-csv", type=str, default="data/val.csv")
    p.add_argument("--img-root", type=str, default="data/images")
    p.add_argument("--output-dir", type=str, default="outputs/ubm_teachers")
    p.add_argument("--fold", type=str, default="all", help="Fold index 0..4, or 'all' to train all folds and assemble.")
    p.add_argument("--assemble-only", action="store_true")
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--fold-seed", type=int, default=2026)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--warmup-epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--label-smoothing", type=float, default=0.05)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="")
    p.add_argument("--amp", action="store_true")
    p.add_argument("--no-pretrained", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = get_device(args.device)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_records = load_angle_records(args.train_csv, args.img_root, require_ubm_quadrants=True)
    val_records = load_angle_records(args.val_csv, args.img_root, require_ubm_quadrants=True)

    if not args.assemble_only:
        if args.fold == "all":
            for k in range(args.n_folds):
                train_one_fold(args, k, train_records, val_records, device)
        else:
            train_one_fold(args, int(args.fold), train_records, val_records, device)

    if args.assemble_only or args.fold == "all":
        assemble_oof_table(output_dir, train_records, args.n_folds, args.fold_seed)


if __name__ == "__main__":
    main()
