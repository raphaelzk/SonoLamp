"""Train a SonoLamp angle-closure student network (ResNet-50) via cross-modal distillation.

During training, the student receives frontal slit-lamp anterior-segment photographs
(384 x 512 RGB) and is supervised by:
  1. Inverse-frequency class-weighted cross-entropy with label smoothing (0.1),
  2. Kullback-Leibler distillation from out-of-fold UBM quadrant teacher logits (T = 4),
  3. An auxiliary linear head regressing z-scored UBM central ACD (smooth L1 loss, discarded at inference).

Train three networks with distinct random seeds (e.g., --seed 42, 43, 44) to form the ensemble.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from sonolamp.constants import ANGLE_INPUT_HW
from sonolamp.datasets import (
    ASPAngleDataset,
    build_angle_transform,
    compute_angle_class_weights,
    compute_depth_stats,
    load_angle_records,
    patient_fold,
)
from sonolamp.losses import (
    ModelEma,
    ValidationEarlyStopping,
    get_device,
    kl_distillation_loss,
    quadrant_cross_entropy_with_label_smoothing,
    seed_worker,
    set_seed,
)
from sonolamp.metrics import compute_angle_metrics
from sonolamp.models import ASPAngleResNet50


def load_aligned_teacher_logits(table_path: str | Path, records, n_folds: int = 5, fold_seed: int = 2026) -> torch.Tensor:
    table = torch.load(str(table_path), map_location="cpu", weights_only=False)
    n_folds = int(table.get("n_folds", n_folds))
    fold_seed = int(table.get("fold_seed", fold_seed))
    index = {k: i for i, k in enumerate(table["keys"])}
    rows = [index[r.key] for r in records]
    if "fold" in table:
        for r, row_i in zip(records, rows):
            if int(table["fold"][row_i]) != patient_fold(r.case_id, n_folds, fold_seed):
                raise ValueError(f"OOF teacher fold mismatch for {r.key}.")
    return table["logits"][torch.as_tensor(rows, dtype=torch.long)].float()


@torch.no_grad()
def evaluate_angle_model(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[dict[str, float], np.ndarray]:
    model.eval()
    probs_all, targets_all = [], []
    for images, targets, _ in loader:
        images = images.to(device, non_blocking=True)
        logits = model(images)["logits"]
        probs_all.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
        targets_all.append(targets.numpy())
    probs = np.concatenate(probs_all, axis=0)
    y_true = np.concatenate(targets_all, axis=0)
    return compute_angle_metrics(y_true, probs), probs


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train SonoLamp angle-closure student network.")
    p.add_argument("--train-csv", type=str, default="data/train.csv")
    p.add_argument("--val-csv", type=str, default="data/val.csv")
    p.add_argument("--img-root", type=str, default="data/images")
    p.add_argument("--teacher-table", type=str, default="outputs/ubm_teachers/ubm_oof.pt",
                   help="Path to assembled ubm_oof.pt from train_ubm_teacher.py. Set empty to disable KD.")
    p.add_argument("--output-dir", type=str, default="outputs/angle_seed42")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--kd-weight", type=float, default=1.0)
    p.add_argument("--kd-temperature", type=float, default=4.0)
    p.add_argument("--aux-acd-weight", type=float, default=1.0)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--min-epochs", type=int, default=15)
    p.add_argument("--min-delta", type=float, default=0.001)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--device", type=str, default="")
    p.add_argument("--amp", action="store_true")
    p.add_argument("--no-pretrained", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = get_device(args.device)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2) + "\n", encoding="utf-8")

    use_aux = args.aux_acd_weight > 0.0
    train_records = load_angle_records(args.train_csv, args.img_root, require_depth=use_aux)
    val_records = load_angle_records(args.val_csv, args.img_root, require_depth=False)

    train_patients = {r.case_id for r in train_records}
    val_patients = {r.case_id for r in val_records}
    if train_patients & val_patients:
        raise AssertionError("Patient overlap detected between training and validation splits.")

    model = ASPAngleResNet50(pretrained=not args.no_pretrained).to(device)
    params = list(model.parameters())

    teacher_logits = None
    if args.teacher_table and args.kd_weight > 0.0:
        teacher_logits = load_aligned_teacher_logits(args.teacher_table, train_records).to(device)

    aux_head = None
    aux_targets = None
    if use_aux:
        depth_stats = compute_depth_stats([r.depth for r in train_records if r.depth is not None])
        depths = torch.tensor([float(r.depth) for r in train_records], dtype=torch.float32, device=device)
        aux_targets = (depths - depth_stats["mean"]) / depth_stats["std"]
        aux_head = nn.Linear(model.encoder.feature_dim, 1).to(device)
        params.extend(aux_head.parameters())

    class_weights = compute_angle_class_weights(train_records).to(device)
    ema = ModelEma(model, decay=args.ema_decay)
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda k: 0.5 * (1.0 + math.cos(math.pi * k / max(args.epochs, 1))),
    )
    stopper = ValidationEarlyStopping(
        patience=args.patience,
        min_delta=args.min_delta,
        min_epochs=args.min_epochs,
    )

    train_ds = ASPAngleDataset(train_records, transform=build_angle_transform(train=True, input_hw=ANGLE_INPUT_HW))
    val_ds = ASPAngleDataset(val_records, transform=build_angle_transform(train=False, input_hw=ANGLE_INPUT_HW))
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    sampler_gen = torch.Generator().manual_seed(args.seed)
    use_amp = args.amp and device.type == "cuda"
    best_f1 = -1.0
    best_epoch = 0

    for epoch in range(1, args.epochs + 1):
        if stopper.stopped_epoch is not None:
            break
        t0 = time.time()
        model.train()
        if aux_head is not None:
            aux_head.train()

        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            generator=sampler_gen,
            num_workers=args.num_workers,
            worker_init_fn=seed_worker,
            pin_memory=(device.type == "cuda"),
        )

        loss_sum, n_seen = 0.0, 0
        for images, labels, meta in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            idx = meta["index"].to(device, non_blocking=True)

            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                out = model(images)

            loss_sup = quadrant_cross_entropy_with_label_smoothing(
                out["logits"].float(),
                labels,
                weight=class_weights,
                smoothing=args.label_smoothing,
            )
            loss = loss_sup

            if teacher_logits is not None:
                loss = loss + args.kd_weight * kl_distillation_loss(
                    out["logits"],
                    teacher_logits[idx],
                    temperature=args.kd_temperature,
                )

            if aux_head is not None and aux_targets is not None:
                pred_aux = aux_head(out["global_features"].float()).squeeze(-1)
                loss = loss + args.aux_acd_weight * F.smooth_l1_loss(pred_aux, aux_targets[idx])

            if not torch.isfinite(loss):
                raise FloatingPointError("Encountered nonfinite training loss.")

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm)
            optimizer.step()
            ema.update(model)

            bs = labels.size(0)
            loss_sum += float(loss.item()) * bs
            n_seen += bs

        val_metrics, _ = evaluate_angle_model(ema.module, val_loader, device)
        val_f1 = val_metrics["quadrant_macro_f1"]
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_epoch = epoch
            torch.save(
                {
                    "model": ema.module.state_dict(),
                    "epoch": epoch,
                    "seed": args.seed,
                    "val_metrics": val_metrics,
                },
                out_dir / "best.pt",
            )

        stopper.step(val_f1, epoch)
        scheduler.step()
        log_row = {
            "epoch": epoch,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train_loss": loss_sum / max(n_seen, 1),
            "val": val_metrics,
            "seconds": round(time.time() - t0, 2),
        }
        with (out_dir / "epochs.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(log_row) + "\n")
        print(
            f"epoch {epoch:02d}/{args.epochs} loss={log_row['train_loss']:.4f} "
            f"val_f1={val_f1:.4f} val_auroc={val_metrics['multi_quadrant_auroc']:.4f} "
            f"best={best_epoch} ({best_f1:.4f})",
            flush=True,
        )

    summary = {"best_epoch": best_epoch, "best_val_macro_f1": best_f1, "early_stopping": stopper.summary()}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
