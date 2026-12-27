"""Train the SonoLamp central anterior chamber depth (ACD) branch.

Supports two stages:
  --stage teacher   Train the axial UBM ResNet-50 teacher on axial UBM scans.
  --stage distill   Train the ASP ResNet-50 student with prediction and feature
                    distillation from the frozen axial UBM teacher.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from sonolamp.constants import ACD_INPUT_SIZE
from sonolamp.datasets import (
    PairedAcdDataset,
    SingleModalAcdDataset,
    build_acd_asp_transform,
    build_acd_ubm_transform,
    compute_depth_stats,
    load_paired_acd_records,
)
from sonolamp.losses import DepthStandardizer, ModelEma, get_device, set_seed
from sonolamp.metrics import compute_acd_metrics
from sonolamp.models import ASPAcdResNet50, FeatureAlignMLP, UBMAcdResNet50, load_model_checkpoint


@torch.no_grad()
def evaluate_acd_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    standardizer: DepthStandardizer,
) -> dict[str, float]:
    model.eval()
    preds, targets = [], []
    for images, y, _ in loader:
        images = images.to(device, non_blocking=True)
        pred_norm = model(images)["pred"]
        pred = standardizer.denormalize(pred_norm).cpu().numpy()
        preds.append(pred)
        targets.append(y.numpy())
    return compute_acd_metrics(np.concatenate(targets), np.concatenate(preds))


def train_teacher(args: argparse.Namespace, train_records, val_records, standardizer: DepthStandardizer, device: torch.device) -> None:
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_ds = SingleModalAcdDataset(train_records, modality="ubm", transform=build_acd_ubm_transform(True, args.image_size))
    val_ds = SingleModalAcdDataset(val_records, modality="ubm", transform=build_acd_ubm_transform(False, args.image_size))
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=(device.type == "cuda"))

    model = UBMAcdResNet50(pretrained=not args.no_pretrained, head_hidden_dim=args.head_hidden_dim, dropout=args.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.SmoothL1Loss()
    use_amp = args.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_mae = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum, n_seen = 0.0, 0
        for images, y, _ in train_loader:
            images = images.to(device, non_blocking=True)
            y_norm = standardizer.normalize(y.to(device, non_blocking=True))
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss = criterion(model(images)["pred"], y_norm)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss.item()) * images.size(0)
            n_seen += images.size(0)

        val_metrics = evaluate_acd_model(model, val_loader, device, standardizer)
        if val_metrics["mae"] < best_mae:
            best_mae = val_metrics["mae"]
            torch.save(
                {
                    "model": model.state_dict(),
                    "epoch": epoch,
                    "best_metric": best_mae,
                    "extra": {"task": "ubm_acd_teacher", "depth_standardizer": standardizer.state_dict(), "val_metrics": val_metrics},
                },
                out_dir / "best.pt",
            )
        scheduler.step()
        print(f"[teacher] epoch {epoch:02d}/{args.epochs} loss={loss_sum / max(n_seen, 1):.4f} val_mae={val_metrics['mae']:.4f} best={best_mae:.4f}", flush=True)


def train_distill(args: argparse.Namespace, train_records, val_records, standardizer: DepthStandardizer, device: torch.device) -> None:
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2) + "\n", encoding="utf-8")

    train_ds = PairedAcdDataset(
        train_records,
        student_transform=build_acd_asp_transform(True, args.image_size),
        teacher_transform=build_acd_ubm_transform(False, args.image_size),
    )
    val_ds = SingleModalAcdDataset(val_records, modality="asp", transform=build_acd_asp_transform(False, args.image_size))
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=(device.type == "cuda"))

    student = ASPAcdResNet50(pretrained=not args.no_pretrained, head_hidden_dim=args.head_hidden_dim, dropout=args.dropout).to(device)
    if args.student_init_ckpt:
        load_model_checkpoint(student, args.student_init_ckpt, device=device)

    teacher = UBMAcdResNet50(pretrained=False, head_hidden_dim=args.head_hidden_dim, dropout=args.dropout).to(device)
    load_model_checkpoint(teacher, args.teacher_ckpt, device=device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    align_layer = FeatureAlignMLP(
        in_dim=student.encoder.feature_dim,
        hidden_dim=args.align_hidden_dim,
        out_dim=teacher.encoder.feature_dim,
        dropout=args.dropout,
    ).to(device)

    ema = ModelEma(student, decay=args.ema_decay) if args.ema_decay > 0 else None
    optimizer = torch.optim.AdamW(
        list(student.parameters()) + list(align_layer.parameters()),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.SmoothL1Loss()
    use_amp = args.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_mae = float("inf")
    best_epoch = 0

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        student.train()
        align_layer.train()
        loss_sum, n_seen = 0.0, 0

        for asp_imgs, ubm_imgs, y, _ in train_loader:
            asp_imgs = asp_imgs.to(device, non_blocking=True)
            ubm_imgs = ubm_imgs.to(device, non_blocking=True)
            y_norm = standardizer.normalize(y.to(device, non_blocking=True))

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                s_out = student(asp_imgs)
                sup_loss = criterion(s_out["pred"], y_norm)
                loss = sup_loss

                if epoch >= args.distill_start_epoch:
                    with torch.no_grad():
                        t_out = teacher(ubm_imgs)
                    pred_kd = criterion(s_out["pred"], t_out["pred"].detach())
                    aligned_feat = align_layer(s_out["features"])
                    feat_kd = (1.0 - F.cosine_similarity(aligned_feat, t_out["features"].detach(), dim=1)).mean()
                    loss = sup_loss + args.lambda_pred * pred_kd + args.lambda_feat * feat_kd

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            if ema is not None:
                ema.update(student)

            bs = asp_imgs.size(0)
            loss_sum += float(loss.item()) * bs
            n_seen += bs

        eval_model = ema.module if ema is not None else student
        val_metrics = evaluate_acd_model(eval_model, val_loader, device, standardizer)
        if val_metrics["mae"] < best_mae:
            best_mae = val_metrics["mae"]
            best_epoch = epoch
            torch.save(
                {
                    "model": eval_model.state_dict(),
                    "epoch": epoch,
                    "best_metric": best_mae,
                    "extra": {
                        "task": "sonolamp_acd_distill",
                        "depth_standardizer": standardizer.state_dict(),
                        "val_metrics": val_metrics,
                    },
                },
                out_dir / "best.pt",
            )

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
            f"[distill] epoch {epoch:02d}/{args.epochs} loss={log_row['train_loss']:.4f} "
            f"val_mae={val_metrics['mae']:.4f} val_r={val_metrics['pearson_r']:.4f} "
            f"best={best_epoch} ({best_mae:.4f})",
            flush=True,
        )

    summary = {"best_epoch": best_epoch, "best_val_mae": best_mae}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train SonoLamp central ACD teacher or distilled student.")
    p.add_argument("--stage", choices=["teacher", "distill"], default="distill")
    p.add_argument("--train-csv", type=str, default="data/train.csv")
    p.add_argument("--val-csv", type=str, default="data/val.csv")
    p.add_argument("--img-root", type=str, default="data/images")
    p.add_argument("--teacher-ckpt", type=str, default="outputs/ubm_acd_teacher/best.pt")
    p.add_argument("--student-init-ckpt", type=str, default="", help="Optional warm-start checkpoint for ASP student.")
    p.add_argument("--output-dir", type=str, default="outputs/acd_distill")
    p.add_argument("--image-size", type=int, default=ACD_INPUT_SIZE)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--head-hidden-dim", type=int, default=512)
    p.add_argument("--align-hidden-dim", type=int, default=2048)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--distill-start-epoch", type=int, default=5)
    p.add_argument("--lambda-pred", type=float, default=0.5)
    p.add_argument("--lambda-feat", type=float, default=0.05)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="")
    p.add_argument("--amp", action="store_true")
    p.add_argument("--no-pretrained", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = get_device(args.device)

    train_records = load_paired_acd_records(args.train_csv, args.img_root, require_ubm=True)
    val_records = load_paired_acd_records(args.val_csv, args.img_root, require_ubm=(args.stage == "teacher"))

    if {r.case_id for r in train_records} & {r.case_id for r in val_records}:
        raise AssertionError("Patient overlap detected between training and validation splits.")

    standardizer = DepthStandardizer(**compute_depth_stats([r.depth for r in train_records]))
    if args.stage == "teacher":
        train_teacher(args, train_records, val_records, standardizer, device)
    else:
        train_distill(args, train_records, val_records, standardizer, device)


if __name__ == "__main__":
    main()
