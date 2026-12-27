"""Evaluate a trained SonoLamp central ACD checkpoint on a validation or test split."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from sonolamp.constants import ACD_INPUT_SIZE
from sonolamp.datasets import SingleModalAcdDataset, build_acd_asp_transform, load_paired_acd_records
from sonolamp.losses import DepthStandardizer, get_device
from sonolamp.metrics import classify_acd_band, compute_acd_metrics
from sonolamp.models import ASPAcdResNet50, load_model_checkpoint


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate SonoLamp central ACD model.")
    p.add_argument("--checkpoint", type=str, default="checkpoints/acd.pt")
    p.add_argument("--test-csv", type=str, default="data/test.csv")
    p.add_argument("--img-root", type=str, default="data/images")
    p.add_argument("--output-dir", type=str, default="outputs/eval_acd")
    p.add_argument("--image-size", type=int, default=ACD_INPUT_SIZE)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--device", type=str, default="")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = get_device(args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    records = load_paired_acd_records(args.test_csv, args.img_root, require_ubm=False)
    ds = SingleModalAcdDataset(records, modality="asp", transform=build_acd_asp_transform(False, args.image_size))
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=(device.type == "cuda"))

    model = ASPAcdResNet50(pretrained=False).to(device)
    payload = load_model_checkpoint(model, args.checkpoint, device=device)
    std_state = payload.get("extra", {}).get("depth_standardizer")
    if not isinstance(std_state, dict):
        raise ValueError("Checkpoint is missing extra['depth_standardizer'].")
    standardizer = DepthStandardizer(**std_state)

    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for images, y, _ in loader:
            images = images.to(device, non_blocking=True)
            pred = standardizer.denormalize(model(images)["pred"]).cpu().numpy()
            preds.append(pred)
            targets.append(y.numpy())

    y_pred = np.concatenate(preds)
    y_true = np.concatenate(targets)
    metrics = compute_acd_metrics(y_true, y_pred)

    report = {"num_eyes": len(records), "checkpoint": args.checkpoint, "metrics": metrics}
    (out_dir / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    with (out_dir / "predictions.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["case_id", "eye_side_id", "image_path", "acd_true_mm", "acd_pred_mm", "abs_error_mm", "acd_band"],
        )
        writer.writeheader()
        for r, yt, yp in zip(records, y_true, y_pred):
            writer.writerow(
                {
                    "case_id": r.case_id,
                    "eye_side_id": r.eye_side_id,
                    "image_path": r.asp_rel_path,
                    "acd_true_mm": f"{float(yt):.4f}",
                    "acd_pred_mm": f"{float(yp):.4f}",
                    "abs_error_mm": f"{abs(float(yp) - float(yt)):.4f}",
                    "acd_band": classify_acd_band(float(yp)),
                }
            )

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
