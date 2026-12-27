"""Evaluate a SonoLamp angle-closure ensemble on a validation or test split."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from sonolamp.constants import (
    ANGLE_INPUT_HW,
    CALIBRATION_INTERCEPT,
    CALIBRATION_SLOPE,
    QUADRANTS,
)
from sonolamp.datasets import ASPAngleDataset, build_angle_transform, load_angle_records
from sonolamp.losses import get_device
from sonolamp.metrics import (
    any_closure_score,
    apply_logistic_calibration,
    classify_risk,
    compute_angle_metrics,
    eye_closure_score,
    fit_logistic_calibration,
)
from sonolamp.models import ASPAngleResNet50, load_model_checkpoint


@torch.no_grad()
def predict_ensemble_probs(
    checkpoints: list[str],
    records,
    device: torch.device,
    batch_size: int,
    num_workers: int,
) -> np.ndarray:
    ds = ASPAngleDataset(records, transform=build_angle_transform(train=False, input_hw=ANGLE_INPUT_HW))
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )
    prob_sum = np.zeros((len(records), 4, 3), dtype=np.float64)
    for ckpt in checkpoints:
        model = ASPAngleResNet50(pretrained=False).to(device)
        load_model_checkpoint(model, ckpt, device=device)
        model.eval()
        offset = 0
        for images, _, _ in loader:
            images = images.to(device, non_blocking=True)
            probs = torch.softmax(model(images)["logits"].float(), dim=-1).cpu().numpy()
            bs = probs.shape[0]
            prob_sum[offset : offset + bs] += probs
            offset += bs
    return prob_sum / len(checkpoints)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate SonoLamp angle-closure ensemble.")
    p.add_argument(
        "--checkpoints",
        nargs="+",
        default=[
            "checkpoints/angle_1.pt",
            "checkpoints/angle_2.pt",
            "checkpoints/angle_3.pt",
        ],
    )
    p.add_argument("--test-csv", type=str, default="data/test.csv")
    p.add_argument("--val-csv", type=str, default="",
                   help="Optional validation CSV to refit logistic calibration instead of using default parameters.")
    p.add_argument("--img-root", type=str, default="data/images")
    p.add_argument("--output-dir", type=str, default="outputs/eval_angle")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--device", type=str, default="")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = get_device(args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    intercept, slope = CALIBRATION_INTERCEPT, CALIBRATION_SLOPE
    if args.val_csv:
        val_records = load_angle_records(args.val_csv, args.img_root)
        val_probs = predict_ensemble_probs(args.checkpoints, val_records, device, args.batch_size, args.num_workers)
        val_y = np.array([r.angle_targets for r in val_records], dtype=np.int64)
        val_multi = ((val_y == 2).sum(axis=1) >= 2).astype(int)
        intercept, slope = fit_logistic_calibration(eye_closure_score(val_probs), val_multi)

    test_records = load_angle_records(args.test_csv, args.img_root)
    probs = predict_ensemble_probs(args.checkpoints, test_records, device, args.batch_size, args.num_workers)
    y_true = np.array([r.angle_targets for r in test_records], dtype=np.int64)

    raw_multi = eye_closure_score(probs)
    raw_any = any_closure_score(probs)
    cal_probs = apply_logistic_calibration(raw_multi, intercept=intercept, slope=slope)
    metrics = compute_angle_metrics(y_true, probs, calibrated_probs=cal_probs)

    report = {
        "num_eyes": len(test_records),
        "checkpoints": args.checkpoints,
        "calibration": {"intercept": intercept, "slope": slope},
        "metrics": metrics,
    }
    (out_dir / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    pred_csv = out_dir / "predictions.csv"
    fieldnames = [
        "case_id",
        "eye_side_id",
        "image_path",
        "multi_quadrant_score",
        "any_closure_score",
        "calibrated_prob",
        "risk_category",
    ]
    for q in QUADRANTS:
        fieldnames.extend([f"{q}_true", f"{q}_pred", f"{q}_prob_open", f"{q}_prob_narrow", f"{q}_prob_close"])

    with pred_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for i, r in enumerate(test_records):
            row = {
                "case_id": r.case_id,
                "eye_side_id": r.eye_side_id,
                "image_path": r.image_rel_path,
                "multi_quadrant_score": f"{raw_multi[i]:.6f}",
                "any_closure_score": f"{raw_any[i]:.6f}",
                "calibrated_prob": f"{cal_probs[i]:.6f}",
                "risk_category": classify_risk(float(cal_probs[i])),
            }
            for q_idx, q in enumerate(QUADRANTS):
                row[f"{q}_true"] = int(y_true[i, q_idx])
                row[f"{q}_pred"] = int(probs[i, q_idx].argmax())
                row[f"{q}_prob_open"] = f"{probs[i, q_idx, 0]:.6f}"
                row[f"{q}_prob_narrow"] = f"{probs[i, q_idx, 1]:.6f}"
                row[f"{q}_prob_close"] = f"{probs[i, q_idx, 2]:.6f}"
            writer.writerow(row)

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
