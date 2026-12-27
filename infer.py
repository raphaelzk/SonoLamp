"""Run SonoLamp inference from a single slit-lamp photograph or a CSV list of photographs.

Outputs calibrated multi-quadrant angle-closure probability, risk category
(low < 4.30%, intermediate 4.30% to < 6.75%, high >= 6.75%), per-quadrant
probabilities, and estimated central anterior chamber depth (mm).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from sonolamp.constants import (
    ACD_INPUT_SIZE,
    ANGLE_INPUT_HW,
    CALIBRATION_INTERCEPT,
    CALIBRATION_SLOPE,
    QUADRANTS,
)
from sonolamp.datasets import build_acd_asp_transform, build_angle_transform
from sonolamp.losses import DepthStandardizer, get_device
from sonolamp.metrics import (
    any_closure_score,
    apply_logistic_calibration,
    classify_acd_band,
    classify_risk,
    eye_closure_score,
)
from sonolamp.models import ASPAcdResNet50, ASPAngleResNet50, load_model_checkpoint


def load_angle_ensemble(checkpoints: list[str], device: torch.device) -> list[ASPAngleResNet50]:
    models: list[ASPAngleResNet50] = []
    for ckpt in checkpoints:
        model = ASPAngleResNet50(pretrained=False).to(device)
        load_model_checkpoint(model, ckpt, device=device)
        model.eval()
        models.append(model)
    return models


def load_acd_branch(checkpoint: str, device: torch.device) -> tuple[ASPAcdResNet50, DepthStandardizer]:
    model = ASPAcdResNet50(pretrained=False).to(device)
    payload = load_model_checkpoint(model, checkpoint, device=device)
    std_state = payload.get("extra", {}).get("depth_standardizer")
    if not isinstance(std_state, dict):
        raise ValueError("ACD checkpoint is missing extra['depth_standardizer'].")
    model.eval()
    return model, DepthStandardizer(**std_state)


@torch.no_grad()
def predict_single_image(
    image_path: str | Path,
    angle_models: list[ASPAngleResNet50],
    acd_model: ASPAcdResNet50,
    depth_standardizer: DepthStandardizer,
    angle_tf,
    acd_tf,
    device: torch.device,
    intercept: float = CALIBRATION_INTERCEPT,
    slope: float = CALIBRATION_SLOPE,
) -> dict:
    img = Image.open(image_path).convert("RGB")

    x_angle = angle_tf(img).unsqueeze(0).to(device)
    probs_sum = np.zeros((4, 3), dtype=np.float64)
    for model in angle_models:
        logits = model(x_angle)["logits"].float()
        probs_sum += torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
    probs = probs_sum / len(angle_models)

    raw_multi = float(eye_closure_score(probs))
    raw_any = float(any_closure_score(probs))
    cal_prob = float(apply_logistic_calibration(raw_multi, intercept=intercept, slope=slope))

    x_acd = acd_tf(img).unsqueeze(0).to(device)
    acd_mm = float(depth_standardizer.denormalize(acd_model(x_acd)["pred"]).squeeze().cpu().item())

    return {
        "image_path": str(image_path),
        "multi_quadrant_closure_prob": round(cal_prob, 6),
        "risk_category": classify_risk(cal_prob),
        "raw_multi_quadrant_score": round(raw_multi, 6),
        "any_closure_score": round(raw_any, 6),
        "estimated_central_acd_mm": round(acd_mm, 3),
        "acd_band": classify_acd_band(acd_mm),
        "quadrants": {
            q: {
                "open": round(float(probs[i, 0]), 6),
                "narrow": round(float(probs[i, 1]), 6),
                "close": round(float(probs[i, 2]), 6),
            }
            for i, q in enumerate(QUADRANTS)
        },
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SonoLamp inference on anterior-segment slit-lamp photographs.")
    p.add_argument("--image", type=str, default="", help="Path to a single slit-lamp image.")
    p.add_argument("--input-csv", type=str, default="", help="CSV with an 'image_path' column for batch inference.")
    p.add_argument("--img-root", type=str, default="data/images", help="Base directory for relative paths in --input-csv.")
    p.add_argument(
        "--angle-ckpts",
        nargs="+",
        default=[
            "checkpoints/angle_1.pt",
            "checkpoints/angle_2.pt",
            "checkpoints/angle_3.pt",
        ],
    )
    p.add_argument("--acd-ckpt", type=str, default="checkpoints/acd.pt")
    p.add_argument("--output-json", type=str, default="", help="Optional path to save predictions as JSON.")
    p.add_argument("--calibration-intercept", type=float, default=CALIBRATION_INTERCEPT)
    p.add_argument("--calibration-slope", type=float, default=CALIBRATION_SLOPE)
    p.add_argument("--device", type=str, default="")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if not args.image and not args.input_csv:
        raise ValueError("Provide either --image or --input-csv.")

    device = get_device(args.device)
    angle_models = load_angle_ensemble(args.angle_ckpts, device)
    acd_model, depth_standardizer = load_acd_branch(args.acd_ckpt, device)
    angle_tf = build_angle_transform(train=False, input_hw=ANGLE_INPUT_HW)
    acd_tf = build_acd_asp_transform(train=False, image_size=ACD_INPUT_SIZE)

    if args.image:
        results = predict_single_image(
            args.image,
            angle_models,
            acd_model,
            depth_standardizer,
            angle_tf,
            acd_tf,
            device,
            intercept=args.calibration_intercept,
            slope=args.calibration_slope,
        )
    else:
        results = []
        with open(args.input_csv, "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                rel = str(row["image_path"]).strip()
                p = Path(rel)
                full_path = p if p.is_absolute() else Path(args.img_root) / p
                results.append(
                    predict_single_image(
                        full_path,
                        angle_models,
                        acd_model,
                        depth_standardizer,
                        angle_tf,
                        acd_tf,
                        device,
                        intercept=args.calibration_intercept,
                        slope=args.calibration_slope,
                    )
                )

    text = json.dumps(results, indent=2)
    if args.output_json:
        Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output_json).write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
