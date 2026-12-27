from __future__ import annotations

QUADRANTS = ("superior", "inferior", "nasal", "temporal")
ANGLE_LABELS = ("open", "narrow", "close")
ANGLE_MAP = {label: idx for idx, label in enumerate(ANGLE_LABELS)}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

ANGLE_INPUT_HW = (384, 512)
UBM_QUADRANT_HW = (224, 352)
ACD_INPUT_SIZE = 224

# Default logistic calibration parameters fitted on the validation set:
# logit(p) = CALIBRATION_INTERCEPT + CALIBRATION_SLOPE * log(max(s, 1e-6))
CALIBRATION_INTERCEPT = -1.2320855
CALIBRATION_SLOPE = 2.2732676

# Validation-derived probability cut-offs targeting >=95% and >=90% sensitivity
LOW_RISK_CUTOFF = 0.0430082798
HIGH_RISK_CUTOFF = 0.0674685407

# Central ACD display bands (mm)
ACD_SHALLOW_UPPER = 2.00
ACD_INTERMEDIATE_UPPER = 2.35
