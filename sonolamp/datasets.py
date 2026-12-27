from __future__ import annotations

from collections import Counter
import csv
from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Iterable

from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms as T
from torchvision.transforms import InterpolationMode

from .constants import (
    ACD_INPUT_SIZE,
    ANGLE_INPUT_HW,
    ANGLE_MAP,
    IMAGENET_MEAN,
    IMAGENET_STD,
    QUADRANTS,
    UBM_QUADRANT_HW,
)


def eye_key(case_id: str, eye_side_id: str | int) -> str:
    return f"{str(case_id).strip()}:{str(eye_side_id).strip()}"


def patient_fold(case_id: str, n_folds: int = 5, seed: int = 2026) -> int:
    digest = hashlib.sha256(f"{seed}:{str(case_id).strip()}".encode("utf-8")).hexdigest()
    return int(digest, 16) % n_folds


def _join(root: str | Path, rel_path: str) -> str:
    rel = str(rel_path or "").strip()
    if not rel:
        return ""
    p = Path(rel)
    if p.is_absolute():
        return str(p)
    return str(Path(root) / p)


def _check_columns(fieldnames: Iterable[str] | None, required: Iterable[str], csv_path: str | Path) -> None:
    cols = set(fieldnames or [])
    missing = [c for c in required if c not in cols]
    if missing:
        raise ValueError(f"{csv_path} is missing required columns: {missing}")


@dataclass
class AngleRecord:
    row_idx: int
    case_id: str
    eye_side_id: str
    image_rel_path: str
    image_abs_path: str
    angle_targets: tuple[int, int, int, int]
    depth: float | None = None
    ubm_quadrant_paths: tuple[str, str, str, str] | None = None

    @property
    def key(self) -> str:
        return eye_key(self.case_id, self.eye_side_id)


@dataclass
class PairedAcdRecord:
    row_idx: int
    case_id: str
    eye_side_id: str
    asp_rel_path: str
    asp_abs_path: str
    ubm_rel_path: str
    ubm_abs_path: str
    depth: float


def load_angle_records(
    csv_path: str | Path,
    image_root: str | Path,
    *,
    require_depth: bool = False,
    require_ubm_quadrants: bool = False,
    strict_exists: bool = False,
) -> list[AngleRecord]:
    required = ["case_id", "eye_side_id", "image_path", *QUADRANTS]
    if require_depth:
        required.append("depth")
    if require_ubm_quadrants:
        required.extend([f"{q}_ubm_path" for q in QUADRANTS])

    records: list[AngleRecord] = []
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        _check_columns(reader.fieldnames, required, csv_path)
        for row_idx, row in enumerate(reader):
            rel_path = str(row["image_path"]).strip()
            abs_path = _join(image_root, rel_path)
            if strict_exists and not Path(abs_path).is_file():
                continue
            try:
                targets = tuple(ANGLE_MAP[str(row[q]).strip().lower()] for q in QUADRANTS)
            except KeyError:
                continue

            depth_val: float | None = None
            raw_depth = str(row.get("depth", "")).strip()
            if raw_depth:
                try:
                    depth_val = float(raw_depth)
                except ValueError:
                    depth_val = None
            if require_depth and depth_val is None:
                continue

            ubm_paths: tuple[str, str, str, str] | None = None
            if require_ubm_quadrants:
                ubm_paths = tuple(_join(image_root, str(row[f"{q}_ubm_path"]).strip()) for q in QUADRANTS)
                if strict_exists and any(not Path(p).is_file() for p in ubm_paths):
                    continue

            records.append(
                AngleRecord(
                    row_idx=row_idx,
                    case_id=str(row["case_id"]).strip(),
                    eye_side_id=str(row["eye_side_id"]).strip(),
                    image_rel_path=rel_path,
                    image_abs_path=abs_path,
                    angle_targets=targets,
                    depth=depth_val,
                    ubm_quadrant_paths=ubm_paths,
                )
            )
    return records


def load_paired_acd_records(
    csv_path: str | Path,
    image_root: str | Path,
    *,
    require_ubm: bool = True,
    strict_exists: bool = False,
) -> list[PairedAcdRecord]:
    required = ["case_id", "eye_side_id", "image_path", "depth"]
    if require_ubm:
        required.append("acd_img")

    records: list[PairedAcdRecord] = []
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        _check_columns(reader.fieldnames, required, csv_path)
        for row_idx, row in enumerate(reader):
            asp_rel = str(row["image_path"]).strip()
            ubm_rel = str(row.get("acd_img", "")).strip()
            asp_abs = _join(image_root, asp_rel)
            ubm_abs = _join(image_root, ubm_rel) if ubm_rel else ""
            if strict_exists:
                if not Path(asp_abs).is_file():
                    continue
                if require_ubm and not Path(ubm_abs).is_file():
                    continue
            try:
                depth = float(row["depth"])
            except (TypeError, ValueError):
                continue
            records.append(
                PairedAcdRecord(
                    row_idx=row_idx,
                    case_id=str(row["case_id"]).strip(),
                    eye_side_id=str(row["eye_side_id"]).strip(),
                    asp_rel_path=asp_rel,
                    asp_abs_path=asp_abs,
                    ubm_rel_path=ubm_rel,
                    ubm_abs_path=ubm_abs,
                    depth=depth,
                )
            )
    return records


def compute_angle_class_weights(records: list[AngleRecord]) -> torch.Tensor:
    counts = Counter()
    for r in records:
        counts.update(r.angle_targets)
    total = sum(counts.values())
    weights = [total / (3.0 * max(counts.get(c, 1), 1)) for c in range(3)]
    return torch.tensor(weights, dtype=torch.float32)


def compute_depth_stats(depths: Iterable[float]) -> dict[str, float]:
    values = torch.tensor([float(d) for d in depths], dtype=torch.float32)
    return {
        "mean": float(values.mean().item()),
        "std": float(values.std(unbiased=False).item() + 1e-6),
    }


def build_angle_transform(train: bool, input_hw: tuple[int, int] = ANGLE_INPUT_HW) -> T.Compose:
    ops: list = [T.Resize(input_hw, interpolation=InterpolationMode.BICUBIC)]
    if train:
        ops.append(T.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1, hue=0.02))
    ops.extend([T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    return T.Compose(ops)


def build_acd_asp_transform(train: bool, image_size: int = ACD_INPUT_SIZE) -> T.Compose:
    resize_size = int(round(image_size * 1.14))
    ops: list = [
        T.Resize(resize_size, interpolation=InterpolationMode.BICUBIC),
        T.CenterCrop(image_size),
    ]
    if train:
        ops.append(T.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1, hue=0.02))
    ops.extend([T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    return T.Compose(ops)


def build_acd_ubm_transform(train: bool = False, image_size: int = ACD_INPUT_SIZE) -> T.Compose:
    resize_size = int(round(image_size * 1.14))
    ops: list = [
        T.Resize(resize_size, interpolation=InterpolationMode.BICUBIC),
        T.CenterCrop(image_size),
    ]
    if train:
        ops.append(T.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.05, hue=0.01))
    ops.extend([T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    return T.Compose(ops)


class ASPAngleDataset(Dataset):
    def __init__(self, records: list[AngleRecord], transform=None):
        self.records = records
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        r = self.records[idx]
        image = Image.open(r.image_abs_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        target = torch.tensor(r.angle_targets, dtype=torch.long)
        meta = {
            "index": idx,
            "row_idx": r.row_idx,
            "case_id": r.case_id,
            "eye_side_id": r.eye_side_id,
            "key": r.key,
            "image_path": r.image_rel_path,
        }
        return image, target, meta


class UBMQuadrantDataset(Dataset):
    """Single-quadrant radial UBM dataset yielding (image, label, quadrant_idx, eye_idx)."""

    def __init__(self, records: list[AngleRecord], train: bool, hw: tuple[int, int] = UBM_QUADRANT_HW):
        self.records = records
        self.train = train
        self.hw = hw
        ratio = hw[1] / hw[0]
        if train:
            self.transform = T.Compose(
                [
                    T.RandomResizedCrop(hw, scale=(0.8, 1.0), ratio=(ratio * 0.9, ratio * 1.1), antialias=True),
                    T.ColorJitter(brightness=0.2, contrast=0.2),
                    T.ToTensor(),
                ]
            )
        else:
            self.transform = T.Compose([T.Resize(hw, interpolation=InterpolationMode.BICUBIC), T.ToTensor()])
        self.mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(3, 1, 1)

    def __len__(self) -> int:
        return len(self.records) * 4

    def __getitem__(self, idx: int):
        eye_idx = idx // 4
        quad_idx = idx % 4
        r = self.records[eye_idx]
        if r.ubm_quadrant_paths is None:
            raise ValueError(f"Record {r.key} is missing UBM quadrant paths.")
        img = Image.open(r.ubm_quadrant_paths[quad_idx]).convert("L")
        x = self.transform(img).expand(3, -1, -1)
        x = (x - self.mean) / self.std
        return x, int(r.angle_targets[quad_idx]), quad_idx, eye_idx


class PairedAcdDataset(Dataset):
    def __init__(self, records: list[PairedAcdRecord], student_transform=None, teacher_transform=None):
        self.records = records
        self.student_transform = student_transform
        self.teacher_transform = teacher_transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        r = self.records[idx]
        asp_img = Image.open(r.asp_abs_path).convert("RGB")
        ubm_img = Image.open(r.ubm_abs_path).convert("RGB")
        if self.student_transform is not None:
            asp_img = self.student_transform(asp_img)
        if self.teacher_transform is not None:
            ubm_img = self.teacher_transform(ubm_img)
        target = torch.tensor(r.depth, dtype=torch.float32)
        meta = {"case_id": r.case_id, "eye_side_id": r.eye_side_id, "image_path": r.asp_rel_path}
        return asp_img, ubm_img, target, meta


class SingleModalAcdDataset(Dataset):
    def __init__(self, records: list[PairedAcdRecord], *, modality: str = "asp", transform=None):
        self.records = records
        self.modality = modality
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        r = self.records[idx]
        path = r.asp_abs_path if self.modality == "asp" else r.ubm_abs_path
        img = Image.open(path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        target = torch.tensor(r.depth, dtype=torch.float32)
        meta = {"case_id": r.case_id, "eye_side_id": r.eye_side_id, "image_path": r.asp_rel_path}
        return img, target, meta
