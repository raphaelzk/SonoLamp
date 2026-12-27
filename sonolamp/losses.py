from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
import math
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def seed_worker(_worker_id: int) -> None:
    s = torch.initial_seed() % 2**32
    random.seed(s)
    np.random.seed(s)


def get_device(device: str = "") -> torch.device:
    if device:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class DepthStandardizer:
    def __init__(self, mean: float, std: float):
        self.mean = float(mean)
        self.std = float(std)

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std

    def denormalize(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.std + self.mean

    def state_dict(self) -> dict[str, float]:
        return {"mean": self.mean, "std": self.std}


def quadrant_cross_entropy_with_label_smoothing(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    weight: torch.Tensor | None = None,
    smoothing: float = 0.1,
) -> torch.Tensor:
    flat_logits = logits.reshape(-1, logits.size(-1))
    flat_targets = labels.reshape(-1)
    if smoothing <= 0:
        return F.cross_entropy(flat_logits, flat_targets, weight=weight)

    num_classes = flat_logits.size(-1)
    log_probs = F.log_softmax(flat_logits, dim=-1)
    with torch.no_grad():
        true_dist = torch.full_like(log_probs, smoothing / num_classes)
        true_dist.scatter_(1, flat_targets.unsqueeze(1), 1.0 - smoothing + smoothing / num_classes)

    if weight is not None:
        class_weight = weight.to(flat_logits.device).unsqueeze(0).expand_as(log_probs)
        loss = -(true_dist * log_probs * class_weight).sum(dim=-1)
        normalizer = (true_dist * class_weight).sum(dim=-1).clamp_min(1e-12)
        return (loss / normalizer).mean()
    return -(true_dist * log_probs).sum(dim=-1).mean()


def kl_distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float = 4.0,
) -> torch.Tensor:
    s_log = F.log_softmax(student_logits.float().reshape(-1, 3) / temperature, dim=-1)
    t_prob = F.softmax(teacher_logits.float().reshape(-1, 3) / temperature, dim=-1)
    return F.kl_div(s_log, t_prob, reduction="batchmean") * (temperature**2)


class ModelEma:
    def __init__(self, module: nn.Module, decay: float = 0.999):
        self.module = copy.deepcopy(module).eval()
        self.decay = float(decay)
        for param in self.module.parameters():
            param.requires_grad_(False)

    @torch.no_grad()
    def update(self, module: nn.Module) -> None:
        ema_state = self.module.state_dict()
        model_state = module.state_dict()
        for key, ema_tensor in ema_state.items():
            model_tensor = model_state[key].detach()
            if not torch.is_floating_point(ema_tensor):
                ema_tensor.copy_(model_tensor)
            else:
                ema_tensor.mul_(self.decay).add_(model_tensor, alpha=1.0 - self.decay)


@dataclass
class ValidationEarlyStopping:
    patience: int = 10
    min_delta: float = 0.001
    min_epochs: int = 15
    last_epoch: int = 0
    best_metric: float | None = None
    best_epoch: int = 0
    improvement_anchor: float | None = None
    bad_epochs: int = 0
    stopped_epoch: int | None = None

    def step(self, metric: float, epoch: int) -> bool:
        metric = float(metric)
        if not math.isfinite(metric):
            raise FloatingPointError("Nonfinite validation metric.")
        self.last_epoch = epoch
        if self.best_metric is None or metric > self.best_metric:
            self.best_metric = metric
            self.best_epoch = epoch
        if self.improvement_anchor is None or metric - self.improvement_anchor >= self.min_delta:
            self.improvement_anchor = metric
            self.bad_epochs = 0
        else:
            self.bad_epochs += 1
        if epoch >= self.min_epochs and self.bad_epochs >= self.patience:
            self.stopped_epoch = epoch
        return self.stopped_epoch is not None

    def summary(self) -> dict:
        return asdict(self)
