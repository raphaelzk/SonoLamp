from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from torchvision.models import ResNet50_Weights, resnet50


class ResNet50Encoder(nn.Module):
    def __init__(self, pretrained: bool = True):
        super().__init__()
        weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        model = resnet50(weights=weights)
        self.feature_dim = model.fc.in_features
        self.stem = nn.Sequential(model.conv1, model.bn1, model.relu, model.maxpool)
        self.layer1 = model.layer1
        self.layer2 = model.layer2
        self.layer3 = model.layer3
        self.layer4 = model.layer4
        self.pool = model.avgpool

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.pool(x)
        return torch.flatten(x, 1)


class QuadrantFeatureProjector(nn.Module):
    def __init__(self, in_dim: int, out_dim: int = 512, num_quadrants: int = 4, dropout: float = 0.2):
        super().__init__()
        self.num_quadrants = num_quadrants
        self.out_dim = out_dim
        self.proj = nn.Sequential(
            nn.Linear(in_dim, num_quadrants * out_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).view(x.size(0), self.num_quadrants, self.out_dim)


class QuadrantClassifier(nn.Module):
    def __init__(self, feat_dim: int = 512, num_classes: int = 3, num_quadrants: int = 4):
        super().__init__()
        self.heads = nn.ModuleList([nn.Linear(feat_dim, num_classes) for _ in range(num_quadrants)])

    def forward(self, quadrant_features: torch.Tensor) -> torch.Tensor:
        logits = [head(quadrant_features[:, idx]) for idx, head in enumerate(self.heads)]
        return torch.stack(logits, dim=1)


class RegressionHead(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 512, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class ASPAngleResNet50(nn.Module):
    """Angle-closure student network: single ASP -> 4 quadrant 3-class logits."""

    def __init__(
        self,
        pretrained: bool = True,
        quadrant_feature_dim: int = 512,
        dropout: float = 0.2,
        num_classes: int = 3,
    ):
        super().__init__()
        self.encoder = ResNet50Encoder(pretrained=pretrained)
        self.quadrant_projector = QuadrantFeatureProjector(
            in_dim=self.encoder.feature_dim,
            out_dim=quadrant_feature_dim,
            num_quadrants=4,
            dropout=dropout,
        )
        self.classifier = QuadrantClassifier(
            feat_dim=quadrant_feature_dim,
            num_classes=num_classes,
            num_quadrants=4,
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        global_features = self.encoder(x)
        quadrant_features = self.quadrant_projector(global_features)
        logits = self.classifier(quadrant_features)
        return {
            "logits": logits,
            "global_features": global_features,
            "quadrant_features": quadrant_features,
        }


class UBMQuadrantTeacher(nn.Module):
    """Out-of-fold single-quadrant radial UBM teacher network."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        self.net = resnet50(weights=weights)
        self.net.fc = nn.Identity()
        self.head = nn.Linear(2048, 12)

    def forward(self, x: torch.Tensor, quadrant_idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.net(x)
        logits_4q = self.head(features).view(-1, 4, 3)
        logits = logits_4q[torch.arange(len(quadrant_idx), device=x.device), quadrant_idx]
        return logits, features


class ASPAcdResNet50(nn.Module):
    """Central ACD student network: single ASP -> standardized central ACD."""

    def __init__(self, pretrained: bool = True, head_hidden_dim: int = 512, dropout: float = 0.2):
        super().__init__()
        self.encoder = ResNet50Encoder(pretrained=pretrained)
        self.regressor = RegressionHead(
            in_dim=self.encoder.feature_dim,
            hidden_dim=head_hidden_dim,
            dropout=dropout,
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        features = self.encoder(x)
        pred = self.regressor(features)
        return {"pred": pred, "features": features}


class UBMAcdResNet50(nn.Module):
    """Axial UBM teacher network for central ACD distillation."""

    def __init__(self, pretrained: bool = True, head_hidden_dim: int = 512, dropout: float = 0.2):
        super().__init__()
        self.encoder = ResNet50Encoder(pretrained=pretrained)
        self.regressor = RegressionHead(
            in_dim=self.encoder.feature_dim,
            hidden_dim=head_hidden_dim,
            dropout=dropout,
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        features = self.encoder(x)
        pred = self.regressor(features)
        return {"pred": pred, "features": features}


class FeatureAlignMLP(nn.Module):
    """Projection MLP aligning student and teacher features during ACD distillation."""

    def __init__(self, in_dim: int = 2048, hidden_dim: int = 2048, out_dim: int = 2048, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def load_model_checkpoint(
    model: nn.Module,
    checkpoint_path: str | Path,
    device: torch.device | str = "cpu",
) -> dict:
    """Load model weights from either a raw state_dict or a checkpoint dict with a 'model' key."""
    payload = torch.load(str(checkpoint_path), map_location=device, weights_only=False)
    state = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
    cleaned = {}
    for key, value in state.items():
        if key.startswith("module."):
            key = key[len("module.") :]
        if key.startswith("backbone."):
            key = key[len("backbone.") :]
        cleaned[key] = value
    model.load_state_dict(cleaned, strict=True)
    return payload if isinstance(payload, dict) else {}
