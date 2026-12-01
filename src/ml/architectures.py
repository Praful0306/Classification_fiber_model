"""PyTorch end-to-end model architectures wrapping timm backbones and classifier heads."""

from __future__ import annotations

import timm
import torch
from torch import nn

from src.ml.common import CLASSES


class FiberClassifierNet(nn.Module):
    """End-to-end timm backbone + classification head for 4-class textile fibers."""

    def __init__(
        self,
        backbone_name: str,
        num_classes: int = len(CLASSES),
        head_type: str = "mlp",
        hidden_dim: int = 256,
        dropout: float = 0.30,
        pretrained: bool = False,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.num_classes = num_classes
        self.head_type = head_type
        self.hidden_dim = hidden_dim
        self.dropout = dropout

        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            num_classes=0,
        )
        with torch.no_grad():
            was_training = self.backbone.training
            self.backbone.eval()
            in_features = int(self.backbone(torch.zeros(1, 3, 224, 224)).shape[-1])
            self.backbone.train(was_training)

        if head_type == "mlp":
            self.head = nn.Sequential(
                nn.LayerNorm(in_features),
                nn.Dropout(dropout),
                nn.Linear(in_features, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, num_classes),
            )
        elif head_type == "linear":
            self.head = nn.Sequential(
                nn.LayerNorm(in_features),
                nn.Dropout(dropout),
                nn.Linear(in_features, num_classes),
            )
        else:
            raise ValueError(f"Unsupported head_type: {head_type}")

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.forward_features(x)
        return self.head(features)

    def get_config(self) -> dict:
        return {
            "backbone_name": self.backbone_name,
            "num_classes": self.num_classes,
            "head_type": self.head_type,
            "hidden_dim": self.hidden_dim,
            "dropout": self.dropout,
        }
