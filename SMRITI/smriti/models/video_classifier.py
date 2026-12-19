"""Dual-head (binary normal/abnormal + multi-class) video anomaly classifier."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn


class DualHeadVideoClassifier(nn.Module):
    """Shared video backbone with (a) binary abnormal head and (b) multi-class event head.

    Input tensor shape: (B, T, C, H, W) normalized in [0, 1] or ImageNet stats.
    """

    def __init__(
        self,
        backbone_name: str = "videomae",
        pretrained_id: str = "MCG-NJU/videomae-base-finetuned-kinetics",
        num_classes: int = 8,
        dropout: float = 0.3,
        gradient_checkpointing: bool = False,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name.lower()
        self.pretrained_id = pretrained_id
        self.num_classes = num_classes

        if self.backbone_name == "videomae":
            from transformers import VideoMAEConfig, VideoMAEModel

            if pretrained:
                self.backbone = VideoMAEModel.from_pretrained(pretrained_id)
            else:
                self.backbone = VideoMAEModel(VideoMAEConfig())
            if gradient_checkpointing and hasattr(self.backbone, "gradient_checkpointing_enable"):
                self.backbone.gradient_checkpointing_enable()
            feat_dim = int(self.backbone.config.hidden_size)
        elif self.backbone_name in ("r3d_18", "mc3_18"):
            from torchvision.models.video import MC3_18_Weights, R3D_18_Weights, mc3_18, r3d_18

            if self.backbone_name == "r3d_18":
                weights = R3D_18_Weights.KINETICS400_V1 if pretrained else None
                net = r3d_18(weights=weights)
            else:
                weights = MC3_18_Weights.KINETICS400_V1 if pretrained else None
                net = mc3_18(weights=weights)
            feat_dim = int(net.fc.in_features)
            net.fc = nn.Identity()
            self.backbone = net
        else:
            raise ValueError(f"Unsupported backbone: {backbone_name!r}")

        self.feat_dim = feat_dim
        self.head_norm = nn.LayerNorm(feat_dim)
        self.drop = nn.Dropout(dropout)
        self.binary_head = nn.Linear(feat_dim, 1)
        self.multiclass_head = nn.Sequential(
            nn.Linear(feat_dim, feat_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feat_dim // 2, num_classes),
        )

    def extract_features(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """pixel_values: (B, T, C, H, W)."""
        if self.backbone_name == "videomae":
            out = self.backbone(pixel_values=pixel_values)
            # Mean-pool patch tokens -> (B, hidden_size)
            feats = out.last_hidden_state.mean(dim=1)
        else:
            # torchvision video models expect (B, C, T, H, W)
            x = pixel_values.permute(0, 2, 1, 3, 4).contiguous()
            feats = self.backbone(x)
        return self.head_norm(feats)

    def forward(self, pixel_values: torch.Tensor) -> dict[str, torch.Tensor]:
        feats = self.drop(self.extract_features(pixel_values))
        binary_logit = self.binary_head(feats).squeeze(-1)
        class_logits = self.multiclass_head(feats)
        return {
            "binary_logit": binary_logit,
            "class_logits": class_logits,
        }

    def parameter_groups(self, lr_backbone: float, lr_head: float) -> list[dict[str, Any]]:
        backbone_params = [p for p in self.backbone.parameters() if p.requires_grad]
        head_params = [
            p
            for mod in (self.head_norm, self.binary_head, self.multiclass_head)
            for p in mod.parameters()
            if p.requires_grad
        ]
        return [
            {"params": backbone_params, "lr": lr_backbone},
            {"params": head_params, "lr": lr_head},
        ]

    @classmethod
    def from_checkpoint(
        cls, checkpoint_path: str | Path, map_location: str | torch.device = "cpu"
    ) -> tuple["DualHeadVideoClassifier", dict[str, Any]]:
        ckpt = torch.load(checkpoint_path, map_location=map_location, weights_only=False)
        model_cfg = ckpt["model_config"]
        model = cls(
            backbone_name=model_cfg["backbone"],
            pretrained_id=model_cfg.get("pretrained_id", "MCG-NJU/videomae-base-finetuned-kinetics"),
            num_classes=int(model_cfg["num_classes"]),
            dropout=float(model_cfg.get("dropout", 0.3)),
            gradient_checkpointing=False,
            pretrained=False,
        )
        model.load_state_dict(ckpt["model_state_dict"])
        return model, ckpt
