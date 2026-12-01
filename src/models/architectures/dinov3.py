"""DINOv3 segmentation model — multi-scale features + partial fine-tuning."""

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.architectures.factory import REG


class _UpBlock(nn.Module):
    """2x bilinear upsample followed by Conv-BN-ReLU."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(
            x, scale_factor=2, mode="bilinear", align_corners=False
        )
        return self.conv(x)


@REG
class DINOv3Segmentation(nn.Module):
    """ViT-S/16 DINOv3 backbone with multi-scale feature aggregation.

    Architecture:
    - Three intermediate ViT stages contribute spatial tokens (H/16 x W/16 x 384).
    - Per-stage 1x1 projectors reduce each to ``proj_dim`` channels (3 x proj_dim fused).
    - Concatenated map → progressive 4-stage 2x upsampling decoder → H x W.
    - Last ``n_unfreeze`` transformer blocks are fine-tuned; the rest stay frozen.
    - ``get_parameter_groups`` enables layer-wise LR decay (LLRD).

    Args:
        in_channels: Number of input image channels.
        n_classes: Number of segmentation output classes.
        n_unfreeze: Number of final ViT blocks to fine-tune (0 = fully frozen).
        proj_dim: Per-stage projection channel width.
        backbone_lr_scale: LR multiplier for fine-tuned backbone blocks
            (used by ``get_parameter_groups``).
    """

    _EMBED_DIM: int = 384  # ViT-S embed dimension

    def __init__(
        self,
        in_channels: int = 3,
        n_classes: int = 3,
        n_unfreeze: int = 3,
        proj_dim: int = 96,
        backbone_lr_scale: float = 0.1,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.n_classes = n_classes
        self.n_unfreeze = n_unfreeze
        self.backbone_lr_scale = backbone_lr_scale

        # Grayscale → RGB adapter
        self.adapter = (
            nn.Conv2d(in_channels, 3, 1) if in_channels != 3 else nn.Identity()
        )

        # Pretrained backbone — features_only returns 4 intermediate tensors
        self.backbone = timm.create_model(
            "vit_small_patch16_dinov3.lvd1689m",
            pretrained=True,
            features_only=True,
        )

        # Freeze all backbone params; selectively unfreeze last n_unfreeze blocks
        for param in self.backbone.parameters():
            param.requires_grad = False
        self._unfreeze_last_blocks(n_unfreeze)

        # Per-stage 1×1 projectors (3 stages × 384 → proj_dim)
        n_stages = 3
        self.projectors = nn.ModuleList(
            [nn.Conv2d(self._EMBED_DIM, proj_dim, 1) for _ in range(n_stages)]
        )

        # Progressive 2× decoder: H/16 → H/8 → H/4 → H/2 → H
        fused = proj_dim * n_stages
        self.decoder = nn.Sequential(
            _UpBlock(fused, 256),
            _UpBlock(256, 128),
            _UpBlock(128, 64),
            _UpBlock(64, 32),
            nn.Conv2d(32, n_classes, 1),
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _unfreeze_last_blocks(self, n: int) -> None:
        if n <= 0:
            return
        # features_only=True wraps the ViT in FeatureGetterNet; blocks live in .model
        inner = getattr(self.backbone, "model", self.backbone)
        blocks = list(inner.blocks)  # type: ignore[arg-type]
        for block in blocks[-n:]:
            for param in block.parameters():
                param.requires_grad = True

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_parameter_groups(
        self,
        base_lr: float,
        backbone_lr_scale: float | None = None,
    ) -> list[dict]:
        """Return parameter groups for layer-wise LR decay (LLRD).

        Decoder and projectors use ``base_lr``; fine-tuned backbone blocks
        use ``base_lr * backbone_lr_scale``.

        Args:
            base_lr: Learning rate for decoder + projector parameters.
            backbone_lr_scale: LR multiplier for unfrozen backbone blocks.
                Falls back to ``self.backbone_lr_scale`` when *None*.

        Returns:
            List of ``{"params": ..., "lr": ...}`` dicts.
        """
        scale = (
            backbone_lr_scale
            if backbone_lr_scale is not None
            else self.backbone_lr_scale
        )

        decoder_params = list(self.decoder.parameters()) + list(
            self.projectors.parameters()
        )
        if not isinstance(self.adapter, nn.Identity):
            decoder_params += list(self.adapter.parameters())

        groups: list[dict] = [{"params": decoder_params, "lr": base_lr}]

        backbone_params = [
            p for p in self.backbone.parameters() if p.requires_grad
        ]
        if backbone_params:
            groups.append({"params": backbone_params, "lr": base_lr * scale})

        return groups

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        assert H % 16 == 0 and W % 16 == 0, (
            f"Input dimensions must be divisible by 16 (got {H}×{W})"
        )

        x = self.adapter(x)

        # Backbone: gradients flow through unfrozen blocks automatically;
        # frozen params (requires_grad=False) are skipped by the optimizer.
        features = self.backbone(x)  # list of 4 tensors [B, 384, H/16, W/16]

        projected = [
            proj(feat)
            for proj, feat in zip(self.projectors, features, strict=False)
        ]
        fused = torch.cat(projected, dim=1)  # [B, proj_dim*4, H/16, W/16]

        out = self.decoder(fused)
        out = F.interpolate(
            out, size=(H, W), mode="bilinear", align_corners=False
        )
        return out
