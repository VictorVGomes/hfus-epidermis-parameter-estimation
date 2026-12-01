"""JEPA-inspired segmentation model — context encoder, EMA target encoder, predictor, decoder."""

from __future__ import annotations

import copy
import math

import timm
import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F

from src.models.architectures.factory import REG

# ─── Predictor building blocks ────────────────────────────────────────────────


class _MLP(nn.Module):
    """Two-layer MLP used inside predictor transformer blocks."""

    def __init__(
        self, dim: int, mlp_ratio: float = 4.0, dropout: float = 0.0
    ) -> None:
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class _PredictorBlock(nn.Module):
    """Single pre-norm transformer block for the JEPA predictor."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(
            dim, num_heads, dropout=dropout, batch_first=True
        )
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = _MLP(dim, mlp_ratio, dropout)

    def forward(self, x: Tensor) -> Tensor:
        normed = self.norm1(x)
        attn_out, _ = self.attn(normed, normed, normed)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


class _Predictor(nn.Module):
    """Narrow transformer: context patch embeddings → predicted target patch embeddings.

    Projects encoder embeddings into a lower-dimensional space (pred_dim), applies
    ``depth`` transformer blocks, then projects back out to embed_dim.  This matches
    the I-JEPA design: the predictor is intentionally narrower than the encoder.
    """

    def __init__(
        self,
        embed_dim: int,
        pred_dim: int,
        num_heads: int,
        depth: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.proj_in = nn.Linear(embed_dim, pred_dim)
        self.blocks = nn.ModuleList(
            [
                _PredictorBlock(pred_dim, num_heads, dropout=dropout)
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(pred_dim)
        self.proj_out = nn.Linear(pred_dim, embed_dim)

    def forward(self, x: Tensor) -> Tensor:
        x = self.proj_in(x)
        for blk in self.blocks:
            x = blk(x)
        return self.proj_out(self.norm(x))


# ─── Segmentation decoder ─────────────────────────────────────────────────────


class _UpBlock(nn.Module):
    """2× bilinear upsample followed by Conv-BN-ReLU (same pattern as DINOv3Segmentation)."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: Tensor) -> Tensor:
        x = F.interpolate(
            x, scale_factor=2, mode="bilinear", align_corners=False
        )
        return self.conv(x)


# ─── Main model ───────────────────────────────────────────────────────────────


@REG
class JEPASegmentation(nn.Module):
    """JEPA-inspired segmentation model.

    Architecture
    ─────────────
    • Context encoder  — pretrained ViT-S/16; last ``n_unfreeze`` blocks fine-tuned.
    • Target encoder   — EMA copy of context encoder (no gradient, always eval).
    • Predictor        — narrow transformer: context patches → predicted target patches.
    • Decoder          — 4× progressive 2× up-conv identical to DINOv3Segmentation.

    Training signal
    ───────────────
    • Primary loss:   segmentation (dice+CE) computed in LightningModel.
    • Auxiliary loss: JEPA L2 = λ · MSE(ℓ²-norm(predict(ctx)), stop_grad(ℓ²-norm(tgt)))
      Stored as ``self.auxiliary_loss`` after every training forward so that
      ``LightningModel._common_step`` can accumulate it into the total loss.
      Set to ``None`` during validation / inference.

    EMA update
    ──────────
    ``update_target_encoder()`` must be called after every optimiser step.
    The ``JEPAEMAUpdate`` callback does this automatically.

    Args:
        in_channels:      Input image channels (adapter added when ≠ 3).
        n_classes:        Number of segmentation classes.
        backbone:         timm model identifier (must be a ViT with patch_size=16).
        pretrained:       Whether to load pretrained backbone weights.
        n_unfreeze:       Number of final ViT blocks to fine-tune (0 = frozen).
        pred_dim:         Hidden dimension inside the predictor transformer.
        pred_depth:       Number of predictor transformer blocks.
        pred_heads:       Attention heads in the predictor.
        decoder_hidden:   Channel width at the first decoder stage.
        jepa_loss_weight: Scale factor λ for the JEPA auxiliary loss (0 disables it).
        ema_momentum:     EMA momentum τ  (θ_tgt ← τ·θ_tgt + (1−τ)·θ_ctx).
        backbone_lr_scale: LR multiplier for unfrozen backbone blocks (LLRD).
    """

    def __init__(
        self,
        in_channels: int = 3,
        n_classes: int = 3,
        backbone: str = "vit_small_patch16_224",
        pretrained: bool = True,
        n_unfreeze: int = 4,
        pred_dim: int = 192,
        pred_depth: int = 4,
        pred_heads: int = 6,
        decoder_hidden: int = 256,
        jepa_loss_weight: float = 0.1,
        ema_momentum: float = 0.996,
        backbone_lr_scale: float = 0.1,
    ) -> None:
        super().__init__()
        self.n_classes = n_classes
        self.jepa_loss_weight = jepa_loss_weight
        self.ema_momentum = ema_momentum
        self.backbone_lr_scale = backbone_lr_scale
        self.n_unfreeze = n_unfreeze

        # Grayscale → RGB adapter (backbone always receives 3 channels)
        self.adapter: nn.Module = (
            nn.Conv2d(in_channels, 3, 1, bias=False)
            if in_channels != 3
            else nn.Identity()
        )

        # ── Context encoder ────────────────────────────────────────────────────
        self.context_encoder = timm.create_model(
            backbone,
            pretrained=pretrained,
            in_chans=3,  # always 3 after the adapter
            num_classes=0,  # remove classification head
            global_pool="",  # keep full patch-token sequence
        )
        self.embed_dim: int = self.context_encoder.embed_dim  # type: ignore[assignment]

        # Freeze all; selectively unfreeze last n_unfreeze blocks + final norm
        for param in self.context_encoder.parameters():
            param.requires_grad = False
        self._unfreeze_last_blocks(self.context_encoder, n_unfreeze)

        # ── Target encoder (EMA, no grad) ──────────────────────────────────────
        self.target_encoder = copy.deepcopy(self.context_encoder)
        for param in self.target_encoder.parameters():
            param.requires_grad = False

        # ── Predictor ──────────────────────────────────────────────────────────
        self.predictor = _Predictor(
            embed_dim=self.embed_dim,
            pred_dim=pred_dim,
            num_heads=pred_heads,
            depth=pred_depth,
        )

        # ── Segmentation decoder ───────────────────────────────────────────────
        # 4× progressive 2× up-conv: (D, H/16, W/16) → (n_classes, H, W)
        self.decoder = nn.Sequential(
            _UpBlock(self.embed_dim, decoder_hidden),
            _UpBlock(decoder_hidden, decoder_hidden // 2),
            _UpBlock(decoder_hidden // 2, decoder_hidden // 4),
            _UpBlock(decoder_hidden // 4, decoder_hidden // 4),
            nn.Conv2d(decoder_hidden // 4, n_classes, 1),
        )

        # Auxiliary JEPA loss — set during training forward, None elsewhere
        self.auxiliary_loss: Tensor | None = None

    # ── Internal helpers ──────────────────────────────────────────────────────

    @staticmethod
    def _unfreeze_last_blocks(encoder: nn.Module, n: int) -> None:
        """Unfreeze the last ``n`` ViT blocks and the final LayerNorm."""
        if n <= 0:
            return
        for block in list(encoder.blocks)[-n:]:  # type: ignore[arg-type]
            for param in block.parameters():
                param.requires_grad = True
        if hasattr(encoder, "norm"):
            for param in encoder.norm.parameters():  # type: ignore[union-attr]
                param.requires_grad = True

    def _extract_patch_tokens(
        self, encoder: nn.Module, x: Tensor
    ) -> tuple[Tensor, int, int]:
        """Run encoder and return ``(patch_tokens, grid_h, grid_w)``.

        Strips prefix tokens (CLS, distillation, registers …) via
        ``encoder.num_prefix_tokens``, which is the standard timm attribute,
        so this stays correct across timm model variants.
        """
        feats = encoder.forward_features(x)  # type: ignore[operator]  # (B, prefix+N, D)
        n_prefix = getattr(encoder, "num_prefix_tokens", 1)
        patch_tokens = feats[:, n_prefix:]  # (B, N, D)

        N = patch_tokens.shape[1]
        gh = gw = int(math.isqrt(N))
        assert gh * gw == N, (
            f"Expected a square patch grid but got {N} tokens (√{N} is not integer). "
            f"Input H and W must each be a multiple of the patch size (16)."
        )
        return patch_tokens, gh, gw

    # ── EMA update ────────────────────────────────────────────────────────────

    @torch.no_grad()
    def update_target_encoder(self) -> None:
        """EMA update: θ_target ← τ · θ_target + (1 − τ) · θ_context."""
        τ = self.ema_momentum
        for p_ctx, p_tgt in zip(
            self.context_encoder.parameters(),
            self.target_encoder.parameters(),
            strict=False,
        ):
            p_tgt.data.mul_(τ).add_((1.0 - τ) * p_ctx.data)

    # ── Public API ────────────────────────────────────────────────────────────

    def init_weights(
        self, init_type: str = "kaiming_normal", nonlinearity: str = "relu"
    ) -> None:
        """Initialise decoder and predictor weights; backbone is pretrained."""
        scratch: list[nn.Module] = list(self.decoder.modules()) + list(
            self.predictor.modules()
        )
        if not isinstance(self.adapter, nn.Identity):
            scratch += list(self.adapter.modules())

        for m in scratch:
            if isinstance(m, nn.Conv2d):
                if init_type == "kaiming_normal":
                    nn.init.kaiming_normal_(
                        m.weight, mode="fan_out", nonlinearity=nonlinearity
                    )
                elif init_type == "xavier_uniform":
                    nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm, nn.LayerNorm)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def get_parameter_groups(self, base_lr: float) -> list[dict]:
        """Return parameter groups with layer-wise LR decay (LLRD).

        Groups:
            1. Decoder + predictor (+ adapter if not Identity) → ``base_lr``
            2. Unfrozen context-encoder blocks → ``base_lr × backbone_lr_scale``

        The target encoder contributes no trainable parameters.

        Args:
            base_lr: Learning rate for decoder and predictor.

        Returns:
            List of ``{"params": ..., "lr": ...}`` dicts.
        """
        scratch_params: list[nn.Parameter] = list(
            self.decoder.parameters()
        ) + list(self.predictor.parameters())
        if not isinstance(self.adapter, nn.Identity):
            scratch_params += list(self.adapter.parameters())

        groups: list[dict] = [{"params": scratch_params, "lr": base_lr}]

        backbone_trainable = [
            p for p in self.context_encoder.parameters() if p.requires_grad
        ]
        if backbone_trainable:
            groups.append(
                {
                    "params": backbone_trainable,
                    "lr": base_lr * self.backbone_lr_scale,
                }
            )

        return groups

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass.

        Args:
            x: Input images ``(B, C, H, W)``.
               H and W must be multiples of 16 (ViT-S/16 patch size).

        Returns:
            Segmentation logits ``(B, n_classes, H, W)``.

        Side-effect (training only):
            Sets ``self.auxiliary_loss`` to the scaled JEPA representation loss so
            ``LightningModel._common_step`` can add it to the segmentation loss.
            Set to ``None`` during validation or when ``jepa_loss_weight == 0``.
        """
        B, C, H, W = x.shape
        assert H % 16 == 0 and W % 16 == 0, (
            f"Input H and W must be divisible by 16 (got {H}×{W})."
        )

        x_in = self.adapter(x)  # (B, 3, H, W)

        # ── Context encoder ────────────────────────────────────────────────────
        ctx_tokens, gh, gw = self._extract_patch_tokens(
            self.context_encoder, x_in
        )

        # ── JEPA auxiliary loss (training forward only) ────────────────────────
        if self.training and self.jepa_loss_weight > 0.0:
            with torch.no_grad():
                tgt_tokens, _, _ = self._extract_patch_tokens(
                    self.target_encoder, x_in
                )
                tgt_norm = F.normalize(tgt_tokens, dim=-1)

            pred_tokens = self.predictor(ctx_tokens)  # gradients flow here
            pred_norm = F.normalize(pred_tokens, dim=-1)

            self.auxiliary_loss = self.jepa_loss_weight * F.mse_loss(
                pred_norm, tgt_norm
            )
        else:
            self.auxiliary_loss = None

        # ── Segmentation decoder ───────────────────────────────────────────────
        feat_map = ctx_tokens.permute(0, 2, 1).reshape(
            B, self.embed_dim, gh, gw
        )
        logits = self.decoder(feat_map)  # (B, n_classes, H, W)

        if logits.shape[-2:] != (H, W):
            logits = F.interpolate(
                logits, size=(H, W), mode="bilinear", align_corners=False
            )

        return logits
