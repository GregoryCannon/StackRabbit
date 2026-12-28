"""Candidate neural architectures for NNB Level 18 dig evaluation."""

from __future__ import annotations

import math
import os
import struct
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from data import LoadedTinyDasNet


class FactoredNnbHead(nn.Module):
    """Factored NNB output head: V(b', prev) = V_base(b') + zero_mean(Delta_prev(b'))."""

    def __init__(self, in_dim: int, num_pieces: int = 7) -> None:
        super().__init__()
        self.v_base = nn.Linear(in_dim, 1)
        self.v_delta = nn.Linear(in_dim, num_pieces)
        nn.init.normal_(self.v_delta.weight, std=0.01)
        nn.init.zeros_(self.v_delta.bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        base = self.v_base(h)  # (B, 1)
        delta = self.v_delta(h)  # (B, 7)
        delta = delta - delta.mean(dim=-1, keepdim=True)
        return base + delta


class HlGaussNnbHead(nn.Module):
    """Distributional HL-Gauss value head (51 bins in [0, 8.5] Teq) with factored base + delta logits."""

    def __init__(
        self,
        in_dim: int,
        num_pieces: int = 7,
        num_bins: int = 51,
        v_min: float = 0.0,
        v_max: float = 8.5,
    ) -> None:
        super().__init__()
        self.num_pieces = num_pieces
        self.num_bins = num_bins
        self.v_min = v_min
        self.v_max = v_max
        bin_w = (v_max - v_min) / float(num_bins)
        self.sigma = 0.75 * bin_w
        edges = torch.linspace(v_min, v_max, num_bins + 1)
        centers = 0.5 * (edges[:-1] + edges[1:])
        self.register_buffer("edges", edges)
        self.register_buffer("centers", centers)
        self.base_logits = nn.Linear(in_dim, num_bins)
        self.delta_logits = nn.Linear(in_dim, num_pieces * num_bins)
        nn.init.normal_(self.delta_logits.weight, std=0.01)
        nn.init.zeros_(self.delta_logits.bias)

    def forward_logits(self, h: torch.Tensor) -> torch.Tensor:
        base = self.base_logits(h).unsqueeze(1)  # (B, 1, K)
        delta = self.delta_logits(h).view(-1, self.num_pieces, self.num_bins)  # (B, 7, K)
        delta = delta - delta.mean(dim=1, keepdim=True)
        return base + delta  # (B, 7, K)

    def expected_from_logits(self, logits: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits, dim=-1)
        return (probs * self.centers).sum(dim=-1)  # (B, 7)

    def target_probs(self, targets: torch.Tensor) -> torch.Tensor:
        # targets: (B,) continuous values -> HL-Gauss bin probabilities (B, K) via erf CDF
        t = targets.clamp(self.v_min, self.v_max).unsqueeze(-1)  # (B, 1)
        cdf = 0.5 * (1.0 + torch.erf((self.edges.unsqueeze(0) - t) / (self.sigma * 1.41421356)))
        probs = (cdf[:, 1:] - cdf[:, :-1]).clamp(min=1e-8)
        return probs / probs.sum(dim=-1, keepdim=True)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.expected_from_logits(self.forward_logits(h))


class TinyDasNetModel(nn.Module):
    """Exact PyTorch replica of C++ TinyDasNet (fv3 335 -> h1 -> h2 -> 7, ReLU)."""

    input_kind = "fv3"

    def __init__(self, in_dim: int = 335, h1: int = 192, h2: int = 64, out_dim: int = 7) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, h1)
        self.fc2 = nn.Linear(h1, h2)
        self.fc3 = nn.Linear(h2, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.fc1(x))
        h = F.relu(self.fc2(h))
        return self.fc3(h)

    @classmethod
    def from_cpp(cls, loaded: LoadedTinyDasNet) -> "TinyDasNetModel":
        model = cls(loaded.in_dim, loaded.h1, loaded.h2, loaded.out_dim)
        with torch.no_grad():
            model.fc1.weight.copy_(torch.from_numpy(loaded.w1.T))
            model.fc1.bias.copy_(torch.from_numpy(loaded.b1))
            model.fc2.weight.copy_(torch.from_numpy(loaded.w2.T))
            model.fc2.bias.copy_(torch.from_numpy(loaded.b2))
            model.fc3.weight.copy_(torch.from_numpy(loaded.w3))
            model.fc3.bias.copy_(torch.from_numpy(loaded.b3))
        return model


class ResMlpBlock(nn.Module):
    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.fc1(self.norm(x)))
        return x + self.fc2(h)


class NnuePlusPlus(nn.Module):
    """NNUE++: fv3 (335) + hole/surface-anchored 8x10x4 window (320) -> 4-block ResMLP."""

    input_kind = "fv3_win"

    def __init__(self, d_model: int = 192, hidden_dim: int = 384, num_blocks: int = 4) -> None:
        super().__init__()
        self.in_proj = nn.Linear(335 + 4 * 8 * 10, d_model)
        self.blocks = nn.ModuleList([ResMlpBlock(d_model, hidden_dim) for _ in range(num_blocks)])
        self.out_norm = nn.LayerNorm(d_model)
        self.head = FactoredNnbHead(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        for blk in self.blocks:
            h = blk(h)
        return self.head(F.silu(self.out_norm(h)))


class RowColSE(nn.Module):
    """Row-wise and column-wise Squeeze-and-Excitation for 20x10 Tetris feature maps."""

    def __init__(self, channels: int, reduction: int = 2) -> None:
        super().__init__()
        mid = max(12, channels // reduction)
        self.row_mlp = nn.Sequential(
            nn.Conv2d(channels, mid, kernel_size=1),
            nn.SiLU(),
            nn.Conv2d(mid, channels, kernel_size=1),
        )
        self.col_mlp = nn.Sequential(
            nn.Conv2d(channels, mid, kernel_size=1),
            nn.SiLU(),
            nn.Conv2d(mid, channels, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        row_ctx = self.row_mlp(x.mean(dim=3, keepdim=True))
        col_ctx = self.col_mlp(x.mean(dim=2, keepdim=True))
        return x * torch.sigmoid(row_ctx + col_ctx)


class TetrisResBlock(nn.Module):
    """Anisotropic 2D ResBlock (3x3 + 1x5 row + 5x1 col) with Row/Col SE."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        c_sq = channels // 2
        c_row = channels // 4
        c_col = channels - c_sq - c_row
        self.conv_sq = nn.Conv2d(channels, c_sq, kernel_size=3, padding=1, bias=False)
        self.conv_row = nn.Conv2d(channels, c_row, kernel_size=(1, 5), padding=(0, 2), bias=False)
        self.conv_col = nn.Conv2d(channels, c_col, kernel_size=(5, 1), padding=(2, 0), bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.se = RowColSE(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.cat([self.conv_sq(x), self.conv_row(x), self.conv_col(x)], dim=1)
        h = F.silu(self.bn1(h))
        h = self.se(self.bn2(self.conv2(h)))
        return F.silu(x + h)


class TetrisResNet(nn.Module):
    """Tetris-native 2D ResNet on 12x20x10 planes with anisotropic convs & Row/Col SE."""

    input_kind = "planes"

    def __init__(self, in_channels: int = 12, channels: int = 32, num_blocks: int = 4) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList([TetrisResBlock(channels) for _ in range(num_blocks)])
        self.head_conv = nn.Sequential(
            nn.Conv2d(channels, 16, kernel_size=1, bias=False),
            nn.BatchNorm2d(16),
            nn.SiLU(),
        )
        self.fc = nn.Linear(16 * 20 * 10, 128)
        self.head = FactoredNnbHead(128)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        for blk in self.blocks:
            h = blk(h)
        h = self.head_conv(h).flatten(1)
        h = F.silu(self.fc(h))
        return self.head(h)


class AxialColMix(nn.Module):
    """Mixes across the 20 rows in-place in NCHW layout via (out_h, in_h) @ (B, C, H, W)."""

    def __init__(self, height: int = 20, hidden: int = 40) -> None:
        super().__init__()
        self.fc1 = nn.Linear(height, hidden)
        self.fc2 = nn.Linear(hidden, height)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.matmul(self.fc1.weight, x) + self.fc1.bias.view(1, 1, -1, 1)
        h = F.silu(h)
        return torch.matmul(self.fc2.weight, h) + self.fc2.bias.view(1, 1, -1, 1)


class ConvAxialBlock(nn.Module):
    """NCHW-native Conv-Axial block: parallel (3x3 DW+PW, 10-col row mix, 20-row col mix) + 1x1 MLP."""

    def __init__(self, channels: int = 32, channel_mlp_dim: int = 96) -> None:
        super().__init__()
        self.bn1 = nn.BatchNorm2d(channels)
        self.dw_conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels)
        self.pw_conv = nn.Conv2d(channels, channels, kernel_size=1)
        self.row_fc1 = nn.Linear(10, 20)
        self.row_fc2 = nn.Linear(20, 10)
        self.col_mix = AxialColMix(20, 40)
        self.bn2 = nn.BatchNorm2d(channels)
        self.ch_fc1 = nn.Conv2d(channels, channel_mlp_dim, kernel_size=1)
        self.ch_fc2 = nn.Conv2d(channel_mlp_dim, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = self.bn1(x)
        x = (
            x
            + self.pw_conv(F.silu(self.dw_conv(n)))
            + self.row_fc2(F.silu(self.row_fc1(n)))
            + self.col_mix(n)
        )
        x = x + self.ch_fc2(F.silu(self.ch_fc1(self.bn2(x))))
        return x


class ConvAxialMixer(nn.Module):
    """Conv-Axial Mixer tailored to 20x10 Tetris boards (full-board receptive field in block 1)."""

    input_kind = "planes"

    def __init__(
        self,
        in_channels: int = 12,
        channels: int = 32,
        channel_mlp_dim: int = 96,
        num_blocks: int = 4,
    ) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList(
            [ConvAxialBlock(channels, channel_mlp_dim) for _ in range(num_blocks)]
        )
        self.head_conv = nn.Sequential(
            nn.Conv2d(channels, 16, kernel_size=1, bias=False),
            nn.BatchNorm2d(16),
            nn.SiLU(),
        )
        self.fc = nn.Linear(16 * 20 * 10, 128)
        self.head = FactoredNnbHead(128)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        for blk in self.blocks:
            h = blk(h)
        h = self.head_conv(h).flatten(1)
        h = F.silu(self.fc(h))
        return self.head(h)


class ConvRowTransformer(nn.Module):
    """2-layer 2D Conv stem -> 20 row tokens (+ optional global fv3 token) -> Transformer across rows."""

    def __init__(
        self,
        in_channels: int = 12,
        stem_channels: int = 32,
        d_model: int = 128,
        nhead: int = 4,
        ffn_dim: int = 256,
        num_layers: int = 4,
        use_hlgauss: bool = False,
        global_dim: int = 0,
        hl_num_bins: int = 51,
        hl_v_min: float = 0.0,
        hl_v_max: float = 8.5,
        num_heads: int = 7,
        use_col_tokens: bool = False,
        mid_channels: int | None = None,
        row_down_dim: int = 32,
        fc_dim: int = 128,
    ) -> None:
        super().__init__()
        if mid_channels is not None and int(mid_channels) < 1:
            raise ValueError(f"mid_channels must be >= 1, got {mid_channels}")
        if int(row_down_dim) < 1:
            raise ValueError(f"row_down_dim must be >= 1, got {row_down_dim}")
        if int(fc_dim) < 1:
            raise ValueError(f"fc_dim must be >= 1, got {fc_dim}")
        self.in_channels = in_channels
        self.stem_channels = stem_channels
        self.mid_channels = int(mid_channels) if mid_channels is not None else max(24, stem_channels * 3 // 4)
        self.d_model = d_model
        self.nhead = nhead
        self.ffn_dim = ffn_dim
        self.num_layers = num_layers
        self.row_down_dim = int(row_down_dim)
        self.fc_dim = int(fc_dim)
        self.use_hlgauss = use_hlgauss
        self.global_dim = global_dim
        self.hl_num_bins = hl_num_bins
        self.hl_v_min = hl_v_min
        self.hl_v_max = hl_v_max
        self.num_heads = num_heads
        self.use_col_tokens = use_col_tokens
        self.fp16_trunk_mode = False
        if in_channels == 3 and global_dim == 5:
            self.input_kind = "planes3_line"
        elif in_channels == 3 and global_dim == 0:
            self.input_kind = "planes3"
        elif in_channels == 16 and global_dim > 0:
            self.input_kind = "planes16_glob"
        elif in_channels == 16:
            self.input_kind = "planes16"
        else:
            self.input_kind = "planes"
        mid_c = self.mid_channels
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, mid_c, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_c),
            nn.SiLU(),
            nn.Conv2d(mid_c, stem_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(stem_channels),
            nn.SiLU(),
        )
        self.row_proj = nn.Linear(stem_channels * 10, d_model)
        if use_col_tokens:
            self.col_proj = nn.Linear(stem_channels * 20, d_model)
        n_tokens = 20 + (10 if use_col_tokens else 0) + (1 if global_dim > 0 else 0)
        self.row_pos = nn.Parameter(torch.randn(1, n_tokens, d_model) * 0.02)
        if global_dim > 0:
            self.glob_proj = nn.Sequential(nn.Linear(global_dim, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=ffn_dim,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(d_model)
        self.row_down = nn.Linear(d_model, self.row_down_dim)
        self.fc = nn.Linear(n_tokens * self.row_down_dim, self.fc_dim)
        self.head = (
            HlGaussNnbHead(
                self.fc_dim,
                num_pieces=num_heads,
                num_bins=hl_num_bins,
                v_min=hl_v_min,
                v_max=hl_v_max,
            )
            if use_hlgauss
            else FactoredNnbHead(self.fc_dim, num_pieces=num_heads)
        )

    def train(self, mode: bool = True) -> "ConvRowTransformer":
        if mode and getattr(self, "fp16_trunk_mode", False):
            raise RuntimeError("Cannot switch a fp16_trunk_mode ConvRowTransformer back to training mode")
        return super().train(mode)

    def enable_fp16_trunk_inference(self) -> "ConvRowTransformer":
        """Folds stem Conv2d+BatchNorm2d in fp32 and converts trunk to fp16 while keeping head in fp32."""
        if self.fp16_trunk_mode:
            return self
        first_param = next(self.parameters())
        if first_param.device.type not in ("mps", "cuda"):
            raise ValueError(
                f"enable_fp16_trunk_inference requires mps or cuda device, got {first_param.device}"
            )
        fp16_max = float(torch.finfo(torch.float16).max)

        def _check_fp16_safe(name: str, t: torch.Tensor) -> None:
            if not t.is_floating_point() or t.numel() == 0:
                return
            if not bool(torch.isfinite(t).all().item()):
                raise ValueError(f"Non-finite value in {name!r} before fp16 trunk conversion")
            max_abs = float(t.detach().float().abs().max().item())
            if max_abs > fp16_max:
                raise ValueError(
                    f"Tensor {name!r} max_abs={max_abs:.4g} exceeds fp16 max ({fp16_max:.4g})"
                )

        def _fuse_conv_bn_fp32(conv: nn.Conv2d, bn: nn.BatchNorm2d, label: str) -> tuple[torch.Tensor, torch.Tensor]:
            w = conv.weight.detach().float()
            b = conv.bias.detach().float() if conv.bias is not None else torch.zeros(w.shape[0], device=w.device, dtype=torch.float32)
            rm = bn.running_mean.detach().float()
            rv = bn.running_var.detach().float()
            gamma = bn.weight.detach().float() if bn.weight is not None else torch.ones_like(rm)
            beta = bn.bias.detach().float() if bn.bias is not None else torch.zeros_like(rm)
            if not (
                bool(torch.isfinite(rm).all().item())
                and bool(torch.isfinite(rv).all().item())
                and bool((rv >= 0.0).all().item())
            ):
                raise ValueError(f"Invalid BatchNorm stats in {label!r} before fp16 folding")
            scale = gamma * torch.rsqrt(rv + float(bn.eps))
            w_f = w * scale.view(-1, 1, 1, 1)
            b_f = (b - rm) * scale + beta
            _check_fp16_safe(f"{label}.weight_fused", w_f)
            _check_fp16_safe(f"{label}.bias_fused", b_f)
            return w_f, b_f

        # Validate all trunk tensors and pre-compute fused stem weights in fp32 BEFORE mutating self
        fused_stem_pairs: list[tuple[nn.Conv2d, torch.Tensor, torch.Tensor]] = []
        stem_is_standard = (
            isinstance(self.stem, nn.Sequential)
            and len(self.stem) == 6
            and isinstance(self.stem[0], nn.Conv2d)
            and isinstance(self.stem[1], nn.BatchNorm2d)
            and self.stem[1].track_running_stats
            and isinstance(self.stem[2], nn.SiLU)
            and isinstance(self.stem[3], nn.Conv2d)
            and isinstance(self.stem[4], nn.BatchNorm2d)
            and self.stem[4].track_running_stats
            and isinstance(self.stem[5], nn.SiLU)
        )
        if stem_is_standard:
            w1, b1 = _fuse_conv_bn_fp32(self.stem[0], self.stem[1], "stem.0+1")
            w2, b2 = _fuse_conv_bn_fp32(self.stem[3], self.stem[4], "stem.3+4")
            fused_stem_pairs = [(self.stem[0], w1, b1), (self.stem[3], w2, b2)]

        for name, child in self.named_children():
            if name == "head" or (stem_is_standard and name == "stem"):
                continue
            for tn, t in list(child.named_parameters()) + list(child.named_buffers()):
                _check_fp16_safe(f"{name}.{tn}", t)
        for tn, p in self.named_parameters(recurse=False):
            _check_fp16_safe(tn, p)
        for tn, b in self.named_buffers(recurse=False):
            _check_fp16_safe(tn, b)
        for tn, t in list(self.head.named_parameters()) + list(self.head.named_buffers()):
            if t.is_floating_point() and t.numel() > 0 and not bool(torch.isfinite(t).all().item()):
                raise ValueError(f"Non-finite value in head.{tn!r}")

        # Atomic commit: allocate fused stem first, then switch eval() and convert trunk only to fp16
        new_stem: nn.Sequential | None = None
        if stem_is_standard:
            c1_orig, w1, b1 = fused_stem_pairs[0]
            c2_orig, w2, b2 = fused_stem_pairs[1]
            c1 = nn.Conv2d(
                c1_orig.in_channels, c1_orig.out_channels, kernel_size=c1_orig.kernel_size,
                stride=c1_orig.stride, padding=c1_orig.padding, dilation=c1_orig.dilation,
                groups=c1_orig.groups, bias=True, device=w1.device, dtype=torch.float16,
            )
            c2 = nn.Conv2d(
                c2_orig.in_channels, c2_orig.out_channels, kernel_size=c2_orig.kernel_size,
                stride=c2_orig.stride, padding=c2_orig.padding, dilation=c2_orig.dilation,
                groups=c2_orig.groups, bias=True, device=w2.device, dtype=torch.float16,
            )
            with torch.no_grad():
                c1.weight.copy_(w1.half())
                c1.bias.copy_(b1.half())
                c2.weight.copy_(w2.half())
                c2.bias.copy_(b2.half())
            new_stem = nn.Sequential(c1, nn.SiLU(), c2, nn.SiLU())

        self.eval()
        if new_stem is not None:
            self.stem = new_stem

        for name, child in self.named_children():
            if name != "head":
                child.half()
        for _, p in self.named_parameters(recurse=False):
            if p.is_floating_point():
                p.data = p.data.half()
        for _, b in self.named_buffers(recurse=False):
            if b.is_floating_point():
                b.data = b.data.half()
        for p in self.parameters():
            p.requires_grad_(False)
        self.fp16_trunk_mode = True
        return self

    def _encode_features(self, x) -> torch.Tensor:
        if self.global_dim > 0:
            planes, glob = x
        else:
            planes, glob = x, None
        if self.fp16_trunk_mode:
            planes = planes.half()
            if glob is not None:
                glob = glob.half()
        h = self.stem(planes)
        h_row = h.permute(0, 2, 1, 3).reshape(planes.shape[0], 20, -1)
        tokens = self.row_proj(h_row)
        if self.use_col_tokens:
            h_col = h.permute(0, 3, 1, 2).reshape(planes.shape[0], 10, -1)
            tokens = torch.cat([tokens, self.col_proj(h_col)], dim=1)  # (B, 30, d_model)
        if glob is not None:
            g_tok = self.glob_proj(glob).unsqueeze(1)  # (B, 1, d_model)
            tokens = torch.cat([tokens, g_tok], dim=1)  # (B, 21 or 31, d_model)
        tokens = self.encoder(tokens + self.row_pos)
        tokens = F.silu(self.row_down(self.out_norm(tokens)))
        return F.silu(self.fc(tokens.flatten(1)))

    def forward(self, x) -> torch.Tensor:
        feat = self._encode_features(x)
        if self.fp16_trunk_mode:
            feat = feat.float()
        return self.head(feat)

    def forward_with_logits(self, x) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self._encode_features(x)
        if self.fp16_trunk_mode:
            feat = feat.float()
        logits = self.head.forward_logits(feat)
        return self.head.expected_from_logits(logits), logits


class RecurrentAxialNet(nn.Module):
    """Weight-tied Conv-Axial block iterated T=5 times with input re-injection."""

    input_kind = "planes"

    def __init__(
        self,
        in_channels: int = 12,
        channels: int = 32,
        channel_mlp_dim: int = 96,
        num_steps: int = 5,
    ) -> None:
        super().__init__()
        self.num_steps = num_steps
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(),
        )
        self.inj_proj = nn.Conv2d(channels, channels, kernel_size=1)
        self.step_emb = nn.Parameter(torch.randn(num_steps, 1, channels, 1, 1) * 0.02)
        self.shared_block = ConvAxialBlock(channels, channel_mlp_dim)
        self.head_conv = nn.Sequential(
            nn.Conv2d(channels, 16, kernel_size=1, bias=False),
            nn.BatchNorm2d(16),
            nn.SiLU(),
        )
        self.fc = nn.Linear(16 * 20 * 10, 128)
        self.head = FactoredNnbHead(128)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x0 = self.stem(x)
        x0_inj = self.inj_proj(x0)
        h = x0
        for t in range(self.num_steps):
            h = self.shared_block(h + x0_inj + self.step_emb[t])
        h = self.head_conv(h).flatten(1)
        h = F.silu(self.fc(h))
        return self.head(h)


class ResNetRowTransformer(nn.Module):
    """Hybrid of our #1 & #2 architectures: 2 anisotropic TetrisResBlocks -> 20-row Transformer."""

    input_kind = "planes"

    def __init__(
        self,
        in_channels: int = 12,
        stem_channels: int = 32,
        num_res_blocks: int = 2,
        d_model: int = 128,
        nhead: int = 4,
        ffn_dim: int = 256,
        num_layers: int = 4,
    ) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, stem_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(stem_channels),
            nn.SiLU(),
        )
        self.res_blocks = nn.ModuleList([TetrisResBlock(stem_channels) for _ in range(num_res_blocks)])
        self.row_proj = nn.Linear(stem_channels * 10, d_model)
        self.row_pos = nn.Parameter(torch.randn(1, 20, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=ffn_dim,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(d_model)
        self.row_down = nn.Linear(d_model, 32)
        self.fc = nn.Linear(20 * 32, 128)
        self.head = FactoredNnbHead(128)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        for blk in self.res_blocks:
            h = blk(h)
        h = h.permute(0, 2, 1, 3).reshape(x.shape[0], 20, -1)
        tokens = self.row_proj(h) + self.row_pos
        tokens = self.encoder(tokens)
        tokens = F.silu(self.row_down(self.out_norm(tokens)))
        h = F.silu(self.fc(tokens.flatten(1)))
        return self.head(h)


def build_model(name: str) -> nn.Module:
    if name == "fv3_mlp":
        return TinyDasNetModel(335, 192, 64, 7)
    if name == "nnue_pp":
        return NnuePlusPlus(d_model=192, hidden_dim=384, num_blocks=4)
    if name == "tetris_resnet":
        return TetrisResNet(in_channels=12, channels=32, num_blocks=4)
    if name == "conv_axial":
        return ConvAxialMixer(in_channels=12, channels=32, channel_mlp_dim=96, num_blocks=4)
    if name == "conv_row_tx":
        return ConvRowTransformer(in_channels=12, stem_channels=32, d_model=128, nhead=4, ffn_dim=256, num_layers=4)
    if name == "conv_row_tx_hlgauss":
        return ConvRowTransformer(in_channels=12, stem_channels=32, d_model=128, nhead=4, ffn_dim=256, num_layers=4, use_hlgauss=True)
    if name == "conv_row_tx_hlgauss_v2":
        return ConvRowTransformer(
            in_channels=12, stem_channels=32, d_model=128, nhead=4, ffn_dim=256, num_layers=4,
            use_hlgauss=True, hl_num_bins=60, hl_v_min=-0.5, hl_v_max=9.5,
        )
    if name == "conv_row_tx_p16_glob":
        return ConvRowTransformer(in_channels=16, stem_channels=32, d_model=128, nhead=4, ffn_dim=256, num_layers=4, global_dim=43)
    if name == "conv_row_tx_p16_hlgauss":
        return ConvRowTransformer(
            in_channels=16, stem_channels=32, d_model=128, nhead=4, ffn_dim=256, num_layers=4,
            use_hlgauss=True, global_dim=43, hl_num_bins=60, hl_v_min=-0.5, hl_v_max=9.5,
        )
    if name == "conv_row_tx_large":
        return ConvRowTransformer(in_channels=12, stem_channels=48, d_model=192, nhead=6, ffn_dim=384, num_layers=6)
    if name == "conv_row_tx_large_p16":
        return ConvRowTransformer(in_channels=16, stem_channels=48, d_model=192, nhead=6, ffn_dim=384, num_layers=6, global_dim=43)
    if name == "conv_row_tx_large_p16_hlgauss":
        return ConvRowTransformer(
            in_channels=16, stem_channels=48, d_model=192, nhead=6, ffn_dim=384, num_layers=6,
            use_hlgauss=True, global_dim=43, hl_num_bins=60, hl_v_min=-0.5, hl_v_max=9.5,
        )
    if name == "conv_row_s":
        return ConvRowTransformer(
            in_channels=16, stem_channels=24, d_model=80, nhead=4, ffn_dim=160, num_layers=3, global_dim=0,
        )
    if name == "conv_row_xs":
        return ConvRowTransformer(
            in_channels=16, stem_channels=24, d_model=64, nhead=4, ffn_dim=128, num_layers=3, global_dim=0,
        )
    if name == "conv_row_tx_rt_eg":
        return ConvRowTransformer(
            in_channels=3,
            stem_channels=32,
            d_model=128,
            nhead=4,
            ffn_dim=256,
            num_layers=4,
            use_hlgauss=True,
            global_dim=5,
            hl_num_bins=60,
            hl_v_min=-0.5,
            hl_v_max=8.5,
            num_heads=14,
        )
    if name == "conv_row_tx_rt_stat":
        return ConvRowTransformer(
            in_channels=3,
            stem_channels=32,
            d_model=128,
            nhead=4,
            ffn_dim=256,
            num_layers=4,
            use_hlgauss=True,
            global_dim=0,
            hl_num_bins=60,
            hl_v_min=-0.5,
            hl_v_max=9.5,
            num_heads=14,
        )
    if name == "recurrent_axial":
        return RecurrentAxialNet(in_channels=12, channels=32, channel_mlp_dim=96, num_steps=5)
    if name == "resnet_row_tx":
        return ResNetRowTransformer(in_channels=12, stem_channels=32, num_res_blocks=2, d_model=128, nhead=4, ffn_dim=256, num_layers=4)
    raise ValueError(f"Unknown model name: {name}")


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def estimate_macs_per_board(model: nn.Module, sample_input: torch.Tensor) -> int:
    """Counts Conv2d, Linear, MultiheadAttention, and AxialColMix MACs for a single board."""
    total_macs = 0
    handles = []

    def conv_hook(mod: nn.Conv2d, inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        nonlocal total_macs
        _, c_out, h_out, w_out = out.shape
        k_h, k_w = mod.kernel_size
        c_in_per_group = mod.in_channels // mod.groups
        total_macs += c_out * h_out * w_out * c_in_per_group * k_h * k_w

    def linear_hook(mod: nn.Linear, inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        nonlocal total_macs
        n_vecs = inp[0].numel() // mod.in_features
        total_macs += n_vecs * mod.in_features * mod.out_features

    def mha_hook(mod: nn.MultiheadAttention, inp: tuple[torch.Tensor, ...], out: tuple[torch.Tensor, ...]) -> None:
        nonlocal total_macs
        seq_len, d = inp[0].shape[1], inp[0].shape[2]
        total_macs += 3 * seq_len * d * d + 2 * seq_len * seq_len * d

    def axial_col_hook(mod: AxialColMix, inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        nonlocal total_macs
        _, c, h, w = inp[0].shape
        hid = mod.fc1.out_features
        total_macs += c * w * (h * hid + hid * h)

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            handles.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            handles.append(m.register_forward_hook(linear_hook))
        elif isinstance(m, nn.MultiheadAttention):
            handles.append(m.register_forward_hook(mha_hook))
        elif isinstance(m, AxialColMix):
            handles.append(m.register_forward_hook(axial_col_hook))

    was_training = model.training
    model.eval()
    with torch.no_grad():
        inp1 = tuple(t[:1] for t in sample_input) if isinstance(sample_input, tuple) else sample_input[:1]
        model(inp1)
    if was_training:
        model.train()
    for h in handles:
        h.remove()
    return int(total_macs)


def _fuse_conv_bn_nhwc(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> tuple[np.ndarray, np.ndarray]:
    """Fuses Conv2d(bias=False) + BatchNorm2d and permutes weight to (C_out, 3, 3, C_in) float32."""
    w = conv.weight.detach().float().cpu()  # (C_out, C_in, 3, 3)
    gamma = bn.weight.detach().float().cpu()
    beta = bn.bias.detach().float().cpu()
    mean = bn.running_mean.detach().float().cpu()
    var = bn.running_var.detach().float().cpu()
    scale = gamma / torch.sqrt(var + bn.eps)
    w_fused = w * scale.view(-1, 1, 1, 1)
    b_fused = beta - mean * scale
    if conv.bias is not None:
        b_fused = b_fused + conv.bias.detach().float().cpu() * scale
    w_nhwc = w_fused.permute(0, 2, 3, 1).contiguous().numpy().astype("<f4")
    return w_nhwc, b_fused.contiguous().numpy().astype("<f4")


def export_conv_row_tx_srspn001(
    model: ConvRowTransformer,
    out_path: str | Path,
    *,
    value_scale: float = 36000.0,
    finite_horizon: bool = True,
    das_k2: bool = True,
    min_lines: int | None = None,
    terminal_lines: int | None = None,
) -> Path:
    """Exports a ConvRowTransformer to native C++ SRSPN001 binary format with BN & head fusion."""
    if not isinstance(model, ConvRowTransformer):
        raise TypeError(f"Expected ConvRowTransformer, got {type(model).__name__}")
    if getattr(model, "fp16_trunk_mode", False):
        raise ValueError("export_conv_row_tx_srspn001 requires an unmodified fp32 model (fp16_trunk_mode=False)")
    if model.use_col_tokens:
        raise ValueError("export_conv_row_tx_srspn001 does not support use_col_tokens=True")
    if min_lines is None:
        min_lines = 200 if finite_horizon else 0
    if terminal_lines is None:
        terminal_lines = 230 if finite_horizon else 0
    if not math.isfinite(value_scale) or value_scale <= 0.0:
        raise ValueError(f"Invalid value_scale={value_scale}")
    if finite_horizon:
        if model.global_dim != 5:
            raise ValueError(f"finite_horizon=True requires model.global_dim==5, got {model.global_dim}")
        if not (0 <= min_lines < terminal_lines):
            raise ValueError(f"Invalid FH line range min_lines={min_lines}, terminal_lines={terminal_lines}")
    else:
        if model.global_dim != 0 or min_lines != 0 or terminal_lines != 0:
            raise ValueError(
                f"finite_horizon=False requires global_dim=0, min_lines=0, terminal_lines=0 "
                f"(got {model.global_dim}, {min_lines}, {terminal_lines})"
            )
    was_training = model.training
    model.eval()
    try:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(f"{out.name}.tmp.{os.getpid()}")

        c1_w, c1_b = _fuse_conv_bn_nhwc(model.stem[0], model.stem[1])
        c2_w, c2_b = _fuse_conv_bn_nhwc(model.stem[3], model.stem[4])

        # Permute row_proj.weight from PyTorch (D, stem_channels, 10) -> NHWC (D, 10, stem_channels)
        rp_w = (
            model.row_proj.weight.detach()
            .float()
            .cpu()
            .view(model.d_model, model.stem_channels, 10)
            .permute(0, 2, 1)
            .contiguous()
            .numpy()
            .astype("<f4")
        )
        rp_b = model.row_proj.bias.detach().float().cpu().numpy().astype("<f4")
        row_pos = model.row_pos.detach().float().cpu().squeeze(0).contiguous().numpy().astype("<f4")

        def f32(t: torch.Tensor) -> np.ndarray:
            return t.detach().float().cpu().contiguous().numpy().astype("<f4")

        # Fuse factored head: base(K) + delta(H, K) - mean_H(delta(H, K)) -> single (H*K, fc_dim) linear
        if model.use_hlgauss:
            assert isinstance(model.head, HlGaussNnbHead)
            H = model.head.num_pieces
            K = model.head.num_bins
            wb = model.head.base_logits.weight.detach().float().cpu()  # (K, 128)
            bb = model.head.base_logits.bias.detach().float().cpu()  # (K,)
            wd = model.head.delta_logits.weight.detach().float().cpu().view(H, K, -1)
            bd = model.head.delta_logits.bias.detach().float().cpu().view(H, K)
            w_head = (wb.unsqueeze(0) + wd - wd.mean(dim=0, keepdim=True)).reshape(H * K, -1)
            b_head = (bb.unsqueeze(0) + bd - bd.mean(dim=0, keepdim=True)).reshape(H * K)
            num_bins = K
            v_min = float(model.head.v_min)
            v_max = float(model.head.v_max)
        else:
            assert isinstance(model.head, FactoredNnbHead)
            H = model.head.v_delta.out_features
            wb = model.head.v_base.weight.detach().float().cpu()  # (1, 128)
            bb = model.head.v_base.bias.detach().float().cpu()  # (1,)
            wd = model.head.v_delta.weight.detach().float().cpu()  # (H, 128)
            bd = model.head.v_delta.bias.detach().float().cpu()  # (H,)
            w_head = wb + wd - wd.mean(dim=0, keepdim=True)
            b_head = bb + bd - bd.mean(dim=0, keepdim=True)
            num_bins = 1
            v_min = 0.0
            v_max = 0.0

        if das_k2 and int(H) != 14:
            raise ValueError(f"das_k2=True requires 14 output heads, got {H}")
        flags = (1 if finite_horizon else 0) | (2 if das_k2 else 0)
        hdr = struct.pack(
            "<8s13I3f4I",
            b"SRSPN001",
            1,
            int(model.in_channels),
            int(model.mid_channels),
            int(model.stem_channels),
            int(model.d_model),
            int(model.nhead),
            int(model.ffn_dim),
            int(model.num_layers),
            int(model.global_dim),
            int(model.row_down.out_features),
            int(model.fc.out_features),
            int(H),
            int(num_bins),
            float(v_min),
            float(v_max),
            float(value_scale),
            int(flags),
            int(min_lines),
            int(terminal_lines),
            0,
        )
        assert len(hdr) == 88

        arrays: list[np.ndarray] = [c1_w, c1_b, c2_w, c2_b, rp_w, rp_b, row_pos]
        if model.global_dim > 0:
            arrays.extend(
                [
                    f32(model.glob_proj[0].weight),
                    f32(model.glob_proj[0].bias),
                    f32(model.glob_proj[2].weight),
                    f32(model.glob_proj[2].bias),
                ]
            )
        for layer in model.encoder.layers:
            arrays.extend(
                [
                    f32(layer.norm1.weight),
                    f32(layer.norm1.bias),
                    f32(layer.self_attn.in_proj_weight),
                    f32(layer.self_attn.in_proj_bias),
                    f32(layer.self_attn.out_proj.weight),
                    f32(layer.self_attn.out_proj.bias),
                    f32(layer.norm2.weight),
                    f32(layer.norm2.bias),
                    f32(layer.linear1.weight),
                    f32(layer.linear1.bias),
                    f32(layer.linear2.weight),
                    f32(layer.linear2.bias),
                ]
            )
        arrays.extend(
            [
                f32(model.out_norm.weight),
                f32(model.out_norm.bias),
                f32(model.row_down.weight),
                f32(model.row_down.bias),
                f32(model.fc.weight),
                f32(model.fc.bias),
                f32(w_head),
                f32(b_head),
            ]
        )

        try:
            with tmp.open("wb") as f:
                f.write(hdr)
                for arr in arrays:
                    if not np.all(np.isfinite(arr)):
                        raise ValueError("Non-finite weight detected during SRSPN001 export")
                    f.write(arr.tobytes())
            tmp.replace(out)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise
        return out
    finally:
        if was_training:
            model.train()
