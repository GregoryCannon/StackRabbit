#!/usr/bin/env python3
"""Factorized monotonic step-function DAS penalty net and wrapper.

Decomposes DAS-aware state value into a full-DAS base value minus a non-negative,
discrete floor-step penalty queried only on low-DAS boards (`d < 15`):

  V(s, p, d) = max(0, V_full(s, p) - Delta_DAS(s, p, floor(d)))

Physics (strict floor step function matching `dasBucket3` in `das_rt_move_gen.hpp`;
zero linear interpolation or extrapolation):
  - d >= 15       -> bucket 15: exact 0.0 penalty (penalty net is never queried)
  - 10 <= d <= 14 -> bucket 10: delta_10(s, p) >= 0
  - 0  <= d <= 9  -> bucket  5: delta_10(s, p) + delta_5_extra(s, p) >= delta_10(s, p) >= 0

Supports any regime/horizon (`max_lines`, `rem_horizon`, `start_level`, `fixed_level`,
`base_lines`, `stationary`, `input_speed`, optional `seam_max_teq`) and all base-model
DAS encodings:
  - `"scalar1"` (`global_dim == 7`) and `"legacy4"` (`global_dim == 10`) via `forward()`
  - `"none"` (`global_dim == 6`, pure DAS-free base net) as well as `"scalar1"`/`"legacy4"`
    via `forward_with_das()`
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_PILOT_DIR = Path(__file__).resolve().parent
_DAL_DIR = _PILOT_DIR.parent / "dig_arch_lab"
if str(_PILOT_DIR) not in sys.path:
    sys.path.insert(0, str(_PILOT_DIR))
if str(_DAL_DIR) not in sys.path:
    sys.path.insert(0, str(_DAL_DIR))

import models as dal_models  # noqa: E402
import train_pilot as tp  # noqa: E402

DELTA_DAS_BUCKETS: tuple[int, int, int] = (5, 10, 15)
_B_LOW, _B_MID, _B_FULL = DELTA_DAS_BUCKETS
DELTA_DAS_FLOOR_RULE = f"d>={_B_FULL}->{_B_FULL}, {_B_MID}<=d<{_B_FULL}->{_B_MID}, 0<=d<{_B_MID}->{_B_LOW}"
DELTA_DAS_SIZES: tuple[str, ...] = ("tiny", "xs2")

# Intentionally mirrors train_pilot's `rc_pico` (tiny) and `rc_xs2` trunk dimensions
# without constructing an unused HL-Gauss value head.
_SIZE_CONFIGS: dict[str, dict[str, int]] = {
    "tiny": {
        "stem_channels": 16,
        "mid_channels": 16,
        "d_model": 32,
        "nhead": 2,
        "ffn_dim": 64,
        "num_layers": 2,
        "row_down_dim": 16,
        "fc_dim": 48,
    },
    "xs2": {
        "stem_channels": 16,
        "mid_channels": 16,
        "d_model": 64,
        "nhead": 4,
        "ffn_dim": 128,
        "num_layers": 2,
        "row_down_dim": 16,
        "fc_dim": 64,
    },
}

_COMPAT_KEYS: tuple[str, ...] = (
    "input_speed",
    "max_lines",
    "rem_horizon",
    "start_level",
    "fixed_level",
    "base_lines",
    "stationary",
)

_REQUIRED_DELTA_CKPT_KEYS: tuple[str, ...] = (
    "state_dict",
    "size",
    "beta",
    "buckets",
    "seam_max_teq",
) + _COMPAT_KEYS

# Static low-DAS MPS bucket multiples to avoid MPSGraph recompilation on arbitrary `n_low`.
_LOW_DAS_BUCKETS: tuple[int, ...] = (
    64, 128, 256, 512, 1024, 1536, 2048, 2560, 3072, 4096, 5120, 5632, 6144, 7168, 8192,
)


def _bucket_pad_size(n: int) -> int:
    for b in _LOW_DAS_BUCKETS:
        if n <= b:
            return b
    return ((n + 255) // 256) * 256


def das_floor_bucket(das: np.ndarray) -> np.ndarray:
    """Maps integer DAS charges in [0, 16] via strict floor step function to {5, 10, 15}."""
    arr = np.asarray(das)
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"das_floor_bucket requires an integer array, got dtype={arr.dtype}")
    if arr.size > 0 and (int(arr.min()) < 0 or int(arr.max()) > tp.DAS_MAX_CHARGE):
        raise ValueError(
            f"das_floor_bucket values must lie in [0, {tp.DAS_MAX_CHARGE}], "
            f"got [{int(arr.min())}, {int(arr.max())}]"
        )
    out = np.full(arr.shape, _B_LOW, dtype=np.int32)
    out[arr >= _B_MID] = _B_MID
    out[arr >= _B_FULL] = _B_FULL
    return out


def das_floor_bucket_tensor(das: torch.Tensor, *, validate_bounds: bool = True) -> torch.Tensor:
    """Maps integer DAS tensor in [0, 16] via strict floor step function to {5, 10, 15}."""
    if das.dtype == torch.bool or das.is_floating_point() or das.is_complex():
        raise ValueError(f"das_floor_bucket_tensor requires an integer tensor, got dtype={das.dtype}")
    if validate_bounds and das.numel() > 0:
        d_min = int(das.min().item())
        d_max = int(das.max().item())
        if d_min < 0 or d_max > tp.DAS_MAX_CHARGE:
            raise ValueError(
                f"das_floor_bucket_tensor values must lie in [0, {tp.DAS_MAX_CHARGE}], "
                f"got [{d_min}, {d_max}]"
            )
    out = torch.full_like(das, _B_LOW, dtype=torch.int32)
    out = torch.where(das >= _B_MID, torch.full_like(out, _B_MID), out)
    out = torch.where(das >= _B_FULL, torch.full_like(out, _B_FULL), out)
    return out


class DeltaDasNet(nn.Module):
    """Maps DAS-free (planes3, glob6) to (B, 7, 2) non-negative increments [d10, d5_extra]."""

    def __init__(self, *, size: str = "xs2", beta: float = 4.0) -> None:
        super().__init__()
        if size not in _SIZE_CONFIGS:
            raise ValueError(f"Unsupported DeltaDasNet size={size!r} (expected one of {DELTA_DAS_SIZES})")
        if not math.isfinite(float(beta)) or float(beta) <= 0.0:
            raise ValueError(f"DeltaDasNet beta must be finite and > 0, got {beta}")
        self.size = str(size)
        self.beta = float(beta)
        cfg = _SIZE_CONFIGS[self.size]
        fc_dim = int(cfg["fc_dim"])
        self.trunk = dal_models.ConvRowTransformer(
            in_channels=3,
            use_hlgauss=False,
            global_dim=tp.BASE_GLOBAL_DIM,
            num_heads=tp.NUM_PIECES,
            use_col_tokens=True,
            **cfg,
        )
        self.trunk.head = nn.Identity()
        self.inc_head = nn.Linear(fc_dim, tp.NUM_PIECES * 2)
        nn.init.zeros_(self.inc_head.weight)
        nn.init.constant_(self.inc_head.bias, -2.0)

    def forward_increments(self, planes: torch.Tensor, glob6: torch.Tensor) -> torch.Tensor:
        if planes.ndim != 4 or glob6.ndim != 2:
            raise ValueError(
                f"DeltaDasNet expects planes (B,C,H,W) and glob6 (B,{tp.BASE_GLOBAL_DIM}), "
                f"got {tuple(planes.shape)} and {tuple(glob6.shape)}"
            )
        if int(planes.shape[0]) != int(glob6.shape[0]) or int(glob6.shape[1]) != tp.BASE_GLOBAL_DIM:
            raise ValueError(
                f"DeltaDasNet shape mismatch: planes={tuple(planes.shape)}, glob6={tuple(glob6.shape)}"
            )
        target_dtype = self.inc_head.weight.dtype
        if planes.dtype != target_dtype:
            planes = planes.to(dtype=target_dtype)
        if glob6.dtype != target_dtype:
            glob6 = glob6.to(dtype=target_dtype)
        feat = self.trunk._encode_features((planes, glob6))
        raw = self.inc_head(feat).view(feat.shape[0], tp.NUM_PIECES, 2)
        return F.softplus(raw, beta=self.beta)

    def forward_penalties(
        self, planes: torch.Tensor, glob6: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns `(pen_10, pen_5)` of shape `(B, 7)` with `0 <= pen_10 <= pen_5`."""
        inc = self.forward_increments(planes, glob6)
        pen_10 = inc[:, :, 0]
        pen_5 = pen_10 + inc[:, :, 1]
        return pen_10, pen_5

    def forward(self, x: tuple[torch.Tensor, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        planes, glob6 = x
        return self.forward_penalties(planes, glob6)


def validate_delta_das_compatibility(base_meta: dict[str, Any], delta_meta: dict[str, Any]) -> None:
    """Raises ValueError if a base value model and DeltaDasNet checkpoint regimes do not match."""
    raw_buckets = delta_meta.get("buckets")
    if raw_buckets is None:
        raise ValueError("Missing compatibility key 'buckets' in delta_meta")
    buckets = tuple(int(v) for v in raw_buckets)
    if buckets != DELTA_DAS_BUCKETS:
        raise ValueError(f"DeltaDasNet buckets {buckets} != expected {DELTA_DAS_BUCKETS}")
    for key in _COMPAT_KEYS:
        if key not in base_meta or key not in delta_meta:
            raise ValueError(
                f"Missing compatibility key {key!r} (base={key in base_meta}, delta={key in delta_meta})"
            )
        bv = base_meta[key]
        dv = delta_meta[key]
        if bv is None or dv is None:
            raise ValueError(f"Compatibility key {key!r} cannot be None (base={bv!r}, delta={dv!r})")
        if key in ("fixed_level", "stationary"):
            match = bool(bv) == bool(dv)
        elif key in ("max_lines", "rem_horizon", "start_level", "base_lines"):
            match = int(bv) == int(dv)
        else:
            match = str(bv) == str(dv)
        if not match:
            raise ValueError(f"DeltaDasNet/base mismatch on {key}: base={bv!r} != delta={dv!r}")
    if "seam_max_teq" not in base_meta or "seam_max_teq" not in delta_meta:
        raise ValueError(
            f"Missing compatibility key 'seam_max_teq' "
            f"(base={'seam_max_teq' in base_meta}, delta={'seam_max_teq' in delta_meta})"
        )
    bs_f = 0.0 if base_meta["seam_max_teq"] is None else float(base_meta["seam_max_teq"])
    ds_f = 0.0 if delta_meta["seam_max_teq"] is None else float(delta_meta["seam_max_teq"])
    if not (math.isfinite(bs_f) and math.isfinite(ds_f)) or not math.isclose(bs_f, ds_f, rel_tol=1e-5, abs_tol=1e-5):
        raise ValueError(
            f"DeltaDasNet/base mismatch on seam_max_teq: "
            f"base={base_meta['seam_max_teq']!r} != delta={delta_meta['seam_max_teq']!r}"
        )


def load_delta_das_net(path: str | Path, device: torch.device) -> tuple[DeltaDasNet, dict[str, Any]]:
    """Loads a validated `DeltaDasNet` checkpoint onto `device` in `.eval()` mode."""
    ckpt_path = Path(path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"DeltaDasNet checkpoint not found: {ckpt_path}")
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    missing = [k for k in _REQUIRED_DELTA_CKPT_KEYS if k not in ck]
    if missing:
        raise ValueError(f"DeltaDasNet checkpoint {ckpt_path} missing required keys: {missing}")
    buckets = tuple(int(v) for v in ck["buckets"])
    if buckets != DELTA_DAS_BUCKETS:
        raise ValueError(f"DeltaDasNet checkpoint {ckpt_path} buckets {buckets} != {DELTA_DAS_BUCKETS}")
    net = DeltaDasNet(size=str(ck["size"]), beta=float(ck["beta"])).to(device)
    net.load_state_dict(ck["state_dict"], strict=True)
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net, ck


def load_and_wrap_delta_das(
    base_model: nn.Module,
    delta_das_path: str | Path,
    regime_meta: dict[str, Any],
    device: torch.device,
    *,
    allow_cross_speed: bool = False,
) -> tuple[FactorizedDasModel, dict[str, Any]]:
    """Loads a `DeltaDasNet`, validates regime compatibility, and wraps `base_model`."""
    delta_net, dd_ck = load_delta_das_net(delta_das_path, device)
    dd_meta_check = dict(dd_ck)
    if allow_cross_speed:
        caller_spd = str(regime_meta.get("input_speed", ""))
        if not tp.is_das_input_speed(caller_spd):
            raise ValueError(f"load_and_wrap_delta_das caller has non-DAS input_speed={caller_spd!r}")
        dd_spd = str(dd_ck.get("input_speed", ""))
        if not tp.is_das_input_speed(dd_spd):
            raise ValueError(f"DeltaDasNet checkpoint has non-DAS input_speed={dd_spd!r}")
        dd_meta_check["input_speed"] = caller_spd
    validate_delta_das_compatibility(regime_meta, dd_meta_check)
    return FactorizedDasModel(base_model, delta_net), dd_ck


def _validate_forward_with_das_inputs(
    planes: torch.Tensor,
    glob6: torch.Tensor,
    das: torch.Tensor,
    *,
    validate_bounds: bool = True,
) -> None:
    if planes.ndim != 4 or glob6.ndim != 2:
        raise ValueError(
            f"forward_with_das expects planes (B,C,H,W) and glob6 (B,{tp.BASE_GLOBAL_DIM}), "
            f"got {tuple(planes.shape)} and {tuple(glob6.shape)}"
        )
    if int(planes.shape[0]) != int(glob6.shape[0]) or int(glob6.shape[1]) != tp.BASE_GLOBAL_DIM:
        raise ValueError(
            f"forward_with_das shape mismatch: planes={tuple(planes.shape)}, glob6={tuple(glob6.shape)}"
        )
    if das.shape != (planes.shape[0],):
        raise ValueError(
            f"forward_with_das expects das shape ({planes.shape[0]},), got {tuple(das.shape)}"
        )
    if das.dtype == torch.bool or das.is_floating_point() or das.is_complex():
        raise ValueError(f"forward_with_das requires integer das tensor, got dtype={das.dtype}")
    if das.device != planes.device:
        raise ValueError(
            f"forward_with_das device mismatch: das.device={das.device} != planes.device={planes.device}"
        )
    if validate_bounds and das.numel() > 0:
        d_min = int(das.min().item())
        d_max = int(das.max().item())
        if d_min < 0 or d_max > tp.DAS_MAX_CHARGE:
            raise ValueError(
                f"forward_with_das das values must lie in [0, {tp.DAS_MAX_CHARGE}], "
                f"got [{d_min}, {d_max}]"
            )


class ZeroPenaltyDasWrapper(nn.Module):
    """Wraps a DAS-free (`global_dim == 6`) base model with exact zero low-DAS penalty."""

    is_factorized_das: bool = True

    def __init__(self, base_model: nn.Module) -> None:
        super().__init__()
        self.base_model = base_model
        self.global_dim = int(getattr(base_model, "global_dim", tp.BASE_GLOBAL_DIM))
        self.das_encoding = tp.das_encoding_for_global_dim(self.global_dim)
        if self.das_encoding != "none":
            raise ValueError(
                f"ZeroPenaltyDasWrapper requires a DAS-free base model (global_dim={tp.BASE_GLOBAL_DIM}), "
                f"got global_dim={self.global_dim} ({self.das_encoding!r})"
            )
        self.eval()

    @property
    def head(self) -> Any:
        return getattr(self.base_model, "head", None)

    @property
    def fp16_trunk_mode(self) -> bool:
        return bool(getattr(self.base_model, "fp16_trunk_mode", False))

    def enable_fp16_trunk_inference(self) -> None:
        fn = getattr(self.base_model, "enable_fp16_trunk_inference", None)
        if not callable(fn):
            raise TypeError("Wrapped base_model does not implement enable_fp16_trunk_inference()")
        fn()

    def forward(self, x: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        del x
        raise RuntimeError(
            "ZeroPenaltyDasWrapper wraps a DAS-free base model (global_dim=6); call "
            "forward_with_das(planes, glob6, das) or forward_full_only(planes, glob6)."
        )

    def forward_full_only(self, planes: torch.Tensor, glob6: torch.Tensor) -> torch.Tensor:
        return torch.clamp(self.base_model((planes, glob6)), min=0.0)

    def forward_with_das(
        self,
        planes: torch.Tensor,
        glob6: torch.Tensor,
        das: torch.Tensor,
        *,
        validate_bounds: bool = True,
        low_idx_cpu: np.ndarray | None = None,
    ) -> torch.Tensor:
        del low_idx_cpu
        _validate_forward_with_das_inputs(planes, glob6, das, validate_bounds=validate_bounds)
        return self.forward_full_only(planes, glob6)


class FactorizedDasModel(nn.Module):
    """Combines a full-DAS base value model with a monotonic step-function `DeltaDasNet`.

    For base models with embedded DAS globals (`"scalar1"` or `"legacy4"`), `forward((planes, glob))`
    always forces the base model's DAS globals to canonical `d = 15`, classifies each row into
    `{5, 10, 15}` via strict floor thresholds, evaluates `delta_net` only on rows with `d < 15`,
    and clamps `v_full` consistently at `>= 0.0` across all buckets so monotonicity holds even on
    dead boards where an HL-Gauss head emits slightly negative values.

    For pure DAS-free base models (`"none"`, `global_dim == 6`) — or when raw integer `das` is
    already available — call `forward_with_das(planes, glob6, das)`.

    Diagnostic counters (`total_boards`, `low_das_boards`) are single-threaded eval counters.
    """

    is_factorized_das: bool = True

    def __init__(self, base_model: nn.Module, delta_net: DeltaDasNet) -> None:
        super().__init__()
        self.base_model = base_model
        self.delta_net = delta_net
        self.global_dim = int(getattr(base_model, "global_dim", tp.BASE_GLOBAL_DIM))
        self.das_encoding = tp.das_encoding_for_global_dim(self.global_dim)
        self.total_boards = 0
        self.low_das_boards = 0
        if self.das_encoding != "none":
            first_tensor = next(
                (t for t in base_model.parameters()),
                next((b for b in base_model.buffers()), None),
            )
            init_device = first_tensor.device if first_tensor is not None else torch.device("cpu")
            scalar_lut = tp.das_feature_lut("scalar1")
            legacy_lut = tp.das_feature_lut("legacy4")
            self.register_buffer(
                "_full_feat_scalar1",
                torch.tensor(scalar_lut[_B_FULL], dtype=torch.float32, device=init_device),
                persistent=False,
            )
            self.register_buffer(
                "_full_feat_legacy4",
                torch.tensor(legacy_lut[_B_FULL], dtype=torch.float32, device=init_device),
                persistent=False,
            )
        self.eval()

    @property
    def head(self) -> Any:
        return getattr(self.base_model, "head", None)

    @property
    def fp16_trunk_mode(self) -> bool:
        return bool(getattr(self.base_model, "fp16_trunk_mode", False))

    def enable_fp16_trunk_inference(self) -> None:
        """Converts the wrapped base model trunk to fp16 while keeping delta_net in fp32."""
        fn = getattr(self.base_model, "enable_fp16_trunk_inference", None)
        if not callable(fn):
            raise TypeError("Wrapped base_model does not implement enable_fp16_trunk_inference()")
        fn()

    def train(self, mode: bool = True) -> FactorizedDasModel:
        """Pins the frozen delta_net in eval() even if train(True) is called on the wrapper."""
        super().train(mode)
        self.delta_net.eval()
        return self

    def reset_stats(self) -> None:
        self.total_boards = 0
        self.low_das_boards = 0

    def _canonical_full_feat(self, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        buf = self._full_feat_scalar1 if self.das_encoding == "scalar1" else self._full_feat_legacy4
        if buf.dtype == dtype and buf.device == device:
            return buf
        return buf.to(device=device, dtype=dtype)

    def _classify_embedded_das(self, glob: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns `(is_full, is_mid, full_das_feat)` from embedded DAS globals."""
        if self.das_encoding == "scalar1":
            das_feat = glob[:, tp.BASE_GLOBAL_DIM]
            # Exact LUT thresholds: d=9->0.4, d=10->0.5, d=14->0.9, d=15->1.0.
            is_full = das_feat >= 0.99
            is_mid = (das_feat >= 0.49) & (~is_full)
            return is_full, is_mid, self._canonical_full_feat(glob.dtype, glob.device)
        if self.das_encoding == "legacy4":
            # LUT columns: [d/16, 1[d<=5], 1[d>=10], 1[d>=15]].
            is_full = glob[:, tp.BASE_GLOBAL_DIM + 3] >= 0.5
            is_mid = (glob[:, tp.BASE_GLOBAL_DIM + 2] >= 0.5) & (~is_full)
            return is_full, is_mid, self._canonical_full_feat(glob.dtype, glob.device)
        raise ValueError(
            f"FactorizedDasModel.forward() requires an embedded-DAS base model ('scalar1' or 'legacy4'), "
            f"got global_dim={self.global_dim} ({self.das_encoding!r}); call forward_with_das() instead."
        )

    def _run_delta_bucketed(self, planes: torch.Tensor, glob6: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n = int(planes.shape[0])
        if planes.device.type in ("mps", "cuda"):
            pad_n = _bucket_pad_size(n)
            if pad_n > n:
                p_pad = torch.zeros((pad_n,) + tuple(planes.shape[1:]), dtype=planes.dtype, device=planes.device)
                g_pad = torch.zeros((pad_n, glob6.shape[1]), dtype=glob6.dtype, device=glob6.device)
                p_pad[:n] = planes
                g_pad[:n] = glob6
                p10, p5 = self.delta_net.forward_penalties(p_pad, g_pad)
                return p10[:n], p5[:n]
        return self.delta_net.forward_penalties(planes, glob6)

    def eval_penalties_bucketed(
        self, planes: torch.Tensor, glob6: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluates `(p10, p5)` low-DAS penalties with MPS/CUDA bucket padding."""
        return self._run_delta_bucketed(planes, glob6)

    def _apply_low_das_penalty(
        self,
        planes: torch.Tensor,
        glob6: torch.Tensor,
        v_full: torch.Tensor,
        is_full: torch.Tensor,
        is_mid: torch.Tensor,
        *,
        low_idx_cpu: np.ndarray | None = None,
    ) -> torch.Tensor:
        v_full_c = torch.clamp(v_full, min=0.0)
        batch_n = int(planes.shape[0])
        self.total_boards += batch_n
        if low_idx_cpu is not None:
            n_low = int(low_idx_cpu.size)
            self.low_das_boards += n_low
            if n_low == 0:
                return v_full_c
            if n_low == batch_n:
                p10, p5 = self._run_delta_bucketed(planes, glob6)
                pen = torch.where(is_mid.unsqueeze(1), p10, p5)
                return torch.clamp(v_full_c - pen.to(dtype=v_full_c.dtype), min=0.0)
            low_idx = torch.from_numpy(np.ascontiguousarray(low_idx_cpu, dtype=np.int64)).to(
                device=planes.device, dtype=torch.long
            )
        else:
            low_idx = torch.nonzero(~is_full, as_tuple=False).squeeze(1)
            n_low = int(low_idx.numel())
            self.low_das_boards += n_low
            if n_low == 0:
                return v_full_c
            if n_low == batch_n:
                p10, p5 = self._run_delta_bucketed(planes, glob6)
                pen = torch.where(is_mid.unsqueeze(1), p10, p5)
                return torch.clamp(v_full_c - pen.to(dtype=v_full_c.dtype), min=0.0)
        p10, p5 = self._run_delta_bucketed(planes[low_idx], glob6[low_idx])
        mid_mask = is_mid[low_idx].unsqueeze(1)
        pen = torch.where(mid_mask, p10, p5)
        v_out = v_full_c.clone()
        v_out[low_idx] = torch.clamp(v_full_c[low_idx] - pen.to(dtype=v_full_c.dtype), min=0.0)
        return v_out

    def forward(self, x: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        planes, glob = x
        if planes.ndim != 4 or glob.ndim != 2:
            raise ValueError(
                f"FactorizedDasModel expects planes (B,C,H,W) and glob (B,{self.global_dim}), "
                f"got {tuple(planes.shape)} and {tuple(glob.shape)}"
            )
        if int(planes.shape[0]) != int(glob.shape[0]) or int(glob.shape[1]) != self.global_dim:
            raise ValueError(
                f"Expected planes batch == glob batch and glob dim {self.global_dim}, "
                f"got {tuple(planes.shape)} and {tuple(glob.shape)}"
            )
        is_full, is_mid, full_feat = self._classify_embedded_das(glob)
        if self.das_encoding == "legacy4":
            # Canonicalize d=16 (16/16=1.0) to d=15 (15/16=0.9375) regardless of batch composition.
            glob_full = glob.clone()
            glob_full[:, tp.BASE_GLOBAL_DIM : self.global_dim] = full_feat
        else:
            # In scalar1, LUT[15] == LUT[16] == 1.0, so overwrite unconditionally via clone only if needed:
            # cloning avoids an extra GPU->CPU .item() sync before _apply_low_das_penalty.
            glob_full = glob.clone()
            glob_full[:, tp.BASE_GLOBAL_DIM : self.global_dim] = full_feat
        v_full = self.base_model((planes, glob_full))
        return self._apply_low_das_penalty(planes, glob[:, : tp.BASE_GLOBAL_DIM], v_full, is_full, is_mid)

    def forward_full_only(self, planes: torch.Tensor, glob6: torch.Tensor) -> torch.Tensor:
        """Evaluates canonical full-DAS (`d = 15`) `max(0, V_full)` without querying `delta_net`."""
        if self.das_encoding == "none":
            v_full = self.base_model((planes, glob6))
        else:
            full_feat = self._canonical_full_feat(glob6.dtype, glob6.device)
            full_rep = full_feat.unsqueeze(0).expand(glob6.shape[0], -1)
            v_full = self.base_model((planes, torch.cat([glob6, full_rep], dim=1)))
        return torch.clamp(v_full, min=0.0)

    def forward_with_das(
        self,
        planes: torch.Tensor,
        glob6: torch.Tensor,
        das: torch.Tensor,
        *,
        validate_bounds: bool = True,
        low_idx_cpu: np.ndarray | None = None,
    ) -> torch.Tensor:
        """Evaluates any base model (`none`, `scalar1`, or `legacy4`) with explicit integer `das`.

        Pass CPU-computed `low_idx_cpu = np.flatnonzero(das_np < 15)` (with `validate_bounds=False`
        after CPU range validation) to avoid blocking MPS GPU->CPU syncs per chunk.
        """
        _validate_forward_with_das_inputs(planes, glob6, das, validate_bounds=validate_bounds)
        is_full = das >= _B_FULL
        is_mid = (das >= _B_MID) & (~is_full)
        v_full = self.forward_full_only(planes, glob6)
        return self._apply_low_das_penalty(
            planes, glob6, v_full, is_full, is_mid, low_idx_cpu=low_idx_cpu
        )
