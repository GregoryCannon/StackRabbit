#!/usr/bin/env python3
"""Unit and end-to-end tests for delta_das.py and train_delta_das.py."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import delta_das as dd  # noqa: E402
import train_delta_das as tdd  # noqa: E402
import train_pilot as tp  # noqa: E402


class _TrackingBaseModel(torch.nn.Module):
    def __init__(self, global_dim: int, v_val: float = 20.0) -> None:
        super().__init__()
        self.global_dim = global_dim
        self.head = torch.nn.Module()
        self.head.v_max = 60.0
        self.fp16_trunk_mode = False
        self.v_val = float(v_val)
        self.last_glob: torch.Tensor | None = None

    def forward(self, x: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        planes, glob = x
        self.last_glob = glob.detach().clone()
        return torch.full((planes.shape[0], tp.NUM_PIECES), self.v_val, dtype=torch.float32, device=planes.device)


def test_floor_buckets() -> None:
    d_in = np.arange(0, 17, dtype=np.uint8)
    expected = np.array([5] * 10 + [10] * 5 + [15] * 2, dtype=np.int32)
    assert np.array_equal(dd.das_floor_bucket(d_in), expected)
    assert torch.equal(dd.das_floor_bucket_tensor(torch.from_numpy(d_in)), torch.from_numpy(expected))
    for bad_np in (
        np.array([17], dtype=np.int32),
        np.array([-1], dtype=np.int32),
        np.array([5.0], dtype=np.float32),
        np.array([True], dtype=np.bool_),
    ):
        try:
            dd.das_floor_bucket(bad_np)
            raise AssertionError(f"Expected ValueError for {bad_np!r}")
        except ValueError:
            pass
    for bad_t in (
        torch.tensor([17], dtype=torch.int32),
        torch.tensor([-1], dtype=torch.int32),
        torch.tensor([5.0], dtype=torch.float32),
        torch.tensor([True], dtype=torch.bool),
    ):
        try:
            dd.das_floor_bucket_tensor(bad_t)
            raise AssertionError(f"Expected ValueError for {bad_t!r}")
        except ValueError:
            pass


def test_delta_das_net_and_monotonicity() -> None:
    torch.manual_seed(0)
    fe = tp.BoardFeatureExtractor()
    rows = np.zeros((4, tp.BOARD_ROWS), dtype=np.uint16)
    lines = np.array([0, 40, 120, 200], dtype=np.int32)
    level = np.array([18, 18, 19, 25], dtype=np.int32)
    planes, glob6 = tp.build_raw_inputs(fe, rows, lines, level, 230, torch.device("cpu"), rem_horizon=230, use_das_globals=False)
    for sz in dd.DELTA_DAS_SIZES:
        net = dd.DeltaDasNet(size=sz, beta=4.0)
        p10, p5 = net((planes, glob6))
        assert p10.shape == (4, 7) and p5.shape == (4, 7)
        assert bool(torch.all(p10 >= 0.0).item())
        assert bool(torch.all(p5 >= p10).item())
        (p10.sum() + p5.sum()).backward()
        assert net.inc_head.weight.grad is not None and float(net.inc_head.weight.grad.abs().sum().item()) > 0.0
    # Pre-cast bf16/fp16 inputs do not crash fp32 DeltaDasNet.
    net = dd.DeltaDasNet(size="tiny", beta=4.0).eval()
    p10_h, p5_h = net((planes.half(), glob6.half()))
    assert p10_h.dtype == torch.float32 and p5_h.dtype == torch.float32


def test_factorized_wrapper_all_encodings_and_edges() -> None:
    torch.manual_seed(1)
    fe = tp.BoardFeatureExtractor()
    delta = dd.DeltaDasNet(size="tiny", beta=4.0).eval()
    with torch.no_grad():
        delta.inc_head.bias.copy_(torch.tensor([0.5, 1.0] * tp.NUM_PIECES, dtype=torch.float32))
    delta_calls = 0

    def _hook(_mod, _inp, _out):
        nonlocal delta_calls
        delta_calls += 1

    hook_h = delta.register_forward_hook(_hook)
    try:
        r_same = np.zeros((17, tp.BOARD_ROWS), dtype=np.uint16)
        l_same = np.full(17, 60, dtype=np.int32)
        lv_same = np.full(17, 18, dtype=np.int32)
        all_das = np.arange(0, 17, dtype=np.uint8)
        planes_1, glob6_1 = tp.build_raw_inputs(
            fe, r_same[:1], l_same[:1], lv_same[:1], 230, torch.device("cpu"), rem_horizon=230, use_das_globals=False,
        )
        with torch.no_grad():
            exp_p10, exp_p5 = delta.forward_penalties(planes_1, glob6_1)

        for enc, gdim in (("scalar1", tp.DAS_SCALAR_GLOBAL_DIM), ("legacy4", tp.DAS_GLOBAL_DIM)):
            base = _TrackingBaseModel(gdim, v_val=25.0).eval()
            wrapped = dd.FactorizedDasModel(base, delta)
            expected_full = tp.das_feature_lut(enc)[15]

            # Dynamic fp16_trunk_mode property delegation.
            assert wrapped.fp16_trunk_mode is False
            base.fp16_trunk_mode = True
            assert wrapped.fp16_trunk_mode is True
            base.fp16_trunk_mode = False
            assert "head.v_max" not in wrapped.state_dict()

            # All-full batch (including d=16!) skips delta_net AND canonicalizes legacy4 d=16 -> d=15.
            delta_calls = 0
            x16 = tp.build_raw_inputs(
                fe, r_same[:4], l_same[:4], lv_same[:4], 230, torch.device("cpu"), rem_horizon=230,
                das_u8=np.array([16, 16, 15, 16], dtype=np.uint8), use_das_globals=True, das_encoding=enc,
            )
            out16 = wrapped(x16)
            assert delta_calls == 0 and wrapped.low_das_boards == 0 and wrapped.total_boards == 4
            assert torch.allclose(out16, torch.full((4, 7), 25.0))
            assert base.last_glob is not None
            assert np.allclose(base.last_glob[:, 6:].numpy(), np.broadcast_to(expected_full, (4, gdim - 6)))

            # All 17 charges 0..16 on identical board verify exact subtraction & strict floor step function.
            wrapped.reset_stats()
            xs = tp.build_raw_inputs(
                fe, r_same, l_same, lv_same, 230, torch.device("cpu"), rem_horizon=230,
                das_u8=all_das, use_das_globals=True, das_encoding=enc,
            )
            out_all = wrapped(xs)
            assert wrapped.total_boards == 17 and wrapped.low_das_boards == 15
            assert torch.allclose(out_all[15:17], torch.full((2, 7), 25.0), atol=1e-6)
            assert torch.allclose(out_all[10:15], (25.0 - exp_p10).expand(5, 7), atol=1e-5)
            assert torch.allclose(out_all[0:10], (25.0 - exp_p5).expand(10, 7), atol=1e-5)
            assert bool(torch.all(out_all[15] > out_all[10]).item())
            assert bool(torch.all(out_all[10] > out_all[5]).item())

            # Dense all-low batch (n_low == B) and sparse single low row (n_low == 1).
            x_low = tp.build_raw_inputs(
                fe, r_same[:3], l_same[:3], lv_same[:3], 230, torch.device("cpu"), rem_horizon=230,
                das_u8=np.array([5, 10, 0], dtype=np.uint8), use_das_globals=True, das_encoding=enc,
            )
            out_low = wrapped(x_low)
            assert torch.allclose(out_low[0], 25.0 - exp_p5[0], atol=1e-5)
            assert torch.allclose(out_low[1], 25.0 - exp_p10[0], atol=1e-5)
            assert torch.allclose(out_low[2], 25.0 - exp_p5[0], atol=1e-5)

            x_one = tp.build_raw_inputs(
                fe, r_same[:3], l_same[:3], lv_same[:3], 230, torch.device("cpu"), rem_horizon=230,
                das_u8=np.array([15, 12, 16], dtype=np.uint8), use_das_globals=True, das_encoding=enc,
            )
            out_one = wrapped(x_one)
            assert torch.allclose(out_one[0], torch.full((7,), 25.0))
            assert torch.allclose(out_one[1], 25.0 - exp_p10[0], atol=1e-5)
            assert torch.allclose(out_one[2], torch.full((7,), 25.0))

            # Explicit forward_with_das on embedded-DAS base models matches forward().
            planes_a, glob6_a = tp.build_raw_inputs(
                fe, r_same, l_same, lv_same, 230, torch.device("cpu"), rem_horizon=230, use_das_globals=False,
            )
            out_explicit = wrapped.forward_with_das(planes_a, glob6_a, torch.from_numpy(all_das))
            assert torch.allclose(out_explicit, out_all, atol=1e-5)

        # Clamp-at-zero branch AND monotonicity when base returns negative values on dead boards.
        base_low = _TrackingBaseModel(tp.DAS_SCALAR_GLOBAL_DIM, v_val=0.1).eval()
        w_low = dd.FactorizedDasModel(base_low, delta)
        out_clamped = w_low.forward_with_das(planes_1, glob6_1, torch.tensor([0], dtype=torch.uint8))
        assert torch.allclose(out_clamped, torch.zeros((1, 7)))

        base_neg = _TrackingBaseModel(tp.DAS_SCALAR_GLOBAL_DIM, v_val=-0.2).eval()
        w_neg = dd.FactorizedDasModel(base_neg, delta)
        out_neg = w_neg.forward_with_das(
            planes_1.expand(3, -1, -1, -1), glob6_1.expand(3, -1), torch.tensor([15, 10, 5], dtype=torch.uint8)
        )
        assert torch.allclose(out_neg, torch.zeros((3, 7)))

        # Pure DAS-free base model (global_dim == 6) works via forward_with_das(), rejects forward().
        base6 = _TrackingBaseModel(tp.BASE_GLOBAL_DIM, v_val=12.0).eval()
        wrapped6 = dd.FactorizedDasModel(base6, delta)
        planes6, glob6 = tp.build_raw_inputs(
            fe, r_same, l_same, lv_same, 230, torch.device("cpu"), rem_horizon=230, use_das_globals=False,
        )
        try:
            wrapped6((planes6, glob6))
            raise AssertionError("Expected ValueError calling forward() on DAS-free base model")
        except ValueError:
            pass
        out6 = wrapped6.forward_with_das(planes6, glob6, torch.from_numpy(all_das))
        assert torch.allclose(out6[15:17], torch.full((2, 7), 12.0), atol=1e-6)
        assert torch.allclose(out6[10:15], (12.0 - exp_p10).expand(5, 7), atol=1e-5)
        assert torch.allclose(out6[0:10], (12.0 - exp_p5).expand(10, 7), atol=1e-5)

        # infer_all7_values and infer_values reject use_bf16=True on FactorizedDasModel cleanly.
        try:
            tp.infer_all7_values(
                wrapped, fe, r_same[:2], l_same[:2], lv_same[:2], 230, torch.device("cpu"), 64, True,
                rem_horizon=230, das_u8=np.array([15, 5], dtype=np.uint8),
            )
            raise AssertionError("Expected ValueError for use_bf16=True on FactorizedDasModel")
        except ValueError:
            pass
        try:
            tp.infer_values(
                wrapped, fe, r_same[:2], np.array([0, 1], dtype=np.uint8), l_same[:2], lv_same[:2],
                230, torch.device("cpu"), 64, True, value_mode="next_piece",
                rem_horizon=230, das_u8=np.array([15, 5], dtype=np.uint8),
            )
            raise AssertionError("Expected ValueError for use_bf16=True on infer_values")
        except ValueError:
            pass
    finally:
        hook_h.remove()


def test_compatibility_validation() -> None:
    base_meta = {
        "input_speed": "das_qt",
        "max_lines": 230,
        "rem_horizon": 230,
        "start_level": 18,
        "fixed_level": False,
        "base_lines": 0,
        "stationary": False,
        "seam_max_teq": 15.0,
    }
    delta_meta = dict(base_meta, buckets=[5, 10, 15])
    dd.validate_delta_das_compatibility(base_meta, delta_meta)
    # Non-seam 0.0 and None are equivalent across distill_2ply and harvest_crn_das_anchor metadata.
    dd.validate_delta_das_compatibility(dict(base_meta, seam_max_teq=0.0), dict(delta_meta, seam_max_teq=None))
    dd.validate_delta_das_compatibility(dict(base_meta, seam_max_teq=None), dict(delta_meta, seam_max_teq=0.0))
    for key, bad_val in (
        ("input_speed", "das_qt_rt18"),
        ("max_lines", 130),
        ("rem_horizon", 130),
        ("start_level", 19),
        ("fixed_level", True),
        ("base_lines", 130),
        ("stationary", True),
        ("buckets", [0, 8, 12, 14]),
        ("seam_max_teq", 12.0),
        ("seam_max_teq", None),
    ):
        bad = dict(delta_meta)
        bad[key] = bad_val
        try:
            dd.validate_delta_das_compatibility(base_meta, bad)
            raise AssertionError(f"Expected ValueError for mismatch on {key}={bad_val!r}")
        except ValueError:
            pass
    for key in ("input_speed", "seam_max_teq", "buckets"):
        bad = dict(delta_meta)
        del bad[key]
        try:
            dd.validate_delta_das_compatibility(base_meta, bad)
            raise AssertionError(f"Expected ValueError for missing key {key!r}")
        except ValueError:
            pass


def test_build_base_tensors_edge_cases() -> None:
    # Sparse non-contiguous base_idx + masked-out NaN + d_ref < b_v7 clipping.
    rows = np.zeros((4, tp.BOARD_ROWS), dtype=np.uint16)
    lines = np.array([10, 10, 130, 130], dtype=np.int32)
    level = np.array([18, 18, 19, 19], dtype=np.int32)
    das = np.array([10, 5, 10, 5], dtype=np.uint8)
    bi = np.array([0, 0, 7, 7], dtype=np.int32)
    d_ref = np.full((4, 7), 20.0, dtype=np.float32)
    b_v7 = np.full((4, 7), 19.5, dtype=np.float32)
    b_v7[0, 0] = 20.5  # negative raw delta -> clamped to 0.0
    b_v7[1, 6] = float("nan")
    mask = np.ones((4, 7), dtype=np.uint8)
    mask[1, 6] = 0
    d = tdd.build_base_tensors({
        "b_rows": rows, "b_lines": lines, "b_level": level, "b_das": das,
        "base_idx": bi, "d_ref_v7": d_ref, "b_v7": b_v7, "b_v7_mask": mask,
    })
    assert d["rows"].shape == (2, tp.BOARD_ROWS)
    assert float(d["y10"][0, 0]) == 0.0
    assert float(d["y5"][0, 6]) == 0.0 and float(d["m5"][0, 6]) == 0.0
    assert np.all(np.isfinite(d["y10"])) and np.all(np.isfinite(d["y5"]))

    # Mismatched paired rows must fail loudly.
    bad_lines = lines.copy()
    bad_lines[1] = 20
    try:
        tdd.build_base_tensors({
            "b_rows": rows, "b_lines": bad_lines, "b_level": level, "b_das": das,
            "base_idx": bi, "d_ref_v7": d_ref, "b_v7": np.nan_to_num(b_v7), "b_v7_mask": mask,
        })
        raise AssertionError("Expected ValueError on mismatched paired lines")
    except ValueError:
        pass


def _write_synthetic_crn(
    path: Path,
    *,
    n_base: int = 16,
    stationary: bool = False,
    fixed_level: bool | None = None,
    base_lines: int = 0,
    seam_max_teq: float | None = None,
) -> None:
    eff_fixed = stationary if fixed_level is None else fixed_level
    rng = np.random.default_rng(7)
    base_rows = np.zeros((n_base, tp.BOARD_ROWS), dtype=np.uint16)
    if stationary:
        b_lines = np.zeros(n_base, dtype=np.int32)
        b_level = np.full(n_base, 29, dtype=np.int32)
    elif eff_fixed:
        b_lines = rng.choice([0, 20, 40, 60], size=n_base).astype(np.int32)
        b_level = np.full(n_base, 19, dtype=np.int32)
    else:
        b_lines = rng.choice([0, 60, 130, 200], size=n_base).astype(np.int32)
        b_level = np.where(b_lines < 130, 18, 19).astype(np.int32)
    v_ref = np.full((n_base, tp.NUM_PIECES), 8.0 if stationary else 25.0, dtype=np.float32)

    exp_rows = np.concatenate([base_rows, base_rows], axis=0)
    exp_lines = np.concatenate([b_lines, b_lines], axis=0)
    exp_level = np.concatenate([b_level, b_level], axis=0)
    exp_das = np.concatenate([np.full(n_base, 10, dtype=np.uint8), np.full(n_base, 5, dtype=np.uint8)])
    exp_bi = np.concatenate([np.arange(n_base, dtype=np.int32), np.arange(n_base, dtype=np.int32)])
    exp_ref = np.concatenate([v_ref, v_ref], axis=0)
    exp_v7 = np.concatenate([v_ref - 0.1, v_ref - 0.3], axis=0).astype(np.float32)
    exp_mask = np.ones_like(exp_v7, dtype=np.uint8)
    np.savez_compressed(
        path,
        b_rows=exp_rows, b_lines=exp_lines, b_level=exp_level, b_das=exp_das,
        b_v7=exp_v7, b_v7_mask=exp_mask, d_ref_v7=exp_ref, base_idx=exp_bi,
    )
    meta = {
        "kind": "crn_paired_das_option2a",
        "test_das": [5, 10],
        "ref_das": 15,
        "input_speed": "das_qt",
        "max_lines": 0 if stationary else (100 if eff_fixed else 230),
        "rem_horizon": 0 if stationary else (100 if eff_fixed else 230),
        "start_level": 29 if stationary else (19 if eff_fixed else 18),
        "fixed_level": eff_fixed,
        "base_lines": base_lines,
        "stationary": stationary,
        "seam_max_teq": seam_max_teq,
        "ckpt": "synthetic.pt",
    }
    path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n")


def test_train_delta_das_roundtrip_and_guards() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        # Non-stationary u230 (huber + EMA-only compare_base_ckpt), stationary L29, and fixed_level non-stationary.
        crn_u = tmp / "crn_u230.npz"
        out_u = tmp / "delta_u230.pt"
        base_ck = tmp / "base_ema_only.pt"
        _write_synthetic_crn(crn_u, n_base=20, stationary=False, seam_max_teq=15.0)
        bm = tp.build_tabula_rasa_model(
            "rc_xs2", 230, 32, start_level=18, fixed_level=False, base_lines=0,
            value_mode="next_piece", seam_max_teq=15.0, stationary=False,
            hl_v_min=-10.0, hl_v_max=60.0, use_das_globals=True, das_encoding="scalar1",
        )
        torch.save(
            {
                "ema_state_dict": bm.state_dict(),
                "model_size": "rc_xs2",
                "max_lines": 230,
                "rem_horizon": 230,
                "num_bins": 32,
                "start_level": 18,
                "fixed_level": False,
                "base_lines": 0,
                "stationary": False,
                "seam_max_teq": 15.0,
                "value_mode": "next_piece",
                "v_min": -10.0,
                "v_max": 60.0,
                "global_dim": tp.DAS_SCALAR_GLOBAL_DIM,
                "input_speed": "das_qt",
            },
            base_ck,
        )
        rc = tdd.main([
            "--crn-npz", str(crn_u),
            "--out-path", str(out_u),
            "--size", "tiny",
            "--loss", "huber",
            "--epochs", "2",
            "--batch-size", "16",  # forces trailing size-1 guard when train == 17!
            "--device", "cpu",
            "--compare-base-ckpt", str(base_ck),
        ])
        assert rc == 0 and out_u.is_file() and out_u.with_suffix(".meta.json").is_file()
        net, ck = dd.load_delta_das_net(out_u, torch.device("cpu"))
        assert net.size == "tiny" and float(ck["seam_max_teq"]) == 15.0
        # Overwrite guard rejects duplicate save without --overwrite.
        try:
            tdd.main(["--crn-npz", str(crn_u), "--out-path", str(out_u), "--epochs", "1", "--device", "cpu"])
            raise AssertionError("Expected FileExistsError without --overwrite")
        except FileExistsError:
            pass

        for tag, kw in (
            ("stat", dict(n_base=16, stationary=True)),
            ("fixed19", dict(n_base=16, stationary=False, fixed_level=True, base_lines=130)),
        ):
            crn = tmp / f"crn_{tag}.npz"
            out = tmp / f"delta_{tag}.pt"
            _write_synthetic_crn(crn, **kw)
            rc2 = tdd.main([
                "--crn-npz", str(crn), "--out-path", str(out),
                "--size", "tiny", "--loss", "mse", "--epochs", "2", "--batch-size", "8", "--device", "cpu",
            ])
            assert rc2 == 0 and out.is_file()
            _, ck2 = dd.load_delta_das_net(out, torch.device("cpu"))
            assert bool(ck2["stationary"]) == bool(kw["stationary"])
            assert int(ck2["base_lines"]) == int(kw.get("base_lines", 0))

        # Collision guard rejects --crn-npz foo.npz --out-path foo.pt --overwrite (protects foo.meta.json).
        try:
            tdd.main([
                "--crn-npz", str(crn_u), "--out-path", str(crn_u.with_suffix(".pt")),
                "--overwrite", "--device", "cpu",
            ])
            raise AssertionError("Expected ValueError on .meta.json collision")
        except ValueError:
            pass

        # Bad meta kind rejected loudly.
        bad_crn = tmp / "crn_bad.npz"
        _write_synthetic_crn(bad_crn, n_base=8, stationary=True)
        m = json.loads(bad_crn.with_suffix(".meta.json").read_text())
        m["test_das"] = [0, 8, 12, 14]
        bad_crn.with_suffix(".meta.json").write_text(json.dumps(m))
        try:
            tdd.main(["--crn-npz", str(bad_crn), "--out-path", str(tmp / "x.pt"), "--device", "cpu"])
            raise AssertionError("Expected ValueError on bad test_das")
        except ValueError:
            pass


if __name__ == "__main__":
    test_floor_buckets()
    test_delta_das_net_and_monotonicity()
    test_factorized_wrapper_all_encodings_and_edges()
    test_compatibility_validation()
    test_build_base_tensors_edge_cases()
    test_train_delta_das_roundtrip_and_guards()
    print("test_delta_das PASSED")
