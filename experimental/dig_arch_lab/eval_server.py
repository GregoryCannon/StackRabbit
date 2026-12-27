"""Batched Apple Silicon MPS inference server driving C++ harnesses/prescorers over stdin/stdout."""

from __future__ import annotations

import argparse
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from data import BoardFeatureExtractor, load_tinydasnet
from models import TinyDasNetModel, build_model


def read_exact(stream, n: int) -> bytearray:
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        chunk = stream.read(n - got)
        if not chunk:
            raise EOFError(f"Unexpected EOF after {got}/{n} bytes")
        mv[got : got + len(chunk)] = chunk
        got += len(chunk)
    return buf


def write_all(stream, data) -> None:
    mv = memoryview(data).cast("B")
    total = len(mv)
    sent = 0
    while sent < total:
        written = stream.write(mv[sent:])
        if written is None or written <= 0:
            raise BrokenPipeError(f"Short/closed pipe write after {sent}/{total} bytes")
        sent += written


def extract_inputs(fe: BoardFeatureExtractor, rows_i32: torch.Tensor, kind: str) -> torch.Tensor:
    if kind == "fv3":
        return fe.extract_fv3(rows_i32)
    if kind == "fv3_win":
        return torch.cat([fe.extract_fv3(rows_i32), fe.extract_anchored_window(rows_i32).flatten(1)], dim=1)
    if kind == "planes":
        return fe.extract_spatial_planes(rows_i32)
    if kind == "planes16":
        return fe.extract_spatial_planes_v2(rows_i32)
    if kind == "planes16_glob":
        return fe.extract_planes16_and_glob(rows_i32)
    raise ValueError(f"Unknown input_kind: {kind}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bin", default="build/nnb_batched_bench")
    parser.add_argument("--checkpoint", default="", help="PyTorch .pt checkpoint from train_eval.py")
    parser.add_argument("--cpp-net", default="", help="C++ SRNNN002 .nn.bin for exact parity check")
    parser.add_argument("--max-batch", type=int, default=4096)
    parser.add_argument("--bf16", action="store_true", help="Use bfloat16 autocast on MPS")
    parser.add_argument(
        "--all7",
        action="store_true",
        help="Board-only protocol: read k*20*u16 rows (no pieces) and return k*7*f32 values",
    )
    parser.add_argument("bench_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    if args.max_batch <= 0:
        raise SystemExit(f"--max-batch must be >= 1, got {args.max_batch}")
    if args.cpp_net and args.checkpoint:
        raise SystemExit("Pass only one of --checkpoint or --cpp-net, not both")

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    fe = BoardFeatureExtractor().to(device)

    if args.cpp_net:
        loaded = load_tinydasnet(args.cpp_net)
        model = TinyDasNetModel.from_cpp(loaded).to(device)
        label = f"cpp:{Path(args.cpp_net).name}"
    elif args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        model = build_model(ckpt["model_name"]).to(device)
        model.load_state_dict(ckpt["state_dict"])
        label = f"pt:{ckpt['model_name']}@{Path(args.checkpoint).name}"
    else:
        raise SystemExit("Must pass --checkpoint or --cpp-net")

    model.eval()
    # Warm up MPS shaders once before launching C++ (matching main loop: extract_inputs in fp32)
    with torch.inference_mode():
        dummy = torch.zeros((64, 20), dtype=torch.int32, device=device)
        dummy_inp = extract_inputs(fe, dummy, model.input_kind)
        if args.bf16 and device.type == "mps":
            with torch.autocast("mps", dtype=torch.bfloat16):
                dummy_out = model(dummy_inp).float()
        else:
            dummy_out = model(dummy_inp).float()
        if args.all7 and (dummy_out.ndim != 2 or dummy_out.shape[1] != 7):
            raise SystemExit(f"--all7 requires model output shape (B, 7), got {tuple(dummy_out.shape)}")
        if device.type == "mps":
            torch.mps.synchronize()

    extra_args = list(args.bench_args)
    if extra_args and extra_args[0] == "--":
        extra_args = extra_args[1:]

    cmd = [args.bin] + extra_args
    mode_tag = "all7" if args.all7 else "single"
    prec_tag = "bf16" if (args.bf16 and device.type == "mps") else "fp32"
    print(
        f"[eval_server] model={label} device={device} prec={prec_tag} proto={mode_tag} "
        f"max_batch={args.max_batch} launching: {' '.join(cmd)}",
        file=sys.stderr,
        flush=True,
    )

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=sys.stderr,
        bufsize=0,
    )
    assert proc.stdin is not None and proc.stdout is not None

    total_batches = 0
    total_boards = 0
    infer_sec = 0.0
    t_wall = time.time()
    abnormal_exit = False

    try:
        with torch.inference_mode():
            while True:
                hdr = read_exact(proc.stdout, 4)
                (k,) = struct.unpack("<I", hdr)
                if k == 0:
                    break
                rows_bytes = read_exact(proc.stdout, k * 40)
                rows_u16 = np.frombuffer(rows_bytes, dtype="<u2").reshape(k, 20)

                pieces_u8 = None
                if not args.all7:
                    piece_bytes = read_exact(proc.stdout, k)
                    pieces_u8 = np.frombuffer(piece_bytes, dtype=np.uint8)

                t0 = time.time()
                out_np = np.empty((k, 7), dtype=np.float32) if args.all7 else np.empty(k, dtype=np.float32)
                for s in range(0, k, args.max_batch):
                    e = min(k, s + args.max_batch)
                    r_t = torch.from_numpy(rows_u16[s:e].astype(np.int32, copy=False)).to(device)
                    inp = extract_inputs(fe, r_t, model.input_kind)
                    if args.bf16 and device.type == "mps":
                        with torch.autocast("mps", dtype=torch.bfloat16):
                            preds = model(inp).float()
                    else:
                        preds = model(inp).float()
                    if args.all7:
                        out_np[s:e] = preds.cpu().numpy()
                    else:
                        assert pieces_u8 is not None
                        p_t = torch.from_numpy(pieces_u8[s:e].astype(np.int64, copy=False)).to(device)
                        vals = preds.gather(1, p_t.unsqueeze(1)).squeeze(1)
                        out_np[s:e] = vals.cpu().numpy()
                if device.type == "mps":
                    torch.mps.synchronize()
                infer_sec += time.time() - t0

                if not np.isfinite(out_np).all():
                    bad = int((~np.isfinite(out_np)).sum())
                    raise RuntimeError(f"Non-finite MPS output detected ({bad} values in batch of {k})")

                total_batches += 1
                total_boards += k
                write_all(proc.stdin, out_np)
    except BaseException:
        abnormal_exit = True
        raise
    finally:
        try:
            proc.stdin.close()
        except OSError:
            pass
        try:
            proc.stdout.close()
        except OSError:
            pass
        if abnormal_exit and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        else:
            rc = proc.wait()

    wall = time.time() - t_wall
    print(
        f"[eval_server] done rc={rc} wall={wall:.1f}s infer={infer_sec:.1f}s "
        f"batches={total_batches} boards={total_boards:,} ({total_boards/max(infer_sec,1e-6):,.0f} boards/s)",
        file=sys.stderr,
        flush=True,
    )
    if rc != 0:
        sys.exit(rc)


if __name__ == "__main__":
    main()
