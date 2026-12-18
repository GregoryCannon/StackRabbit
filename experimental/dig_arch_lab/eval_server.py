"""Batched Apple Silicon MPS inference server driving C++ nnb_batched_bench over stdin/stdout."""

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


def read_exact(stream, n: int) -> bytes:
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        chunk = stream.read(n - got)
        if not chunk:
            raise EOFError(f"Unexpected EOF after {got}/{n} bytes")
        mv[got : got + len(chunk)] = chunk
        got += len(chunk)
    return bytes(buf)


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
        return (fe.extract_spatial_planes_v2(rows_i32), fe.extract_global_vec(rows_i32))
    raise ValueError(f"Unknown input_kind: {kind}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bin", default="build/nnb_batched_bench")
    parser.add_argument("--checkpoint", default="", help="PyTorch .pt checkpoint from train_eval.py")
    parser.add_argument("--cpp-net", default="", help="C++ SRNNN002 .nn.bin for exact parity check")
    parser.add_argument("--max-batch", type=int, default=4096)
    parser.add_argument("bench_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()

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
    # Warm up MPS shaders once before launching C++
    with torch.no_grad():
        dummy = torch.zeros((64, 20), dtype=torch.int32, device=device)
        _ = model(extract_inputs(fe, dummy, model.input_kind))
        if device.type == "mps":
            torch.mps.synchronize()

    extra_args = list(args.bench_args)
    if extra_args and extra_args[0] == "--":
        extra_args = extra_args[1:]

    cmd = [args.bin] + extra_args
    print(f"[eval_server] model={label} device={device} launching: {' '.join(cmd)}", file=sys.stderr, flush=True)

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

    try:
        with torch.no_grad():
            while True:
                hdr = read_exact(proc.stdout, 4)
                (k,) = struct.unpack("<I", hdr)
                if k == 0:
                    break
                rows_bytes = read_exact(proc.stdout, k * 40)
                piece_bytes = read_exact(proc.stdout, k)

                rows_np = np.frombuffer(rows_bytes, dtype="<u2").reshape(k, 20).astype(np.int32)
                pieces_np = np.frombuffer(piece_bytes, dtype=np.uint8).astype(np.int64)

                t0 = time.time()
                out_np = np.empty(k, dtype=np.float32)
                for s in range(0, k, args.max_batch):
                    e = min(k, s + args.max_batch)
                    r_t = torch.from_numpy(rows_np[s:e]).to(device)
                    p_t = torch.from_numpy(pieces_np[s:e]).to(device)
                    inp = extract_inputs(fe, r_t, model.input_kind)
                    preds = model(inp).float()
                    vals = preds.gather(1, p_t.unsqueeze(1)).squeeze(1)
                    out_np[s:e] = vals.cpu().numpy()
                if device.type == "mps":
                    torch.mps.synchronize()
                infer_sec += time.time() - t0
                total_batches += 1
                total_boards += k

                proc.stdin.write(out_np.tobytes())
                proc.stdin.flush()
    finally:
        proc.stdin.close()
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
