#!/usr/bin/env python3
"""Export a binary SRLV0001 leafValue model into a self-contained C++ header with
pre-folded Layer-3 weights (zero runtime initialization, zero mutable statics).
"""

import argparse
import os
import struct
import sys

import numpy as np

MAGIC = b"SRLV0001"
IN_DIM = 340
H1 = 256
H2 = 64
OUT_DIM = 16


def fmt_f32(val: float) -> str:
  # 9 significant decimal digits guarantee bit-exact IEEE-754 float32 round-trip
  # across C++11/14/17/20 and all compilers (Clang, GCC, MSVC, Emscripten).
  f = np.float32(val)
  if f == 0.0:
    return "0.0f"
  s = f"{float(f):.9g}"
  if "." not in s and "e" not in s and "E" not in s:
    s += ".0"
  # Verify bit-exact round-trip
  rt = np.float32(float(s))
  if rt.view(np.uint32) != f.view(np.uint32):
    raise ValueError(f"Non-exact float32 decimal formatting for {f!r}: {s}")
  return s + "f"


def emit_1d(out, name: str, arr: np.ndarray, align: bool = True) -> None:
  prefix = "alignas(32) " if align else ""
  out.write(f"{prefix}static const float {name}[{arr.size}] = {{\n")
  vals = [fmt_f32(v) for v in arr.ravel()]
  for i in range(0, len(vals), 8):
    out.write("  " + ", ".join(vals[i : i + 8]) + ",\n")
  out.write("};\n\n")


def emit_2d(out, name: str, arr: np.ndarray) -> None:
  rows, cols = arr.shape
  out.write(f"alignas(32) static const float {name}[{rows}][{cols}] = {{\n")
  for r in range(rows):
    out.write("  {\n")
    vals = [fmt_f32(v) for v in arr[r]]
    for i in range(0, len(vals), 8):
      out.write("    " + ", ".join(vals[i : i + 8]) + ",\n")
    out.write("  },\n")
  out.write("};\n\n")


def emit_3d(out, name: str, arr: np.ndarray) -> None:
  d0, d1, d2 = arr.shape
  out.write(f"alignas(32) static const float {name}[{d0}][{d1}][{d2}] = {{\n")
  for i in range(d0):
    out.write("  {\n")
    for j in range(d1):
      out.write("    {\n")
      vals = [fmt_f32(v) for v in arr[i, j]]
      for k in range(0, len(vals), 8):
        out.write("      " + ", ".join(vals[k : k + 8]) + ",\n")
      out.write("    },\n")
    out.write("  },\n")
  out.write("};\n\n")


def fold_layer3(w3: np.ndarray, b3: np.ndarray):
  """Mirror LeafValueMlp::buildFoldedHead() in float32 arithmetic."""
  w3_eff = np.zeros((8, 2, H2), dtype=np.float32)
  b3_eff = np.zeros((8, 2), dtype=np.float32)

  w3_eff[0, 0] = w3[0]
  w3_eff[0, 1] = w3[1]
  b3_eff[0, 0] = b3[0]
  b3_eff[0, 1] = b3[1]

  w_s_mean = np.zeros((H2,), dtype=np.float32)
  w_a_mean = np.zeros((H2,), dtype=np.float32)
  b_s_mean = np.float32(0.0)
  b_a_mean = np.float32(0.0)
  for p in range(7):
    b_s_mean = np.float32(b_s_mean + b3[2 + p])
    b_a_mean = np.float32(b_a_mean + b3[9 + p])
    w_s_mean = (w_s_mean + w3[2 + p]).astype(np.float32)
    w_a_mean = (w_a_mean + w3[9 + p]).astype(np.float32)

  inv7 = np.float32(1.0 / 7.0)
  b_s_mean = np.float32(b_s_mean * inv7)
  b_a_mean = np.float32(b_a_mean * inv7)
  w_s_mean = (w_s_mean * inv7).astype(np.float32)
  w_a_mean = (w_a_mean * inv7).astype(np.float32)

  for p in range(7):
    b3_eff[1 + p, 0] = np.float32(b3[0] + np.float32(b3[2 + p] - b_s_mean))
    b3_eff[1 + p, 1] = np.float32(b3[1] + np.float32(b3[9 + p] - b_a_mean))
    w3_eff[1 + p, 0] = (w3[0] + (w3[2 + p] - w_s_mean)).astype(np.float32)
    w3_eff[1 + p, 1] = (w3[1] + (w3[9 + p] - w_a_mean)).astype(np.float32)

  return w3_eff, b3_eff


def main() -> int:
  parser = argparse.ArgumentParser()
  parser.add_argument(
      "--in-bin",
      default="build/cpp_distill/models/leaf_value_1.srlv.bin",
      help="Path to SRLV0001 binary weights",
  )
  parser.add_argument(
      "--out-hpp",
      default="src/data/leaf_value_1_weights.hpp",
      help="Output C++ header path",
  )
  args = parser.parse_args()

  with open(args.in_bin, "rb") as f:
    raw = f.read()

  magic, ver, in_dim, h1, h2, out_dim, res0 = struct.unpack("<8s6I", raw[:32])
  if (magic, ver, in_dim, h1, h2, out_dim) != (MAGIC, 1, IN_DIM, H1, H2, OUT_DIM):
    raise RuntimeError(f"Unexpected SRLV header: {(magic, ver, in_dim, h1, h2, out_dim, res0)}")

  offset = 32
  def take(shape):
    nonlocal offset
    n = int(np.prod(shape))
    arr = np.frombuffer(raw, dtype="<f4", count=n, offset=offset).reshape(shape).copy()
    offset += n * 4
    if not np.all(np.isfinite(arr)):
      raise RuntimeError(f"Non-finite weight detected in tensor of shape {shape}")
    return arr

  w1 = take((IN_DIM, H1))
  b1 = take((H1,))
  w2 = take((H1, H2))
  b2 = take((H2,))
  w3 = take((OUT_DIM, H2))
  b3 = take((OUT_DIM,))
  if offset != len(raw):
    raise RuntimeError(f"Trailing bytes in {args.in_bin}: {len(raw) - offset}")

  w3_eff, b3_eff = fold_layer3(w3, b3)

  out_dir = os.path.dirname(args.out_hpp)
  if out_dir:
    os.makedirs(out_dir, exist_ok=True)
  with open(args.out_hpp, "w", encoding="utf-8") as out:
    out.write("// Auto-generated from SRLV0001 leafValue_1 weights by\n")
    out.write("// experimental/cpp_distill/export_leaf_weights_hpp.py. Do not hand-edit.\n")
    out.write("#ifndef LEAF_VALUE_1_WEIGHTS_HPP\n")
    out.write("#define LEAF_VALUE_1_WEIGHTS_HPP\n\n")
    out.write("namespace leaf_value_weights {\n\n")
    emit_2d(out, "W1", w1)
    emit_1d(out, "B1", b1)
    emit_2d(out, "W2", w2)
    emit_1d(out, "B2", b2)
    emit_3d(out, "W3_EFF", w3_eff)
    emit_2d(out, "B3_EFF", b3_eff)
    out.write("} // namespace leaf_value_weights\n\n")
    out.write("#endif // LEAF_VALUE_1_WEIGHTS_HPP\n")

  size_kb = os.path.getsize(args.out_hpp) / 1024.0
  print(f"Exported {args.in_bin} -> {args.out_hpp} ({size_kb:.1f} KiB, bit-exact float32)")
  return 0


if __name__ == "__main__":
  sys.exit(main())
