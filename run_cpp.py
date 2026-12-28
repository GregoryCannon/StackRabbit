#!/usr/bin/env python3
"""Generic Python runner for StackRabbit C++ CLI tools on machines that block native executables.

Compiles a standalone C++ source file into a shared library (.dylib) under build/py_dylibs/
(with -Dmain=sr_tool_main), finds the exported symbol via nm, and invokes it via ctypes.
Zero edits to existing C++ files are required.

Usage:
    python3 run_cpp.py <path/to/tool.cpp> [args...]
"""

import ctypes
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
BUILD_DIR = REPO_ROOT / "build" / "py_dylibs"


def compile_if_needed(src_path: Path, dylib_path: Path) -> None:
    if dylib_path.exists() and dylib_path.stat().st_mtime >= src_path.stat().st_mtime:
        return

    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    cmd = [
        "clang++",
        "-O3",
        "-march=native",
        "-std=c++17",
        "-pthread",
        "-shared",
        "-fPIC",
        "-Dmain=sr_tool_main",
        "-I", str(REPO_ROOT),
        "-I", str(REPO_ROOT / "src"),
        "-I", str(src_path.parent),
        "-I", str(REPO_ROOT / "src" / "backend"),
        "-I", str(REPO_ROOT / "experimental" / "das_tablebase"),
        str(src_path),
        "-o", str(dylib_path),
    ]
    print(f"[run_cpp] Compiling {src_path.relative_to(REPO_ROOT)} -> {dylib_path.relative_to(REPO_ROOT)} ...", flush=True)
    subprocess.run(cmd, cwd=REPO_ROOT, check=True)


def find_main_symbol(dylib_path: Path) -> tuple[str, bool]:
    """Return (symbol_name_for_ctypes, takes_argc_argv)."""
    out = subprocess.check_output(["nm", "-gU", str(dylib_path)], text=True)
    for line in out.splitlines():
        parts = line.split()
        if not parts:
            continue
        sym = parts[-1]
        if "sr_tool_main" in sym:
            # Strip leading underscore that macOS Mach-O adds to nm output
            ctypes_sym = sym[1:] if sym.startswith("_") else sym
            takes_args = not sym.endswith("v")
            return ctypes_sym, takes_args
    raise RuntimeError(f"Could not find sr_tool_main symbol in {dylib_path}")


def main() -> int:
    if len(sys.argv) < 2:
        print(f"Usage: python3 {Path(__file__).name} <path/to/tool.cpp> [args...]", file=sys.stderr)
        return 2

    src_arg = Path(sys.argv[1])
    src_path = (src_arg if src_arg.is_absolute() else (REPO_ROOT / src_arg)).resolve()
    if not src_path.is_file():
        print(f"[run_cpp] File not found: {src_path}", file=sys.stderr)
        return 2

    rel = src_path.relative_to(REPO_ROOT)
    safe_name = "_".join(rel.with_suffix("").parts)
    dylib_path = BUILD_DIR / f"lib{safe_name}.dylib"

    compile_if_needed(src_path, dylib_path)
    sym_name, takes_args = find_main_symbol(dylib_path)

    lib = ctypes.CDLL(str(dylib_path))
    fn = getattr(lib, sym_name)
    fn.restype = ctypes.c_int

    if takes_args:
        fn.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
        cli_args = [str(src_path.stem)] + sys.argv[2:]
        encoded = [a.encode("utf-8") for a in cli_args]
        argv = (ctypes.c_char_p * len(encoded))(*encoded)
        return int(fn(len(encoded), argv))
    else:
        fn.argtypes = []
        return int(fn())


if __name__ == "__main__":
    raise SystemExit(main())
