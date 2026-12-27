# Running C++ Code via Python (`run_cpp.py`)

This machine blocks running standalone native executables—**including locally compiled C++ binaries**. Compiling C++ to a shared library (`.dylib`) and loading it from Python via `ctypes` works normally.

Use [run_cpp.py](../run_cpp.py) to run any standalone StackRabbit C++ CLI tool without modifying its source:

```bash
python3 run_cpp.py <path/to/tool.cpp> [args...]
```

## Examples

```bash
# CLI tool with flags
python3 run_cpp.py experimental/das_tablebase/solve_20row.cpp --help

# Self-contained parity & benchmark suite (no TB/NN files required)
python3 run_cpp.py experimental/das_tablebase/bench_rt_move_gen.cpp
```

## How It Works

1. Compiles `<tool>.cpp` to `build/py_dylibs/lib<path>.dylib` with `-shared -fPIC -Dmain=sr_tool_main` (skipped if the `.dylib` is newer than the `.cpp`).
2. Looks up the exported `sr_tool_main` symbol via `nm -gU` (handles `int main()`, `int main(int, char**)`, and `int main(int, const char*[])`).
3. Loads the `.dylib` with `ctypes.CDLL` and calls `sr_tool_main` with `sys.argv`.

## Notes

- **Do not try to bypass the executable-blocking policy** — always run local C++ tools through `run_cpp.py`.
- **Header edits:** `run_cpp.py` only checks the `.cpp` file's timestamp. If you edit a `.hpp` header, delete the corresponding `.dylib` under `build/py_dylibs/` to force a rebuild.
- **Keep it local:** Do not commit `build/py_dylibs/*.dylib` or this machine-specific doc to the public repo.
- **Manual `extern "C"` wrapper** (if you ever need to call specific C++ functions directly instead of `main`): see [helper.cpp](../helper.cpp) and [test.py](../test.py).
