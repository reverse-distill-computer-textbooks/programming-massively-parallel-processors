# Python, Rust and CUDA labs

The Python and Rust examples are serial CPU references. They verify results and edge cases, not GPU synchronization, occupancy or performance. The CUDA lab is separate and checks GPU outputs against small integer references when run on a compatible device.

| Pattern | Independent checks to try |
| --- | --- |
| Convolution and stencils | Asymmetric taps, border policy, and two successive updates |
| Histogram and reduction | Uniform versus hot keys, count conservation, irregular tails |
| Scan, merge, sort and filter | Block offsets, equal-key partitioning, stable payloads, empty selection |
| CSR and graph traversal | Empty rows, duplicate entries or discoveries, unreachable vertices |
| Wavefront and GEMM | Rectangular grids, every wave, bounds and partial K tiles |

## Run the CPU models

With Python 3.10+ and stable Rust:

```sh
python3 labs/patterns.py
cargo run --quiet --locked --manifest-path labs/rust/Cargo.toml
python3 -m unittest discover -s tests -v
cargo test --locked --manifest-path labs/rust/Cargo.toml
python3 labs/check_parity.py
```

The parity command compares all 12 displayed cases. The per-language tests also compare with simpler implementations or exact formulas. Use small values that fit a signed 64-bit intermediate for the shared arithmetic examples.

## Build and run the separate CUDA harness

Use a CUDA Toolkit and a host compiler supported by that toolkit. The example target below is for an Ampere-class SM 8.0 GPU; select an architecture compatible with your actual hardware and toolkit.

```sh
nvcc -std=c++17 -O2 -arch=sm_80 labs/cuda/gpu_patterns.cu -o gpu_patterns
./gpu_patterns
# Optional checks on a machine with CUDA and Compute Sanitizer:
compute-sanitizer --tool memcheck ./gpu_patterns
compute-sanitizer --tool racecheck ./gpu_patterns
```

The harness checks 259 elements for tail guards; tests both uniform and skewed histogram keys; includes an empty CSR row; and compares a 19×21 by 21×17 tiled GEMM against a simple host loop. A successful GPU run prints five passing checks as one line. Exit 77 means the necessary device or driver is unavailable, **not** that the test passed. These are correctness examples, not speed benchmarks.

[Python source](./patterns.py) · [Rust source](./rust/src/lib.rs) · [CUDA source](./cuda/gpu_patterns.cu)

**Verification here:** Built and linked with CUDA 13.2.51, GCC 14.2, and target `sm_80`. The redistributable toolkit needed its library directory supplied via `-L`. Running the executable in the CPU-only build environment returned 77; no kernel execution or GPU timing was verified.
