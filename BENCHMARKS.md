# Rugor Benchmarks & Verification Report (`v1.0.0`)

> **Hardware**: Apple M1 (8-Core CPU, 8-Core GPU, Metal 4, 16 GB Unified Memory)  
> **Toolchain**: `rustc 1.97.1` / `cargo 1.97.1`, macOS ARM64  
> **Profile**: `release-lite` (`opt-level="z"`, `lto="fat"`, `codegen-units=1`, `strip="symbols"`, `panic="abort"`)

---

## 1. Dual-Tier Binary Size Gate (`v1.0.0`)

| Build Tier | Cargo Flags | Budget | **Actual Size (`v1.0.0`)** | Margin |
|---|---|---|---|---|
| **`rugor-lite`** (Zero GPU, pure CPU SIMD, 33 ops, 8-ch PBR) | `--profile release-lite --no-default-features` | `<= 700 KB` | **`603,152 B` (`589 KB`)** | **111 KB under budget** |
| **`rugor`** (Full `wgpu 31` Metal GPU Compute, 33 ops, 8-ch PBR) | `--profile release-lite --features gpu` | `<= 2.3 MiB` | **`2,188,560 B` (`2.09 MiB`)** | **220 KB under budget** |

---

## 2. 1K / 2K / 4K Multi-Channel PBR Synthesis Benchmarks (`gpu-metal`)

Every run synthesizes **all active full-resolution PBR channels** (6 core channels + `emissive`/`clearcoat` where declared), transfers them back to CPU memory, and runs the deterministic PBR audit.

| Material Preset | Channels | Nodes | DSL Tokens | **1K Warm (GPU)** | **2K Warm (GPU)** | **4K GPU Kernel** | **4K Seam MSE** | **Normal Err** | **Audit** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `brushed_titanium` | 6 | 8 | ~202 | 21.42 ms (16.90 ms) | 64.51 ms (46.93 ms) | **196.44 ms** | `0.000587` | `0.00075` | **100/100** |
| `carbon_fiber` | 6 | 8 | ~215 | 21.08 ms (14.34 ms) | 67.16 ms (44.99 ms) | **187.02 ms** | `0.049735`* | `0.00073` | **100/100** |
| `herringbone_parquet` | 6 | 12 | ~289 | 19.78 ms (15.36 ms) | 138.09 ms (66.57 ms) | **219.28 ms** | `0.000021` | `0.00067` | **100/100** |
| `hex_gold_tiles` | 6 | 16 | ~371 | 24.29 ms (19.93 ms) | 98.92 ms (77.65 ms) | **298.18 ms** | `0.000320` | `0.00070` | **100/100** |
| `rusty_steel` | 6 | 23 | ~468 | 33.04 ms (28.66 ms) | 129.70 ms (111.45 ms) | **420.52 ms** | `0.000011` | `0.00066` | **100/100** |
| `cracked_concrete` | 6 | 17 | ~353 | 33.89 ms (29.53 ms) | 138.69 ms (113.67 ms) | **448.83 ms** | `0.000185` | `0.00067` | **100/100** |
| `lacquered_carbon_emissive` | **8** | 20 | ~415 | **45.15 ms (33.80 ms)** | **227.70 ms (176.33 ms)** | **513.61 ms** | `0.045598`* | `0.00080` | **100/100** |
| `weathered_brick` | 6 | 23 | ~500 | 38.46 ms (33.05 ms) | 143.53 ms (125.93 ms) | **531.72 ms** | `0.000082` | `0.00081` | **100/100** |
| `mossy_cobblestone`† | 6 | 24 | ~463 | 85.28 ms (80.85 ms) | 221.05 ms (205.92 ms) | **840.92 ms** | `0.001467` | `0.00077` | **100/100** |
| `chipped_painted_metal`‡ | 6 | 27 | ~607 | **51.84 ms (45 ms)** | **278.09 ms (252.83 ms)** | **1,388 ms** (cold) | `0.000521` | `0.00066` | **100/100** |

*\*`carbon_fiber` and `lacquered_carbon_emissive` place a deep periodic warp-thread valley directly along `x = 0` matching all 28 interior thread valleys (`seam/interior ratio = 1.00x`, zero tiling discontinuity).*  
*†`mossy_cobblestone` runs a full 9-pass 4K Jump Flooding Euclidean Bevel + 2-pass Gaussian smoothing + 10-sample Slope Blur + 12-direction HBAO + Curvature + Moss + Water puddles.*  
*‡`chipped_painted_metal` runs 27 nodes including morphological `edge_detect`, 3-layer faceted polygon `splatter` + 2-layer flake `splatter`, 2× `dir_warp`, and 10-direction HBAO.*

### Non-Square Trim Sheet (`2048×1024`, 8-Channel Extended PBR)

| Material Preset | Dimensions | Channels | GPU Synthesis | Full Export (PNG + ORM + `.glb` + Manifest) | Audit |
|---|---|---:|---:|---:|---:|
| `lacquered_carbon_emissive` | **`2048×1024`** | **8** | **`117.44 ms`** | `530.97 ms` (11 files) | **100/100 [PASS]** |

---

## 3. Pure-CPU Multi-Core SIMD (`rugor-lite`, 589 KB)

| Material Preset | Resolution | Warm Time | Cold Time | Seam MSE | Normal Err | Audit |
|---|---|---:|---:|---:|---:|---:|
| `weathered_brick` (23 nodes) | `1024×1024` | **715.85 ms** | 726.79 ms | `0.000791` | `0.00000` | **100/100** |
| `weathered_brick` (23 nodes) | `2048×2048` | **2,661.71 ms** | 2,811.12 ms | `0.000266` | `0.00000` | **100/100** |

Speedup of `gpu-metal` over 8-core Apple M1 CPU SIMD at 2K on `weathered_brick`: **`18.5×`** (`2,661.7 ms` → `143.5 ms`).

---

## 4. Quality & CI Verification Summary (`v1.0.0`)

- `RUSTFLAGS="-D warnings" cargo clippy --all-targets -- -D warnings`: **PASS (0 warnings)**
- `RUSTFLAGS="-D warnings" cargo clippy --no-default-features --all-targets -- -D warnings`: **PASS (0 warnings)**
- `RUSTFLAGS="-D warnings" cargo test --no-default-features`: **56/56 PASS** (48 unit tests + 8 integration tests)
- `RUSTFLAGS="-D warnings" cargo test`: **56/56 PASS** (48 unit tests + 8 integration tests, including strict CPU↔GPU numerical parity `< 0.015` MAE across core + extended `emissive`/`clearcoat` + `edge_detect`/`splatter` + non-square trim sheets, with clean headless Linux CI fallback)
- `rugor eval -i examples/broken_demo.rgm --autofix`: **`15/100 [FAIL]` → 4 semantic patches → `100/100 [PASS]`**
- All 10 presets pass `100/100` PBR physical & seamlessness audit
- Live `rugor mcp` JSON-RPC 2.0 stdio verification (framed + NDJSON) across all 5 tools: **PASS**
