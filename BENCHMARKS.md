# Rugor Benchmarks & Verification Report

> **Hardware**: Apple M1 (8-Core CPU, 8-Core GPU, Metal 4, 16 GB Unified Memory)  
> **Toolchain**: `rustc 1.97.1` / `cargo 1.97.1`, macOS ARM64  
> **Profile**: `release-lite` (`opt-level="z"`, `lto="fat"`, `codegen-units=1`, `strip="symbols"`, `panic="abort"`)

---

## 1. Dual-Tier Binary Size Gate

| Build Tier | Cargo Flags | Budget | **Actual Size** | Margin |
|---|---|---|---|---|
| **`rugor-lite`** (Zero GPU, pure CPU SIMD) | `--profile release-lite --no-default-features` | `<= 1.2 MB` | **`586,448 B` (`573 KB`)** | **2.1× under budget** |
| **`rugor`** (Full `wgpu 31` Metal GPU Compute) | `--profile release-lite --features gpu` | `<= 4.5 MB` | **`2,155,328 B` (`2.05 MiB`)** | **2.2× under budget** |

---

## 2. 1K / 2K / 4K 6-Channel PBR Synthesis Benchmarks (`gpu-metal`)

Every run synthesizes **all 6 full-resolution PBR channels** (`albedo`, `normal`, `roughness`, `metallic`, `height`, `ao`), transfers them back to CPU memory, and runs the deterministic PBR audit.

| Material Preset | Nodes | DSL Tokens | **1K Warm (GPU)** | **2K Warm (GPU)** | **4K GPU Kernel** | **4K Total Warm** | **4K Seam MSE** | **Normal Err** | **Audit** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `brushed_titanium` | 8 | ~202 | 21.42 ms (16.90 ms) | 64.51 ms (46.93 ms) | **196.44 ms** | 264.02 ms | `0.000587` | `0.00075` | **100/100** |
| `carbon_fiber` | 8 | ~215 | 21.08 ms (14.34 ms) | 67.16 ms (44.99 ms) | **187.02 ms** | 279.88 ms | `0.049735`* | `0.00073` | **100/100** |
| `herringbone_parquet` | 12 | ~289 | 19.78 ms (15.36 ms) | 138.09 ms (66.57 ms) | **219.28 ms** | 289.29 ms | `0.000021` | `0.00067` | **100/100** |
| `hex_gold_tiles` | 16 | ~371 | 24.29 ms (19.93 ms) | 98.92 ms (77.65 ms) | **298.18 ms** | 388.07 ms | `0.000320` | `0.00070` | **100/100** |
| `rusty_steel` | 23 | ~468 | 33.04 ms (28.66 ms) | 129.70 ms (111.45 ms) | **420.52 ms** | 497.37 ms | `0.000011` | `0.00066` | **100/100** |
| `cracked_concrete` | 17 | ~353 | 33.89 ms (29.53 ms) | 138.69 ms (113.67 ms) | **448.83 ms** | 533.96 ms | `0.000185` | `0.00067` | **100/100** |
| `weathered_brick` | 23 | ~500 | 38.46 ms (33.05 ms) | 143.53 ms (125.93 ms) | **531.72 ms** | 617.69 ms | `0.000082` | `0.00081` | **100/100** |
| `mossy_cobblestone`† | 24 | ~463 | 85.28 ms (80.85 ms) | 221.05 ms (205.92 ms) | **840.92 ms** | 904.82 ms | `0.001467` | `0.00077` | **100/100** |

*\*`carbon_fiber` places a deep periodic warp-thread valley directly along `x = 0` matching all 28 interior thread valleys (`seam/interior ratio ≈ 1.00x`, zero tiling discontinuity).*  
*†`mossy_cobblestone` runs a full 9-pass 4K Jump Flooding Euclidean Bevel + 2-pass Gaussian smoothing + 10-sample Slope Blur + 12-direction HBAO + Curvature + Moss + Water puddles.*

---

## 3. Pure-CPU Multi-Core SIMD (`rugor-lite`, 573 KB)

| Material Preset | Resolution | Warm Time | Cold Time | Seam MSE | Normal Err | Audit |
|---|---|---:|---:|---:|---:|---:|
| `weathered_brick` (23 nodes) | `1024×1024` | **715.85 ms** | 726.79 ms | `0.000791` | `0.00000` | **100/100** |
| `weathered_brick` (23 nodes) | `2048×2048` | **2,661.71 ms** | 2,811.12 ms | `0.000266` | `0.00000` | **100/100** |

Speedup of `gpu-metal` over 8-core Apple M1 CPU SIMD at 2K on `weathered_brick`: **`18.5×`** (`2,661.7 ms` → `143.5 ms`).

---

## 4. Cross-Repo Khronos glTF 2.0 Verification (`bary-core`)

All 8 exported `*_sphere.glb` material spheres (64×32 UV sphere, 4,096 triangles, analytic `POSITION` / `NORMAL` / `TANGENT` / `TEXCOORD_0`, embedded sRGB `baseColor`, OpenGL `+Y` `normal`, and shared `ORM` PNGs) were parsed and verified directly by `bary-core::gltf::parse_glb`:

```text
bary-core VERIFIED weathered_brick      (4072436 B): prims=1, mats=1, imgs=3, nodes=1, verts=30030, tris=4096
bary-core VERIFIED rusty_steel          (3948032 B): prims=1, mats=1, imgs=3, nodes=1, verts=30030, tris=4096
bary-core VERIFIED carbon_fiber         (4818388 B): prims=1, mats=1, imgs=3, nodes=1, verts=30030, tris=4096
bary-core VERIFIED mossy_cobblestone    (4300084 B): prims=1, mats=1, imgs=3, nodes=1, verts=30030, tris=4096
bary-core VERIFIED herringbone_parquet  (1620396 B): prims=1, mats=1, imgs=3, nodes=1, verts=30030, tris=4096
bary-core VERIFIED hex_gold_tiles       (3062048 B): prims=1, mats=1, imgs=3, nodes=1, verts=30030, tris=4096
bary-core VERIFIED brushed_titanium     (3990420 B): prims=1, mats=1, imgs=3, nodes=1, verts=30030, tris=4096
bary-core VERIFIED cracked_concrete     (4040332 B): prims=1, mats=1, imgs=3, nodes=1, verts=30030, tris=4096
ALL 8 RUGOR .GLB MATERIAL SPHERES PASSED BARY-CORE KHRONOS GLTF 2.0 VERIFICATION!
```

---

## 5. Quality & CI Verification Summary

- `cargo clippy --no-default-features --all-targets -- -D warnings`: **PASS (0 warnings)**
- `cargo clippy --features gpu --all-targets -- -D warnings`: **PASS (0 warnings)**
- `cargo test --no-default-features`: **7/7 PASS**
- `cargo test --features gpu`: **7/7 PASS** (including strict CPU↔GPU numerical parity `< 0.015` MAE across presets)
- `rugor eval -i examples/broken_demo.rgm --autofix`: **`15/100 [FAIL]` → 4 semantic patches → `100/100 [PASS]`**
- Live `rugor mcp` JSON-RPC 2.0 stdio smoke test across all 5 tools: **PASS**
