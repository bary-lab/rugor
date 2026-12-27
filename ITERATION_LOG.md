# Rugor Autonomous Engineering Iteration Log

## Iteration 0 — Research, Naming & Project Bootstrap (2026-12-27)
- Completed live competitor research across Adobe Substance 3D Designer, Material Maker, Blender Shader Nodes, `substance-designer-mcp`, TextureLab, and Rust PBR projects (`Texelith` / `Surface Labs`, `noise-rs`).
- Verified zero-collision 5-letter project name **`rugor`** (crates.io HTTP 404, GitHub exact repo matches = 0).
- Created `COMPETITOR_ANALYSIS.md`, `Cargo.toml` (dual-tier `lite` / `gpu` + `release-lite` size profile), `LICENSE`, `.gitignore`, and initialized local git repo on `main`.

## Iteration 1 — Core Math, `.rgm` DSL & CPU Multi-Core SIMD Node Kernel
- Implemented zero-dependency RFC 8259 JSON (`src/json.rs`), seamless periodic image buffers (`src/image.rs`), and compact `< 500`-token declarative `.rgm` DSL parser/formatter/semantic patcher (`src/dsl.rs`).
- Built full 31-op Substance-grade periodic node library on CPU (`src/cpu/`): Perlin, 4D Torus Simplex, FBM (perlin/simplex/ridged/billow + warp), periodic Voronoi (F1/F2/F2-F1/cell_id/smooth_f1), Tile Generator (brick/herringbone/hex/scales/grid + random height/rot/scale/damage), Weave (plain/twill/satin/basket), Anisotropic Scratch (linear/concentric/crosshatch), Gradient, Shape SDF, Directional Warp, Slope Blur, Histogram Scan/Range, Levels, Cubic Hermite Curve, exact $O(N)$ periodic 2D Euclidean Bevel, separable Gaussian Blur, Sobel/Scharr Height-to-Normal (+Y/-Y), Multi-Directional HBAO, Curvature, Weathering (moss/rust/water/dust), 10-mode Blend (incl. `height_blend`), Color Ramp, Transform, Math, and audit repair ops.
- Authored 8 built-in AAA material presets (`src/presets.rs`).

## Iteration 2 — `wgpu 31` GPU Compute Backend, Exporters, GGX Raytracer, `eval --autofix` & 5-Tool MCP
- Built unified WGSL compute shader library (`src/gpu/shaders.wgsl`) + `wgpu 31` DAG runner (`src/gpu/mod.rs`) with `OnceLock<GpuContext>`, liveness-pooled `f32` + packed `f16` (`vec2<u32>`) GPU buffers, periodic Jump Flooding Algorithm (JFA) Bevel, and compact RMA readback.
- Caught and resolved WGSL reserved keywords (`half`, `patch`, `target`), dummy storage RO/RW aliasing, and `shape` smoothstep argument order via strict CPU↔GPU numerical parity testing (`< 0.015` MAE).
- Implemented zero-bloat 8/16-bit PNG (`src/export/png.rs`), OpenEXR 2.0 float32 ZIPS (`src/export/exr.rs`), Khronos glTF 2.0 `.glb` material sphere (`src/export/glb.rs`), Cook-Torrance GGX studio raytracer (`src/preview.rs`), deterministic PBR audit + `--autofix` (`src/audit.rs`), and Slim 5-tool MCP stdio server (`src/mcp.rs`).

## Iteration 3 — Performance Engineering, Visual Self-Review & Cross-Repo Verification
- Fixed subtle vertical seam in `rust` weathering streaks by switching to anisotropic 4D torus radii (`ru=12/TAU, rv=3/TAU`) and fixed `weave` micro-fiber phase period (`3.0 -> TAU`).
- Added persistent GPU buffer pool caching, uninitialized parallel `f16` readback unpacking, and fast central-difference `slope_blur` — bringing 4K 6-channel Metal GPU synthesis down to **187–531 ms** across core presets (**18.5×** faster than 8-core CPU SIMD).
- Visually inspected all 8 raytraced studio material balls & 2×2 tiled sheets: upgraded camera framing, fixed 1:1 conformal sphere UVs (`u*2, v*1`), upgraded POM to 12 steps with linear refinement, fixed missing `d_vert` edge in 6-sided Voronoi hexagons (dropping `hex_gold_tiles` 4K seam MSE **367×** from `0.1176` to `0.000320`), and enriched moss/rust weathering contrast.
- Verified **all 8 `.glb` spheres** directly with `bary-core::gltf::parse_glb` (`0` errors), verified dual-tier binary sizes (`rugor-lite = 573 KB`, `rugor GPU = 2.05 MiB`), achieved zero Clippy warnings (`-D warnings`) on both tiers, and passed all integration & live CLI/MCP checks.

## Iteration 4 — `v1.0.0` Production Release: Extended PBR, Substance Nodes, Trim Sheets, 48 Unit Tests & Bilingual Docs
- **CI & Lint Hardening**: Removed redundant `homepage` field in `Cargo.toml` (`cargo::redundant_homepage`), fixed `test_cpu_gpu_parity` to gracefully handle headless Linux CI without hardware Vulkan adapters while preserving strict Metal/GPU parity & CPU fallback determinism, and eliminated `needless_range_loop` idioms across `src/cpu/filters.rs`, `src/export/png.rs`, and `src/gpu/mod.rs`.
- **Extended PBR Channels (`emissive` & `clearcoat`)**: Added optional RGB `emissive` and scalar `clearcoat` outputs end-to-end across `.rgm` DSL, CPU & GPU evaluators (with lazy zero-overhead GPU staging buffers), PNG/OpenEXR exporters, Khronos glTF 2.0 `.glb` (`emissiveTexture` + `KHR_materials_clearcoat` extension), deterministic seamlessness audit + autofix, and the built-in Cook-Torrance GGX raytracer (dielectric clearcoat specular lobe IOR 1.5 + HDR emissive glow + 4×2 8-channel contact sheet).
- **New Substance-Grade Periodic Nodes (CPU + WGSL GPU parity)**:
  - `edge_detect` (`sobel` / `laplacian` / `morph` morphological edge mask extraction with roundness control).
  - `splatter` (periodic multi-layer cell-jittered scatter with randomized rotation/scale/luminance, 6 patterns including anisotropic faceted polygon `chip` SDFs, and `max` / `add` / depth-sorted `height` blending).
- **Non-Square Trim Sheets**: Full `W×H` support via `res: 2048x1024`, `width:`/`height:` headers, CLI `-r 2048x1024` / `--width` / `--height`, MCP `width`/`height` arguments, aspect-preserving `.glb` downsampling, and non-square `AuditReport` metrics (`117.44 ms` GPU for `2048×1024` 8-channel `lacquered_carbon_emissive`).
- **2 New Flagship Presets (Total = 10)**: Authored `lacquered_carbon_emissive` (clearcoat + emissive + weave) and `chipped_painted_metal` (`edge_detect` + faceted `splatter` + enamel/steel weathering), visually inspected & refined both renders (upgrading `splatter` `chip` to true anisotropic 4–6-sided polygon SDFs and tightening paint-to-metal F0 transition), both achieving **100/100 [PASS]**.
- **Comprehensive Unit Test Suite**: Added **48 unit tests** across `dsl`, `json`, `cpu/noise`, `cpu/patterns`, `cpu/filters`, `audit`, `export/png`, `export/exr`, `export/glb`, and `mcp` (plus 8 integration tests = **56/56 PASS** on both `lite` and `gpu`), and fixed UV modulo wrap precision in `torus_simplex_2d` and `eval_splatter` caught by the new unit tests.
- **Bilingual Documentation & Final Budgets**: Published complete Chinese documentation (`README.zh-CN.md`), updated `README.md`, `ARCHITECTURE.md`, `BENCHMARKS.md`, and verified final `release-lite` sizes (`rugor-lite = 589 KB <= 700 KB`, `rugor GPU = 2.09 MiB <= 2.3 MiB`).
