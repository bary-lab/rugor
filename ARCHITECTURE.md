# Rugor Architecture (`v1.4.0`)

## 1. End-to-End Pipeline

```text
  .rgm DSL (< 650 tokens)  ──►  Lexer / Parser / DAG Topo-Sort  ──►  Semantic Patch / Formatter
  OR Raw PNG (`from-image`)                │
  (Photo-to-PBR Auto-Graph)                │
                     ┌─────────────────────┴─────────────────────┐
                     ▼                                           ▼
        [GPU Backend: wgpu 31]                     [Lite Backend: CPU Multi-Core SIMD]
        Metal / Vulkan / DX12 (up to 8K)           std::thread::scope row-banded f32
        • Unified 42-op hybrid DAG                 • Exact mathematical parity (< 0.015 MAE)
        • Liveness-pooled f32 + f16(vec2<u32>)     • O(N) Periodic 2D Felzenszwalb EDT Bevel
        • Spline Stroke + Hex Tile + Delight + JFA • Torus Union-Find Flood-Fill Suite
        • #![forbid(unsafe_code)] + 0 prod unwrap  • Zero GPU dependency (~686 KB binary)
                     │                                           │
                     └─────────────────────┬─────────────────────┘
                                           ▼
                        Up-to-10-Channel PbrMaps (f32, W×H)
     (albedo, normal, roughness, metallic, height, ao, [emissive], [clearcoat], [bent_normal], [anisotropy])
                                           │
     ┌─────────────┬──────────────┬────────┴───────┬──────────────────┬────────────────┬──────────┐
     ▼             ▼              ▼                ▼                  ▼                ▼          ▼
  PNG 8/16-bit  OpenEXR 2.0   OpenUSD .usda +  Khronos glTF 2.0   Zero-CDN HTML5    Aniso GGX  Audit +
  Unreal/Unity/ Float32 ZIPS  MaterialX .mtlx  `.glb` + Clearcoat WebGL2 Inspector  Raytracer  5-Tool MCP
  Godot Packs   (All Ch.)     (OpenPBR + USD)  Extension          (--html)
```

---

## 2. Guaranteed 4-Way Seamless Periodicity

Every procedural generator and filter in Rugor operates strictly on the flat 2-torus $\mathbb{T}^2 = [0, 1)^2$, independent of whether the output resolution is square (`1024×1024`) or a non-square trim sheet (`2048×1024`):

- **4D Torus-Mapped Simplex & FBM (`simplex`, `fbm`, `weathering`)**: Maps $(u, v) \in [0, 1)^2$ (pre-reduced modulo 1 for exact float equality at $u \in \{0, 1\}$) onto a flat torus embedded in $\mathbb{R}^4$:
  $$p_4(u, v) = \left(r_u \cos 2\pi u,\; r_u \sin 2\pi u,\; r_v \cos 2\pi v,\; r_v \sin 2\pi v\right)$$
  Every octave and anisotropic streak (`rust`) is mathematically $C^\infty$ continuous across tile borders at any continuous scale.
- **Periodic Lattice Generators (`perlin`, `voronoi`, `tile_gen`, `weave`, `aniso_scratch`, `shape`, `gradient`, `splatter`)**:
  - Integer-wrapped lattice hashing via Euclidean modulo `rem_euclid(P)`.
  - **Substance Splatter (`splatter`)**: Multi-layer periodic cell-jittered instance scatter searching the $3 \times 3$ toroidal neighborhood (`rem_euclid(N)`) so randomly rotated, scaled, and luminance-varied instances (`splat`, anisotropic faceted polygon `chip`, `flake`, `circle`, `square`, `diamond`) cross tile boundaries seamlessly with `max`, `add`, or depth-sorted `height` blending.
  - **Interlocking Herringbone**: Exact 4-state $4N \times 4N$ toroidal lattice (`k = (ix - iy).rem_euclid(4)`).
  - **Regular Hexagons**: Staggered dual-grid Voronoi half-plane edge distance across all 6 hexagonal neighbors (`min(d_horiz, d_vert, d_diag)`).
  - **Weave (`plain`/`twill`/`satin`/`basket`)**: Thread counts snap to pattern periods (2/4/5) with $2\pi$-periodic yarn micro-filament twist phases.
- **Periodic Filters (`dir_warp`, `slope_blur`, `edge_detect`, `bevel`, `blur`, `height_to_normal`, `height_to_ao`, `curvature`)**:
  - Every neighbor tap and bilinear lookup wraps toroidally `(x.rem_euclid(W), y.rem_euclid(H))`.
  - **Edge Detect (`edge_detect`)**: Multi-mode periodic edge mask extraction (`sobel` gradient magnitude, `laplacian` ridge detector, and `morph` morphological dilation-minus-erosion outline) with roundness shaping.
  - **Periodic Torus Flood Fill (`flood_fill_random`, `flood_fill_gradient`, `flood_fill_bbox`)**: Union-Find connected-component labeling with explicit periodic stitching across Left↔Right and Top↔Bottom torus boundaries (4- or 8-connected), circular-mean centroid computation ($\bar{u}, \bar{v}$ via $\operatorname{atan2}(\sum \sin, \sum \cos)$), and unwrapped shortest toroidal deltas so islands straddling tile borders receive identical random IDs, continuous tilted planar gradients, and unbroken radial/box masks with zero seam artifacts. Shared `FloodFillField` caching avoids redundant labeling across multiple `flood_fill_*` consumers in both CPU and segmented GPU DAG execution.
  - **External PNG Input (`image_input`)**: Zero-dependency pure-Rust PNG decoder (`src/export/png.rs`) supporting 8/16-bit Gray/RGB/GrayAlpha/RGBA and all 5 PNG scanline filters (None, Sub, Up, Average, Paeth) with periodic bilinear resampling and direct GPU buffer upload.
  - **Multi-Directional Warp (`multi_dir_warp`)**: Warps scalar or color maps across `2..=8` evenly-spaced angles in `avg`, `min`, `max`, or sequential `chain` mode on both CPU & WGSL GPU.
  - **Horizon Bent Normal Baker (`height_to_bent_normal`)**: Marches `directions × steps` horizon rays to integrate the average unoccluded sky direction in tangent space (OpenGL `+Y` or DirectX `-Y`), eliminating indirect specular light-leaking in Unreal Engine 5 / Unity HDRP.
  - **MaterialX v1.38 `.mtlx` Exporter (`src/export/mtlx.rs`)**: Emits zero-dependency well-formed XML with `<open_pbr_surface>`, companion `<standard_surface>`, `<displacement>`, `<surfacematerial>`, and `<tiledimage>` bindings across all active channels.
  - **Deliot & Heitz (2019) Hex-Tile Stochastic Seamless Tiling (`stochastic_tile`)**: Maps any non-seamless photographic or procedural input onto a 4-way toroidal staggered hex lattice (`py` snapped to even integers so vertical wrap shifts `vx -> vx - py/2` canonically via `div_euclid`/`rem_euclid`), keeps patch origins inside a safe interior margin so non-seamless photo borders never leak in, and applies variance-preserving barycentric blending on both CPU & WGSL GPU (`seam_mse < 0.001`).
  - **Photo Delighting & Photo-to-4K-PBR Pipeline (`delight`, `src/photo.rs`, `rugor from-image`)**: Removes uneven cast shadows and specular hotspots via multi-scale Gaussian illumination ratio normalization (`(l_wide + 0.08) / (l_blur + 0.08)`), synthesizes multi-scale height, Scharr normal, HBAO, horizon bent normal, roughness, and physically clamped albedo, and automatically runs `eval --autofix` to guarantee `100/100 [PASS]`.
  - **Periodic Procedural Spline Stroke (`spline_stroke`)**: Evaluates shortest Euclidean distance on $\mathbb{T}^2$ across 3×3 wrapped offsets for Cubic Bézier, Catmull-Rom, and Polyline curves (up to 16 control points stored directly in `GpuParams::stops`, open or closed, with integer `repeat` tiling) on both CPU & WGSL GPU.
  - **OpenUSD `#usda 1.0` Exporter (`src/export/usd.rs`)**: Zero-dependency pure-Rust ASCII USD generator emitting a UV-mapped `ShaderBall` mesh, `UsdPrimvarReader_float2`, `UsdPreviewSurface`, and `UsdUVTexture` bindings (including normal `scale=(2,2,2,1)` / `bias=(-1,-1,-1,0)` and optional `emissiveColor`, `clearcoat`, and `anisotropy`).
  - **Extended `anisotropy` Channel & 8K GPU Limit Guards**: Optional scalar `anisotropy` output across DSL, CPU/GPU lazy staging, PNG/EXR/MaterialX (`specular_roughness_anisotropy`)/OpenUSD export, and Burley anisotropic GGX specular distribution in `src/preview.rs`; `src/gpu/mod.rs` proactively validates `c_bytes` against adapter `max_storage_buffer_binding_size` and `max_buffer_size` for zero-panic 8K (`8192×8192`) execution or seamless CPU SIMD fallback.
  - **100% Memory-Safe & Zero-Panic Hardening**: `#![forbid(unsafe_code)]` enforced crate-wide in both `src/lib.rs` and `src/main.rs` (0 `unsafe` blocks, safe little-endian uniform/staging serialization and safe thread-scoped `f16` unpacking), zero `.unwrap()/.expect()` calls in production `src/`, bounded zlib inflation (`decompress_to_vec_zlib_with_limit`), and `8192×8192` / 67.1M-pixel DoS guards in `decode_png`.

---

## 3. Extended PBR Channels & Raytraced Preview

- **DSL & DAG**: `output { ... }` accepts optional `emissive` (RGB linear) and `clearcoat` (scalar intensity) channels alongside the 6 core channels. Both participate in dead-code liveness pruning (`live_nodes()`), seamlessness auditing (`audit_pbr_maps`), and `autofix_graph` (`seam_fix`).
- **glTF 2.0 `.glb` Exporter (`src/export/glb.rs`)**:
  - Embeds `emissiveTexture` + `emissiveFactor: [1, 1, 1]` when `emissive` is active.
  - Emits `"extensionsUsed": ["KHR_materials_clearcoat"]` and `KHR_materials_clearcoat` (`clearcoatFactor: 1.0`, `clearcoatRoughnessFactor: 0.08`, `clearcoatTexture`) when `clearcoat` is active.
  - Preserves non-square aspect ratios when downsampling textures to `glb_max_res`.
- **Built-in GGX Studio Raytracer (`src/preview.rs`)**:
  - Adds a physically-based **dielectric Clearcoat GGX specular lobe** (IOR 1.5, $F_0 = 0.04$, smooth normal blend over textured substrate) with energy-conserving substrate attenuation for both direct lights and studio HDRI IBL.
  - Adds HDR `emissive` radiance directly before ACES Filmic tone mapping.
  - Automatically expands the contact sheet from 3×2 (6 channels) to 4×2 (8 channels) when extended channels are present.

---

## 4. GPU Compute Architecture (`src/gpu/`)

Designed for **sub-second 4K (`4096×4096`, 16.78M pixels)** synthesis while keeping binary size at **2.09 MiB**:

1. **Zero-Allocation Steady State**: `OnceLock<GpuContext>` compiles `shaders.wgsl` once and caches pipelines + resolution-matched storage/staging buffer pools (keyed by `(w, h)` for full non-square trim-sheet support).
2. **Packed `f16` Color Buffers (`vec2<u32>`)**: Uses standard WGSL 1.0 `pack2x16float` / `unpack2x16float` (8 bytes/px = 128 MB at 4K), halving memory bandwidth while preserving full 32-bit `f32` precision for height fields, derivatives, clearcoat, and EXR export.
3. **Topological Liveness Pooling & Lazy Extended Staging**: Recycles GPU storage buffers immediately after their last consumer; staging buffers for `emissive` and `clearcoat` are allocated lazily only when a material outputs those channels (zero overhead for 6-channel graphs).
4. **Compact Readback Packing**: Packs `roughness`, `metallic`, and `ao` into a single GPU `vec2<u32>` RMA buffer before `copy_buffer_to_buffer`, then unpacks staging buffers concurrently across CPU cores.

---

## 5. Zero-Bloat Dependency Discipline

| Crate | Purpose | Tier |
|---|---|---|
| `miniz_oxide` (`with-alloc` only) | Zlib deflate for 8/16-bit PNG & OpenEXR ZIPS | `lite` + `gpu` |
| `wgpu` 31 (`std`, platform backend only, `wgsl`) | Metal (macOS) / Vulkan (Linux) / DX12+Vulkan (Win) Compute | `gpu` only |
| `pollster` 1.0 | Blocking async GPU adapter/device init | `gpu` only |

No `serde`, `serde_json`, `clap`, `image`, `exr`, `gltf`, `rayon`, or `tokio` — custom zero-dependency JSON (`src/json.rs`), PNG encoder/decoder, OpenEXR/OpenUSD/MaterialX/glTF `.glb`/HTML5 inspector (`src/export/`), thread-scoped parallelism (`std::thread::scope`), and stdio MCP server (`src/mcp.rs`) keep `rugor-lite` at **686 KB** and full GPU `rugor` at **2.20 MiB**.
