# Rugor Architecture (`v1.0.0`)

## 1. End-to-End Pipeline

```text
  .rgm DSL (< 650 tokens)  ──►  Lexer / Parser / DAG Topo-Sort  ──►  Semantic Patch / Formatter
  (square or WxH trim sheet)               │
                     ┌─────────────────────┴─────────────────────┐
                     ▼                                           ▼
        [GPU Backend: wgpu 31]                     [Lite Backend: CPU Multi-Core SIMD]
        Metal / Vulkan / DX12                      std::thread::scope row-banded f32
        • Unified 33-op WGSL library               • Exact mathematical parity (< 0.015 MAE)
        • Liveness-pooled f32 + f16(vec2<u32>)     • O(N) Periodic 2D Felzenszwalb EDT Bevel
        • Periodic Jump Flooding (JFA) Bevel       • Zero GPU dependency (~589 KB binary)
        • Lazy staging for emissive / clearcoat    • First-class non-square WxH buffers
                     │                                           │
                     └─────────────────────┬─────────────────────┘
                                           ▼
                         6-to-8-Channel PbrMaps (f32, W×H)
          (albedo, normal, roughness, metallic, height, ao, [emissive], [clearcoat])
                                           │
        ┌──────────────────┬───────────────┼───────────────┬──────────────────┐
        ▼                  ▼               ▼               ▼                  ▼
  PNG (8/16-bit)     OpenEXR 2.0     Khronos glTF    GGX Material Ball   Deterministic Audit
  + ORM Packed       Float32 ZIPS    2.0 `.glb`      + Clearcoat/Glow    `eval --autofix`
  + Emissive/Coat    (All Channels)  + Clearcoat Ext + 2×2 / 6–8ch Sheet + 5-Tool MCP Stdio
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
  - **Multi-Directional Bevel**: CPU runs exact $O(N)$ tripled-buffer periodic Felzenszwalb-Huttenlocher 1D parabolic EDT along X then Y; GPU runs $O(\log R)$ periodic Jump Flooding Algorithm (JFA) on ping-pong seed buffers.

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

No `serde`, `serde_json`, `clap`, `image`, `exr`, `gltf`, `rayon`, or `tokio` — custom zero-dependency JSON (`src/json.rs`), PNG/EXR/glTF `.glb` encoders (`src/export/`), thread-scoped parallelism (`std::thread::scope`), and stdio MCP server (`src/mcp.rs`) keep `rugor-lite` at **589 KB** and full GPU `rugor` at **2.09 MiB**.
