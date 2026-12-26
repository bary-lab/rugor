# Rugor Architecture

## 1. End-to-End Pipeline

```text
  .rgm DSL (< 500 tokens)  ──►  Lexer / Parser / DAG Topo-Sort  ──►  Semantic Patch / Formatter
                                           │
                     ┌─────────────────────┴─────────────────────┐
                     ▼                                           ▼
        [GPU Backend: wgpu 31]                     [Lite Backend: CPU Multi-Core SIMD]
        Metal / Vulkan / DX12                      std::thread::scope row-banded f32
        • Unified 31-op WGSL library               • Exact mathematical parity (< 0.015 MAE)
        • Liveness-pooled f32 + f16(vec2<u32>)     • O(N) Periodic 2D Felzenszwalb EDT Bevel
        • Periodic Jump Flooding (JFA) Bevel       • Zero GPU dependency (~573 KB binary)
        • Single-encoder DAG + packed RMA readback
                     │                                           │
                     └─────────────────────┬─────────────────────┘
                                           ▼
                              6-Channel PbrMaps (f32)
                     (albedo, normal, roughness, metallic, height, ao)
                                           │
        ┌──────────────────┬───────────────┼───────────────┬──────────────────┐
        ▼                  ▼               ▼               ▼                  ▼
  PNG (8/16-bit)     OpenEXR 2.0     Khronos glTF    GGX Material Ball   Deterministic Audit
  + ORM Packed       Float32 ZIPS    2.0 `.glb`      + 2×2 / 6-Ch PNG    `eval --autofix`
                                     (bary verified)                      + 5-Tool MCP Stdio
```

---

## 2. Guaranteed 4-Way Seamless Periodicity

Every procedural generator and filter in Rugor operates strictly on the flat 2-torus $\mathbb{T}^2 = [0, 1)^2$:

- **4D Torus-Mapped Simplex & FBM (`simplex`, `fbm`, `weathering`)**: Maps $(u, v) \in [0, 1)^2$ onto a flat torus embedded in $\mathbb{R}^4$:
  $$p_4(u, v) = \left(r_u \cos 2\pi u,\; r_u \sin 2\pi u,\; r_v \cos 2\pi v,\; r_v \sin 2\pi v\right)$$
  Because $\cos(2\pi(u+1)) = \cos(2\pi u)$ identically, every octave and anisotropic streak (`rust`) is mathematically $C^\infty$ continuous across tile borders at any continuous scale.
- **Periodic Lattice Generators (`perlin`, `voronoi`, `tile_gen`, `weave`, `aniso_scratch`, `shape`, `gradient`)**:
  - Integer-wrapped lattice hashing via Euclidean modulo `rem_euclid(P)`.
  - **Interlocking Herringbone**: Exact 4-state $4N \times 4N$ toroidal lattice (`k = (ix - iy).rem_euclid(4)`) giving 100% overlap-free $2:1$ interlocking tiles.
  - **Regular Hexagons**: Staggered dual-grid Voronoi half-plane edge distance across all 6 hexagonal neighbors (`min(d_horiz, d_vert, d_diag)`) yielding uniform grout lines on all 6 sides.
  - **Weave (`plain`/`twill`/`satin`/`basket`)**: Thread counts snap to pattern periods (2/4/5) with $2\pi$-periodic yarn micro-filament twist phases.
- **Periodic Filters (`dir_warp`, `slope_blur`, `bevel`, `blur`, `height_to_normal`, `height_to_ao`, `curvature`)**:
  - Every neighbor tap and bilinear lookup wraps toroidally `(x.rem_euclid(W), y.rem_euclid(H))`.
  - **Multi-Directional Bevel**: CPU runs exact $O(N)$ tripled-buffer periodic Felzenszwalb-Huttenlocher 1D parabolic EDT along X then Y; GPU runs $O(\log R)$ periodic Jump Flooding Algorithm (JFA) on ping-pong seed buffers.

---

## 3. GPU Compute Architecture (`src/gpu/`)

Designed for **sub-second 4K (`4096×4096`, 16.78M pixels)** synthesis while keeping binary size at **2.05 MiB**:

1. **Zero-Allocation Steady State**: `OnceLock<GpuContext>` compiles `shaders.wgsl` once and caches pipelines + resolution-matched storage/staging buffer pools.
2. **Packed `f16` Color Buffers (`vec2<u32>`)**: Uses standard WGSL 1.0 `pack2x16float` / `unpack2x16float` (8 bytes/px = 128 MB at 4K), halving memory bandwidth while preserving full 32-bit `f32` precision for height fields, derivatives, and EXR export.
3. **Topological Liveness Pooling**: Analyzes last-consumer step per DAG node and recycles GPU storage buffers immediately, keeping peak VRAM minimal even on 24-node graphs.
4. **Compact Readback Packing**: Packs `roughness`, `metallic`, and `ao` into a single GPU `vec2<u32>` RMA buffer before `copy_buffer_to_buffer`, then unpacks all 4 staging buffers concurrently into uninitialized `Vec::spare_capacity_mut()` across CPU cores.

---

## 4. Zero-Bloat Dependency Discipline

| Crate | Purpose | Tier |
|---|---|---|
| `miniz_oxide` (`with-alloc` only) | Zlib deflate for 8/16-bit PNG & OpenEXR ZIPS | `lite` + `gpu` |
| `wgpu` 31 (`std`, platform backend only, `wgsl`) | Metal (macOS) / Vulkan (Linux) / DX12+Vulkan (Win) Compute | `gpu` only |
| `pollster` 1.0 | Blocking async GPU adapter/device init | `gpu` only |

No `serde`, `serde_json`, `clap`, `image`, `exr`, `gltf`, `rayon`, or `tokio` — custom zero-dependency JSON parser/serializer (`src/json.rs`), PNG/EXR/glTF `.glb` encoders (`src/export/`), thread-scoped parallelism (`std::thread::scope`), and stdio MCP server (`src/mcp.rs`) keep `rugor-lite` at **573 KB** and full GPU `rugor` at **2.05 MiB**.
