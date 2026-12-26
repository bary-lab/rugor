# Rugor

> **AI-Native Pure-Rust GPU Procedural 4K PBR Material Node Engine**
> Replace multi-gigabyte, subscription-locked Adobe Substance 3D Designer with a **2.05 MiB** (`wgpu` Metal/Vulkan/DX12) / **573 KB** (`lite` CPU SIMD) zero-bloat Rust binary — generating 100% seamless 4K 6-channel PBR maps in hundreds of milliseconds, backed by a `< 500`-token declarative DSL, deterministic `eval --autofix` physical auditing, Khronos glTF 2.0 `.glb` export, built-in Cook-Torrance GGX raytraced material balls, and a Slim 5-tool MCP server.

---

## Key Highlights & Verified Metrics (Apple M1, 8-Core GPU / 8-Core CPU)

| Capability | Target | **Measured (`rugor v0.1.0`)** |
|---|---|---|
| **`lite` Binary (`release-lite`, zero GPU, multi-core CPU SIMD)** | `<= 1.2 MB` | **`573 KB`** (`586,448 bytes`) |
| **Full GPU Binary (`release-lite`, `wgpu 31` Metal/Vulkan/DX12)** | `<= 4.5 MB` | **`2.05 MiB`** (`2,155,328 bytes`) |
| **4K (`4096×4096`) 6-Ch PBR GPU Compute (warm)** | Hundred-ms class | **`187 – 531 ms` GPU** (`264 – 617 ms` incl. 448 MB CPU readback) |
| **Declarative `.rgm` DSL Token Footprint** | `< 1,000` tokens | **`202 – 500` tokens** across all 8 AAA presets |
| **Seamlessness & PBR Physical Audit** | Automated | **`100/100`** on all 8 presets (`seam_mse` as low as `0.000011`, `normal_len_err < 0.00085`) |
| **Khronos glTF 2.0 `.glb` Compatibility** | Blender & `bary` | **8/8 `.glb` spheres verified** directly by `bary-core::gltf::parse_glb` |
| **MCP Integration** | Slim 5-tool stdio | `rugor_describe`, `rugor_generate`, `rugor_eval`, `rugor_preview`, `rugor_patch` |

---

## Visual Showcase (Rendered Directly by Rugor's Built-In GGX Raytracer)

| Weathered Mossy Brick | Rusty Bolted Steel | Aerospace 2×2 Carbon Fiber |
| :---: | :---: | :---: |
| ![weathered_brick](./examples/showcase/weathered_brick_ball.png) | ![rusty_steel](./examples/showcase/rusty_steel_ball.png) | ![carbon_fiber](./examples/showcase/carbon_fiber_ball.png) |
| **Mossy Wet Cobblestone** | **Herringbone Oak Parquet** | **Beveled Gold & Slate Hex** |
| ![mossy_cobblestone](./examples/showcase/mossy_cobblestone_ball.png) | ![herringbone_parquet](./examples/showcase/herringbone_parquet_ball.png) | ![hex_gold_tiles](./examples/showcase/hex_gold_tiles_ball.png) |
| **CNC Brushed Titanium** | **Spalled Cracked Concrete** | **2×2 Seamless Hex Proof** |
| ![brushed_titanium](./examples/showcase/brushed_titanium_ball.png) | ![cracked_concrete](./examples/showcase/cracked_concrete_ball.png) | ![hex_tiled](./examples/showcase/hex_gold_tiles_tiled2x2.png) |

---

## Quick Start

### 1. Build Both Compact Tiers

```bash
# Full GPU Compute edition (wgpu Metal/Vulkan/DX12) -> ~2.05 MiB
cargo build --profile release-lite --features gpu

# Zero-GPU pure-CPU multi-core SIMD lite edition -> ~573 KB
cargo build --profile release-lite --no-default-features
```

### 2. Generate 4K 6-Channel PBR Maps + ORM + OpenEXR + glTF 2.0 `.glb`

```bash
./target/release-lite/rugor generate --preset weathered_brick -r 4096 -o ./out/brick --exr --preview
```

Outputs:
- `*_albedo.png` (sRGB), `*_normal.png` (OpenGL `+Y` or DirectX `-Y`), `*_roughness.png`, `*_metallic.png`, `*_height.png` (**16-bit**), `*_ao.png`, `*_orm.png` (R=AO, G=Roughness, B=Metallic)
- `*_albedo.exr`, `*_normal.exr`, `*_height.exr`, `*_roughness.exr`, `*_metallic.exr`, `*_ao.exr` (OpenEXR 2.0 float32 ZIPS scanline)
- `*_sphere.glb` (Khronos glTF 2.0 UV-mapped shader ball with analytic `TANGENT` and embedded PBR maps)
- `*_manifest.json` (resolution, backend, timings, exported file manifest)

### 3. Render Raytraced Studio Material Ball + 2×2 Seam Sheet + 6-Channel Contact Sheet

```bash
./target/release-lite/rugor preview --preset hex_gold_tiles -r 1024 --size 512 -o ./out/preview
```

### 4. Deterministic PBR Physics & Seamlessness Audit (`eval --autofix`)

```bash
./target/release-lite/rugor eval -i examples/broken_demo.rgm --autofix --write-fixed ./out/fixed.rgm
```

Catches and repairs in one deterministic pass (`15/100 [FAIL] -> 100/100 [PASS]`):
- **4-Way Seamlessness**: Wrap boundary MSE & outlier ratio across all 6 channels (`SEAM_DISCONTINUITY` → `seam_fix`)
- **Tangent-Space Normal Validity**: Unit length `| ||n|| - 1 | < 0.04` & positive tangent hemisphere `nz > 0` (`NORMAL_NON_UNIT` / `NORMAL_INVERTED_Z` → `normal_normalize`)
- **PBR Albedo Luminance Calibration**: Dielectric reflectance `[0.018..0.88]` linear & conductor F0 `>= 0.42` (`ALBEDO_*` → `pbr_clamp`)
- **GGX Roughness & AO Floors**: Roughness `>= 0.04` to prevent GGX specular fireflies, AO `>= 0.04` (`ROUGHNESS_BELOW_GGX_FLOOR` / `AO_CRUSHED_ZERO` → `math(clamp)`)

### 5. Compact `.rgm` Declarative Material DSL (`< 500` tokens)

```rgm
material "carbon_fiber" {
  res: 1024
  normal_format: opengl
  seed: 7

  weave_h = weave(pattern=twill, threads_x=28, threads_y=28, width=0.9, arch=0.72, twist=0.24, gap=0.03)
  micro = fbm(mode=simplex, scale=48, octaves=3, gain=0.45)
  height = blend(a=weave_h, b=micro, mode=overlay, opacity=0.06)
  normal = height_to_normal(src=height, strength=3.4, kernel=scharr)
  ao = height_to_ao(src=height, radius=0.016, directions=8, steps=6, strength=1.1)
  albedo = color_ramp(src=weave_h, stops=[0:#2b2d30, 0.35:#36393e, 0.72:#4a4f57, 1:#5e646e])
  roughness = levels(src=weave_h, in_low=0.1, in_high=0.95, out_low=0.38, out_high=0.16)
  metallic = levels(src=weave_h, in_low=0.3, in_high=0.95, out_low=0.05, out_high=0.22)

  output {
    albedo: albedo
    normal: normal
    roughness: roughness
    metallic: metallic
    height: height
    ao: ao
  }
}
```

### 6. Slim 5-Tool MCP Stdio Server (Claude, Cursor, Windsurf, Antigravity)

```bash
./target/release-lite/rugor mcp
```

Supports both LSP `Content-Length` framing and NDJSON JSON-RPC 2.0 over stdio:
1. `rugor_describe` — Inspect all 31 procedural node ops, parameters, backend status, and 8 built-in presets
2. `rugor_generate` — Synthesize 6-channel PBR maps & `.glb` / EXR at 512..4096
3. `rugor_eval` — Audit seamlessness & PBR physics, with `autofix: true` DSL repair
4. `rugor_preview` — Render raytraced studio material ball, 2×2 tiled sheet, and 6-channel contact sheet
5. `rugor_patch` — Semantically patch `<node>.<param>`, `seed`, or `res` without regenerating the full graph

---

## Documentation

- [Competitor Analysis](./COMPETITOR_ANALYSIS.md) — Teardown of Substance 3D Designer, Material Maker, Blender Baking, `substance-designer-mcp`, TextureLab, and Rust PBR projects
- [Architecture](./ARCHITECTURE.md) — Node DAG compiler, 4D torus periodicity, GPU JFA Bevel & liveness buffer pooling, CPU↔GPU parity, and export pipeline
- [Benchmarks](./BENCHMARKS.md) — Verified 1K/2K/4K Metal GPU & CPU SIMD timings, binary sizes, audit scores, and `bary` `.glb` verification
- [Iteration Log](./ITERATION_LOG.md) — Autonomous research, implementation, visual inspection, and optimization record

## License

Dual-licensed under MIT or Apache-2.0.
