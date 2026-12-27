# Rugor

> **AI-Native Pure-Rust GPU Procedural 4K PBR Material Node Engine**
>
> **English** | **[简体中文](./README.zh-CN.md)**
>
> Replace multi-gigabyte, subscription-locked Adobe Substance 3D Designer with a **2.09 MiB** (`wgpu` Metal/Vulkan/DX12) / **589 KB** (`lite` CPU SIMD) zero-bloat Rust binary — generating 100% seamless 4K **6-to-8-channel PBR maps** (including `emissive` & `clearcoat`, plus non-square trim sheets like `2048x1024`) in hundreds of milliseconds, backed by a compact declarative `.rgm` DSL, deterministic `eval --autofix` physical auditing, Khronos glTF 2.0 `.glb` export (`emissiveTexture` + `KHR_materials_clearcoat`), built-in Cook-Torrance GGX raytraced material balls, and a Slim 5-tool MCP server.

---

## Key Highlights & Verified Metrics (`v1.0.0` — Apple M1, 8-Core GPU / 8-Core CPU)

| Capability | Target | **Measured (`rugor v1.0.0`)** |
|---|---|---|
| **`lite` Binary (`release-lite`, zero GPU, multi-core CPU SIMD)** | `<= 700 KB` | **`589 KB`** (`603,152 bytes`) |
| **Full GPU Binary (`release-lite`, `wgpu 31` Metal/Vulkan/DX12)** | `<= 2.3 MiB` | **`2.09 MiB`** (`2,188,560 bytes`) |
| **4K (`4096×4096`) Multi-Channel PBR GPU Compute (warm)** | Sub-second class | **`187 – 531 ms` GPU** (`513 ms` for 8-ch `lacquered_carbon_emissive`) |
| **Non-Square Trim Sheet (`2048×1024` 8-Channel PBR)** | End-to-end | **`117.44 ms` GPU** (`100/100 PASS`, PNG/EXR/`.glb`) |
| **Substance-Grade Procedural Ops (CPU↔GPU `< 0.015` MAE)** | 30+ periodic ops | **33 ops** (incl. `edge_detect`, `splatter`, `slope_blur`, JFA `bevel`, HBAO, `weathering`) |
| **Declarative `.rgm` DSL Token Footprint** | `< 1,000` tokens | **`202 – 607` tokens** across all 10 AAA presets |
| **Automated Test Coverage (`RUSTFLAGS="-D warnings"`)** | Hardened `v1.0.0` | **56/56 PASS** (48 unit tests + 8 integration tests, 0 Clippy warnings on both tiers) |
| **Seamlessness & PBR Physical Audit** | Automated | **`100/100`** on all 10 presets (core 6-ch + extended `emissive` & `clearcoat`) |
| **Khronos glTF 2.0 `.glb` Compatibility** | Standard + Extensions | `baseColor`, OpenGL `+Y` `normal`, `ORM`, `emissiveTexture`, `KHR_materials_clearcoat` |
| **MCP Integration** | Slim 5-tool stdio | `rugor_describe`, `rugor_generate`, `rugor_eval`, `rugor_preview`, `rugor_patch` |

---

## Visual Showcase (Rendered Directly by Rugor's Built-In GGX Raytracer)

| Lacquered Emissive Carbon (`clearcoat` + `emissive`) | Chipped Painted Metal (`edge_detect` + `splatter`) | Weathered Mossy Brick |
| :---: | :---: | :---: |
| ![lacquered_carbon_emissive](./examples/showcase/lacquered_carbon_emissive_ball.png) | ![chipped_painted_metal](./examples/showcase/chipped_painted_metal_ball.png) | ![weathered_brick](./examples/showcase/weathered_brick_ball.png) |
| **Rusty Bolted Steel** | **Aerospace 2×2 Carbon Fiber** | **Mossy Wet Cobblestone** |
| ![rusty_steel](./examples/showcase/rusty_steel_ball.png) | ![carbon_fiber](./examples/showcase/carbon_fiber_ball.png) | ![mossy_cobblestone](./examples/showcase/mossy_cobblestone_ball.png) |
| **Herringbone Oak Parquet** | **Beveled Gold & Slate Hex** | **CNC Brushed Titanium** |
| ![herringbone_parquet](./examples/showcase/herringbone_parquet_ball.png) | ![hex_gold_tiles](./examples/showcase/hex_gold_tiles_ball.png) | ![brushed_titanium](./examples/showcase/brushed_titanium_ball.png) |
| **Spalled Cracked Concrete** | **8-Channel Contact Sheet (Incl. Emissive & Clearcoat)** | **2×2 Seamless Hex Proof** |
| ![cracked_concrete](./examples/showcase/cracked_concrete_ball.png) | ![lacquered_contact](./examples/showcase/lacquered_carbon_emissive_contact.png) | ![hex_tiled](./examples/showcase/hex_gold_tiles_tiled2x2.png) |

---

## Quick Start

### 1. Build Both Compact Tiers

```bash
# Full GPU Compute edition (wgpu Metal/Vulkan/DX12) -> ~2.09 MiB
cargo build --profile release-lite --features gpu

# Zero-GPU pure-CPU multi-core SIMD lite edition -> ~589 KB
cargo build --profile release-lite --no-default-features
```

### 2. Generate 4K PBR Maps or Non-Square Trim Sheets (+ ORM, OpenEXR, glTF `.glb`)

```bash
# 4K square 6-channel PBR + lossless float32 OpenEXR + raytraced sphere preview
./target/release-lite/rugor generate --preset weathered_brick -r 4096 -o ./out/brick --exr --preview

# 8-channel extended PBR (emissive + clearcoat) at non-square 2048x1024 trim-sheet resolution
./target/release-lite/rugor generate --preset lacquered_carbon_emissive -r 2048x1024 -o ./out/carbon_trim --exr
# Or with explicit --width / --height flags:
./target/release-lite/rugor generate --preset chipped_painted_metal --width 2048 --height 1024 -o ./out/metal_trim
```

Outputs:
- `*_albedo.png` (sRGB), `*_normal.png` (OpenGL `+Y` or DirectX `-Y`), `*_roughness.png`, `*_metallic.png`, `*_height.png` (**16-bit**), `*_ao.png`, `*_orm.png` (R=AO, G=Roughness, B=Metallic)
- Optional extended channels (auto-exported when declared in `output { ... }`): `*_emissive.png` (sRGB), `*_clearcoat.png` (8-bit grayscale)
- `*_*.exr` (OpenEXR 2.0 float32 ZIPS scanline across all active channels when `--exr` is set)
- `*_sphere.glb` (Khronos glTF 2.0 UV-mapped shader ball with analytic `TANGENT`, embedded PBR maps, `emissiveTexture`, and `KHR_materials_clearcoat`)
- `*_manifest.json` (dimensions, extended channel flags, backend, timings, exported file manifest)

### 3. Render Raytraced Studio Material Ball + 2×2 Seam Sheet + 6/8-Channel Contact Sheet

```bash
./target/release-lite/rugor preview --preset lacquered_carbon_emissive -r 1024 --size 512 -o ./out/preview
```

Includes 12-step refined Parallax Occlusion Mapping (POM), 3-softbox studio HDRI IBL, dielectric clearcoat GGX specular lobe (IOR 1.5), HDR emissive glow, and ACES Filmic tone mapping.

### 4. Deterministic PBR Physics & Seamlessness Audit (`eval --autofix`)

```bash
./target/release-lite/rugor eval -i examples/broken_demo.rgm --autofix --write-fixed ./out/fixed.rgm
```

Catches and repairs in one deterministic pass (`15/100 [FAIL] -> 100/100 [PASS]`):
- **4-Way Seamlessness**: Wrap boundary MSE & outlier ratio across all 6–8 active channels (`SEAM_DISCONTINUITY` → `seam_fix`)
- **Tangent-Space Normal Validity**: Unit length `| ||n|| - 1 | < 0.04` & positive tangent hemisphere `nz > 0` (`NORMAL_NON_UNIT` / `NORMAL_INVERTED_Z` → `normal_normalize`)
- **PBR Albedo Luminance Calibration**: Dielectric reflectance `[0.018..0.88]` linear & conductor F0 `>= 0.42` (`ALBEDO_*` → `pbr_clamp`)
- **GGX Roughness & AO Floors**: Roughness `>= 0.04` to prevent GGX specular fireflies, AO `>= 0.04` (`ROUGHNESS_BELOW_GGX_FLOOR` / `AO_CRUSHED_ZERO` → `math(clamp)`)

### 5. Compact `.rgm` Declarative Material DSL (Extended Channels & Non-Square Trim Sheets)

```rgm
material "lacquered_carbon_emissive" {
  res: 2048x1024
  normal_format: opengl
  seed: 901

  weave_h = weave(pattern=twill, threads_x=28, threads_y=28, width=0.9, arch=0.72, twist=0.22, gap=0.03)
  cells = tile_gen(pattern=hex, tiles_x=4, tiles_y=6, mortar=0.045, bevel=0.04, rand_height=0.0)
  grooves = histogram_scan(src=cells, position=0.24, contrast=0.88, invert=1)
  pulse = fbm(mode=simplex, scale=5, octaves=3, gain=0.5, seed=17)
  em_mask = blend(a=grooves, b=pulse, mode=mul, opacity=0.95)
  em_core = levels(src=em_mask, in_low=0.18, in_high=0.72, out_low=0.0, out_high=1.0)
  height = blend(a=weave_h, b=grooves, mode=sub, opacity=0.52)
  normal = height_to_normal(src=height, strength=3.6, kernel=scharr)
  ao = height_to_ao(src=height, radius=0.02, directions=8, steps=6, strength=1.1)
  carbon_col = color_ramp(src=weave_h, stops=[0:#2c2f35, 0.4:#3b3f47, 0.78:#4e545f, 1:#626a77])
  channel_col = color(#283742)
  albedo = blend(a=carbon_col, b=channel_col, mask=grooves, mode=mix)
  rough_c = levels(src=weave_h, in_low=0.1, in_high=0.95, out_low=0.34, out_high=0.18)
  rough_g = constant(0.22)
  roughness = blend(a=rough_c, b=rough_g, mask=grooves, mode=mix)
  metallic = levels(src=weave_h, in_low=0.3, in_high=0.95, out_low=0.08, out_high=0.24)
  emissive = color_ramp(src=em_core, stops=[0:#000000, 0.25:#043852, 0.65:#00b8e6, 1:#8cf6ff])
  cc_body = constant(0.95)
  cc_groove = constant(0.15)
  clearcoat = blend(a=cc_body, b=cc_groove, mask=grooves, mode=mix)

  output {
    albedo: albedo
    normal: normal
    roughness: roughness
    metallic: metallic
    height: height
    ao: ao
    emissive: emissive
    clearcoat: clearcoat
  }
}
```

### 6. Slim 5-Tool MCP Stdio Server (Claude, Cursor, Windsurf, Antigravity)

```bash
./target/release-lite/rugor mcp
```

Supports both LSP `Content-Length` framing and NDJSON JSON-RPC 2.0 over stdio:
1. `rugor_describe` — Inspect all 33 procedural node ops, parameters, backend status, and 10 built-in presets
2. `rugor_generate` — Synthesize 6-to-8-channel PBR maps & `.glb` / EXR at square or non-square `width`/`height` (`64..8192`)
3. `rugor_eval` — Audit seamlessness & PBR physics, with `autofix: true` DSL repair
4. `rugor_preview` — Render raytraced studio material ball (with clearcoat & emissive), 2×2 tiled sheet, and 6/8-channel contact sheet
5. `rugor_patch` — Semantically patch `<node>.<param>`, `res`, `width`/`height`, `seed`, or `output.*` without regenerating the full graph

---

## Documentation

- [中文文档 (`README.zh-CN.md`)](./README.zh-CN.md) — 完整简体中文使用指南与示例
- [Competitor Analysis](./COMPETITOR_ANALYSIS.md) — Teardown of Substance 3D Designer, Material Maker, Blender Baking, `substance-designer-mcp`, TextureLab, and Rust PBR projects
- [Architecture](./ARCHITECTURE.md) — Node DAG compiler, 4D torus periodicity, GPU JFA Bevel & liveness buffer pooling, CPU↔GPU parity, extended PBR & trim sheets
- [Benchmarks](./BENCHMARKS.md) — Verified `v1.0.0` 1K/2K/4K Metal GPU, non-square trim-sheet, and CPU SIMD timings, binary sizes, and test suite summary
- [Iteration Log](./ITERATION_LOG.md) — Autonomous research, implementation, visual inspection, and `v1.0.0` release record

## License

Dual-licensed under MIT or Apache-2.0.
