# Rugor

> **AI-Native Pure-Rust GPU Procedural 4K PBR Material Node Engine**
>
> **English** | **[简体中文](./README.zh-CN.md)**
>
> Replace multi-gigabyte, subscription-locked Adobe Substance 3D Designer with a **2.18 MiB** (`wgpu` Metal/Vulkan/DX12) / **670 KB** (`lite` CPU SIMD) **100% safe (`#![forbid(unsafe_code)]`), zero-panic** Rust binary — generating 100% seamless 4K **up-to-9-channel PBR maps** from either compact `.rgm` node graphs OR **any raw PNG photograph** (`rugor from-image` via Deliot-Heitz hex stochastic tiling + two-scale delighting), with **ASWF MaterialX v1.38 `.mtlx` (OpenPBR + Standard Surface)**, multi-engine packing (`unreal`/`unity`/`godot`), zero-CDN interactive HTML5 PBR inspector (`--html`), deterministic `eval --autofix`, Khronos glTF 2.0 `.glb`, built-in GGX raytraced material balls, and a Slim 5-tool MCP server.

---

## Key Highlights & Verified Metrics (`v1.3.0` — Apple M1, 8-Core GPU / 8-Core CPU)

| Capability | Target | **Measured (`rugor v1.3.0`)** |
|---|---|---|
| **`lite` Binary (`release-lite`, zero GPU, multi-core CPU SIMD)** | `<= 740 KB` | **`670 KB`** (`686,352 bytes`) |
| **Full GPU Binary (`release-lite`, `wgpu 31` Metal/Vulkan/DX12)** | `<= 2.40 MiB` | **`2.18 MiB`** (`2,288,208 bytes`) |
| **100% Memory-Safe & Zero-Panic Production Hardening** | 0 `unsafe`, 0 `.unwrap()` | **`#![forbid(unsafe_code)]`** (`0` `unsafe` blocks) + **`0` prod `.unwrap()/.expect()`** + PNG DoS guards |
| **Deliot & Heitz (2019) Hex Stochastic Seamless Tiling** | `seam_mse < 0.001` | `stochastic_tile` (variance-preserving hex lattice on CPU & WGSL GPU, `< 0.015` MAE parity) |
| **Photo-to-4K-PBR Pipeline (`rugor from-image`)** | Any PNG → 100/100 PBR | `from-image` CLI + `photo_to_pbr` API + MCP `image_path`: `stochastic_tile` + `delight` + height/normal/AO/bent_normal/roughness + `eval --autofix` (`100/100`) |
| **ASWF MaterialX v1.38 `.mtlx` Export (`--mtlx`)** | VFX / USD standard | `<open_pbr_surface>` + `<standard_surface>` + `<displacement>` + `<tiledimage>` (Houdini Karma / Maya Arnold / Blender / UE5) |
| **Bent Normals + Multi-Directional Warp (CPU & WGSL GPU)** | `< 0.015` MAE parity | `height_to_bent_normal` (horizon sky vector) + `multi_dir_warp` (`avg`/`min`/`max`/`chain`) + optional `bent_normal` channel |
| **Periodic Torus `flood_fill` Suite** | Substance #1 weapon | `flood_fill_random`, `flood_fill_gradient`, `flood_fill_bbox` (4-edge wrap Union-Find, `0.0000` CPU↔GPU drift) |
| **Substance-Grade Procedural Ops (CPU↔GPU `< 0.015` MAE)** | 40+ periodic ops | **41 ops** (incl. `stochastic_tile`, `delight`, `height_to_bent_normal`, `multi_dir_warp`, `flood_fill_*`, `image_input`, `edge_detect`, `splatter`, JFA `bevel`) |
| **Declarative `.rgm` DSL Token Footprint** | `< 1,000` tokens | **`202 – 627` tokens** across all 11 AAA presets |
| **Automated Test Coverage (`RUSTFLAGS="-D warnings"`)** | Cross-platform CI | **69/69 PASS** (58 unit + 11 integration tests; Linux + macOS + Windows CI + automated release binaries) |
| **Seamlessness & PBR Physical Audit** | Automated | **`100/100`** on all 11 presets + non-seamless Photo-to-PBR (`from-image`) |
| **MCP Integration** | Slim 5-tool stdio | `rugor_describe`, `rugor_generate` (DSL/preset/`image_path`), `rugor_eval`, `rugor_preview`, `rugor_patch` |

---

## Visual Showcase (Rendered Directly by Rugor's Built-In GGX Raytracer)

| Slate Flagstone Courtyard (`flood_fill` Suite) | Lacquered Emissive Carbon (`clearcoat` + `emissive`) | Chipped Painted Metal (`edge_detect` + `splatter`) |
| :---: | :---: | :---: |
| ![slate_flagstone_courtyard](./examples/showcase/slate_flagstone_courtyard_ball.png) | ![lacquered_carbon_emissive](./examples/showcase/lacquered_carbon_emissive_ball.png) | ![chipped_painted_metal](./examples/showcase/chipped_painted_metal_ball.png) |
| **Weathered Mossy Brick** | **Rusty Bolted Steel** | **Aerospace 2×2 Carbon Fiber** |
| ![weathered_brick](./examples/showcase/weathered_brick_ball.png) | ![rusty_steel](./examples/showcase/rusty_steel_ball.png) | ![carbon_fiber](./examples/showcase/carbon_fiber_ball.png) |
| **Mossy Wet Cobblestone** | **Herringbone Oak Parquet** | **Beveled Gold & Slate Hex** |
| ![mossy_cobblestone](./examples/showcase/mossy_cobblestone_ball.png) | ![herringbone_parquet](./examples/showcase/herringbone_parquet_ball.png) | ![hex_gold_tiles](./examples/showcase/hex_gold_tiles_ball.png) |
| **CNC Brushed Titanium** | **Spalled Cracked Concrete** | **2×2 Torus `flood_fill` Seam Proof** |
| ![brushed_titanium](./examples/showcase/brushed_titanium_ball.png) | ![cracked_concrete](./examples/showcase/cracked_concrete_ball.png) | ![flagstone_tiled](./examples/showcase/slate_flagstone_courtyard_tiled2x2.png) |

---

## Quick Start

### 1. Build Both Compact Tiers

```bash
# Full GPU Compute edition (wgpu Metal/Vulkan/DX12, 100% safe Rust) -> ~2.18 MiB
cargo build --profile release-lite --features gpu

# Zero-GPU pure-CPU multi-core SIMD lite edition -> ~670 KB
cargo build --profile release-lite --no-default-features
```

### 2. Generate 4K PBR Maps, Photo-to-PBR (`from-image`), MaterialX (`.mtlx`) & HTML5 Inspector (`--html`)

```bash
# Convert ANY arbitrary non-seamless PNG photo into 100% seamless PBR + bent normal + .glb + .mtlx + .html!
./target/release-lite/rugor from-image ./photo_brick.png -r 2048 -o ./out/photo_pbr --tile --mtlx --html --write-rgm ./out/photo.rgm

# 4K square PBR + OpenEXR + ASWF MaterialX v1.38 (.mtlx OpenPBR) + raytraced preview
./target/release-lite/rugor generate --preset weathered_brick -r 4096 -o ./out/brick --exr --mtlx --preview

# Periodic torus flood_fill flagstones + Unity HDRP MaskMap + Unreal ORM + offline HTML5 PBR viewer
./target/release-lite/rugor generate --preset slate_flagstone_courtyard -r 2048 --pack all --html --mtlx -o ./out/flagstone

# 8-channel extended PBR (emissive + clearcoat) at non-square 2048x1024 trim-sheet resolution
./target/release-lite/rugor generate --preset lacquered_carbon_emissive -r 2048x1024 --pack godot -o ./out/carbon_trim --exr
```

Outputs:
- `*_albedo.png` (sRGB), `*_normal.png` (OpenGL `+Y` or DirectX `-Y`), `*_roughness.png`, `*_metallic.png`, `*_height.png` (**16-bit**), `*_ao.png`
- Multi-engine channel packing (`--pack`):
  - `unreal` (default): `*_orm.png` (R=AO, G=Roughness, B=Metallic)
  - `unity`: `*_maskmap.png` (HDRP/URP RGBA8: R=Metallic, G=AO, B=Detail/Height, A=Smoothness `1 - Roughness`)
  - `godot`: `*_orm.png` + guaranteed OpenGL `+Y` `*_normal_gl.png`
  - `all`: both `*_orm.png` and `*_maskmap.png`
- Optional extended channels (auto-exported when declared in `output { ... }`): `*_emissive.png` (sRGB), `*_clearcoat.png` (8-bit grayscale), `*_bent_normal.png` (tangent-space unoccluded sky direction)
- `*_*.exr` (OpenEXR 2.0 float32 ZIPS scanline across all active channels when `--exr` is set)
- `*.mtlx` (ASWF MaterialX v1.38 XML with `<open_pbr_surface>`, `<standard_surface>`, `<displacement>`, and `<tiledimage>` bindings when `--mtlx` is set)
- `*_sphere.glb` (Khronos glTF 2.0 UV-mapped shader ball with analytic `TANGENT`, embedded PBR maps, `emissiveTexture`, and `KHR_materials_clearcoat`)
- `*_viewer.html` (zero-CDN single-file interactive WebGL2 GGX PBR material inspector when `--html` is set — 3D sphere/plane toggle, channel switcher, 1×1/2×2 tiling, real-time relighting)
- `*_manifest.json` (dimensions, pack target, extended channel flags, backend, timings, exported file manifest)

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
1. `rugor_describe` — Inspect all 41 procedural node ops (incl. `stochastic_tile`, `delight`, `height_to_bent_normal`, `multi_dir_warp`, `flood_fill_*` & `image_input`), parameters, backend status, and 11 built-in presets
2. `rugor_generate` — Synthesize up-to-9-channel PBR maps from `.rgm` DSL, preset, or raw PNG (`image_path` Photo-to-PBR), exporting MaterialX `.mtlx`, engine packs (`unreal`/`unity`/`godot`/`all`), `.glb`, EXR, and `--html` viewer at square or non-square `width`/`height` (`64..8192`)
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
