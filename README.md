# Rugor

> **AI-Native Pure-Rust GPU Procedural 4K PBR Material Node Engine**
>
> **English** | **[简体中文](./README.zh-CN.md)**
>
> Replace multi-gigabyte, subscription-locked Adobe Substance 3D Designer with a **2.48 MiB** (`wgpu` Metal/Vulkan/DX12) / **849 KB** (`lite` CPU SIMD, **`wasm32-unknown-unknown` in-memory `wasm_api`**) **100% safe (`#![forbid(unsafe_code)]`), zero-panic** Rust binary — featuring **100 Substance-grade periodic procedural ops** (incl. **Chesterfield diamond `tufted_leather`**, **over-under woven `rattan_weave`**, **Moroccan 8-pointed star & cross `zellige(height|id|mask)`**, **dynamic-range `auto_levels` (Scalar|Color)**, **3D Z-sorted European 4-in-1 `chainmail(height|mask)`**, **European peacock-tail `fan_cobble(height|id)`**, **CNC concentric lathe/vinyl `lathe_spin`**, **aerospace 2×2 twill `carbon_fiber(height|orient|sheen)`**, **toroidal Manhattan/45° `circuit_board(height|traces|pads)`**, **filmic ACES/Reinhard/Exposure `tonemap`**, **industrial fastener `rivets(dome|hex|slotted|phillips)`**, **edge-preserving `bilateral_blur`**, **exact-width Voronoi leaded `stained_glass(height|id|lead)`**, **integer-lattice etched `crosshatch`**, **industrial alternating `diamond_plate(1|3|5)`**, **anti-aliased Hermite `posterize_smooth`**, **French mitered `chevron(height|id|side)`**, **threshold-gated `unsharp_mask`**, **mask-driven variable-radius `non_uniform_blur`**, **mask-driven oriented `non_uniform_dir_blur`**, **Scalar+Color `slope_blur(min|max|blur)`**, **toroidal vortex `swirl`**, **directional bas-relief `emboss`**, **exact periodic equilateral `tri_tile(height|id|dist)`**, **sub-pixel toroidal `chromatic_shift`**, **toroidal impact `crater`**, **exact periodic `hex_tile(height|id|dist)`**, **multi-source toroidal `ripple`**, **color swizzle/luma/invert `channel_mix`**, **seamless architectural `herringbone(height|id|orient)`**, **directional normal+crevice `dust_accumulate`**, **Voronoi planar `crystal_facets`**, **controllable-width Scharr `edge_mask` (Scalar|Color)**, **CNC precision `knurling(diamond|straight)`**, **multi-octave refractive `caustics`**, **downhill + gravity `flow_warp` advection**, **overlapping periodic `scales` shingles**, **free-position toroidal `shape_splatter(circle|square|diamond|pebble)`**, **3-way filmic `color_balance`**, **variance-preserving `tile_heal(diamond|hex)`**, **domain-warped `marble_veins`**, **SIGGRAPH anisotropic `gabor_noise`**, **exact periodic 2D EDT/JFA `distance`**, **rotated periodic `halftone` perforations**, **physical `height_blend`**, **curved periodic `scratches`**, **annual-ring `wood_grain` w/ knots**, **multi-output `fabric_weave` & `twill_3_1`**, **edge-preserving `kuwahara` stylization**, **multi-scale Voronoi fracture `cracks`**, **4-scale isotropic `curvature_ms`**, **`gradient_dynamic` 2D palette lookup**, **`quantize` with 4×4 Bayer dithering**, **Gray-Scott `reaction_diffusion`**, **`dir_blur`**, **periodic `morphology`**, **`hsl_adjust`**, **RNM `normal_blend`**) and **42 AAA presets** (incl. native cutout `perforated_speaker_grille` & `autumn_leaf_scatter`, plus `medieval_chainmail_armor`, `european_fan_cobble`, `moroccan_zellige_mosaic`, `glossy_carbon_fiber`, `cyber_pcb_motherboard`, `cathedral_stained_glass`, `riveted_aircraft_hull`, `agate_banded_geode`, `french_chevron_walnut`, `industrial_diamond_steel`, `geodesic_tri_armor`, `zen_raked_sand_garden`, `lunar_basalt_regolith`, `hex_ceramic_mosaic`, `herringbone_dusted_oak`, `hammered_copper_patina`, `pool_caustics_mosaic`, `knurled_anodized_titanium`, `slate_roof_shingles`, `rain_streaked_concrete`, `venetian_terrazzo_stone`, `corrugated_rusted_iron`, `calacatta_gold_marble`, `perforated_brushed_aluminum`, `mossy_cobblestone_paving`, `walnut_parquet_wood`, `denim_twill_fabric`, `kintsugi_cracked_porcelain` & `damascus_forged_steel`) generating 100% seamless **4K/8K up-to-12-channel PBR maps** (with **native cutout `opacity` alpha channel across RGBA PNG, glTF `alphaMode: MASK`, OpenUSD `opacityThreshold`, MaterialX, WebGL2 alpha-test HTML5 inspector & all 5 engines**, **5-ecosystem native engine exporters (`--engine godot|unity|threejs|unreal|blender|all` -> Godot 4 `.tres`, Unity `.mat`, Three.js `.mjs`, UE5 `.py`, Blender 4 `.py`)**, **false-color PBR version diff heatmap (`rugor diff --heatmap <diff.png>`)**, **strictly closed 2-manifold binary `.stl` 3D relief solid export (`--stl`, Euler $\chi = 2$, positive volume for 3D printing/CNC/FEA)**, **reference-photo reverse matcher & auto-tinted editable `.rgm` emitter (`rugor match <photo.png> --emit-rgm`)**, **multi-dimensional preset search (`rugor search --has/--channel ...`)**, **3D displaced `.obj` relief mesh (`--obj`)**, **multi-material 4-in-1 PBR Trim-Sheet / Atlas packer (`rugor atlas --items ... -> atlas_manifest.json`)**, **Quixel Mixer-grade full-channel physical PBR layer mixer (`rugor mix` / `mix_pbr_materials`)**, **large-terrain tiling repetition autocorrelation & seam audit (`rugor inspect`)**, **studio CI directory builder (`rugor batch <dir> --out <out> -> catalog.json`)**, **Look-Dev parameter sweep strip comparator (`rugor sweep --param node.key=v1,v2,...`)**, **QA `--tile-check` (`tile_2x2.png`) & `--contact-sheet` (`contact_sheet.png`)**, **physically-based PBR `--mipmaps` (linear sRGB + unit normals + Toksvig roughness AA)**, **8/16-bit OpenGL/DirectX `--normal-format gl|dx`**, multi-seed **`--variants`** batches, `emissive`, `clearcoat`, `bent_normal`, `anisotropy`, `subsurface` thickness, and `opacity`) from compact `.rgm` node graphs OR **any raw PNG photograph** (`rugor from-image --tileable`), with **bit-exact CSE+DNE graph optimizer (`optimize_graph`), per-node profiler (`rugor bench --res 512`), & Mermaid/Graphviz DOT visualizer (`rugor graph --optimize`)**, native **Khronos glTF 2.0 `.glb` (`KHR_materials_clearcoat` + `KHR_materials_anisotropy` + `emissiveTexture` + `alphaMode: MASK`)**, **OpenUSD `#usda 1.0` `UsdPreviewSurface` (`--usda` / `--usd`)**, **ASWF MaterialX v1.38 `.mtlx` (`--mtlx`)**, multi-select real-time engine channel packing (`--pack orm|rma|unity|godot|all`), zero-CDN interactive HTML5 WebGL2 PBR inspector (`--html`: alpha-test `discard`, 4 IBL environments, `1×–4×` tiling & Split-Wipe), semantic + PSNR material diff (`rugor diff`), deterministic `eval --autofix`, built-in GGX raytraced material balls, and a Slim 5-tool MCP server.

---

## Key Highlights & Verified Metrics (`v1.4.46` — Apple M1, 8-Core GPU / 8-Core CPU)

| Capability | Target | **Measured (`rugor v1.4.46`)** |
|---|---|---|
| **`lite` Binary (`release-lite`, zero GPU, multi-core CPU SIMD)** | `<= 855 KB` | **`849 KB`** (`869,424 bytes`, **`-32.2 KB`** via lossless build-time zlib-9 static assets & shared allocation dispatch!) |
| **Full GPU Binary (`release-lite`, `wgpu 31` Metal/Vulkan/DX12)** | `<= 2.55 MiB` | **`2.48 MiB`** (`2,603,472 bytes`, **`-16.0 KB`**) |
| **Custom Channel Packing (`--pack-expr`), Multi-LOD Export (`--lods`) & Lossless Mach-O Slimming** | `>= 311` Tests / `<= 855 KB` | Arbitrary 3/4-ch `--pack-expr "R=ao,G=roughness,B=metallic,A=1-roughness"` (`<prefix>_packed.png` + MCP/`wasm_api`) + zero-re-eval energy-conserving `--lods 256,128,64` (linear sRGB + unit normals + Toksvig roughness AA + opacity coverage -> `lod_<size>/`) + lossless `-Wl,-map` slimming (**312/312 PASS**!) |
| **300+ Tests Milestone, 42 AAA Presets (`#41`/`#42` Opacity Cutouts) & WebGL2 Inspector Upgrade** | 302+ Tests / 42 Presets | `perforated_speaker_grille` (#41) & `autumn_leaf_scatter` (#42) dual `100/100` CPU & GPU (`< 0.015` MAE, non-degenerate holes) + HTML5 WebGL2 `alphaTest` `discard`, `gl_FrontFacing`, checkerboard backdrop, `Opacity` view, 4 IBL envs (`Studio`/`Warm Sunset`/`Cool Overcast`/`Dramatic Rim`) & `1×–4×` tiling (**303/303 PASS**!) |
| **12th PBR Channel (`opacity` Cutout) & 5-Engine Grand Slam (`--engine unreal\|blender\|godot\|unity\|threejs\|all`)** | 288+ Tests / 5 Engines | Full-stack `opacity` (RGBA PNG alpha `0`/`255`, glTF `alphaMode: MASK`, OpenUSD `opacityThreshold`, MaterialX `geometry_opacity`/`opacity`, `fmt`/`ir`/`mix`, CPU↔GPU parity) + UE5 Editor Python (`_unreal.py`) & Blender 4 `Principled BSDF` (`_blender.py`) + Windows CRLF-resilient `presets.zlib` |
| **Native Engine Materials (`--engine godot\|unity\|threejs\|unreal\|blender\|all`) & Diff Heatmap (`--heatmap`)** | 280+ Tests Milestone | Drop-in Godot 4 `.tres`, Unity `.mat`, Three.js `.mjs`, UE5 `.py` & Blender 4 `.py` + false-color PR diff heatmap (`rugor diff --heatmap`, exact `0` black on identical, `wasm_api`) |
| **Watertight Binary `.stl` 3D Relief Solid (`--stl`) & Auto-Tinted `rugor match --emit-rgm`** | 272+ Tests / $\chi = 2$ Manifold | Strictly closed 2-manifold Z-up mm `.stl` (`84+50F` bytes, every edge paired `1:1`, exact $V-E+F=2$, positive volume) + automatic HSL-tinted editable `.rgm` emission (`wasm_api`) |
| **Reverse Photo Matcher (`rugor match`), Preset Search (`rugor search`) & 3D Relief Mesh (`--obj`)** | 265+ Tests / >98% Self-Hit | 12-D perceptual descriptor `rugor match <photo.png>` (**Top-1 `> 98%` exact self-hit**) + zero-pointer `rugor search [--has clearcoat\|subsurface\|emissive\|anisotropy]` + watertight periodic Wavefront `.obj` relief mesh (`--obj`, `\|‖n‖-1\| < 1e-3`, `wasm_api`) |
| **Canonical `.rgm` Formatter (`rugor fmt`) & Bidirectional JSON Graph IR (`rugor ir`)** | 258+ Tests / 40-Preset 0-Drift | Idempotent topological `rugor fmt [--optimize] [--check] [-w]` + lossless `DSL ↔ JSON Graph IR` (`version: 1`, `40/40` presets exact roundtrip, `0.0` pixel delta, `wasm_api`) |
| **Studio CI Quality Gate (`rugor validate`) & Upgraded HTML5 WebGL2 Inspector** | 250+ Tests Milestone | Recursive `.rgm`/`--all-presets` CI gate (`--min-score`, `--max-dead-nodes`, `--max-periodicity`, `--strict`, non-zero exit) + zero-CDN HTML5 Split-Wipe compare, Studio/Outdoor/Warm environments & 1×/2×/3× tiling |
| **MaterialX `.mtlx` Full Extended PBR & 3-Standard Parity (`glb`/`usda`/`mtlx`)** | 0 HashMap in Lite | Complete `open_pbr_surface` + `standard_surface` (`coat`/`coat_roughness`/`coat_IOR`, `subsurface`/`subsurface_scale`/`subsurface_color`, `specular_anisotropy`, `emission`/`emission_color`, `MAT_STD_*`) + **0 `HashMap`/`HashSet`** in `rugor-lite` |
| **100 Ops & 40 Presets Historic Milestone (`tufted_leather`, `rattan_weave`, `zellige`, `auto_levels` & Presets #38–#40)** | 100 Ops / 40 Presets / 240+ Tests | Diamond `tufted_leather` + woven `rattan_weave` + Moroccan 8-star `zellige(height\|id\|mask)` + `auto_levels` (Scalar\|Color) + `medieval_chainmail_armor` (`340 tok`), `european_fan_cobble` (`352 tok`) & `moroccan_zellige_mosaic` (`367 tok`), all `100/100` |
| **96 Ops & 37 Presets (`chainmail`, `fan_cobble`, `lathe_spin` & Presets #36–#37)** | 96 Ops / 37 Presets / 230+ Tests | 3D Z-sorted 4-in-1 `chainmail(height\|mask)` + European `fan_cobble(height\|id)` + concentric CNC `lathe_spin` (`< 0.015` MAE) + `glossy_carbon_fiber` (`297 tok`) & `cyber_pcb_motherboard` (`378 tok`) dual `100/100` |
| **93 Ops Suite (`carbon_fiber`, `circuit_board`, `tonemap` ACES/Reinhard)** | 93 Ops / 223+ Tests | 2×2 twill `carbon_fiber(height\|orient\|sheen)` + seamless 45° PCB `circuit_board(height\|traces\|pads)` + filmic `tonemap(aces\|reinhard\|exposure)` (`< 0.015` MAE) |
| **90 Ops & 35 Presets Double Milestone (`rivets`, `bilateral_blur` & Presets #34–#35)** | 90 Ops / 35 Presets | 4-shape `rivets(dome\|hex\|slotted\|phillips)` + edge-preserving `bilateral_blur` (`< 0.015` MAE) + `cathedral_stained_glass` (`426 tok`) & `riveted_aircraft_hull` (`422 tok`), both `100/100` |
| **88 Ops & 33 Presets (`stained_glass`, `crosshatch` & `agate_banded_geode`)** | 88 Ops / 33 Presets | Uniform-width Voronoi `stained_glass(height\|id\|lead)` + integer-lattice `crosshatch` (`< 0.015` MAE) + `agate_banded_geode` (`472 tok`, `clearcoat`+`subsurface`, `100/100`) |
| **86 Ops & 32 Presets (`diamond_plate`, `posterize_smooth` & Presets #31–#32)** | 86 Ops / 32 Presets | Alternating 1/3/5-bar `diamond_plate` + anti-aliased `posterize_smooth` (`< 0.015` MAE) + `french_chevron_walnut` (`452 tok`) & `industrial_diamond_steel` (`410 tok`), both `100/100` |
| **84 Ops & 200+ Tests Milestone (`chevron`, `unsharp_mask`, 32-Preset Integrity)** | 84 Ops / 200+ Tests | Seamless French `chevron(height\|id\|side)` (exact 50/50 split) + threshold-gated Scalar/Color `unsharp_mask` (`< 0.015` MAE) + full 32-preset 0-dead-node & mix/atlas/sweep regression |
| **82 Ops Weathering Suite (`non_uniform_blur`, `non_uniform_dir_blur`, Scalar+Color `slope_blur`)** | 82 Ops / 190+ Tests | Mask-driven variable-radius `non_uniform_blur` + `non_uniform_dir_blur` (`blur_map=0` exact `< 1e-5` identity) + Scalar/Color `slope_blur(slope\|guide, min\|blur\|max)` (`min <= blur <= max` 100% pixels, CPU↔GPU `< 0.015` MAE) |
| **Multi-Material PBR Trim-Sheet / Atlas Packer (`rugor atlas`)** | 0-Drift Atlas + UV Manifest | Packs 1–16 `.rgm`/presets into shared PBR atlas (`pack_material_atlas`, CLI `--items/--cols/--pack/--usda`, `wasm_api`) + `atlas_manifest.json` (bit-exact per-tile pixels & exact `[0,1]²` UVs) |
| **Full-Channel PBR Layer Mixer (`rugor mix`) & Tiling Repetition Audit** | 185 Dual-Mode Tests | Height-priority `mix_pbr_materials` (unit-renormalized normals `|‖n‖-1| < 0.02`, CLI/`wasm_api`) + `rugor inspect` autocorrelation `periodicity_index` & 4-edge seam gradient audit |
| **80 Ops & 30 Presets Double Milestone (`swirl`, `emboss`, 176 Tests)** | 80 Ops / 30 Presets / 175+ Tests | Toroidal `swirl` (Scalar\|Color) + directional `emboss` (`< 0.015` MAE) + `geodesic_tri_armor` (`381 tok`) & `zen_raked_sand_garden` (`267 tok`), both `100/100` |
| **78 Ops, 28 Presets & 170+ Tests Milestone (`tri_tile`, `chromatic_shift`)** | 78 Ops / 28 Presets / 170+ Tests | Equilateral `tri_tile(height\|id\|dist)` + sub-pixel `chromatic_shift` (`< 0.015` MAE) + `lunar_basalt_regolith` (`345 tok`) & `hex_ceramic_mosaic` (`365 tok`), both `100/100` |
| **76 Ops & Studio CI `rugor batch` (`crater`, `hex_tile`, `catalog.json`)** | 76 Ops / 165+ Tests | Toroidal ejecta-rim `crater` + exact periodic `hex_tile(height\|id\|dist)` (`< 0.015` MAE) + `rugor batch` multi-`.rgm` builder emitting `catalog.json` & CI exit codes |
| **74 Ops & 160+ Tests Milestone: `ripple`, `channel_mix` & Preset #26** | 74 Ops / 160+ Tests | Multi-source toroidal `ripple` + swizzle/luma/invert `channel_mix` (`< 0.015` MAE) + `herringbone_dusted_oak` (`406 tok`, 0°/90° oak grain, `100/100` CPU & GPU) |
| **72 Ops: `herringbone`, `dust_accumulate` & Look-Dev `rugor sweep`** | 72 Ops / Look-Dev CLI | Seamless `herringbone(height\|id\|orient)` (exact 50/50 split) + directional `dust_accumulate` (`< 0.015` MAE) + `rugor sweep` strip PNG & metrics (`wasm_api`) |
| **glTF 2.0 Extensions (`clearcoat`+`anisotropy`+`emissive`) & 25 Presets** | 25 AAA Presets | Embedded PNG `.glb` (`KHR_materials_clearcoat` + `KHR_materials_anisotropy` + `emissiveTexture`) + `hammered_copper_patina` (`446 tok`) & `pool_caustics_mosaic` (`378 tok`), both `100/100` |
| **70 Ops & 150+ Tests Milestone: `crystal_facets`, `edge_mask` & Preset #23** | 70 Ops / 150+ Tests | Voronoi planar `crystal_facets` + Scalar/Color Scharr `edge_mask` (`< 0.015` MAE) + `knurled_anodized_titanium` (`335 tok`, `100/100` CPU & GPU) |
| **CNC `knurling`, Refractive `caustics` & QA `--tile-check`/`--contact-sheet`** | 68 Ops / 145 Tests | Diamond/straight CNC `knurling` + multi-octave `caustics` (`< 0.015` MAE) + bit-identical `tile_2x2.png` & 2×3 `contact_sheet.png` (`wasm_api`) |
| **CSE+DNE Optimizer, Per-Node `rugor bench` Profiler & Presets #21–#22** | 22 Presets / 140+ Tests | Bit-exact `optimize_graph` (CSE+DNE) + `rugor bench` hotspots/MPix/s + `slate_roof_shingles` (`409 tok`) & `rain_streaked_concrete` (`351 tok`), both `100/100` |
| **DNE Optimizer, `rugor graph` (Mermaid/DOT), `flow_warp` & `scales`** | 66 Ops / 135 Tests | Bit-exact `optimize_graph_dne` + `rugor graph --format mermaid\|dot` + downhill/gravity `flow_warp` & overlapping `scales` (`< 0.015` MAE) |
| **OpenUSD `--usda` (`UsdPreviewSurface`) & 20 AAA Presets Milestone** | 20 Presets / 130+ Tests | Strict `sRGB`/`raw` + `fallback` + normal `scale/bias` + `clearcoatRoughness` (`export_usda`/`wasm_api`) + `venetian_terrazzo_stone` (`501 tok`) & `corrugated_rusted_iron` (`482 tok`), both `100/100` |
| **64 Ops ($2^6$): `shape_splatter`, `color_balance` & Preset #18** | 64 Ops / 18 Presets | Free-position toroidal `shape_splatter(circle\|square\|diamond\|pebble)` + 3-way `color_balance` + `calacatta_gold_marble` (`487 tok`, `100/100` CPU & GPU) |
| **Variance-Preserving `tile_heal` & `marble_veins` + `from-image --tileable`** | 62 Ops / 120+ Tests | Heitz-Neyret VPB `tile_heal(diamond\|hex)` (`> 85%` seam jump reduction, contrast-preserving) + periodic `marble_veins` (`< 0.015` MAE) |
| **Physically-Based PBR `--mipmaps` (Toksvig AA) & Presets #16–#17** | 17 AAA Presets | Linear sRGB (`~188` checkerboard), unit-length normals, Toksvig roughness AA (`mipmaps/` + `wasm_api`) + `perforated_brushed_aluminum` (`358 tok`) & `mossy_cobblestone_paving` (`421 tok`), both `100/100` |
| **60 Ops Milestone: `gabor_noise`, Exact EDT/JFA `distance` & `halftone`** | 60 Periodic Ops | SIGGRAPH `gabor_noise`, O(N) Felzenszwalb-Huttenlocher / Torus JFA `distance(outside\|inside\|signed)`, & integer-lattice `halftone` (`< 0.015` MAE) |
| **Physical `height_blend`, `scratches` & `--normal-format gl\|dx`** | 57 Ops / Exact Y-Flip | Quixel/Substance `height_blend` + curved periodic `scratches` (`< 0.015` MAE) + exact `G_dx == max - G_gl` for 8/16-bit normals |
| **Engine Channel Packing (`--pack orm\|rma\|unity`) & Presets #14–#15** | 15 AAA Presets | Multi-select `packed_orm.png` / `packed_rma.png` / `packed_maskmap.png` + `wasm_api` + `walnut_parquet_wood` (`513 tok`) & `denim_twill_fabric` (`433 tok`), both `100/100` |
| **`wood_grain` & `fabric_weave` + `rugor inspect` Histogram Quantiles** | 55 Ops / 100+ Tests | Annual rings + knots (`wood_grain`), 5-pattern/4-output textile `fabric_weave` & `weave` (`twill_3_1`), plus `p05/p50/p95` & clip warnings |
| **Edge-Preserving `kuwahara` Stylization & 13th Preset (`kintsugi_cracked_porcelain`)** | 53 Ops / 13 Presets | 4-quadrant periodic `kuwahara` (Scalar & Color, CPU/GPU `< 0.015` MAE) + `kintsugi_cracked_porcelain` (`517 tok`, `100/100` CPU & GPU) |
| **Voronoi Fracture Network (`cracks`) & 4-Scale `curvature_ms`** | 52 Ops Milestone | Multi-octave warped/tapered `cracks` + 4-scale 8-tap isotropic `curvature_ms(both\|convex\|concave)` on CPU & WGSL GPU (`< 0.015` MAE) |
| **2D Palette Lookup (`gradient_dynamic`) & Bayer `quantize`** | 50 Ops Milestone | `gradient_dynamic(src, gradient, axis=u\|v, v_pos)` + `quantize(steps, dither, softness)` on CPU & WGSL GPU (`< 0.015` MAE) |
| **Browser WebAssembly In-Memory Public API (`src/wasm_api.rs`)** | 0-warning `wasm32` | `synthesize_and_audit_json`, `inspect_dsl_json`, `diff_dsl_json`, `render_preview_png_bytes`, `export_glb_bytes`, `export_mtlx_string`, `export_usda_string` |
| **12th Flagship Preset (`damascus_forged_steel`, 394 tokens)** | `100/100` CPU & GPU | Combines `reaction_diffusion` + `dir_blur` + RNM `normal_blend` + `hsl_adjust` + `anisotropy` + `clearcoat` (`< 0.015` MAE) |
| **Gray-Scott Reaction-Diffusion (`reaction_diffusion`) & `dir_blur`** | CPU & WGSL GPU parity | Toroidal 2D PDE (`f32x2` GPU ping-pong, Turing coral/Damascus) + oriented motion blur (`< 0.015` MAE parity) |
| **Periodic Morphological Filter (`morphology`: `dilate`/`erode`/`open`/`close`)** | CPU & WGSL GPU parity | Torus-wrapping `disk`/`box` kernel (`1..=8` px) on Scalar & Color (`< 0.015` MAE parity) |
| **Semantic + Visual PSNR Diff (`rugor diff`)** | Look-dev regression gate | Structural node/param/output/token diff + optional `--res N` per-channel MAE/RMSE/PSNR (dB) & audit score delta |
| **Color Grading (`hsl_adjust`: Hue / Sat / Light / Contrast / Exposure)** | CPU & WGSL GPU parity | Exact RGB↔HSL grading (`< 0.015` MAE parity, 1-param AI look-dev shifts without rewriting hex stops) |
| **100% Memory-Safe & Zero-Panic Production Hardening** | 0 `unsafe`, 0 `.unwrap()` | **`#![forbid(unsafe_code)]`** (`0` `unsafe` blocks) + **`0` prod `.unwrap()/.expect()`** + 8K GPU limit guards |
| **Reoriented Normal Mapping (`normal_blend`: RNM / UDN / Whiteout)** | CPU & WGSL GPU parity | Exact Barré-Brisebois & Hill RNM (`< 0.015` MAE parity, unit-length `< 0.002`, guaranteed `+Z` hemisphere) |
| **16-Bit Tangent-Space Normal PNG (`--normal-16bit`) & Batch `--variants N`** | Zero specular banding | 16-bit RGB PNG normals (`< 1e-4` quantization error) + warm-GPU multi-seed `variant_0..N` + `batch_manifest.json` |
| **8K (`8192×8192`, 67.1M px) Metal GPU Synthesis** | Memory-safe 8K | **`1,247 ms` warm (`841 ms` GPU kernel)** on `brushed_titanium` (`seam_mse=0.000299`, `100/100`) |
| **Subsurface Thickness Baking (`height_to_thickness`) + `subsurface` Channel** | Up to 11 PBR channels | Inverted-height horizon thickness baker (CPU & WGSL GPU `< 0.015` MAE) + PNG/EXR/MaterialX/USD + SSS wrap-backlighting raytracer |
| **Static DAG Diagnostics CLI (`rugor inspect`)** | Instant zero-eval | Prints DAG depth, live/total nodes, op histogram, token count, channels & est. CPU/GPU RAM (`--json` supported) |
| **OpenUSD `#usda 1.0` Native PBR Export (`--usd`)** | Solaris / Omniverse / VisionOS | `UsdPreviewSurface` + `UsdUVTexture` + UV-mapped `ShaderBall` mesh across all core & extended channels |
| **Periodic Procedural Spline Stroke (`spline_stroke`)** | CPU & WGSL GPU parity | Toroidal Cubic Bézier / Catmull-Rom / Polyline SDF (`< 0.015` MAE parity) for weld seams, circuit traces & grooves |
| **Extended `anisotropy` PBR Channel + Anisotropic GGX Raytracer** | Brushed metals / weave | `output { anisotropy: ... }` across DSL, CPU/GPU, PNG/EXR/MaterialX/USD & Burley anisotropic GGX raytracer |
| **Deliot & Heitz (2019) Hex Stochastic Tiling + `from-image` Photo-to-PBR** | Any PNG → 100/100 PBR | `stochastic_tile` (`seam_mse < 0.001`) + `delight` + `rugor from-image` + MCP `image_path` (`100/100`) |
| **ASWF MaterialX v1.38 `.mtlx` Export (`--mtlx`)** | VFX / USD standard | `<open_pbr_surface>` + `<standard_surface>` + `<displacement>` + `<tiledimage>` (incl. `subsurface_weight`, `specular_roughness_anisotropy`) |
| **Substance-Grade Procedural Ops (CPU↔GPU `< 0.015` MAE)** | 100 Ops Milestone | **100 ops** (incl. `tufted_leather`, `rattan_weave`, `zellige`, `auto_levels`, `chainmail`, `fan_cobble`, `lathe_spin`, `carbon_fiber`, `circuit_board`, `tonemap`, `rivets`, `bilateral_blur`, `stained_glass`, `crosshatch`, `diamond_plate`, `posterize_smooth`, `chevron`, `unsharp_mask`, `non_uniform_blur`, `non_uniform_dir_blur`, Scalar/Color `slope_blur`, `swirl`, `emboss`, `tri_tile`, `chromatic_shift`, `crater`, `hex_tile`, `ripple`, `channel_mix`, `herringbone`, `dust_accumulate`, `crystal_facets`, `edge_mask`, `knurling`, `caustics`, `flow_warp`, `scales`, `shape_splatter`, `color_balance`, `tile_heal`, `marble_veins`, `gabor_noise`, `distance`, `halftone`, `height_blend`, `scratches`, `wood_grain`, `fabric_weave`, `weave`, `kuwahara`, `cracks`, `curvature_ms`, `gradient_dynamic`, `quantize`, `reaction_diffusion`, `dir_blur`, `morphology`, `hsl_adjust`, `normal_blend`, `height_to_thickness`, `spline_stroke`, `stochastic_tile`, `delight`, `height_to_bent_normal`, `multi_dir_warp`, `flood_fill_*`, `image_input`, `edge_detect`, `splatter`) |
| **Declarative `.rgm` DSL Token Footprint** | `< 1,000` tokens | **`202 – 627` tokens** across all 42 AAA presets |
| **Automated Test Coverage (`RUSTFLAGS="-D warnings"`)** | 311+ Tests | **312/312 PASS** (194 unit + 118 integration tests; Linux + macOS + Windows + `wasm32` CI + automated release binaries) |
| **MCP Integration** | Slim 5-tool stdio | `rugor_describe`, `rugor_generate` (DSL/preset/`image_path` + `usd`/`mtlx`/`html`/`normal_16bit`), `rugor_eval`, `rugor_preview`, `rugor_patch` |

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
# Full GPU Compute edition (wgpu Metal/Vulkan/DX12, 100% safe Rust) -> ~2.45 MiB
cargo build --profile release-lite --features gpu

# Zero-GPU pure-CPU multi-core SIMD lite edition -> ~833 KB
cargo build --profile release-lite --no-default-features
```

### 2. Generate 4K/8K PBR Maps, Semantic+PSNR `diff`, Multi-Seed `--variants` & OpenUSD (`.usda`)

```bash
# Instant static DAG diagnostics & semantic + per-channel PSNR visual diff between two materials
./target/release-lite/rugor inspect --preset weathered_brick -r 4096 --json
./target/release-lite/rugor diff old.rgm new.rgm --res 256 --json

# Synthesize 4 seed variations in one warm GPU session + 16-bit banding-free normal PNGs + batch_manifest.json
./target/release-lite/rugor generate --preset brushed_titanium -r 2048 --variants 4 --normal-16bit -o ./out/ti_batch

# 4K/8K PBR + OpenEXR + OpenUSD (.usda) + MaterialX (.mtlx OpenPBR) + raytraced preview
./target/release-lite/rugor generate --preset weathered_brick -r 4096 -o ./out/brick --exr --usd --mtlx --preview

# Convert ANY arbitrary non-seamless PNG photo into 100% seamless PBR + .glb + .usda + .mtlx + .html!
./target/release-lite/rugor from-image ./photo_brick.png -r 2048 -o ./out/photo_pbr --tile --usd --mtlx --html --write-rgm ./out/photo.rgm

# Periodic torus flood_fill flagstones + Unity HDRP MaskMap + Unreal ORM + offline HTML5 PBR viewer
./target/release-lite/rugor generate --preset slate_flagstone_courtyard -r 2048 --pack all --html --usd --mtlx -o ./out/flagstone

# Benchmark 1K -> 8K (8192x8192) on GPU Metal/Vulkan/DX12
./target/release-lite/rugor bench --preset brushed_titanium --8k
```

Outputs:
- `*_albedo.png` (sRGB), `*_normal.png` (OpenGL `+Y` or DirectX `-Y`), `*_roughness.png`, `*_metallic.png`, `*_height.png` (**16-bit**), `*_ao.png`
- Multi-engine channel packing (`--pack`):
  - `unreal` (default): `*_orm.png` (R=AO, G=Roughness, B=Metallic)
  - `unity`: `*_maskmap.png` (HDRP/URP RGBA8: R=Metallic, G=AO, B=Detail/Height, A=Smoothness `1 - Roughness`)
  - `godot`: `*_orm.png` + guaranteed OpenGL `+Y` `*_normal_gl.png`
  - `all`: both `*_orm.png` and `*_maskmap.png`
- Optional extended channels (auto-exported when declared in `output { ... }`): `*_emissive.png` (sRGB), `*_clearcoat.png` (8-bit grayscale), `*_bent_normal.png` (tangent-space unoccluded sky direction), `*_anisotropy.png` (8-bit linear anisotropy), `*_subsurface.png` (8-bit linear subsurface/thickness weight)
- `*_*.exr` (OpenEXR 2.0 float32 ZIPS scanline across all active channels when `--exr` is set)
- `*.usda` (OpenUSD `#usda 1.0` scene with UV-mapped `ShaderBall`, `UsdPreviewSurface`, `UsdPrimvarReader_float2`, and `UsdUVTexture` bindings for Solaris / Omniverse / RealityKit / Blender / UE5 when `--usd` is set)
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
1. `rugor_describe` — Inspect all 100 procedural node ops, parameters, backend status, and 40 built-in AAA presets
2. `rugor_generate` — Synthesize up-to-11-channel PBR maps from `.rgm` DSL, preset, or raw PNG (`image_path` Photo-to-PBR), exporting OpenUSD `.usda`, MaterialX `.mtlx`, engine packs (`unreal`/`unity`/`godot`/`all`), `.glb`, EXR, and `--html` viewer at square or non-square `width`/`height` (`64..8192`)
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
