# Rugor

> **AI 原生纯 Rust GPU 过程化 4K PBR 材质节点引擎**
>
> **[English](./README.md)** | **简体中文**

用 **2.15 MiB**（`wgpu` Metal/Vulkan/DX12 计算管线）/ **654 KB**（`lite` 零 GPU 多核 CPU SIMD）零膨胀、生产零 panic 纯 Rust 二进制，替代动辄数 GB、订阅制锁定的 Adobe Substance 3D Designer——亚秒级生成 100% 四方连续的 4K **多达 9 通道 PBR 贴图**（支持 `emissive`、`clearcoat`、地平线烘焙 `bent_normal`、周期性环面 `flood_fill`、`multi_dir_warp`、外部 PNG `image_input` 与非正方形 Trim Sheet），原生导出 **ASWF MaterialX v1.38 `.mtlx`（OpenPBR + Standard Surface）**、Unreal/Unity/Godot 多引擎打包（`--pack`）、零 CDN 交互式 HTML5 PBR 检视器（`--html`）、Khronos glTF 2.0 `.glb`、确定性 `eval --autofix` 与精简 5 工具 MCP 服务器。

---

## 核心亮点与实测指标（`v1.2.0` — Apple M1，8 核 GPU / 8 核 CPU）

| 能力维度 | 目标预算 | **实测结果（`rugor v1.2.0`）** |
|---|---|---|
| **`lite` 二进制（`release-lite`，零 GPU，多核 CPU SIMD）** | `<= 720 KB` | **`654 KB`**（`669,728 bytes`） |
| **完整 GPU 二进制（`release-lite`，`wgpu 31` Metal/Vulkan/DX12）** | `<= 2.38 MiB` | **`2.15 MiB`**（`2,255,040 bytes`） |
| **生产零 Panic 安全加固** | 0 处生产 `.unwrap()` | **生产代码 `0` 处 `.unwrap()/.expect()`** + PNG 解码 DoS/防解压炸弹与截断防护 |
| **ASWF MaterialX v1.38 `.mtlx` 导出（`--mtlx`）** | 影视 / USD 标准 | `<open_pbr_surface>` + `<standard_surface>` + `<displacement>` + `<tiledimage>`（一键导入 Houdini Karma / Maya Arnold / Blender / UE5） |
| **Bent Normal + 多向扭曲（CPU 与 WGSL GPU 对齐）** | `< 0.015` MAE | `height_to_bent_normal`（地平线天空未遮挡方向）+ `multi_dir_warp`（`avg`/`min`/`max`/`chain`）+ 可选 `bent_normal` 通道 |
| **周期性环面 `flood_fill` 套件（Substance 王牌算子）** | 四边无缝连通分量 | `flood_fill_random`、`flood_fill_gradient`、`flood_fill_bbox`（Union-Find 环面缝合，CPU↔GPU 误差 `0.0000`） |
| **外部 PNG 输入 + 多引擎通道打包 + HTML5 检视器** | 生产级 I/O | 零新增依赖 8/16-bit PNG 解码器（全 5 种滤波器）；`--pack unreal\|unity\|godot\|all`；零 CDN 离线 `--html` |
| **过程化节点算子库（CPU↔GPU 数值一致性 `< 0.015` MAE）** | Substance 级 | **39 个 100% 四方连续节点**（含 `height_to_bent_normal`、`multi_dir_warp`、`flood_fill_*`、`image_input`、`edge_detect`、`splatter` 等） |
| **声明式 `.rgm` DSL Token 占用** | `< 1,000` tokens | **11 套旗舰 AAA 预设均在 `202 – 627` tokens** |
| **跨平台 CI 与自动化测试（零警告）** | 全平台加固 | **66/66 测试全绿**（56 项单元 + 10 项集成；Linux + macOS + Windows CI + 自动化 Release 二进制） |
| **确定性 PBR 物理与无缝审计** | 自动化 | **11/11 预设全满分 `100/100`**（支持 6~9 通道与非正方形贴图） |
| **MCP 协议集成** | 精简 5 工具 stdio | `rugor_describe`, `rugor_generate`, `rugor_eval`, `rugor_preview`, `rugor_patch` |

---

## 视觉展示（由 Rugor 内置 Cook-Torrance GGX 光追器直接渲染）

| 庭院板岩青石板（`flood_fill` 套件） | 清漆发光碳纤维（Clearcoat + Emissive） | 剥落油漆工业钢板（`edge_detect` + `splatter`） |
| :---: | :---: | :---: |
| ![slate_flagstone_courtyard](./examples/showcase/slate_flagstone_courtyard_ball.png) | ![lacquered_carbon_emissive](./examples/showcase/lacquered_carbon_emissive_ball.png) | ![chipped_painted_metal](./examples/showcase/chipped_painted_metal_ball.png) |
| **风化青苔红砖墙** | **锈蚀铆钉钢板** | **航天级 2×2 斜纹碳纤维** |
| ![weathered_brick](./examples/showcase/weathered_brick_ball.png) | ![rusty_steel](./examples/showcase/rusty_steel_ball.png) | ![carbon_fiber](./examples/showcase/carbon_fiber_ball.png) |
| **潮湿青苔鹅卵石** | **人字拼橡木地板** | **倒角拉丝金六角砖** |
| ![mossy_cobblestone](./examples/showcase/mossy_cobblestone_ball.png) | ![herringbone_parquet](./examples/showcase/herringbone_parquet_ball.png) | ![hex_gold_tiles](./examples/showcase/hex_gold_tiles_ball.png) |
| **CNC 精密拉丝钛金属** | **剥落裂纹混凝土** | **2×2 环面 `flood_fill` 无缝验证** |
| ![brushed_titanium](./examples/showcase/brushed_titanium_ball.png) | ![cracked_concrete](./examples/showcase/cracked_concrete_ball.png) | ![flagstone_tiled](./examples/showcase/slate_flagstone_courtyard_tiled2x2.png) |

---

## 快速开始

### 1. 编译双档极简二进制

```bash
# 完整 GPU 计算版（wgpu Metal/Vulkan/DX12）-> ~2.15 MiB
cargo build --profile release-lite --features gpu

# 零 GPU 纯 CPU 多核 SIMD 轻量版 -> ~654 KB
cargo build --profile release-lite --no-default-features
```

### 2. 生成 4K PBR 贴图、MaterialX（`.mtlx`）、多引擎打包（`--pack`）与离线 HTML5 检视器（`--html`）

```bash
# 标准 4K 材质 + 32-bit OpenEXR + ASWF MaterialX v1.38 (.mtlx) + 光追预览球
./target/release-lite/rugor generate --preset weathered_brick -r 4096 -o ./out/brick --exr --mtlx --preview

# 周期性 flood_fill 板岩青石板 + Unity HDRP MaskMap + Unreal ORM + HTML5 检视器 + MaterialX
./target/release-lite/rugor generate --preset slate_flagstone_courtyard -r 2048 --pack all --html --mtlx -o ./out/flagstone

# 8 通道扩展材质（含 Emissive 自发光 + Clearcoat 清漆）与 2048x1024 非正方形 Trim Sheet
./target/release-lite/rugor generate --preset lacquered_carbon_emissive -r 2048x1024 --pack godot -o ./out/carbon_trim --exr
```

输出产物：
- 核心 6 通道 PNG：`*_albedo.png`（sRGB）、`*_normal.png`（OpenGL `+Y` 或 DirectX `-Y`）、`*_roughness.png`、`*_metallic.png`、`*_height.png`（**16-bit 零阶梯高度图**）、`*_ao.png`
- 多引擎通道打包（`--pack`）：
  - `unreal`（默认）：`*_orm.png`（R=AO, G=Roughness, B=Metallic）
  - `unity`：`*_maskmap.png`（Unity HDRP/URP RGBA8：R=Metallic, G=AO, B=Detail/Height, A=Smoothness）
  - `godot`：`*_orm.png` + 强制 OpenGL `+Y` 的 `*_normal_gl.png`
  - `all`：同时导出 `*_orm.png` 与 `*_maskmap.png`
- 扩展 PBR 通道（当 `.rgm` 的 `output` 块声明时自动导出）：`*_emissive.png`（sRGB）、`*_clearcoat.png`（8-bit 灰度）、`*_bent_normal.png`（切线空间未遮挡天空方向法线）
- 无损 HDR OpenEXR（`--exr`）：所有启用通道对应的 32-bit float OpenEXR 2.0（ZIPS 压缩）
- ASWF MaterialX v1.38（`--mtlx` -> `*.mtlx`）：标准 `<open_pbr_surface>` + `<standard_surface>` + `<displacement>` + `<tiledimage>` XML 描述文件
- Khronos glTF 2.0 `.glb`（`*_sphere.glb`）：含解析 `TANGENT`、嵌入式 PBR 贴图，自动支持 `emissiveTexture` 与 `KHR_materials_clearcoat` 扩展
- 离线交互式 HTML5 检视器（`--html` -> `*_viewer.html`）：零外链 CDN，支持 3D 球体/平铺平面切换、全通道检视、1×1/2×2 无缝切换与实时拖拽打光
- `*_manifest.json`：分辨率、打包目标、执行后端、耗时及完整文件清单

### 3. 渲染内置 Cook-Torrance GGX 工作室材质球与通道联系表

```bash
./target/release-lite/rugor preview --preset lacquered_carbon_emissive -r 1024 --size 512 -o ./out/preview
```

内置微光追器支持 **12 步线性细化视差遮蔽（POM）**、**三点柔光箱 HDRI IBL**、**电介质 Clearcoat 清漆独立高光瓣（IOR 1.5）**、**HDR 自发光辉光**以及 ACES Filmic 色调映射。

### 4. 确定性 PBR 物理与无缝审计（`eval --autofix`）

```bash
./target/release-lite/rugor eval -i examples/broken_demo.rgm --autofix --write-fixed ./out/fixed.rgm
```

单次确定性检查并自动修复图谱（`15/100 [FAIL] -> 100/100 [PASS]`）：
- **全通道四方无缝审计**：覆盖 6~8 个通道的边界回绕 MSE 与内部步长异常比（`SEAM_DISCONTINUITY` → `seam_fix`）
- **切线空间法线合法性**：单位长度误差与 `+Z` 半球检查（`NORMAL_NON_UNIT` / `NORMAL_INVERTED_Z` → `normal_normalize`）
- **物理反照率校准**：电介质线性亮度 `[0.018..0.88]` 与金属导体 F0 `>= 0.42`（`ALBEDO_*` → `pbr_clamp`）
- **GGX 粗糙度与 AO 下限保护**：防止微表面镜面火点（`ROUGHNESS_BELOW_GGX_FLOOR` / `AO_CRUSHED_ZERO` → `math(clamp)`）

### 5. 紧凑 `.rgm` 声明式材质 DSL（支持非正方形、扩展通道与 33 个节点）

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

### 6. 精简 5 工具 MCP Stdio 服务器（适配 Claude、Cursor、Windsurf、Antigravity）

```bash
./target/release-lite/rugor mcp
```

同时支持 LSP `Content-Length` 帧封装与 NDJSON JSON-RPC 2.0：
1. `rugor_describe` — 查询全部 39 个过程化节点算子（含 `height_to_bent_normal`、`multi_dir_warp`、`flood_fill_*` 与 `image_input`）、参数规格、后端状态与 11 套 AAA 预设
2. `rugor_generate` — 支持正方形与非正方形（`width`/`height` 或 `res: "2048x1024"`）多达 9 通道 PBR 贴图、MaterialX `.mtlx`、引擎打包（`pack`）、EXR/`.glb` 及 `--html` 检视器导出
3. `rugor_eval` — 确定性无缝与 PBR 物理审计，支持 `autofix: true` 自动修复并返回补丁后的 `.rgm` DSL
4. `rugor_preview` — 渲染 GGX 材质球（含清漆高光与自发光）、2×2 无缝平铺图与 6/8 通道联系表
5. `rugor_patch` — 语义化局部修改 `<node>.<param>`、`res`、`seed` 或 `output.emissive`/`output.clearcoat`

---

## 进阶文档

- [英文主文档 (`README.md`)](./README.md)
- [竞品分析 (`COMPETITOR_ANALYSIS.md`)](./COMPETITOR_ANALYSIS.md)
- [系统架构 (`ARCHITECTURE.md`)](./ARCHITECTURE.md)
- [基准测试报告 (`BENCHMARKS.md`)](./BENCHMARKS.md)
- [自主工程迭代日志 (`ITERATION_LOG.md`)](./ITERATION_LOG.md)

## 开源协议

采用 MIT 或 Apache-2.0 双重许可。
