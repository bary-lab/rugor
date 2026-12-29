# Rugor

> **AI 原生纯 Rust GPU 过程化 4K PBR 材质节点引擎**
>
> **[English](./README.md)** | **简体中文**

用 **2.48 MiB**（`wgpu` Metal/Vulkan/DX12 计算管线）/ **849 KB**（`lite` 零 GPU 多核 CPU SIMD，支持 **`wasm32-unknown-unknown` 纯内存 `wasm_api`**）**100% 内存安全（`#![forbid(unsafe_code)]`）、生产零 panic** 纯 Rust 二进制，替代动辄数 GB、订阅制锁定的 Adobe Substance 3D Designer——内置 **100 个 Substance 级四方连续节点算子**（含 **切斯特菲尔德菱形拉扣真皮 `tufted_leather`**、**上下交错藤编网格 `rattan_weave`**、**摩洛哥八芒星与十字瓷砖 `zellige(height|id|mask)`**、**自动动态范围拉伸 `auto_levels`（标量/彩色）**、**3D 深度排序欧式 4-in-1 锁子甲 `chainmail(height|mask)`**、**欧洲孔雀尾扇形石板路 `fan_cobble(height|id)`**、**CNC 车床同心旋纹/黑胶微槽 `lathe_spin`**、**航天 2×2 斜纹碳纤维编织 `carbon_fiber(height|orient|sheen)`**、**环面曼哈顿/45° 走线电路板 `circuit_board(height|traces|pads)`**、**电影级 ACES/Reinhard/Exposure 色调映射 `tonemap`**、**工业紧固件/铆钉阵列 `rivets(dome|hex|slotted|phillips)`**、**保边双边滤波 `bilateral_blur`**、**铅框彩色镶嵌玻璃 `stained_glass(height|id|lead)`**、**整数晶格蚀刻交叉排线 `crosshatch`**、**工业防滑花纹钢板 `diamond_plate(1|3|5)`**、**抗锯齿平滑阶跃 `posterize_smooth`**、**法式斜切鱼骨拼 `chevron(height|id|side)`**、**阈值保噪反锐化 `unsharp_mask`**、**遮罩驱动变半径各向同性模糊 `non_uniform_blur`**、**遮罩驱动定向模糊 `non_uniform_dir_blur`**、**标量/彩色双通道坡度模糊 `slope_blur(min|max|blur)`**、**环面无缝漩涡扭曲 `swirl`**、**定向浅浮雕压花 `emboss`**、**精确周期正三角形马赛克/折面装甲 `tri_tile(height|id|dist)`**、**环面亚像素色散偏移 `chromatic_shift`**、**环形陨坑/铸铁气孔 `crater`**、**精确周期六边形蜂窝瓷砖 `hex_tile(height|id|dist)`**、**多源环面干涉波纹 `ripple`**、**彩色通道重排与混合 `channel_mix`**、**无缝人字拼铺装 `herringbone(height|id|orient)`**、**定向法线与缝隙积尘/积雪遮罩 `dust_accumulate`**、**Voronoi 晶体切面/锤纹 `crystal_facets`**、**可控线宽标量/彩色 Scharr 边缘遮罩 `edge_mask`**、**工业 CNC 滚花 `knurling(diamond|straight)`**、**多倍频折射焦散网 `caustics`**、**顺坡重力平流 `flow_warp`**、**环面叠压瓦片/鳞片 `scales`**、**自由环面形状散布 `shape_splatter(circle|square|diamond|pebble)`**、**三段式影视调色 `color_balance`**、**方差保持无缝自愈 `tile_heal(diamond|hex)`**、**域扭曲周期性大理石矿脉 `marble_veins`**、**SIGGRAPH 各向异性带限 `gabor_noise`**、**环面精确欧氏距离场 EDT/JFA `distance`**、**周期性穿孔网点 `halftone`**、**物理高度混合 `height_blend`**、**各向异性弯曲微划痕 `scratches`**、**周期性年轮木纹与木节 `wood_grain`**、**工业级织物编织 `fabric_weave` 与 3/1 斜纹**、**保边 Kuwahara 风格化滤波 `kuwahara`**、**多尺度 Voronoi 断裂裂纹网络 `cracks`**、**4 尺度各向同性曲率烘焙 `curvature_ms`**、**`gradient_dynamic` 2D 调色盘映射**、**`quantize` 4×4 Bayer 有序抖动**、**Gray-Scott 反应扩散 `reaction_diffusion`**、**定向运动模糊 `dir_blur`**、**周期性形态学滤波 `morphology`**、**HSL 调色 `hsl_adjust`**、**RNM 法线重定向混合 `normal_blend`**）与 **42 套 AAA 旗舰预设**（含首批原生透明裁切预设 `perforated_speaker_grille` 与 `autumn_leaf_scatter`，以及 `medieval_chainmail_armor`、`european_fan_cobble`、`moroccan_zellige_mosaic`、`glossy_carbon_fiber`、`cyber_pcb_motherboard`、`cathedral_stained_glass`、`riveted_aircraft_hull`、`agate_banded_geode`、`french_chevron_walnut`、`industrial_diamond_steel`、`geodesic_tri_armor`、`zen_raked_sand_garden`、`lunar_basalt_regolith`、`hex_ceramic_mosaic`、`herringbone_dusted_oak`、`hammered_copper_patina`、`pool_caustics_mosaic`、`knurled_anodized_titanium`、`slate_roof_shingles`、`rain_streaked_concrete`、`venetian_terrazzo_stone`、`corrugated_rusted_iron`、`calacatta_gold_marble`、`perforated_brushed_aluminum`、`mossy_cobblestone_paving`、`walnut_parquet_wood`、`denim_twill_fabric`、`kintsugi_cracked_porcelain` 与 `damascus_forged_steel`），既支持由紧凑 `.rgm` 节点图谱亚秒级合成 **4K/8K 多达 12 通道 PBR 贴图**（含 **原生 `opacity` 透明度裁切通道全链路贯通 RGBA PNG / glTF `alphaMode: MASK` / OpenUSD / MaterialX / WebGL2 透明裁切检视器 / 五大引擎**、**五大主流 3D 引擎原生材质一键满贯导出（`--engine godot|unity|threejs|unreal|blender|all` -> Godot 4 `.tres` / Unity `.mat` / Three.js `.mjs` / UE5 `.py` / Blender 4 `.py`）**、**材质版本差异伪彩可视化热图（`rugor diff --heatmap <diff.png>`）**、**面向 3D 打印/CNC/FEA 的全封闭水密二进制 `.stl` 浮雕实体导出（`--stl`，严格流形 $\chi = 2$、正体积）**、**参考图逆向匹配与一键自动配色生成可编辑 `.rgm` 源码 `rugor match <photo.png> --emit-rgm`**、**42 套预设多维检索 `rugor search --has/--channel ...`**、**无缝 3D 位移 `.obj` 浮雕网格 `--obj`**、**游戏场景 4 合 1 PBR 材质图集/Trim-Sheet 打包器 `rugor atlas --items ... -> atlas_manifest.json`**、**Quixel Mixer 级全通道物理多材质混合器 `rugor mix` / `mix_pbr_materials`**、**大地形平铺重复感自相关与接缝梯度审计 `rugor inspect`**、**工作室 CI 批量构建流水线 `rugor batch <dir> --out <out> -> catalog.json`**、**Look-Dev 参数扫描横向对比图工具 `rugor sweep --param node.key=v1,v2,...`**、**美术质检 `--tile-check`（`tile_2x2.png`）与 `--contact-sheet`（2×3 `contact_sheet.png`）**、**物理正确 PBR `--mipmaps` 金字塔（线性光 sRGB + 单位法线 + Toksvig 粗糙度抗闪烁）**、**8/16-bit `--normal-format gl|dx` 法线坐标系精确切换**、多随机种子 **`--variants`** 批量合成、`emissive`、`clearcoat`、`bent_normal`、`anisotropy`、`subsurface` 厚度与 `opacity` 裁切），也支持通过 **`rugor from-image --tileable`** 将**任意非无缝 PNG 照片**一键提取为 100% 四方连续 PBR 材质，内置 **比特级 CSE+DNE 组合图优化器（`optimize_graph`）、技术美术逐节点剖析器（`rugor bench --res 512`）与 Mermaid/Graphviz DOT 节点图导出（`rugor graph --optimize`）**、**`rugor diff`** 语义+视觉 PSNR 对比，原生导出 **Khronos glTF 2.0 `.glb`（`KHR_materials_clearcoat` + `KHR_materials_anisotropy` + `emissiveTexture` + `alphaMode: MASK`）**、**OpenUSD `#usda 1.0` `UsdPreviewSurface`（`--usda` / `--usd`）**、**ASWF MaterialX v1.38 `.mtlx`（`--mtlx`）**、多选游戏引擎通道打包（`--pack orm|rma|unity|godot|all`）、零 CDN 交互式 HTML5 WebGL2 PBR 检视器（`--html`：支持透明裁切 `discard`、4 组 IBL 环境光、`1×–4×` 平铺与分屏对比）与精简 5 工具 MCP 服务器。

---

## 核心亮点与实测指标（`v1.4.46` — Apple M1，8 核 GPU / 8 核 CPU）

| 能力维度 | 目标预算 | **实测结果（`rugor v1.4.46`）** |
|---|---|---|
| **`lite` 二进制（`release-lite`，零 GPU，多核 CPU SIMD）** | `<= 855 KB` | **`849 KB`**（`869,424 bytes`，无损 zlib-9 静态资产压缩 + 共享行分配瘦身，暴降 **`-32.2 KB`**！） |
| **完整 GPU 二进制（`release-lite`，`wgpu 31` Metal/Vulkan/DX12）** | `<= 2.55 MiB` | **`2.48 MiB`**（`2,603,472 bytes`，同步下降 **`-16.0 KB`**） |
| **自定义通道打包（`--pack-expr`）、能量守恒多级 LOD（`--lods`）与无损 Mach-O 瘦身** | `>= 311` 测试 / `<= 855 KB` | 支持任意 3/4 通道表达式 `--pack-expr "R=ao,G=roughness,B=metallic,A=1-roughness"`（`<prefix>_packed.png` + MCP/`wasm_api`）+ 零重复求值多级 `--lods 256,128,64`（线性光 sRGB + 单位法线 + Toksvig 粗糙度抗闪烁 + `opacity` 覆盖率保持 -> `lod_<size>/`）+ `-Wl,-map` 无损瘦身（**312/312 全绿**！） |
| **300+ 测试里程碑、42 套 AAA 预设（`#41`/`#42` 原生透明裁切）与 WebGL2 检视器升级** | 302+ 测试 / 42 预设 | `perforated_speaker_grille` (#41) 与 `autumn_leaf_scatter` (#42) CPU/GPU 双 `100/100`（`< 0.015` MAE、非退化孔洞占比）+ HTML5 WebGL2 `alphaTest` `discard`、双面 `gl_FrontFacing`、棋盘格透明背景、`Opacity` 视图、4 组 IBL 环境光（`Studio`/`Warm Sunset`/`Cool Overcast`/`Dramatic Rim`）与 `1×–4×` 平铺（**303/303 全绿**！） |
| **第 12 PBR 通道（`opacity` 透明裁切）与五大引擎满贯（`--engine unreal\|blender\|godot\|unity\|threejs\|all`）** | 288+ 测试 / 五大引擎 | `opacity` 全栈贯通（RGBA PNG 精确 `0`/`255`、glTF `alphaMode: MASK`、OpenUSD `opacityThreshold`、MaterialX `geometry_opacity`/`opacity`、`fmt`/`ir`/`mix`、CPU↔GPU 一致）+ UE5 Editor Python (`_unreal.py`) 与 Blender 4 `Principled BSDF` (`_blender.py`) + Windows CRLF 纵深加固 |
| **五大引擎原生材质导出与版本差异热图（`--heatmap`）** | 280+ 测试里程碑 | 开箱即用 Godot 4 `.tres`、Unity `.mat`、Three.js `.mjs`、UE5 `.py` 与 Blender 4 `.py` + `rugor diff --heatmap` 伪彩热图（零偏差全黑 `0`，同步 `wasm_api`） |
| **水密二进制 `.stl` 3D 浮雕实体（`--stl`）与自动配色 `.rgm` 导出（`--emit-rgm`）** | 272+ 测试 / $\chi = 2$ 流形 | 100% 闭合二维流形 Z-up 毫米 `.stl`（`84+50F` 字节、孪生边严格 1:1 配对、精确 $V-E+F=2$、正体积）+ 参考图自动插入 `hsl_adjust` 写出规范可编辑 `.rgm`（同步 `wasm_api`） |
| **参考图逆向匹配（`rugor match`）、多维检索（`rugor search`）与 3D 浮雕网格（`--obj`）** | 265+ 测试 / >98% 精确命中 | 12 维视觉特征描述符 `rugor match <photo.png>`（**Top-1 自检索 `> 98%` 精确命中**）+ 零指针分类/通道检索 `rugor search [--has clearcoat\|subsurface\|emissive\|anisotropy]` + 水密周期 Wavefront `.obj` 3D 位移浮雕网格（`--obj`，法线误差 `< 1e-3`，同步 `wasm_api`） |
| **规范 `.rgm` 格式化重写器（`rugor fmt`）与双向无损 JSON Graph IR（`rugor ir`）** | 258+ 测试 / 40 预设零偏差 | 严格幂等拓扑格式化 `rugor fmt [--optimize] [--check] [-w]` + 无损 `DSL ↔ JSON Graph IR`（`version: 1`，全部 **40/40 预设** 精确往返且逐像素误差 `0.0`，同步 `wasm_api`） |
| **工作室 CI 质检卡点（`rugor validate`）与零 CDN HTML5 检视器升级** | 250+ 测试里程碑 | 支持单文件/递归目录/`--all-presets` CI 门禁（`--min-score`/`--max-dead-nodes`/`--max-periodicity`/`--strict` 非零退出）+ HTML5 分屏滑块对比、Studio/Outdoor/Warm 三套环境光与 1×/2×/3× 平铺 |
| **MaterialX `.mtlx` 全高级 PBR 对齐与零 `HashMap` 瘦身** | Lite 零 HashMap | 完整贯通 `open_pbr_surface` + `standard_surface`（`coat`/`coat_roughness`/`coat_IOR`、`subsurface`/`subsurface_scale`/`subsurface_color`、`specular_anisotropy`、`emission`/`emission_color` 与 `MAT_STD_*`），`rugor-lite` 彻底清零 `HashMap`/`HashSet` |
| **100 算子与 40 套预设历史双里程碑（`tufted_leather`、`rattan_weave`、`zellige`、`auto_levels` 与第 38–40 套预设）** | 100 算子 / 40 预设 / 240+ 测试 | 菱形拉扣真皮 `tufted_leather` + 藤编 `rattan_weave` + 摩洛哥八芒星 `zellige(height\|id\|mask)` + 自动动态范围 `auto_levels`（标量\|彩色）+ 锁子甲（`340 tok`）、扇形石板路（`352 tok`）与摩洛哥釉面马赛克（`367 tok`）全 `100/100` |
| **96 算子与 37 套预设（`chainmail`、`fan_cobble`、`lathe_spin` 与第 36–37 套预设）** | 96 算子 / 37 预设 / 230+ 测试 | 3D 深度排序 4-in-1 锁子甲 `chainmail(height\|mask)` + 欧洲扇形石板 `fan_cobble(height\|id)` + 同心 CNC 旋纹 `lathe_spin`（`< 0.015` MAE）+ 亮光碳纤维（`297 tok`）与翡翠沉金主板（`378 tok`）双 `100/100` |
| **93 算子套件（`carbon_fiber`、`circuit_board`、`tonemap` ACES/Reinhard）** | 93 算子 / 223+ 测试 | 2×2 斜纹 `carbon_fiber(height\|orient\|sheen)` + 无缝 45° PCB `circuit_board(height\|traces\|pads)` + 电影级 `tonemap(aces\|reinhard\|exposure)`（`< 0.015` MAE） |
| **90 算子与 35 套预设双里程碑（`rivets`、`bilateral_blur` 与第 34–35 套预设）** | 90 算子 / 35 预设 | 四型紧固件 `rivets(dome\|hex\|slotted\|phillips)` + 保边 `bilateral_blur`（`< 0.015` MAE）+ 教堂彩绘玻璃（`426 tok`）与铆接航空铝蒙皮（`422 tok`）双 `100/100` |
| **88 算子与 33 套预设（`stained_glass`、`crosshatch` 与 `agate_banded_geode`）** | 88 算子 / 33 预设 | 等宽 Voronoi 铅框 `stained_glass(height\|id\|lead)` + 整数晶格 `crosshatch`（`< 0.015` MAE）+ 玉髓条纹玛瑙晶洞 `agate_banded_geode`（`472 tok`，清漆+次表面，双 `100/100`） |
| **86 算子与 32 套预设（`diamond_plate`、`posterize_smooth` 与第 31–32 套预设）** | 86 算子 / 32 预设 | 正交 1/3/5 筋 `diamond_plate` + 抗锯齿 `posterize_smooth`（`< 0.015` MAE）+ 法式鱼骨胡桃木（`452 tok`）与工业五筋防滑钢板（`410 tok`）双 `100/100` |
| **84 算子与 200+ 测试里程碑（`chevron`、`unsharp_mask` 与 32 预设全检）** | 84 算子 / 200+ 测试 | 法式斜切鱼骨拼 `chevron(height\|id\|side)`（精确 50/50 左右分幅）+ 阈值保噪 `unsharp_mask`（标量/彩色 `< 0.015` MAE）+ 32 套预设 0 死节点与 `mix`/`atlas`/`sweep` 边界回归 |
| **82 算子自然风化套件（`non_uniform_blur`、`non_uniform_dir_blur` 与标量/彩色 `slope_blur`）** | 82 算子 / 190+ 测试 | 遮罩驱动变半径 `non_uniform_blur` + 定向 `non_uniform_dir_blur`（`blur_map=0` 误差 `< 1e-5` 严格恒等）+ 标量/彩色 `slope_blur(slope\|guide, min\|blur\|max)`（全图 100% 满足 `min <= blur <= max`，CPU↔GPU `< 0.015` MAE） |
| **多材质 PBR 图集 / Trim-Sheet 打包器（`rugor atlas`）** | 零偏差打包 + UV 清单 | 将 1–16 套 `.rgm`/预设拼合为全通道共享图集（`pack_material_atlas`、CLI `--items/--cols/--pack/--usda`、`wasm_api`）并输出 `atlas_manifest.json`（每象限逐像素 0 偏差 + 精确 `[0,1]²` UV） |
| **全通道物理材质混合器（`rugor mix`）与大地形重复感自相关审计** | 185 项双模式测试 | 高度优先 `mix_pbr_materials`（单位法线重归一化 `\|‖n‖-1\| < 0.02`，支持 CLI/`wasm_api`）+ `rugor inspect` `periodicity_index` 自相关与四边接缝梯度审计 |
| **80 算子与 30 预设双里程碑（`swirl`、`emboss`、176 测试）** | 80 算子 / 30 预设 / 175+ 测试 | 环面漩涡 `swirl`（标量\|彩色）+ 定向压花 `emboss`（`< 0.015` MAE）+ 测地线钛装甲（`381 tok`）与枯山水沙海（`267 tok`）双 `100/100` |
| **78 算子、28 套预设与 170+ 测试里程碑（`tri_tile`、`chromatic_shift`）** | 78 算子 / 28 预设 / 170+ 测试 | 正三角晶格 `tri_tile(height\|id\|dist)` + 亚像素色散 `chromatic_shift`（`< 0.015` MAE）+ 月壤玄武岩（`345 tok`）与窑变六角瓷砖（`365 tok`）双 `100/100` |
| **76 算子与工作室 CI `rugor batch`（`crater`、`hex_tile`、`catalog.json`）** | 76 算子 / 165+ 测试 | 环面溅射唇缘陨坑 `crater` + 精确周期六角砖 `hex_tile(height\|id\|dist)`（`< 0.015` MAE）+ `rugor batch` 目录级批量烘焙与 `catalog.json` 清单 |
| **74 算子与 160+ 测试里程碑：`ripple`、`channel_mix` 与第 26 套预设** | 74 算子 / 160+ 测试 | 多源环面干涉 `ripple` + 通道重排 `channel_mix`（`< 0.015` MAE）+ 人字拼微尘橡木 `herringbone_dusted_oak`（`406 tok`，0°/90° 交替木纹，CPU/GPU 双 `100/100`） |
| **72 算子：`herringbone`、`dust_accumulate` 与 Look-Dev `rugor sweep`** | 72 算子 / 扫参对比 | 四方无缝 `herringbone(height\|id\|orient)`（精确 50/50 朝向）+ 定向 `dust_accumulate`（`< 0.015` MAE）+ `rugor sweep` 横向对比图与指标表（支持 `wasm_api`） |
| **glTF 2.0 扩展（清漆+各向异性+自发光）与 25 套 AAA 预设里程碑** | 25 套 AAA 预设 | 二进制 PNG `.glb`（`KHR_materials_clearcoat` + `KHR_materials_anisotropy` + `emissiveTexture`）+ 锤纹青绿铜锈（`446 tok`）与泳池焦散马赛克（`378 tok`）双 `100/100` |
| **70 算子与 150+ 测试里程碑：`crystal_facets`、`edge_mask` 与第 23 套预设** | 70 算子 / 150+ 测试 | Voronoi 晶体切面 `crystal_facets` + 标量/彩色 Scharr `edge_mask`（`< 0.015` MAE）+ 阳极滚花钛金属（`335 tok`，CPU/GPU 双 `100/100`） |
| **CNC 滚花 `knurling`、折射焦散 `caustics` 与 `--tile-check`/`--contact-sheet`** | 68 算子 / 145 测试 | 菱形/直纹 CNC `knurling` + 多倍频 `caustics`（`< 0.015` MAE）+ 四象限逐像素相等 `tile_2x2.png` 与 2×3 `contact_sheet.png`（支持 `wasm_api`） |
| **CSE+DNE 组合优化器、逐节点 `rugor bench` 剖析与第 21–22 套预设** | 22 预设 / 140+ 测试 | 比特级 `optimize_graph`（CSE+DNE）+ `rugor bench` 热点/MPix/s + 石板屋顶瓦（`409 tok`）与雨痕清水混凝土（`351 tok`）双 `100/100` |
| **DNE 优化器、`rugor graph`（Mermaid/DOT）、`flow_warp` 与 `scales`** | 66 算子 / 135 测试 | 比特级 `optimize_graph_dne` + `rugor graph --format mermaid\|dot` + 顺坡流挂 `flow_warp` 与叠压瓦片 `scales`（`< 0.015` MAE） |
| **OpenUSD `--usda`（`UsdPreviewSurface`）与 20 套 AAA 预设里程碑** | 20 预设 / 130+ 测试 | 严格 `sRGB`/`raw` + `fallback` + 法线 `scale/bias` + `clearcoatRoughness`（`export_usda`/`wasm_api`）+ 威尼斯水磨石（`501 tok`）与锈蚀瓦楞铁皮（`482 tok`）双 `100/100` |
| **64 算子（$2^6$）：`shape_splatter`、`color_balance` 与第 18 套预设** | 64 算子 / 18 预设 | 环面自由散布 `shape_splatter(circle\|square\|diamond\|pebble)` + 三段式 `color_balance` + 卡拉卡塔金脉大理石 `calacatta_gold_marble`（`487 tok`，CPU/GPU 双 `100/100`） |
| **方差保持无缝自愈 `tile_heal` 与大理石矿脉 `marble_veins` + `--tileable`** | 62 算子 / 120+ 测试 | Heitz-Neyret VPB `tile_heal(diamond\|hex)`（边界接缝降幅 `> 85%` 且保持对比度）+ 周期性 `marble_veins`（`< 0.015` MAE） |
| **物理正确 PBR `--mipmaps`（Toksvig 抗闪烁）与第 16–17 套预设** | 17 套 AAA 预设 | 线性 sRGB (`~188` 棋盘格)、单位法线、Toksvig 粗糙度方差融合 + 冲孔拉丝铝 (`358 tok`) 与青苔卵石 (`421 tok`) 双 `100/100` |
| **60 算子里程碑：`gabor_noise`、精确 EDT/JFA `distance` 与 `halftone`** | 60 四方连续算子 | SIGGRAPH 带限 `gabor_noise`、O(N) EDT/环面 JFA `distance(outside\|inside\|signed)` 与整数晶格 `halftone`（`< 0.015` MAE） |
| **物理高度混合 `height_blend` / 微划痕 `scratches` + `--normal-format gl\|dx`** | 57 算子 / 零误差翻转 | 低洼优先 `height_blend` + 弧形微划痕 `scratches`（`< 0.015` MAE）+ 8/16-bit 法线精确 `G_dx == max - G_gl` |
| **游戏引擎通道打包（`--pack orm\|rma\|unity`）与第 14–15 套预设** | 15 套 AAA 预设 | 逗号多选 `packed_orm.png` / `packed_rma.png` / `packed_maskmap.png` + `wasm_api` + 胡桃木拼花 (`513 tok`) 与 3/1 丹宁 (`433 tok`) 双 `100/100` |
| **年轮木纹 `wood_grain` / 织物 `fabric_weave` + `inspect` 分位数诊断** | 55 算子 / 100+ 测试 | 年轮木节 `wood_grain`、5 组织 4 输出 `fabric_weave`、`weave` 3/1 斜纹，以及 `p05/p50/p95` 与截断自动预警 |
| **保边风格化（`kuwahara`）与第 13 套预设（`kintsugi_cracked_porcelain`）** | 53 算子 / 13 预设 | 四象限环面 `kuwahara`（标量/彩色 CPU/GPU `< 0.015` MAE）+ 金缮裂纹青瓷（`517 tok`，CPU/GPU 双 `100/100`） |
| **Voronoi 断裂网络（`cracks`）与 4 尺度曲率（`curvature_ms`）** | 52 算子里程碑 | 多倍频域扭曲/渐细裂纹 `cracks` + 4 尺度 8 采样环 `curvature_ms(both\|convex\|concave)`，CPU/GPU `< 0.015` MAE |
| **2D 调色盘映射（`gradient_dynamic`）与 Bayer 量化（`quantize`）** | 50 算子里程碑 | `gradient_dynamic(src, gradient, axis=u\|v, v_pos)` + `quantize(steps, dither, softness)`，CPU/GPU `< 0.015` MAE |
| **浏览器 WASM 零文件 I/O 公共内存 API（`src/wasm_api.rs`）** | 零警告 `wasm32` | `synthesize_and_audit_json`、`inspect_dsl_json`、`diff_dsl_json`、`render_preview_png_bytes`、`export_glb_bytes`、`export_mtlx_string`、`export_usda_string` |
| **第 12 套旗舰预设（`damascus_forged_steel`，394 tokens）** | CPU/GPU 双满分 | 融合 `reaction_diffusion` + `dir_blur` + RNM `normal_blend` + `hsl_adjust` + `anisotropy` + `clearcoat`（`100/100`） |
| **Gray-Scott 反应扩散（`reaction_diffusion`）与定向模糊（`dir_blur`）** | CPU 与 WGSL GPU 对齐 | 环面 2D PDE（GPU `f32x2` 双缓冲，珊瑚/地衣/大马士革钢）+ 定向运动模糊（`< 0.015` MAE） |
| **周期性形态学滤波（`morphology`：`dilate`/`erode`/`open`/`close`）** | CPU 与 WGSL GPU 对齐 | 四边环面无缝 `disk`/`box` 结构元（`1..=8` px），支持标量与彩色（`< 0.015` MAE） |
| **语义与视觉 PSNR 差分（`rugor diff`）** | 视效回归量化门禁 | 节点/参数/输出/Token 结构差异 + 可选 `--res N` 逐通道 MAE/RMSE/PSNR (dB) 与审计分差 |
| **HSL 调色节点（`hsl_adjust`：色相/饱和度/亮度/对比度/曝光）** | CPU 与 WGSL GPU 对齐 | 精确 RGB↔HSL 调色（`< 0.015` MAE，单参数 AI 视效调色，无需重写十六进制色带） |
| **100% 内存安全与生产零 Panic 加固** | 0 `unsafe` / 0 `.unwrap()` | **`#![forbid(unsafe_code)]`**（`0` 处 `unsafe`）+ **生产 `0` 处 `.unwrap()/.expect()`** + 8K GPU 显存上限保护 |
| **重定向法线混合（`normal_blend`: RNM / UDN / Whiteout）** | CPU 与 WGSL GPU 对齐 | Barré-Brisebois & Hill 精确 RNM（`< 0.015` MAE，单位长度 `< 0.002`，严格保证 `+Z` 半球） |
| **16-Bit 切线法线 PNG（`--normal-16bit`）与批量变体（`--variants N`）** | 消除镜面色阶断层 | 16-bit RGB PNG（量化误差 `< 1e-4`）+ 单次热态 GPU 批量输出 `variant_0..N` 与 `batch_manifest.json` |
| **8K（`8192×8192`，6710 万像素）Metal GPU 合成** | 内存安全 8K | `brushed_titanium` 8K 6 通道热态 **`1,247 ms`（GPU 核 `841 ms`）**，`score=100/100` |
| **次表面厚度烘焙（`height_to_thickness`）+ `subsurface` 通道** | 多达 11 通道 PBR | 反转高度地平线厚度烘焙（CPU/GPU `< 0.015` MAE）+ PNG/EXR/MaterialX/USD + 光追背光次表面散射 |
| **静态 DAG 诊断子命令（`rugor inspect`）** | 零合成即时诊断 | 输出 DAG 深度、活跃节点数、算子直方图、Token 估算、通道列表及预估 CPU/GPU 内存（支持 `--json`） |
| **OpenUSD `#usda 1.0` 原生材质导出（`--usd`）** | Solaris / Omniverse / VisionOS | 标准 `UsdPreviewSurface` + `UsdUVTexture` + UV 映射 `ShaderBall` 球体（覆盖全核心及扩展通道） |
| **周期性样条描边节点（`spline_stroke`）** | CPU 与 WGSL GPU 对齐 | 环面三次 Bézier / Catmull-Rom / Polyline SDF（`< 0.015` MAE），适用于焊缝、电路走线、缝线与路标 |
| **扩展 `anisotropy` PBR 通道 + 各向异性 GGX 光追** | 拉丝金属 / 碳纤维 | `output { anisotropy: ... }` 全链路打通 PNG/EXR/MaterialX/USD 及内置 Burley 各向异性 GGX 光追器 |
| **Deliot & Heitz (2019) 六边形随机平铺 + `from-image` 照片转 PBR** | 任意 PNG → 满分 PBR | `stochastic_tile`（`seam_mse < 0.001`）+ `delight` + `rugor from-image` + MCP `image_path`（`100/100`） |
| **ASWF MaterialX v1.38 `.mtlx` 导出（`--mtlx`）** | 影视 / USD 标准 | `<open_pbr_surface>` + `<standard_surface>` + `<displacement>` + `<tiledimage>`（含 `subsurface_weight` 与 `specular_roughness_anisotropy`） |
| **过程化节点算子库（CPU↔GPU 数值一致性 `< 0.015` MAE）** | 100 算子里程碑 | **100 个 100% 四方连续节点**（含 `tufted_leather`、`rattan_weave`、`zellige`、`auto_levels`、`chainmail`、`fan_cobble`、`lathe_spin`、`carbon_fiber`、`circuit_board`、`tonemap`、`rivets`、`bilateral_blur`、`stained_glass`、`crosshatch`、`diamond_plate`、`posterize_smooth`、`chevron`、`unsharp_mask`、`non_uniform_blur`、`non_uniform_dir_blur`、标量/彩色 `slope_blur`、`swirl`、`emboss`、`tri_tile`、`chromatic_shift`、`crater`、`hex_tile`、`ripple`、`channel_mix`、`herringbone`、`dust_accumulate`、`crystal_facets`、`edge_mask`、`knurling`、`caustics`、`flow_warp`、`scales`、`shape_splatter`、`color_balance`、`tile_heal`、`marble_veins`、`gabor_noise`、`distance`、`halftone`、`height_blend`、`scratches`、`wood_grain`、`fabric_weave`、`weave`、`kuwahara`、`cracks`、`curvature_ms`、`gradient_dynamic`、`quantize`、`reaction_diffusion`、`dir_blur`、`morphology`、`hsl_adjust`、`normal_blend`、`height_to_thickness`、`spline_stroke`、`stochastic_tile`、`delight`、`height_to_bent_normal`、`multi_dir_warp`、`flood_fill_*` 等） |
| **声明式 `.rgm` DSL Token 占用** | `< 1,000` tokens | **42 套旗舰 AAA 预设均在 `202 – 627` tokens** |
| **跨平台 CI 与自动化测试（零警告）** | 311+ 测试 | **312/312 测试全绿**（194 项单元 + 118 项集成；Linux + macOS + Windows + `wasm32` CI + 自动化 Release 二进制） |
| **MCP 协议集成** | 精简 5 工具 stdio | `rugor_describe`, `rugor_generate`（支持 DSL/预设/`image_path` 与 `usd`/`mtlx`/`html`/`normal_16bit`）, `rugor_eval`, `rugor_preview`, `rugor_patch` |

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
# 完整 GPU 计算版（wgpu Metal/Vulkan/DX12，100% 安全 Rust）-> ~2.45 MiB
cargo build --profile release-lite --features gpu

# 零 GPU 纯 CPU 多核 SIMD 轻量版 -> ~833 KB
cargo build --profile release-lite --no-default-features
```

### 2. 生成 4K/8K PBR 贴图、语义+PSNR 对比（`diff`）、批量变体（`--variants`）与 OpenUSD

```bash
# 静态诊断 .rgm 图谱结构 & 量化对比两份材质的节点参数与逐通道 PSNR/MAE
./target/release-lite/rugor inspect --preset weathered_brick -r 4096 --json
./target/release-lite/rugor diff old.rgm new.rgm --res 256 --json

# 单次热态 GPU 批量合成 4 套不同随机种子变体 + 16-bit 无断层法线 PNG + batch_manifest.json
./target/release-lite/rugor generate --preset brushed_titanium -r 2048 --variants 4 --normal-16bit -o ./out/ti_batch

# 标准 4K 材质 + 32-bit OpenEXR + OpenUSD (.usda) + MaterialX (.mtlx) + 光追预览球
./target/release-lite/rugor generate --preset weathered_brick -r 4096 -o ./out/brick --exr --usd --mtlx --preview

# 将任意非无缝 PNG 照片一键提取为 100% 四方连续 PBR + .glb + .usda + .mtlx + .html！
./target/release-lite/rugor from-image ./photo_brick.png -r 2048 -o ./out/photo_pbr --tile --usd --mtlx --html --write-rgm ./out/photo.rgm

# 周期性 flood_fill 板岩青石板 + Unity HDRP MaskMap + Unreal ORM + HTML5 检视器 + OpenUSD
./target/release-lite/rugor generate --preset slate_flagstone_courtyard -r 2048 --pack all --html --usd --mtlx -o ./out/flagstone

# 1K -> 8K (8192x8192) GPU 内存安全基准测试
./target/release-lite/rugor bench --preset brushed_titanium --8k
```

输出产物：
- 核心 6 通道 PNG：`*_albedo.png`（sRGB）、`*_normal.png`（OpenGL `+Y` 或 DirectX `-Y`）、`*_roughness.png`、`*_metallic.png`、`*_height.png`（**16-bit 零阶梯高度图**）、`*_ao.png`
- 多引擎通道打包（`--pack`）：
  - `unreal`（默认）：`*_orm.png`（R=AO, G=Roughness, B=Metallic）
  - `unity`：`*_maskmap.png`（Unity HDRP/URP RGBA8：R=Metallic, G=AO, B=Detail/Height, A=Smoothness）
  - `godot`：`*_orm.png` + 强制 OpenGL `+Y` 的 `*_normal_gl.png`
  - `all`：同时导出 `*_orm.png` 与 `*_maskmap.png`
- 扩展 PBR 通道（当 `.rgm` 的 `output` 块声明时自动导出）：`*_emissive.png`（sRGB）、`*_clearcoat.png`（8-bit 灰度）、`*_bent_normal.png`（切线空间未遮挡天空方向法线）、`*_anisotropy.png`（8-bit 线性各向异性强度）、`*_subsurface.png`（8-bit 线性次表面/厚度权重）
- 无损 HDR OpenEXR（`--exr`）：所有启用通道对应的 32-bit float OpenEXR 2.0（ZIPS 压缩）
- OpenUSD `#usda 1.0`（`--usd` -> `*.usda`）：含 UV 映射 `ShaderBall` 球体、`UsdPreviewSurface`、`UsdPrimvarReader_float2` 与全通道 `UsdUVTexture` 绑定（一键导入 Houdini Solaris / Omniverse / RealityKit / Blender / UE5）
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
1. `rugor_describe` — 查询全部 100 个过程化节点算子、参数规格、后端状态与 40 套 AAA 旗舰预设
2. `rugor_generate` — 支持由 `.rgm` DSL、内置预设或原始 PNG 照片（`image_path` 一键 Photo-to-PBR）生成正方形与非正方形多达 11 通道 PBR 贴图、OpenUSD `.usda`、MaterialX `.mtlx`、引擎打包（`pack`）、EXR/`.glb` 及 `--html` 检视器导出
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
