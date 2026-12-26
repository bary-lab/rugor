# Competitor Analysis — Procedural 4K PBR Material Node Engines

> Research Date: 2026-12-27 | Project: **`rugor`** (5-letter collision-free name on both GitHub & crates.io; from Latin *rūga* / surface rugosity + *-or*)

---

## 1. Executive Summary & Market Gap

Procedural Physically Based Rendering (PBR) material authoring is currently split between **multi-gigabyte subscription monopolies**, **GUI-bound open-source desktop suites**, and **fragile Python/MCP glue layers** that still require launching a multi-GB commercial host process.

Exhaustive teardown of commercial incumbents, open-source node engines, MCP wrappers, and the Rust graphics ecosystem confirms a wide-open structural vacuum:

> **No existing open-source pure-Rust engine delivers ALL FIVE of the following simultaneously:**
> 1. **Dual-tier extreme compactness (`release-lite`)**: a `<= 1.2 MB` zero-GPU multi-core CPU SIMD binary (`lite`) AND a `<= 4.5 MB` cross-platform `wgpu` (Metal/Vulkan/DX12) GPU Compute binary (`gpu`).
> 2. **100-millisecond-class 4K (`4096×4096`) seamless 6-channel PBR generation** (`albedo`, `normal`, `roughness`, `metallic`, `height`, `ao` + packed `ORM`) with mathematically enforced 4-way periodicity on every node.
> 3. **Substance-grade procedural operator depth**: 4D torus-mapped FBM, periodic Voronoi (`F1`/`F2`/`F2-F1`/cell ID), Tile Generator (brick/herringbone/hex/scales with random height, rotation, edge chipping), Weave (plain/twill carbon/satin), Anisotropic Scratch (linear/concentric lathe), Directional Warp, Slope Blur (erosion/chipping), Multi-Directional Bevel, Histogram Scan/Range, Sobel/Scharr Normal (`+Y`/`-Y`), Multi-Directional Horizon AO, Curvature edge-wear, and Water/Moss/Rust weathering masks.
> 4. **Industrial export + built-in visual verification**: 8/16-bit PNG, 32-bit float OpenEXR, Khronos glTF 2.0 `.glb` shader ball (directly verified in Blender & `bary`), plus a built-in Cook-Torrance GGX PBR raytraced material-ball renderer.
> 5. **AI-native closed loop**: compact `< 1,000`-token declarative `.rgm` DSL + Slim 5-tool MCP stdio server + deterministic `eval --autofix` physical auditing (seam MSE continuity, tangent normal unit length & `+Z`, dielectric/conductor albedo luminance calibration, roughness floor, energy conservation).

---

## 2. Deep Teardown of Incumbents & Competitors

### 2.1 Adobe Substance 3D Designer (`.sbs` / `.sbsar`)
- **Positioning**: Industry-standard node-based procedural PBR material authoring suite.
- **Pricing**: Subscription lock-in — **Substance 3D Texturing Plan ~\$24.99/mo (\$249.88/yr)**, **Substance 3D Collection ~\$59.99/mo (\$599.88/yr)**, **Teams \$119.99/mo/seat**.
- **Footprint & Hardware Floor**: Official Adobe specification recommends **30–50 GB SSD storage** (up to 70 GB heavy workloads), 16–32 GB RAM, and 8 GB dedicated VRAM. Proprietary binary runtime (`Substance Engine`) required to evaluate `.sbsar` archives.
- **Weaknesses for AI & Modern Pipelines**:
  - `.sbs` XML graphs are tens of thousands of tokens of GUI coordinates, GUIDs, and UID wiring — completely hostile to LLM generation, Git diffing, and CI headless execution.
  - No native deterministic PBR physics audit/autofix loop.
  - Heavy licensing friction blocks automated serverless/CI material pipelines and autonomous AI asset generation.

### 2.2 Material Maker (Godot Engine)
- **Positioning**: Leading free open-source Substance Designer alternative built on Godot Engine (`rodzLabs/material-maker`).
- **Architecture**: Compiles node graphs to GLSL fragment shaders rendered through Godot's viewport/runtime.
- **Strengths**: Generous open-source community library, GLSL extensibility, game-engine export presets.
- **Weaknesses**:
  - Ships with the full **Godot runtime (~150+ MB bundle)**; cannot run as a sub-5MB static CLI or zero-GPU CPU headless tool on build servers without display/GPU context hurdles.
  - `.ptex` JSON saves embed GUI layout metadata and verbose shader bodies (typically 3,000–15,000+ tokens per material).
  - Lacks native Slim MCP server, lacks deterministic seam-MSE / PBR energy-conservation `eval --autofix`, and lacks built-in headless glTF 2.0 `.glb` shader-ball + offline PBR raytraced audit outputs.

### 2.3 Blender Shader Nodes (Cycles / Eevee Baking)
- **Positioning**: General-purpose 3D DCC shader graph (`300 MB – 1 GB+` install).
- **Structural Mismatch for Seamless 4K PBR Texture Synthesis**:
  - Built for 3D mesh shading rather than periodic 2D texture synthesis: procedural noise/Voronoi nodes are 3D spatial and **do not tile seamlessly** without intricate 4D/torus manual coordinate math.
  - **Fragmented PBR baking**: No native Metallic bake pass in Cycles (requires Emission shader hacks); Normal/AO/Curvature baking requires multi-pass Cycles raytracing that takes **tens of seconds to minutes at 4K** and risks OOM.
  - **Missing signature 2D erosion operators**: No native Slope Blur, Directional Warp, Tile Generator with mortar/chipping, Multi-Directional Bevel, or Histogram Scan.

### 2.4 `substance-designer-mcp` & `dcc-mcp-substancedesigner`
- **Repositories**: `matthieuhuguet/substance-designer-mcp`, `yamahigashi/dcc-mcp-substancedesigner`.
- **Architecture**: Python/MCP bridge scripts that drive Adobe Substance 3D Designer via its internal Python API (`sd` module) over sockets/IPC.
- **Critical Flaw**: **Zero standalone execution capability.** They still depend on an actively running, licensed, multi-GB GUI instance of Adobe Substance 3D Designer. They inherit all subscription costs, heavy RAM/VRAM footprints, brittle UI session state, and lack closed-loop physical verification (`eval --autofix`).

### 2.5 TextureLab (`njbrown/texturelab`)
- **Architecture**: Open-source C++ / Qt desktop procedural texture generator inspired by Substance Designer.
- **Weaknesses**: Desktop GUI-bound (Qt runtime dependency), smaller node library (lacks full Substance weathering/erosion & curvature/HBAO pipelines), limited maintenance velocity, no headless CLI/DSL, no AI MCP server, no automated PBR physics verifier or glTF `.glb` export.

### 2.6 Rust Ecosystem (`Texelith` / `Surface Labs`, `noise-rs`, misc. crates)
- **`Thyke/Texelith` & `Surface Labs` (`surfacelabs.app`)**:
  - Notable native Rust + `wgpu` desktop texture studio (Surface Labs provides a fast GPU engine and recently introduced headless CLI/MCP tooling around its `.surfacelabs` format).
  - **Key Gaps vs. `rugor`**: Closed/early-access commercial product ecosystem built around a desktop GUI studio rather than a zero-dependency sub-4.5 MB single-binary open engine; lacks a sub-1.2 MB pure-CPU SIMD `lite` tier for GPU-less CI/containers; lacks a `< 1,000`-token human/LLM-native declarative text DSL with semantic patching; lacks a deterministic PBR physical & seamless-MSE `eval --autofix` verifier; lacks built-in Cook-Torrance raytraced material ball + Khronos `.glb` export verified against `bary`.
- **`noise-rs` / `fastnoise-lite` / `bracket-noise`**: Pure low-level scalar noise libraries — no DAG node compiler, no GPU compute pipeline, no PBR material operators (Slope Blur, HBAO, Curvature, Tile Gen, Bevel), no exporters, no AI tooling.

---

## 3. Side-by-Side Comparison Matrix

| Dimension | Substance 3D Designer | Material Maker | Blender Baking | `substance-designer-mcp` | TextureLab | Surface Labs / Texelith | **`rugor` (Ours)** |
|---|---|---|---|---|---|---|---|
| **License / Cost** | \$25–\$120/mo Proprietary | MIT Open Source | GPL Open Source | MIT (needs paid SD!) | MIT (C++/Qt) | Closed Early Access / Desktop | **MIT/Apache-2.0 Pure Rust** |
| **Binary / Install Size** | 30–50 GB SSD rec. | ~150+ MB (Godot) | ~400 MB–1 GB | Python + 30 GB SD | ~80+ MB (Qt) | Desktop App Bundle | **`<= 1.2 MB` (lite) / `<= 4.5 MB` (GPU)** |
| **4K 6-Ch Speed** | Fast (GPU) | Medium (GLSL) | Slow (Cycles: 20–120s) | Depends on SD GUI | Medium | Fast (`wgpu`) | **100ms-class (`wgpu` Metal/Vulkan/DX12)** |
| **Zero-GPU CPU SIMD Mode** | No (8 GB VRAM rec.) | No (OpenGL/Vulkan) | Slow CPU Cycles | No | No | No (`wgpu` req.) | **Yes (`lite` multi-core SIMD)** |
| **100% Enforced Seamlessness** | Yes | Mostly | Manual UV hacks | Via SD | Yes | Yes | **Mathematically enforced + MSE audit** |
| **Substance Erosion Ops (Slope Blur / HBAO / Curvature / Bevel)** | Full | Partial | Missing native | Via SD | Partial | Growing | **Full native CPU + GPU parity** |
| **Compact `< 1k`-Token DSL** | No (`.sbs` XML) | No (`.ptex` JSON) | No (`.blend`) | No | No | No (`.surfacelabs`) | **Yes (`.rgm`, ~150–350 tokens)** |
| **Built-In Slim MCP Server** | No | No | External plugins | Wrapper only | No | App-coupled | **Built-in 5-tool zero-dep stdio** |
| **Deterministic `eval --autofix`** | No | No | No | No | No | No | **Yes (Seam MSE + Normal + PBR Range)** |
| **Industrial `.glb` + PBR Ball** | Export / 3D Viewport | Viewport | Manual setup | No | Viewport | Viewport | **Headless `.glb` + EXR + GGX Raytracer** |

---

## 4. Naming Verification (`rugor`)

- **Name**: `rugor` (5 letters, lowercase ASCII).
- **Etymology**: Latin *rūga* (surface ridge/relief, root of *rugosity* — the quantitative physical metric of surface micro-roughness in tribology & BRDF physics) + agentive suffix *-or*.
- **Collision Verification (2026-12-27)**:
  - `crates.io/api/v1/crates/rugor`: **HTTP 404 (Available)**.
  - GitHub Repository Name Search (`rugor in:name`): **0 exact repository matches**.
