//! Compact declarative `.rgm` (Rugor Material DSL) parser, AST, validator, formatter, and semantic patcher.
//! Designed to represent full AAA 6-channel PBR material graphs in ~150–400 tokens (< 1,000 tokens).

use crate::image::{linear_rgb_to_hex, parse_hex_color_linear, NormalFormat};
use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;

#[derive(Debug, Clone)]
pub struct MaterialGraph {
    pub name: String,
    pub width: u32,
    pub height: u32,
    pub normal_format: NormalFormat,
    pub seed: u32,
    pub nodes: Vec<NodeDef>,
    pub output: PbrOutputRefs,
}

impl MaterialGraph {
    pub fn resolution(&self) -> (u32, u32) {
        (self.width, self.height)
    }
}

/// Parse either a square resolution `"1024"` or a non-square trim-sheet resolution `"2048x1024"`.
pub fn parse_res_spec(raw: &str) -> Result<(u32, u32), String> {
    let s = raw.trim();
    if let Some((w_s, h_s)) = s.split_once('x').or_else(|| s.split_once('X')) {
        let w: u32 = w_s
            .trim()
            .parse()
            .map_err(|_| format!("invalid width in resolution '{raw}'"))?;
        let h: u32 = h_s
            .trim()
            .parse()
            .map_err(|_| format!("invalid height in resolution '{raw}'"))?;
        if !(64..=8192).contains(&w) || !(64..=8192).contains(&h) {
            return Err("resolution width and height must be between 64 and 8192".to_string());
        }
        Ok((w, h))
    } else {
        let r: u32 = s
            .parse()
            .map_err(|_| format!("invalid resolution '{raw}'"))?;
        if !(64..=8192).contains(&r) {
            return Err("res must be between 64 and 8192".to_string());
        }
        Ok((r, r))
    }
}

#[derive(Debug, Clone)]
pub struct NodeDef {
    pub id: String,
    pub op: String,
    pub args: Vec<(String, ArgVal)>,
}

#[derive(Debug, Clone)]
pub enum ArgVal {
    Float(f32),
    Ident(String),
    Color([f32; 3]),
    Stops(Vec<(f32, [f32; 3])>),
    Curve(Vec<(f32, f32)>),
}

#[derive(Debug, Clone)]
pub struct PbrOutputRefs {
    pub albedo: String,
    pub normal: String,
    pub roughness: String,
    pub metallic: String,
    pub height: String,
    pub ao: String,
    pub emissive: Option<String>,
    pub clearcoat: Option<String>,
    pub bent_normal: Option<String>,
    pub anisotropy: Option<String>,
    pub subsurface: Option<String>,
}

impl NodeDef {
    pub fn get_arg(&self, key: &str) -> Option<&ArgVal> {
        self.args.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    pub fn get_f32(&self, key: &str, default: f32) -> f32 {
        match self.get_arg(key) {
            Some(ArgVal::Float(v)) => *v,
            _ => default,
        }
    }

    pub fn get_u32(&self, key: &str, default: u32) -> u32 {
        match self.get_arg(key) {
            Some(ArgVal::Float(v)) => (*v).max(0.0).round() as u32,
            _ => default,
        }
    }

    pub fn get_str<'a>(&'a self, key: &str, default: &'a str) -> &'a str {
        match self.get_arg(key) {
            Some(ArgVal::Ident(s)) => s.as_str(),
            _ => default,
        }
    }

    pub fn get_ref(&self, key: &str) -> Option<&str> {
        match self.get_arg(key) {
            Some(ArgVal::Ident(s)) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn get_color(&self, key: &str, default: [f32; 3]) -> [f32; 3] {
        match self.get_arg(key) {
            Some(ArgVal::Color(c)) => *c,
            _ => default,
        }
    }

    pub fn get_stops(&self, key: &str) -> Vec<(f32, [f32; 3])> {
        match self.get_arg(key) {
            Some(ArgVal::Stops(s)) => s.clone(),
            _ => vec![(0.0, [0.05, 0.05, 0.05]), (1.0, [0.75, 0.75, 0.75])],
        }
    }

    pub fn get_curve(&self, key: &str) -> Vec<(f32, f32)> {
        match self.get_arg(key) {
            Some(ArgVal::Curve(pts)) => pts.clone(),
            _ => vec![(0.0, 0.0), (1.0, 1.0)],
        }
    }

    pub fn set_arg(&mut self, key: &str, val: ArgVal) {
        if let Some(pair) = self.args.iter_mut().find(|(k, _)| k == key) {
            pair.1 = val;
        } else {
            self.args.push((key.to_string(), val));
        }
    }

    /// Return all referenced node IDs for dependency topological sorting.
    pub fn input_refs(&self) -> Vec<&str> {
        let mut refs = Vec::new();
        for (k, v) in &self.args {
            if is_input_port_for_op(&self.op, k)
                && let ArgVal::Ident(id) = v
            {
                refs.push(id.as_str());
            }
        }
        refs
    }
}

impl MaterialGraph {
    /// Validate DAG acyclicity, node references, known ops, and return topological evaluation order.
    pub fn topo_order(&self) -> Result<Vec<usize>, String> {
        let mut id_to_idx: HashMap<&str, usize> = HashMap::new();
        for (idx, n) in self.nodes.iter().enumerate() {
            if !is_known_op(&n.op) {
                return Err(format!("unknown node op '{}' on node '{}'", n.op, n.id));
            }
            if id_to_idx.insert(n.id.as_str(), idx).is_some() {
                return Err(format!("duplicate node id '{}'", n.id));
            }
        }

        // Validate output channel references
        for (ch, r) in [
            ("albedo", self.output.albedo.as_str()),
            ("normal", self.output.normal.as_str()),
            ("roughness", self.output.roughness.as_str()),
            ("metallic", self.output.metallic.as_str()),
            ("height", self.output.height.as_str()),
            ("ao", self.output.ao.as_str()),
        ] {
            if !id_to_idx.contains_key(r) {
                return Err(format!("output.{ch} references unknown node '{r}'"));
            }
        }
        if let Some(ref em) = self.output.emissive
            && !id_to_idx.contains_key(em.as_str())
        {
            return Err(format!("output.emissive references unknown node '{em}'"));
        }
        if let Some(ref cc) = self.output.clearcoat
            && !id_to_idx.contains_key(cc.as_str())
        {
            return Err(format!("output.clearcoat references unknown node '{cc}'"));
        }
        if let Some(ref bn) = self.output.bent_normal
            && !id_to_idx.contains_key(bn.as_str())
        {
            return Err(format!("output.bent_normal references unknown node '{bn}'"));
        }
        if let Some(ref an) = self.output.anisotropy
            && !id_to_idx.contains_key(an.as_str())
        {
            return Err(format!("output.anisotropy references unknown node '{an}'"));
        }
        if let Some(ref sss) = self.output.subsurface
            && !id_to_idx.contains_key(sss.as_str())
        {
            return Err(format!("output.subsurface references unknown node '{sss}'"));
        }

        // DFS topological sort with cycle detection
        let n = self.nodes.len();
        let mut state = vec![0u8; n]; // 0=unvisited, 1=visiting, 2=done
        let mut order = Vec::with_capacity(n);

        fn dfs(
            u: usize,
            nodes: &[NodeDef],
            id_to_idx: &HashMap<&str, usize>,
            state: &mut [u8],
            order: &mut Vec<usize>,
        ) -> Result<(), String> {
            state[u] = 1;
            for dep_id in nodes[u].input_refs() {
                let &v = id_to_idx.get(dep_id).ok_or_else(|| {
                    format!("node '{}' references unknown node '{}'", nodes[u].id, dep_id)
                })?;
                if state[v] == 1 {
                    return Err(format!(
                        "cycle detected in node graph involving '{}' -> '{}'",
                        nodes[u].id, dep_id
                    ));
                }
                if state[v] == 0 {
                    dfs(v, nodes, id_to_idx, state, order)?;
                }
            }
            state[u] = 2;
            order.push(u);
            Ok(())
        }

        for i in 0..n {
            if state[i] == 0 {
                dfs(i, &self.nodes, &id_to_idx, &mut state, &mut order)?;
            }
        }
        Ok(order)
    }

    pub fn node_mut(&mut self, id: &str) -> Option<&mut NodeDef> {
        self.nodes.iter_mut().find(|n| n.id == id)
    }

    pub fn node(&self, id: &str) -> Option<&NodeDef> {
        self.nodes.iter().find(|n| n.id == id)
    }

    /// Approximate LLM token count (whitespace + punctuation split heuristic).
    pub fn estimated_tokens(&self) -> usize {
        let dsl = self.to_dsl();
        estimate_tokens(&dsl)
    }

    /// Canonical compact `.rgm` DSL serialization (round-trip lossless).
    pub fn to_dsl(&self) -> String {
        let mut out = String::with_capacity(1024);
        let _ = writeln!(out, "material \"{}\" {{", self.name);
        if self.width == self.height {
            let _ = writeln!(out, "  res: {}", self.width);
        } else {
            let _ = writeln!(out, "  res: {}x{}", self.width, self.height);
        }
        let _ = writeln!(out, "  normal_format: {}", self.normal_format.as_str());
        let _ = writeln!(out, "  seed: {}", self.seed);
        out.push('\n');
        for node in &self.nodes {
            let _ = write!(out, "  {} = {}(", node.id, node.op);
            for (i, (k, v)) in node.args.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                if k == "_0" {
                    format_arg_val(v, &mut out);
                } else {
                    let _ = write!(out, "{k}=");
                    format_arg_val(v, &mut out);
                }
            }
            out.push_str(")\n");
        }
        out.push('\n');
        out.push_str("  output {\n");
        let _ = writeln!(out, "    albedo: {}", self.output.albedo);
        let _ = writeln!(out, "    normal: {}", self.output.normal);
        let _ = writeln!(out, "    roughness: {}", self.output.roughness);
        let _ = writeln!(out, "    metallic: {}", self.output.metallic);
        let _ = writeln!(out, "    height: {}", self.output.height);
        let _ = writeln!(out, "    ao: {}", self.output.ao);
        if let Some(ref em) = self.output.emissive {
            let _ = writeln!(out, "    emissive: {em}");
        }
        if let Some(ref cc) = self.output.clearcoat {
            let _ = writeln!(out, "    clearcoat: {cc}");
        }
        if let Some(ref bn) = self.output.bent_normal {
            let _ = writeln!(out, "    bent_normal: {bn}");
        }
        if let Some(ref an) = self.output.anisotropy {
            let _ = writeln!(out, "    anisotropy: {an}");
        }
        if let Some(ref sss) = self.output.subsurface {
            let _ = writeln!(out, "    subsurface: {sss}");
        }
        out.push_str("  }\n");
        out.push_str("}\n");
        out
    }

    /// Apply a semantic key=value patch like `bricks.damage=0.35`, `res=2048x1024`, `seed=99`,
    /// or `brick_col.stops=[0.0:#554433,1.0:#aa5533]`.
    pub fn apply_patch(&mut self, key: &str, raw_val: &str) -> Result<String, String> {
        let k = key.trim();
        let v = raw_val.trim();
        match k {
            "name" => {
                let clean = v.trim_matches('"').to_string();
                self.name = clean.clone();
                return Ok(format!("set material.name = \"{clean}\""));
            }
            "res" => {
                let (w, h) = parse_res_spec(v)?;
                self.width = w;
                self.height = h;
                return Ok(if w == h {
                    format!("set material.res = {w}")
                } else {
                    format!("set material.res = {w}x{h}")
                });
            }
            "width" => {
                let w: u32 = v.parse().map_err(|_| format!("invalid width '{v}'"))?;
                if !(64..=8192).contains(&w) {
                    return Err("width must be between 64 and 8192".to_string());
                }
                self.width = w;
                return Ok(format!("set material.width = {w}"));
            }
            "height" => {
                let h: u32 = v.parse().map_err(|_| format!("invalid height '{v}'"))?;
                if !(64..=8192).contains(&h) {
                    return Err("height must be between 64 and 8192".to_string());
                }
                self.height = h;
                return Ok(format!("set material.height = {h}"));
            }
            "seed" => {
                let s: u32 = v.parse().map_err(|_| format!("invalid seed '{v}'"))?;
                self.seed = s;
                return Ok(format!("set material.seed = {s}"));
            }
            "normal_format" => {
                let nf = NormalFormat::from_str_name(v)
                    .ok_or_else(|| format!("unknown normal_format '{v}'"))?;
                self.normal_format = nf;
                return Ok(format!("set material.normal_format = {}", nf.as_str()));
            }
            _ => {}
        }

        if let Some(ch) = k.strip_prefix("output.") {
            match ch {
                "albedo" => self.output.albedo = v.to_string(),
                "normal" => self.output.normal = v.to_string(),
                "roughness" => self.output.roughness = v.to_string(),
                "metallic" => self.output.metallic = v.to_string(),
                "height" => self.output.height = v.to_string(),
                "ao" => self.output.ao = v.to_string(),
                "emissive" | "emission" => {
                    self.output.emissive = if v.eq_ignore_ascii_case("none") {
                        None
                    } else {
                        Some(v.to_string())
                    };
                }
                "clearcoat" | "coat" => {
                    self.output.clearcoat = if v.eq_ignore_ascii_case("none") {
                        None
                    } else {
                        Some(v.to_string())
                    };
                }
                "bent_normal" => {
                    self.output.bent_normal = if v.eq_ignore_ascii_case("none") {
                        None
                    } else {
                        Some(v.to_string())
                    };
                }
                "anisotropy" => {
                    self.output.anisotropy = if v.eq_ignore_ascii_case("none") {
                        None
                    } else {
                        Some(v.to_string())
                    };
                }
                "subsurface" | "sss" | "thickness" => {
                    self.output.subsurface = if v.eq_ignore_ascii_case("none") {
                        None
                    } else {
                        Some(v.to_string())
                    };
                }
                _ => return Err(format!("unknown output channel '{ch}'")),
            }
            self.topo_order()?;
            return Ok(format!("set output.{ch} = {v}"));
        }

        if let Some((node_id, param)) = k.split_once('.') {
            let parsed_val = parse_standalone_arg_val(v)?;
            let node = self
                .node_mut(node_id)
                .ok_or_else(|| format!("node '{node_id}' not found"))?;
            node.set_arg(param, parsed_val);
            self.topo_order()?;
            return Ok(format!("set {node_id}.{param} = {v}"));
        }

        Err(format!(
            "patch key '{k}' must be top-level (res/width/height/seed/normal_format), output.<ch>, or <node>.<param>"
        ))
    }

    /// Return names of nodes actually reachable from the active PBR outputs.
    pub fn live_nodes(&self) -> HashSet<String> {
        let mut live = HashSet::new();
        let mut stack = vec![
            self.output.albedo.clone(),
            self.output.normal.clone(),
            self.output.roughness.clone(),
            self.output.metallic.clone(),
            self.output.height.clone(),
            self.output.ao.clone(),
        ];
        if let Some(ref em) = self.output.emissive {
            stack.push(em.clone());
        }
        if let Some(ref cc) = self.output.clearcoat {
            stack.push(cc.clone());
        }
        if let Some(ref bn) = self.output.bent_normal {
            stack.push(bn.clone());
        }
        if let Some(ref an) = self.output.anisotropy {
            stack.push(an.clone());
        }
        if let Some(ref sss) = self.output.subsurface {
            stack.push(sss.clone());
        }
        while let Some(id) = stack.pop() {
            if live.insert(id.clone())
                && let Some(node) = self.node(&id)
            {
                for dep in node.input_refs() {
                    stack.push(dep.to_string());
                }
            }
        }
        live
    }

    /// Static DAG diagnostic summary (depth, op histogram, token estimate, channels, working memory)
    /// without running texture evaluation.
    pub fn inspect_stats(&self, dims_override: Option<(u32, u32)>) -> Result<GraphStats, String> {
        let order = self.topo_order()?;
        let live = self.live_nodes();
        let (w, h) = dims_override.unwrap_or((self.width, self.height));

        let mut depths = vec![0usize; self.nodes.len()];
        let mut max_depth = 0usize;
        let mut op_histogram: Vec<(String, usize)> = Vec::new();
        for &idx in &order {
            let node = &self.nodes[idx];
            if let Some(slot) = op_histogram.iter_mut().find(|(op, _)| op == &node.op) {
                slot.1 += 1;
            } else {
                op_histogram.push((node.op.clone(), 1));
            }
            let d = node
                .input_refs()
                .into_iter()
                .filter_map(|dep| {
                    self.nodes
                        .iter()
                        .position(|n| n.id == dep)
                        .map(|p| depths[p])
                        .filter(|&v| v > 0)
                })
                .max()
                .map(|m| m + 1)
                .unwrap_or(1);
            depths[idx] = d;
            if live.contains(&node.id) && d > max_depth {
                max_depth = d;
            }
        }
        crate::compact_sort_by(&mut op_histogram, |a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let mut channels = vec![
            "albedo".to_string(),
            "normal".to_string(),
            "roughness".to_string(),
            "metallic".to_string(),
            "height".to_string(),
            "ao".to_string(),
        ];
        if self.output.emissive.is_some() {
            channels.push("emissive".to_string());
        }
        if self.output.clearcoat.is_some() {
            channels.push("clearcoat".to_string());
        }
        if self.output.bent_normal.is_some() {
            channels.push("bent_normal".to_string());
        }
        if self.output.anisotropy.is_some() {
            channels.push("anisotropy".to_string());
        }
        if self.output.subsurface.is_some() {
            channels.push("subsurface".to_string());
        }

        // Estimate working memory:
        // - CPU holds live intermediate buffers + final PBR channels (~4 bytes scalar / 16 bytes color per pixel)
        // - GPU pools live buffers via topological liveness (~4-6 scalar + 3-4 f16-RGBA + staging)
        let px = (w as f64) * (h as f64);
        let mb = 1024.0 * 1024.0;
        let active_n = live.len().max(1);
        let est_cpu_mb = px * (active_n as f64 * 6.5 + channels.len() as f64 * 7.0) / mb;
        let est_gpu_mb = px * ((active_n.min(8) as f64) * 5.5 + (channels.len() as f64) * 6.0) / mb;

        Ok(GraphStats {
            material: self.name.clone(),
            width: w,
            height: h,
            normal_format: self.normal_format.as_str().to_string(),
            seed: self.seed,
            total_nodes: self.nodes.len(),
            live_nodes: live.len(),
            dead_nodes: self.nodes.len().saturating_sub(live.len()),
            dag_depth: max_depth,
            estimated_tokens: self.estimated_tokens(),
            channels,
            op_histogram,
            est_cpu_mem_mb: (est_cpu_mb * 100.0).round() / 100.0,
            est_gpu_mem_mb: (est_gpu_mb * 100.0).round() / 100.0,
        })
    }
}

#[derive(Debug, Clone)]
pub struct GraphStats {
    pub material: String,
    pub width: u32,
    pub height: u32,
    pub normal_format: String,
    pub seed: u32,
    pub total_nodes: usize,
    pub live_nodes: usize,
    pub dead_nodes: usize,
    pub dag_depth: usize,
    pub estimated_tokens: usize,
    pub channels: Vec<String>,
    pub op_histogram: Vec<(String, usize)>,
    pub est_cpu_mem_mb: f64,
    pub est_gpu_mem_mb: f64,
}

pub fn estimate_tokens(text: &str) -> usize {
    // Realistic BPE-like token estimate (~3.6 chars per token for dense code/DSL)
    let words = text
        .split(|c: char| {
            c.is_ascii_whitespace() || matches!(c, '(' | ')' | '{' | '}' | ',' | '=' | '[' | ']')
        })
        .filter(|s| !s.is_empty())
        .count();
    let chars_est = text.len().div_ceil(4);
    words.max(chars_est)
}

pub fn is_known_op(op: &str) -> bool {
    matches!(
        op,
        "constant"
            | "color"
            | "perlin"
            | "simplex"
            | "fbm"
            | "gabor_noise"
            | "voronoi"
            | "tile_gen"
            | "scales"
            | "herringbone"
            | "chevron"
            | "diamond_plate"
            | "stained_glass"
            | "rivets"
            | "carbon_fiber"
            | "circuit_board"
            | "chainmail"
            | "fan_cobble"
            | "lathe_spin"
            | "tufted_leather"
            | "rattan_weave"
            | "zellige"
            | "knurling"
            | "caustics"
            | "crystal_facets"
            | "weave"
            | "fabric_weave"
            | "wood_grain"
            | "aniso_scratch"
            | "scratches"
            | "gradient"
            | "shape"
            | "splatter"
            | "shape_splatter"
            | "spline_stroke"
            | "reaction_diffusion"
            | "cracks"
            | "marble_veins"
            | "ripple"
            | "crater"
            | "hex_tile"
            | "tri_tile"
            | "image_input"
            | "dir_warp"
            | "multi_dir_warp"
            | "flow_warp"
            | "swirl"
            | "dir_blur"
            | "non_uniform_blur"
            | "non_uniform_dir_blur"
            | "stochastic_tile"
            | "tile_heal"
            | "delight"
            | "slope_blur"
            | "edge_detect"
            | "edge_mask"
            | "flood_fill_random"
            | "flood_fill_gradient"
            | "flood_fill_bbox"
            | "histogram_scan"
            | "histogram_range"
            | "levels"
            | "auto_levels"
            | "curve"
            | "quantize"
            | "posterize_smooth"
            | "bevel"
            | "distance"
            | "halftone"
            | "crosshatch"
            | "blur"
            | "bilateral_blur"
            | "unsharp_mask"
            | "kuwahara"
            | "morphology"
            | "emboss"
            | "height_to_normal"
            | "height_to_ao"
            | "height_to_bent_normal"
            | "height_to_thickness"
            | "normal_blend"
            | "curvature"
            | "curvature_ms"
            | "weathering"
            | "dust_accumulate"
            | "blend"
            | "height_blend"
            | "color_ramp"
            | "gradient_dynamic"
            | "hsl_adjust"
            | "tonemap"
            | "color_balance"
            | "channel_mix"
            | "chromatic_shift"
            | "transform"
            | "invert"
            | "math"
            | "pbr_clamp"
            | "normal_normalize"
            | "seam_fix"
    )
}

pub fn all_op_specs() -> &'static [(&'static str, &'static str, &'static str)] {
    &[
        ("constant", "generator", "value (f32)"),
        ("color", "generator", "value (#RRGGBB)"),
        ("perlin", "generator", "scale, seed"),
        ("simplex", "generator", "scale, seed (4D torus seamless)"),
        ("fbm", "generator", "mode(perlin|simplex|ridged|billow), scale, octaves, lacunarity, gain, warp, seed"),
        ("gabor_noise", "generator", "freq(2..64), angle(deg), anisotropy(0..0.96), density(1..8), seed (SIGGRAPH band-limited Gabor noise)"),
        ("voronoi", "generator", "scale, scale_x, scale_y, jitter, mode(f1|f2|f2_f1|cracks|cell_id|smooth_f1), metric(euclidean|manhattan|chebyshev), seed"),
        ("tile_gen", "generator", "pattern(brick|herringbone|hex|scales|grid), tiles_x, tiles_y, mortar, bevel, offset, rand_height, rand_rot, rand_scale, damage, out(height|id|mask), seed"),
        ("scales", "generator", "cols(2..64), rows(2..64), overlap(0..0.8), bevel(0.02..0.8), jitter(0..0.45), out(height|id), seed (overlapping periodic shingles/scales)"),
        ("herringbone", "generator", "scale(1..16), ratio(2..6), grout(0..0.35), bevel(0.01..0.45), out(height|id|orient), seed (periodic herringbone planks/bricks)"),
        ("chevron", "generator", "cols(1..32), rows(1..64), slope(0.1..4), grout(0..0.35), bevel(0.01..0.45), out(height|id|side), seed (French mitered chevron parquet/tiles)"),
        ("diamond_plate", "generator", "scale(2..32), bars(1|3|5), length(0.15..0.92), width(0.05..0.45), bevel(0.05..0.95) (orthogonal alternating industrial tread steel)"),
        ("stained_glass", "generator", "scale(2..64), lead_width(0.005..0.25), bevel(0.01..0.45), jitter(0..1), out(height|id|lead), seed (exact-width Voronoi leaded stained glass)"),
        ("rivets", "generator", "cols(1..64), rows(1..64), radius(0.05..0.44), shape(dome|hex|slotted|phillips), recess(0..0.2), stagger(0..1) (industrial fastener & aircraft rivet array)"),
        ("carbon_fiber", "generator", "scale(2..64), twill(1..4), gap(0..0.25), fibers(2..24), out(height|orient|sheen) (aerospace 2x2 twill carbon-fiber tow weave)"),
        ("circuit_board", "generator", "cells(2..48), trace_width(0.04..0.4), pad_radius(0.08..0.42), out(height|traces|pads), seed (toroidal Manhattan/45-deg PCB traces & via pads)"),
        ("chainmail", "generator", "cols(2..48), rows(2..48), wire(0.06..0.3), tilt(0.05..0.85), out(height|mask) (3D Z-sorted European 4-in-1 chainmail rings)"),
        ("fan_cobble", "generator", "scale(2..24), rings(2..8), stones(3..16), grout(0..0.35), bevel(0.01..0.45), out(height|id), seed (European peacock-tail fan cobblestone)"),
        ("lathe_spin", "generator", "tiles(1..16), rings(4..256), noise(0..1), radial(0..1), seed (CNC concentric lathe grooves & sunburst spin)"),
        ("tufted_leather", "generator", "cols(2..32), rows(2..32), puff(0.1..1.5), crease(0..1), button(0.04..0.3) (Chesterfield diamond-tufted quilted leather)"),
        ("rattan_weave", "generator", "scale(2..64), strip(0.25..0.95), bevel(0.02..0.5), over(1..4) (periodic over-under woven rattan/bamboo cane)"),
        ("zellige", "generator", "scale(2..32), grout(0..0.35), bevel(0.01..0.45), out(height|id|mask), seed (Moroccan 8-pointed star & cross zellige tile mosaic)"),
        ("hex_tile", "generator", "scale(2..64), grout(0..0.35), bevel(0.01..0.5), out(height|id|dist), seed (exact periodic hexagonal honeycomb tiles)"),
        ("tri_tile", "generator", "scale(2..64), grout(0..0.35), bevel(0.01..0.5), out(height|id|dist), seed (exact periodic equilateral triangular mosaic)"),
        ("knurling", "generator", "cells_x(2..128), cells_y(2..128), mode(diamond|straight), flat_top(0..0.85), bevel(0.02..0.95) (CNC machined knurling)"),
        ("caustics", "generator", "scale(2..32), sharpness(0.8..16), distortion(0..1), octaves(1..4), seed (periodic refractive caustics network)"),
        ("crystal_facets", "generator", "scale(2..64), jitter(0..1), tilt(0..1.5), seed (Voronoi planar facets for hammered metal & crystals)"),
        ("weave", "generator", "pattern(plain|twill|twill_3_1|satin|basket), threads_x/warp_count, threads_y/weft_count, width/thread_width, arch/crimp, twist, gap"),
        ("fabric_weave", "generator", "pattern(plain|twill|twill_3_1|satin|basket), warp_count, weft_count, thread_width, crimp, twist, gap, out(height|warp_mask|weft_mask|crevice)"),
        ("wood_grain", "generator", "rings(2..64), distortion(0..1), knots(0..8), fiber_scale(4..96), seed (periodic annual-ring wood grain)"),
        ("aniso_scratch", "generator", "mode(linear|concentric|crosshatch), scale, angle, density, length, depth, roughness_var, seed"),
        ("scratches", "generator", "count(4..256), length(0.02..0.6), width(0.0005..0.04), angle(deg), jitter(0..1), curvature(0..1), seed (periodic micro-scratches)"),
        ("gradient", "generator", "mode(linear|radial|axial|saw|checker), scale, angle"),
        ("shape", "generator", "kind(circle|square|polygon|star|capsule|paraboloid|thorn), sides, repeat_x, repeat_y, radius, roundness, falloff, rotation"),
        ("splatter", "generator", "pattern(splat|chip|flake|circle|square|diamond), count, layers, scale, scale_var, rot_var, lum_var, jitter, density, softness, blend_mode(max|add|height), seed"),
        ("shape_splatter", "generator", "count(1..256), radius(0.005..0.35), scale_var(0..0.85), shape(circle|square|diamond|pebble), blend(max|add), softness(0.01..0.9), seed (torus-periodic free-position shape scatter)"),
        ("spline_stroke", "generator", "points([(x:y,...)]), width, softness, repeat, closed(0|1), mode(bezier|polyline)"),
        ("reaction_diffusion", "generator", "feed(0.01..0.09), kill(0.03..0.075), iters(20..600), scale(1..16), seed (Gray-Scott PDE)"),
        ("cracks", "generator", "scale(2..64), width(0.005..0.25), warp(0..0.5), octaves(1..4), taper(0..1), seed (Voronoi fracture network)"),
        ("marble_veins", "generator", "veins(1..24), turbulence(0..2), sharpness(0.5..16), angle(deg), octaves(1..8), seed (periodic marble mineral veins)"),
        ("ripple", "generator", "sources(1..12), freq(1..64), decay(0..4), phase(rad), seed (multi-source toroidal interference ripples)"),
        ("crater", "generator", "count(1..128), radius(0.01..0.35), scale_var(0..0.85), rim_height(0..1), depth(0.05..1), seed (toroidal impact craters & cast-iron pits)"),
        ("image_input", "generator", "path(\"file.png\"), mode(luma|rgb), colorspace(srgb|linear)"),
        ("dir_warp", "filter", "src, warp_map, intensity, angle"),
        ("multi_dir_warp", "filter", "src, warp_map, intensity, directions, angle, mode(avg|min|max|chain)"),
        ("flow_warp", "filter", "src, guide, strength(0..0.25), steps(1..16), gravity(-2..2) (downhill + gravity semi-Lagrangian advection)"),
        ("swirl", "filter", "src(Scalar|Color), strength(-25..25 rad), radius(0.02..0.5), cx(0..1), cy(0..1), tiles(1..8) (toroidal vortex distortion)"),
        ("dir_blur", "filter", "src, angle(deg), length(0.001..0.25), samples(3..64), kernel(gaussian|box)"),
        ("non_uniform_blur", "filter", "src(Scalar|Color), blur_map, radius(0..24 px) (mask-driven variable-radius isotropic blur)"),
        ("non_uniform_dir_blur", "filter", "src(Scalar|Color), blur_map, angle(deg), length(0..0.25), samples(3..48) (mask-driven directional blur)"),
        ("stochastic_tile", "filter", "src, scale, rot_jitter, blend, seed (Deliot-Heitz hex stochastic tiling)"),
        ("tile_heal", "filter", "src, blend(0.05..0.48), mode(diamond|hex), seed (variance-preserving seamless tiling healer)"),
        ("delight", "filter", "src, radius, strength (high-pass photo shadow/highlight delighting)"),
        ("slope_blur", "filter", "src(Scalar|Color), slope|guide, intensity, samples, mode(min|max|blur)"),
        ("edge_detect", "filter", "src, width, strength, roundness, mode(sobel|laplacian|morph)"),
        ("edge_mask", "filter", "src(Scalar|Color), width(0.5..8 px), threshold(0.001..0.99), softness(0.002..0.5), invert(0|1) (Scharr seam/edge mask)"),
        ("flood_fill_random", "filter", "src, threshold, min, max, seed (periodic torus island random ID)"),
        ("flood_fill_gradient", "filter", "src, threshold, angle, angle_var, min, max, seed (per-island random slope)"),
        ("flood_fill_bbox", "filter", "src, threshold, mode(radial|box|u|v), invert (per-island center/bbox mask)"),
        ("histogram_scan", "filter", "src, position, contrast, invert"),
        ("histogram_range", "filter", "src, range, position"),
        ("levels", "filter", "src, in_low, in_high, gamma, out_low, out_high"),
        ("auto_levels", "filter", "src(Scalar|Color), low_clip(0..0.49), high_clip(0.51..1) (automatic dynamic-range normalization to [0,1])"),
        ("curve", "filter", "src, points([(x:y,...)] cubic Hermite)"),
        ("quantize", "filter", "src, steps(2..256), dither(0..1 Bayer 4x4), softness(0..1)"),
        ("posterize_smooth", "filter", "src(Scalar|Color), levels(2..64), softness(0..0.5) (anti-aliased Hermite stepped bands)"),
        ("bevel", "filter", "src, distance, smoothness, profile(linear|round|step)"),
        ("distance", "filter", "src, threshold(0..1), max_dist(0.002..1), mode(outside|inside|signed) (exact periodic 2D EDT / JFA)"),
        ("halftone", "filter", "src(optional), cells(2..128), shape(circle|diamond|line), angle(deg), softness(0.005..0.35), density(0..1)"),
        ("crosshatch", "filter", "src(optional), cells(2..128), angle(deg), layers(1..4), line_width(0.03..0.85) (integer-lattice etched crosshatching)"),
        ("blur", "filter", "src, radius"),
        ("bilateral_blur", "filter", "src(Scalar|Color), radius(1..6 px), sigma_spatial(0.25..12), sigma_range(0.005..2) (edge-preserving bilateral filter)"),
        ("unsharp_mask", "filter", "src(Scalar|Color), radius(0..16 px), amount(0..6), threshold(0..0.5) (threshold-gated detail sharpening)"),
        ("kuwahara", "filter", "src, radius(1..8 px) (periodic 4-quadrant edge-preserving stylization)"),
        ("morphology", "filter", "src, mode(dilate|erode|open|close), radius(1..8 px), kernel(disk|box)"),
        ("emboss", "filter", "src, angle(deg), strength(0..16), bias(0..1) (directional bas-relief / embossing filter)"),
        ("height_to_normal", "pbr", "src, strength, kernel(sobel|scharr), format(opengl|directx)"),
        ("height_to_ao", "pbr", "src, radius, directions, steps, strength, bias"),
        ("height_to_bent_normal", "pbr", "src, radius, directions, steps, strength, bias, format(opengl|directx)"),
        ("height_to_thickness", "pbr", "src, radius, directions, steps, strength, bias, invert (subsurface thickness baker)"),
        ("normal_blend", "pbr", "base, detail, strength, mode(rnm|udn|whiteout) (Reoriented Normal Mapping)"),
        ("curvature", "pbr", "src, radius, intensity, mode(laplacian|convex|cavity|edge_wear)"),
        ("curvature_ms", "pbr", "src, radius(0.002..0.08), strength(0.1..10), mode(both|convex|concave) (4-scale curvature baker)"),
        ("weathering", "pbr", "kind(moss|rust|water|dust), height, ao, curv, amount, seed"),
        ("dust_accumulate", "pbr", "src, azimuth(deg), tilt(0..1), contrast(0.2..8), crevice_bias(0..1) (directional normal + crevice dust/snow/moss mask)"),
        ("blend", "composite", "a, b, mask, opacity, mode(mix|add|sub|mul|screen|overlay|min|max|height_blend|soft_light), contrast"),
        ("height_blend", "composite", "a, b, ha, hb, mask, contrast(0..1) (Substance/Quixel height-priority material blend)"),
        ("color_ramp", "color", "src, stops([pos:#RRGGBB,...]), hue_shift, sat, val"),
        ("gradient_dynamic", "color", "src, gradient(Color), axis(u|v), v_pos(0..1) (2D palette lookup)"),
        ("hsl_adjust", "color", "src, hue(-360..360), sat(0..3), light(-1..1), contrast(0..4), exposure(-4..4)"),
        ("tonemap", "color", "src(Scalar|Color), mode(aces|reinhard|exposure), exposure(0.05..16), contrast(0.1..4) (filmic highlight compression)"),
        ("color_balance", "color", "src, shadow_r/g/b, mid_r/g/b, high_r/g/b (-1..1), preserve_luma(0|1) (3-way shadows/midtones/highlights color grading)"),
        ("channel_mix", "color", "src, r/g/b(r|g|b|luma|inv_r|inv_g|inv_b|inv_luma|zero|one), gain_r/g/b(0..4) (color channel swizzle & gain)"),
        ("chromatic_shift", "color", "src, offset(-0.25..0.25), angle(deg) (periodic sub-pixel R/B chromatic dispersion shift)"),
        ("transform", "filter", "src, offset_x, offset_y, tile_x, tile_y, rot_90"),
        ("invert", "math", "src"),
        ("math", "math", "a, b, op(add|sub|mul|div|pow|min|max|abs|clamp|smoothstep), value, min, max"),
        ("pbr_clamp", "audit", "src, metallic, min_luma, max_luma"),
        ("normal_normalize", "audit", "src, min_z"),
        ("seam_fix", "audit", "src, width"),
    ]
}

fn format_f32(v: f32) -> String {
    if (v - v.round()).abs() < 1e-6 && v.abs() < 1e6 {
        format!("{}", v.round() as i64)
    } else {
        let s = format!("{v:.4}");
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

fn format_arg_val(v: &ArgVal, out: &mut String) {
    match v {
        ArgVal::Float(f) => out.push_str(&format_f32(*f)),
        ArgVal::Ident(s) => {
            let needs_quotes = s.is_empty()
                || !s
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-');
            if needs_quotes {
                out.push('"');
                out.push_str(s);
                out.push('"');
            } else {
                out.push_str(s);
            }
        }
        ArgVal::Color(c) => out.push_str(&linear_rgb_to_hex(*c)),
        ArgVal::Stops(stops) => {
            out.push('[');
            for (i, (pos, c)) in stops.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                let _ = write!(out, "{}:{}", format_f32(*pos), linear_rgb_to_hex(*c));
            }
            out.push(']');
        }
        ArgVal::Curve(pts) => {
            out.push('[');
            for (i, (x, y)) in pts.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                let _ = write!(out, "{}:{}", format_f32(*x), format_f32(*y));
            }
            out.push(']');
        }
    }
}

// ---------- Lexer & Recursive Descent Parser ----------

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Ident(String),
    Str(String),
    Num(f32),
    Hex(String),
    LBrace,
    RBrace,
    LParen,
    RParen,
    LBracket,
    RBracket,
    Colon,
    Comma,
    Eq,
}

fn tokenize(input: &str) -> Result<Vec<Tok>, String> {
    let bytes = input.as_bytes();
    let mut i = 0usize;
    let mut toks = Vec::new();
    while i < bytes.len() {
        let b = bytes[i];
        // Whitespace
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        // Comments: // or # (only when # is NOT followed by 6 hex digits)
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b == b'#' {
            let is_hex = i + 6 < bytes.len()
                && bytes[i + 1..i + 7].iter().all(|c| c.is_ascii_hexdigit())
                && (i + 7 == bytes.len() || !bytes[i + 7].is_ascii_alphanumeric());
            if is_hex {
                let s = std::str::from_utf8(&bytes[i..i + 7])
                    .map_err(|_| "invalid utf8 in hex color")?
                    .to_string();
                toks.push(Tok::Hex(s));
                i += 7;
                continue;
            } else {
                // Line comment
                while i < bytes.len() && bytes[i] != b'\n' {
                    i += 1;
                }
                continue;
            }
        }
        match b {
            b'{' => {
                toks.push(Tok::LBrace);
                i += 1;
            }
            b'}' => {
                toks.push(Tok::RBrace);
                i += 1;
            }
            b'(' => {
                toks.push(Tok::LParen);
                i += 1;
            }
            b')' => {
                toks.push(Tok::RParen);
                i += 1;
            }
            b'[' => {
                toks.push(Tok::LBracket);
                i += 1;
            }
            b']' => {
                toks.push(Tok::RBracket);
                i += 1;
            }
            b':' => {
                toks.push(Tok::Colon);
                i += 1;
            }
            b',' => {
                toks.push(Tok::Comma);
                i += 1;
            }
            b'=' => {
                toks.push(Tok::Eq);
                i += 1;
            }
            b'"' => {
                i += 1;
                let start = i;
                while i < bytes.len() && bytes[i] != b'"' {
                    i += 1;
                }
                if i >= bytes.len() {
                    return Err("unterminated string literal in .rgm".to_string());
                }
                let s = std::str::from_utf8(&bytes[start..i])
                    .map_err(|_| "invalid utf8 in string")?
                    .to_string();
                toks.push(Tok::Str(s));
                i += 1;
            }
            b'-' | b'0'..=b'9' => {
                let start = i;
                if b == b'-' {
                    i += 1;
                }
                while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'.') {
                    i += 1;
                }
                if i < bytes.len() && matches!(bytes[i], b'e' | b'E') {
                    i += 1;
                    if i < bytes.len() && matches!(bytes[i], b'+' | b'-') {
                        i += 1;
                    }
                    while i < bytes.len() && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                }
                let s = std::str::from_utf8(&bytes[start..i])
                    .map_err(|_| "invalid utf8 in number")?;
                let n: f32 = s
                    .parse()
                    .map_err(|_| format!("invalid number '{s}' in .rgm"))?;
                toks.push(Tok::Num(n));
            }
            c if c.is_ascii_alphabetic() || c == b'_' => {
                let start = i;
                while i < bytes.len()
                    && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b'-')
                {
                    i += 1;
                }
                let s = std::str::from_utf8(&bytes[start..i])
                    .map_err(|_| "invalid utf8 in identifier")?
                    .to_string();
                toks.push(Tok::Ident(s));
            }
            other => {
                return Err(format!("unexpected character '{}' in .rgm", other as char));
            }
        }
    }
    Ok(toks)
}

struct DslParser {
    toks: Vec<Tok>,
    pos: usize,
}

impl DslParser {
    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.pos)
    }

    fn next(&mut self) -> Option<Tok> {
        let t = self.toks.get(self.pos)?.clone();
        self.pos += 1;
        Some(t)
    }

    fn expect_tok(&mut self, expected: Tok) -> Result<(), String> {
        match self.next() {
            Some(ref t) if t == &expected => Ok(()),
            other => Err(format!("expected {:?}, found {:?}", expected, other)),
        }
    }

    fn parse_material(&mut self) -> Result<MaterialGraph, String> {
        match self.next() {
            Some(Tok::Ident(s)) if s == "material" => {}
            other => return Err(format!("expected 'material', found {:?}", other)),
        }
        let name = match self.next() {
            Some(Tok::Str(s)) | Some(Tok::Ident(s)) => s,
            other => return Err(format!("expected material name, found {:?}", other)),
        };
        self.expect_tok(Tok::LBrace)?;

        let mut width: u32 = 1024;
        let mut height: u32 = 1024;
        let mut normal_format = NormalFormat::OpenGl;
        let mut seed: u32 = 42;
        let mut nodes: Vec<NodeDef> = Vec::new();
        let mut output: Option<PbrOutputRefs> = None;
        let mut closed = false;

        while let Some(tok) = self.peek() {
            if tok == &Tok::RBrace {
                self.next();
                closed = true;
                break;
            }
            let key = match self.next() {
                Some(Tok::Ident(s)) => s,
                other => return Err(format!("expected statement identifier, found {:?}", other)),
            };
            if key == "output" {
                output = Some(self.parse_output_block()?);
                continue;
            }
            match self.peek() {
                Some(Tok::Colon) => {
                    self.next();
                    match key.as_str() {
                        "res" => match self.next() {
                            Some(Tok::Num(n)) => {
                                let w = n.round().clamp(64.0, 8192.0) as u32;
                                // Support `res: 2048x1024` (tokenized as Num(2048), Ident("x1024"))
                                if let Some(Tok::Ident(xh)) = self.peek()
                                    && let Some(h_str) =
                                        xh.strip_prefix('x').or_else(|| xh.strip_prefix('X'))
                                    && let Ok(h_val) = h_str.parse::<u32>()
                                {
                                    self.next();
                                    width = w;
                                    height = h_val.clamp(64, 8192);
                                } else {
                                    width = w;
                                    height = w;
                                }
                            }
                            other => return Err(format!("expected res number, found {:?}", other)),
                        },
                        "width" => match self.next() {
                            Some(Tok::Num(n)) => width = n.round().clamp(64.0, 8192.0) as u32,
                            other => return Err(format!("expected width number, found {:?}", other)),
                        },
                        "height" => match self.next() {
                            Some(Tok::Num(n)) => height = n.round().clamp(64.0, 8192.0) as u32,
                            other => return Err(format!("expected height number, found {:?}", other)),
                        },
                        "seed" => match self.next() {
                            Some(Tok::Num(n)) => seed = n.max(0.0).round() as u32,
                            other => return Err(format!("expected seed number, found {:?}", other)),
                        },
                        "normal_format" => match self.next() {
                            Some(Tok::Ident(s)) | Some(Tok::Str(s)) => {
                                normal_format = NormalFormat::from_str_name(&s)
                                    .ok_or_else(|| format!("invalid normal_format '{s}'"))?;
                            }
                            other => {
                                return Err(format!(
                                    "expected normal_format, found {:?}",
                                    other
                                ))
                            }
                        },
                        other => return Err(format!("unknown material header key '{other}'")),
                    }
                }
                Some(Tok::Eq) => {
                    self.next();
                    let op = match self.next() {
                        Some(Tok::Ident(s)) => s,
                        other => return Err(format!("expected node op name, found {:?}", other)),
                    };
                    let args = self.parse_arg_list()?;
                    nodes.push(NodeDef { id: key, op, args });
                }
                other => {
                    return Err(format!(
                        "expected ':' or '=' after '{key}', found {:?}",
                        other
                    ))
                }
            }
        }
        if !closed {
            return Err("unterminated material block (missing '}')".to_string());
        }

        let output = output.ok_or("missing `output { ... }` block in material")?;
        let graph = MaterialGraph {
            name,
            width,
            height,
            normal_format,
            seed,
            nodes,
            output,
        };
        graph.topo_order()?;
        Ok(graph)
    }

    fn parse_output_block(&mut self) -> Result<PbrOutputRefs, String> {
        self.expect_tok(Tok::LBrace)?;
        let mut albedo = None;
        let mut normal = None;
        let mut roughness = None;
        let mut metallic = None;
        let mut height = None;
        let mut ao = None;
        let mut emissive = None;
        let mut clearcoat = None;
        let mut bent_normal = None;
        let mut anisotropy = None;
        let mut subsurface = None;
        let mut closed = false;

        while let Some(tok) = self.peek() {
            if tok == &Tok::RBrace {
                self.next();
                closed = true;
                break;
            }
            let ch = match self.next() {
                Some(Tok::Ident(s)) => s,
                other => return Err(format!("expected output channel name, found {:?}", other)),
            };
            self.expect_tok(Tok::Colon)?;
            let node_ref = match self.next() {
                Some(Tok::Ident(s)) => s,
                other => return Err(format!("expected node id for output.{ch}, found {:?}", other)),
            };
            if self.peek() == Some(&Tok::Comma) {
                self.next();
            }
            match ch.as_str() {
                "albedo" | "base_color" => albedo = Some(node_ref),
                "normal" => normal = Some(node_ref),
                "roughness" => roughness = Some(node_ref),
                "metallic" => metallic = Some(node_ref),
                "height" | "displacement" => height = Some(node_ref),
                "ao" | "occlusion" => ao = Some(node_ref),
                "emissive" | "emission" => emissive = Some(node_ref),
                "clearcoat" | "coat" => clearcoat = Some(node_ref),
                "bent_normal" => bent_normal = Some(node_ref),
                "anisotropy" => anisotropy = Some(node_ref),
                "subsurface" | "sss" | "thickness" => subsurface = Some(node_ref),
                other => return Err(format!("unknown output channel '{other}'")),
            }
        }
        if !closed {
            return Err("unterminated output block (missing '}')".to_string());
        }

        Ok(PbrOutputRefs {
            albedo: albedo.ok_or("output missing 'albedo'")?,
            normal: normal.ok_or("output missing 'normal'")?,
            roughness: roughness.ok_or("output missing 'roughness'")?,
            metallic: metallic.ok_or("output missing 'metallic'")?,
            height: height.ok_or("output missing 'height'")?,
            ao: ao.ok_or("output missing 'ao'")?,
            emissive,
            clearcoat,
            bent_normal,
            anisotropy,
            subsurface,
        })
    }

    fn parse_arg_list(&mut self) -> Result<Vec<(String, ArgVal)>, String> {
        self.expect_tok(Tok::LParen)?;
        let mut args = Vec::new();
        let mut pos_idx = 0usize;
        while let Some(tok) = self.peek() {
            if tok == &Tok::RParen {
                self.next();
                break;
            }
            // Check named arg: Ident followed by Eq
            let is_named = matches!(
                (self.toks.get(self.pos), self.toks.get(self.pos + 1)),
                (Some(Tok::Ident(_)), Some(Tok::Eq))
            );
            if is_named {
                let k = match self.next() {
                    Some(Tok::Ident(s)) => s,
                    _ => unreachable!(),
                };
                self.next(); // Eq
                let v = self.parse_arg_val()?;
                args.push((k, v));
            } else {
                let v = self.parse_arg_val()?;
                args.push((format!("_{pos_idx}"), v));
                pos_idx += 1;
            }
            if self.peek() == Some(&Tok::Comma) {
                self.next();
            }
        }
        Ok(args)
    }

    fn parse_arg_val(&mut self) -> Result<ArgVal, String> {
        match self.next() {
            Some(Tok::Num(n)) => Ok(ArgVal::Float(n)),
            Some(Tok::Ident(s)) => Ok(ArgVal::Ident(s)),
            Some(Tok::Str(s)) => Ok(ArgVal::Ident(s)),
            Some(Tok::Hex(h)) => Ok(ArgVal::Color(parse_hex_color_linear(&h)?)),
            Some(Tok::LBracket) => {
                // Either color stops `[0.0:#RRGGBB, ...]` or curve points `[0.0:0.0, ...]`
                let mut stops = Vec::new();
                let mut curve = Vec::new();
                let mut is_stops: Option<bool> = None;
                while let Some(tok) = self.peek() {
                    if tok == &Tok::RBracket {
                        self.next();
                        break;
                    }
                    let pos = match self.next() {
                        Some(Tok::Num(n)) => n,
                        other => return Err(format!("expected position number in [], found {:?}", other)),
                    };
                    self.expect_tok(Tok::Colon)?;
                    match self.next() {
                        Some(Tok::Hex(h)) => {
                            is_stops = Some(true);
                            stops.push((pos, parse_hex_color_linear(&h)?));
                        }
                        Some(Tok::Num(y)) => {
                            is_stops = Some(false);
                            curve.push((pos, y));
                        }
                        other => {
                            return Err(format!(
                                "expected #RRGGBB or number after ':' in [], found {:?}",
                                other
                            ))
                        }
                    }
                    if self.peek() == Some(&Tok::Comma) {
                        self.next();
                    }
                }
                if is_stops == Some(true) {
                    Ok(ArgVal::Stops(stops))
                } else {
                    Ok(ArgVal::Curve(curve))
                }
            }
            other => Err(format!("expected argument value, found {:?}", other)),
        }
    }
}

pub fn parse_rgm(input: &str) -> Result<MaterialGraph, String> {
    let toks = tokenize(input)?;
    let mut p = DslParser { toks, pos: 0 };
    p.parse_material()
}

pub fn parse_standalone_arg_val(raw: &str) -> Result<ArgVal, String> {
    let toks = tokenize(raw)?;
    let mut p = DslParser { toks, pos: 0 };
    p.parse_arg_val()
}

#[derive(Debug, Clone)]
pub struct NodeChange {
    pub id: String,
    pub old_op: String,
    pub new_op: String,
    pub changed_params: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct GraphDiff {
    pub old_material: String,
    pub new_material: String,
    pub header_changes: Vec<String>,
    pub added_nodes: Vec<String>,
    pub removed_nodes: Vec<String>,
    pub modified_nodes: Vec<NodeChange>,
    pub output_changes: Vec<String>,
    pub old_tokens: usize,
    pub new_tokens: usize,
    pub token_delta: isize,
}

fn format_arg_canonical(v: &ArgVal) -> String {
    let mut s = String::new();
    format_arg_val(v, &mut s);
    s
}

/// Structural semantic diff between two `.rgm` MaterialGraphs.
pub fn diff_graphs(old: &MaterialGraph, new: &MaterialGraph) -> GraphDiff {
    let mut header_changes = Vec::new();
    if old.name != new.name {
        header_changes.push(format!("name: \"{}\" -> \"{}\"", old.name, new.name));
    }
    if (old.width, old.height) != (new.width, new.height) {
        header_changes.push(format!(
            "res: {}x{} -> {}x{}",
            old.width, old.height, new.width, new.height
        ));
    }
    if old.normal_format != new.normal_format {
        header_changes.push(format!(
            "normal_format: {} -> {}",
            old.normal_format.as_str(),
            new.normal_format.as_str()
        ));
    }
    if old.seed != new.seed {
        header_changes.push(format!("seed: {} -> {}", old.seed, new.seed));
    }

    let mut added_nodes: Vec<String> = new
        .nodes
        .iter()
        .filter(|n| old.node(&n.id).is_none())
        .map(|n| n.id.clone())
        .collect();
    crate::compact_sort_by(&mut added_nodes, |a, b| a.cmp(b));

    let mut removed_nodes: Vec<String> = old
        .nodes
        .iter()
        .filter(|n| new.node(&n.id).is_none())
        .map(|n| n.id.clone())
        .collect();
    crate::compact_sort_by(&mut removed_nodes, |a, b| a.cmp(b));

    let mut modified_nodes = Vec::new();
    for new_n in &new.nodes {
        if let Some(old_n) = old.node(&new_n.id) {
            let mut changed_params = Vec::new();
            let old_args: Vec<(&str, String)> = old_n
                .args
                .iter()
                .map(|(k, v)| (k.as_str(), format_arg_canonical(v)))
                .collect();
            let new_args: Vec<(&str, String)> = new_n
                .args
                .iter()
                .map(|(k, v)| (k.as_str(), format_arg_canonical(v)))
                .collect();
            for (k, nv) in &new_args {
                match old_args.iter().find(|(ok, _)| ok == k).map(|(_, v)| v) {
                    None => changed_params.push(format!("+{k}={nv}")),
                    Some(ov) if ov != nv => changed_params.push(format!("{k}: {ov} -> {nv}")),
                    _ => {}
                }
            }
            for (k, ov) in &old_args {
                if !new_args.iter().any(|(nk, _)| nk == k) {
                    changed_params.push(format!("-{k}={ov}"));
                }
            }
            crate::compact_sort_by(&mut changed_params, |a, b| a.cmp(b));
            if old_n.op != new_n.op || !changed_params.is_empty() {
                modified_nodes.push(NodeChange {
                    id: new_n.id.clone(),
                    old_op: old_n.op.clone(),
                    new_op: new_n.op.clone(),
                    changed_params,
                });
            }
        }
    }

    let mut output_changes = Vec::new();
    let cmp_req = |ch: &str, a: &str, b: &str, out: &mut Vec<String>| {
        if a != b {
            out.push(format!("{ch}: {a} -> {b}"));
        }
    };
    let cmp_opt = |ch: &str, a: &Option<String>, b: &Option<String>, out: &mut Vec<String>| {
        if a != b {
            out.push(format!(
                "{ch}: {} -> {}",
                a.as_deref().unwrap_or("none"),
                b.as_deref().unwrap_or("none")
            ));
        }
    };
    cmp_req("albedo", &old.output.albedo, &new.output.albedo, &mut output_changes);
    cmp_req("normal", &old.output.normal, &new.output.normal, &mut output_changes);
    cmp_req("roughness", &old.output.roughness, &new.output.roughness, &mut output_changes);
    cmp_req("metallic", &old.output.metallic, &new.output.metallic, &mut output_changes);
    cmp_req("height", &old.output.height, &new.output.height, &mut output_changes);
    cmp_req("ao", &old.output.ao, &new.output.ao, &mut output_changes);
    cmp_opt("emissive", &old.output.emissive, &new.output.emissive, &mut output_changes);
    cmp_opt("clearcoat", &old.output.clearcoat, &new.output.clearcoat, &mut output_changes);
    cmp_opt("bent_normal", &old.output.bent_normal, &new.output.bent_normal, &mut output_changes);
    cmp_opt("anisotropy", &old.output.anisotropy, &new.output.anisotropy, &mut output_changes);
    cmp_opt("subsurface", &old.output.subsurface, &new.output.subsurface, &mut output_changes);

    let old_tokens = old.estimated_tokens();
    let new_tokens = new.estimated_tokens();
    GraphDiff {
        old_material: old.name.clone(),
        new_material: new.name.clone(),
        header_changes,
        added_nodes,
        removed_nodes,
        modified_nodes,
        output_changes,
        old_tokens,
        new_tokens,
        token_delta: new_tokens as isize - old_tokens as isize,
    }
}

/// Summary of Dead-Node Elimination (`optimize_graph_dne`).
#[derive(Debug, Clone)]
pub struct DneReport {
    pub before_nodes: usize,
    pub after_nodes: usize,
    pub removed_nodes: Vec<String>,
}

/// Prune all unreachable dead nodes from a `MaterialGraph` while preserving exact stable
/// topological order and bit-exact per-pixel output equivalence across all PBR channels.
pub fn optimize_graph_dne(graph: &MaterialGraph) -> Result<(MaterialGraph, DneReport), String> {
    let _ = graph.topo_order()?;
    let live = graph.live_nodes();
    let before_nodes = graph.nodes.len();
    let mut kept = Vec::with_capacity(live.len());
    let mut removed_nodes = Vec::new();
    for node in &graph.nodes {
        if live.contains(&node.id) {
            kept.push(node.clone());
        } else {
            removed_nodes.push(node.id.clone());
        }
    }
    let after_nodes = kept.len();
    let mut optimized = graph.clone();
    optimized.nodes = kept;
    Ok((
        optimized,
        DneReport {
            before_nodes,
            after_nodes,
            removed_nodes,
        },
    ))
}

/// Summary of Structural Common Subexpression Elimination (`optimize_graph_cse`).
#[derive(Debug, Clone)]
pub struct CseReport {
    pub before_nodes: usize,
    pub after_nodes: usize,
    pub cse_merged: usize,
    pub merged_pairs: Vec<(String, String)>,
}

/// Summary of Combined Graph Optimization (`optimize_graph` = CSE + DNE).
#[derive(Debug, Clone)]
pub struct OptimizeReport {
    pub before_nodes: usize,
    pub after_nodes: usize,
    pub cse_merged: usize,
    pub dne_removed: usize,
    pub merged_pairs: Vec<(String, String)>,
    pub removed_nodes: Vec<String>,
}

fn is_input_port_for_op(op: &str, k: &str) -> bool {
    if op == "channel_mix" {
        return k == "src";
    }
    matches!(
        k,
        "src"
            | "a"
            | "b"
            | "mask"
            | "slope"
            | "warp_map"
            | "height"
            | "ao"
            | "curv"
            | "normal"
            | "base"
            | "detail"
            | "gradient"
            | "ha"
            | "hb"
            | "guide"
            | "blur_map"
    )
}

fn exact_f32_bits(v: f32) -> u32 {
    if v == 0.0 { 0.0f32.to_bits() } else { v.to_bits() }
}

fn canonical_cse_arg(v: &ArgVal, out: &mut String) {
    match v {
        ArgVal::Float(f) => {
            let _ = write!(out, "F:{:08x}", exact_f32_bits(*f));
        }
        ArgVal::Ident(s) => {
            let _ = write!(out, "I:{}:{}", s.len(), s);
        }
        ArgVal::Color(c) => {
            let _ = write!(
                out,
                "C:{:08x},{:08x},{:08x}",
                exact_f32_bits(c[0]),
                exact_f32_bits(c[1]),
                exact_f32_bits(c[2])
            );
        }
        ArgVal::Stops(st) => {
            out.push_str("S:[");
            for (pos, c) in st {
                let _ = write!(
                    out,
                    "{:08x}:{:08x},{:08x},{:08x};",
                    exact_f32_bits(*pos),
                    exact_f32_bits(c[0]),
                    exact_f32_bits(c[1]),
                    exact_f32_bits(c[2])
                );
            }
            out.push(']');
        }
        ArgVal::Curve(pts) => {
            out.push_str("V:[");
            for (x, y) in pts {
                let _ = write!(out, "{:08x}:{:08x};", exact_f32_bits(*x), exact_f32_bits(*y));
            }
            out.push(']');
        }
    }
}

fn canonical_cse_signature(node: &NodeDef) -> String {
    let mut pairs: Vec<(&str, &ArgVal)> = node.args.iter().map(|(k, v)| (k.as_str(), v)).collect();
    crate::compact_sort_by(&mut pairs, |a, b| a.0.cmp(b.0));
    let mut sig = String::with_capacity(96);
    sig.push_str(&node.op);
    sig.push('|');
    for (k, v) in pairs {
        sig.push_str(k);
        sig.push('=');
        canonical_cse_arg(v, &mut sig);
        sig.push(';');
    }
    sig
}

fn resolve_alias(id: &str, alias: &HashMap<String, String>) -> String {
    let mut cur = id;
    while let Some(next) = alias.get(cur) {
        cur = next.as_str();
    }
    cur.to_string()
}

/// Structural Common Subexpression Elimination (`optimize_graph_cse`):
/// Deduplicates pure nodes with identical `(op, sorted exact parameters, canonical inputs)` in
/// topological order, rewrites all downstream node & output references, and preserves bit-exact
/// per-pixel evaluation across all PBR channels.
pub fn optimize_graph_cse(graph: &MaterialGraph) -> Result<(MaterialGraph, CseReport), String> {
    let order = graph.topo_order()?;
    let before_nodes = graph.nodes.len();
    let mut alias: HashMap<String, String> = HashMap::new();
    let mut seen: HashMap<String, String> = HashMap::new();
    let mut merged_pairs: Vec<(String, String)> = Vec::new();
    let mut rewritten: Vec<Option<NodeDef>> = vec![None; before_nodes];

    for idx in order {
        let mut node = graph.nodes[idx].clone();
        for (k, v) in &mut node.args {
            if is_input_port_for_op(&node.op, k)
                && let ArgVal::Ident(dep) = v
            {
                *dep = resolve_alias(dep, &alias);
            }
        }
        let sig = canonical_cse_signature(&node);
        if let Some(canon_id) = seen.get(&sig) {
            alias.insert(node.id.clone(), canon_id.clone());
            merged_pairs.push((node.id.clone(), canon_id.clone()));
        } else {
            seen.insert(sig, node.id.clone());
            rewritten[idx] = Some(node);
        }
    }

    let kept: Vec<NodeDef> = rewritten.into_iter().flatten().collect();

    let mut optimized = graph.clone();
    optimized.nodes = kept;
    optimized.output.albedo = resolve_alias(&optimized.output.albedo, &alias);
    optimized.output.normal = resolve_alias(&optimized.output.normal, &alias);
    optimized.output.roughness = resolve_alias(&optimized.output.roughness, &alias);
    optimized.output.metallic = resolve_alias(&optimized.output.metallic, &alias);
    optimized.output.height = resolve_alias(&optimized.output.height, &alias);
    optimized.output.ao = resolve_alias(&optimized.output.ao, &alias);
    if let Some(ref mut em) = optimized.output.emissive {
        *em = resolve_alias(em, &alias);
    }
    if let Some(ref mut cc) = optimized.output.clearcoat {
        *cc = resolve_alias(cc, &alias);
    }
    if let Some(ref mut bn) = optimized.output.bent_normal {
        *bn = resolve_alias(bn, &alias);
    }
    if let Some(ref mut an) = optimized.output.anisotropy {
        *an = resolve_alias(an, &alias);
    }
    if let Some(ref mut sss) = optimized.output.subsurface {
        *sss = resolve_alias(sss, &alias);
    }

    let after_nodes = optimized.nodes.len();
    let cse_merged = merged_pairs.len();
    Ok((
        optimized,
        CseReport {
            before_nodes,
            after_nodes,
            cse_merged,
            merged_pairs,
        },
    ))
}

/// Combined Graph Optimizer (`optimize_graph` = CSE followed by DNE).
/// Folds identical subexpressions and prunes all unreachable dead branches while guaranteeing
/// bit-exact per-pixel output equivalence across all PBR channels.
pub fn optimize_graph(graph: &MaterialGraph) -> Result<(MaterialGraph, OptimizeReport), String> {
    let before_nodes = graph.nodes.len();
    let (after_cse, cse_rep) = optimize_graph_cse(graph)?;
    let (final_g, dne_rep) = optimize_graph_dne(&after_cse)?;
    Ok((
        final_g,
        OptimizeReport {
            before_nodes,
            after_nodes: dne_rep.after_nodes,
            cse_merged: cse_rep.cse_merged,
            dne_removed: dne_rep.removed_nodes.len(),
            merged_pairs: cse_rep.merged_pairs,
            removed_nodes: dne_rep.removed_nodes,
        },
    ))
}

fn op_category(op: &str) -> &'static str {
    all_op_specs()
        .iter()
        .find(|&&(name, _, _)| name == op)
        .map(|&(_, cat, _)| cat)
        .unwrap_or("node")
}

fn input_port_edges(node: &NodeDef) -> Vec<(&str, &str)> {
    let mut edges = Vec::new();
    for (k, v) in &node.args {
        if is_input_port_for_op(&node.op, k)
            && let ArgVal::Ident(id) = v
        {
            edges.push((k.as_str(), id.as_str()));
        }
    }
    edges
}

fn output_channel_pairs(graph: &MaterialGraph) -> Vec<(&'static str, &str)> {
    let mut pairs = vec![
        ("albedo", graph.output.albedo.as_str()),
        ("normal", graph.output.normal.as_str()),
        ("roughness", graph.output.roughness.as_str()),
        ("metallic", graph.output.metallic.as_str()),
        ("height", graph.output.height.as_str()),
        ("ao", graph.output.ao.as_str()),
    ];
    if let Some(ref em) = graph.output.emissive {
        pairs.push(("emissive", em.as_str()));
    }
    if let Some(ref cc) = graph.output.clearcoat {
        pairs.push(("clearcoat", cc.as_str()));
    }
    if let Some(ref bn) = graph.output.bent_normal {
        pairs.push(("bent_normal", bn.as_str()));
    }
    if let Some(ref an) = graph.output.anisotropy {
        pairs.push(("anisotropy", an.as_str()));
    }
    if let Some(ref sss) = graph.output.subsurface {
        pairs.push(("subsurface", sss.as_str()));
    }
    pairs
}

/// Export a `MaterialGraph` DAG as a clean Mermaid `flowchart LR` diagram with op categories,
/// port labels, dead-node annotations, and PBR output channel bindings.
pub fn export_graph_mermaid(graph: &MaterialGraph) -> Result<String, String> {
    let order = graph.topo_order()?;
    let live = graph.live_nodes();
    let mut out = String::with_capacity(2048);
    let _ = writeln!(out, "flowchart LR");
    let _ = writeln!(
        out,
        "  %% Rugor Material DAG: {} ({}x{}, {} nodes, {} dead)",
        graph.name,
        graph.width,
        graph.height,
        graph.nodes.len(),
        graph.nodes.len().saturating_sub(live.len())
    );
    for &idx in &order {
        let n = &graph.nodes[idx];
        let cat = op_category(&n.op);
        let dead_tag = if live.contains(&n.id) { "" } else { " [DEAD]" };
        let _ = writeln!(
            out,
            "  n_{}[\"{}: {} ({}){}\"]",
            n.id, n.id, n.op, cat, dead_tag
        );
    }
    let _ = writeln!(out, "  PBR_OUTPUT([\"PBR Output: {}\"])", graph.name);
    for &idx in &order {
        let n = &graph.nodes[idx];
        for (port, dep) in input_port_edges(n) {
            let _ = writeln!(out, "  n_{} -->|{}| n_{}", dep, port, n.id);
        }
    }
    for (ch, target) in output_channel_pairs(graph) {
        let _ = writeln!(out, "  n_{} ==>|{}| PBR_OUTPUT", target, ch);
    }
    Ok(out)
}

/// Export a `MaterialGraph` DAG as a Graphviz DOT (`digraph`) diagram with op categories,
/// port labels, dead-node styling, and PBR output channel bindings.
pub fn export_graph_dot(graph: &MaterialGraph) -> Result<String, String> {
    let order = graph.topo_order()?;
    let live = graph.live_nodes();
    let mut out = String::with_capacity(2048);
    let safe_name = graph.name.replace('"', "\\\"");
    let _ = writeln!(out, "digraph \"{safe_name}\" {{");
    let _ = writeln!(out, "  rankdir=LR;");
    let _ = writeln!(out, "  node [shape=box, style=rounded, fontname=\"Helvetica\"];");
    for &idx in &order {
        let n = &graph.nodes[idx];
        let cat = op_category(&n.op);
        let extra = if live.contains(&n.id) {
            ""
        } else {
            ", style=\"rounded,dashed\", color=gray"
        };
        let _ = writeln!(
            out,
            "  \"{}\" [label=\"{}\\n{} [{}]\"{}];",
            n.id, n.id, n.op, cat, extra
        );
    }
    let _ = writeln!(
        out,
        "  \"PBR_OUTPUT\" [shape=doubleoctagon, label=\"PBR Output\\n{safe_name}\"];"
    );
    for &idx in &order {
        let n = &graph.nodes[idx];
        for (port, dep) in input_port_edges(n) {
            let _ = writeln!(out, "  \"{}\" -> \"{}\" [label=\"{}\"];", dep, n.id, port);
        }
    }
    for (ch, target) in output_channel_pairs(graph) {
        let _ = writeln!(
            out,
            "  \"{}\" -> \"PBR_OUTPUT\" [label=\"{}\", penwidth=2.0];",
            target, ch
        );
    }
    out.push_str("}\n");
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const MINIMAL_VALID: &str = r#"material "unit_mat" {
  res: 256
  normal_format: opengl
  seed: 7
  h = fbm(mode=simplex, scale=4, octaves=3)
  n = height_to_normal(src=h, strength=2.0)
  ao = height_to_ao(src=h, radius=0.02, directions=6, steps=4)
  alb = color(#808080)
  r = constant(0.5)
  m = constant(0.0)
  output {
    albedo: alb
    normal: n
    roughness: r
    metallic: m
    height: h
    ao: ao
  }
}"#;

    #[test]
    fn test_dsl_parse_and_shorthand_roundtrip() {
        let g = parse_rgm(MINIMAL_VALID).unwrap();
        assert_eq!(g.name, "unit_mat");
        assert_eq!(g.width, 256);
        assert_eq!(g.height, 256);
        assert_eq!(g.seed, 7);
        assert!(g.output.emissive.is_none());
        assert!(g.output.clearcoat.is_none());
        let dsl = g.to_dsl();
        assert!(dsl.contains("  res: 256\n"));
        let g2 = parse_rgm(&dsl).unwrap();
        assert_eq!(g.nodes.len(), g2.nodes.len());
    }

    #[test]
    fn test_dsl_non_square_res_and_width_height_headers() {
        let trim_dsl = MINIMAL_VALID.replace("res: 256", "res: 2048x1024");
        let g = parse_rgm(&trim_dsl).unwrap();
        assert_eq!(g.resolution(), (2048, 1024));
        let serialized = g.to_dsl();
        assert!(serialized.contains("  res: 2048x1024\n"));
        let g2 = parse_rgm(&serialized).unwrap();
        assert_eq!(g2.resolution(), (2048, 1024));

        let wh_dsl = MINIMAL_VALID.replace("res: 256", "width: 512\n  height: 256");
        let g3 = parse_rgm(&wh_dsl).unwrap();
        assert_eq!(g3.resolution(), (512, 256));
    }

    #[test]
    fn test_dsl_extended_emissive_clearcoat_and_live_nodes() {
        let ext_dsl = r#"material "ext_mat" {
  res: 128
  h = fbm(scale=4, octaves=2)
  n = height_to_normal(src=h)
  ao = height_to_ao(src=h)
  alb = color(#667788)
  r = constant(0.4)
  m = constant(0.0)
  em = color(#00ccff)
  cc = constant(0.9)
  dead = perlin(scale=2)
  output {
    albedo: alb
    normal: n
    roughness: r
    metallic: m
    height: h
    ao: ao
    emissive: em
    clearcoat: cc
  }
}"#;
        let g = parse_rgm(ext_dsl).unwrap();
        assert_eq!(g.output.emissive.as_deref(), Some("em"));
        assert_eq!(g.output.clearcoat.as_deref(), Some("cc"));
        let live = g.live_nodes();
        assert!(live.contains("em"));
        assert!(live.contains("cc"));
        assert!(!live.contains("dead"));
        let rt = parse_rgm(&g.to_dsl()).unwrap();
        assert_eq!(rt.output.emissive.as_deref(), Some("em"));
        assert_eq!(rt.output.clearcoat.as_deref(), Some("cc"));
    }

    #[test]
    fn test_dsl_rejects_cycles_and_self_loops() {
        let cyclic = r#"material "cyc" {
  a = blend(a=b, b=c, mode=mix)
  b = invert(src=a)
  c = constant(0.5)
  n = height_to_normal(src=c)
  alb = color(#808080)
  output { albedo: alb normal: n roughness: c metallic: c height: a ao: c }
}"#;
        let err = parse_rgm(cyclic).unwrap_err();
        assert!(err.contains("cycle"), "expected cycle error, got: {err}");

        let self_loop = r#"material "self" {
  a = invert(src=a)
  c = constant(0.5)
  n = height_to_normal(src=c)
  alb = color(#808080)
  output { albedo: alb normal: n roughness: c metallic: c height: a ao: c }
}"#;
        let err2 = parse_rgm(self_loop).unwrap_err();
        assert!(err2.contains("cycle"), "expected self-loop cycle error, got: {err2}");
    }

    #[test]
    fn test_dsl_rejects_unknown_op_duplicate_id_and_missing_ref() {
        let bad_op = MINIMAL_VALID.replace("fbm(", "nonexistent_op(");
        assert!(parse_rgm(&bad_op).unwrap_err().contains("unknown node op"));

        let dup_id = MINIMAL_VALID.replace("m = constant(0.0)", "r = constant(0.0)");
        assert!(parse_rgm(&dup_id).unwrap_err().contains("duplicate node id"));

        let missing_ref = MINIMAL_VALID.replace("albedo: alb", "albedo: ghost");
        assert!(parse_rgm(&missing_ref).unwrap_err().contains("unknown node 'ghost'"));
    }

    #[test]
    fn test_dsl_rejects_malformed_syntax() {
        assert!(parse_rgm("not_material \"x\" {}").is_err());
        assert!(parse_rgm("material \"unterminated\" { res: 128").is_err());
        assert!(parse_rgm("material \"no_out\" { h = constant(0.5) }").is_err());
        assert!(parse_rgm("material \"bad_str { res: 128 }").is_err());
        assert!(parse_rgm("material \"bad_hdr\" { bogus: 123 }").is_err());
        assert!(parse_rgm("material \"bad_char\" { @ }").is_err());
    }

    #[test]
    fn test_dsl_semantic_patch_and_error_bounds() {
        let mut g = parse_rgm(MINIMAL_VALID).unwrap();
        g.apply_patch("res", "512x256").unwrap();
        assert_eq!(g.resolution(), (512, 256));
        g.apply_patch("width", "1024").unwrap();
        assert_eq!(g.resolution(), (1024, 256));
        g.apply_patch("h.scale", "12").unwrap();
        assert!((g.node("h").unwrap().get_f32("scale", 0.0) - 12.0).abs() < 1e-5);
        g.apply_patch("output.clearcoat", "r").unwrap();
        assert_eq!(g.output.clearcoat.as_deref(), Some("r"));
        g.apply_patch("output.clearcoat", "none").unwrap();
        assert!(g.output.clearcoat.is_none());

        assert!(g.apply_patch("res", "16").is_err());
        assert!(g.apply_patch("res", "99999").is_err());
        assert!(g.apply_patch("missing.scale", "4").is_err());
        assert!(g.apply_patch("output.bogus", "r").is_err());
    }

    #[test]
    fn test_dsl_parse_res_spec_and_op_registry() {
        assert_eq!(parse_res_spec("1024").unwrap(), (1024, 1024));
        assert_eq!(parse_res_spec("2048x1024").unwrap(), (2048, 1024));
        assert_eq!(parse_res_spec("512X256").unwrap(), (512, 256));
        assert!(parse_res_spec("32").is_err());
        assert!(parse_res_spec("abc").is_err());
        assert!(is_known_op("edge_detect"));
        assert!(is_known_op("splatter"));
        assert!(is_known_op("flood_fill_random"));
        assert!(is_known_op("flood_fill_gradient"));
        assert!(is_known_op("flood_fill_bbox"));
        assert!(is_known_op("image_input"));
        assert!(is_known_op("height_to_bent_normal"));
        assert!(is_known_op("multi_dir_warp"));
        assert!(is_known_op("stochastic_tile"));
        assert!(is_known_op("delight"));
        assert!(is_known_op("spline_stroke"));
        assert!(is_known_op("height_to_thickness"));
        assert!(is_known_op("normal_blend"));
        assert!(is_known_op("hsl_adjust"));
        assert!(is_known_op("morphology"));
        assert!(is_known_op("dir_blur"));
        assert!(is_known_op("reaction_diffusion"));
        assert!(is_known_op("gradient_dynamic"));
        assert!(is_known_op("quantize"));
        assert!(is_known_op("cracks"));
        assert!(is_known_op("curvature_ms"));
        assert!(is_known_op("kuwahara"));
        assert!(is_known_op("wood_grain"));
        assert!(is_known_op("fabric_weave"));
        assert!(is_known_op("height_blend"));
        assert!(is_known_op("scratches"));
        assert!(is_known_op("gabor_noise"));
        assert!(is_known_op("distance"));
        assert!(is_known_op("halftone"));
        assert!(is_known_op("tile_heal"));
        assert!(is_known_op("marble_veins"));
        assert!(is_known_op("shape_splatter"));
        assert!(is_known_op("color_balance"));
        assert!(is_known_op("flow_warp"));
        assert!(is_known_op("scales"));
        assert!(is_known_op("knurling"));
        assert!(is_known_op("caustics"));
        assert!(is_known_op("crystal_facets"));
        assert!(is_known_op("edge_mask"));
        assert!(is_known_op("herringbone"));
        assert!(is_known_op("dust_accumulate"));
        assert!(is_known_op("ripple"));
        assert!(is_known_op("channel_mix"));
        assert!(is_known_op("crater"));
        assert!(is_known_op("hex_tile"));
        assert!(is_known_op("tri_tile"));
        assert!(is_known_op("chromatic_shift"));
        assert!(is_known_op("swirl"));
        assert!(is_known_op("emboss"));
        assert!(all_op_specs().len() >= 80);

        let g1 = parse_rgm(MINIMAL_VALID).unwrap();
        let mut g2 = g1.clone();
        g2.apply_patch("seed", "99").unwrap();
        g2.apply_patch("h.scale", "8").unwrap();
        let d = diff_graphs(&g1, &g2);
        assert!(d.header_changes.iter().any(|s| s.contains("seed: 7 -> 99")));
        assert_eq!(d.modified_nodes.len(), 1);
        assert_eq!(d.modified_nodes[0].id, "h");
    }

    #[test]
    fn test_dsl_wood_grain_and_fabric_weave_op_registry_55() {
        let dsl = r#"material "wood_textile_55" {
  res: 128
  normal_format: opengl
  seed: 55
  w = wood_grain(rings=14, distortion=0.4, knots=3, fiber_scale=32)
  f = fabric_weave(pattern=twill_3_1, warp_count=20, weft_count=20, thread_width=0.84, crimp=0.7, out=warp_mask)
  w2 = weave(pattern=twill_3_1, warp_count=16, weft_count=16, thread_width=0.82, crimp=0.65)
  h = blend(a=w, b=w2, mask=f, mode=mix, opacity=0.5)
  n = height_to_normal(src=h, strength=3.0)
  ao = height_to_ao(src=h, radius=0.03)
  c = color_ramp(src=h, stops=[0.0:#4a3525, 1.0:#b88a5a])
  r = constant(0.6)
  m = constant(0.0)
  output { albedo: c  normal: n  roughness: r  metallic: m  height: h  ao: ao }
}"#;
        let g = parse_rgm(dsl).unwrap();
        let g2 = parse_rgm(&g.to_dsl()).unwrap();
        assert_eq!(g2.nodes.len(), g.nodes.len());
        assert!(all_op_specs().len() >= 55);
    }

    #[test]
    fn test_dne_prunes_dead_nodes_and_graph_mermaid_dot_exports() {
        let dsl = r#"material "dne_viz_mat" {
  res: 64
  seed: 7
  h = fbm(mode=simplex, scale=4, octaves=3)
  dead_a = perlin(scale=8)
  dead_b = invert(src=dead_a)
  n = height_to_normal(src=h, strength=2.5)
  ao = height_to_ao(src=h, radius=0.02, directions=6, steps=4)
  alb = color_ramp(src=h, stops=[0.0:#4a4a4a, 1.0:#b8b8b8])
  r = constant(0.5)
  m = constant(0.0)
  output { albedo: alb  normal: n  roughness: r  metallic: m  height: h  ao: ao }
}"#;
        let g = parse_rgm(dsl).unwrap();
        let stats = g.inspect_stats(None).unwrap();
        assert_eq!(stats.total_nodes, 8);
        assert_eq!(stats.live_nodes, 6);
        assert_eq!(stats.dead_nodes, 2);

        let (opt, rep) = optimize_graph_dne(&g).unwrap();
        assert_eq!(rep.before_nodes, 8);
        assert_eq!(rep.after_nodes, 6);
        assert_eq!(rep.removed_nodes, vec!["dead_a".to_string(), "dead_b".to_string()]);
        assert_eq!(opt.inspect_stats(None).unwrap().dead_nodes, 0);

        let mmd = export_graph_mermaid(&g).unwrap();
        assert!(mmd.starts_with("flowchart LR\n"));
        assert!(mmd.contains("[DEAD]"));
        assert!(mmd.contains("-->|src|"));
        assert!(mmd.contains("==>|albedo| PBR_OUTPUT"));

        let dot = export_graph_dot(&opt).unwrap();
        assert!(dot.starts_with("digraph \"dne_viz_mat\" {\n"));
        assert!(dot.trim_end().ends_with('}'));
        assert!(!dot.contains("dead_a"));
        assert!(dot.contains("-> \"PBR_OUTPUT\" [label=\"normal\""));
    }

    #[test]
    fn test_cse_and_combined_optimize_graph_merges_duplicates_and_prunes_dead() {
        let dsl = r#"material "cse_dne_unit" {
  res: 64
  seed: 19
  h1 = fbm(mode=simplex, scale=4, octaves=3)
  h2 = fbm(octaves=3, scale=4, mode=simplex)
  inv1 = invert(src=h1)
  inv2 = invert(src=h2)
  dead_dup = fbm(mode=simplex, scale=4, octaves=3)
  dead_leaf = perlin(scale=12)
  h = blend(a=inv1, b=inv2, mode=mix, opacity=0.5)
  n = height_to_normal(src=h, strength=2.0)
  ao = height_to_ao(src=h, radius=0.02, directions=6, steps=4)
  alb = color_ramp(src=h, stops=[0.0:#4a4a4a, 1.0:#b8b8b8])
  r = constant(0.5)
  m = constant(0.0)
  output { albedo: alb  normal: n  roughness: r  metallic: m  height: h  ao: ao }
}"#;
        let g = parse_rgm(dsl).unwrap();
        let (opt, rep) = optimize_graph(&g).unwrap();
        assert_eq!(rep.before_nodes, 12);
        // h2 -> h1, dead_dup -> h1, inv2 -> inv1 (3 CSE merges) + dead_leaf (1 DNE prune) = 8 remaining!
        assert_eq!(rep.cse_merged, 3, "expected 3 CSE merges: {:?}", rep.merged_pairs);
        assert_eq!(rep.dne_removed, 1, "expected 1 DNE prune: {:?}", rep.removed_nodes);
        assert_eq!(rep.after_nodes, 8);
        assert!(opt.topo_order().is_ok());
        // Downstream blend node `h` must now point both a and b to `inv1`
        let h_node = opt.node("h").unwrap();
        assert_eq!(h_node.get_ref("a"), Some("inv1"));
        assert_eq!(h_node.get_ref("b"), Some("inv1"));
    }

    #[test]
    fn test_dsl_70_ops_milestone_registry() {
        let specs = all_op_specs();
        assert_eq!(specs.len(), 100);
        let mut names = std::collections::HashSet::new();
        for &(op, _, _) in specs {
            assert!(is_known_op(op), "op '{op}' missing from is_known_op");
            assert!(names.insert(op), "duplicate op '{op}' in all_op_specs");
        }
    }

    #[test]
    fn test_all_30_presets_parse_valid_dag_zero_dead_nodes_and_unique_ids() {
        let mut ids = std::collections::HashSet::new();
        assert_eq!(crate::presets::PRESETS.len(), 40);
        for p in crate::presets::PRESETS {
            assert!(ids.insert(p.id), "duplicate preset id '{}'", p.id);
            let g = parse_rgm(p.dsl).unwrap_or_else(|e| panic!("preset '{}' parse failed: {e}", p.id));
            let stats = g.inspect_stats(None).unwrap_or_else(|e| panic!("preset '{}' inspect failed: {e}", p.id));
            assert_eq!(
                stats.dead_nodes, 0,
                "preset '{}' should have 0 dead nodes, got {}",
                p.id, stats.dead_nodes
            );
            assert!(
                stats.estimated_tokens < 700,
                "preset '{}' exceeds 700 token budget: {}",
                p.id, stats.estimated_tokens
            );
            let rt = parse_rgm(&g.to_dsl()).unwrap_or_else(|e| panic!("preset '{}' roundtrip failed: {e}", p.id));
            assert_eq!(rt.nodes.len(), g.nodes.len());
        }
    }
}
