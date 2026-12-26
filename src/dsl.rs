//! Compact declarative `.rgm` (Rugor Material DSL) parser, AST, validator, formatter, and semantic patcher.
//! Designed to represent full AAA 6-channel PBR material graphs in ~150–400 tokens (< 1,000 tokens).

use crate::image::{linear_rgb_to_hex, parse_hex_color_linear, NormalFormat};
use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;

#[derive(Debug, Clone)]
pub struct MaterialGraph {
    pub name: String,
    pub res: u32,
    pub normal_format: NormalFormat,
    pub seed: u32,
    pub nodes: Vec<NodeDef>,
    pub output: PbrOutputRefs,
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
            if matches!(
                k.as_str(),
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
            ) && let ArgVal::Ident(id) = v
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
        let _ = writeln!(out, "  res: {}", self.res);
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
        out.push_str("  }\n");
        out.push_str("}\n");
        out
    }

    /// Apply a semantic key=value patch like `bricks.damage=0.35`, `res=2048`, `seed=99`,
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
                let r: u32 = v
                    .parse()
                    .map_err(|_| format!("invalid resolution '{v}'"))?;
                if !(64..=8192).contains(&r) {
                    return Err("res must be between 64 and 8192".to_string());
                }
                self.res = r;
                return Ok(format!("set material.res = {r}"));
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
            "patch key '{k}' must be top-level (res/seed/normal_format), output.<ch>, or <node>.<param>"
        ))
    }

    /// Return names of nodes actually reachable from the 6 PBR outputs.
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
}

pub fn estimate_tokens(text: &str) -> usize {
    // Realistic BPE-like token estimate (~3.6 chars per token for dense code/DSL)
    let words = text
        .split(|c: char| c.is_whitespace() || matches!(c, '(' | ')' | '{' | '}' | ',' | '=' | '[' | ']'))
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
            | "voronoi"
            | "tile_gen"
            | "weave"
            | "aniso_scratch"
            | "gradient"
            | "shape"
            | "dir_warp"
            | "slope_blur"
            | "histogram_scan"
            | "histogram_range"
            | "levels"
            | "curve"
            | "bevel"
            | "blur"
            | "height_to_normal"
            | "height_to_ao"
            | "curvature"
            | "weathering"
            | "blend"
            | "color_ramp"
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
        ("voronoi", "generator", "scale, scale_x, scale_y, jitter, mode(f1|f2|f2_f1|cracks|cell_id|smooth_f1), metric(euclidean|manhattan|chebyshev), seed"),
        ("tile_gen", "generator", "pattern(brick|herringbone|hex|scales|grid), tiles_x, tiles_y, mortar, bevel, offset, rand_height, rand_rot, rand_scale, damage, out(height|id|mask), seed"),
        ("weave", "generator", "pattern(plain|twill|satin|basket), threads_x, threads_y, width, arch, twist, gap"),
        ("aniso_scratch", "generator", "mode(linear|concentric|crosshatch), scale, angle, density, length, depth, roughness_var, seed"),
        ("gradient", "generator", "mode(linear|radial|axial|saw|checker), scale, angle"),
        ("shape", "generator", "kind(circle|square|polygon|star|capsule|paraboloid|thorn), sides, repeat_x, repeat_y, radius, roundness, falloff, rotation"),
        ("dir_warp", "filter", "src, warp_map, intensity, angle"),
        ("slope_blur", "filter", "src, slope, intensity, samples, mode(min|max|blur)"),
        ("histogram_scan", "filter", "src, position, contrast, invert"),
        ("histogram_range", "filter", "src, range, position"),
        ("levels", "filter", "src, in_low, in_high, gamma, out_low, out_high"),
        ("curve", "filter", "src, points([(x:y,...)] cubic Hermite)"),
        ("bevel", "filter", "src, distance, smoothness, profile(linear|round|step)"),
        ("blur", "filter", "src, radius"),
        ("height_to_normal", "pbr", "src, strength, kernel(sobel|scharr), format(opengl|directx)"),
        ("height_to_ao", "pbr", "src, radius, directions, steps, strength, bias"),
        ("curvature", "pbr", "src, radius, intensity, mode(laplacian|convex|cavity|edge_wear)"),
        ("weathering", "pbr", "kind(moss|rust|water|dust), height, ao, curv, amount, seed"),
        ("blend", "composite", "a, b, mask, opacity, mode(mix|add|sub|mul|screen|overlay|min|max|height_blend|soft_light), contrast"),
        ("color_ramp", "color", "src, stops([pos:#RRGGBB,...]), hue_shift, sat, val"),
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
        ArgVal::Ident(s) => out.push_str(s),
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
                let s = std::str::from_utf8(&bytes[i..i + 7]).unwrap().to_string();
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
                let s = std::str::from_utf8(&bytes[start..i]).unwrap();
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
                let s = std::str::from_utf8(&bytes[start..i]).unwrap().to_string();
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

    fn expect(&mut self, expected: Tok) -> Result<(), String> {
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
        self.expect(Tok::LBrace)?;

        let mut res: u32 = 1024;
        let mut normal_format = NormalFormat::OpenGl;
        let mut seed: u32 = 42;
        let mut nodes: Vec<NodeDef> = Vec::new();
        let mut output: Option<PbrOutputRefs> = None;

        while let Some(tok) = self.peek() {
            if tok == &Tok::RBrace {
                self.next();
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
                            Some(Tok::Num(n)) => res = n.round().clamp(64.0, 8192.0) as u32,
                            other => return Err(format!("expected res number, found {:?}", other)),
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

        let output = output.ok_or("missing `output { ... }` block in material")?;
        let graph = MaterialGraph {
            name,
            res,
            normal_format,
            seed,
            nodes,
            output,
        };
        graph.topo_order()?;
        Ok(graph)
    }

    fn parse_output_block(&mut self) -> Result<PbrOutputRefs, String> {
        self.expect(Tok::LBrace)?;
        let mut albedo = None;
        let mut normal = None;
        let mut roughness = None;
        let mut metallic = None;
        let mut height = None;
        let mut ao = None;

        while let Some(tok) = self.peek() {
            if tok == &Tok::RBrace {
                self.next();
                break;
            }
            let ch = match self.next() {
                Some(Tok::Ident(s)) => s,
                other => return Err(format!("expected output channel name, found {:?}", other)),
            };
            self.expect(Tok::Colon)?;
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
                other => return Err(format!("unknown output channel '{other}'")),
            }
        }

        Ok(PbrOutputRefs {
            albedo: albedo.ok_or("output missing 'albedo'")?,
            normal: normal.ok_or("output missing 'normal'")?,
            roughness: roughness.ok_or("output missing 'roughness'")?,
            metallic: metallic.ok_or("output missing 'metallic'")?,
            height: height.ok_or("output missing 'height'")?,
            ao: ao.ok_or("output missing 'ao'")?,
        })
    }

    fn parse_arg_list(&mut self) -> Result<Vec<(String, ArgVal)>, String> {
        self.expect(Tok::LParen)?;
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
                    self.expect(Tok::Colon)?;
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
