//! Core 2D seamless periodic image buffers and 6-channel PBR material output set.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NormalFormat {
    OpenGl,  // +Y up (glTF 2.0, Blender, Maya)
    DirectX, // -Y up (Unreal Engine, Direct3D)
}

impl NormalFormat {
    pub fn as_str(self) -> &'static str {
        match self {
            NormalFormat::OpenGl => "opengl",
            NormalFormat::DirectX => "directx",
        }
    }

    pub fn from_str_name(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "opengl" | "gl" | "+y" => Some(NormalFormat::OpenGl),
            "directx" | "dx" | "-y" => Some(NormalFormat::DirectX),
            _ => None,
        }
    }
}

/// Single-channel f32 seamless 2D texture buffer.
#[derive(Debug, Clone)]
pub struct ScalarBuf {
    pub width: u32,
    pub height: u32,
    pub data: Vec<f32>,
}

impl ScalarBuf {
    pub fn new(width: u32, height: u32, fill: f32) -> Self {
        Self {
            width,
            height,
            data: vec![fill; (width as usize) * (height as usize)],
        }
    }

    #[inline(always)]
    pub fn idx_wrap(&self, x: i32, y: i32) -> usize {
        let wx = x.rem_euclid(self.width as i32) as usize;
        let wy = y.rem_euclid(self.height as i32) as usize;
        wy * (self.width as usize) + wx
    }

    #[inline(always)]
    pub fn get_wrap(&self, x: i32, y: i32) -> f32 {
        self.data[self.idx_wrap(x, y)]
    }

    /// Periodic bilinear sample with normalized UV in (-inf, +inf) wrapped to [0, 1).
    #[inline]
    pub fn sample_bilinear(&self, u: f32, v: f32) -> f32 {
        let w = self.width as f32;
        let h = self.height as f32;
        let fx = u.rem_euclid(1.0) * w;
        let fy = v.rem_euclid(1.0) * h;
        let x0 = fx.floor() as i32;
        let y0 = fy.floor() as i32;
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let c00 = self.get_wrap(x0, y0);
        let c10 = self.get_wrap(x0 + 1, y0);
        let c01 = self.get_wrap(x0, y0 + 1);
        let c11 = self.get_wrap(x0 + 1, y0 + 1);
        let a = c00 + (c10 - c00) * tx;
        let b = c01 + (c11 - c01) * tx;
        a + (b - a) * ty
    }

    pub fn min_max_mean_std(&self) -> (f32, f32, f32, f32) {
        if self.data.is_empty() {
            return (0.0, 0.0, 0.0, 0.0);
        }
        let mut mn = f32::INFINITY;
        let mut mx = f32::NEG_INFINITY;
        let mut sum = 0.0f64;
        for &v in &self.data {
            if v < mn {
                mn = v;
            }
            if v > mx {
                mx = v;
            }
            sum += v as f64;
        }
        let n = self.data.len() as f64;
        let mean = sum / n;
        let mut var = 0.0f64;
        for &v in &self.data {
            let d = v as f64 - mean;
            var += d * d;
        }
        (mn, mx, mean as f32, (var / n).sqrt() as f32)
    }

    pub fn to_color(&self) -> ColorBuf {
        let mut out = Vec::with_capacity(self.data.len());
        for &v in &self.data {
            out.push([v, v, v, 1.0]);
        }
        ColorBuf {
            width: self.width,
            height: self.height,
            data: out,
        }
    }
}

/// 4-channel RGBA f32 seamless 2D texture buffer (linear RGB for albedo, encoded [0,1] for normals).
#[derive(Debug, Clone)]
pub struct ColorBuf {
    pub width: u32,
    pub height: u32,
    pub data: Vec<[f32; 4]>,
}

impl ColorBuf {
    pub fn new(width: u32, height: u32, fill: [f32; 4]) -> Self {
        Self {
            width,
            height,
            data: vec![fill; (width as usize) * (height as usize)],
        }
    }

    #[inline(always)]
    pub fn idx_wrap(&self, x: i32, y: i32) -> usize {
        let wx = x.rem_euclid(self.width as i32) as usize;
        let wy = y.rem_euclid(self.height as i32) as usize;
        wy * (self.width as usize) + wx
    }

    #[inline(always)]
    pub fn get_wrap(&self, x: i32, y: i32) -> [f32; 4] {
        self.data[self.idx_wrap(x, y)]
    }

    #[inline]
    pub fn sample_bilinear(&self, u: f32, v: f32) -> [f32; 4] {
        let w = self.width as f32;
        let h = self.height as f32;
        let fx = u.rem_euclid(1.0) * w;
        let fy = v.rem_euclid(1.0) * h;
        let x0 = fx.floor() as i32;
        let y0 = fy.floor() as i32;
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let c00 = self.get_wrap(x0, y0);
        let c10 = self.get_wrap(x0 + 1, y0);
        let c01 = self.get_wrap(x0, y0 + 1);
        let c11 = self.get_wrap(x0 + 1, y0 + 1);
        let mut out = [0.0f32; 4];
        for i in 0..4 {
            let a = c00[i] + (c10[i] - c00[i]) * tx;
            let b = c01[i] + (c11[i] - c01[i]) * tx;
            out[i] = a + (b - a) * ty;
        }
        out
    }

    pub fn to_scalar_luma(&self) -> ScalarBuf {
        let data = self
            .data
            .iter()
            .map(|c| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2])
            .collect();
        ScalarBuf {
            width: self.width,
            height: self.height,
            data,
        }
    }
}

/// Polymorphic node output buffer.
#[derive(Debug, Clone)]
pub enum NodeBuf {
    Scalar(ScalarBuf),
    Color(ColorBuf),
}

impl NodeBuf {
    pub fn as_scalar(&self) -> ScalarBuf {
        match self {
            NodeBuf::Scalar(s) => s.clone(),
            NodeBuf::Color(c) => c.to_scalar_luma(),
        }
    }

    pub fn as_color(&self) -> ColorBuf {
        match self {
            NodeBuf::Color(c) => c.clone(),
            NodeBuf::Scalar(s) => s.to_color(),
        }
    }

    pub fn is_color(&self) -> bool {
        matches!(self, NodeBuf::Color(_))
    }
}

/// Complete 6-to-8-channel PBR texture set produced by the engine.
#[derive(Debug, Clone)]
pub struct PbrMaps {
    pub name: String,
    pub width: u32,
    pub height_px: u32,
    pub normal_format: NormalFormat,
    /// Linear RGB albedo [0, 1] (encoded to sRGB on PNG export, linear in EXR).
    pub albedo: ColorBuf,
    /// Tangent-space normal encoded in [0, 1]^3 (R=nx*0.5+0.5, G=ny*0.5+0.5, B=nz*0.5+0.5).
    pub normal: ColorBuf,
    /// Linear roughness [0, 1].
    pub roughness: ScalarBuf,
    /// Linear metallic [0, 1].
    pub metallic: ScalarBuf,
    /// Linear displacement height [0, 1].
    pub height: ScalarBuf,
    /// Linear ambient occlusion [0, 1].
    pub ao: ScalarBuf,
    /// Optional linear RGB emissive map [0, 1] (sRGB on PNG/glTF, linear in EXR).
    pub emissive: Option<ColorBuf>,
    /// Optional linear clearcoat intensity map [0, 1] (`KHR_materials_clearcoat` in glTF).
    pub clearcoat: Option<ScalarBuf>,
    /// Optional tangent-space bent normal map encoded in [0, 1]^3 (average unoccluded sky direction).
    pub bent_normal: Option<ColorBuf>,
    /// Optional linear anisotropy intensity map [0, 1] (for brushed metals, carbon weave, vinyl grooves).
    pub anisotropy: Option<ScalarBuf>,
    /// Optional linear subsurface scattering / thickness weight map [0, 1] (marble, jade, wax, foliage, ceramics).
    pub subsurface: Option<ScalarBuf>,
    /// Optional linear alpha / cutout opacity mask [0, 1] (`0.0` = transparent hole, `1.0` = solid).
    pub opacity: Option<ScalarBuf>,
    /// Execution backend name ("gpu-metal", "gpu-vulkan", "cpu-simd", etc.)
    pub backend: String,
    /// Total synthesis time (compute + readback) in milliseconds.
    pub compute_ms: f64,
    /// Pure GPU compute dispatch + copy time (before CPU unpack), or same as compute_ms on CPU.
    pub kernel_ms: f64,
}

#[inline]
pub fn linear_to_srgb(c: f32) -> f32 {
    let x = c.clamp(0.0, 1.0);
    if x <= 0.003_130_8 {
        x * 12.92
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    }
}

#[inline]
pub fn srgb_to_linear(c: f32) -> f32 {
    let x = c.clamp(0.0, 1.0);
    if x <= 0.040_45 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
pub fn parse_hex_color_linear(hex: &str) -> Result<[f32; 3], String> {
    let h = hex.trim().strip_prefix('#').unwrap_or(hex.trim());
    if h.len() != 6 {
        return Err(format!("expected 6-digit hex color '#RRGGBB', got '{hex}'"));
    }
    let r = u8::from_str_radix(&h[0..2], 16).map_err(|_| format!("invalid hex '{hex}'"))?;
    let g = u8::from_str_radix(&h[2..4], 16).map_err(|_| format!("invalid hex '{hex}'"))?;
    let b = u8::from_str_radix(&h[4..6], 16).map_err(|_| format!("invalid hex '{hex}'"))?;
    Ok([
        srgb_to_linear(r as f32 / 255.0),
        srgb_to_linear(g as f32 / 255.0),
        srgb_to_linear(b as f32 / 255.0),
    ])
}

#[inline]
pub fn linear_rgb_to_hex(rgb: [f32; 3]) -> String {
    let r = (linear_to_srgb(rgb[0]) * 255.0).round().clamp(0.0, 255.0) as u8;
    let g = (linear_to_srgb(rgb[1]) * 255.0).round().clamp(0.0, 255.0) as u8;
    let b = (linear_to_srgb(rgb[2]) * 255.0).round().clamp(0.0, 255.0) as u8;
    format!("#{r:02x}{g:02x}{b:02x}")
}

#[inline]
pub fn f32_to_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

#[inline]
pub fn f32_to_u16(v: f32) -> u16 {
    (v.clamp(0.0, 1.0) * 65535.0 + 0.5) as u16
}
