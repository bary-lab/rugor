//! Zero-CDN single-file interactive HTML5 WebGL2 PBR Material Inspector (`--html` -> `*_viewer.html`).
//! Embeds compact base64 PNG maps (albedo, normal, roughness, metallic, height, ao, optional emissive/clearcoat)
//! with real-time interactive relighting (3D sphere & tiled plane), 1x1/2x2 tiling toggle, and channel inspector.

use crate::export::png::{encode_gray8, encode_rgb8};
use crate::image::{f32_to_u8, linear_to_srgb, ColorBuf, NormalFormat, PbrMaps};

fn base64_encode(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((n >> 6) & 63) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(n & 63) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

fn html_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

fn downsample_dims(w: u32, h: u32, max_dim: u32) -> (u32, u32) {
    let m = w.max(h).max(1);
    if m <= max_dim {
        (w, h)
    } else {
        let sc = max_dim as f64 / m as f64;
        (
            ((w as f64 * sc).round() as u32).max(1),
            ((h as f64 * sc).round() as u32).max(1),
        )
    }
}

enum UriSrc<'a> {
    Srgb(&'a ColorBuf),
    Normal(&'a ColorBuf, bool),
    Gray(&'a [f32]),
    Orm(&'a PbrMaps),
    SolidRgb([u8; 3]),
    SolidGray(u8),
}

fn encode_data_uri(src_w: u32, src_h: u32, max_dim: u32, src: UriSrc<'_>) -> String {
    let (ow, oh) = downsample_dims(src_w, src_h, max_dim);
    let bytes = match src {
        UriSrc::Gray(data) => {
            let mut buf = Vec::with_capacity((ow as usize) * (oh as usize));
            for y in 0..oh {
                let sy = ((y as u64 * src_h as u64) / oh as u64) as usize;
                for x in 0..ow {
                    let sx = ((x as u64 * src_w as u64) / ow as u64) as usize;
                    buf.push(f32_to_u8(data[sy * src_w as usize + sx]));
                }
            }
            encode_gray8(ow, oh, &buf)
        }
        UriSrc::SolidGray(v) => encode_gray8(ow, oh, &vec![v; (ow * oh) as usize]),
        other => {
            let mut buf = Vec::with_capacity((ow as usize) * (oh as usize) * 3);
            for y in 0..oh {
                let sy = ((y as u64 * src_h as u64) / oh as u64) as usize;
                for x in 0..ow {
                    let sx = ((x as u64 * src_w as u64) / ow as u64) as usize;
                    let i = sy * src_w as usize + sx;
                    let px = match other {
                        UriSrc::Srgb(c) => {
                            let p = c.data[i];
                            [
                                f32_to_u8(linear_to_srgb(p[0])),
                                f32_to_u8(linear_to_srgb(p[1])),
                                f32_to_u8(linear_to_srgb(p[2])),
                            ]
                        }
                        UriSrc::Normal(c, flip_y) => {
                            let p = c.data[i];
                            let g = if flip_y { 1.0 - p[1] } else { p[1] };
                            [f32_to_u8(p[0]), f32_to_u8(g), f32_to_u8(p[2])]
                        }
                        UriSrc::Orm(m) => [
                            f32_to_u8(m.ao.data[i]),
                            f32_to_u8(m.roughness.data[i]),
                            f32_to_u8(m.metallic.data[i]),
                        ],
                        UriSrc::SolidRgb(rgb) => rgb,
                        _ => [0, 0, 0],
                    };
                    buf.extend_from_slice(&px);
                }
            }
            encode_rgb8(ow, oh, &buf)
        }
    };
    format!("data:image/png;base64,{}", base64_encode(&bytes))
}

/// Generate a completely self-contained zero-CDN HTML5 interactive PBR material viewer.
pub fn encode_html_viewer(maps: &PbrMaps, max_tex_res: u32) -> String {
    let w = maps.width;
    let h = maps.height_px;
    let flip_y = maps.normal_format == NormalFormat::DirectX;

    let alb_uri = encode_data_uri(w, h, max_tex_res, UriSrc::Srgb(&maps.albedo));
    let nrm_uri = encode_data_uri(w, h, max_tex_res, UriSrc::Normal(&maps.normal, flip_y));
    let rgh_uri = encode_data_uri(w, h, max_tex_res, UriSrc::Gray(&maps.roughness.data));
    let met_uri = encode_data_uri(w, h, max_tex_res, UriSrc::Gray(&maps.metallic.data));
    let hgt_uri = encode_data_uri(w, h, max_tex_res, UriSrc::Gray(&maps.height.data));
    let ao_uri = encode_data_uri(w, h, max_tex_res, UriSrc::Gray(&maps.ao.data));
    let orm_uri = encode_data_uri(w, h, max_tex_res, UriSrc::Orm(maps));
    let emi_uri = maps
        .emissive
        .as_ref()
        .map(|em| encode_data_uri(w, h, max_tex_res, UriSrc::Srgb(em)))
        .unwrap_or_else(|| encode_data_uri(2, 2, 2, UriSrc::SolidRgb([0, 0, 0])));
    let cc_uri = maps
        .clearcoat
        .as_ref()
        .map(|cc| encode_data_uri(w, h, max_tex_res, UriSrc::Gray(&cc.data)))
        .unwrap_or_else(|| encode_data_uri(2, 2, 2, UriSrc::SolidGray(0)));
    let op_uri = maps
        .opacity
        .as_ref()
        .map(|op| encode_data_uri(w, h, max_tex_res, UriSrc::Gray(&op.data)))
        .unwrap_or_else(|| encode_data_uri(2, 2, 2, UriSrc::SolidGray(255)));

    let title = html_escape(&maps.name);
    let has_em = if maps.emissive.is_some() { "true" } else { "false" };
    let has_cc = if maps.clearcoat.is_some() { "true" } else { "false" };
    let has_op = if maps.opacity.is_some() { "true" } else { "false" };
    let has_op_i = if maps.opacity.is_some() { 1 } else { 0 };
    let main_bg = if maps.opacity.is_some() {
        "repeating-conic-gradient(#1f2630 0% 25%,#12171e 0% 50%) 50%/24px 24px"
    } else {
        "radial-gradient(circle at 50% 45%,#1d2430,#0b0e13)"
    };
    let ver = env!("CARGO_PKG_VERSION");

    format!(
        r##"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>{title} — Rugor {ver} PBR Inspector</title>
<style>
:root{{--bg:#0e1116;--panel:#161b22;--border:#2b323d;--fg:#e6edf3;--muted:#8b949e;--accent:#38bdf8}}
*{{box-sizing:border-box;margin:0;padding:0}}
body{{background:var(--bg);color:var(--fg);font:13px/1.45 -apple-system,BlinkMacSystemFont,Segoe UI,sans-serif;display:flex;height:100vh;overflow:hidden}}
aside{{width:280px;background:var(--panel);border-right:1px solid var(--border);padding:16px;display:flex;flex-direction:column;gap:14px;overflow-y:auto}}
main{{flex:1;position:relative;display:flex;align-items:center;justify-content:center;background:{main_bg}}}
canvas{{width:100%;height:100%;display:block;cursor:grab}}
canvas:active{{cursor:grabbing}}
h1{{font-size:15px;font-weight:600;word-break:break-word}}
.meta{{color:var(--muted);font-size:11px}}
.grp{{display:flex;flex-direction:column;gap:6px}}
.lbl{{font-size:11px;text-transform:uppercase;letter-spacing:.06em;color:var(--muted)}}
.btns{{display:grid;grid-template-columns:1fr 1fr;gap:6px}}
.btns4{{display:grid;grid-template-columns:repeat(4,1fr);gap:6px}}
select{{background:#21262d;color:var(--fg);border:1px solid var(--border);border-radius:6px;padding:5px 8px;font-size:12px;width:100%}}
button{{background:#21262d;color:var(--fg);border:1px solid var(--border);border-radius:6px;padding:6px 8px;font-size:12px;cursor:pointer;transition:.12s}}
button:hover{{border-color:var(--accent)}}
button.on{{background:#103047;border-color:var(--accent);color:#7dd3fc}}
label.sl{{display:flex;flex-direction:column;gap:3px;font-size:12px}}
label.sl span{{display:flex;justify-content:space-between;color:var(--muted)}}
input[type=range]{{width:100%;accent-color:var(--accent)}}
.hud{{position:absolute;bottom:12px;left:16px;font-size:11px;color:var(--muted);background:rgba(14,17,22,.72);padding:5px 10px;border-radius:6px;border:1px solid var(--border);pointer-events:none}}
#wipe-line{{position:absolute;top:0;bottom:0;width:2px;background:var(--accent);box-shadow:0 0 8px rgba(56,189,248,.65);pointer-events:none;display:none}}
#wipe-tag{{position:absolute;top:12px;right:16px;font-size:11px;color:#7dd3fc;background:rgba(16,48,71,.85);padding:4px 9px;border-radius:6px;border:1px solid var(--accent);pointer-events:none;display:none}}
</style>
</head>
<body>
<aside>
<div>
<h1>{title}</h1>
<div class="meta">Rugor {ver} · {w}×{h} · {nf} · {backend}</div>
</div>
<div class="grp">
<div class="lbl">Geometry</div>
<div class="btns">
<button id="g-sphere" class="on" onclick="setGeom(0)">3D Sphere</button>
<button id="g-plane" onclick="setGeom(1)">Tiled Plane</button>
</div>
</div>
<div class="grp">
<div class="lbl">Environment Lighting</div>
<div class="btns">
<button id="e-0" class="on" title="Studio Softbox" onclick="setEnv(0)">Studio</button>
<button id="e-1" title="Outdoor Warm Sunset" onclick="setEnv(1)">Warm Sunset</button>
<button id="e-2" title="Outdoor Cool Overcast" onclick="setEnv(2)">Cool Overcast</button>
<button id="e-3" title="Dramatic Rim Light" onclick="setEnv(3)">Dramatic Rim</button>
</div>
</div>
<div class="grp">
<div class="lbl">UV Tiling Repeat</div>
<div class="btns4">
<button id="t-1" class="on" onclick="setTile(1)">1×</button>
<button id="t-2" onclick="setTile(2)">2×</button>
<button id="t-3" onclick="setTile(3)">3×</button>
<button id="t-4" onclick="setTile(4)">4×</button>
</div>
<label class="sl"><span>Repeat Scale<b id="v-tile">1×</b></span><input id="tile-sl" type="range" min="1" max="4" step="1" value="1"/></label>
</div>
<div class="grp">
<div class="lbl">Split-Wipe Compare</div>
<div class="btns">
<button id="sw-0" class="on" onclick="setSplit(0)">Single View</button>
<button id="sw-1" onclick="setSplit(1)">Split-Wipe</button>
</div>
<label class="sl"><span>Wipe Divider<b id="v-sw">50%</b></span><input id="sw" type="range" min="5" max="95" value="50"/></label>
<select id="sw-ch" onchange="setSplitCh(parseInt(this.value,10))">
<option value="1">Right: Albedo</option>
<option value="2" selected>Right: Normal</option>
<option value="3">Right: Roughness</option>
<option value="4">Right: Metallic</option>
<option value="5">Right: Height</option>
<option value="6">Right: AO</option>
<option value="7">Right: Emissive</option>
<option value="8">Right: Clearcoat</option>
<option value="9">Right: Opacity</option>
</select>
</div>
<div class="grp">
<div class="lbl">Channel View</div>
<div class="btns">
<button id="c-0" class="on" onclick="setCh(0)">PBR Lit</button>
<button id="c-1" onclick="setCh(1)">Albedo</button>
<button id="c-2" onclick="setCh(2)">Normal</button>
<button id="c-3" onclick="setCh(3)">Roughness</button>
<button id="c-4" onclick="setCh(4)">Metallic</button>
<button id="c-5" onclick="setCh(5)">Height</button>
<button id="c-6" onclick="setCh(6)">AO</button>
<button id="c-7" onclick="setCh(7)">Emissive</button>
<button id="c-8" onclick="setCh(8)">Clearcoat</button>
<button id="c-9" onclick="setCh(9)">Opacity</button>
</div>
</div>
<div class="grp">
<div class="lbl">Lighting &amp; Material</div>
<label class="sl"><span>Light Azimuth<b id="v-az">38°</b></span><input id="az" type="range" min="-180" max="180" value="38"/></label>
<label class="sl"><span>Light Elevation<b id="v-el">42°</b></span><input id="el" type="range" min="5" max="88" value="42"/></label>
<label class="sl"><span>Exposure<b id="v-ex">1.15</b></span><input id="ex" type="range" min="0.4" max="2.4" step="0.05" value="1.15"/></label>
<label class="sl"><span>Normal Scale<b id="v-ns">1.00</b></span><input id="ns" type="range" min="0.0" max="2.5" step="0.05" value="1.00"/></label>
</div>
</aside>
<main>
<canvas id="cv"></canvas>
<div id="wipe-line"></div>
<div id="wipe-tag">Lit PBR | Normal</div>
<div class="hud">Drag canvas to orbit · Split-Wipe · 4 IBL Environments · Opacity Alpha-Test · Zero-CDN WebGL2 GGX PBR</div>
</main>
<script>
const MAPS={{
albedo:"{alb_uri}",normal:"{nrm_uri}",roughness:"{rgh_uri}",metallic:"{met_uri}",
height:"{hgt_uri}",ao:"{ao_uri}",orm:"{orm_uri}",emissive:"{emi_uri}",clearcoat:"{cc_uri}",opacity:"{op_uri}"
}};
const HAS_EM={has_em},HAS_CC={has_cc},HAS_OP={has_op};
const CH_NAMES=['PBR Lit','Albedo','Normal','Roughness','Metallic','Height','AO','Emissive','Clearcoat','Opacity'];
const S={{geom:0,ch:0,tile:1,env:0,sw:0,swPos:0.5,swCh:2,az:38,el:42,ex:1.15,ns:1.0,rotX:0.0,rotY:0.0}};
function updateWipeUI(){{
const wl=document.getElementById('wipe-line'),wt=document.getElementById('wipe-tag');
wl.style.display=S.sw?'block':'none';
wt.style.display=S.sw?'block':'none';
wl.style.left=(S.swPos*100).toFixed(1)+'%';
wt.textContent='Lit PBR | '+CH_NAMES[S.swCh];
}}
function setGeom(g){{S.geom=g;['g-sphere','g-plane'].forEach((id,i)=>document.getElementById(id).classList.toggle('on',i===g));draw();}}
function setEnv(e){{S.env=e;[0,1,2,3].forEach(i=>document.getElementById('e-'+i).classList.toggle('on',i===e));draw();}}
function setCh(c){{S.ch=c;for(let i=0;i<=9;i++)document.getElementById('c-'+i).classList.toggle('on',i===c);if(S.sw)setSplit(0);else draw();}}
function setTile(t){{S.tile=t;[1,2,3,4].forEach(k=>document.getElementById('t-'+k).classList.toggle('on',t===k));document.getElementById('tile-sl').value=t;document.getElementById('v-tile').textContent=t+'×';draw();}}
document.getElementById('tile-sl').addEventListener('input',e=>setTile(parseInt(e.target.value,10)));
function setSplit(on){{S.sw=on;document.getElementById('sw-0').classList.toggle('on',!on);document.getElementById('sw-1').classList.toggle('on',!!on);updateWipeUI();draw();}}
function setSplitCh(c){{S.swCh=c;if(!S.sw)setSplit(1);else{{updateWipeUI();draw();}}}}
document.getElementById('sw').addEventListener('input',e=>{{
const pct=parseFloat(e.target.value);S.swPos=pct/100.0;document.getElementById('v-sw').textContent=pct.toFixed(0)+'%';
if(!S.sw)setSplit(1);else{{updateWipeUI();draw();}}
}});
['az','el','ex','ns'].forEach(k=>{{
const el=document.getElementById(k);
el.addEventListener('input',()=>{{
S[k]=parseFloat(el.value);
document.getElementById('v-'+k).textContent=(k==='az'||k==='el')?S[k].toFixed(0)+'°':S[k].toFixed(2);
draw();
}});
}});
const cv=document.getElementById('cv');
let dragging=false,lx=0,ly=0;
cv.addEventListener('pointerdown',e=>{{dragging=true;lx=e.clientX;ly=e.clientY;cv.setPointerCapture(e.pointerId);}});
cv.addEventListener('pointerup',()=>{{dragging=false;}});
cv.addEventListener('pointermove',e=>{{
if(!dragging)return;
const dx=e.clientX-lx,dy=e.clientY-ly;lx=e.clientX;ly=e.clientY;
S.rotY+=dx*0.008;S.rotX=Math.max(-1.2,Math.min(1.2,S.rotX+dy*0.008));
draw();
}});
const gl=cv.getContext('webgl2',{{alpha:true}})||cv.getContext('webgl',{{alpha:true}});
let prog,tex={{}},ready=0;
const VS=`attribute vec2 a_p;varying vec2 v_uv;void main(){{v_uv=a_p*0.5+0.5;gl_Position=vec4(a_p,0.0,1.0);}}`;
const FS=`precision highp float;
varying vec2 v_uv;
uniform sampler2D u_alb,u_nrm,u_orm,u_hgt,u_emi,u_cc,u_op;
uniform vec2 u_res;
uniform int u_geom,u_ch,u_env,u_sw,u_sw_ch,u_has_op;
uniform float u_tile,u_sw_pos,u_az,u_el,u_ex,u_ns,u_rx,u_ry;
const float PI=3.14159265359;
vec3 srgb2lin(vec3 c){{return pow(max(c,vec3(0.0)),vec3(2.2));}}
vec3 lin2srgb(vec3 c){{return pow(clamp(c,0.0,1.0),vec3(1.0/2.2));}}
vec3 aces(vec3 x){{return clamp((x*(2.51*x+0.03))/(x*(2.43*x+0.59)+0.14),0.0,1.0);}}
vec3 envLight(vec3 d,float r){{
float st=clamp(d.y*0.5+0.5,0.0,1.0);
float sh=clamp(1.0-r,0.05,1.0);
float pw=4.0+sh*sh*48.0;
if(u_env==1){{
vec3 e=mix(vec3(0.10,0.06,0.05),vec3(0.38,0.20,0.16),st);
e+=vec3(4.1,2.35,1.15)*pow(max(dot(d,normalize(vec3(0.68,0.34,0.48))),0.0),pw*1.1)*(0.4+0.6*sh);
e+=vec3(0.55,0.75,1.35)*pow(max(dot(d,normalize(vec3(-0.65,0.72,0.3))),0.0),pw*0.45)*(0.35+0.65*sh);
return e;
}}
if(u_env==2){{
vec3 e=mix(vec3(0.12,0.14,0.16),vec3(0.42,0.48,0.56),st);
e+=vec3(1.65,1.85,2.15)*pow(max(dot(d,normalize(vec3(0.0,0.95,0.28))),0.0),pw*0.35)*(0.35+0.65*sh);
e+=vec3(0.95,1.10,1.30)*pow(max(dot(d,normalize(vec3(-0.7,0.5,0.5))),0.0),pw*0.3)*(0.3+0.7*sh);
return e;
}}
if(u_env==3){{
vec3 e=mix(vec3(0.02,0.025,0.035),vec3(0.08,0.10,0.14),st);
e+=vec3(4.5,3.8,3.1)*pow(max(dot(d,normalize(vec3(0.75,0.55,-0.35))),0.0),pw*1.3)*(0.45+0.55*sh);
e+=vec3(1.2,2.6,3.8)*pow(max(dot(d,normalize(vec3(-0.82,0.35,-0.45))),0.0),pw*1.1)*(0.4+0.6*sh);
return e;
}}
vec3 e=mix(vec3(0.06,0.065,0.075),vec3(0.28,0.31,0.36),st);
e+=vec3(3.0,2.85,2.6)*pow(max(dot(d,normalize(vec3(0.6,0.65,0.45))),0.0),pw)*(0.35+0.65*sh);
e+=vec3(1.1,1.3,1.6)*pow(max(dot(d,normalize(vec3(-0.75,0.4,0.5))),0.0),pw*0.6)*(0.3+0.7*sh);
e+=vec3(2.0,2.05,2.2)*pow(max(dot(d,normalize(vec3(0.0,0.95,0.3))),0.0),pw*0.8)*(0.25+0.75*sh);
return e;
}}
vec3 ggx(vec3 N,vec3 V,vec3 L,vec3 lc,vec3 alb,float r,float m){{
float ndl=max(dot(N,L),0.0);if(ndl<=1e-4)return vec3(0.0);
float ndv=max(dot(N,V),1e-4);vec3 H=normalize(V+L);
float ndh=max(dot(N,H),0.0);float hdv=max(dot(H,V),0.0);
float a=r*r;float a2=a*a;float d=ndh*ndh*(a2-1.0)+1.0;
float D=a2/max(PI*d*d,1e-5);
float k=(r+1.0)*(r+1.0)*0.125;
float G=(ndv/(ndv*(1.0-k)+k))*(ndl/(ndl*(1.0-k)+k));
vec3 F0=mix(vec3(0.04),alb,m);
vec3 F=F0+(1.0-F0)*pow(1.0-hdv,5.0);
vec3 spec=F*(D*G/max(4.0*ndv*ndl,1e-5));
vec3 diff=(1.0-F)*(1.0-m)*alb/PI;
return (diff+spec)*lc*ndl;
}}
vec3 sampleCh(int c,vec3 albS,vec3 nrmS,vec3 orm,float hgt,vec3 emiS,float cc,float op){{
if(c==1)return albS;if(c==2)return nrmS;if(c==3)return vec3(orm.g);
if(c==4)return vec3(orm.b);if(c==5)return vec3(hgt);if(c==6)return vec3(orm.r);
if(c==7)return emiS;if(c==8)return vec3(cc);return vec3(op);
}}
void main(){{
vec2 p=(v_uv*2.0-1.0);p.x*=u_res.x/max(u_res.y,1.0);
vec2 uv;vec3 Ngeo,T,B,V;
if(u_geom==0){{
float r2=dot(p,p);
if(r2>0.72){{if(u_has_op==1)discard;gl_FragColor=vec4(mix(vec3(0.06,0.07,0.09),vec3(0.12,0.14,0.18),v_uv.y),1.0);return;}}
vec3 sp=vec3(p/sqrt(0.72),sqrt(max(0.0,1.0-r2/0.72)));
float cy=cos(u_ry),sy=sin(u_ry),cx=cos(u_rx),sx=sin(u_rx);
vec3 s1=vec3(sp.x*cy+sp.z*sy,sp.y,-sp.x*sy+sp.z*cy);
vec3 s2=vec3(s1.x,s1.y*cx-s1.z*sx,s1.y*sx+s1.z*cx);
Ngeo=normalize(sp);V=vec3(0.0,0.0,1.0);
uv=vec2((atan(s2.z,s2.x)/(2.0*PI)+0.5)*2.0,acos(clamp(s2.y,-1.0,1.0))/PI)*u_tile;
vec3 rt=vec3(-sp.z,0.0,sp.x);T=length(rt)>1e-3?normalize(rt):vec3(1.0,0.0,0.0);B=normalize(cross(Ngeo,T));
}}else{{
uv=(p*0.5+0.5)*u_tile;Ngeo=vec3(0.0,0.0,1.0);T=vec3(1.0,0.0,0.0);B=vec3(0.0,1.0,0.0);V=vec3(0.0,0.0,1.0);
}}
vec3 albS=texture2D(u_alb,uv).rgb;
vec3 nrmS=texture2D(u_nrm,uv).rgb;
vec3 orm=texture2D(u_orm,uv).rgb;
float hgt=texture2D(u_hgt,uv).r;
vec3 emiS=texture2D(u_emi,uv).rgb;
float cc=texture2D(u_cc,uv).r;
float op=texture2D(u_op,uv).r;
int activeCh=(u_sw==1)?((v_uv.x>=u_sw_pos)?u_sw_ch:0):u_ch;
if(activeCh>0){{gl_FragColor=vec4(sampleCh(activeCh,albS,nrmS,orm,hgt,emiS,cc,op),1.0);return;}}
if(u_has_op==1&&op<0.5)discard;
vec3 alb=srgb2lin(albS);vec3 emi=srgb2lin(emiS);
float ao=max(orm.r,0.08),rgh=clamp(orm.g,0.045,1.0),met=clamp(orm.b,0.0,1.0);
vec3 tn=nrmS*2.0-1.0;tn.xy*=u_ns;
vec3 N=normalize(T*tn.x+B*tn.y+Ngeo*max(tn.z,0.1));
N=gl_FrontFacing?N:-N;
float az=radians(u_az),el=radians(u_el);
vec3 L1=normalize(vec3(cos(el)*sin(az),sin(el),cos(el)*cos(az)));
vec3 L2=normalize(vec3(-0.7,0.35,0.55));
vec3 lc1=(u_env==1)?vec3(3.6,2.2,1.15):((u_env==2)?vec3(1.6,1.8,2.05):((u_env==3)?vec3(3.8,3.2,2.6):vec3(2.9,2.75,2.55)));
vec3 lc2=(u_env==1)?vec3(0.65,0.85,1.35):((u_env==2)?vec3(1.0,1.15,1.3):((u_env==3)?vec3(0.95,2.1,3.2):vec3(0.85,0.95,1.15)));
vec3 col=ggx(N,V,L1,lc1,alb,rgh,met)+ggx(N,V,L2,lc2,alb,rgh,met);
float ndv=max(dot(N,V),1e-4);vec3 R=reflect(-V,N);
vec3 F0=mix(vec3(0.04),alb,met);
vec3 Fibl=F0+(max(vec3(1.0-rgh),F0)-F0)*pow(1.0-ndv,5.0);
col+=((1.0-Fibl)*(1.0-met)*alb*envLight(N,0.92)*ao+Fibl*envLight(R,rgh)*(ao*0.65+0.35));
if(cc>0.01){{
vec3 Ncc=normalize(mix(Ngeo,N,0.22));float ndvc=max(dot(Ncc,V),1e-4);
float fcc=0.04+0.96*pow(1.0-ndvc,5.0);
col=col*(1.0-cc*fcc*0.85)+envLight(reflect(-V,Ncc),0.06)*(fcc*cc*1.15)+ggx(Ncc,V,L1,lc1,vec3(0.04),0.06,0.0)*cc;
}}
col+=emi*2.4;
gl_FragColor=vec4(lin2srgb(aces(col*u_ex)),1.0);
}}`;
function initGL(){{
if(!gl)return;
const sh=(ty,src)=>{{const s=gl.createShader(ty);gl.shaderSource(s,src);gl.compileShader(s);return s;}};
prog=gl.createProgram();
gl.attachShader(prog,sh(gl.VERTEX_SHADER,VS));gl.attachShader(prog,sh(gl.FRAGMENT_SHADER,FS));
gl.linkProgram(prog);gl.useProgram(prog);
const b=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,b);
gl.bufferData(gl.ARRAY_BUFFER,new Float32Array([-1,-1,1,-1,-1,1,1,1]),gl.STATIC_DRAW);
const loc=gl.getAttribLocation(prog,'a_p');gl.enableVertexAttribArray(loc);gl.vertexAttribPointer(loc,2,gl.FLOAT,false,0,0);
const names=['albedo','normal','orm','height','emissive','clearcoat','opacity'];
names.forEach((n,i)=>{{
const img=new Image();
img.onload=()=>{{
const t=gl.createTexture();gl.activeTexture(gl.TEXTURE0+i);gl.bindTexture(gl.TEXTURE_2D,t);
gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_S,gl.REPEAT);
gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_T,gl.REPEAT);
gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.LINEAR);
gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.LINEAR);
gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,gl.RGBA,gl.UNSIGNED_BYTE,img);
tex[n]=i;ready++;if(ready===names.length)draw();
}};
img.src=MAPS[n];
}});
}}
function draw(){{
if(!gl||ready<7)return;
const dpr=window.devicePixelRatio||1,w=Math.floor(cv.clientWidth*dpr),h=Math.floor(cv.clientHeight*dpr);
if(cv.width!==w||cv.height!==h){{cv.width=w;cv.height=h;}}
gl.viewport(0,0,w,h);gl.clearColor(0,0,0,0);gl.clear(gl.COLOR_BUFFER_BIT);gl.useProgram(prog);
gl.uniform1i(gl.getUniformLocation(prog,'u_alb'),0);
gl.uniform1i(gl.getUniformLocation(prog,'u_nrm'),1);
gl.uniform1i(gl.getUniformLocation(prog,'u_orm'),2);
gl.uniform1i(gl.getUniformLocation(prog,'u_hgt'),3);
gl.uniform1i(gl.getUniformLocation(prog,'u_emi'),4);
gl.uniform1i(gl.getUniformLocation(prog,'u_cc'),5);
gl.uniform1i(gl.getUniformLocation(prog,'u_op'),6);
gl.uniform2f(gl.getUniformLocation(prog,'u_res'),w,h);
gl.uniform1i(gl.getUniformLocation(prog,'u_geom'),S.geom);
gl.uniform1i(gl.getUniformLocation(prog,'u_ch'),S.ch);
gl.uniform1i(gl.getUniformLocation(prog,'u_env'),S.env);
gl.uniform1i(gl.getUniformLocation(prog,'u_sw'),S.sw);
gl.uniform1i(gl.getUniformLocation(prog,'u_sw_ch'),S.swCh);
gl.uniform1i(gl.getUniformLocation(prog,'u_has_op'),{has_op_i});
gl.uniform1f(gl.getUniformLocation(prog,'u_tile'),S.tile);
gl.uniform1f(gl.getUniformLocation(prog,'u_sw_pos'),S.swPos);
gl.uniform1f(gl.getUniformLocation(prog,'u_az'),S.az);
gl.uniform1f(gl.getUniformLocation(prog,'u_el'),S.el);
gl.uniform1f(gl.getUniformLocation(prog,'u_ex'),S.ex);
gl.uniform1f(gl.getUniformLocation(prog,'u_ns'),S.ns);
gl.uniform1f(gl.getUniformLocation(prog,'u_rx'),S.rotX);
gl.uniform1f(gl.getUniformLocation(prog,'u_ry'),S.rotY);
gl.drawArrays(gl.TRIANGLE_STRIP,0,4);
}}
window.addEventListener('resize',draw);
initGL();
</script>
</body>
</html>"##,
        nf = maps.normal_format.as_str(),
        backend = html_escape(&maps.backend),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::{ColorBuf, ScalarBuf};

    #[test]
    fn test_base64_and_html_viewer_offline_zero_cdn() {
        assert_eq!(base64_encode(b"rugor"), "cnVnb3I=");
        let maps = PbrMaps {
            name: "html_test".to_string(),
            width: 32,
            height_px: 16,
            normal_format: NormalFormat::OpenGl,
            albedo: ColorBuf::new(32, 16, [0.4, 0.5, 0.6, 1.0]),
            normal: ColorBuf::new(32, 16, [0.5, 0.5, 1.0, 1.0]),
            roughness: ScalarBuf::new(32, 16, 0.4),
            metallic: ScalarBuf::new(32, 16, 0.1),
            height: ScalarBuf::new(32, 16, 0.5),
            ao: ScalarBuf::new(32, 16, 0.9),
            emissive: Some(ColorBuf::new(32, 16, [0.0, 0.5, 0.8, 1.0])),
            clearcoat: Some(ScalarBuf::new(32, 16, 0.8)),
            bent_normal: None,
            anisotropy: None,
            subsurface: None,
            opacity: None,
            backend: "cpu-simd".to_string(),
            compute_ms: 1.0,
            kernel_ms: 1.0,
        };
        let html = encode_html_viewer(&maps, 64);
        assert!(html.contains("<!DOCTYPE html>"));
        assert!(html.contains("data:image/png;base64,"));
        assert!(html.contains("HAS_EM=true,HAS_CC=true"));
        assert!(!html.contains("https://"), "HTML inspector must be zero-CDN offline");
        assert!(!html.contains("http://"), "HTML inspector must be zero-CDN offline");
    }

    #[test]
    fn test_html_viewer_split_wipe_three_envs_and_1x2x3x_tiling() {
        let maps = PbrMaps {
            name: "inspector_v1439".to_string(),
            width: 16,
            height_px: 16,
            normal_format: NormalFormat::OpenGl,
            albedo: ColorBuf::new(16, 16, [0.5, 0.4, 0.3, 1.0]),
            normal: ColorBuf::new(16, 16, [0.5, 0.5, 1.0, 1.0]),
            roughness: ScalarBuf::new(16, 16, 0.45),
            metallic: ScalarBuf::new(16, 16, 0.0),
            height: ScalarBuf::new(16, 16, 0.5),
            ao: ScalarBuf::new(16, 16, 0.9),
            emissive: None,
            clearcoat: None,
            bent_normal: None,
            anisotropy: None,
            subsurface: None,
            opacity: None,
            backend: "cpu-simd".to_string(),
            compute_ms: 1.0,
            kernel_ms: 1.0,
        };
        let html = encode_html_viewer(&maps, 32);
        // Zero external CDN URLs
        assert!(!html.contains("http://") && !html.contains("https://"));
        // Split-Wipe interactive compare controls + shader uniforms
        assert!(html.contains("Split-Wipe"));
        assert!(html.contains("id=\"sw\""));
        assert!(html.contains("id=\"sw-ch\""));
        assert!(html.contains("id=\"wipe-line\""));
        assert!(html.contains("u_sw_pos"));
        // Three lighting environment presets
        assert!(html.contains("Studio") && html.contains("Outdoor") && html.contains("Warm"));
        assert!(html.contains("setEnv(0)") && html.contains("setEnv(1)") && html.contains("setEnv(2)"));
        assert!(html.contains("u_env"));
        // 1x / 2x / 3x / 4x seamless tiling repeat buttons
        assert!(html.contains("setTile(1)") && html.contains("setTile(2)") && html.contains("setTile(3)") && html.contains("setTile(4)"));
    }

    #[test]
    fn test_html_viewer_opacity_alpha_test_discard_double_sided_and_checkerboard() {
        let maps = PbrMaps {
            name: "cutout_grille_viewer".to_string(),
            width: 16,
            height_px: 16,
            normal_format: NormalFormat::OpenGl,
            albedo: ColorBuf::new(16, 16, [0.6, 0.6, 0.65, 1.0]),
            normal: ColorBuf::new(16, 16, [0.5, 0.5, 1.0, 1.0]),
            roughness: ScalarBuf::new(16, 16, 0.3),
            metallic: ScalarBuf::new(16, 16, 0.9),
            height: ScalarBuf::new(16, 16, 0.5),
            ao: ScalarBuf::new(16, 16, 0.9),
            emissive: None,
            clearcoat: None,
            bent_normal: None,
            anisotropy: None,
            subsurface: None,
            opacity: Some(ScalarBuf::new(16, 16, 0.4)),
            backend: "cpu-simd".to_string(),
            compute_ms: 1.0,
            kernel_ms: 1.0,
        };
        let html = encode_html_viewer(&maps, 32);
        assert!(!html.contains("http://") && !html.contains("https://"));
        assert!(html.contains("HAS_OP=true"));
        assert!(html.contains("repeating-conic-gradient"));
        assert!(html.contains("if(u_has_op==1&&op<0.5)discard;"));
        assert!(html.contains("gl_FrontFacing"));
        assert!(html.contains("id=\"c-9\""));
        assert!(html.contains("value=\"9\">Right: Opacity"));
    }

    #[test]
    fn test_html_viewer_four_ibl_environments_and_4x_tiling_slider() {
        let maps = PbrMaps {
            name: "ibl_env_viewer".to_string(),
            width: 16,
            height_px: 16,
            normal_format: NormalFormat::OpenGl,
            albedo: ColorBuf::new(16, 16, [0.5, 0.5, 0.5, 1.0]),
            normal: ColorBuf::new(16, 16, [0.5, 0.5, 1.0, 1.0]),
            roughness: ScalarBuf::new(16, 16, 0.3),
            metallic: ScalarBuf::new(16, 16, 0.1),
            height: ScalarBuf::new(16, 16, 0.5),
            ao: ScalarBuf::new(16, 16, 0.9),
            emissive: None,
            clearcoat: None,
            bent_normal: None,
            anisotropy: None,
            subsurface: None,
            opacity: None,
            backend: "cpu-simd".to_string(),
            compute_ms: 1.0,
            kernel_ms: 1.0,
        };
        let html = encode_html_viewer(&maps, 32);
        for env_lbl in ["Studio", "Warm Sunset", "Cool Overcast", "Dramatic Rim"] {
            assert!(html.contains(env_lbl), "missing IBL environment '{env_lbl}'");
        }
        assert!(html.contains("setEnv(0)") && html.contains("setEnv(1)") && html.contains("setEnv(2)") && html.contains("setEnv(3)"));
        assert!(html.contains("id=\"tile-sl\"") && html.contains("max=\"4\"") && html.contains("setTile(4)"));
    }

    #[test]
    fn test_html_viewer_opaque_material_sets_has_op_false() {
        let maps = PbrMaps {
            name: "solid_mat".to_string(),
            width: 8,
            height_px: 8,
            normal_format: NormalFormat::OpenGl,
            albedo: ColorBuf::new(8, 8, [0.5, 0.5, 0.5, 1.0]),
            normal: ColorBuf::new(8, 8, [0.5, 0.5, 1.0, 1.0]),
            roughness: ScalarBuf::new(8, 8, 0.4),
            metallic: ScalarBuf::new(8, 8, 0.0),
            height: ScalarBuf::new(8, 8, 0.5),
            ao: ScalarBuf::new(8, 8, 0.9),
            emissive: None,
            clearcoat: None,
            bent_normal: None,
            anisotropy: None,
            subsurface: None,
            opacity: None,
            backend: "cpu-simd".to_string(),
            compute_ms: 1.0,
            kernel_ms: 1.0,
        };
        let html = encode_html_viewer(&maps, 16);
        assert!(html.contains("HAS_OP=false"));
        assert!(!html.contains("repeating-conic-gradient"));
    }
}
