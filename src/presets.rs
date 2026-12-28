//! Built-in AAA Substance-grade procedural PBR material presets in compact `.rgm` DSL (< 350 tokens each).

pub struct PresetInfo {
    pub id: &'static str,
    pub category: &'static str,
    pub summary: &'static str,
    pub dsl: &'static str,
}

pub const PRESETS: &[PresetInfo] = &[
    PresetInfo {
        id: "weathered_brick",
        category: "masonry",
        summary: "Chipped running-bond red brick masonry with recessed mortar, slope-blur edge erosion, cracks, and crevice moss.",
        dsl: r#"material "weathered_brick" {
res: 1024
normal_format: opengl
seed: 42
bricks = tile_gen(pattern=brick, tiles_x=6, tiles_y=12, mortar=0.055, bevel=0.075, offset=0.5, rand_height=0.28, rand_rot=0.08, damage=0.24)
brick_id = tile_gen(pattern=brick, tiles_x=6, tiles_y=12, mortar=0.055, bevel=0.075, offset=0.5, out=id)
grit = fbm(mode=simplex, scale=16, octaves=5, gain=0.55, warp=0.04)
chipped = slope_blur(src=bricks, slope=grit, intensity=0.016, samples=10, mode=min)
cracks = voronoi(scale=7, mode=f2_f1, jitter=0.88)
crack_mask = histogram_scan(src=cracks, position=0.08, contrast=0.82, invert=1)
micro = fbm(mode=ridged, scale=36, octaves=4, gain=0.5)
h_base = blend(a=chipped, b=micro, mode=overlay, opacity=0.14)
height = blend(a=h_base, b=crack_mask, mode=sub, opacity=0.16)
normal = height_to_normal(src=height, strength=4.8, kernel=scharr)
ao = height_to_ao(src=height, radius=0.032, directions=10, steps=8, strength=1.25)
curv = curvature(src=height, radius=0.009, intensity=1.6)
moss_mask = weathering(kind=moss, height=height, ao=ao, curv=curv, amount=0.58, seed=7)
brick_var = blend(a=height, b=brick_id, mode=overlay, opacity=0.38)
brick_col = color_ramp(src=brick_var, stops=[0.0:#57524b, 0.14:#6c665d, 0.21:#6e2d20, 0.52:#96402c, 0.80:#b5583a, 1.0:#c8724e])
edge_col = color_ramp(src=curv, stops=[0.0:#4a261d, 0.55:#8f4130, 1.0:#cc8469])
brick_wear = blend(a=brick_col, b=edge_col, mode=soft_light, opacity=0.32)
moss_col = color_ramp(src=grit, stops=[0.0:#2c471e, 0.55:#476c2a, 1.0:#6b8f3c])
albedo = blend(a=brick_wear, b=moss_col, mask=moss_mask, mode=mix, opacity=0.92)
rough_b = levels(src=height, in_low=0.1, in_high=0.92, out_low=0.92, out_high=0.62)
rough_m = blend(a=rough_b, b=grit, mode=overlay, opacity=0.22)
roughness = blend(a=rough_m, b=moss_mask, mode=max, opacity=0.35)
metallic = constant(0.0)
output {
albedo: albedo
normal: normal
roughness: roughness
metallic: metallic
height: height
ao: ao
}
}
"#,
    },
    PresetInfo {
        id: "rusty_steel",
        category: "metal",
        summary: "Industrial bolted brushed steel plate with pitted corrosion, crevice rust streaks, and metallic edge wear.",
        dsl: r#"material "rusty_steel" {
res: 1024
normal_format: opengl
seed: 108
plates = tile_gen(pattern=grid, tiles_x=2, tiles_y=2, mortar=0.018, bevel=0.035, rand_height=0.08)
rivets = shape(kind=circle, repeat_x=8, repeat_y=8, radius=0.085, falloff=0.03)
brush = aniso_scratch(mode=linear, scale=26, angle=0, density=0.8, length=0.75, depth=0.35)
pits = fbm(mode=ridged, scale=14, octaves=5, gain=0.58, warp=0.05)
plate_r = blend(a=plates, b=rivets, mode=max, opacity=0.85)
h_s = blend(a=plate_r, b=brush, mode=overlay, opacity=0.12)
height = blend(a=h_s, b=pits, mode=sub, opacity=0.14)
normal = height_to_normal(src=height, strength=3.6, kernel=scharr)
ao = height_to_ao(src=height, radius=0.028, directions=10, steps=8, strength=1.15)
curv = curvature(src=height, radius=0.008, intensity=1.8)
rust_raw = weathering(kind=rust, height=height, ao=ao, curv=curv, amount=0.78, seed=19)
rust_bloom = fbm(mode=simplex, scale=6, octaves=5, gain=0.55, warp=0.08, seed=23)
rust_mix = blend(a=rust_raw, b=rust_bloom, mode=max, opacity=0.68)
rust_mask = histogram_scan(src=rust_mix, position=0.52, contrast=0.72)
steel_col = color_ramp(src=brush, stops=[0.0:#aeb5bc, 0.5:#c5ccd3, 1.0:#dce2e8])
rust_col = color_ramp(src=pits, stops=[0.0:#4a2514, 0.45:#7b3818, 0.8:#a64e1f, 1.0:#c46a2c])
albedo = blend(a=steel_col, b=rust_col, mask=rust_mask, mode=mix)
rough_steel = levels(src=brush, in_low=0.1, in_high=0.9, out_low=0.22, out_high=0.42)
rough_rust = levels(src=pits, in_low=0.0, in_high=1.0, out_low=0.72, out_high=0.94)
roughness = blend(a=rough_steel, b=rough_rust, mask=rust_mask, mode=mix)
met_clean = constant(0.96)
met_rust = constant(0.0)
metallic = blend(a=met_clean, b=met_rust, mask=rust_mask, mode=mix)
output {
albedo: albedo
normal: normal
roughness: roughness
metallic: metallic
height: height
ao: ao
}
}
"#,
    },
    PresetInfo {
        id: "carbon_fiber",
        category: "composite",
        summary: "Aerospace 2x2 diagonal twill carbon-fiber weave with clear-coat resin micro-gloss and directional yarn sheen.",
        dsl: r#"material "carbon_fiber" {
res: 1024
normal_format: opengl
seed: 7
weave_h = weave(pattern=twill, threads_x=28, threads_y=28, width=0.9, arch=0.72, twist=0.24, gap=0.03)
micro = fbm(mode=simplex, scale=48, octaves=3, gain=0.45)
height = blend(a=weave_h, b=micro, mode=overlay, opacity=0.06)
normal = height_to_normal(src=height, strength=3.4, kernel=scharr)
ao = height_to_ao(src=height, radius=0.016, directions=8, steps=6, strength=1.1)
albedo = color_ramp(src=weave_h, stops=[0.0:#2b2d30, 0.35:#36393e, 0.72:#4a4f57, 1.0:#5e646e])
roughness = levels(src=weave_h, in_low=0.1, in_high=0.95, out_low=0.38, out_high=0.16)
metallic = levels(src=weave_h, in_low=0.3, in_high=0.95, out_low=0.05, out_high=0.22)
output {
albedo: albedo
normal: normal
roughness: roughness
metallic: metallic
height: height
ao: ao
}
}
"#,
    },
    PresetInfo {
        id: "mossy_cobblestone",
        category: "stone",
        summary: "Old-world irregular cobblestone paving with smooth Voronoi stones, slope-blur chiseling, wet soil crevices, and lush moss.",
        dsl: r#"material "mossy_cobblestone" {
res: 1024
normal_format: opengl
seed: 303
cells = voronoi(scale=7, mode=f2_f1, jitter=0.82)
stone_id = voronoi(scale=7, mode=cell_id, jitter=0.82)
mask_raw = histogram_scan(src=cells, position=0.14, contrast=0.72)
bev = bevel(src=mask_raw, distance=0.038, smoothness=0.008, profile=round)
rock_n = fbm(mode=simplex, scale=14, octaves=5, gain=0.56, warp=0.06)
chiseled = slope_blur(src=bev, slope=rock_n, intensity=0.022, samples=10, mode=min)
var_h = blend(a=chiseled, b=stone_id, mode=mul, opacity=0.26)
detail = fbm(mode=ridged, scale=32, octaves=4, gain=0.5)
height = blend(a=var_h, b=detail, mode=overlay, opacity=0.15)
normal = height_to_normal(src=height, strength=5.2, kernel=scharr)
ao = height_to_ao(src=height, radius=0.04, directions=12, steps=8, strength=1.35)
curv = curvature(src=height, radius=0.01, intensity=1.7)
moss = weathering(kind=moss, height=height, ao=ao, curv=curv, amount=0.68, seed=11)
puddle = weathering(kind=water, height=height, ao=ao, curv=curv, amount=0.26, seed=12)
stone_col = color_ramp(src=stone_id, stops=[0.0:#585a5d, 0.35:#6e6b65, 0.7:#7d776e, 1.0:#8f897f])
soil_col = color_ramp(src=rock_n, stops=[0.0:#3b332b, 1.0:#54483c])
paved = blend(a=soil_col, b=stone_col, mask=mask_raw, mode=mix)
moss_col = color_ramp(src=rock_n, stops=[0.0:#2c4c1c, 0.55:#477129, 1.0:#6e943a])
albedo = blend(a=paved, b=moss_col, mask=moss, mode=mix, opacity=0.92)
r_stone = levels(src=detail, in_low=0.1, in_high=0.9, out_low=0.52, out_high=0.82)
r_moss = blend(a=r_stone, b=moss, mode=max, opacity=0.4)
r_wet = constant(0.08)
roughness = blend(a=r_moss, b=r_wet, mask=puddle, mode=mix, opacity=0.85)
metallic = constant(0.0)
output {
albedo: albedo
normal: normal
roughness: roughness
metallic: metallic
height: height
ao: ao
}
}
"#,
    },
    PresetInfo {
        id: "brushed_titanium",
        category: "metal",
        summary: "Precision CNC-machined aerospace brushed titanium with fine anisotropic lathe grooves and subtle directional micro-scratches.",
        dsl: r#"material "brushed_titanium" {
res: 1024
normal_format: opengl
seed: 512
lathe = aniso_scratch(mode=concentric, scale=28, density=0.55, length=0.8, depth=0.42)
cross = aniso_scratch(mode=linear, scale=40, angle=45, density=0.35, length=0.65, depth=0.2)
height = blend(a=lathe, b=cross, mode=overlay, opacity=0.25)
normal = height_to_normal(src=height, strength=1.8, kernel=scharr)
ao = height_to_ao(src=height, radius=0.015, directions=8, steps=6, strength=0.65)
albedo = color_ramp(src=height, stops=[0.0:#b2b6bc, 0.5:#c9cdd2, 1.0:#dde0e5])
roughness = levels(src=height, in_low=0.15, in_high=0.88, out_low=0.16, out_high=0.36)
metallic = constant(0.98)
output {
albedo: albedo
normal: normal
roughness: roughness
metallic: metallic
height: height
ao: ao
}
}
"#,
    },
    PresetInfo {
        id: "herringbone_parquet",
        category: "wood",
        summary: "Interlocking herringbone oak wood parquet flooring with warped wood grain fibers, plank height variation, and satin varnish.",
        dsl: r#"material "herringbone_parquet" {
res: 1024
normal_format: opengl
seed: 88
planks = tile_gen(pattern=herringbone, tiles_x=8, tiles_y=8, mortar=0.03, bevel=0.05, rand_height=0.22, damage=0.06)
plank_id = tile_gen(pattern=herringbone, tiles_x=8, tiles_y=8, mortar=0.03, bevel=0.05, out=id)
grain_raw = aniso_scratch(mode=linear, scale=22, angle=0, density=0.7, length=0.85, depth=0.5)
warp_n = fbm(mode=simplex, scale=6, octaves=4, gain=0.5)
grain = dir_warp(src=grain_raw, warp_map=warp_n, intensity=0.045, angle=90)
height = blend(a=planks, b=grain, mode=overlay, opacity=0.18)
normal = height_to_normal(src=height, strength=2.6, kernel=scharr)
ao = height_to_ao(src=height, radius=0.022, directions=8, steps=6, strength=1.05)
tone_mix = blend(a=plank_id, b=grain, mode=overlay, opacity=0.45)
albedo = color_ramp(src=tone_mix, stops=[0.0:#5c3c24, 0.35:#7c5332, 0.7:#996a41, 1.0:#b28252])
roughness = levels(src=grain, in_low=0.1, in_high=0.9, out_low=0.28, out_high=0.52)
metallic = constant(0.0)
output {
albedo: albedo
normal: normal
roughness: roughness
metallic: metallic
height: height
ao: ao
}
}
"#,
    },
    PresetInfo {
        id: "cracked_concrete",
        category: "concrete",
        summary: "Weathered architectural poured concrete with aggregate pitting, Voronoi stress fractures, slope-blur spalling, and damp grime.",
        dsl: r#"material "cracked_concrete" {
res: 1024
normal_format: opengl
seed: 204
base_n = fbm(mode=simplex, scale=7, octaves=6, gain=0.56, warp=0.07)
cracks_raw = voronoi(scale=5, mode=f2_f1, jitter=0.92)
cracks_w = dir_warp(src=cracks_raw, warp_map=base_n, intensity=0.035, angle=35)
cracks = histogram_scan(src=cracks_w, position=0.06, contrast=0.88, invert=1)
spall = slope_blur(src=cracks, slope=base_n, intensity=0.014, samples=8, mode=max)
pits = fbm(mode=ridged, scale=28, octaves=4, gain=0.52)
h1 = blend(a=base_n, b=pits, mode=overlay, opacity=0.24)
height = blend(a=h1, b=spall, mode=sub, opacity=0.42)
normal = height_to_normal(src=height, strength=4.2, kernel=scharr)
ao = height_to_ao(src=height, radius=0.035, directions=10, steps=8, strength=1.2)
curv = curvature(src=height, radius=0.008, intensity=1.8)
grime = weathering(kind=dust, height=height, ao=ao, curv=curv, amount=0.42, seed=9)
conc_col = color_ramp(src=height, stops=[0.0:#4c4c4a, 0.35:#72716d, 0.72:#8c8a84, 1.0:#a6a39c])
grime_col = color_ramp(src=base_n, stops=[0.0:#3d3b36, 1.0:#5a564e])
albedo = blend(a=conc_col, b=grime_col, mask=grime, mode=mix, opacity=0.6)
roughness = levels(src=height, in_low=0.1, in_high=0.9, out_low=0.92, out_high=0.66)
metallic = constant(0.0)
output {
albedo: albedo
normal: normal
roughness: roughness
metallic: metallic
height: height
ao: ao
}
}
"#,
    },
    PresetInfo {
        id: "hex_gold_tiles",
        category: "decorative",
        summary: "Luxury beveled hexagonal brushed-gold & slate mosaic tiles with dark grout and metallic specular contrast.",
        dsl: r#"material "hex_gold_tiles" {
res: 1024
normal_format: opengl
seed: 777
hex_h = tile_gen(pattern=hex, tiles_x=6, tiles_y=10, mortar=0.042, bevel=0.075, rand_height=0.18, damage=0.05)
hex_id = tile_gen(pattern=hex, tiles_x=6, tiles_y=10, mortar=0.042, bevel=0.075, out=id)
hex_mask = tile_gen(pattern=hex, tiles_x=6, tiles_y=10, mortar=0.042, bevel=0.075, out=mask)
gold_sel = histogram_scan(src=hex_id, position=0.62, contrast=0.95)
gold_mask = blend(a=gold_sel, b=hex_mask, mode=mul)
brush = aniso_scratch(mode=linear, scale=32, angle=45, density=0.5, length=0.75, depth=0.25)
height = blend(a=hex_h, b=brush, mode=overlay, opacity=0.08)
normal = height_to_normal(src=height, strength=4.0, kernel=scharr)
ao = height_to_ao(src=height, radius=0.025, directions=10, steps=8, strength=1.2)
slate_col = color_ramp(src=hex_h, stops=[0.0:#33363b, 0.3:#3f434a, 1.0:#535861])
gold_col = color_ramp(src=brush, stops=[0.0:#d4a74a, 0.5:#e8be63, 1.0:#f5d27e])
albedo = blend(a=slate_col, b=gold_col, mask=gold_mask, mode=mix)
r_slate = levels(src=brush, in_low=0.1, in_high=0.9, out_low=0.45, out_high=0.72)
r_gold = levels(src=brush, in_low=0.1, in_high=0.9, out_low=0.14, out_high=0.28)
roughness = blend(a=r_slate, b=r_gold, mask=gold_mask, mode=mix)
metallic = levels(src=gold_mask, in_low=0.0, in_high=1.0, out_low=0.0, out_high=0.97)
output {
albedo: albedo
normal: normal
roughness: roughness
metallic: metallic
height: height
ao: ao
}
}
"#,
    },
    PresetInfo {
        id: "lacquered_carbon_emissive",
        category: "composite",
        summary: "Automotive clearcoat-lacquered 2x2 twill carbon fiber with recessed glowing cyan micro-circuit veins (showcases clearcoat + emissive + weave).",
        dsl: r#"material "lacquered_carbon_emissive" {
res: 1024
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
carbon_col = color_ramp(src=weave_h, stops=[0.0:#2c2f35, 0.4:#3b3f47, 0.78:#4e545f, 1.0:#626a77])
channel_col = color(#283742)
albedo = blend(a=carbon_col, b=channel_col, mask=grooves, mode=mix)
rough_c = levels(src=weave_h, in_low=0.1, in_high=0.95, out_low=0.34, out_high=0.18)
rough_g = constant(0.22)
roughness = blend(a=rough_c, b=rough_g, mask=grooves, mode=mix)
metallic = levels(src=weave_h, in_low=0.3, in_high=0.95, out_low=0.08, out_high=0.24)
emissive = color_ramp(src=em_core, stops=[0.0:#000000, 0.25:#043852, 0.65:#00b8e6, 1.0:#8cf6ff])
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
"#,
    },
    PresetInfo {
        id: "chipped_painted_metal",
        category: "metal",
        summary: "Weathered enamel-painted industrial steel panels with edge_detect chipped rims, splatter paint flaking, grime specks, and exposed brushed steel.",
        dsl: r#"material "chipped_painted_metal" {
res: 1024
normal_format: opengl
seed: 418
panels = tile_gen(pattern=grid, tiles_x=2, tiles_y=2, mortar=0.016, bevel=0.032, rand_height=0.05)
rivets = shape(kind=circle, repeat_x=8, repeat_y=8, radius=0.068, falloff=0.025)
base_h = blend(a=panels, b=rivets, mode=max, opacity=0.88)
edges = edge_detect(src=base_h, width=0.01, strength=3.8, roundness=0.42, mode=morph)
grit = fbm(mode=simplex, scale=14, octaves=5, gain=0.58, warp=0.08, seed=11)
edge_w = dir_warp(src=edges, warp_map=grit, intensity=0.022, angle=30)
chips_a = splatter(pattern=chip, count=14, layers=3, scale=0.38, scale_var=0.55, rot_var=1.0, lum_var=0.3, density=0.62, softness=0.08, blend_mode=max, seed=5)
chips_w = dir_warp(src=chips_a, warp_map=grit, intensity=0.018, angle=120)
edge_chips = blend(a=edge_w, b=grit, mode=mul, opacity=1.0)
chip_raw = blend(a=edge_chips, b=chips_w, mode=max, opacity=0.45)
exposed_metal = histogram_scan(src=chip_raw, position=0.38, contrast=0.96)
specks = splatter(pattern=flake, count=22, layers=2, scale=0.26, scale_var=0.55, rot_var=1.0, lum_var=0.45, density=0.45, softness=0.18, blend_mode=max, seed=77)
brush = aniso_scratch(mode=linear, scale=32, angle=0, density=0.65, length=0.75, depth=0.32)
paint_step = invert(src=exposed_metal)
h_paint = blend(a=base_h, b=paint_step, mode=add, opacity=0.12)
h_tex = blend(a=h_paint, b=grit, mode=overlay, opacity=0.14)
height = blend(a=h_tex, b=brush, mode=overlay, opacity=0.08)
normal = height_to_normal(src=height, strength=4.2, kernel=scharr)
ao = height_to_ao(src=height, radius=0.024, directions=10, steps=8, strength=1.2)
paint_var = blend(a=grit, b=specks, mode=max, opacity=0.35)
paint_base = color_ramp(src=paint_var, stops=[0.0:#2f473f, 0.45:#3f5c52, 0.8:#4e695c, 1.0:#5c5240])
steel_col = color_ramp(src=brush, stops=[0.0:#bbc2c9, 0.5:#cfd5dc, 1.0:#e4e9ef])
albedo = blend(a=paint_base, b=steel_col, mask=exposed_metal, mode=mix)
r_paint = levels(src=paint_var, in_low=0.0, in_high=1.0, out_low=0.42, out_high=0.78)
r_metal = levels(src=brush, in_low=0.1, in_high=0.9, out_low=0.18, out_high=0.36)
roughness = blend(a=r_paint, b=r_metal, mask=exposed_metal, mode=mix)
metallic = levels(src=exposed_metal, in_low=0.0, in_high=1.0, out_low=0.0, out_high=0.96)
output {
albedo: albedo
normal: normal
roughness: roughness
metallic: metallic
height: height
ao: ao
}
}
"#,
    },
    PresetInfo {
        id: "slate_flagstone_courtyard",
        category: "stone",
        summary: "Fractured courtyard slate flagstones using periodic torus flood_fill_random, flood_fill_gradient random stone tilts, flood_fill_bbox doming, edge_detect wear, and mossy gravel joints.",
        dsl: r#"material "slate_flagstone_courtyard" {
res: 1024
normal_format: opengl
seed: 612
cells = voronoi(scale=5, mode=f2_f1, jitter=0.84)
stone_mask = histogram_scan(src=cells, position=0.11, contrast=0.92)
ff_id = flood_fill_random(src=stone_mask, threshold=0.5, min=0.22, max=0.98, seed=11)
ff_tilt = flood_fill_gradient(src=stone_mask, threshold=0.5, angle=0, angle_var=1.0, min=0.2, max=0.95, seed=29)
ff_dome = flood_fill_bbox(src=stone_mask, threshold=0.5, mode=radial)
bev = bevel(src=stone_mask, distance=0.032, smoothness=0.006, profile=round)
rock_n = fbm(mode=simplex, scale=14, octaves=5, gain=0.56, warp=0.06, seed=7)
strata = fbm(mode=ridged, scale=28, octaves=4, gain=0.52, seed=19)
chipped = slope_blur(src=bev, slope=rock_n, intensity=0.018, samples=8, mode=min)
tilted = blend(a=chipped, b=ff_tilt, mask=stone_mask, mode=mul, opacity=0.42)
height_id = blend(a=tilted, b=ff_id, mask=stone_mask, mode=mul, opacity=0.28)
domed = blend(a=height_id, b=ff_dome, mask=stone_mask, mode=overlay, opacity=0.22)
gravel = levels(src=strata, in_low=0.0, in_high=1.0, out_low=0.04, out_high=0.24)
base_h = blend(a=gravel, b=domed, mask=stone_mask, mode=max)
height = blend(a=base_h, b=strata, mode=overlay, opacity=0.14)
normal = height_to_normal(src=height, strength=4.8, kernel=scharr)
ao = height_to_ao(src=height, radius=0.036, directions=10, steps=8, strength=1.3)
curv = curvature(src=height, radius=0.009, intensity=1.7)
rim_wear = edge_detect(src=stone_mask, width=0.01, strength=3.0, roundness=0.55, mode=sobel)
moss = weathering(kind=moss, height=height, ao=ao, curv=curv, amount=0.55, seed=41)
tone = blend(a=ff_id, b=rock_n, mode=overlay, opacity=0.35)
slate_col = color_ramp(src=tone, stops=[0.0:#3d444d, 0.35:#525a64, 0.72:#687078, 1.0:#7e8285])
wear_col = color(#93999f)
slate_worn = blend(a=slate_col, b=wear_col, mask=rim_wear, mode=mix, opacity=0.38)
joint_col = color_ramp(src=rock_n, stops=[0.0:#3b352e, 1.0:#595046])
paved = blend(a=joint_col, b=slate_worn, mask=stone_mask, mode=mix)
moss_col = color_ramp(src=rock_n, stops=[0.0:#2b4a1e, 0.55:#466d2b, 1.0:#688c3a])
albedo = blend(a=paved, b=moss_col, mask=moss, mode=mix, opacity=0.9)
r_stone = levels(src=strata, in_low=0.1, in_high=0.9, out_low=0.44, out_high=0.76)
roughness = blend(a=r_stone, b=moss, mode=max, opacity=0.45)
metallic = constant(0.0)
output {
albedo: albedo
normal: normal
roughness: roughness
metallic: metallic
height: height
ao: ao
}
}
"#,
    },
    PresetInfo {
        id: "damascus_forged_steel",
        category: "metal",
        summary: "Acid-etched forged Damascus steel combining Gray-Scott reaction_diffusion folded billets, dir_blur hammer flow, RNM normal_blend micro-polish, hsl_adjust bluing, anisotropy, and oiled clearcoat.",
        dsl: r#"material "damascus_forged_steel" {
res: 1024
normal_format: opengl
seed: 707
rd_raw = reaction_diffusion(feed=0.037, kill=0.060, iters=180, scale=4)
forge_warp = fbm(mode=simplex, scale=3, octaves=4, gain=0.52, seed=19)
folded = dir_warp(src=rd_raw, warp_map=forge_warp, intensity=0.075, angle=18)
billet = dir_blur(src=folded, angle=14, length=0.024, samples=12, kernel=gaussian)
grain = aniso_scratch(mode=linear, scale=64, angle=0, density=0.82, length=0.88, depth=0.22)
height = blend(a=billet, b=grain, mode=overlay, opacity=0.18)
n_etch = height_to_normal(src=billet, strength=3.4, kernel=scharr)
n_polish = height_to_normal(src=grain, strength=1.6, kernel=scharr)
normal = normal_blend(base=n_etch, detail=n_polish, strength=0.65, mode=rnm)
ao = height_to_ao(src=height, radius=0.025, directions=10, steps=6, strength=1.05)
steel_raw = color_ramp(src=billet, stops=[0.0:#aeb5be, 0.45:#c8cfd8, 0.78:#dce2e9, 1.0:#eceff3])
albedo = hsl_adjust(src=steel_raw, hue=-8, sat=1.18, light=0.01, contrast=1.06, exposure=0.0)
r_etch = levels(src=billet, in_low=0.0, in_high=1.0, out_low=0.44, out_high=0.14)
roughness = blend(a=r_etch, b=grain, mode=overlay, opacity=0.14)
metallic = constant(0.96)
anisotropy = levels(src=billet, in_low=0.0, in_high=1.0, out_low=0.28, out_high=0.88)
clearcoat = levels(src=billet, in_low=0.0, in_high=1.0, out_low=0.18, out_high=0.52)
output {
albedo: albedo
normal: normal
roughness: roughness
metallic: metallic
height: height
ao: ao
clearcoat: clearcoat
anisotropy: anisotropy
}
}
"#,
    },
    PresetInfo {
        id: "kintsugi_cracked_porcelain",
        category: "ceramic",
        summary: "Hand-glazed celadon kintsugi porcelain combining Voronoi fracture cracks, 4-scale curvature_ms chip edges, Kuwahara brush glaze patina, translucent subsurface thickness, kiln clearcoat, and 24K gold lacquer veins.",
        dsl: r#"material "kintsugi_cracked_porcelain" {
res: 1024
normal_format: opengl
seed: 909
clay_var = fbm(mode=simplex, scale=4, octaves=4, gain=0.52, seed=11)
patina = fbm(mode=perlin, scale=8, octaves=3, gain=0.55, seed=29)
gold_veins = cracks(scale=5, width=0.055, warp=0.18, octaves=2, taper=0.45, seed=41)
fine_craze = cracks(scale=12, width=0.024, warp=0.12, octaves=1, taper=0.65, seed=73)
gold_mask = histogram_scan(src=gold_veins, position=0.48, contrast=0.72)
base_h = blend(a=clay_var, b=fine_craze, mode=sub, opacity=0.14)
recess = blend(a=base_h, b=gold_veins, mode=sub, opacity=0.32)
height = blend(a=recess, b=gold_mask, mode=add, opacity=0.18)
chip_edge = curvature_ms(src=height, radius=0.012, strength=1.6, mode=convex)
glaze_raw = color_ramp(src=patina, stops=[0.0:#9eb3b8, 0.5:#c2d2d5, 1.0:#dbe4e5])
glaze_art = kuwahara(src=glaze_raw, radius=3)
chip_tint = color(#e2e8e6)
porcelain = blend(a=glaze_art, b=chip_tint, mask=chip_edge, mode=mix, opacity=0.35)
gold_col = color_ramp(src=clay_var, stops=[0.0:#d9ae4e, 0.5:#ecc462, 1.0:#f5d57e])
albedo = blend(a=porcelain, b=gold_col, mask=gold_mask, mode=mix, opacity=1.0)
normal = height_to_normal(src=height, strength=3.4, kernel=scharr)
ao = height_to_ao(src=height, radius=0.025, directions=10, steps=6, strength=1.1)
r_glaze = levels(src=patina, in_low=0.0, in_high=1.0, out_low=0.28, out_high=0.12)
r_gold = levels(src=clay_var, in_low=0.0, in_high=1.0, out_low=0.30, out_high=0.16)
roughness = blend(a=r_glaze, b=r_gold, mask=gold_mask, mode=mix, opacity=1.0)
metallic = levels(src=gold_mask, in_low=0.0, in_high=1.0, out_low=0.0, out_high=0.96)
clearcoat = levels(src=gold_mask, in_low=0.0, in_high=1.0, out_low=0.92, out_high=0.35)
sss_raw = height_to_thickness(src=height, radius=0.04, directions=8, steps=6, strength=1.15)
subsurface = blend(a=sss_raw, b=gold_mask, mode=sub, opacity=0.9)
output {
albedo: albedo
normal: normal
roughness: roughness
metallic: metallic
height: height
ao: ao
clearcoat: clearcoat
subsurface: subsurface
}
}
"#,
    },
    PresetInfo {
        id: "walnut_parquet_wood",
        category: "wood",
        summary: "Dark American walnut herringbone parquet combining periodic wood_grain annual rings & knots, per-plank grain slicing, 4-scale curvature_ms edge wear, and satin-gloss polyurethane clearcoat.",
        dsl: r#"material "walnut_parquet_wood" {
res: 1024
normal_format: opengl
seed: 1411
planks = tile_gen(pattern=herringbone, tiles_x=6, tiles_y=12, mortar=0.025, bevel=0.048, rand_height=0.14, out=height)
plank_id = tile_gen(pattern=herringbone, tiles_x=6, tiles_y=12, mortar=0.025, bevel=0.048, rand_height=0.14, out=id)
plank_mask = tile_gen(pattern=herringbone, tiles_x=6, tiles_y=12, mortar=0.025, bevel=0.048, rand_height=0.14, out=mask)
grain_raw = wood_grain(rings=14, distortion=0.36, knots=3, fiber_scale=32, seed=17)
grain_sliced = dir_warp(src=grain_raw, warp_map=plank_id, intensity=0.22, angle=0)
grain_masked = blend(a=planks, b=grain_sliced, mode=overlay, opacity=0.32)
height = blend(a=planks, b=grain_masked, mask=plank_mask, mode=mix, opacity=0.85)
edge_wear = curvature_ms(src=height, radius=0.012, strength=1.5, mode=convex)
walnut_col = color_ramp(src=grain_sliced, stops=[0.0:#4a3121, 0.35:#66442d, 0.72:#845b3e, 1.0:#a27453])
plank_tint = color_ramp(src=plank_id, stops=[0.0:#72523c, 1.0:#9e7758])
wood_var = blend(a=walnut_col, b=plank_tint, mode=overlay, opacity=0.22)
worn_edge = color(#b68d6b)
wood_worn = blend(a=wood_var, b=worn_edge, mask=edge_wear, mode=mix, opacity=0.28)
seam_col = color(#423024)
albedo = blend(a=seam_col, b=wood_worn, mask=plank_mask, mode=mix, opacity=1.0)
normal = height_to_normal(src=height, strength=3.4, kernel=scharr)
ao = height_to_ao(src=height, radius=0.025, directions=10, steps=6, strength=1.15)
r_wood = levels(src=grain_sliced, in_low=0.0, in_high=1.0, out_low=0.46, out_high=0.24)
r_seam = constant(0.84)
roughness = blend(a=r_seam, b=r_wood, mask=plank_mask, mode=mix, opacity=1.0)
metallic = constant(0.0)
cc_wood = levels(src=grain_sliced, in_low=0.0, in_high=1.0, out_low=0.66, out_high=0.88)
cc_seam = constant(0.14)
clearcoat = blend(a=cc_seam, b=cc_wood, mask=plank_mask, mode=mix, opacity=1.0)
output {
albedo: albedo
normal: normal
roughness: roughness
metallic: metallic
height: height
ao: ao
clearcoat: clearcoat
}
}
"#,
    },
    PresetInfo {
        id: "denim_twill_fabric",
        category: "fabric",
        summary: "Authentic 3/1 diagonal twill indigo denim using fabric_weave multi-output height, indigo warp_mask, unbleached cotton weft_mask, interlaced crevice AO, and subtle stone-wash fade.",
        dsl: r#"material "denim_twill_fabric" {
res: 1024
normal_format: opengl
seed: 1511
twill_h = fabric_weave(pattern=twill_3_1, warp_count=28, weft_count=28, thread_width=0.86, crimp=0.72, twist=0.24, gap=0.04, out=height)
warp_m = fabric_weave(pattern=twill_3_1, warp_count=28, weft_count=28, thread_width=0.86, crimp=0.72, twist=0.24, gap=0.04, out=warp_mask)
weft_m = fabric_weave(pattern=twill_3_1, warp_count=28, weft_count=28, thread_width=0.86, crimp=0.72, twist=0.24, gap=0.04, out=weft_mask)
crev_m = fabric_weave(pattern=twill_3_1, warp_count=28, weft_count=28, thread_width=0.86, crimp=0.72, twist=0.24, gap=0.04, out=crevice)
wash = fbm(mode=simplex, scale=4, octaves=4, gain=0.52, seed=31)
fuzz = fbm(mode=perlin, scale=36, octaves=2, gain=0.5, seed=71)
height = blend(a=twill_h, b=fuzz, mode=overlay, opacity=0.14)
indigo_col = color_ramp(src=wash, stops=[0.0:#3d5377, 0.5:#4c658e, 1.0:#657fa8])
ecru_col = color_ramp(src=fuzz, stops=[0.0:#beb6a2, 1.0:#d8d1be])
base_col = color(#445269)
with_weft = blend(a=base_col, b=ecru_col, mask=weft_m, mode=mix, opacity=0.92)
with_warp = blend(a=with_weft, b=indigo_col, mask=warp_m, mode=mix, opacity=0.95)
shade_col = color(#384458)
albedo = blend(a=with_warp, b=shade_col, mask=crev_m, mode=mix, opacity=0.22)
normal = height_to_normal(src=height, strength=3.4, kernel=scharr)
ao = levels(src=crev_m, in_low=0.0, in_high=1.0, out_low=1.0, out_high=0.38)
r_weave = levels(src=height, in_low=0.0, in_high=1.0, out_low=0.94, out_high=0.78)
roughness = blend(a=r_weave, b=wash, mode=mix, opacity=0.12)
metallic = constant(0.0)
output {
albedo: albedo
normal: normal
roughness: roughness
metallic: metallic
height: height
ao: ao
}
}
"#,
    },
    PresetInfo {
        id: "perforated_brushed_aluminum",
        category: "metal",
        summary: "Industrial CNC-punched acoustic brushed aluminum sheet combining halftone circular perforations, exact EDT/JFA distance countersink chamfers, SIGGRAPH gabor_noise anisotropic brushing, and micro-scratches.",
        dsl: r#"material "perforated_brushed_aluminum" {
res: 1024
normal_format: opengl
seed: 1614
holes = halftone(cells=14, shape=circle, angle=0, softness=0.04, density=0.42)
hole_rim = distance(src=holes, threshold=0.5, max_dist=0.075, mode=outside)
metal_mask = invert(src=holes)
brush = gabor_noise(freq=24, angle=0, anisotropy=0.9, density=4, seed=19)
wear = scratches(count=36, length=0.22, width=0.004, angle=14, jitter=0.35, curvature=0.22, seed=43)
surf_h = blend(a=brush, b=wear, mode=sub, opacity=0.14)
height = blend(a=hole_rim, b=surf_h, mode=mul, opacity=0.82)
alu_col = color_ramp(src=brush, stops=[0.0:#c6ccd4, 0.5:#dce1e8, 1.0:#eef2f6])
hole_col = color(#3e434a)
albedo = blend(a=hole_col, b=alu_col, mask=metal_mask, mode=mix, opacity=1.0)
normal = height_to_normal(src=height, strength=3.6, kernel=scharr)
ao = height_to_ao(src=height, radius=0.025, directions=10, steps=6, strength=1.15)
r_alu = levels(src=wear, in_low=0.0, in_high=1.0, out_low=0.24, out_high=0.46)
r_hole = constant(0.88)
roughness = blend(a=r_hole, b=r_alu, mask=metal_mask, mode=mix, opacity=1.0)
metallic = levels(src=metal_mask, in_low=0.0, in_high=1.0, out_low=0.0, out_high=0.95)
anisotropy = levels(src=metal_mask, in_low=0.0, in_high=1.0, out_low=0.0, out_high=0.84)
output {
albedo: albedo
normal: normal
roughness: roughness
metallic: metallic
height: height
ao: ao
anisotropy: anisotropy
}
}
"#,
    },
    PresetInfo {
        id: "mossy_cobblestone_paving",
        category: "stone",
        summary: "Old-town cobblestone paving uniting Voronoi cells, exact periodic distance doming, physical height_blend crevice moss growth, and 4-scale curvature_ms worn stone crowns.",
        dsl: r#"material "mossy_cobblestone_paving" {
res: 1024
normal_format: opengl
seed: 1714
cells = voronoi(scale=6, jitter=0.82, mode=f2_f1, seed=17)
stone_mask = histogram_scan(src=cells, position=0.16, contrast=0.72)
stone_dome = distance(src=stone_mask, threshold=0.5, max_dist=0.16, mode=inside)
stone_grain = fbm(mode=simplex, scale=14, octaves=4, gain=0.55, seed=23)
stone_h = blend(a=stone_dome, b=stone_grain, mode=overlay, opacity=0.22)
moss_h = fbm(mode=simplex, scale=10, octaves=4, gain=0.58, seed=41)
moss_mask = fbm(mode=perlin, scale=3, octaves=3, gain=0.5, seed=59)
height = height_blend(a=stone_h, b=moss_h, ha=stone_h, hb=moss_h, mask=moss_mask, contrast=0.84)
crown_wear = curvature_ms(src=stone_h, radius=0.015, strength=1.6, mode=convex)
stone_base = color_ramp(src=stone_h, stops=[0.0:#4d4a46, 0.5:#76716a, 1.0:#9e988f])
crown_tint = color(#b5afa5)
stone_col = blend(a=stone_base, b=crown_tint, mask=crown_wear, mode=mix, opacity=0.35)
moss_col = color_ramp(src=moss_h, stops=[0.0:#3b522e, 0.5:#54733c, 1.0:#74944e])
albedo = height_blend(a=stone_col, b=moss_col, ha=stone_h, hb=moss_h, mask=moss_mask, contrast=0.84)
normal = height_to_normal(src=height, strength=4.2, kernel=scharr)
ao = height_to_ao(src=height, radius=0.03, directions=10, steps=6, strength=1.2)
r_stone = levels(src=crown_wear, in_low=0.0, in_high=1.0, out_low=0.76, out_high=0.38)
r_moss = constant(0.88)
roughness = height_blend(a=r_stone, b=r_moss, ha=stone_h, hb=moss_h, mask=moss_mask, contrast=0.84)
metallic = constant(0.0)
output {
albedo: albedo
normal: normal
roughness: roughness
metallic: metallic
height: height
ao: ao
}
}
"#,
    },
    PresetInfo {
        id: "calacatta_gold_marble",
        category: "stone",
        summary: "Luxury Italian Calacatta Gold architectural marble uniting domain-warped charcoal & warm-gold marble_veins, 3-way color_balance grading, honed micro-scratches, translucent calcite subsurface thickness, and polished clearcoat.",
        dsl: r#"material "calacatta_gold_marble" {
res: 1024
normal_format: opengl
seed: 1816
main_veins = marble_veins(veins=3, turbulence=0.72, sharpness=3.6, angle=32, octaves=5, seed=18)
gold_veins = marble_veins(veins=5, turbulence=0.85, sharpness=7.5, angle=48, octaves=4, seed=71)
calcite_n = fbm(mode=simplex, scale=10, octaves=4, gain=0.52, seed=9)
polish_wear = scratches(count=42, length=0.18, width=0.003, angle=20, jitter=0.85, curvature=0.25, seed=31)
stone_base = blend(a=calcite_n, b=main_veins, mode=sub, opacity=0.32)
stone_v = blend(a=stone_base, b=gold_veins, mode=sub, opacity=0.18)
height = blend(a=stone_v, b=polish_wear, mode=sub, opacity=0.06)
base_col = color_ramp(src=calcite_n, stops=[0.0:#c6c3bc, 0.55:#d8d5ce, 1.0:#e3e0d8])
grey_col = color_ramp(src=main_veins, stops=[0.0:#7e8186, 0.6:#60646b, 1.0:#484c54])
gold_col = color_ramp(src=gold_veins, stops=[0.0:#9e7d45, 0.6:#bc9550, 1.0:#cfa65c])
m1 = blend(a=base_col, b=grey_col, mask=main_veins, mode=mix, opacity=0.82)
m2 = blend(a=m1, b=gold_col, mask=gold_veins, mode=mix, opacity=0.78)
albedo = color_balance(src=m2, shadow_r=-0.02, shadow_g=-0.01, shadow_b=0.03, mid_r=0.02, mid_g=0.01, mid_b=-0.01, high_r=0.015, high_g=0.01, high_b=-0.005)
normal = height_to_normal(src=height, strength=1.5, kernel=scharr)
ao = height_to_ao(src=height, radius=0.024, directions=10, steps=6, strength=0.75)
subsurface = height_to_thickness(src=height, radius=0.045, directions=10, steps=6, strength=1.1, invert=1)
r_base = levels(src=main_veins, in_low=0.0, in_high=1.0, out_low=0.14, out_high=0.34)
roughness = blend(a=r_base, b=polish_wear, mode=add, opacity=0.16)
metallic = constant(0.0)
clearcoat = levels(src=polish_wear, in_low=0.0, in_high=1.0, out_low=0.86, out_high=0.45)
output {
albedo: albedo
normal: normal
roughness: roughness
metallic: metallic
height: height
ao: ao
clearcoat: clearcoat
subsurface: subsurface
}
}
"#,
    },
    PresetInfo {
        id: "venetian_terrazzo_stone",
        category: "stone",
        summary: "Architectural Venetian terrazzo flooring embedding multi-scale pebble shape_splatter marble chips (terracotta, charcoal slate, ochre) in creamy cement with honed scratches, 3-way color_balance, and polished clearcoat.",
        dsl: r#"material "venetian_terrazzo_stone" {
res: 1024
normal_format: opengl
seed: 1917
chips_a = shape_splatter(count=72, radius=0.048, scale_var=0.45, shape=pebble, blend=max, softness=0.14, seed=19)
chips_b = shape_splatter(count=64, radius=0.042, scale_var=0.45, shape=pebble, blend=max, softness=0.14, seed=47)
chips_c = shape_splatter(count=84, radius=0.032, scale_var=0.4, shape=pebble, blend=max, softness=0.14, seed=83)
cement_n = fbm(mode=simplex, scale=18, octaves=4, gain=0.55, seed=11)
polish_wear = scratches(count=48, length=0.18, width=0.003, angle=25, jitter=0.85, curvature=0.2, seed=29)
chips_ab = blend(a=chips_a, b=chips_b, mode=max, opacity=1.0)
chips_all = blend(a=chips_ab, b=chips_c, mode=max, opacity=1.0)
h_base = blend(a=cement_n, b=chips_all, mode=overlay, opacity=0.35)
height = blend(a=h_base, b=polish_wear, mode=sub, opacity=0.06)
cement_col = color_ramp(src=cement_n, stops=[0.0:#c6bfb2, 0.5:#d7d1c5, 1.0:#e3ddd1])
terra_col = color(#9e523c)
slate_col = color(#434850)
ochre_col = color(#b99156)
c1 = blend(a=cement_col, b=terra_col, mask=chips_a, mode=mix, opacity=0.92)
c2 = blend(a=c1, b=slate_col, mask=chips_b, mode=mix, opacity=0.92)
c3 = blend(a=c2, b=ochre_col, mask=chips_c, mode=mix, opacity=0.9)
albedo = color_balance(src=c3, shadow_r=-0.015, shadow_g=-0.01, shadow_b=0.02, mid_r=0.015, mid_g=0.01, mid_b=-0.01, high_r=0.01, high_g=0.008, high_b=-0.005)
normal = height_to_normal(src=height, strength=1.8, kernel=scharr)
ao = height_to_ao(src=height, radius=0.022, directions=8, steps=6, strength=0.8)
r_base = levels(src=chips_all, in_low=0.0, in_high=1.0, out_low=0.42, out_high=0.18)
roughness = blend(a=r_base, b=polish_wear, mode=add, opacity=0.15)
metallic = constant(0.0)
clearcoat = levels(src=polish_wear, in_low=0.0, in_high=1.0, out_low=0.82, out_high=0.42)
output {
albedo: albedo
normal: normal
roughness: roughness
metallic: metallic
height: height
ao: ao
clearcoat: clearcoat
}
}
"#,
    },
    PresetInfo {
        id: "corrugated_rusted_iron",
        category: "metal",
        summary: "Industrial weathered corrugated iron sheet combining sinusoidal metal ribs, anisotropic gabor_noise zinc brushing, physical height_blend trough rust growth, micro-scratches, and curvature_ms worn crests.",
        dsl: r#"material "corrugated_rusted_iron" {
res: 1024
normal_format: opengl
seed: 2017
ribs_raw = gradient(mode=axial, scale=6, angle=0)
ribs = curve(src=ribs_raw, points=[0.0:0.05, 0.25:0.35, 0.5:0.82, 0.75:0.95, 1.0:0.98])
zinc_grain = gabor_noise(freq=22, angle=90, anisotropy=0.88, density=4, seed=21)
wear = scratches(count=48, length=0.22, width=0.004, angle=85, jitter=0.45, curvature=0.2, seed=41)
m_h1 = blend(a=ribs, b=zinc_grain, mode=overlay, opacity=0.12)
metal_h = blend(a=m_h1, b=wear, mode=sub, opacity=0.07)
rust_h = fbm(mode=ridged, scale=12, octaves=4, gain=0.56, seed=67)
rust_mask = fbm(mode=simplex, scale=4, octaves=4, gain=0.55, seed=83)
height = height_blend(a=metal_h, b=rust_h, ha=metal_h, hb=rust_h, mask=rust_mask, contrast=0.88)
crest_wear = curvature_ms(src=ribs, radius=0.016, strength=1.5, mode=convex)
zinc_base = color_ramp(src=zinc_grain, stops=[0.0:#c2cad2, 0.5:#d0d8e0, 1.0:#e0e6ec])
crest_col = color(#e8edf2)
metal_col = blend(a=zinc_base, b=crest_col, mask=crest_wear, mode=mix, opacity=0.35)
rust_col = color_ramp(src=rust_h, stops=[0.0:#4e2616, 0.5:#7d3a1c, 1.0:#a65226])
albedo = height_blend(a=metal_col, b=rust_col, ha=metal_h, hb=rust_h, mask=rust_mask, contrast=0.88)
normal = height_to_normal(src=height, strength=4.2, kernel=scharr)
ao = height_to_ao(src=height, radius=0.032, directions=10, steps=6, strength=1.2)
r_zinc = levels(src=wear, in_low=0.0, in_high=1.0, out_low=0.28, out_high=0.48)
r_rust = levels(src=rust_h, in_low=0.0, in_high=1.0, out_low=0.78, out_high=0.92)
roughness = height_blend(a=r_zinc, b=r_rust, ha=metal_h, hb=rust_h, mask=rust_mask, contrast=0.88)
m_zinc = constant(0.92)
m_rust = constant(0.0)
metallic = height_blend(a=m_zinc, b=m_rust, ha=metal_h, hb=rust_h, mask=rust_mask, contrast=0.88)
output {
albedo: albedo
normal: normal
roughness: roughness
metallic: metallic
height: height
ao: ao
}
}
"#,
    },
    PresetInfo {
        id: "slate_roof_shingles",
        category: "stone",
        summary: "Architectural Welsh slate roof shingles combining overlapping periodic scales(height|id), per-slate tonal shifts, physical height_blend crevice moss, and 4-scale curvature_ms chipped slate edges.",
        dsl: r#"material "slate_roof_shingles" {
res: 1024
normal_format: opengl
seed: 2119
shingles = scales(cols=6, rows=8, overlap=0.36, bevel=0.22, jitter=0.1, out=height, seed=21)
slate_id = scales(cols=6, rows=8, overlap=0.36, bevel=0.22, jitter=0.1, out=id, seed=21)
cleavage = fbm(mode=simplex, scale=18, octaves=4, gain=0.55, seed=31)
slate_h = blend(a=shingles, b=cleavage, mode=overlay, opacity=0.16)
moss_h = fbm(mode=simplex, scale=12, octaves=4, gain=0.58, seed=47)
moss_mask = fbm(mode=perlin, scale=3, octaves=3, gain=0.5, seed=53)
height = height_blend(a=slate_h, b=moss_h, ha=slate_h, hb=moss_h, mask=moss_mask, contrast=0.84)
edge_wear = curvature_ms(src=shingles, radius=0.014, strength=1.5, mode=convex)
slate_base = color_ramp(src=slate_id, stops=[0.0:#3f464e, 0.5:#515a64, 1.0:#656f7a])
chip_col = color(#8b949e)
slate_col = blend(a=slate_base, b=chip_col, mask=edge_wear, mode=mix, opacity=0.32)
moss_col = color_ramp(src=moss_h, stops=[0.0:#38502b, 0.5:#506e3a, 1.0:#6f8c4a])
albedo = height_blend(a=slate_col, b=moss_col, ha=slate_h, hb=moss_h, mask=moss_mask, contrast=0.84)
normal = height_to_normal(src=height, strength=3.8, kernel=scharr)
ao = height_to_ao(src=height, radius=0.028, directions=10, steps=6, strength=1.18)
r_slate = levels(src=edge_wear, in_low=0.0, in_high=1.0, out_low=0.62, out_high=0.38)
r_moss = constant(0.88)
roughness = height_blend(a=r_slate, b=r_moss, ha=slate_h, hb=moss_h, mask=moss_mask, contrast=0.84)
metallic = constant(0.0)
output {
albedo: albedo
normal: normal
roughness: roughness
metallic: metallic
height: height
ao: ao
}
}
"#,
    },
    PresetInfo {
        id: "rain_streaked_concrete",
        category: "concrete",
        summary: "Brutalist cast-in-place architectural concrete combining formwork panel seams, tie-rod bolt holes, downhill/gravity flow_warp rainwater runoff streaks, and wet/dry roughness contrast.",
        dsl: r#"material "rain_streaked_concrete" {
res: 1024
normal_format: opengl
seed: 2219
panels = tile_gen(pattern=grid, tiles_x=2, tiles_y=2, mortar=0.016, bevel=0.025, rand_height=0.08, seed=22)
tie_holes = shape(kind=circle, repeat_x=4, repeat_y=4, radius=0.048, falloff=0.02)
pores = fbm(mode=simplex, scale=14, octaves=5, gain=0.56, seed=37)
p1 = blend(a=panels, b=tie_holes, mode=sub, opacity=0.45)
base_h = blend(a=p1, b=pores, mode=overlay, opacity=0.22)
stain_src = blend(a=tie_holes, b=pores, mode=max, opacity=0.35)
streaks = flow_warp(src=stain_src, guide=base_h, strength=0.11, steps=8, gravity=1.2)
height = blend(a=base_h, b=streaks, mode=sub, opacity=0.06)
conc_col = color_ramp(src=pores, stops=[0.0:#73726e, 0.5:#8e8d88, 1.0:#a6a49e])
damp_col = color_ramp(src=streaks, stops=[0.0:#4a4b49, 1.0:#656663])
albedo = blend(a=conc_col, b=damp_col, mask=streaks, mode=mix, opacity=0.62)
normal = height_to_normal(src=height, strength=3.2, kernel=scharr)
ao = height_to_ao(src=height, radius=0.028, directions=10, steps=6, strength=1.15)
r_dry = levels(src=pores, in_low=0.0, in_high=1.0, out_low=0.88, out_high=0.72)
r_wet = constant(0.32)
roughness = blend(a=r_dry, b=r_wet, mask=streaks, mode=mix, opacity=0.72)
metallic = constant(0.0)
output {
albedo: albedo
normal: normal
roughness: roughness
metallic: metallic
height: height
ao: ao
}
}
"#,
    },
    PresetInfo {
        id: "knurled_anodized_titanium",
        category: "metal",
        summary: "Precision aerospace CNC diamond-knurled anodized titanium combining truncated-pyramid knurling, bead-blasted gabor_noise micro-grain, curvature_ms bright bare-metal crest wear, micro-scratches, and directional anisotropy.",
        dsl: r#"material "knurled_anodized_titanium" {
res: 1024
normal_format: opengl
seed: 2321
knurl = knurling(cells_x=18, cells_y=18, mode=diamond, flat_top=0.18, bevel=0.35)
bead = gabor_noise(freq=32, angle=0, anisotropy=0.72, density=4, seed=23)
wear = scratches(count=44, length=0.2, width=0.004, angle=15, jitter=0.6, curvature=0.2, seed=47)
h1 = blend(a=knurl, b=bead, mode=overlay, opacity=0.1)
height = blend(a=h1, b=wear, mode=sub, opacity=0.08)
crest_wear = curvature_ms(src=knurl, radius=0.012, strength=1.8, mode=convex)
anod_col = color_ramp(src=bead, stops=[0.0:#b4c2d0, 0.5:#c2d0de, 1.0:#d0deec])
bare_col = color(#e4eaf0)
albedo = blend(a=anod_col, b=bare_col, mask=crest_wear, mode=mix, opacity=0.55)
normal = height_to_normal(src=height, strength=3.6, kernel=scharr)
ao = height_to_ao(src=height, radius=0.022, directions=10, steps=6, strength=1.15)
r_anod = levels(src=bead, in_low=0.0, in_high=1.0, out_low=0.44, out_high=0.34)
r_bare = constant(0.18)
roughness = blend(a=r_anod, b=r_bare, mask=crest_wear, mode=mix, opacity=0.65)
metallic = constant(0.96)
anisotropy = levels(src=knurl, in_low=0.0, in_high=1.0, out_low=0.35, out_high=0.78)
output {
albedo: albedo
normal: normal
roughness: roughness
metallic: metallic
height: height
ao: ao
anisotropy: anisotropy
}
}
"#,
    },
    PresetInfo {
        id: "hammered_copper_patina",
        category: "metal",
        summary: "Artisan hand-hammered copper sheet uniting Voronoi crystal_facets dimples, edge_mask & curvature_ms burnished copper ridges, and physical height_blend verdigris patina settling into hammered recesses.",
        dsl: r#"material "hammered_copper_patina" {
res: 1024
normal_format: opengl
seed: 2422
facets = crystal_facets(scale=9, jitter=0.85, tilt=0.55, seed=24)
rims = edge_mask(src=facets, width=1.4, threshold=0.05, softness=0.08, invert=0)
micro = fbm(mode=simplex, scale=22, octaves=4, gain=0.52, seed=41)
c_h1 = blend(a=facets, b=micro, mode=overlay, opacity=0.1)
copper_h = blend(a=c_h1, b=rims, mode=add, opacity=0.08)
patina_h = fbm(mode=simplex, scale=12, octaves=4, gain=0.56, seed=67)
patina_mask = fbm(mode=perlin, scale=4, octaves=3, gain=0.52, seed=83)
height = height_blend(a=copper_h, b=patina_h, ha=copper_h, hb=patina_h, mask=patina_mask, contrast=0.92)
ridge_wear = curvature_ms(src=facets, radius=0.012, strength=1.6, mode=convex)
cop_base = color_ramp(src=facets, stops=[0.0:#ebb49a, 0.5:#f4c2a8, 1.0:#fad2bc])
burnish = color(#fde0cc)
cop_col = blend(a=cop_base, b=burnish, mask=ridge_wear, mode=mix, opacity=0.45)
pat_col = color_ramp(src=patina_h, stops=[0.0:#4a7d6d, 0.5:#5e9280, 1.0:#74a895])
albedo = height_blend(a=cop_col, b=pat_col, ha=copper_h, hb=patina_h, mask=patina_mask, contrast=0.92)
normal = height_to_normal(src=height, strength=3.2, kernel=scharr)
ao = height_to_ao(src=height, radius=0.025, directions=10, steps=6, strength=1.12)
r_cop = levels(src=ridge_wear, in_low=0.0, in_high=1.0, out_low=0.34, out_high=0.16)
r_pat = constant(0.82)
roughness = height_blend(a=r_cop, b=r_pat, ha=copper_h, hb=patina_h, mask=patina_mask, contrast=0.92)
m_cop = constant(0.95)
m_pat = constant(0.0)
metallic = height_blend(a=m_cop, b=m_pat, ha=copper_h, hb=patina_h, mask=patina_mask, contrast=0.92)
output {
albedo: albedo
normal: normal
roughness: roughness
metallic: metallic
height: height
ao: ao
}
}
"#,
    },
    PresetInfo {
        id: "pool_caustics_mosaic",
        category: "ceramic",
        summary: "Submerged glazed ceramic swimming-pool mosaic tiles uniting tile_gen mosaic blocks, edge_mask mortar joints, refractive caustics emissive light filaments, and wet-glaze clearcoat for glTF KHR_materials_clearcoat + emissiveTexture.",
        dsl: r#"material "pool_caustics_mosaic" {
res: 1024
normal_format: opengl
seed: 2522
tiles = tile_gen(pattern=grid, tiles_x=12, tiles_y=12, mortar=0.055, bevel=0.08, rand_height=0.12, seed=25)
tile_id = tile_gen(pattern=grid, tiles_x=12, tiles_y=12, mortar=0.055, bevel=0.08, out=id, seed=25)
grout = edge_mask(src=tiles, width=1.5, threshold=0.08, softness=0.08, invert=0)
caus = caustics(scale=5, sharpness=4.2, distortion=0.4, octaves=2, seed=55)
glaze_n = fbm(mode=simplex, scale=16, octaves=3, gain=0.48, seed=19)
height = blend(a=tiles, b=glaze_n, mode=overlay, opacity=0.06)
tile_col = color_ramp(src=tile_id, stops=[0.0:#2c7ca8, 0.45:#3b96c4, 0.8:#52add6, 1.0:#6cc0e3])
grout_col = color(#c6d0d6)
albedo = blend(a=tile_col, b=grout_col, mask=grout, mode=mix, opacity=0.85)
emissive = color_ramp(src=caus, stops=[0.0:#000000, 0.55:#0c4d66, 0.85:#38b6d9, 1.0:#9ef0ff])
normal = height_to_normal(src=height, strength=3.0, kernel=scharr)
ao = height_to_ao(src=height, radius=0.022, directions=10, steps=6, strength=1.1)
r_tile = levels(src=glaze_n, in_low=0.0, in_high=1.0, out_low=0.14, out_high=0.24)
r_grout = constant(0.72)
roughness = blend(a=r_tile, b=r_grout, mask=grout, mode=mix, opacity=0.9)
metallic = constant(0.0)
clearcoat = levels(src=grout, in_low=0.0, in_high=1.0, out_low=0.92, out_high=0.25)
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
"#,
    },
    PresetInfo {
        id: "herringbone_dusted_oak",
        category: "wood",
        summary: "Architectural herringbone oak parquet using herringbone(height|id|orient) to drive orthogonal 0°/90° wood_grain fibers along each plank's true long axis, paired with directional dust_accumulate groove settling and satin lacquer clearcoat.",
        dsl: r#"material "herringbone_dusted_oak" {
res: 1024
normal_format: opengl
seed: 2624
hb_h = herringbone(scale=3, ratio=3, grout=0.055, bevel=0.14, out=height, seed=26)
hb_id = herringbone(scale=3, ratio=3, grout=0.055, bevel=0.14, out=id, seed=26)
hb_ori = herringbone(scale=3, ratio=3, grout=0.055, bevel=0.14, out=orient, seed=26)
wood_h = wood_grain(rings=14, distortion=0.35, knots=2, fiber_scale=32, seed=26)
wood_v = transform(src=wood_h, rot_90=1)
grain = blend(a=wood_h, b=wood_v, mask=hb_ori, mode=mix, opacity=1.0)
height = blend(a=hb_h, b=grain, mode=mul, opacity=0.22)
dust = dust_accumulate(src=height, azimuth=90, tilt=0.55, contrast=2.0, crevice_bias=0.55)
oak_raw = color_ramp(src=grain, stops=[0.0:#4a301c, 0.45:#785233, 0.85:#a4784e, 1.0:#be9266])
plank_tint = color_ramp(src=hb_id, stops=[0.0:#d8cdb8, 0.5:#ece4d5, 1.0:#ffffff])
oak_col = blend(a=oak_raw, b=plank_tint, mode=mul, opacity=0.35)
dust_col = color(#b6afa3)
albedo = blend(a=oak_col, b=dust_col, mask=dust, mode=mix, opacity=0.28)
normal = height_to_normal(src=height, strength=3.0, kernel=scharr)
ao = height_to_ao(src=height, radius=0.025, directions=10, steps=6, strength=1.08)
r_oak = levels(src=grain, in_low=0.0, in_high=1.0, out_low=0.44, out_high=0.26)
r_dust = constant(0.84)
roughness = blend(a=r_oak, b=r_dust, mask=dust, mode=mix, opacity=0.65)
metallic = constant(0.0)
clearcoat = levels(src=dust, in_low=0.0, in_high=1.0, out_low=0.68, out_high=0.12)
output {
albedo: albedo
normal: normal
roughness: roughness
metallic: metallic
height: height
ao: ao
clearcoat: clearcoat
}
}
"#,
    },
    PresetInfo {
        id: "lunar_basalt_regolith",
        category: "stone",
        summary: "Airless lunar basalt regolith combining two-scale toroidal impact craters (macro basins + micro-meteorite pits with ejecta rims), fractured ridged basalt bedrock, and directional dust_accumulate regolith fines.",
        dsl: r#"material "lunar_basalt_regolith" {
res: 1024
normal_format: opengl
seed: 2726
macro_c = crater(count=14, radius=0.12, scale_var=0.55, rim_height=0.42, depth=0.82, seed=27)
micro_c = crater(count=56, radius=0.036, scale_var=0.5, rim_height=0.28, depth=0.62, seed=79)
rock_n = fbm(mode=ridged, scale=10, octaves=5, gain=0.55, seed=103)
dust_n = fbm(mode=simplex, scale=24, octaves=4, gain=0.5, seed=149)
h_c = blend(a=macro_c, b=micro_c, mode=overlay, opacity=0.45)
h_r = blend(a=h_c, b=rock_n, mode=overlay, opacity=0.22)
height = blend(a=h_r, b=dust_n, mode=mix, opacity=0.14)
fines = dust_accumulate(src=height, azimuth=90, tilt=0.5, contrast=1.8, crevice_bias=0.65)
basalt = color_ramp(src=height, stops=[0.0:#3b3d42, 0.45:#5a5d64, 0.8:#7a7e86, 1.0:#979ca4])
regolith = color(#74777d)
albedo = blend(a=basalt, b=regolith, mask=fines, mode=mix, opacity=0.35)
normal = height_to_normal(src=height, strength=3.8, kernel=scharr)
ao = height_to_ao(src=height, radius=0.03, directions=10, steps=6, strength=1.18)
r_rock = levels(src=dust_n, in_low=0.0, in_high=1.0, out_low=0.72, out_high=0.88)
r_dust = constant(0.94)
roughness = blend(a=r_rock, b=r_dust, mask=fines, mode=mix, opacity=0.55)
metallic = constant(0.0)
output {
albedo: albedo
normal: normal
roughness: roughness
metallic: metallic
height: height
ao: ao
}
}
"#,
    },
    PresetInfo {
        id: "hex_ceramic_mosaic",
        category: "ceramic",
        summary: "Kiln-fired glazed hexagonal ceramic wall mosaic uniting exact periodic hex_tile(height|id|dist), subtle kiln tonal glaze variation, matte sanded cement grout, and glossy vitreous clearcoat.",
        dsl: r#"material "hex_ceramic_mosaic" {
res: 1024
normal_format: opengl
seed: 2826
hex_h = hex_tile(scale=8, grout=0.065, bevel=0.14, out=height, seed=28)
hex_id = hex_tile(scale=8, grout=0.065, bevel=0.14, out=id, seed=28)
hex_d = hex_tile(scale=8, grout=0.065, bevel=0.14, out=dist, seed=28)
kiln_n = fbm(mode=simplex, scale=14, octaves=4, gain=0.5, seed=64)
grout_m = histogram_scan(src=hex_d, position=0.09, contrast=0.82, invert=1)
height = blend(a=hex_h, b=kiln_n, mode=overlay, opacity=0.07)
tile_base = color_ramp(src=hex_id, stops=[0.0:#4a7c78, 0.45:#649894, 0.8:#88b5b0, 1.0:#b2cfc9])
kiln_tint = color_ramp(src=kiln_n, stops=[0.0:#d8e4e2, 1.0:#ffffff])
tile_col = blend(a=tile_base, b=kiln_tint, mode=mul, opacity=0.22)
grout_col = color(#c6c3ba)
albedo = blend(a=tile_col, b=grout_col, mask=grout_m, mode=mix, opacity=0.92)
normal = height_to_normal(src=height, strength=3.1, kernel=scharr)
ao = height_to_ao(src=height, radius=0.024, directions=10, steps=6, strength=1.1)
r_glaze = levels(src=kiln_n, in_low=0.0, in_high=1.0, out_low=0.15, out_high=0.26)
r_grout = constant(0.84)
roughness = blend(a=r_glaze, b=r_grout, mask=grout_m, mode=mix, opacity=0.95)
metallic = constant(0.0)
clearcoat = levels(src=grout_m, in_low=0.0, in_high=1.0, out_low=0.9, out_high=0.05)
output {
albedo: albedo
normal: normal
roughness: roughness
metallic: metallic
height: height
ao: ao
clearcoat: clearcoat
}
}
"#,
    },
    PresetInfo {
        id: "geodesic_tri_armor",
        category: "metal",
        summary: "Sci-fi geodesic triangular titanium armor plating uniting exact periodic tri_tile(height|id|dist), holographic chromatic_shift micro-dispersion, curvature_ms chamfer wear, and machined micro-scratches.",
        dsl: r#"material "geodesic_tri_armor" {
res: 1024
normal_format: opengl
seed: 2927
tri_h = tri_tile(scale=6, grout=0.055, bevel=0.14, out=height, seed=29)
tri_id = tri_tile(scale=6, grout=0.055, bevel=0.14, out=id, seed=29)
tri_d = tri_tile(scale=6, grout=0.055, bevel=0.14, out=dist, seed=29)
scr = scratches(count=46, length=0.22, width=0.004, angle=35, jitter=0.55, curvature=0.18, seed=91)
seam_m = histogram_scan(src=tri_d, position=0.08, contrast=0.84, invert=1)
height = blend(a=tri_h, b=scr, mode=sub, opacity=0.08)
edge_wear = curvature_ms(src=tri_h, radius=0.012, strength=1.7, mode=convex)
ti_base = color_ramp(src=tri_id, stops=[0.0:#b8c4d4, 0.5:#c8d4e4, 1.0:#dce6f4])
ti_holo = chromatic_shift(src=ti_base, offset=0.006, angle=30.0)
wear_col = color(#ebf2fa)
plate_col = blend(a=ti_holo, b=wear_col, mask=edge_wear, mode=mix, opacity=0.4)
seam_col = color(#3a424d)
albedo = blend(a=plate_col, b=seam_col, mask=seam_m, mode=mix, opacity=0.92)
normal = height_to_normal(src=height, strength=3.2, kernel=scharr)
ao = height_to_ao(src=height, radius=0.024, directions=10, steps=6, strength=1.12)
r_plate = levels(src=scr, in_low=0.0, in_high=1.0, out_low=0.28, out_high=0.46)
r_seam = constant(0.76)
roughness = blend(a=r_plate, b=r_seam, mask=seam_m, mode=mix, opacity=0.9)
metallic = levels(src=seam_m, in_low=0.0, in_high=1.0, out_low=0.92, out_high=0.0)
output {
albedo: albedo
normal: normal
roughness: roughness
metallic: metallic
height: height
ao: ao
}
}
"#,
    },
    PresetInfo {
        id: "zen_raked_sand_garden",
        category: "ground",
        summary: "Kyoto karesansui dry-garden raked granite sand combining toroidal multi-source ripple concentric rake grooves, fine silica granite micro-grain, and directional dust_accumulate trough shading.",
        dsl: r#"material "zen_raked_sand_garden" {
res: 1024
normal_format: opengl
seed: 3027
rip = ripple(sources=3, freq=14.0, decay=0.22, phase=0.0, seed=30)
grit = fbm(mode=simplex, scale=44, octaves=4, gain=0.55, seed=88)
pebbles = voronoi(scale=36, jitter=0.9, mode=f1, seed=131)
h1 = blend(a=rip, b=grit, mode=overlay, opacity=0.18)
height = blend(a=h1, b=pebbles, mode=mix, opacity=0.08)
trough = dust_accumulate(src=height, azimuth=90, tilt=0.5, contrast=1.7, crevice_bias=0.65)
sand_col = color_ramp(src=grit, stops=[0.0:#9e978b, 0.5:#beb8ac, 1.0:#d8d2c6])
shade_col = color(#8c8579)
albedo = blend(a=sand_col, b=shade_col, mask=trough, mode=mix, opacity=0.32)
normal = height_to_normal(src=height, strength=3.4, kernel=scharr)
ao = height_to_ao(src=height, radius=0.026, directions=10, steps=6, strength=1.15)
roughness = levels(src=grit, in_low=0.0, in_high=1.0, out_low=0.8, out_high=0.94)
metallic = constant(0.0)
output {
albedo: albedo
normal: normal
roughness: roughness
metallic: metallic
height: height
ao: ao
}
}
"#,
    },
    PresetInfo {
        id: "french_chevron_walnut",
        category: "wood",
        summary: "Luxury French mitered chevron walnut parquet uniting chevron(height|id|side), dual-axis annual-ring wood_grain, unsharp_mask crisp walnut pore sharpening, and satin clearcoat lacquer.",
        dsl: r#"material "french_chevron_walnut" {
res: 1024
normal_format: opengl
seed: 3132
ch_h = chevron(cols=3, rows=6, slope=1.0, grout=0.03, bevel=0.1, out=height, seed=31)
ch_id = chevron(cols=3, rows=6, slope=1.0, grout=0.03, bevel=0.1, out=id, seed=31)
ch_side = chevron(cols=3, rows=6, slope=1.0, grout=0.03, bevel=0.1, out=side, seed=31)
wg_a = wood_grain(rings=14, distortion=0.42, knots=2, fiber_scale=38, seed=11)
wg_b = transform(src=wg_a, offset_x=0.37, offset_y=0.23, tile_x=1, tile_y=1, rot_90=1)
wg_dir = blend(a=wg_a, b=wg_b, mask=ch_side, mode=mix)
wg_crisp = unsharp_mask(src=wg_dir, radius=2.5, amount=1.35, threshold=0.015)
h_raw = blend(a=ch_h, b=wg_crisp, mode=overlay, opacity=0.2)
height = unsharp_mask(src=h_raw, radius=2.0, amount=0.8, threshold=0.02)
wood_a = color_ramp(src=wg_crisp, stops=[0.0:#4c3120, 0.5:#6e4931, 1.0:#8f6445])
plank_tint = color_ramp(src=ch_id, stops=[0.0:#c8b8a8, 1.0:#f2e6d8])
wood_tinted = blend(a=wood_a, b=plank_tint, mode=mul, opacity=0.42)
grout_col = color(#362418)
grout_m = histogram_scan(src=ch_h, position=0.16, contrast=0.85, invert=1)
albedo = blend(a=wood_tinted, b=grout_col, mask=grout_m, mode=mix)
normal = height_to_normal(src=height, strength=2.8, kernel=scharr)
ao = height_to_ao(src=height, radius=0.022, directions=10, steps=6, strength=1.1)
r_wood = levels(src=wg_crisp, in_low=0.0, in_high=1.0, out_low=0.46, out_high=0.26)
r_grout = constant(0.76)
roughness = blend(a=r_wood, b=r_grout, mask=grout_m, mode=mix)
metallic = constant(0.0)
cc_wood = constant(0.58)
cc_grout = constant(0.12)
clearcoat = blend(a=cc_wood, b=cc_grout, mask=grout_m, mode=mix)
output {
albedo: albedo
normal: normal
roughness: roughness
metallic: metallic
height: height
ao: ao
clearcoat: clearcoat
}
}
"#,
    },
    PresetInfo {
        id: "industrial_diamond_steel",
        category: "metal",
        summary: "Heavy-duty 5-bar industrial diamond tread steel uniting alternating orthogonal diamond_plate lugs, curvature_ms foot-polished bright crests, micro-scratches, and recessed dust_accumulate grime.",
        dsl: r#"material "industrial_diamond_steel" {
res: 1024
normal_format: opengl
seed: 3232
tread = diamond_plate(scale=6, bars=5, length=0.68, width=0.22, bevel=0.25)
grain = fbm(mode=simplex, scale=28, octaves=4, gain=0.52, seed=52)
wear_sc = scratches(count=64, length=0.24, width=0.004, angle=25, jitter=0.7, curvature=0.25, seed=71)
h1 = blend(a=tread, b=grain, mode=overlay, opacity=0.08)
height = blend(a=h1, b=wear_sc, mode=sub, opacity=0.07)
crests = curvature_ms(src=tread, radius=0.012, strength=2.0, mode=convex)
grime = dust_accumulate(src=tread, azimuth=90, tilt=0.45, contrast=2.2, crevice_bias=0.72)
steel_base = color_ramp(src=grain, stops=[0.0:#b2bac2, 0.5:#c4ccd4, 1.0:#d6dee6])
steel_bright = color(#e8edf2)
steel_worn = blend(a=steel_base, b=steel_bright, mask=crests, mode=mix, opacity=0.58)
grime_col = color(#5a534a)
albedo = blend(a=steel_worn, b=grime_col, mask=grime, mode=mix, opacity=0.42)
normal = height_to_normal(src=height, strength=3.6, kernel=scharr)
ao = height_to_ao(src=height, radius=0.024, directions=10, steps=6, strength=1.15)
r_steel = levels(src=grain, in_low=0.0, in_high=1.0, out_low=0.46, out_high=0.32)
r_crest = constant(0.18)
r_worn = blend(a=r_steel, b=r_crest, mask=crests, mode=mix, opacity=0.65)
r_grime = constant(0.84)
roughness = blend(a=r_worn, b=r_grime, mask=grime, mode=mix, opacity=0.55)
m_steel = constant(0.95)
m_grime = constant(0.18)
metallic = blend(a=m_steel, b=m_grime, mask=grime, mode=mix, opacity=0.65)
output {
albedo: albedo
normal: normal
roughness: roughness
metallic: metallic
height: height
ao: ao
}
}
"#,
    },
    PresetInfo {
        id: "agate_banded_geode",
        category: "stone",
        summary: "Lapidary-polished banded agate geode uniting anti-aliased posterize_smooth chalcedony strata, domain-warped marble_veins, Voronoi crystal_facets druzy pockets, height_to_thickness subsurface scattering, and glossy clearcoat.",
        dsl: r#"material "agate_banded_geode" {
res: 1024
normal_format: opengl
seed: 3333
flow = fbm(mode=simplex, scale=3, octaves=5, gain=0.55, warp=0.45, seed=33)
strata = posterize_smooth(src=flow, levels=8, softness=0.22)
veins = marble_veins(veins=5.0, turbulence=0.72, sharpness=3.2, angle=28.0, octaves=4, seed=61)
druzy = crystal_facets(scale=18, jitter=0.85, tilt=0.5, seed=91)
druzy_mask = histogram_scan(src=flow, position=0.78, contrast=0.72, invert=0)
h1 = blend(a=strata, b=veins, mode=overlay, opacity=0.26)
height = blend(a=h1, b=druzy, mask=druzy_mask, mode=mix, opacity=0.45)
agate_col = color_ramp(src=strata, stops=[0.0:#264653, 0.25:#2a7f8a, 0.5:#74b3b8, 0.72:#d9ccb4, 0.88:#c98a5b, 1.0:#6b4e3d])
vein_col = color(#e8e0cf)
col_v = blend(a=agate_col, b=vein_col, mask=veins, mode=mix, opacity=0.32)
druzy_col = color(#dcd8e4)
albedo = blend(a=col_v, b=druzy_col, mask=druzy_mask, mode=mix, opacity=0.35)
normal = height_to_normal(src=height, strength=2.6, kernel=scharr)
ao = height_to_ao(src=height, radius=0.022, directions=10, steps=6, strength=1.1)
r_polish = levels(src=strata, in_low=0.0, in_high=1.0, out_low=0.26, out_high=0.14)
r_druzy = levels(src=druzy, in_low=0.0, in_high=1.0, out_low=0.46, out_high=0.24)
roughness = blend(a=r_polish, b=r_druzy, mask=druzy_mask, mode=mix, opacity=0.7)
metallic = constant(0.0)
thick = height_to_thickness(src=height, radius=0.03, directions=8, steps=6, strength=1.1, bias=0.15, invert=0)
subsurface = levels(src=thick, in_low=0.05, in_high=0.95, out_low=0.18, out_high=0.78)
cc_polish = constant(0.88)
cc_druzy = constant(0.28)
clearcoat = blend(a=cc_polish, b=cc_druzy, mask=druzy_mask, mode=mix, opacity=0.75)
output {
albedo: albedo
normal: normal
roughness: roughness
metallic: metallic
height: height
ao: ao
clearcoat: clearcoat
subsurface: subsurface
}
}
"#,
    },
    PresetInfo {
        id: "cathedral_stained_glass",
        category: "glass",
        summary: "Gothic cathedral leaded stained glass uniting exact-width Voronoi stained_glass(height|id|lead), jewel-toned backlit emissive glow, pewter solder cames, and mirror clearcoat glaze.",
        dsl: r#"material "cathedral_stained_glass" {
res: 1024
normal_format: opengl
seed: 3434
sg_h = stained_glass(scale=7, lead_width=0.05, bevel=0.12, jitter=0.82, out=height, seed=34)
sg_id = stained_glass(scale=7, lead_width=0.05, bevel=0.12, jitter=0.82, out=id, seed=34)
sg_lead = stained_glass(scale=7, lead_width=0.05, bevel=0.12, jitter=0.82, out=lead, seed=34)
ripples = fbm(mode=simplex, scale=14, octaves=3, gain=0.5, seed=71)
pane_h = blend(a=sg_h, b=ripples, mode=overlay, opacity=0.12)
height = blend(a=pane_h, b=sg_lead, mode=max)
jewel_col = color_ramp(src=sg_id, stops=[0.0:#2b589c, 0.25:#9e2a42, 0.5:#2b8262, 0.75:#cf962e, 1.0:#6b3b8c])
lead_col = color(#3e4146)
albedo = blend(a=jewel_col, b=lead_col, mask=sg_lead, mode=mix)
em_mask = invert(src=sg_lead)
em_raw = color_ramp(src=sg_id, stops=[0.0:#14387a, 0.25:#7d182d, 0.5:#146144, 0.75:#a66e14, 1.0:#4c206b])
em_black = color(#000000)
emissive = blend(a=em_black, b=em_raw, mask=em_mask, mode=mix, opacity=0.72)
normal = height_to_normal(src=height, strength=3.0, kernel=scharr)
ao = height_to_ao(src=height, radius=0.022, directions=10, steps=6, strength=1.1)
r_glass = levels(src=ripples, in_low=0.0, in_high=1.0, out_low=0.18, out_high=0.08)
r_lead = constant(0.56)
roughness = blend(a=r_glass, b=r_lead, mask=sg_lead, mode=mix)
metallic = levels(src=sg_lead, in_low=0.0, in_high=1.0, out_low=0.0, out_high=0.35)
cc_glass = constant(0.94)
cc_lead = constant(0.1)
clearcoat = blend(a=cc_glass, b=cc_lead, mask=sg_lead, mode=mix)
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
"#,
    },
    PresetInfo {
        id: "riveted_aircraft_hull",
        category: "metal",
        summary: "Aerospace riveted aluminum fuselage skin uniting dome rivets array, brushed gabor_noise alloy panels, recessed panel seams, micro-scratches, gravity flow_warp hydraulic oil streaks, and anisotropy.",
        dsl: r#"material "riveted_aircraft_hull" {
res: 1024
normal_format: opengl
seed: 3534
riv = rivets(cols=8, rows=8, radius=0.16, shape=dome, recess=0.08, stagger=0.0)
panels = tile_gen(pattern=grid, tiles_x=2, tiles_y=2, mortar=0.015, bevel=0.02, rand_height=0.06, seed=35)
brush = gabor_noise(freq=36, angle=0, anisotropy=0.82, density=4, seed=55)
wear = scratches(count=56, length=0.22, width=0.003, angle=12, jitter=0.5, curvature=0.2, seed=82)
h1 = blend(a=panels, b=riv, mode=overlay, opacity=0.72)
h2 = blend(a=h1, b=brush, mode=overlay, opacity=0.08)
height = blend(a=h2, b=wear, mode=sub, opacity=0.06)
oil_seed = histogram_scan(src=riv, position=0.34, contrast=0.78, invert=1)
oil_streaks = flow_warp(src=oil_seed, guide=height, strength=0.09, steps=8, gravity=1.25)
alu_col = color_ramp(src=brush, stops=[0.0:#bcc4cc, 0.5:#ced6de, 1.0:#dfe6ec])
oil_col = color(#5b564e)
albedo = blend(a=alu_col, b=oil_col, mask=oil_streaks, mode=mix, opacity=0.38)
normal = height_to_normal(src=height, strength=3.4, kernel=scharr)
ao = height_to_ao(src=height, radius=0.022, directions=10, steps=6, strength=1.15)
r_alu = levels(src=brush, in_low=0.0, in_high=1.0, out_low=0.36, out_high=0.22)
r_oil = constant(0.68)
roughness = blend(a=r_alu, b=r_oil, mask=oil_streaks, mode=mix, opacity=0.55)
m_alu = constant(0.94)
m_oil = constant(0.22)
metallic = blend(a=m_alu, b=m_oil, mask=oil_streaks, mode=mix, opacity=0.62)
anisotropy = levels(src=brush, in_low=0.0, in_high=1.0, out_low=0.45, out_high=0.82)
output {
albedo: albedo
normal: normal
roughness: roughness
metallic: metallic
height: height
ao: ao
anisotropy: anisotropy
}
}
"#,
    },
    PresetInfo {
        id: "glossy_carbon_fiber",
        category: "composite",
        summary: "Supercar 2x2 twill carbon-fiber composite uniting carbon_fiber(height|orient|sheen), ACES filmic tonemap calibration, warp/weft anisotropic sheen, and mirror epoxy clearcoat.",
        dsl: r#"material "glossy_carbon_fiber" {
res: 1024
normal_format: opengl
seed: 3636
cf_h = carbon_fiber(scale=12, twill=2, gap=0.06, fibers=6, out=height)
cf_o = carbon_fiber(scale=12, twill=2, gap=0.06, fibers=6, out=orient)
cf_s = carbon_fiber(scale=12, twill=2, gap=0.06, fibers=6, out=sheen)
resin = fbm(mode=simplex, scale=18, octaves=3, gain=0.5, seed=66)
height = blend(a=cf_h, b=resin, mode=overlay, opacity=0.08)
col_raw = color_ramp(src=cf_s, stops=[0.0:#3f444c, 0.5:#545c68, 1.0:#7c8696])
albedo = tonemap(src=col_raw, mode=aces, exposure=1.22, contrast=1.08)
normal = height_to_normal(src=height, strength=3.0, kernel=scharr)
ao = height_to_ao(src=height, radius=0.02, directions=10, steps=6, strength=1.05)
roughness = levels(src=cf_h, in_low=0.0, in_high=1.0, out_low=0.32, out_high=0.14)
metallic = levels(src=cf_s, in_low=0.0, in_high=1.0, out_low=0.08, out_high=0.22)
anisotropy = levels(src=cf_o, in_low=0.0, in_high=1.0, out_low=0.3, out_high=0.88)
clearcoat = constant(0.96)
output {
albedo: albedo
normal: normal
roughness: roughness
metallic: metallic
height: height
ao: ao
clearcoat: clearcoat
anisotropy: anisotropy
}
}
"#,
    },
    PresetInfo {
        id: "cyber_pcb_motherboard",
        category: "tech",
        summary: "Precision FR-4 electronics motherboard uniting seamless 45-deg circuit_board(height|traces|pads), emerald epoxy solder-mask, ENIG immersion-gold via pads, and glossy lacquer clearcoat.",
        dsl: r#"material "cyber_pcb_motherboard" {
res: 1024
normal_format: opengl
seed: 3736
pcb_h = circuit_board(cells=8, trace_width=0.18, pad_radius=0.24, out=height, seed=37)
pcb_t = circuit_board(cells=8, trace_width=0.18, pad_radius=0.24, out=traces, seed=37)
pcb_p = circuit_board(cells=8, trace_width=0.18, pad_radius=0.24, out=pads, seed=37)
weave_m = fbm(mode=simplex, scale=32, octaves=3, gain=0.5, seed=81)
height = blend(a=pcb_h, b=weave_m, mode=overlay, opacity=0.06)
mask_col = color_ramp(src=weave_m, stops=[0.0:#225438, 0.5:#296444, 1.0:#337852])
trace_col = color(#3e8f60)
gold_col = color(#f0d486)
board_t = blend(a=mask_col, b=trace_col, mask=pcb_t, mode=mix, opacity=0.85)
albedo = blend(a=board_t, b=gold_col, mask=pcb_p, mode=mix)
normal = height_to_normal(src=height, strength=3.0, kernel=scharr)
ao = height_to_ao(src=height, radius=0.02, directions=10, steps=6, strength=1.1)
r_board = levels(src=pcb_t, in_low=0.0, in_high=1.0, out_low=0.4, out_high=0.28)
r_gold = constant(0.16)
roughness = blend(a=r_board, b=r_gold, mask=pcb_p, mode=mix)
gold_core = histogram_scan(src=pcb_p, position=0.75, contrast=0.9)
metallic = levels(src=gold_core, in_low=0.0, in_high=1.0, out_low=0.0, out_high=0.94)
cc_board = constant(0.72)
cc_gold = constant(0.2)
clearcoat = blend(a=cc_board, b=cc_gold, mask=pcb_p, mode=mix)
output {
albedo: albedo
normal: normal
roughness: roughness
metallic: metallic
height: height
ao: ao
clearcoat: clearcoat
}
}
"#,
    },
    PresetInfo {
        id: "medieval_chainmail_armor",
        category: "metal",
        summary: "Battle-worn European 4-in-1 riveted steel chainmail uniting 3D Z-sorted chainmail(height|mask), auto_levels contrast normalization, brushed steel micro-scratches, and oxidized crevice grime.",
        dsl: r#"material "medieval_chainmail_armor" {
res: 1024
normal_format: opengl
seed: 3837
cm_h = chainmail(cols=10, rows=10, wire=0.18, tilt=0.35, out=height)
cm_m = chainmail(cols=10, rows=10, wire=0.18, tilt=0.35, out=mask)
cm_n = auto_levels(src=cm_h, low_clip=0.0, high_clip=1.0)
brush = aniso_scratch(mode=linear, scale=36, angle=25, density=0.55, length=0.65, depth=0.35, seed=38)
rust_n = fbm(mode=simplex, scale=10, octaves=4, gain=0.55, seed=91)
height = blend(a=cm_n, b=brush, mode=overlay, opacity=0.08)
steel_col = color_ramp(src=brush, stops=[0.0:#bcc2ca, 0.5:#cdd3db, 1.0:#dfe5ec])
crevice_col = color_ramp(src=rust_n, stops=[0.0:#4a372a, 0.5:#634835, 1.0:#7a5942])
albedo = blend(a=crevice_col, b=steel_col, mask=cm_m, mode=mix)
normal = height_to_normal(src=height, strength=3.4, kernel=scharr)
ao = height_to_ao(src=height, radius=0.025, directions=10, steps=6, strength=1.15)
r_steel = levels(src=brush, in_low=0.0, in_high=1.0, out_low=0.36, out_high=0.22)
r_grime = constant(0.78)
roughness = blend(a=r_grime, b=r_steel, mask=cm_m, mode=mix)
ring_core = histogram_scan(src=cm_m, position=0.72, contrast=0.88)
metallic = levels(src=ring_core, in_low=0.0, in_high=1.0, out_low=0.0, out_high=0.92)
output {
albedo: albedo
normal: normal
roughness: roughness
metallic: metallic
height: height
ao: ao
}
}
"#,
    },
    PresetInfo {
        id: "european_fan_cobble",
        category: "stone",
        summary: "Historic European piazza peacock-tail porphyry cobblestone paving uniting fan_cobble(height|id), auto_levels relief, sandy lime mortar seams, and directional dust_accumulate crevice moss.",
        dsl: r#"material "european_fan_cobble" {
res: 1024
normal_format: opengl
seed: 3937
fc_h = fan_cobble(scale=4, rings=4, stones=7, grout=0.06, bevel=0.12, out=height, seed=39)
fc_id = fan_cobble(scale=4, rings=4, stones=7, grout=0.06, bevel=0.12, out=id, seed=39)
grain = fbm(mode=simplex, scale=22, octaves=4, gain=0.55, seed=71)
h_raw = blend(a=fc_h, b=grain, mode=overlay, opacity=0.12)
height = auto_levels(src=h_raw, low_clip=0.0, high_clip=1.0)
grout_m = histogram_scan(src=fc_h, position=0.16, contrast=0.85, invert=1)
dust_m = dust_accumulate(src=height, azimuth=90, tilt=0.5, contrast=1.8, crevice_bias=0.6)
stone_col = color_ramp(src=fc_id, stops=[0.0:#5c544e, 0.45:#786f67, 0.8:#91877d, 1.0:#a69c90])
mortar_col = color(#6d655b)
moss_col = color(#5d6c4d)
paving = blend(a=stone_col, b=mortar_col, mask=grout_m, mode=mix)
albedo = blend(a=paving, b=moss_col, mask=dust_m, mode=mix, opacity=0.22)
normal = height_to_normal(src=height, strength=3.4, kernel=scharr)
ao = height_to_ao(src=height, radius=0.03, directions=10, steps=6, strength=1.15)
r_stone = levels(src=grain, in_low=0.0, in_high=1.0, out_low=0.58, out_high=0.44)
r_mortar = constant(0.88)
roughness = blend(a=r_stone, b=r_mortar, mask=grout_m, mode=mix)
metallic = constant(0.0)
output {
albedo: albedo
normal: normal
roughness: roughness
metallic: metallic
height: height
ao: ao
}
}
"#,
    },
    PresetInfo {
        id: "moroccan_zellige_mosaic",
        category: "ceramic",
        summary: "Hand-chiseled Moroccan Moorish 8-pointed star & cross zellige tile mosaic uniting zellige(height|id|mask), cobalt-turquoise & ivory tin glazes, sandy lime grout, and mirror ceramic clearcoat.",
        dsl: r#"material "moroccan_zellige_mosaic" {
res: 1024
normal_format: opengl
seed: 4037
zel_h = zellige(scale=4, grout=0.05, bevel=0.12, out=height, seed=40)
zel_id = zellige(scale=4, grout=0.05, bevel=0.12, out=id, seed=40)
zel_m = zellige(scale=4, grout=0.05, bevel=0.12, out=mask, seed=40)
glaze_w = fbm(mode=simplex, scale=14, octaves=3, gain=0.5, seed=82)
height = blend(a=zel_h, b=glaze_w, mode=overlay, opacity=0.06)
grout_m = histogram_scan(src=zel_h, position=0.18, contrast=0.85, invert=1)
star_col = color_ramp(src=zel_id, stops=[0.0:#265b8c, 0.5:#2b7598, 1.0:#3594a0])
cross_col = color_ramp(src=zel_id, stops=[0.0:#b6ae9e, 0.5:#c6bfb0, 1.0:#d4cdc0])
tile_col = blend(a=cross_col, b=star_col, mask=zel_m, mode=mix)
mortar_col = color(#7c756b)
albedo = blend(a=tile_col, b=mortar_col, mask=grout_m, mode=mix)
normal = height_to_normal(src=height, strength=3.2, kernel=scharr)
ao = height_to_ao(src=height, radius=0.025, directions=10, steps=6, strength=1.1)
r_tile = levels(src=glaze_w, in_low=0.0, in_high=1.0, out_low=0.24, out_high=0.14)
r_grout = constant(0.86)
roughness = blend(a=r_tile, b=r_grout, mask=grout_m, mode=mix)
metallic = constant(0.0)
cc_tile = constant(0.92)
cc_grout = constant(0.06)
clearcoat = blend(a=cc_tile, b=cc_grout, mask=grout_m, mode=mix)
output {
albedo: albedo
normal: normal
roughness: roughness
metallic: metallic
height: height
ao: ao
clearcoat: clearcoat
}
}
"#,
    },
];

pub fn find_preset(name: &str) -> Option<&'static PresetInfo> {
    let q = name.trim().to_ascii_lowercase();
    PRESETS
        .iter()
        .find(|p| p.id == q || p.id.replace('_', "-") == q)
}
