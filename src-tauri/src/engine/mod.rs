pub mod ai_export;
pub mod boolean_ops;
pub mod contours;
pub mod fonts;
pub mod geometry;
pub mod halftone;
pub mod math_utils;
pub mod ortho_grid;
pub mod preprocess;
pub mod presets;
pub mod upscale;

use contours::find_contours_tree;
use geometry::{fit_geometry_contour, GeomFitResult};
use halftone::{
    concave_star_to_path_d, estimate_lattice_params, fit_clipped_halftone_dot,
    fit_dual_concave_star, snap_halftone_lattice, HalftoneItem,
};
use math_utils::*;
use ortho_grid::{contours_to_ortho_grid_paths, estimate_grunge_pixel_grid};
use preprocess::{build_working_field_with_alpha_luma, project_contour_subpixel};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::f64::consts::PI;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegionOverride {
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
    pub mode: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct VectorizeParams {
    // 0. 通用自适应混合引擎 · 可自由多选叠加的场景策略模块
    pub auto_strategy: bool,
    pub strat_precision_arc: bool,
    pub strat_rounded_fillet: bool,
    pub strat_organic_brush: bool,
    pub strat_hairline_boost: bool,

    // 1. 预处理与亚像素平滑
    pub threshold: f64,
    pub alpha_mode: String,
    pub invert: bool,
    pub upscale: i32,
    pub sdf_blend: f64,
    pub smooth_strength: f64,
    pub adaptive_scale: bool,
    pub lowres_deblur: bool,

    // 2. 结构化几何与极简锚点拟合
    pub dp_eps: f64,
    pub min_line_len: f64,
    pub line_tol: f64,
    pub bevel_max: f64,
    pub angle_snap_deg: f64,
    pub corner_angle_deg: f64,
    pub curve_tol: f64,
    pub min_contour_area: f64,

    // 3. 矢量半调识别（圆形 & 方形）
    pub enable_halftone: bool,
    pub halftone_min_r: f64,
    pub halftone_max_r: f64,
    pub circle_circularity: f64,
    pub circle_rmse_tol: f64,
    pub enable_square_halftone: bool,
    pub square_rect_thresh: f64,
    pub square_aspect_max: f64,
    pub halftone_grid_snap: bool,
    pub halftone_cluster_filter: bool,
    pub halftone_primitive: String,

    // 4. 做旧 / 飞溅侵蚀纹理（纯正交方格引擎）
    pub texture_mode: String,
    pub auto_grunge_ortho: bool,
    pub texture_area_max: f64,
    pub grid_step: f64,

    // 5. 分层导出与透明度模式
    pub hole_mode: String,
    pub fg_color: String,
    pub hole_color: String,

    // 6. 用户手动区域覆写
    pub regions: Vec<RegionOverride>,
}

impl Default for VectorizeParams {
    fn default() -> Self {
        Self {
            auto_strategy: true,
            strat_precision_arc: true,
            strat_rounded_fillet: true,
            strat_organic_brush: true,
            strat_hairline_boost: true,
            threshold: 0.50,
            alpha_mode: "auto".into(),
            invert: false,
            upscale: 0,
            sdf_blend: 0.35,
            smooth_strength: 0.45,
            adaptive_scale: true,
            lowres_deblur: false,
            dp_eps: 1.05,
            min_line_len: 10.0,
            line_tol: 0.85,
            bevel_max: 5.5,
            angle_snap_deg: 1.6,
            corner_angle_deg: 34.0,
            curve_tol: 0.60,
            min_contour_area: 1.5,
            enable_halftone: true,
            halftone_min_r: 1.0,
            halftone_max_r: 18.0,
            circle_circularity: 0.78,
            circle_rmse_tol: 0.14,
            enable_square_halftone: true,
            square_rect_thresh: 0.85,
            square_aspect_max: 1.25,
            halftone_grid_snap: true,
            halftone_cluster_filter: true,
            halftone_primitive: "native".into(),
            texture_mode: "ortho_grid".into(),
            auto_grunge_ortho: true,
            texture_area_max: 28.0,
            grid_step: 2.0,
            hole_mode: "cutout".into(),
            fg_color: "#000000".into(),
            hole_color: "#FFFFFF".into(),
            regions: Vec::new(),
        }
    }
}

impl VectorizeParams {
    pub fn from_preset(preset_id: &str, overrides: Option<&Value>) -> Self {
        let mut merged = serde_json::to_value(Self::default()).unwrap_or(Value::Null);
        if let Some(preset) = presets::preset_definitions()
            .into_iter()
            .find(|p| p.id == preset_id)
        {
            if let (Some(dst), Some(src)) = (merged.as_object_mut(), preset.params.as_object()) {
                for (k, v) in src {
                    dst.insert(k.clone(), v.clone());
                }
            }
        }
        if let Some(ov) = overrides.and_then(|v| v.as_object()) {
            if let Some(dst) = merged.as_object_mut() {
                for (k, v) in ov {
                    if k != "preset" {
                        let field = Value::Object(serde_json::Map::from_iter([(k.clone(), v.clone())]));
                        if serde_json::from_value::<Self>(field).is_ok() {
                            dst.insert(k.clone(), v.clone());
                        }
                    }
                }
            }
        }
        serde_json::from_value(merged).unwrap_or_default()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnchorPoint {
    pub x: f64,
    pub y: f64,
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub r: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LatticeStats {
    pub pitch: f64,
    pub angle_deg: f64,
    pub snapped_count: usize,
    pub avg_error_px: f64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StrategyTelemetry {
    pub active_tags: Vec<String>,
    pub precision_geom_count: usize,
    pub organic_brush_count: usize,
    pub rounded_fillet_count: usize,
    pub macro_arc_count: usize,
    pub hairline_boosted: bool,
    pub halftone_count: usize,
    pub grunge_grid_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VectorizeStats {
    pub total_anchors: usize,
    pub geom_anchors: usize,
    pub halftone_anchors: usize,
    pub grid_anchors: usize,
    pub circles: usize,
    pub squares: usize,
    pub lines: usize,
    pub curves: usize,
    pub main_paths: usize,
    pub grid_paths: usize,
    pub hole_mode: String,
    pub has_white_fill: bool,
    pub svg_kb: f64,
    pub upscale_used: i32,
    pub res_scale: f64,
    pub detected_mode: String,
    pub lattice: Option<LatticeStats>,
    pub strategy: StrategyTelemetry,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VectorizeResult {
    pub svg: String,
    pub width: u32,
    pub height: u32,
    pub anchors: Vec<AnchorPoint>,
    pub stats: VectorizeStats,
    pub elapsed_ms: f64,
}

#[derive(Debug, Clone)]
struct ContourMeta {
    area: f64,
    #[allow(dead_code)]
    perim: f64,
    cx: f64,
    cy: f64,
    #[allow(dead_code)]
    depth: usize,
    is_hole: bool,
    has_children: bool,
    parent: Option<usize>,
    circ: f64,
    thick: f64,
    solidity: f64,
    ortho_ratio: f64,
    region: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ContourProfile {
    PrecisionGeom,
    OrganicBrush,
}

/// Measure arc-length normalized curvature sign-flip rate (inflections per 100px).
/// Organic dry-brush calligraphy & ink splatter oscillate convex/concave rapidly (>=3.6 / 100px),
/// while precision geometry, rounded rectangles, serif letters & circular arcs have near-zero flips!
fn compute_contour_inflection_rate(pts: &[[f64; 2]], perim: f64, step_px: f64) -> (usize, f64) {
    let n = pts.len();
    if n < 12 || perim < step_px * 4.0 {
        return (0, 0.0);
    }
    let mut sampled: Vec<[f64; 2]> = Vec::with_capacity((perim / step_px) as usize + 2);
    sampled.push(pts[0]);
    let mut acc = 0.0;
    for i in 1..n {
        acc += dist2(pts[i - 1], pts[i]);
        if acc >= step_px {
            sampled.push(pts[i]);
            acc = 0.0;
        }
    }
    let m = sampled.len();
    if m < 6 {
        return (0, 0.0);
    }
    let mut flips = 0usize;
    let mut prev_sign = 0i8;
    for i in 0..m {
        let p0 = sampled[(i + m - 1) % m];
        let p1 = sampled[i];
        let p2 = sampled[(i + 1) % m];
        let v1 = [p1[0] - p0[0], p1[1] - p0[1]];
        let v2 = [p2[0] - p1[0], p2[1] - p1[1]];
        let cross = v1[0] * v2[1] - v1[1] * v2[0];
        let dot = v1[0] * v2[0] + v1[1] * v2[1];
        let ang_deg = cross.abs().atan2(dot).to_degrees();
        if ang_deg >= 15.0 {
            let sgn = if cross > 0.0 { 1i8 } else { -1i8 };
            if prev_sign != 0 && sgn != prev_sign {
                flips += 1;
            }
            prev_sign = sgn;
        }
    }
    let rate = (flips as f64) * 100.0 / perim.max(1.0);
    (flips, rate)
}

fn lookup_region_mode(cx: f64, cy: f64, regions: &[RegionOverride]) -> Option<String> {
    let mut mode = None;
    for r in regions {
        if r.w > 0.0 && r.h > 0.0 && cx >= r.x && cx <= r.x + r.w && cy >= r.y && cy <= r.y + r.h {
            mode = Some(r.mode.clone());
        }
    }
    mode
}

pub fn vectorize_image(img_bytes: &[u8], params: &VectorizeParams) -> Result<VectorizeResult, String> {
    vectorize_image_with_alpha_luma(img_bytes, params, false)
}

pub(crate) fn vectorize_image_with_alpha_luma(
    img_bytes: &[u8],
    params: &VectorizeParams,
    alpha_luma: bool,
) -> Result<VectorizeResult, String> {
    let wf = build_working_field_with_alpha_luma(img_bytes, params, alpha_luma)?;
    let w = wf.orig_w;
    let h = wf.orig_h;
    let max_dim = w.max(h) as f64;

    let (res_scale, linear_scale) = if params.adaptive_scale {
        (
            (max_dim / 1024.0).powf(0.78).max(0.85),
            (max_dim / 1024.0).max(0.85),
        )
    } else {
        (1.0, 1.0)
    };

    let contours = find_contours_tree(&wf.mask_up, wf.width, wf.height);
    if contours.is_empty() {
        let empty_svg = format!(
            r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}"></svg>"#
        );
        let svg_kb = round2(empty_svg.len() as f64 / 1024.0);
        return Ok(VectorizeResult {
            svg: empty_svg,
            width: w,
            height: h,
            anchors: Vec::new(),
            stats: VectorizeStats {
                total_anchors: 0,
                geom_anchors: 0,
                halftone_anchors: 0,
                grid_anchors: 0,
                circles: 0,
                squares: 0,
                lines: 0,
                curves: 0,
                main_paths: 0,
                grid_paths: 0,
                hole_mode: params.hole_mode.clone(),
                has_white_fill: false,
                svg_kb,
                upscale_used: wf.scale,
                res_scale: round2(res_scale),
                detected_mode: wf.detected_mode,
                lattice: None,
                strategy: StrategyTelemetry::default(),
            },
            elapsed_ms: 0.0,
        });
    }

    let n_cnt = contours.len();
    // Keep fine dry-brush specks & splatters intact when preserve mode or adaptive organic brush is enabled
    let eff_min_area = if params.texture_mode == "preserve"
        || (params.auto_strategy && params.strat_organic_brush && params.texture_mode != "drop")
    {
        params.min_contour_area * linear_scale.min(1.25)
    } else {
        params.min_contour_area * linear_scale * linear_scale
    };
    let eff_ht_min_r = params.halftone_min_r * linear_scale;
    let eff_ht_max_r = params.halftone_max_r * linear_scale;
    let eff_tex_max_area = params.texture_area_max * linear_scale * linear_scale;
    let eff_grid_step = params.grid_step * linear_scale;

    // Parallel subpixel projection + per-contour metadata computation
    let pad_f = wf.pad as f64;
    let scale_f = wf.scale as f64;
    let projected: Vec<Option<(Vec<[f64; 2]>, ContourMeta)>> = contours
        .par_iter()
        .map(|node| {
            if node.points.len() < 3 {
                return None;
            }
            let proj_up = project_contour_subpixel(
                &node.points,
                &wf.signed_up,
                &wf.gx,
                &wf.gy,
                wf.width,
                wf.height,
                3,
            );
            let pts: Vec<[f64; 2]> = proj_up
                .into_iter()
                .map(|p| [(p[0] - pad_f + 0.5) / scale_f, (p[1] - pad_f + 0.5) / scale_f])
                .collect();
            let (area, perim) = polygon_area_perimeter(&pts);
            if area < eff_min_area {
                return None;
            }
            let nf = pts.len() as f64;
            let cx_m = pts.iter().map(|p| p[0]).sum::<f64>() / nf;
            let cy_m = pts.iter().map(|p| p[1]).sum::<f64>() / nf;
            let circ = (4.0 * PI * area) / (perim * perim).max(1e-8);
            let thick = (2.0 * area) / perim.max(1e-8);
            let solidity = if area < 2000.0 * linear_scale * linear_scale {
                polygon_solidity(&pts, area)
            } else {
                1.0
            };
            let ortho_ratio = contour_ortho_ratio(&pts, 7.5);
            let region = lookup_region_mode(cx_m, cy_m, &params.regions);
            Some((
                pts,
                ContourMeta {
                    area,
                    perim,
                    cx: cx_m,
                    cy: cy_m,
                    depth: node.depth,
                    is_hole: node.depth % 2 == 1,
                    has_children: !node.children.is_empty(),
                    parent: node.parent,
                    circ,
                    thick,
                    solidity,
                    ortho_ratio,
                    region,
                },
            ))
        })
        .collect();

    let mut subpixel_pts: BTreeMap<usize, Vec<[f64; 2]>> = BTreeMap::new();
    let mut meta: BTreeMap<usize, ContourMeta> = BTreeMap::new();
    for (i, entry) in projected.into_iter().enumerate() {
        if let Some((pts, m)) = entry {
            subpixel_pts.insert(i, pts);
            meta.insert(i, m);
        }
    }

    let mut children_map: HashMap<usize, Vec<usize>> = HashMap::new();
    for (i, node) in contours.iter().enumerate() {
        if let Some(p) = node.parent {
            children_map.entry(p).or_default().push(i);
        }
    }

    // 1. Collect candidate halftones (circles & squares)
    let mut cand_halftones: BTreeMap<usize, HalftoneItem> = BTreeMap::new();
    if params.enable_halftone {
        for (&i, m_i) in &meta {
            let reg_str = m_i.region.as_deref().unwrap_or("");
            if m_i.has_children || reg_str == "geometry" || reg_str == "ortho_grid" || reg_str == "organic_brush" {
                continue;
            }
            let pts = &subpixel_pts[&i];
            let area = m_i.area;
            let eq_r = (area / PI).sqrt();
            let eff_ht_min_r_soft = eff_ht_min_r.min((0.72 * linear_scale).max(1.0));
            let in_r_range = if reg_str == "circle_halftone" || reg_str == "square_halftone" {
                eq_r >= 0.5 * linear_scale && eq_r <= eff_ht_max_r * 1.6
            } else {
                eq_r >= eff_ht_min_r_soft && eq_r <= eff_ht_max_r
            };
            if !in_r_range {
                continue;
            }

            let circ_thresh = if reg_str == "circle_halftone" {
                0.62
            } else {
                params.circle_circularity
            };
            let rmse_thresh = if reg_str == "circle_halftone" {
                0.24
            } else {
                params.circle_rmse_tol
            };
            let (ccx, ccy, cr, rel_rmse, rel_max) = fit_circle_kasa(pts);

            // Protect text counters (O/P/R/etc.)
            if reg_str != "circle_halftone" && reg_str != "square_halftone" {
                if let Some(p_idx) = m_i.parent {
                    if let Some(pm) = meta.get(&p_idx) {
                        let sib_count = children_map
                            .get(&p_idx)
                            .map(|v| v.iter().filter(|ch| meta.contains_key(ch)).count())
                            .unwrap_or(0);
                        if sib_count <= 2 && (area / pm.area.max(1.0)) >= 0.032 {
                            continue;
                        }
                    }
                }
            }

            let max_rad_tol = if reg_str == "circle_halftone" {
                0.32
            } else {
                (rmse_thresh * 1.15).min(0.13)
            };
            let (mut x_min, mut x_max, mut y_min, mut y_max) =
                (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
            for p in pts {
                if p[0] < x_min { x_min = p[0]; }
                if p[0] > x_max { x_max = p[0]; }
                if p[1] < y_min { y_min = p[1]; }
                if p[1] > y_max { y_max = p[1]; }
            }
            let bw = x_max - x_min;
            let bh = y_max - y_min;
            let bb_aspect = bw.max(bh) / bw.min(bh).max(1e-5);

            if reg_str != "square_halftone"
                && m_i.circ >= circ_thresh
                && rel_rmse <= rmse_thresh
                && rel_max <= max_rad_tol
                && (reg_str == "circle_halftone" || bb_aspect <= 1.16)
            {
                let mut is_sq = false;
                if params.enable_square_halftone && reg_str != "circle_halftone" && m_i.circ < 0.84 {
                    let (_, _, rw, rh, _) = min_area_rect(pts);
                    if rw > 0.0
                        && rh > 0.0
                        && (area / (rw * rh)) >= params.square_rect_thresh
                        && (rw.max(rh) / rw.min(rh)) <= params.square_aspect_max
                    {
                        is_sq = true;
                    }
                }
                if !is_sq {
                    cand_halftones.insert(
                        i,
                        HalftoneItem::Circle {
                            idx: Some(i),
                            cx: ccx,
                            cy: ccy,
                            r: cr.max(0.5),
                            is_hole: m_i.is_hole,
                            parent: m_i.parent,
                            forced: reg_str == "circle_halftone",
                        },
                    );
                    continue;
                }
            }

            if (params.enable_square_halftone || reg_str == "square_halftone")
                && reg_str != "circle_halftone"
            {
                let (rcx, rcy, rw, rh, mut r_ang) = min_area_rect(pts);
                if rw > 0.5 && rh > 0.5 {
                    let rect_ratio = area / (rw * rh);
                    let aspect = rw.max(rh) / rw.min(rh);
                    let r_thresh = if reg_str == "square_halftone" {
                        0.72
                    } else if rw.min(rh) < 7.0 * linear_scale {
                        params.square_rect_thresh.max(0.91)
                    } else {
                        params.square_rect_thresh
                    };
                    if rect_ratio >= r_thresh && aspect <= params.square_aspect_max {
                        let nearest_45 = (r_ang / 45.0).round() * 45.0;
                        if (r_ang - nearest_45).abs() <= 8.0 {
                            r_ang = nearest_45;
                        }
                        let side = if (rw - rh).abs() / rw.max(rh) < 0.12 {
                            Some(0.5 * (rw + rh))
                        } else {
                            None
                        };
                        let (rw, rh, r_ang) = math_utils::fold_rect_angle(rw, rh, r_ang);
                        cand_halftones.insert(
                            i,
                            HalftoneItem::Square {
                                idx: Some(i),
                                cx: rcx,
                                cy: rcy,
                                w: side.unwrap_or(rw),
                                h: side.unwrap_or(rh),
                                angle: r_ang,
                                is_hole: m_i.is_hole,
                                parent: m_i.parent,
                                forced: reg_str == "square_halftone",
                            },
                        );
                    }
                }
            }
        }
    }

    // 2. Estimate global halftone lattice
    let pos_circle_tuples: Vec<(f64, f64, f64)> = cand_halftones
        .values()
        .filter_map(|item| match *item {
            HalftoneItem::Circle { cx, cy, r, is_hole: false, .. } => Some((cx, cy, r)),
            _ => None,
        })
        .collect();
    let global_lat = if params.enable_halftone {
        if pos_circle_tuples.len() >= 8 {
            let centers: Vec<[f64; 2]> = pos_circle_tuples.iter().map(|&(x, y, _)| [x, y]).collect();
            estimate_lattice_params(&centers, res_scale)
        } else if cand_halftones.len() >= 8 {
            let centers: Vec<[f64; 2]> = cand_halftones.values().map(|c| c.center()).collect();
            estimate_lattice_params(&centers, res_scale)
        } else {
            None
        }
    } else {
        None
    };

    // Strict circle check when no global lattice exists
    if global_lat.is_none() && !cand_halftones.is_empty() {
        let drop_ids: Vec<usize> = cand_halftones
            .iter()
            .filter_map(|(&cid, item)| {
                if let HalftoneItem::Circle { forced: false, .. } = *item {
                    let pts_c = &subpixel_pts[&cid];
                    let m_c = &meta[&cid];
                    let (_, _, _, r_rmse_c, r_max_c) = fit_circle_kasa(pts_c);
                    if m_c.circ < 0.84 || r_rmse_c > 0.085 || r_max_c > 0.11 {
                        return Some(cid);
                    }
                }
                None
            })
            .collect();
        for cid in drop_ids {
            cand_halftones.remove(&cid);
        }
    }

    // 3. Dual-lattice concave stars
    let mut dual_star_holes: BTreeMap<usize, HalftoneItem> = BTreeMap::new();
    if let Some(ref lat) = global_lat {
        if pos_circle_tuples.len() >= 8 {
            let pitch = lat.pitch;
            let e1 = lat.e1;
            let e2 = lat.e2;
            let u0_d = (lat.u0 + 0.5).rem_euclid(1.0);
            let v0_d = (lat.v0 + 0.5).rem_euclid(1.0);
            let mut dual_cands: Vec<(usize, f64, f64, f64)> = Vec::new();

            for (&i, m_i) in &meta {
                let reg_str = m_i.region.as_deref().unwrap_or("");
                if !m_i.is_hole
                    || m_i.has_children
                    || reg_str == "geometry"
                    || reg_str == "ortho_grid"
                    || reg_str == "organic_brush"
                {
                    continue;
                }
                let pts = &subpixel_pts[&i];
                let (mut x_min, mut x_max, mut y_min, mut y_max) =
                    (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
                for p in pts {
                    if p[0] < x_min { x_min = p[0]; }
                    if p[0] > x_max { x_max = p[0]; }
                    if p[1] < y_min { y_min = p[1]; }
                    if p[1] > y_max { y_max = p[1]; }
                }
                let bw = x_max - x_min;
                let bh = y_max - y_min;
                if bw > pitch * 0.88 || bh > pitch * 0.88 || bw.max(bh) / bw.min(bh).max(1e-5) > 1.85 {
                    continue;
                }
                let u_c = (m_i.cx * e1[0] + m_i.cy * e1[1]) / pitch;
                let v_c = (m_i.cx * e2[0] + m_i.cy * e2[1]) / pitch;
                let ui = (u_c - u0_d).round() + u0_d;
                let vi = (v_c - v0_d).round() + v0_d;
                let tx = (ui * pitch) * e1[0] + (vi * pitch) * e2[0];
                let ty = (ui * pitch) * e1[1] + (vi * pitch) * e2[1];
                let shift = (tx - m_i.cx).hypot(ty - m_i.cy);
                if shift <= (3.5 * res_scale).max(pitch * 0.16) {
                    if let Some((r_star, _)) = fit_dual_concave_star(pts, tx, ty, lat, res_scale) {
                        dual_cands.push((i, tx, ty, r_star));
                    }
                }
            }

            if dual_cands.len() >= 4 {
                let dc_cloud = PointCloud2D::new(dual_cands.iter().map(|&(_, x, y, _)| [x, y]).collect());
                for &(cid, tcx, tcy, r_star) in &dual_cands {
                    let nbr_cnt = dc_cloud.count_within_radius([tcx, tcy], pitch * 1.55);
                    if nbr_cnt >= 2 {
                        dual_star_holes.insert(
                            cid,
                            HalftoneItem::ConcaveStar {
                                idx: cid,
                                cx: tcx,
                                cy: tcy,
                                r: r_star,
                                parent: meta[&cid].parent,
                            },
                        );
                        cand_halftones.remove(&cid);
                    }
                }
            }
        }
    }

    // 4. Clipped positive halftone dots
    let mut clipped_halftones: BTreeMap<usize, HalftoneItem> = BTreeMap::new();
    if let Some(ref lat) = global_lat {
        if pos_circle_tuples.len() >= 8 {
            let pos_cloud = PointCloud2D::new(pos_circle_tuples.iter().map(|&(x, y, _)| [x, y]).collect());
            let max_clip_area = PI * (eff_ht_max_r * 1.35).powi(2);
            for (&i, m_i) in &meta {
                let reg_str = m_i.region.as_deref().unwrap_or("");
                if m_i.is_hole
                    || m_i.has_children
                    || cand_halftones.contains_key(&i)
                    || reg_str == "geometry"
                    || reg_str == "ortho_grid"
                    || reg_str == "organic_brush"
                    || m_i.area > max_clip_area
                {
                    continue;
                }
                if let Some((d_clip, ccx, ccy, n_anc_c)) = fit_clipped_halftone_dot(
                    &subpixel_pts[&i],
                    lat,
                    &pos_circle_tuples,
                    &pos_cloud,
                    res_scale,
                    params.angle_snap_deg,
                ) {
                    clipped_halftones.insert(
                        i,
                        HalftoneItem::ClippedCircle {
                            idx: i,
                            path_d: d_clip,
                            cx: ccx,
                            cy: ccy,
                            anchors: n_anc_c,
                        },
                    );
                }
            }
        }
    }

    // 5. Intelligent pixel-art grunge ortho-grid detection with X/Y coherence verification
    let mut grunge_cand_ids: HashSet<usize> = HashSet::new();
    let mut grunge_cand_centers: Vec<[f64; 2]> = Vec::new();

    if params.auto_grunge_ortho && params.texture_mode == "ortho_grid" {
        for (&i, m_i) in &meta {
            let reg_str = m_i.region.as_deref().unwrap_or("");
            if dual_star_holes.contains_key(&i)
                || clipped_halftones.contains_key(&i)
                || reg_str == "geometry"
                || reg_str == "organic_brush"
                || reg_str == "circle_halftone"
                || reg_str == "square_halftone"
            {
                continue;
            }
            if m_i.is_hole {
                let p_area = m_i
                    .parent
                    .and_then(|p| meta.get(&p))
                    .map(|pm| pm.area)
                    .unwrap_or(1e9);
                let area_ratio = m_i.area / p_area.max(1.0);
                let is_small_grunge = !m_i.has_children
                    && area_ratio < 0.025
                    && m_i.area <= 750.0 * linear_scale * linear_scale
                    && m_i.thick <= 4.6 * linear_scale
                    && (m_i.solidity < 0.89 || m_i.circ < 0.72)
                    && m_i.ortho_ratio >= 0.62;

                let mut children_ok = true;
                if m_i.has_children {
                    if let Some(chs) = children_map.get(&i) {
                        for ch in chs {
                            if let Some(cm) = meta.get(ch) {
                                if cm.area > m_i.area * 0.06 || cm.has_children {
                                    children_ok = false;
                                    break;
                                }
                            }
                        }
                    }
                }
                let is_large_pixel_staircase = children_ok
                    && m_i.area > 750.0 * linear_scale * linear_scale
                    && m_i.ortho_ratio >= 0.72
                    && count_rectilinear_runs(
                        &subpixel_pts[&i],
                        9.0,
                        (eff_grid_step * 0.45).max(2.0),
                    ) >= 18;

                if is_small_grunge || is_large_pixel_staircase {
                    grunge_cand_ids.insert(i);
                    grunge_cand_centers.push([m_i.cx, m_i.cy]);
                }
            }
        }
    }

    let mut grunge_seed_ids: HashSet<usize> = HashSet::new();
    let mut grunge_seed_centers: Vec<[f64; 2]> = Vec::new();
    if grunge_cand_ids.len() >= 4 {
        let mut sorted_cands: Vec<usize> = grunge_cand_ids.iter().copied().collect();
        sorted_cands.sort_unstable();
        let cand_slices: Vec<&[[f64; 2]]> = sorted_cands
            .iter()
            .map(|cid| subpixel_pts[cid].as_slice())
            .collect();
        let (_, _, _, pre_grid_coh) = estimate_grunge_pixel_grid(&cand_slices, eff_grid_step);
        if pre_grid_coh >= 0.68 {
            grunge_seed_ids = grunge_cand_ids;
            grunge_seed_centers = grunge_cand_centers;
            for cid in &grunge_seed_ids {
                cand_halftones.remove(cid);
            }
        }
    }

    let grunge_cloud: Option<PointCloud2D> = if !grunge_seed_centers.is_empty() {
        Some(PointCloud2D::new(grunge_seed_centers))
    } else {
        None
    };

    // Absorb adjacent micro-pixel grunge holes & islands
    if let Some(ref g_cloud) = grunge_cloud {
        if params.auto_grunge_ortho && params.texture_mode == "ortho_grid" {
            let mut extra_grunge: Vec<usize> = Vec::new();
            for (&i, m_i) in &meta {
                let reg_str = m_i.region.as_deref().unwrap_or("");
                if grunge_seed_ids.contains(&i)
                    || dual_star_holes.contains_key(&i)
                    || clipped_halftones.contains_key(&i)
                    || m_i.has_children
                    || reg_str == "geometry"
                    || reg_str == "organic_brush"
                    || reg_str == "circle_halftone"
                    || reg_str == "square_halftone"
                {
                    continue;
                }
                if !m_i.is_hole && m_i.parent.map(|p| grunge_seed_ids.contains(&p)).unwrap_or(false) {
                    if m_i.ortho_ratio >= 0.45 && m_i.area <= 2000.0 * linear_scale * linear_scale {
                        extra_grunge.push(i);
                        cand_halftones.remove(&i);
                        continue;
                    }
                }
                if m_i.is_hole && m_i.area <= 220.0 * linear_scale * linear_scale && m_i.ortho_ratio >= 0.42 {
                    if let Some((d_g, _)) = g_cloud.nearest_one([m_i.cx, m_i.cy]) {
                        if d_g <= 18.0 * linear_scale {
                            extra_grunge.push(i);
                            cand_halftones.remove(&i);
                        }
                    }
                }
            }
            for idx_eg in extra_grunge {
                grunge_seed_ids.insert(idx_eg);
            }
        }
    }

    // Halftone cluster filter: recycle isolated micro-holes inside grunge regions
    if params.halftone_cluster_filter && params.texture_mode == "ortho_grid" {
        if let Some(ref g_cloud) = grunge_cloud {
            let pos_radii: Vec<f64> = cand_halftones
                .values()
                .filter_map(|c| match *c {
                    HalftoneItem::Circle { is_hole: false, r, .. } => Some(r),
                    HalftoneItem::Square { is_hole: false, w, .. } => Some(w * 0.5),
                    _ => None,
                })
                .collect();
            let pos_med_r = if pos_radii.len() >= 12 {
                Some(median_f64(&pos_radii))
            } else {
                None
            };

            let neg_cands: Vec<(usize, [f64; 2], f64, bool)> = cand_halftones
                .iter()
                .filter_map(|(&cid, c)| match *c {
                    HalftoneItem::Circle { cx, cy, r, is_hole: true, forced, .. } => {
                        Some((cid, [cx, cy], r, forced))
                    }
                    HalftoneItem::Square { cx, cy, w, is_hole: true, forced, .. } => {
                        Some((cid, [cx, cy], w * 0.5, forced))
                    }
                    _ => None,
                })
                .collect();

            let neg_cloud: Option<PointCloud2D> = if neg_cands.len() >= 4 {
                Some(PointCloud2D::new(neg_cands.iter().map(|&(_, c, _, _)| c).collect()))
            } else {
                None
            };

            let mut drop_from_ht = Vec::new();
            for &(cid, center, r_val, forced) in &neg_cands {
                if forced {
                    continue;
                }
                let d_grunge = g_cloud.nearest_one(center).map(|(d, _)| d).unwrap_or(1e9);
                if d_grunge > 32.0 * linear_scale {
                    continue;
                }
                let mut in_dense_neg_grid = false;
                if let Some(ref nc) = neg_cloud {
                    let nbr_cnt = nc.count_within_radius(center, 18.0 * linear_scale);
                    if nbr_cnt >= 5 && pos_med_r.map(|pmr| r_val >= pmr * 0.72).unwrap_or(true) {
                        in_dense_neg_grid = true;
                    }
                }
                if !in_dense_neg_grid
                    && (r_val <= 3.2 * linear_scale
                        || pos_med_r.map(|pmr| r_val < pmr * 0.85).unwrap_or(false))
                {
                    drop_from_ht.push(cid);
                    grunge_seed_ids.insert(cid);
                }
            }
            for cid in drop_from_ht {
                cand_halftones.remove(&cid);
            }
        }
    }

    // 6. Partition contours into halftone, texture_grid, or geometry (to be parallel fitted)
    let mut halftone_dots: Vec<HalftoneItem> = Vec::new();
    let mut halftone_holes: Vec<HalftoneItem> = Vec::new();
    let mut texture_pos_ids: Vec<usize> = Vec::new();
    let mut texture_neg_by_parent: BTreeMap<Option<usize>, Vec<usize>> = BTreeMap::new();
    let mut geom_todo_ids: Vec<usize> = Vec::new();

    for (&i, m_i) in &meta {
        let is_hole = m_i.is_hole;
        let parent_idx = m_i.parent;
        let reg_str = m_i.region.as_deref().unwrap_or("");

        if reg_str == "ortho_grid" && !m_i.has_children {
            if is_hole {
                texture_neg_by_parent.entry(parent_idx).or_default().push(i);
            } else {
                texture_pos_ids.push(i);
            }
            continue;
        }
        if grunge_seed_ids.contains(&i) {
            if is_hole {
                texture_neg_by_parent.entry(parent_idx).or_default().push(i);
            } else {
                texture_pos_ids.push(i);
            }
            continue;
        }
        if let Some(clipped) = clipped_halftones.remove(&i) {
            halftone_dots.push(clipped);
            continue;
        }
        if let Some(star) = dual_star_holes.remove(&i) {
            halftone_holes.push(star);
            continue;
        }
        if let Some(ht) = cand_halftones.remove(&i) {
            if is_hole {
                halftone_holes.push(ht);
            } else {
                halftone_dots.push(ht);
            }
            continue;
        }

        if !m_i.has_children
            && m_i.area <= eff_tex_max_area
            && reg_str != "geometry"
            && reg_str != "organic_brush"
        {
            let has_real_grunge = grunge_seed_ids.len() >= 4;
            let is_tiny_speck = m_i.area <= 10.0 * linear_scale * linear_scale;
            let is_rectilinear_tex = m_i.ortho_ratio >= 0.68;
            match params.texture_mode.as_str() {
                "drop" => continue,
                "ortho_grid" => {
                    if has_real_grunge && (is_rectilinear_tex || is_tiny_speck) {
                        if is_hole {
                            texture_neg_by_parent.entry(parent_idx).or_default().push(i);
                        } else {
                            texture_pos_ids.push(i);
                        }
                        continue;
                    } else if is_tiny_speck
                        && params.enable_halftone
                        && m_i.circ >= 0.72
                        && (global_lat.is_some() || pos_circle_tuples.len() >= 16)
                    {
                        let (ccx_s, ccy_s, cr_s, _, _) = fit_circle_kasa(&subpixel_pts[&i]);
                        let item = HalftoneItem::Circle {
                            idx: Some(i),
                            cx: ccx_s,
                            cy: ccy_s,
                            r: cr_s.max(0.5),
                            is_hole,
                            parent: parent_idx,
                            forced: false,
                        };
                        if is_hole { halftone_holes.push(item); } else { halftone_dots.push(item); }
                        continue;
                    }
                }
                "micro_square" => {
                    let side = m_i.area.sqrt().max(0.8);
                    let item = HalftoneItem::Square {
                        idx: Some(i),
                        cx: m_i.cx,
                        cy: m_i.cy,
                        w: side,
                        h: side,
                        angle: 0.0,
                        is_hole,
                        parent: parent_idx,
                        forced: false,
                    };
                    if is_hole { halftone_holes.push(item); } else { halftone_dots.push(item); }
                    continue;
                }
                "micro_circle" => {
                    let r = (m_i.area / PI).sqrt().max(0.5);
                    let item = HalftoneItem::Circle {
                        idx: Some(i),
                        cx: m_i.cx,
                        cy: m_i.cy,
                        r,
                        is_hole,
                        parent: parent_idx,
                        forced: false,
                    };
                    if is_hole { halftone_holes.push(item); } else { halftone_dots.push(item); }
                    continue;
                }
                _ => {}
            }
        }

        geom_todo_ids.push(i);
    }

    // 6.5 Per-contour adaptive semantic strategy classification (Unified Optimal Solver)
    // Allows a single mixed image (e.g. dry-brush calligraphy + rounded-corner concentric arcs + halftone)
    // to automatically route EVERY contour to its own mathematically optimal fitting parameters!
    let has_halftone_or_grunge = global_lat.is_some() || !grunge_seed_ids.is_empty();
    let mut contour_profiles: HashMap<usize, ContourProfile> = HashMap::with_capacity(geom_todo_ids.len());
    let mut organic_parents: HashSet<usize> = HashSet::new();

    // Pass 1: Detect primary jagged organic strokes (dry-brush calligraphy / ink splatter clouds)
    for &i in &geom_todo_ids {
        let m_i = &meta[&i];
        let reg_str = m_i.region.as_deref().unwrap_or("");
        let prof = if reg_str == "organic_brush" {
            ContourProfile::OrganicBrush
        } else if reg_str == "geometry" {
            ContourProfile::PrecisionGeom
        } else if params.auto_strategy && params.strat_organic_brush {
            let pts = &subpixel_pts[&i];
            let step_px = (3.0 * linear_scale.clamp(0.75, 1.5)).max(2.4);
            let (flips, flips_per_100) = compute_contour_inflection_rate(pts, m_i.perim, step_px);
            let is_jagged_organic = !has_halftone_or_grunge
                && m_i.perim >= 45.0 * linear_scale.min(1.5)
                && flips >= 8
                && flips_per_100 >= 4.8
                && m_i.ortho_ratio < 0.52;
            if is_jagged_organic {
                ContourProfile::OrganicBrush
            } else {
                ContourProfile::PrecisionGeom
            }
        } else {
            ContourProfile::PrecisionGeom
        };
        if prof == ContourProfile::OrganicBrush && !m_i.is_hole {
            organic_parents.insert(i);
        }
        contour_profiles.insert(i, prof);
    }

    // Pass 2: When the image genuinely contains organic brush/splatter strokes (organic_parents non-empty),
    // also route interior flying-white slits and small irregular ink fragments to OrganicBrush,
    // while keeping clean serif typography & guilloche curves on PrecisionGeom!
    if params.auto_strategy && params.strat_organic_brush && !organic_parents.is_empty() {
        for &i in &geom_todo_ids {
            if contour_profiles.get(&i) == Some(&ContourProfile::OrganicBrush) {
                continue;
            }
            let m_i = &meta[&i];
            if m_i.region.as_deref() == Some("geometry") {
                continue;
            }
            let in_organic_parent = m_i.is_hole
                && m_i.parent.map(|p| organic_parents.contains(&p)).unwrap_or(false);
            let is_fine_ink_fragment = !has_halftone_or_grunge
                && !m_i.has_children
                && m_i.area <= 900.0 * linear_scale * linear_scale
                && m_i.ortho_ratio < 0.56
                && (m_i.thick <= 3.8 * linear_scale || m_i.solidity < 0.80 || m_i.circ < 0.48);
            if in_organic_parent || is_fine_ink_fragment {
                contour_profiles.insert(i, ContourProfile::OrganicBrush);
            }
        }
    }

    // On high-res halftone/grunge badges, still filter ultra-tiny dust below linear_scale^2 so they stay crisp
    if has_halftone_or_grunge && params.texture_mode != "preserve" {
        let strict_min = params.min_contour_area * linear_scale * linear_scale;
        geom_todo_ids.retain(|&i| {
            let m_i = &meta[&i];
            m_i.area >= strict_min || m_i.region.is_some()
        });
    }

    let mut organic_params = params.clone();
    organic_params.dp_eps = params.dp_eps.min(0.52);
    organic_params.line_tol = params.line_tol.min(0.38);
    organic_params.curve_tol = params.curve_tol.min(0.40);
    organic_params.bevel_max = 0.0;
    organic_params.smooth_strength = params.smooth_strength.min(0.24);
    organic_params.angle_snap_deg = params.angle_snap_deg.min(0.8);

    // 7. Parallel geometry contour fitting via Rayon (per-contour adaptive strategy dispatch)!
    let geom_results: Vec<(usize, ContourProfile, GeomFitResult)> = geom_todo_ids
        .par_iter()
        .filter_map(|&i| {
            let pts = &subpixel_pts[&i];
            let prof = contour_profiles
                .get(&i)
                .copied()
                .unwrap_or(ContourProfile::PrecisionGeom);
            let (p_use, rs_use) = match prof {
                ContourProfile::OrganicBrush => (&organic_params, 1.0),
                ContourProfile::PrecisionGeom => (params, res_scale),
            };
            fit_geometry_contour(pts, p_use, rs_use).map(|res| (i, prof, res))
        })
        .collect();

    let mut geom_paths: HashMap<usize, GeomFitResult> = HashMap::with_capacity(geom_results.len());
    let mut precision_geom_count = 0usize;
    let mut organic_brush_count = 0usize;
    let mut rounded_fillet_count = 0usize;
    let mut macro_arc_count = 0usize;
    for (i, prof, res) in geom_results {
        match prof {
            ContourProfile::PrecisionGeom => precision_geom_count += 1,
            ContourProfile::OrganicBrush => organic_brush_count += 1,
        }
        rounded_fillet_count += res.fillet_count;
        macro_arc_count += res.arc_count;
        geom_paths.insert(i, res);
    }

    // 8. Global halftone lattice snap
    let mut lattice_info: Option<LatticeStats> = None;
    if params.halftone_grid_snap {
        let mut snap_refs: Vec<&mut HalftoneItem> = Vec::new();
        for d in &mut halftone_dots {
            if !matches!(d, HalftoneItem::ClippedCircle { .. }) {
                snap_refs.push(d);
            }
        }
        for h_item in &mut halftone_holes {
            if !matches!(h_item, HalftoneItem::ConcaveStar { .. }) {
                snap_refs.push(h_item);
            }
        }
        if snap_refs.len() >= 8 {
            lattice_info = snap_halftone_lattice(&mut snap_refs, res_scale, global_lat.as_ref());
        }
    }

    // 9. Assemble 4-layer Illustrator Scheme B SVG & stats
    let mut all_anchors: Vec<AnchorPoint> = Vec::new();
    let mut total_lines = 0usize;
    let mut total_curves = 0usize;
    let mut total_circles = 0usize;
    let mut total_squares = 0usize;
    let mut cutout_holes_by_parent: HashMap<usize, Vec<String>> = HashMap::new();

    let mut layer_halftone_holes_svg: Vec<String> = Vec::new();
    for item in &halftone_holes {
        match *item {
            HalftoneItem::ConcaveStar { cx, cy, r, parent, .. } => {
                if let Some(ref lat) = global_lat {
                    let d_star = concave_star_to_path_d(cx, cy, r, lat);
                    if !d_star.is_empty() {
                        total_curves += 4;
                        all_anchors.push(AnchorPoint {
                            x: round2(cx),
                            y: round2(cy),
                            kind: "star_hole".into(),
                            r: None,
                        });
                        if params.hole_mode == "cutout" {
                            if let Some(p_idx) = parent {
                                if geom_paths.contains_key(&p_idx) {
                                    cutout_holes_by_parent.entry(p_idx).or_default().push(d_star);
                                }
                            }
                        } else if params.hole_mode == "layer" {
                            layer_halftone_holes_svg.push(format!(r#"    <path d="{d_star}"/>"#));
                        }
                    }
                }
            }
            HalftoneItem::Circle { cx, cy, r, parent, .. } => {
                total_circles += 1;
                all_anchors.push(AnchorPoint {
                    x: round2(cx),
                    y: round2(cy),
                    kind: "circle_hole".into(),
                    r: Some(round2(r)),
                });
                if params.hole_mode == "cutout" {
                    if let Some(p_idx) = parent {
                        if geom_paths.contains_key(&p_idx) {
                            cutout_holes_by_parent
                                .entry(p_idx)
                                .or_default()
                                .push(circle_to_bezier4_d(cx, cy, r, true));
                        }
                    }
                } else if params.hole_mode == "layer" {
                    if params.halftone_primitive == "native" {
                        layer_halftone_holes_svg.push(format!(
                            r#"    <circle cx="{}" cy="{}" r="{}"/>"#,
                            fmt_num(cx),
                            fmt_num(cy),
                            fmt_num(r)
                        ));
                    } else {
                        layer_halftone_holes_svg.push(format!(
                            r#"    <path d="{}"/>"#,
                            circle_to_bezier4_d(cx, cy, r, false)
                        ));
                    }
                }
            }
            HalftoneItem::Square { cx, cy, w: sw, h: sh, angle, parent, .. } => {
                total_squares += 1;
                all_anchors.push(AnchorPoint {
                    x: round2(cx),
                    y: round2(cy),
                    kind: "square_hole".into(),
                    r: None,
                });
                let d_rect = rect_to_path_d(cx, cy, sw, sh, angle);
                if params.hole_mode == "cutout" {
                    if let Some(p_idx) = parent {
                        if geom_paths.contains_key(&p_idx) {
                            cutout_holes_by_parent.entry(p_idx).or_default().push(d_rect);
                        }
                    }
                } else if params.hole_mode == "layer" {
                    if params.halftone_primitive == "native" && angle.abs() < 0.05 {
                        let x0 = cx - sw * 0.5;
                        let y0 = cy - sh * 0.5;
                        layer_halftone_holes_svg.push(format!(
                            r#"    <rect x="{}" y="{}" width="{}" height="{}"/>"#,
                            fmt_num(x0),
                            fmt_num(y0),
                            fmt_num(sw),
                            fmt_num(sh)
                        ));
                    } else {
                        layer_halftone_holes_svg.push(format!(r#"    <path d="{d_rect}"/>"#));
                    }
                }
            }
            HalftoneItem::ClippedCircle { .. } => {}
        }
    }

    // Ortho-grid texture quantization
    let mut layer_tex_svg: Vec<String> = Vec::new();
    let mut grid_anchors_count = 0usize;

    let mut all_grunge_slices: Vec<&[[f64; 2]]> = texture_pos_ids
        .iter()
        .map(|id| subpixel_pts[id].as_slice())
        .collect();
    for neg_ids in texture_neg_by_parent.values() {
        for id in neg_ids {
            all_grunge_slices.push(subpixel_pts[id].as_slice());
        }
    }
    let (auto_grid_step, grid_ox, grid_oy, _) =
        estimate_grunge_pixel_grid(&all_grunge_slices, eff_grid_step);
    let grid_phase = (grid_ox, grid_oy);

    let pos_slices: Vec<&[[f64; 2]]> = texture_pos_ids
        .iter()
        .map(|id| subpixel_pts[id].as_slice())
        .collect();
    let (tex_pos_ds, tex_pos_anc, tex_pos_lines) =
        contours_to_ortho_grid_paths(&pos_slices, w, h, auto_grid_step, None, grid_phase);
    grid_anchors_count += tex_pos_anc.len();
    all_anchors.extend(tex_pos_anc);
    total_lines += tex_pos_lines;
    for d in tex_pos_ds {
        layer_tex_svg.push(format!(
            r#"    <path fill="{}" fill-rule="evenodd" d="{d}"/>"#,
            params.fg_color
        ));
    }

    for (p_opt, neg_ids) in &texture_neg_by_parent {
        let neg_slices: Vec<&[[f64; 2]]> = neg_ids
            .iter()
            .map(|id| subpixel_pts[id].as_slice())
            .collect();
        if params.hole_mode == "cutout" {
            if let Some(p_idx) = *p_opt {
                if geom_paths.contains_key(&p_idx) {
                    let parent_pts = subpixel_pts.get(&p_idx).map(|v| v.as_slice());
                    let (neg_ds, neg_anc, neg_lines) = contours_to_ortho_grid_paths(
                        &neg_slices,
                        w,
                        h,
                        auto_grid_step,
                        parent_pts,
                        grid_phase,
                    );
                    grid_anchors_count += neg_anc.len();
                    all_anchors.extend(neg_anc);
                    total_lines += neg_lines;
                    if !neg_ds.is_empty() {
                        cutout_holes_by_parent
                            .entry(p_idx)
                            .or_default()
                            .extend(neg_ds);
                    }
                }
            }
        } else if params.hole_mode == "layer" {
            let (neg_ds, neg_anc, neg_lines) =
                contours_to_ortho_grid_paths(&neg_slices, w, h, auto_grid_step, None, grid_phase);
            grid_anchors_count += neg_anc.len();
            all_anchors.extend(neg_anc);
            total_lines += neg_lines;
            for d in neg_ds {
                layer_tex_svg.push(format!(
                    r#"    <path fill="{}" fill-rule="evenodd" d="{d}"/>"#,
                    params.hole_color
                ));
            }
        }
    }

    // Halftone positive dots
    let mut layer_halftone_dots_svg: Vec<String> = Vec::new();
    let mut clipped_ht_anchors = 0usize;
    for item in &halftone_dots {
        match item {
            HalftoneItem::ClippedCircle { path_d, cx, cy, anchors, .. } => {
                clipped_ht_anchors += *anchors;
                total_curves += anchors.saturating_sub(1).max(1);
                all_anchors.push(AnchorPoint {
                    x: round2(*cx),
                    y: round2(*cy),
                    kind: "circle".into(),
                    r: None,
                });
                layer_halftone_dots_svg.push(format!(r#"    <path d="{path_d}"/>"#));
            }
            HalftoneItem::Circle { cx, cy, r, .. } => {
                total_circles += 1;
                all_anchors.push(AnchorPoint {
                    x: round2(*cx),
                    y: round2(*cy),
                    kind: "circle".into(),
                    r: Some(round2(*r)),
                });
                if params.halftone_primitive == "native" {
                    layer_halftone_dots_svg.push(format!(
                        r#"    <circle cx="{}" cy="{}" r="{}"/>"#,
                        fmt_num(*cx),
                        fmt_num(*cy),
                        fmt_num(*r)
                    ));
                } else {
                    layer_halftone_dots_svg.push(format!(
                        r#"    <path d="{}"/>"#,
                        circle_to_bezier4_d(*cx, *cy, *r, false)
                    ));
                }
            }
            HalftoneItem::Square { cx, cy, w: sw, h: sh, angle, .. } => {
                total_squares += 1;
                all_anchors.push(AnchorPoint {
                    x: round2(*cx),
                    y: round2(*cy),
                    kind: "square".into(),
                    r: None,
                });
                if params.halftone_primitive == "native" && angle.abs() < 0.05 {
                    let x0 = cx - sw * 0.5;
                    let y0 = cy - sh * 0.5;
                    layer_halftone_dots_svg.push(format!(
                        r#"    <rect x="{}" y="{}" width="{}" height="{}"/>"#,
                        fmt_num(x0),
                        fmt_num(y0),
                        fmt_num(*sw),
                        fmt_num(*sh)
                    ));
                } else {
                    let d_rect = rect_to_path_d(*cx, *cy, *sw, *sh, *angle);
                    layer_halftone_dots_svg.push(format!(r#"    <path d="{d_rect}"/>"#));
                }
            }
            HalftoneItem::ConcaveStar { .. } => {}
        }
    }

    // Main geometry layer with compound evenodd holes
    let mut layer_main_svg: Vec<String> = Vec::new();
    let mut geom_anchors_count = 0usize;
    for i in 0..n_cnt {
        if contours[i].depth % 2 == 1 {
            continue;
        }
        let Some(main_res) = geom_paths.get(&i) else {
            continue;
        };
        let mut sub_ds = vec![main_res.path_d.clone()];
        all_anchors.extend(main_res.anchors.iter().cloned());
        geom_anchors_count += main_res.anchor_count;
        total_lines += main_res.lines;
        total_curves += main_res.curves;

        if let Some(chs) = children_map.get(&i) {
            for &ch in chs {
                if contours[ch].depth % 2 == 1 {
                    if let Some(ch_res) = geom_paths.get(&ch) {
                        if params.hole_mode == "layer" {
                            let mut hole_d = ch_res.path_d.clone();
                            // Preserve filled islands inside the white mask.
                            if let Some(islands) = children_map.get(&ch) {
                                for island in islands {
                                    if let Some(island_res) = geom_paths.get(island) {
                                        hole_d.push(' ');
                                        hole_d.push_str(&island_res.path_d);
                                    }
                                }
                            }
                            layer_halftone_holes_svg.push(format!(
                                r#"    <path fill-rule="evenodd" d="{hole_d}"/>"#
                            ));
                        } else {
                            sub_ds.push(ch_res.path_d.clone());
                        }
                        all_anchors.extend(ch_res.anchors.iter().cloned());
                        geom_anchors_count += ch_res.anchor_count;
                        total_lines += ch_res.lines;
                        total_curves += ch_res.curves;
                    }
                }
            }
        }

        if let Some(holes) = cutout_holes_by_parent.get(&i) {
            sub_ds.extend(holes.iter().cloned());
        }

        let combined_d = sub_ds.join(" ");
        layer_main_svg.push(format!(r#"    <path fill-rule="evenodd" d="{combined_d}"/>"#));
    }

    let mut svg_lines: Vec<String> = Vec::with_capacity(
        layer_main_svg.len() + layer_halftone_dots_svg.len() + layer_halftone_holes_svg.len() + layer_tex_svg.len() + 16,
    );
    svg_lines.push(format!(
        r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">"#
    ));
    svg_lines.push(format!(
        r#"  <!-- Generated by Vectra v{} (Rust Native) | Hole Mode: {} -->"#,
        env!("CARGO_PKG_VERSION"),
        params.hole_mode
    ));
    svg_lines.push(format!(r#"  <g id="Layer_Main_Geometry" fill="{}">"#, params.fg_color));
    svg_lines.extend(layer_main_svg.iter().cloned());
    svg_lines.push("  </g>".into());
    svg_lines.push(format!(r#"  <g id="Layer_Halftone_Dots" fill="{}">"#, params.fg_color));
    svg_lines.extend(layer_halftone_dots_svg.iter().cloned());
    svg_lines.push("  </g>".into());

    if params.hole_mode == "layer" && !layer_halftone_holes_svg.is_empty() {
        svg_lines.push(format!(r#"  <g id="Layer_Halftone_Holes" fill="{}">"#, params.hole_color));
        svg_lines.extend(layer_halftone_holes_svg.iter().cloned());
        svg_lines.push("  </g>".into());
    } else {
        svg_lines.push(r#"  <g id="Layer_Halftone_Holes"></g>"#.into());
    }

    svg_lines.push(r#"  <g id="Layer_Texture_Grid">"#.into());
    svg_lines.extend(layer_tex_svg.iter().cloned());
    svg_lines.push("  </g>".into());
    svg_lines.push("</svg>".into());

    let svg_str = svg_lines.join("\n");
    let svg_upper = svg_str.to_uppercase();
    let has_white_fill = svg_upper.contains("#FFFFFF") || svg_upper.contains("#FFF");

    let halftone_anchors = (total_circles + total_squares) * 4 + clipped_ht_anchors;
    let total_anchors = geom_anchors_count + halftone_anchors + grid_anchors_count;
    let svg_kb = round2(svg_str.len() as f64 / 1024.0);
    all_anchors.truncate(6000);

    let mut active_tags: Vec<String> = Vec::new();
    let ht_total = total_circles + total_squares;
    if wf.deblurred {
        active_tags.push("低清冲击去糊".into());
    }
    if wf.hairline_boosted {
        active_tags.push(format!("低清细线防断({}×)", wf.scale));
    }
    if organic_brush_count > 0 {
        active_tags.push(format!("书法枯笔/有机({organic_brush_count})"));
    }
    if macro_arc_count > 0 {
        active_tags.push(format!("精确圆弧({macro_arc_count})"));
    }
    if rounded_fillet_count > 0 {
        active_tags.push(format!("设计圆角({rounded_fillet_count})"));
    }
    if ht_total > 0 {
        active_tags.push(format!("矢量半调({ht_total})"));
    }
    if !layer_tex_svg.is_empty() {
        active_tags.push(format!("像素做旧网格({})", layer_tex_svg.len()));
    }
    if precision_geom_count > 0 {
        active_tags.push(format!("硬边几何({precision_geom_count})"));
    }

    let strategy = StrategyTelemetry {
        active_tags,
        precision_geom_count,
        organic_brush_count,
        rounded_fillet_count,
        macro_arc_count,
        hairline_boosted: wf.hairline_boosted,
        halftone_count: ht_total,
        grunge_grid_count: layer_tex_svg.len(),
    };

    Ok(VectorizeResult {
        svg: svg_str,
        width: w,
        height: h,
        anchors: all_anchors,
        stats: VectorizeStats {
            total_anchors,
            geom_anchors: geom_anchors_count,
            halftone_anchors,
            grid_anchors: grid_anchors_count,
            circles: total_circles,
            squares: total_squares,
            lines: total_lines,
            curves: total_curves,
            main_paths: layer_main_svg.len(),
            grid_paths: layer_tex_svg.len(),
            hole_mode: params.hole_mode.clone(),
            has_white_fill,
            svg_kb,
            upscale_used: wf.scale,
            res_scale: round2(res_scale),
            detected_mode: wf.detected_mode,
            lattice: lattice_info,
            strategy,
        },
        elapsed_ms: 0.0,
    })
}
