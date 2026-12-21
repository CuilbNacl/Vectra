use crate::engine::math_utils::*;
use crate::engine::AnchorPoint;
use std::collections::HashMap;
use std::f64::consts::PI;

pub fn estimate_grunge_pixel_grid(
    contours_list: &[&[[f64; 2]]],
    default_step: f64,
) -> (f64, f64, f64, f64) {
    if contours_list.is_empty() {
        return (default_step, 0.0, 0.0, 0.0);
    }

    let mut x_edges = Vec::new();
    let mut y_edges = Vec::new();
    let mut x_weights = Vec::new();
    let mut y_weights = Vec::new();

    for pts in contours_list {
        if pts.len() < 4 {
            continue;
        }
        let approx = approx_poly_dp_closed(pts, (default_step * 0.14).max(0.6));
        let m = approx.len();
        for i in 0..m {
            let p0 = approx[i];
            let p1 = approx[(i + 1) % m];
            let dx = p1[0] - p0[0];
            let dy = p1[1] - p0[1];
            let seg = dx.hypot(dy);
            if seg < (default_step * 0.32).max(1.5) {
                continue;
            }
            let ang = dy.atan2(dx).to_degrees().abs() % 90.0;
            if ang.min(90.0 - ang) > 10.0 {
                continue;
            }
            if dx.abs() >= dy.abs() {
                y_edges.push(0.5 * (p0[1] + p1[1]));
                y_weights.push(seg.min(default_step * 4.0));
            } else {
                x_edges.push(0.5 * (p0[0] + p1[0]));
                x_weights.push(seg.min(default_step * 4.0));
            }
        }
    }

    if x_edges.len() < 12 || y_edges.len() < 12 {
        return (default_step, 0.0, 0.0, 0.0);
    }

    let sum_wx: f64 = x_weights.iter().sum();
    let sum_wy: f64 = y_weights.iter().sum();
    for w in &mut x_weights { *w /= sum_wx; }
    for w in &mut y_weights { *w /= sum_wy; }

    let alignment_score = |s: f64| -> (f64, f64, f64) {
        let mut cx_m = 0.0;
        let mut sx_m = 0.0;
        for (&x, &w) in x_edges.iter().zip(x_weights.iter()) {
            let a = 2.0 * PI * x / s;
            cx_m += w * a.cos();
            sx_m += w * a.sin();
        }
        let mut cy_m = 0.0;
        let mut sy_m = 0.0;
        for (&y, &w) in y_edges.iter().zip(y_weights.iter()) {
            let a = 2.0 * PI * y / s;
            cy_m += w * a.cos();
            sy_m += w * a.sin();
        }
        let rx = cx_m.hypot(sx_m);
        let ry = cy_m.hypot(sy_m);
        let ox = (sx_m.atan2(cx_m) / (2.0 * PI)).rem_euclid(1.0) * s;
        let oy = (sy_m.atan2(cy_m) / (2.0 * PI)).rem_euclid(1.0) * s;
        (rx.min(ry), ox, oy)
    };

    let s_min = (default_step * 0.42).max(1.5);
    let s_max = (default_step * 1.45).max(s_min + 1.0);
    let mut scored = Vec::with_capacity(220);
    let mut max_sc = 0.0f64;
    for k in 0..220 {
        let s = s_min + (s_max - s_min) * (k as f64) / 219.0;
        let (sc, ox, oy) = alignment_score(s);
        if sc > max_sc { max_sc = sc; }
        scored.push((sc, s, ox, oy));
    }
    if max_sc < 0.48 {
        return (default_step, 0.0, 0.0, max_sc);
    }

    let thresh = (max_sc * 0.92).max(0.55);
    let (mut best_score, mut best_s, mut best_ox, mut best_oy) = scored
        .iter()
        .copied()
        .filter(|t| t.0 >= thresh)
        .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
        .unwrap_or_else(|| {
            scored
                .iter()
                .copied()
                .max_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal))
                .unwrap()
        });

    let f_min = (best_s - 0.18).max(s_min);
    let f_max = best_s + 0.18;
    for k in 0..90 {
        let s = f_min + (f_max - f_min) * (k as f64) / 89.0;
        let (sc, ox, oy) = alignment_score(s);
        if sc > best_score {
            best_score = sc;
            best_s = s;
            best_ox = ox;
            best_oy = oy;
        }
    }

    if best_score < 0.52 {
        return (default_step, 0.0, 0.0, best_score);
    }
    (best_s, best_ox, best_oy, best_score)
}

#[inline]
fn point_in_polygon(pt: [f64; 2], poly: &[[f64; 2]]) -> bool {
    let n = poly.len();
    if n < 3 {
        return false;
    }
    let (px, py) = (pt[0], pt[1]);
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let (xi, yi) = (poly[i][0], poly[i][1]);
        let (xj, yj) = (poly[j][0], poly[j][1]);
        if ((yi > py) != (yj > py)) && (px < (xj - xi) * (py - yi) / (yj - yi) + xi) {
            inside = !inside;
        }
        j = i;
    }
    inside
}

/// Pure scanline even-odd polygon rasterizer onto a local grid of size (bw*sub, bh*sub)
fn rasterize_polygon_subgrid(
    pts: &[[f64; 2]],
    base_x: f64,
    base_y: f64,
    inv_step_sub: f64,
    bw: usize,
    bh: usize,
    sub: usize,
) -> Vec<u8> {
    let sw = bw * sub;
    let sh = bh * sub;
    let mut buf = vec![0u8; sw * sh];
    let n = pts.len();
    if n < 3 {
        return buf;
    }

    let scaled: Vec<[f64; 2]> = pts
        .iter()
        .map(|p| [(p[0] - base_x) * inv_step_sub, (p[1] - base_y) * inv_step_sub])
        .collect();

    let mut xs = Vec::with_capacity(16);
    for sy in 0..sh {
        let y = sy as f64 + 0.5;
        xs.clear();
        for i in 0..n {
            let p0 = scaled[i];
            let p1 = scaled[(i + 1) % n];
            if (p0[1] <= y && p1[1] > y) || (p1[1] <= y && p0[1] > y) {
                let x = p0[0] + (y - p0[1]) * (p1[0] - p0[0]) / (p1[1] - p0[1]);
                xs.push(x);
            }
        }
        if xs.len() < 2 {
            continue;
        }
        xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let row = &mut buf[sy * sw..(sy + 1) * sw];
        for pair in xs.chunks_exact(2) {
            let x0 = (pair[0].floor() as isize).clamp(0, sw as isize) as usize;
            let x1 = (pair[1].ceil() as isize).clamp(0, sw as isize) as usize;
            for x in x0..x1 {
                row[x] = 255;
            }
        }
    }
    buf
}

/// Pure Rust integer-grid boundary loop tracer (replaces Shapely unary_union)
/// Generates exact, zero-floating-point-drift orthogonal M/H/V/Z paths.
pub fn contours_to_ortho_grid_paths(
    contours_list: &[&[[f64; 2]]],
    img_w: u32,
    img_h: u32,
    grid_step: f64,
    clip_parent_pts: Option<&[[f64; 2]]>,
    phase: (f64, f64),
) -> (Vec<String>, Vec<AnchorPoint>, usize) {
    if contours_list.is_empty() {
        return (Vec::new(), Vec::new(), 0);
    }

    let step = grid_step.max(0.75);
    let ox = phase.0.rem_euclid(step);
    let oy = phase.1.rem_euclid(step);
    let gw = (((img_w as f64 - ox) / step).ceil().max(0.0) as usize) + 2;
    let gh = (((img_h as f64 - oy) / step).ceil().max(0.0) as usize) + 2;
    let mut mask = vec![false; gw * gh];

    let sub = 4usize;
    let inv_step_sub = (sub as f64) / step;
    let sub_sq = (sub * sub) as f64;

    for pts in contours_list {
        if pts.len() < 3 {
            continue;
        }
        let mut x_min = f64::INFINITY;
        let mut x_max = f64::NEG_INFINITY;
        let mut y_min = f64::INFINITY;
        let mut y_max = f64::NEG_INFINITY;
        for p in *pts {
            if p[0] < x_min { x_min = p[0]; }
            if p[0] > x_max { x_max = p[0]; }
            if p[1] < y_min { y_min = p[1]; }
            if p[1] > y_max { y_max = p[1]; }
        }
        let gx0 = (((x_min - ox) / step).floor() as isize + 1).clamp(0, (gw - 1) as isize) as usize;
        let gy0 = (((y_min - oy) / step).floor() as isize + 1).clamp(0, (gh - 1) as isize) as usize;
        let gx1 = (((x_max - ox) / step).floor() as isize + 1).clamp(0, (gw - 1) as isize) as usize;
        let gy1 = (((y_max - oy) / step).floor() as isize + 1).clamp(0, (gh - 1) as isize) as usize;
        let bw = gx1 - gx0 + 1;
        let bh = gy1 - gy0 + 1;

        let base_x = (gx0 as f64 - 1.0) * step + ox;
        let base_y = (gy0 as f64 - 1.0) * step + oy;
        let local = rasterize_polygon_subgrid(pts, base_x, base_y, inv_step_sub, bw, bh, sub);

        let mut any_occ = false;
        let sw = bw * sub;
        for cy in 0..bh {
            for cx in 0..bw {
                let mut sum = 0u32;
                for sy in 0..sub {
                    let row_off = (cy * sub + sy) * sw + cx * sub;
                    for sx in 0..sub {
                        sum += local[row_off + sx] as u32;
                    }
                }
                if (sum as f64) / sub_sq >= 115.0 {
                    mask[(gy0 + cy) * gw + (gx0 + cx)] = true;
                    any_occ = true;
                }
            }
        }

        if !any_occ {
            let cx = pts.iter().map(|p| p[0]).sum::<f64>() / pts.len() as f64;
            let cy = pts.iter().map(|p| p[1]).sum::<f64>() / pts.len() as f64;
            let cgx = (((cx - ox) / step).floor() as isize + 1).clamp(0, (gw - 1) as isize) as usize;
            let cgy = (((cy - oy) / step).floor() as isize + 1).clamp(0, (gh - 1) as isize) as usize;
            mask[cgy * gw + cgx] = true;
        }
    }

    // Safe parent clipping: keep only cells strictly inside parent contour (inset 0.08px)
    if let Some(parent_pts) = clip_parent_pts {
        if parent_pts.len() >= 3 {
            let inset = 0.08_f64.min(step * 0.15);
            for gy in 0..gh {
                for gx in 0..gw {
                    if !mask[gy * gw + gx] {
                        continue;
                    }
                    let x0 = (gx as f64 - 1.0) * step + ox;
                    let y0 = (gy as f64 - 1.0) * step + oy;
                    let x1 = x0 + step;
                    let y1 = y0 + step;
                    let inside_all = point_in_polygon([x0 + inset, y0 + inset], parent_pts)
                        && point_in_polygon([x1 - inset, y0 + inset], parent_pts)
                        && point_in_polygon([x1 - inset, y1 - inset], parent_pts)
                        && point_in_polygon([x0 + inset, y1 - inset], parent_pts);
                    if !inside_all {
                        mask[gy * gw + gx] = false;
                    }
                }
            }
        }
    }

    // Build directed boundary unit edges around occupied cells (CW for outer, CCW for holes)
    // Edge direction encoding: 0=E(+1,0), 1=S(0,+1), 2=W(-1,0), 3=N(0,-1)
    let mut adj: HashMap<(i32, i32), Vec<(i32, i32)>> = HashMap::new();
    let occupied = |x: isize, y: isize| -> bool {
        if x < 0 || y < 0 || x >= gw as isize || y >= gh as isize {
            false
        } else {
            mask[(y as usize) * gw + (x as usize)]
        }
    };

    for gy in 0..gh {
        for gx in 0..gw {
            if !mask[gy * gw + gx] {
                continue;
            }
            let x = gx as i32;
            let y = gy as i32;
            // Top edge: (x, y) -> (x+1, y)
            if !occupied(gx as isize, gy as isize - 1) {
                adj.entry((x, y)).or_default().push((x + 1, y));
            }
            // Right edge: (x+1, y) -> (x+1, y+1)
            if !occupied(gx as isize + 1, gy as isize) {
                adj.entry((x + 1, y)).or_default().push((x + 1, y + 1));
            }
            // Bottom edge: (x+1, y+1) -> (x, y+1)
            if !occupied(gx as isize, gy as isize + 1) {
                adj.entry((x + 1, y + 1)).or_default().push((x, y + 1));
            }
            // Left edge: (x, y+1) -> (x, y)
            if !occupied(gx as isize - 1, gy as isize) {
                adj.entry((x, y + 1)).or_default().push((x, y));
            }
        }
    }

    if adj.is_empty() {
        return (Vec::new(), Vec::new(), 0);
    }

    // Trace all closed orthogonal loops deterministically
    let mut keys: Vec<(i32, i32)> = adj.keys().copied().collect();
    keys.sort_unstable();

    let dir_code = |a: (i32, i32), b: (i32, i32)| -> i32 {
        match (b.0 - a.0, b.1 - a.1) {
            (1, 0) => 0,
            (0, 1) => 1,
            (-1, 0) => 2,
            (0, -1) => 3,
            _ => 0,
        }
    };

    let mut loops: Vec<Vec<(i32, i32)>> = Vec::new();
    for start in keys {
        loop {
            let next_opt = adj.get_mut(&start).and_then(|v| {
                if v.is_empty() { None } else { Some(v.remove(0)) }
            });
            let Some(mut curr) = next_opt else {
                break;
            };
            let mut prev = start;
            let mut ring = vec![start];
            while curr != start {
                ring.push(curr);
                let in_dir = dir_code(prev, curr);
                let cands = match adj.get_mut(&curr) {
                    Some(v) if !v.is_empty() => v,
                    _ => break,
                };
                // At 4-way corner vertex (2 outgoing edges), prefer right turn to keep loops simple
                let chosen_idx = if cands.len() == 1 {
                    0
                } else {
                    let prefer_dir = (in_dir + 1) & 3;
                    cands
                        .iter()
                        .position(|&nxt| dir_code(curr, nxt) == prefer_dir)
                        .unwrap_or(0)
                };
                let nxt = cands.remove(chosen_idx);
                prev = curr;
                curr = nxt;
            }
            if ring.len() >= 4 {
                loops.push(ring);
            }
        }
    }

    let mut paths_d = Vec::new();
    let mut anchors = Vec::new();
    let mut total_lines = 0usize;

    for ring in loops {
        let m = ring.len();
        let mut corners: Vec<[f64; 2]> = Vec::new();
        for i in 0..m {
            let p_prev = ring[(i + m - 1) % m];
            let p_curr = ring[i];
            let p_next = ring[(i + 1) % m];
            let dx1 = p_curr.0 - p_prev.0;
            let dy1 = p_curr.1 - p_prev.1;
            let dx2 = p_next.0 - p_curr.0;
            let dy2 = p_next.1 - p_curr.1;
            if dx1 * dy2 - dy1 * dx2 == 0 {
                continue;
            }
            corners.push([
                (p_curr.0 as f64 - 1.0) * step + ox,
                (p_curr.1 as f64 - 1.0) * step + oy,
            ]);
        }
        if corners.len() < 4 {
            continue;
        }
        let (area, _) = polygon_area_perimeter(&corners);
        if area < 0.25 {
            continue;
        }
        let mut d = format!("M{} {}", fmt_num(corners[0][0]), fmt_num(corners[0][1]));
        for i in 1..corners.len() {
            let p0 = corners[i - 1];
            let p1 = corners[i];
            if (p1[1] - p0[1]).abs() < 0.015 {
                d.push_str(&format!("H{}", fmt_num(p1[0])));
            } else if (p1[0] - p0[0]).abs() < 0.015 {
                d.push_str(&format!("V{}", fmt_num(p1[1])));
            } else {
                d.push_str(&format!("L{} {}", fmt_num(p1[0]), fmt_num(p1[1])));
            }
        }
        d.push('Z');
        for pt in &corners {
            anchors.push(AnchorPoint {
                x: round2(pt[0]),
                y: round2(pt[1]),
                kind: "grid".into(),
                r: None,
            });
        }
        total_lines += corners.len();
        paths_d.push(d);
    }

    // Group all rings into a single even-odd compound path if there are holes or keep per-loop?
    // Keeping individual loops (or combining all loops for a parent into one compound path) works cleanly with evenodd!
    // Wait: if an outer ortho loop has an inner island hole, combining all rings into one space-separated compound path
    // ensures fill-rule="evenodd" punches inner islands cleanly!
    if paths_d.len() > 1 {
        let combined = paths_d.join(" ");
        return (vec![combined], anchors, total_lines);
    }

    (paths_d, anchors, total_lines)
}
