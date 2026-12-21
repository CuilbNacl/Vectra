use crate::engine::math_utils::*;
use crate::engine::{AnchorPoint, VectorizeParams};
use std::f64::consts::PI;

#[derive(Debug, Clone)]
pub struct GeomFitResult {
    pub path_d: String,
    pub anchors: Vec<AnchorPoint>,
    pub anchor_count: usize,
    pub lines: usize,
    pub curves: usize,
    pub fillet_count: usize,
    pub arc_count: usize,
}

#[derive(Debug, Clone)]
enum SegCmd {
    Line([f64; 2]),
    Cubic([f64; 2], [f64; 2], [f64; 2]),
}

fn smooth_contour_corner_preserving(
    pts: &[[f64; 2]],
    strength: f64,
    corner_deg: f64,
    res_scale: f64,
    pts_per_px: f64,
) -> Vec<[f64; 2]> {
    let n = pts.len();
    if strength <= 0.01 || n < 10 {
        return pts.to_vec();
    }

    let k = ((3.0 * res_scale.max(0.55) * pts_per_px.clamp(1.0, 4.0)).round() as usize)
        .min(n / 5)
        .max(2);

    let mut turn_deg = vec![0.0f64; n];
    for i in 0..n {
        let p_prev = pts[(i + n - k) % n];
        let p_curr = pts[i];
        let p_next = pts[(i + k) % n];
        let v1 = [p_curr[0] - p_prev[0], p_curr[1] - p_prev[1]];
        let v2 = [p_next[0] - p_curr[0], p_next[1] - p_curr[1]];
        let n1 = v1[0].hypot(v1[1]) + 1e-8;
        let n2 = v2[0].hypot(v2[1]) + 1e-8;
        let cos_a = ((v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)).clamp(-1.0, 1.0);
        turn_deg[i] = cos_a.acos().to_degrees();
    }

    let low_t = corner_deg * 0.40;
    let high_t = corner_deg * 0.80;
    let denom = (high_t - low_t).max(5.0);
    let mut w = vec![0.0f64; n];
    let mut corner_mask = vec![false; n];
    let mut any_corner = false;
    for i in 0..n {
        w[i] = ((high_t - turn_deg[i]) / denom).clamp(0.0, 1.0);
        if turn_deg[i] >= high_t {
            corner_mask[i] = true;
            any_corner = true;
        }
    }
    if any_corner {
        for i in 0..n {
            for shift in [-2isize, -1, 1, 2] {
                let src = ((i as isize - shift).rem_euclid(n as isize)) as usize;
                if corner_mask[src] {
                    let cap = if shift.abs() == 2 { 0.15 } else { 0.0 };
                    if cap < w[i] {
                        w[i] = cap;
                    }
                }
            }
        }
    }

    let s = strength.clamp(0.0, 1.0);
    let lam = 0.42 * s;
    let mu = -0.44 * s;
    let passes = if strength < 0.7 { 2 } else { 3 };

    let mut out = pts.to_vec();
    let mut next_buf = vec![[0.0f64; 2]; n];
    for _ in 0..passes {
        for i in 0..n {
            let p_prev = out[(i + n - 1) % n];
            let p_next = out[(i + 1) % n];
            let avg_x = 0.5 * (p_prev[0] + p_next[0]);
            let avg_y = 0.5 * (p_prev[1] + p_next[1]);
            let lw = lam * w[i];
            next_buf[i] = [
                out[i][0] + lw * (avg_x - out[i][0]),
                out[i][1] + lw * (avg_y - out[i][1]),
            ];
        }
        out.copy_from_slice(&next_buf);
        for i in 0..n {
            let p_prev = out[(i + n - 1) % n];
            let p_next = out[(i + 1) % n];
            let avg_x = 0.5 * (p_prev[0] + p_next[0]);
            let avg_y = 0.5 * (p_prev[1] + p_next[1]);
            let mw = mu * w[i];
            next_buf[i] = [
                out[i][0] + mw * (avg_x - out[i][0]),
                out[i][1] + mw * (avg_y - out[i][1]),
            ];
        }
        out.copy_from_slice(&next_buf);
    }
    out
}

fn chord_length_param(pts: &[[f64; 2]]) -> Vec<f64> {
    let n = pts.len();
    let mut u = vec![0.0f64; n];
    let mut acc = 0.0;
    for i in 1..n {
        acc += dist2(pts[i - 1], pts[i]);
        u[i] = acc;
    }
    if acc > 1e-10 {
        for v in &mut u {
            *v /= acc;
        }
    }
    u
}

#[inline]
fn eval_cubic_pt(p0: [f64; 2], p1: [f64; 2], p2: [f64; 2], p3: [f64; 2], u: f64) -> [f64; 2] {
    let om = 1.0 - u;
    let b0 = om * om * om;
    let b1 = 3.0 * om * om * u;
    let b2 = 3.0 * om * u * u;
    let b3 = u * u * u;
    [
        b0 * p0[0] + b1 * p1[0] + b2 * p2[0] + b3 * p3[0],
        b0 * p0[1] + b1 * p1[1] + b2 * p2[1] + b3 * p3[1],
    ]
}

#[inline]
fn eval_cubic_d1_pt(p0: [f64; 2], p1: [f64; 2], p2: [f64; 2], p3: [f64; 2], u: f64) -> [f64; 2] {
    let om = 1.0 - u;
    let a = 3.0 * om * om;
    let b = 6.0 * om * u;
    let c = 3.0 * u * u;
    [
        a * (p1[0] - p0[0]) + b * (p2[0] - p1[0]) + c * (p3[0] - p2[0]),
        a * (p1[1] - p0[1]) + b * (p2[1] - p1[1]) + c * (p3[1] - p2[1]),
    ]
}

#[inline]
fn eval_cubic_d2_pt(p0: [f64; 2], p1: [f64; 2], p2: [f64; 2], p3: [f64; 2], u: f64) -> [f64; 2] {
    let om = 1.0 - u;
    let a = 6.0 * om;
    let b = 6.0 * u;
    [
        a * (p2[0] - 2.0 * p1[0] + p0[0]) + b * (p3[0] - 2.0 * p2[0] + p1[0]),
        a * (p2[1] - 2.0 * p1[1] + p0[1]) + b * (p3[1] - 2.0 * p2[1] + p1[1]),
    ]
}

fn generate_cubic(
    pts: &[[f64; 2]],
    u: &[f64],
    t1: [f64; 2],
    t2: [f64; 2],
) -> ([f64; 2], [f64; 2], [f64; 2], [f64; 2]) {
    let p0 = pts[0];
    let p3 = pts[pts.len() - 1];
    let mut c00 = 0.0;
    let mut c01 = 0.0;
    let mut c11 = 0.0;
    let mut x0 = 0.0;
    let mut x1 = 0.0;

    for (i, &ui) in u.iter().enumerate() {
        let om = 1.0 - ui;
        let f1 = 3.0 * om * om * ui;
        let f2 = 3.0 * om * ui * ui;
        let a1x = f1 * t1[0];
        let a1y = f1 * t1[1];
        let a2x = f2 * t2[0];
        let a2y = f2 * t2[1];
        c00 += a1x * a1x + a1y * a1y;
        c01 += a1x * a2x + a1y * a2y;
        c11 += a2x * a2x + a2y * a2y;

        let b0 = om * om * om + f1;
        let b3 = f2 + ui * ui * ui;
        let rx = pts[i][0] - (b0 * p0[0] + b3 * p3[0]);
        let ry = pts[i][1] - (b0 * p0[1] + b3 * p3[1]);
        x0 += a1x * rx + a1y * ry;
        x1 += a2x * rx + a2y * ry;
    }

    let det = c00 * c11 - c01 * c01;
    let chord = dist2(p0, p3);
    let eps = 1e-6 * chord.max(1.0);
    let (mut alpha_l, mut alpha_r) = if det.abs() > 1e-10 {
        ((c11 * x0 - c01 * x1) / det, (c00 * x1 - c01 * x0) / det)
    } else {
        (chord / 3.0, chord / 3.0)
    };

    let max_handle = chord * 0.85;
    if alpha_l < eps || alpha_r < eps || alpha_l > max_handle || alpha_r > max_handle {
        alpha_l = chord / 3.0;
        alpha_r = chord / 3.0;
    }

    (
        p0,
        [p0[0] + t1[0] * alpha_l, p0[1] + t1[1] * alpha_l],
        [p3[0] + t2[0] * alpha_r, p3[1] + t2[1] * alpha_r],
        p3,
    )
}

fn reparameterize(
    pts: &[[f64; 2]],
    u: &[f64],
    p0: [f64; 2],
    p1: [f64; 2],
    p2: [f64; 2],
    p3: [f64; 2],
) -> Vec<f64> {
    let n = pts.len();
    let mut u_new = u.to_vec();
    for i in 1..n.saturating_sub(1) {
        let ui = u[i];
        let q = eval_cubic_pt(p0, p1, p2, p3, ui);
        let q1 = eval_cubic_d1_pt(p0, p1, p2, p3, ui);
        let q2 = eval_cubic_d2_pt(p0, p1, p2, p3, ui);
        let dx = q[0] - pts[i][0];
        let dy = q[1] - pts[i][1];
        let num = dx * q1[0] + dy * q1[1];
        let den = (q1[0] * q1[0] + q1[1] * q1[1]) + (dx * q2[0] + dy * q2[1]);
        if den.abs() > 1e-10 {
            u_new[i] = (ui - num / den).clamp(0.0, 1.0);
        }
    }
    if n > 0 {
        u_new[0] = 0.0;
        u_new[n - 1] = 1.0;
    }
    u_new
}

fn max_cubic_err(
    pts: &[[f64; 2]],
    u: &[f64],
    p0: [f64; 2],
    p1: [f64; 2],
    p2: [f64; 2],
    p3: [f64; 2],
) -> (f64, usize) {
    let mut best_err = 0.0f64;
    let mut best_idx = 0usize;
    for (i, &ui) in u.iter().enumerate() {
        let q = eval_cubic_pt(p0, p1, p2, p3, ui);
        let e = dist2(q, pts[i]);
        if e > best_err {
            best_err = e;
            best_idx = i;
        }
    }
    (best_err, best_idx)
}

fn estimate_end_tangents(pts: &[[f64; 2]]) -> ([f64; 2], [f64; 2]) {
    let n = pts.len();
    let k = (n / 3).clamp(2, 10).min(n - 1);
    let mut v1 = [0.0, 0.0];
    let mut v2 = [0.0, 0.0];
    for j in 1..=k {
        let w = (k + 1 - j) as f64;
        v1[0] += w * (pts[j][0] - pts[0][0]);
        v1[1] += w * (pts[j][1] - pts[0][1]);
        v2[0] += w * (pts[n - 1 - j][0] - pts[n - 1][0]);
        v2[1] += w * (pts[n - 1 - j][1] - pts[n - 1][1]);
    }
    (unit_tangent(v1), unit_tangent(v2))
}

fn solve_single_cubic_ls(pts: &[[f64; 2]], u: &[f64]) -> Option<([f64; 2], [f64; 2])> {
    let p0 = pts[0];
    let p3 = pts[pts.len() - 1];
    let mut m00 = 0.0;
    let mut m01 = 0.0;
    let mut m11 = 0.0;
    let mut rhs0 = [0.0, 0.0];
    let mut rhs1 = [0.0, 0.0];

    for (i, &ui) in u.iter().enumerate() {
        let om = 1.0 - ui;
        let b0 = om * om * om;
        let b1 = 3.0 * om * om * ui;
        let b2 = 3.0 * om * ui * ui;
        let b3 = ui * ui * ui;
        let rx = pts[i][0] - (b0 * p0[0] + b3 * p3[0]);
        let ry = pts[i][1] - (b0 * p0[1] + b3 * p3[1]);
        m00 += b1 * b1;
        m01 += b1 * b2;
        m11 += b2 * b2;
        rhs0[0] += b1 * rx;
        rhs0[1] += b1 * ry;
        rhs1[0] += b2 * rx;
        rhs1[1] += b2 * ry;
    }

    let det = m00 * m11 - m01 * m01;
    if det.abs() <= 1e-10 {
        return None;
    }
    let c1 = [
        (m11 * rhs0[0] - m01 * rhs1[0]) / det,
        (m11 * rhs0[1] - m01 * rhs1[1]) / det,
    ];
    let c2 = [
        (m00 * rhs1[0] - m01 * rhs0[0]) / det,
        (m00 * rhs1[1] - m01 * rhs0[1]) / det,
    ];
    Some((c1, c2))
}

fn try_fit_single_cubic(
    pts: &[[f64; 2]],
    curve_tol: f64,
    req_t1: Option<[f64; 2]>,
    req_t2: Option<[f64; 2]>,
) -> Option<([f64; 2], [f64; 2], [f64; 2])> {
    if pts.len() < 4 {
        return None;
    }
    let p0 = pts[0];
    let p3 = pts[pts.len() - 1];
    let chord = dist2(p0, p3);
    let mut u = chord_length_param(pts);

    let tangents_ok = |c1: [f64; 2], c2: [f64; 2]| -> bool {
        if let Some(rt1) = req_t1 {
            let v1 = unit_tangent([c1[0] - p0[0], c1[1] - p0[1]]);
            if v1[0] * rt1[0] + v1[1] * rt1[1] < 0.94 {
                return false;
            }
        }
        if let Some(rt2) = req_t2 {
            let v2 = unit_tangent([c2[0] - p3[0], c2[1] - p3[1]]);
            if v2[0] * rt2[0] + v2[1] * rt2[1] < 0.94 {
                return false;
            }
        }
        true
    };

    let (p1, p2) = solve_single_cubic_ls(pts, &u)?;
    if dist2(p1, p0) > chord * 0.90 || dist2(p2, p3) > chord * 0.90 {
        return None;
    }
    let (err, _) = max_cubic_err(pts, &u, p0, p1, p2, p3);
    if err <= curve_tol && tangents_ok(p1, p2) {
        return Some((p1, p2, p3));
    }

    let mut best_err = err;
    let mut best_p = (p1, p2);
    for _ in 0..4 {
        u = reparameterize(pts, &u, p0, best_p.0, best_p.1, p3);
        let Some((c1, c2)) = solve_single_cubic_ls(pts, &u) else {
            break;
        };
        if dist2(c1, p0) > chord * 0.90 || dist2(c2, p3) > chord * 0.90 {
            break;
        }
        let (e, _) = max_cubic_err(pts, &u, p0, c1, c2, p3);
        if e < best_err {
            best_err = e;
            best_p = (c1, c2);
        }
        if best_err <= curve_tol && tangents_ok(best_p.0, best_p.1) {
            return Some((best_p.0, best_p.1, p3));
        }
    }
    None
}

fn fit_cubic_chain(
    pts: &[[f64; 2]],
    t1: [f64; 2],
    t2: [f64; 2],
    curve_tol: f64,
    line_tol: f64,
    depth: usize,
    enforce_t1: bool,
    enforce_t2: bool,
    allow_arc: bool,
) -> Vec<SegCmd> {
    let n = pts.len();
    if n <= 2 {
        return vec![SegCmd::Line(pts[n - 1])];
    }
    if !(enforce_t1 || enforce_t2)
        && point_to_segment_max_dist(&pts[1..n - 1], pts[0], pts[n - 1]) <= line_tol * 0.72
    {
        return vec![SegCmd::Line(pts[n - 1])];
    }

    if allow_arc && (1..=3).contains(&depth) && n >= 16 && dist2(pts[0], pts[n - 1]) >= 12.0 {
        if let Some(arc_segs) = try_fit_circular_arc(pts, pts[0], pts[n - 1], curve_tol) {
            return arc_segs;
        }
    }

    if depth == 0 {
        if let Some((c1, c2, p3)) = try_fit_single_cubic(
            pts,
            curve_tol,
            if enforce_t1 { Some(t1) } else { None },
            if enforce_t2 { Some(t2) } else { None },
        ) {
            return vec![SegCmd::Cubic(c1, c2, p3)];
        }
    }

    if depth >= 9 || n <= 4 {
        let p0 = pts[0];
        let p3 = pts[n - 1];
        let chord = dist2(p0, p3) / 3.0;
        return vec![SegCmd::Cubic(
            [p0[0] + t1[0] * chord, p0[1] + t1[1] * chord],
            [p3[0] + t2[0] * chord, p3[1] + t2[1] * chord],
            p3,
        )];
    }

    let mut u = chord_length_param(pts);
    let mut best_bez = generate_cubic(pts, &u, t1, t2);
    let (mut best_err, mut best_idx) =
        max_cubic_err(pts, &u, best_bez.0, best_bez.1, best_bez.2, best_bez.3);

    if best_err <= curve_tol {
        return vec![SegCmd::Cubic(best_bez.1, best_bez.2, best_bez.3)];
    }

    if best_err <= curve_tol * 4.5 {
        for _ in 0..4 {
            u = reparameterize(pts, &u, best_bez.0, best_bez.1, best_bez.2, best_bez.3);
            let cand = generate_cubic(pts, &u, t1, t2);
            let (err, idx) = max_cubic_err(pts, &u, cand.0, cand.1, cand.2, cand.3);
            if err < best_err {
                best_err = err;
                best_idx = idx;
                best_bez = cand;
            }
            if best_err <= curve_tol {
                return vec![SegCmd::Cubic(best_bez.1, best_bez.2, best_bez.3)];
            }
        }
    }

    let split = best_idx.clamp(1, n - 2);
    let win = (n / 16).clamp(4, 10).min(split).min(n - 1 - split).max(1);
    let t_center = unit_tangent([
        pts[split + win][0] - pts[split - win][0],
        pts[split + win][1] - pts[split - win][1],
    ]);
    let mut left = fit_cubic_chain(
        &pts[..=split],
        t1,
        [-t_center[0], -t_center[1]],
        curve_tol,
        line_tol,
        depth + 1,
        false,
        false,
        allow_arc,
    );
    let right = fit_cubic_chain(
        &pts[split..],
        t_center,
        t2,
        curve_tol,
        line_tol,
        depth + 1,
        false,
        false,
        allow_arc,
    );
    left.extend(right);
    left
}

fn try_fit_circular_arc(
    raw_chain: &[[f64; 2]],
    p_start: [f64; 2],
    p_end: [f64; 2],
    curve_tol: f64,
) -> Option<Vec<SegCmd>> {
    let n = raw_chain.len();
    if n < 7 {
        return None;
    }
    let chord = dist2(p_start, p_end);
    if chord < 4.0 {
        return None;
    }
    let (cx, cy, r, rel_rmse, rel_max) = fit_circle_kasa(raw_chain);
    if r < (chord * 0.42).max(3.5) || r > chord * 8.0 {
        return None;
    }
    let abs_max = rel_max * r;
    let abs_rmse = rel_rmse * r;
    // Large macro circular arcs (e.g., C / 3 / G / ring sectors with r >= 18px) tolerate
    // 1px raster stair-stepping at cardinal tangents when overall circularity rel_rmse <= 1.5%.
    let (max_lim, rmse_lim) = if n >= 24 && r >= 18.0 && rel_rmse <= 0.015 {
        ((curve_tol * 1.55).max(1.15), (curve_tol * 0.85).max(0.55))
    } else {
        ((curve_tol * 1.18).max(0.85), (curve_tol * 0.65).max(0.45))
    };
    if abs_max > max_lim || abs_rmse > rmse_lim {
        return None;
    }

    let d_s = ((p_start[0] - cx).hypot(p_start[1] - cy) - r).abs();
    let d_e = ((p_end[0] - cx).hypot(p_end[1] - cy) - r).abs();
    let end_tol = (curve_tol * 1.5).max(1.35);
    if d_s > end_tol || d_e > end_tol {
        return None;
    }

    let raw_angs: Vec<f64> = raw_chain
        .iter()
        .map(|p| (p[1] - cy).atan2(p[0] - cx))
        .collect();
    let angs = unwrap_angles(&raw_angs);
    let total_dth = angs[n - 1] - angs[0];
    // arc_chain_to_cubics cleanly splits any arc up to 350° into <=90° exact cubic segments
    if total_dth.abs() < 18.0_f64.to_radians() || total_dth.abs() > 350.0_f64.to_radians() {
        return None;
    }
    let sgn = if total_dth > 0.0 { 1.0 } else { -1.0 };
    let bad_steps = angs
        .windows(2)
        .filter(|w| (w[1] - w[0]) * sgn < -0.08)
        .count();
    if (bad_steps as f64) > (n as f64 * 0.08).max(2.0) {
        return None;
    }

    let mid_th = angs[0] + 0.5 * total_dth;
    let pred_mid = [cx + r * mid_th.cos(), cy + r * mid_th.sin()];
    let real_mid = raw_chain[n / 2];
    if dist2(pred_mid, real_mid) > (curve_tol * 2.2).max(r * 0.14) {
        return None;
    }

    let cubics = arc_chain_to_cubics(cx, cy, r, p_start, p_end, sgn);
    if cubics.is_empty() {
        return None;
    }
    Some(
        cubics
            .into_iter()
            .map(|(c1, c2, p3)| SegCmd::Cubic(c1, c2, p3))
            .collect(),
    )
}

/// Fit a clean circular arc (including 180° semicircular capsule end-caps and large >180° arcs)
/// possibly flanked by straight tangent edges, rounded fillets, or a secondary tangent arc.
fn try_fit_circular_arc_with_fillets(
    raw_chain: &[[f64; 2]],
    p_start: [f64; 2],
    p_end: [f64; 2],
    curve_tol: f64,
    line_tol: f64,
    angle_snap_deg: f64,
) -> Option<Vec<SegCmd>> {
    if let Some(direct) = try_fit_circular_arc(raw_chain, p_start, p_end, curve_tol) {
        return Some(direct);
    }
    let n = raw_chain.len();
    if n < 22 {
        return None;
    }

    let on_tol = (curve_tol * 1.55).max(1.15);
    let core_max_lim = (curve_tol * 1.5).max(1.1);
    let core_rmse_lim = (curve_tol * 0.82).max(0.5);

    // Search multiple sub-windows so we find both centered arcs (e.g., straight + 180° cap + straight
    // or teardrop straight + 270° arc + straight) and off-center arcs (e.g., 180° cap + 270° ring).
    const WINDOWS: [(usize, usize); 8] = [
        (15, 85),
        (24, 76),
        (32, 68),
        (8, 66),
        (34, 92),
        (12, 54),
        (46, 88),
        (20, 60),
    ];

    let mut best: Option<(usize, usize, f64, f64, f64, f64)> = None; // (lo, hi, cx, cy, r, sweep_abs)

    for &(p0, p1) in &WINDOWS {
        let c0 = (n * p0) / 100;
        let c1 = ((n * p1) / 100).min(n - 1);
        if c1 <= c0 + 8 {
            continue;
        }
        let core = &raw_chain[c0..=c1];
        let (cx, cy, r, rel_rmse, rel_max) = fit_circle_kasa(core);
        if !r.is_finite() || r < 4.5 || r > 2000.0 {
            continue;
        }
        // Small capsule end-caps (r < 14px) need tight relative fit; larger arcs tolerate 1.8%
        let rel_rmse_lim = if r < 14.0 { 0.045 } else { 0.018 };
        if rel_rmse > rel_rmse_lim || rel_max * r > core_max_lim || rel_rmse * r > core_rmse_lim {
            continue;
        }

        // Expand [lo..hi] while points stay on the circle and angle advances monotonically
        let mut lo = c0;
        while lo > 0 {
            let p = raw_chain[lo - 1];
            if ((p[0] - cx).hypot(p[1] - cy) - r).abs() <= on_tol {
                lo -= 1;
            } else {
                break;
            }
        }
        let mut hi = c1;
        while hi + 1 < n {
            let p = raw_chain[hi + 1];
            if ((p[0] - cx).hypot(p[1] - cy) - r).abs() <= on_tol {
                hi += 1;
            } else {
                break;
            }
        }
        if hi <= lo + 10 {
            continue;
        }

        // Refine circle on expanded slice
        let exp_slice = &raw_chain[lo..=hi];
        let (rcx, rcy, rr, r_rel_rmse, r_rel_max) = fit_circle_kasa(exp_slice);
        if !rr.is_finite() || rr < 4.5 || r_rel_max * rr > (on_tol * 1.15) || r_rel_rmse * rr > (core_rmse_lim * 1.15) {
            continue;
        }

        let raw_angs: Vec<f64> = exp_slice
            .iter()
            .map(|p| (p[1] - rcy).atan2(p[0] - rcx))
            .collect();
        let angs = unwrap_angles(&raw_angs);
        let sweep = (angs[angs.len() - 1] - angs[0]).abs();
        let sgn = if angs[angs.len() - 1] >= angs[0] { 1.0 } else { -1.0 };
        let bad_steps = angs
            .windows(2)
            .filter(|w| (w[1] - w[0]) * sgn < -0.10)
            .count();
        if (bad_steps as f64) > (exp_slice.len() as f64 * 0.08).max(2.0) {
            continue;
        }

        // Require substantial sweep: small caps (>=110°), medium/large arcs (>=45°)
        let min_sweep = if rr < 14.0 {
            110.0_f64.to_radians()
        } else {
            45.0_f64.to_radians()
        };
        if sweep < min_sweep || sweep > 350.0_f64.to_radians() {
            continue;
        }

        // Coverage check: either arc covers >= 32% of points (e.g. straight + 180° cap + straight),
        // or >= 55% for general arcs.
        let min_cov_pct = if sweep >= 115.0_f64.to_radians() { 26 } else { 48 };
        if (hi - lo) * 100 < n * min_cov_pct {
            continue;
        }

        let better = match best {
            None => true,
            Some((b_lo, b_hi, _, _, _, b_sw)) => {
                (hi - lo) > (b_hi - b_lo) + 4 || ((hi - lo) + 4 >= (b_hi - b_lo) && sweep > b_sw + 0.15)
            }
        };
        if better {
            best = Some((lo, hi, rcx, rcy, rr, sweep));
        }
    }

    let (mut lo, mut hi, cx, cy, r, _) = best?;

    // Snap tiny endpoint micro-stubs directly to p_start / p_end
    if lo > 0 && dist2(p_start, raw_chain[lo]) <= (curve_tol * 4.5).max(3.5) {
        if ((p_start[0] - cx).hypot(p_start[1] - cy) - r).abs() <= (on_tol * 2.4).max(2.6) {
            lo = 0;
        }
    }
    if hi + 1 < n && dist2(raw_chain[hi], p_end) <= (curve_tol * 4.5).max(3.5) {
        if ((p_end[0] - cx).hypot(p_end[1] - cy) - r).abs() <= (on_tol * 2.4).max(2.6) {
            hi = n - 1;
        }
    }

    let mut arc_p_start = if lo == 0 { p_start } else { raw_chain[lo] };
    let mut arc_p_end = if hi == n - 1 { p_end } else { raw_chain[hi] };

    // Helper: check whether a prefix/suffix chain is a straight tangent edge to circle (cx, cy, r)
    let is_straight_tangent = |slice: &[[f64; 2]], a: [f64; 2], b: [f64; 2]| -> bool {
        let ch = dist2(a, b);
        if ch < 3.5 || slice.len() < 3 {
            return false;
        }
        let max_d = point_to_segment_max_dist(slice, a, b);
        let tol = (line_tol * 1.15).max(0.75);
        if max_d > tol {
            return false;
        }
        // Reject curved arc masquerading as straight
        if slice.len() >= 6 && max_d > (tol * 0.60).max(0.38) {
            let ux = (b[0] - a[0]) / ch.max(1e-6);
            let uy = (b[1] - a[1]) / ch.max(1e-6);
            let inner = &slice[1..slice.len() - 1];
            let mean_s: f64 = inner
                .iter()
                .map(|pt| (pt[0] - a[0]) * uy - (pt[1] - a[1]) * ux)
                .sum::<f64>()
                / (inner.len() as f64);
            if mean_s.abs() >= max_d * 0.56 {
                return false;
            }
        }
        true
    };

    // Exact tangent foot on circle (cx, cy, r) from external point `ext`, closest to `hint`
    let snap_tangent_on_circle = |ext: [f64; 2], hint: [f64; 2]| -> [f64; 2] {
        let dx = ext[0] - cx;
        let dy = ext[1] - cy;
        let d = dx.hypot(dy);
        if d > r + 1.0 {
            let base = dy.atan2(dx);
            let alpha = (r / d).clamp(-1.0, 1.0).acos();
            let c1 = [cx + r * (base + alpha).cos(), cy + r * (base + alpha).sin()];
            let c2 = [cx + r * (base - alpha).cos(), cy + r * (base - alpha).sin()];
            let cand = if dist2(c1, hint) <= dist2(c2, hint) { c1 } else { c2 };
            if dist2(cand, hint) <= (line_tol * 3.5).max(3.2) {
                return cand;
            }
        }
        // Fallback: radially project hint onto circle
        let hx = hint[0] - cx;
        let hy = hint[1] - cy;
        let hl = hx.hypot(hy).max(1e-6);
        [cx + (hx / hl) * r, cy + (hy / hl) * r]
    };

    // Check if prefix/suffix is a straight tangent edge (re-indexing lo/hi to the exact tangent point
    // so curved overshoot at raw_chain[lo] never breaks straight-wall detection or causes backtracking!)
    let mut pre_is_line = false;
    if lo > 0 {
        let mut t_pt = snap_tangent_on_circle(p_start, arc_p_start);
        if angle_snap_deg > 0.0 && dist2(p_start, t_pt) >= 5.0 {
            let ang = (t_pt[1] - p_start[1]).atan2(t_pt[0] - p_start[0]).to_degrees();
            let near45 = (ang / 45.0).round() * 45.0;
            if (ang - near45).abs() <= angle_snap_deg * 1.35 {
                let rad = near45.to_radians();
                let u = [rad.cos(), rad.sin()];
                let t_proj = (cx - p_start[0]) * u[0] + (cy - p_start[1]) * u[1];
                if t_proj > 2.0 {
                    let foot = [p_start[0] + u[0] * t_proj, p_start[1] + u[1] * t_proj];
                    let radial_err = (dist2(foot, [cx, cy]) - r).abs();
                    if radial_err <= (line_tol * 1.5).max(1.3)
                        && dist2(foot, arc_p_start) <= (line_tol * 4.5).max(4.5)
                    {
                        t_pt = foot;
                    }
                }
            }
        }
        // Find index closest to t_pt within [1..=hi.saturating_sub(4)]
        let search_hi = (lo + 12).min(hi.saturating_sub(4));
        let search_lo = lo.saturating_sub(12).max(1);
        let mut best_lo = lo;
        let mut best_d = dist2(raw_chain[lo], t_pt);
        for idx in search_lo..=search_hi {
            let dd = dist2(raw_chain[idx], t_pt);
            if dd < best_d {
                best_d = dd;
                best_lo = idx;
            }
        }
        if best_d <= (line_tol * 2.5).max(2.2) && is_straight_tangent(&raw_chain[..=best_lo], p_start, t_pt) {
            lo = best_lo;
            arc_p_start = t_pt;
            pre_is_line = true;
        } else {
            let hx = arc_p_start[0] - cx;
            let hy = arc_p_start[1] - cy;
            let hl = hx.hypot(hy).max(1e-6);
            arc_p_start = [cx + (hx / hl) * r, cy + (hy / hl) * r];
        }
    }

    let mut suf_is_line = false;
    if hi + 1 < n {
        let mut t_pt = snap_tangent_on_circle(p_end, arc_p_end);
        if angle_snap_deg > 0.0 && dist2(t_pt, p_end) >= 5.0 {
            let ang = (p_end[1] - t_pt[1]).atan2(p_end[0] - t_pt[0]).to_degrees();
            let near45 = (ang / 45.0).round() * 45.0;
            if (ang - near45).abs() <= angle_snap_deg * 1.35 {
                let rad = near45.to_radians();
                let u = [rad.cos(), rad.sin()];
                let t_proj = (cx - p_end[0]) * (-u[0]) + (cy - p_end[1]) * (-u[1]);
                if t_proj > 2.0 {
                    let foot = [p_end[0] - u[0] * t_proj, p_end[1] - u[1] * t_proj];
                    let radial_err = (dist2(foot, [cx, cy]) - r).abs();
                    if radial_err <= (line_tol * 1.5).max(1.3)
                        && dist2(foot, arc_p_end) <= (line_tol * 4.5).max(4.5)
                    {
                        t_pt = foot;
                    }
                }
            }
        }
        let search_lo = hi.saturating_sub(12).max(lo + 4);
        let search_hi = (hi + 12).min(n - 2);
        let mut best_hi = hi;
        let mut best_d = dist2(raw_chain[hi], t_pt);
        for idx in search_lo..=search_hi {
            let dd = dist2(raw_chain[idx], t_pt);
            if dd < best_d {
                best_d = dd;
                best_hi = idx;
            }
        }
        if best_d <= (line_tol * 2.5).max(2.2) && is_straight_tangent(&raw_chain[best_hi..], t_pt, p_end) {
            hi = best_hi;
            arc_p_end = t_pt;
            suf_is_line = true;
        } else {
            let hx = arc_p_end[0] - cx;
            let hy = arc_p_end[1] - cy;
            let hl = hx.hypot(hy).max(1e-6);
            arc_p_end = [cx + (hx / hl) * r, cy + (hy / hl) * r];
        }
    }

    // Build exact circular Bezier segments for [lo..=hi]
    let arc_slice = &raw_chain[lo..=hi];
    let raw_angs: Vec<f64> = arc_slice
        .iter()
        .map(|p| (p[1] - cy).atan2(p[0] - cx))
        .collect();
    let angs = unwrap_angles(&raw_angs);
    let total_dth = angs[angs.len() - 1] - angs[0];
    if total_dth.abs() < 18.0_f64.to_radians() || total_dth.abs() > 350.0_f64.to_radians() {
        return None;
    }
    let sgn = if total_dth > 0.0 { 1.0 } else { -1.0 };
    let cubics = arc_chain_to_cubics(cx, cy, r, arc_p_start, arc_p_end, sgn);
    if cubics.is_empty() {
        return None;
    }
    let arc_segs: Vec<SegCmd> = cubics
        .into_iter()
        .map(|(c1, c2, p3)| SegCmd::Cubic(c1, c2, p3))
        .collect();

    let mut out: Vec<SegCmd> = Vec::new();
    if lo > 0 {
        if pre_is_line {
            out.push(SegCmd::Line(arc_p_start));
        } else {
            let mut pre = raw_chain[..=lo].to_vec();
            if let Some(first) = pre.first_mut() { *first = p_start; }
            if let Some(last) = pre.last_mut() { *last = arc_p_start; }
            if let Some(sub_arc) = try_fit_circular_arc(&pre, p_start, arc_p_start, curve_tol * 1.25) {
                out.extend(sub_arc);
            } else {
                if pre.len() >= 3 && dist2(pre[1], pre[pre.len() - 1]) > dist2(pre[0], pre[pre.len() - 1]) + 0.5 {
                    let p_end_pre = *pre.last().unwrap();
                    let d0 = dist2(pre[0], p_end_pre);
                    let mut keep = vec![pre[0]];
                    for &pt in &pre[1..pre.len() - 1] {
                        if dist2(pt, p_end_pre) <= d0 + 0.25 {
                            keep.push(pt);
                        }
                    }
                    keep.push(p_end_pre);
                    pre = keep;
                }
                let (t1, t2) = estimate_end_tangents(&pre);
                out.extend(fit_cubic_chain(&pre, t1, t2, curve_tol, line_tol, 0, false, false, true));
            }
        }
    }
    out.extend(arc_segs);
    if hi + 1 < n {
        if suf_is_line {
            out.push(SegCmd::Line(p_end));
        } else {
            let mut suf = raw_chain[hi..].to_vec();
            if let Some(first) = suf.first_mut() { *first = arc_p_end; }
            if let Some(last) = suf.last_mut() { *last = p_end; }
            if let Some(sub_arc) = try_fit_circular_arc(&suf, arc_p_end, p_end, curve_tol * 1.25) {
                out.extend(sub_arc);
            } else {
                let (t1, t2) = estimate_end_tangents(&suf);
                out.extend(fit_cubic_chain(&suf, t1, t2, curve_tol, line_tol, 0, false, false, true));
            }
        }
    }
    Some(out)
}

fn try_fit_smooth_closed_blob(
    smooth_pts: &[[f64; 2]],
    curve_tol: f64,
    w_t: usize,
) -> Option<GeomFitResult> {
    let n = smooth_pts.len();
    if n < 16 {
        return None;
    }
    let nf = n as f64;
    let mut cx = 0.0;
    let mut cy = 0.0;
    for p in smooth_pts {
        cx += p[0];
        cy += p[1];
    }
    cx /= nf;
    cy /= nf;

    let mut sxx = 0.0;
    let mut sxy = 0.0;
    let mut syy = 0.0;
    for p in smooth_pts {
        let dx = p[0] - cx;
        let dy = p[1] - cy;
        sxx += dx * dx;
        sxy += dx * dy;
        syy += dy * dy;
    }
    let (mut u_min, u_maj) = symmetric_2x2_eigvecs(sxx / nf, sxy / nf, syy / nf);
    if u_maj[0] * u_min[1] - u_maj[1] * u_min[0] < 0.0 {
        u_min = [-u_min[0], -u_min[1]];
    }

    let mut argmax_maj = 0usize;
    let mut argmin_maj = 0usize;
    let mut argmax_min = 0usize;
    let mut argmin_min = 0usize;
    let mut max_maj = f64::NEG_INFINITY;
    let mut min_maj = f64::INFINITY;
    let mut max_min = f64::NEG_INFINITY;
    let mut min_min = f64::INFINITY;
    for (i, p) in smooth_pts.iter().enumerate() {
        let dx = p[0] - cx;
        let dy = p[1] - cy;
        let pm = dx * u_maj[0] + dy * u_maj[1];
        let pn = dx * u_min[0] + dy * u_min[1];
        if pm > max_maj { max_maj = pm; argmax_maj = i; }
        if pm < min_maj { min_maj = pm; argmin_maj = i; }
        if pn > max_min { max_min = pn; argmax_min = i; }
        if pn < min_min { min_min = pn; argmin_min = i; }
    }

    let wt = w_t.min(n / 10).max(2);

    let fit_extrema = |ext_list: &[usize], tol_use: f64| -> Option<GeomFitResult> {
        let k_cnt = ext_list.len();
        if k_cnt < 2 {
            return None;
        }
        for k in 0..k_cnt {
            let gap = (ext_list[(k + 1) % k_cnt] + n - ext_list[k]) % n;
            if gap < 3 {
                return None;
            }
        }
        let tangents: Vec<[f64; 2]> = ext_list
            .iter()
            .map(|&idx| {
                let p_f = smooth_pts[(idx + wt) % n];
                let p_b = smooth_pts[(idx + n - wt) % n];
                unit_tangent([p_f[0] - p_b[0], p_f[1] - p_b[1]])
            })
            .collect();

        let mut cubics: Vec<([f64; 2], [f64; 2], [f64; 2])> = Vec::with_capacity(k_cnt);
        for k in 0..k_cnt {
            let i0 = ext_list[k];
            let i1 = ext_list[(k + 1) % k_cnt];
            let seg = slice_cyclic(smooth_pts, i0, i1);
            if seg.len() < 4 {
                return None;
            }
            let t1 = tangents[k];
            let t2_next = tangents[(k + 1) % k_cnt];
            let t2 = [-t2_next[0], -t2_next[1]];
            let mut u = chord_length_param(&seg);
            let mut best_bez = generate_cubic(&seg, &u, t1, t2);
            let (mut best_err, _) =
                max_cubic_err(&seg, &u, best_bez.0, best_bez.1, best_bez.2, best_bez.3);
            for _ in 0..4 {
                if best_err <= tol_use {
                    break;
                }
                u = reparameterize(&seg, &u, best_bez.0, best_bez.1, best_bez.2, best_bez.3);
                let cand = generate_cubic(&seg, &u, t1, t2);
                let (err, _) = max_cubic_err(&seg, &u, cand.0, cand.1, cand.2, cand.3);
                if err < best_err {
                    best_err = err;
                    best_bez = cand;
                }
            }
            if best_err > tol_use {
                return None;
            }
            cubics.push((best_bez.1, best_bez.2, best_bez.3));
        }

        let start_pt = smooth_pts[ext_list[0]];
        let mut path_d = format!("M{} {}", fmt_num(start_pt[0]), fmt_num(start_pt[1]));
        let mut anchors = vec![AnchorPoint {
            x: round2(start_pt[0]),
            y: round2(start_pt[1]),
            kind: "smooth".into(),
            r: None,
        }];
        for (k, &(c1, c2, p3)) in cubics.iter().enumerate() {
            path_d.push_str(&format!(
                "C{} {} {} {} {} {}",
                fmt_num(c1[0]), fmt_num(c1[1]),
                fmt_num(c2[0]), fmt_num(c2[1]),
                fmt_num(p3[0]), fmt_num(p3[1]),
            ));
            if k < k_cnt - 1 {
                anchors.push(AnchorPoint {
                    x: round2(p3[0]),
                    y: round2(p3[1]),
                    kind: "smooth".into(),
                    r: None,
                });
            }
        }
        path_d.push('Z');
        Some(GeomFitResult {
            path_d,
            anchors,
            anchor_count: k_cnt,
            lines: 0,
            curves: k_cnt,
            fillet_count: 0,
            arc_count: 0,
        })
    };

    let mut ext2 = vec![argmax_maj, argmin_maj];
    ext2.sort_unstable();
    ext2.dedup();
    if ext2.len() == 2 {
        if let Some(fit2) = fit_extrema(&ext2, curve_tol * 1.15) {
            return Some(fit2);
        }
    }

    let mut ext4 = vec![argmax_maj, argmax_min, argmin_maj, argmin_min];
    ext4.sort_unstable();
    ext4.dedup();
    if ext4.len() == 4 {
        return fit_extrema(&ext4, curve_tol);
    }
    None
}

fn slice_cyclic(pts: &[[f64; 2]], idx_a: usize, idx_b: usize) -> Vec<[f64; 2]> {
    if idx_b > idx_a {
        pts[idx_a..=idx_b].to_vec()
    } else {
        let mut out = Vec::with_capacity(pts.len() - idx_a + idx_b + 1);
        out.extend_from_slice(&pts[idx_a..]);
        out.extend_from_slice(&pts[..=idx_b]);
        out
    }
}

/// Detect whether a short corner span between two straight edges is a real designed
/// circular fillet (圆角) rather than a 1px anti-aliasing corner bevel.
fn is_real_rounded_fillet(
    span_bev: &[[f64; 2]],
    p_b: [f64; 2],
    p_c: [f64; 2],
    inter: [f64; 2],
    local_scale: f64,
) -> bool {
    if span_bev.len() < 4 {
        return false;
    }
    let chord = dist2(p_b, p_c);
    if chord < 2.2 {
        return false;
    }
    let min_gap = span_bev
        .iter()
        .map(|&p| dist2(p, inter))
        .fold(f64::INFINITY, f64::min);
    let sagitta = point_to_segment_max_dist(span_bev, p_b, p_c);
    let scale_cap = local_scale.clamp(0.75, 1.25);

    // 1. Large visible corner gap (>2.1px from sharp intersection) is always a real fillet/chamfer
    if min_gap >= 2.1 * scale_cap && sagitta >= 0.35 {
        return true;
    }
    // 2. Smooth circular arc bulge (90° fillet has sagitta ≈ 0.207 * chord) with >=1.35px gap
    if span_bev.len() >= 5
        && min_gap >= 1.35 * scale_cap
        && sagitta >= (chord * 0.08).max(0.42)
    {
        return true;
    }
    false
}

pub fn fit_geometry_contour(
    raw_pts: &[[f64; 2]],
    params: &VectorizeParams,
    res_scale: f64,
) -> Option<GeomFitResult> {
    let n_raw = raw_pts.len();
    if n_raw < 3 {
        return None;
    }

    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for p in raw_pts {
        if p[0] < min_x { min_x = p[0]; }
        if p[0] > max_x { max_x = p[0]; }
        if p[1] < min_y { min_y = p[1]; }
        if p[1] > max_y { max_y = p[1]; }
    }
    let bw_all = max_x - min_x;
    let bh_all = max_y - min_y;
    let diag_all = bw_all.hypot(bh_all);
    let local_scale = res_scale.min((diag_all / 135.0).max(0.48));

    let avg_step = if n_raw > 1 {
        let mut s = 0.0;
        for w in raw_pts.windows(2) {
            s += dist2(w[0], w[1]);
        }
        s / ((n_raw - 1) as f64)
    } else {
        1.0
    };
    let pts_per_px = 1.0 / avg_step.max(0.12);

    let eff_dp = params.dp_eps * local_scale;
    let eff_line_tol = params.line_tol * local_scale;
    let eff_curve_tol = params.curve_tol * local_scale;
    let eff_bevel_max = (params.bevel_max * local_scale).min((diag_all * 0.075).max(1.2));
    let eff_min_line_len = params.min_line_len * local_scale;

    // 0. Pure circle primitive priority fit
    let (area_r, perim_r) = polygon_area_perimeter(raw_pts);
    let circ_r = (4.0 * PI * area_r) / (perim_r * perim_r).max(1e-8);
    if circ_r >= 0.88 && n_raw >= 16 {
        let (ccx, ccy, cr, rel_rmse, rel_max) = fit_circle_kasa(raw_pts);
        let asp_r = bw_all.max(bh_all) / bw_all.min(bh_all).max(1e-5);
        if cr >= 4.5 * (res_scale * 0.85).max(1.0)
            && rel_rmse <= 0.038
            && rel_max <= 0.085
            && asp_r <= 1.09
        {
            let d_circ = circle_to_bezier4_d(ccx, ccy, cr, false);
            let anc_c = vec![
                AnchorPoint { x: round2(ccx + cr), y: round2(ccy), kind: "smooth".into(), r: None },
                AnchorPoint { x: round2(ccx), y: round2(ccy + cr), kind: "smooth".into(), r: None },
                AnchorPoint { x: round2(ccx - cr), y: round2(ccy), kind: "smooth".into(), r: None },
                AnchorPoint { x: round2(ccx), y: round2(ccy - cr), kind: "smooth".into(), r: None },
            ];
            return Some(GeomFitResult {
                path_d: d_circ,
                anchors: anc_c,
                anchor_count: 4,
                lines: 0,
                curves: 4,
                fillet_count: 0,
                arc_count: 1,
            });
        }
    }

    // 0.5 Pure capsule / stadium (pill) primitive priority fit (e.g., '-', rounded bars, pills)
    if params.strat_precision_arc && n_raw >= 16 {
        let sol_cap = polygon_solidity(raw_pts, area_r);
        if sol_cap >= 0.94 {
            let (mcx, mcy, rw_c, rh_c, mut ang_c) = min_area_rect(raw_pts);
            let major = rw_c.max(rh_c);
            let minor = rw_c.min(rh_c);
            let r_cap = minor * 0.5;
            if minor >= 5.0 && major >= minor * 1.18 {
                if rh_c > rw_c {
                    ang_c += 90.0;
                }
                if params.angle_snap_deg > 0.0 {
                    let near45 = (ang_c / 45.0).round() * 45.0;
                    if (ang_c - near45).abs() <= params.angle_snap_deg.max(2.0) {
                        ang_c = near45;
                    }
                }
                let rad = ang_c.to_radians();
                let u = [rad.cos(), rad.sin()];
                let v = [-u[1], u[0]];
                let half_s = ((major - minor) * 0.5).max(0.5);
                let mut max_err = 0.0f64;
                let mut sum_sq = 0.0f64;
                for &p in raw_pts {
                    let dx = p[0] - mcx;
                    let dy = p[1] - mcy;
                    let pu = dx * u[0] + dy * u[1];
                    let pv = dx * v[0] + dy * v[1];
                    let cu = pu.clamp(-half_s, half_s);
                    let dist_axis = (pu - cu).hypot(pv);
                    let err = (dist_axis - r_cap).abs();
                    if err > max_err { max_err = err; }
                    sum_sq += err * err;
                }
                let rmse = (sum_sq / (n_raw as f64)).sqrt();
                let max_lim = (eff_curve_tol * 1.85).max(1.15);
                let rmse_lim = (eff_curve_tol * 0.85).max(0.52);
                if max_err <= max_lim && rmse <= rmse_lim {
                    let k = 0.5522847498307936 * r_cap;
                    let pt = |au: f64, av: f64| -> [f64; 2] {
                        [mcx + au * u[0] + av * v[0], mcy + au * u[1] + av * v[1]]
                    };
                    let p0 = pt(-half_s, -r_cap);
                    let p1 = pt(half_s, -r_cap);
                    let p2 = pt(half_s + r_cap, 0.0);
                    let p3 = pt(half_s, r_cap);
                    let p4 = pt(-half_s, r_cap);
                    let p5 = pt(-half_s - r_cap, 0.0);
                    let line_cmd = |from: [f64; 2], to: [f64; 2]| -> String {
                        if (to[1] - from[1]).abs() < 0.025 {
                            format!("H{}", fmt_num(to[0]))
                        } else if (to[0] - from[0]).abs() < 0.025 {
                            format!("V{}", fmt_num(to[1]))
                        } else {
                            format!("L{} {}", fmt_num(to[0]), fmt_num(to[1]))
                        }
                    };
                    let c_cmd = |c1: [f64; 2], c2: [f64; 2], p_end: [f64; 2]| -> String {
                        format!(
                            "C{} {} {} {} {} {}",
                            fmt_num(c1[0]), fmt_num(c1[1]),
                            fmt_num(c2[0]), fmt_num(c2[1]),
                            fmt_num(p_end[0]), fmt_num(p_end[1])
                        )
                    };
                    let mut path_d = format!("M{} {}", fmt_num(p0[0]), fmt_num(p0[1]));
                    path_d.push_str(&line_cmd(p0, p1));
                    path_d.push_str(&c_cmd(pt(half_s + k, -r_cap), pt(half_s + r_cap, -k), p2));
                    path_d.push_str(&c_cmd(pt(half_s + r_cap, k), pt(half_s + k, r_cap), p3));
                    path_d.push_str(&line_cmd(p3, p4));
                    path_d.push_str(&c_cmd(pt(-half_s - k, r_cap), pt(-half_s - r_cap, k), p5));
                    path_d.push_str(&c_cmd(pt(-half_s - r_cap, -k), pt(-half_s - k, -r_cap), p0));
                    path_d.push('Z');
                    let anchors = [p0, p1, p2, p3, p4, p5]
                        .into_iter()
                        .map(|a| AnchorPoint {
                            x: round2(a[0]),
                            y: round2(a[1]),
                            kind: "smooth".into(),
                            r: None,
                        })
                        .collect();
                    return Some(GeomFitResult {
                        path_d,
                        anchors,
                        anchor_count: 6,
                        lines: 2,
                        curves: 4,
                        fillet_count: 0,
                        arc_count: 2,
                    });
                }
            }
        }
    }

    // 1. Arc-length normalized corner-preserving Taubin smoothing
    let smooth_pts = smooth_contour_corner_preserving(
        raw_pts,
        params.smooth_strength,
        params.corner_angle_deg,
        local_scale,
        pts_per_px,
    );

    // 1.5 Smooth closed blob (droplet / oval) priority fit
    if circ_r >= 0.78 && n_raw >= 16 && (diag_all <= 52.0 * res_scale || circ_r >= 0.88) {
        let sol_r = polygon_solidity(raw_pts, area_r);
        if sol_r >= 0.915 {
            let (_, _, rw_r, rh_r, _) = min_area_rect(raw_pts);
            let rr_r = area_r / (rw_r * rh_r).max(1e-6);
            if rr_r < 0.865 {
                let w_blob = ((1.6 * local_scale.min(1.2).max(0.55) * pts_per_px.clamp(1.0, 4.0)).round() as usize)
                    .min(smooth_pts.len() / 10)
                    .max(2);
                let mut blob_tol = (eff_curve_tol * 1.18).max(0.42 * res_scale.min(1.0));
                if sol_r >= 0.945 && circ_r >= 0.82 && diag_all <= 26.0 * res_scale.max(1.0) {
                    blob_tol = blob_tol.max((0.66 * res_scale.max(1.0)).min(diag_all * 0.042));
                }
                if let Some(blob_fit) = try_fit_smooth_closed_blob(&smooth_pts, blob_tol, w_blob) {
                    return Some(blob_fit);
                }
            }
        }
    }

    // 2 & 3. Candidate corner extraction via Douglas-Peucker with exact ascending contour indices
    let (mut poly, mut raw_idx) = approx_poly_dp_closed_with_indices(&smooth_pts, eff_dp);
    if poly.len() < 3 {
        let (p2, i2) = approx_poly_dp_closed_with_indices(&smooth_pts, eff_dp * 0.45);
        poly = p2;
        raw_idx = i2;
    }
    if poly.len() < 3 {
        return None;
    }

    // 4. Pass A: Global multi-step collinear line merge
    let mut changed = true;
    let mut guard = 0usize;
    while changed && poly.len() > 3 && guard < 20 {
        changed = false;
        guard += 1;
        let mut i = 0usize;
        while i < poly.len() && poly.len() > 3 {
            let m_cur = poly.len();
            let prev_i = (i + m_cur - 1) % m_cur;
            let p_prev = poly[prev_i];
            let mut merged_now = false;
            for skip in [3usize, 2, 1] {
                if m_cur < 3 + skip {
                    continue;
                }
                let after_i = (i + skip) % m_cur;
                if after_i == prev_i {
                    continue;
                }
                let p_after = poly[after_i];
                let span = slice_cyclic(&smooth_pts, raw_idx[prev_i], raw_idx[after_i]);
                let chord_len = dist2(p_prev, p_after);
                if chord_len < 1e-4 || span.len() >= ((smooth_pts.len() as f64) * 0.48) as usize {
                    continue;
                }
                let tol_m = (eff_line_tol * 1.02).max((eff_line_tol * 1.45).min(chord_len * 0.0055));
                if point_to_segment_max_dist(&span, p_prev, p_after) <= tol_m {
                    let mut rm_indices: Vec<usize> = (0..skip).map(|s| (i + s) % m_cur).collect();
                    rm_indices.sort_unstable_by(|a, b| b.cmp(a));
                    for rm in rm_indices {
                        poly.remove(rm);
                        raw_idx.remove(rm);
                    }
                    changed = true;
                    merged_now = true;
                    break;
                }
            }
            if !merged_now {
                i += 1;
            }
        }
    }

    // 5. Pass B: 1~2 segment anti-aliased Micro-Bevel Collapse + Real Rounded Fillet Pinning
    let mut pinned_fillet_pairs: Vec<(usize, usize)> = Vec::new();
    if poly.len() > 4 {
        let mut b_changed = true;
        let mut b_guard = 0usize;
        while b_changed && poly.len() > 4 && b_guard < 12 {
            b_changed = false;
            b_guard += 1;
            let mut i = 0usize;
            while i < poly.len() && poly.len() > 4 {
                let m_cur = poly.len();
                let i_prev = (i + m_cur - 1) % m_cur;
                let p_a = poly[i_prev];
                let p_b = poly[i];
                let l_prev = dist2(p_a, p_b);
                let mut collapsed = false;

                for n_bev in [2usize, 1] {
                    if m_cur < 3 + n_bev {
                        continue;
                    }
                    let i_c = (i + n_bev) % m_cur;
                    let i_d = (i + n_bev + 1) % m_cur;
                    if i_d == i_prev || i_c == i_prev {
                        continue;
                    }
                    let p_c = poly[i_c];
                    let p_d = poly[i_d];
                    let mut bev_len = 0.0;
                    for s in 0..n_bev {
                        bev_len += dist2(poly[(i + s) % m_cur], poly[(i + s + 1) % m_cur]);
                    }
                    let l_next = dist2(p_c, p_d);
                    let min_side = (2.6 * local_scale).max(bev_len * 1.45);
                    if eff_bevel_max > 0.5 && bev_len <= eff_bevel_max && l_prev >= min_side && l_next >= min_side {
                        let v1 = unit_tangent([p_b[0] - p_a[0], p_b[1] - p_a[1]]);
                        let v2 = unit_tangent([p_d[0] - p_c[0], p_d[1] - p_c[1]]);
                        let overall_turn = (v1[0] * v2[0] + v1[1] * v2[1]).clamp(-1.0, 1.0).acos().to_degrees();
                        if (24.0..=142.0).contains(&overall_turn) {
                            let span_bev = slice_cyclic(&smooth_pts, raw_idx[i], raw_idx[i_c]);
                            if point_to_segment_max_dist(&span_bev, p_b, p_c)
                                > (eff_bevel_max * 0.65).max(2.0 * local_scale)
                            {
                                continue;
                            }
                            let span_prev = slice_cyclic(&smooth_pts, raw_idx[i_prev], raw_idx[i]);
                            let span_next = slice_cyclic(&smooth_pts, raw_idx[i_c], raw_idx[i_d]);
                            if point_to_segment_max_dist(&span_prev, p_a, p_b) <= eff_line_tol * 1.35
                                && point_to_segment_max_dist(&span_next, p_c, p_d) <= eff_line_tol * 1.35
                            {
                                let (c1, d1) = fit_line_pca(&span_prev, p_a, p_b);
                                let (c2, d2) = fit_line_pca(&span_next, p_c, p_d);
                                let mid_bevel = [0.5 * (p_b[0] + p_c[0]), 0.5 * (p_b[1] + p_c[1])];
                                if let Some(inter) = line_intersection(c1, d1, c2, d2) {
                                    if dist2(inter, mid_bevel) <= eff_bevel_max * 0.92
                                        && !(params.strat_rounded_fillet
                                            && is_real_rounded_fillet(&span_bev, p_b, p_c, inter, local_scale))
                                    {
                                        poly[i] = inter;
                                        // Update raw_idx[i] to the bevel midpoint closest to inter so adjacent spans don't backtrack
                                        let n_sm_b = smooth_pts.len();
                                        let r_a = raw_idx[i];
                                        let r_b = raw_idx[i_c];
                                        let span_steps = (r_b + n_sm_b - r_a) % n_sm_b;
                                        let mut best_r = r_a;
                                        let mut best_d = f64::INFINITY;
                                        for st in 0..=span_steps {
                                            let cand_r = (r_a + st) % n_sm_b;
                                            let dd = dist2(smooth_pts[cand_r], inter);
                                            if dd < best_d {
                                                best_d = dd;
                                                best_r = cand_r;
                                            }
                                        }
                                        raw_idx[i] = best_r;
                                        let mut rm_list: Vec<usize> = (1..=n_bev).map(|s| (i + s) % m_cur).collect();
                                        rm_list.sort_unstable_by(|a, b| b.cmp(a));
                                        for rm in rm_list {
                                            poly.remove(rm);
                                            raw_idx.remove(rm);
                                        }
                                        b_changed = true;
                                        collapsed = true;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
                if !collapsed {
                    i += 1;
                }
            }
        }
    }

    // 5.4 Pass B.4: Detect 180° semicircular capsule arm end-caps (two anti-parallel straight walls
    // bridged by a semicircle, e.g., '+' arms, rounded stroke tips, pill branches) BEFORE Pass B.5
    // so Pass B.5 never steals half of a semicircle and Pass C never stamps false corners on the cap!
    let mut pinned_cap_pairs: Vec<(usize, usize, f64, f64, f64)> = Vec::new(); // (i_start, i_end, cx, cy, r)
    let mut used_b5 = vec![false; poly.len()];
    if (params.strat_rounded_fillet || params.strat_precision_arc) && poly.len() >= 5 {
        let m_cur = poly.len();
        let max_cap_r = (42.0 * local_scale).min((diag_all * 0.36).max(14.0));
        let prev_tol = (eff_line_tol * 1.25).max(0.75);
        for i in 0..m_cur {
            if used_b5[i] {
                continue;
            }
            let i_prev = (i + m_cur - 1) % m_cur;
            let p_a = poly[i_prev];
            let p_b = poly[i];
            let l_prev = dist2(p_a, p_b);
            if l_prev < (4.2 * local_scale).max(4.0) {
                continue;
            }
            let span_prev = slice_cyclic(&smooth_pts, raw_idx[i_prev], raw_idx[i]);
            if point_to_segment_max_dist(&span_prev, p_a, p_b) > prev_tol {
                continue;
            }
            let v1 = unit_tangent([p_b[0] - p_a[0], p_b[1] - p_a[1]]);

            for n_seg in 1..=8usize {
                if m_cur < 3 + n_seg {
                    continue;
                }
                let i_c = (i + n_seg) % m_cur;
                let i_d = (i + n_seg + 1) % m_cur;
                if i_c == i_prev || i_d == i_prev || used_b5[i_c] {
                    continue;
                }
                let p_c = poly[i_c];
                let p_d = poly[i_d];
                let l_next = dist2(p_c, p_d);
                if l_next < (4.2 * local_scale).max(4.0) {
                    continue;
                }
                let v2 = unit_tangent([p_d[0] - p_c[0], p_d[1] - p_c[1]]);
                let overall_turn = (v1[0] * v2[0] + v1[1] * v2[1]).clamp(-1.0, 1.0).acos().to_degrees();
                if overall_turn < 155.0 {
                    continue;
                }
                let span_next = slice_cyclic(&smooth_pts, raw_idx[i_c], raw_idx[i_d]);
                if point_to_segment_max_dist(&span_next, p_c, p_d) > prev_tol {
                    continue;
                }
                let span_arc = slice_cyclic(&smooth_pts, raw_idx[i], raw_idx[i_c]);
                if span_arc.len() < 8 {
                    continue;
                }
                let (cx, cy, r, rel_rmse, rel_max) = fit_circle_kasa(&span_arc);
                if !r.is_finite()
                    || r < 3.5
                    || r > max_cap_r
                    || rel_rmse > 0.068
                    || rel_max * r > (eff_curve_tol * 2.15).max(1.35)
                {
                    continue;
                }
                let raw_angs: Vec<f64> = span_arc
                    .iter()
                    .map(|p| (p[1] - cy).atan2(p[0] - cx))
                    .collect();
                let angs = unwrap_angles(&raw_angs);
                let sweep = (angs[angs.len() - 1] - angs[0]).abs();
                if sweep < 115.0_f64.to_radians() || sweep > 235.0_f64.to_radians() {
                    continue;
                }
                let sgn = if angs[angs.len() - 1] >= angs[0] { 1.0 } else { -1.0 };
                let bad_steps = angs
                    .windows(2)
                    .filter(|w| (w[1] - w[0]) * sgn < -0.14)
                    .count();
                if (bad_steps as f64) > (span_arc.len() as f64 * 0.12).max(2.0) {
                    continue;
                }

                // Check that circle center sits symmetrically between the two anti-parallel walls
                let (c1, d1) = fit_line_pca(&span_prev, p_a, p_b);
                let (c2, d2) = fit_line_pca(&span_next, p_c, p_d);
                let dist_l1 = ((cx - c1[0]) * d1[1] - (cy - c1[1]) * d1[0]).abs();
                let dist_l2 = ((cx - c2[0]) * d2[1] - (cy - c2[1]) * d2[0]).abs();
                let wall_tol = (r * 0.28).max(2.2);
                if (dist_l1 - r).abs() > wall_tol || (dist_l2 - r).abs() > wall_tol {
                    continue;
                }
                // Check center projects ahead of p_a (near cap) and not way back behind the walls
                let proj1 = (cx - c1[0]) * d1[0] + (cy - c1[1]) * d1[1];
                let foot1 = [c1[0] + proj1 * d1[0], c1[1] + proj1 * d1[1]];
                let proj2 = (cx - c2[0]) * d2[0] + (cy - c2[1]) * d2[1];
                let foot2 = [c2[0] + proj2 * d2[0], c2[1] + proj2 * d2[1]];
                if dist2(foot1, p_b) <= (r * 0.85).max(6.0) && dist2(foot2, p_c) <= (r * 0.85).max(6.0) {
                    // Refine tangent endpoints cleanly onto wall/circle tangent feet
                    let r_eff = 0.5 * (dist_l1 + dist_l2);
                    let mid_c = [0.5 * (foot1[0] + foot2[0]), 0.5 * (foot1[1] + foot2[1])];
                    let (cx_use, cy_use, r_use) = if dist2(mid_c, [cx, cy]) <= 2.2 && (r_eff - r).abs() <= 1.8 {
                        (mid_c[0], mid_c[1], 0.5 * dist2(foot1, foot2))
                    } else {
                        (cx, cy, r)
                    };
                    poly[i] = foot1;
                    poly[i_c] = foot2;
                    // Re-sync raw_idx[i] and raw_idx[i_c] to closest points on smooth_pts so adjacent spans never backtrack
                    let n_sm_cap = smooth_pts.len();
                    let sync_raw_idx = |orig_r: usize, target: [f64; 2]| -> usize {
                        let win = 24isize.min((n_sm_cap / 8) as isize);
                        let mut best_r = orig_r;
                        let mut best_d = dist2(smooth_pts[orig_r], target);
                        for off in -win..=win {
                            let cand = (orig_r as isize + off).rem_euclid(n_sm_cap as isize) as usize;
                            let dd = dist2(smooth_pts[cand], target);
                            if dd < best_d {
                                best_d = dd;
                                best_r = cand;
                            }
                        }
                        best_r
                    };
                    raw_idx[i] = sync_raw_idx(raw_idx[i], foot1);
                    raw_idx[i_c] = sync_raw_idx(raw_idx[i_c], foot2);
                    pinned_cap_pairs.push((i, i_c, cx_use, cy_use, r_use));
                    for s in 0..=n_seg {
                        used_b5[(i + s) % m_cur] = true;
                    }
                    break;
                }
            }
        }
    }

    // 5.5 Pass B.5: Detect real rounded fillets (1..=4 short arc segments bridging two straight sides)
    // Pin tangent start/end boundaries so Pass C never splits a fillet in half at its midpoint!
    if params.strat_rounded_fillet && poly.len() >= 4 {
        let m_cur = poly.len();
        let max_fillet_len = (48.0 * local_scale).min((diag_all * 0.22).max(16.0));
        let mut used = used_b5;
        for i in 0..m_cur {
            if used[i] {
                continue;
            }
            let i_prev = (i + m_cur - 1) % m_cur;
            let p_a = poly[i_prev];
            let p_b = poly[i];
            let l_prev = dist2(p_a, p_b);
            if l_prev < (6.0 * local_scale).max(5.0) {
                continue;
            }
            let span_prev = slice_cyclic(&smooth_pts, raw_idx[i_prev], raw_idx[i]);
            let prev_tol = (eff_line_tol * 1.15).max(0.65);
            if point_to_segment_max_dist(&span_prev, p_a, p_b) > prev_tol {
                continue;
            }

            for n_seg in 1..=4usize {
                if m_cur < 3 + n_seg {
                    continue;
                }
                let i_c = (i + n_seg) % m_cur;
                let i_d = (i + n_seg + 1) % m_cur;
                if i_c == i_prev || i_d == i_prev {
                    continue;
                }
                let p_c = poly[i_c];
                let p_d = poly[i_d];
                let l_next = dist2(p_c, p_d);
                if l_next < (6.0 * local_scale).max(5.0) {
                    continue;
                }
                let mut arc_poly_len = 0.0;
                for s in 0..n_seg {
                    arc_poly_len += dist2(poly[(i + s) % m_cur], poly[(i + s + 1) % m_cur]);
                }
                if arc_poly_len < 2.5 || arc_poly_len > max_fillet_len {
                    continue;
                }
                let v1 = unit_tangent([p_b[0] - p_a[0], p_b[1] - p_a[1]]);
                let v2 = unit_tangent([p_d[0] - p_c[0], p_d[1] - p_c[1]]);
                let overall_turn = (v1[0] * v2[0] + v1[1] * v2[1]).clamp(-1.0, 1.0).acos().to_degrees();
                if !(34.0..=142.0).contains(&overall_turn) {
                    continue;
                }
                let span_next = slice_cyclic(&smooth_pts, raw_idx[i_c], raw_idx[i_d]);
                if point_to_segment_max_dist(&span_next, p_c, p_d) > prev_tol {
                    continue;
                }
                // Reject continuous smooth arcs (e.g., large circles like '3'/'C'/'O'):
                // if span_prev + span_arc + span_next already lies on ONE circle, it is NOT a corner fillet!
                let span_all = slice_cyclic(&smooth_pts, raw_idx[i_prev], raw_idx[i_d]);
                if span_all.len() >= 12 {
                    let (_, _, r_all, rel_rmse_all, rel_max_all) = fit_circle_kasa(&span_all);
                    if r_all >= 12.0
                        && rel_rmse_all <= 0.025
                        && rel_max_all * r_all <= (eff_curve_tol * 2.2).max(1.25)
                    {
                        continue;
                    }
                }
                let span_arc = slice_cyclic(&smooth_pts, raw_idx[i], raw_idx[i_c]);
                let (c1, d1) = fit_line_pca(&span_prev, p_a, p_b);
                let (c2, d2) = fit_line_pca(&span_next, p_c, p_d);
                if let Some(inter) = line_intersection(c1, d1, c2, d2) {
                    // True circular fillet invariant: intersection sits STRICTLY ahead of p_b along v1
                    // and behind p_c along v2, with roughly symmetric tangent arm lengths and bounded fillet radius!
                    let to_inter_b = [inter[0] - p_b[0], inter[1] - p_b[1]];
                    let from_inter_c = [p_c[0] - inter[0], p_c[1] - inter[1]];
                    let arm_b = to_inter_b[0] * v1[0] + to_inter_b[1] * v1[1];
                    let arm_c = from_inter_c[0] * v2[0] + from_inter_c[1] * v2[1];
                    let half_turn_tan = (0.5 * overall_turn.to_radians()).tan().max(0.15);
                    let r_fillet_est = (0.5 * (arm_b + arm_c)) / half_turn_tan;
                    let max_fillet_r = (26.0 * local_scale).min((diag_all * 0.16).max(12.0));
                    let sym_ok = arm_b > 1.8
                        && arm_c > 1.8
                        && arm_b.max(arm_c) <= arm_b.min(arm_c) * 1.95
                        && arm_b.max(arm_c) <= max_fillet_len * 0.9
                        && r_fillet_est <= max_fillet_r;
                    if sym_ok && is_real_rounded_fillet(&span_arc, p_b, p_c, inter, local_scale) {
                        pinned_fillet_pairs.push((i, i_c));
                        for s in 0..=n_seg {
                            used[(i + s) % m_cur] = true;
                        }
                        break;
                    }
                }
            }
        }
    }

    let m = poly.len();
    if m < 3 {
        return None;
    }

    // 6. Pass C: True hard corner vs smooth arc discrimination
    let edge_len: Vec<f64> = (0..m).map(|i| dist2(poly[i], poly[(i + 1) % m])).collect();
    let edge_err: Vec<f64> = (0..m)
        .map(|i| {
            let sl = slice_cyclic(&smooth_pts, raw_idx[i], raw_idx[(i + 1) % m]);
            point_to_segment_max_dist(&sl, poly[i], poly[(i + 1) % m])
        })
        .collect();
    let vertex_turn: Vec<f64> = (0..m)
        .map(|i| turn_angle_deg(poly[(i + m - 1) % m], poly[i], poly[(i + 1) % m]))
        .collect();

    let n_sm = smooth_pts.len();
    let k_loc = ((2.8 * local_scale).max(1.4 * local_scale * pts_per_px.min(4.0)).round() as usize)
        .min(n_sm / 8)
        .max(2);

    let local_smooth_turn_at = |r_pos: isize, step_k: usize| -> f64 {
        let sk = step_k as isize;
        let ns = n_sm as isize;
        let p_b = smooth_pts[(r_pos - sk).rem_euclid(ns) as usize];
        let p_m = smooth_pts[r_pos.rem_euclid(ns) as usize];
        let p_f = smooth_pts[(r_pos + sk).rem_euclid(ns) as usize];
        turn_angle_deg(p_b, p_m, p_f)
    };

    let mut is_corner = vec![false; m];
    for i in 0..m {
        let prev_e = (i + m - 1) % m;
        let curr_e = i;
        let turn = vertex_turn[i];
        if turn >= params.corner_angle_deg {
            let r_i = raw_idx[i] as isize;
            // Macro-window raster-staircase guard: a 1~3px pixel step along a smooth circle/arc
            // (even adjacent to a 20px+ cardinal tangent run!) has 45° local turn but <18° macro turn!
            if n_sm >= 36
                && turn < 62.0
                && edge_len[prev_e].min(edge_len[curr_e]) < 4.8 * local_scale
            {
                let k_wide = (k_loc * 3).max(8).min(n_sm / 10);
                let t_wide = local_smooth_turn_at(r_i, k_wide);
                if t_wide < 18.0 && t_wide < turn * 0.48 {
                    continue;
                }
            }
            // Local smooth-arc & semicircular cap guard: works even when ONE side is a long straight
            // edge or big circular arc meeting a curved cap (e.g., '+'/'-'/rounded stroke tip)!
            if turn < 74.0 && edge_len[prev_e].min(edge_len[curr_e]) < 26.0 * local_scale {
                let t_mid = local_smooth_turn_at(r_i, k_loc);
                if t_mid < params.corner_angle_deg * 0.65 && t_mid < turn * 0.68 {
                    continue;
                }
                if n_sm >= 36
                    && turn < 64.0
                    && edge_len[prev_e].min(edge_len[curr_e]) < 9.0 * local_scale
                {
                    let k_wide = (k_loc * 2).max(6).min(n_sm / 10);
                    let t_wide = local_smooth_turn_at(r_i, k_wide);
                    if t_wide < params.corner_angle_deg * 0.56 && t_wide < turn * 0.52 {
                        continue;
                    }
                }
                if t_mid < 38.0 && t_mid < turn * 0.72 {
                    let t_left = local_smooth_turn_at(r_i - k_loc as isize, k_loc);
                    let t_right = local_smooth_turn_at(r_i + k_loc as isize, k_loc);
                    let avg_nbr = 0.5 * (t_left + t_right);
                    let both_razor_straight = edge_err[prev_e] <= 0.14 * local_scale
                        && edge_err[curr_e] <= 0.14 * local_scale
                        && edge_len[prev_e] >= 3.0 * local_scale
                        && edge_len[curr_e] >= 3.0 * local_scale;
                    if avg_nbr >= t_mid * 0.46 && !both_razor_straight {
                        continue;
                    }
                }
                // Direct local Kåsa circle check around smooth_pts[r_i - w_c ..= r_i + w_c]:
                // a smooth 180° cap or circular arc fits one circle cleanly with no curvature spike.
                if n_sm >= 24 && turn < 68.0 {
                    let w_c = (k_loc * 3).max(6).min(n_sm / 10);
                    let ns_i = n_sm as isize;
                    let mut loc_arc = Vec::with_capacity(w_c * 2 + 1);
                    for off in -(w_c as isize)..=(w_c as isize) {
                        loc_arc.push(smooth_pts[(r_i + off).rem_euclid(ns_i) as usize]);
                    }
                    let (_, _, r_loc, rel_rmse_loc, rel_max_loc) = fit_circle_kasa(&loc_arc);
                    if r_loc >= 4.0
                        && r_loc <= diag_all * 0.65
                        && rel_rmse_loc <= 0.045
                        && rel_max_loc * r_loc <= (eff_curve_tol * 1.65).max(0.95)
                    {
                        let t_left = local_smooth_turn_at(r_i - k_loc as isize, k_loc);
                        let t_right = local_smooth_turn_at(r_i + k_loc as isize, k_loc);
                        let avg_nbr = 0.5 * (t_left + t_right);
                        if t_mid < 30.0 || avg_nbr >= t_mid * 0.38 {
                            continue;
                        }
                    }
                }
            }
            is_corner[i] = true;
            continue;
        }
        if turn >= 14.0
            && edge_len[prev_e] >= eff_min_line_len * 1.8
            && edge_len[curr_e] >= eff_min_line_len * 1.8
            && edge_err[prev_e] <= eff_line_tol * 1.1
            && edge_err[curr_e] <= eff_line_tol * 1.1
        {
            // Distinguish a true shallow sharp polygon corner (curvature concentrated at vertex,
            // straight sides on both neighbors: avg_nbr << t_mid) from uniform-curvature chords
            // along a large smooth circular arc (where t_left ≈ t_mid ≈ t_right)!
            let r_i = raw_idx[i] as isize;
            let k_c = (k_loc * 2).max(5).min(n_sm / 12).max(2);
            let t_mid = local_smooth_turn_at(r_i, k_c);
            let t_left = local_smooth_turn_at(r_i - (k_c * 2) as isize, k_c);
            let t_right = local_smooth_turn_at(r_i + (k_c * 2) as isize, k_c);
            let avg_nbr = 0.5 * (t_left + t_right);
            if t_mid >= 10.0 && avg_nbr < t_mid * 0.45 {
                is_corner[i] = true;
            }
        }
    }

    // Apply pinned rounded-fillet & 180° semicircular capsule end-cap boundaries:
    // keep tangent start/end as smooth span anchors, and clear any interior corner flags!
    let mut is_fillet_anchor = vec![false; m];
    for &(ci_start, ci_end, _, _, _) in &pinned_cap_pairs {
        is_corner[ci_start] = true;
        is_corner[ci_end] = true;
        is_fillet_anchor[ci_start] = true;
        is_fillet_anchor[ci_end] = true;
        let mut v = (ci_start + 1) % m;
        let mut guard_c = 0;
        while v != ci_end && guard_c < m {
            is_corner[v] = false;
            v = (v + 1) % m;
            guard_c += 1;
        }
    }
    for &(fi_start, fi_end) in &pinned_fillet_pairs {
        is_corner[fi_start] = true;
        is_corner[fi_end] = true;
        is_fillet_anchor[fi_start] = true;
        is_fillet_anchor[fi_end] = true;
        let mut v = (fi_start + 1) % m;
        let mut guard_f = 0;
        while v != fi_end && guard_f < m {
            is_corner[v] = false;
            v = (v + 1) % m;
            guard_f += 1;
        }
    }

    let mut corner_indices: Vec<usize> = (0..m).filter(|&i| is_corner[i]).collect();
    let all_smooth_loop = corner_indices.is_empty();
    if all_smooth_loop {
        let mut best_pair = (0usize, (m / 2).max(1));
        if (4..=48).contains(&m) {
            let mut best_d2 = -1.0;
            for a_i in 0..m {
                for b_i in (a_i + 1)..m {
                    let dx = poly[b_i][0] - poly[a_i][0];
                    let dy = poly[b_i][1] - poly[a_i][1];
                    let d2 = dx * dx + dy * dy;
                    if d2 > best_d2 {
                        best_d2 = d2;
                        best_pair = (a_i, b_i);
                    }
                }
            }
        }
        corner_indices = vec![best_pair.0, best_pair.1];
        corner_indices.sort_unstable();
    } else if corner_indices.len() == 1 {
        let ci0 = corner_indices[0];
        // Teardrop / single-corner loop fast path (e.g., straight tangent + 270° circular arc + straight tangent):
        // Avoid blindly bisecting the circular arc before attempting unified arc+tangent decomposition!
        if params.strat_precision_arc && n_sm >= 24 {
            let r0 = raw_idx[ci0];
            let mut full_chain = Vec::with_capacity(n_sm + 1);
            full_chain.extend_from_slice(&smooth_pts[r0..]);
            full_chain.extend_from_slice(&smooth_pts[..=r0]);
            let p0 = poly[ci0];
            if let Some(first) = full_chain.first_mut() { *first = p0; }
            if let Some(last) = full_chain.last_mut() { *last = p0; }
            if let Some(segs) = try_fit_circular_arc_with_fillets(
                &full_chain,
                p0,
                p0,
                eff_curve_tol,
                eff_line_tol,
                params.angle_snap_deg,
            ) {
                let mut path_d = format!("M{} {}", fmt_num(p0[0]), fmt_num(p0[1]));
                let mut curr_pt = p0;
                let mut anchors = vec![AnchorPoint {
                    x: round2(p0[0]),
                    y: round2(p0[1]),
                    kind: "corner".into(),
                    r: None,
                }];
                let mut nl = 0usize;
                let mut nc = 0usize;
                let last_i = segs.len().saturating_sub(1);
                for (si, seg) in segs.into_iter().enumerate() {
                    let is_closing = si == last_i;
                    match seg {
                        SegCmd::Line(end_p) => {
                            nl += 1;
                            if !is_closing {
                                if (end_p[1] - curr_pt[1]).abs() < 0.025 {
                                    path_d.push_str(&format!("H{}", fmt_num(end_p[0])));
                                } else if (end_p[0] - curr_pt[0]).abs() < 0.025 {
                                    path_d.push_str(&format!("V{}", fmt_num(end_p[1])));
                                } else {
                                    path_d.push_str(&format!("L{} {}", fmt_num(end_p[0]), fmt_num(end_p[1])));
                                }
                                anchors.push(AnchorPoint {
                                    x: round2(end_p[0]),
                                    y: round2(end_p[1]),
                                    kind: "smooth".into(),
                                    r: None,
                                });
                            }
                            curr_pt = end_p;
                        }
                        SegCmd::Cubic(c1, c2, end_p) => {
                            nc += 1;
                            path_d.push_str(&format!(
                                "C{} {} {} {} {} {}",
                                fmt_num(c1[0]), fmt_num(c1[1]),
                                fmt_num(c2[0]), fmt_num(c2[1]),
                                fmt_num(end_p[0]), fmt_num(end_p[1]),
                            ));
                            if !is_closing {
                                anchors.push(AnchorPoint {
                                    x: round2(end_p[0]),
                                    y: round2(end_p[1]),
                                    kind: "smooth".into(),
                                    r: None,
                                });
                            }
                            curr_pt = end_p;
                        }
                    }
                }
                path_d.push('Z');
                let anchor_count = anchors.len();
                return Some(GeomFitResult {
                    path_d,
                    anchors,
                    anchor_count,
                    lines: nl,
                    curves: nc,
                    fillet_count: 0,
                    arc_count: 1,
                });
            }
        }
        let mut opp = (ci0 + (m / 2).max(1)) % m;
        if opp == ci0 {
            opp = (ci0 + 1) % m;
        }
        corner_indices = vec![ci0, opp];
        corner_indices.sort_unstable();
    }

    // Pinch-neck safety split (skip pinned 180° semicircular capsule end-caps!)
    let mut extra_splits: Vec<usize> = Vec::new();
    for k_c in 0..corner_indices.len() {
        let ci = corner_indices[k_c];
        let cj = corner_indices[(k_c + 1) % corner_indices.len()];
        if pinned_cap_pairs.iter().any(|&(cs, ce, _, _, _)| cs == ci && ce == cj) {
            continue;
        }
        let span_c = slice_cyclic(&smooth_pts, raw_idx[ci], raw_idx[cj]);
        let chord_c = dist2(poly[ci], poly[cj]);
        let arc_c = chain_arc_length(&span_c);
        if arc_c > (20.0 * res_scale).max(chord_c * 3.0) {
            let mid_c = [0.5 * (poly[ci][0] + poly[cj][0]), 0.5 * (poly[ci][1] + poly[cj][1])];
            let mut best_v: Option<usize> = None;
            let mut best_d = -1.0;
            let mut v = (ci + 1) % m;
            while v != cj {
                let dv = dist2(poly[v], mid_c);
                if dv > best_d {
                    best_d = dv;
                    best_v = Some(v);
                }
                v = (v + 1) % m;
            }
            if let Some(bv) = best_v {
                if best_d > eff_line_tol * 2.5 {
                    extra_splits.push(bv);
                }
            }
        }
    }
    if !extra_splits.is_empty() {
        corner_indices.extend(extra_splits);
        corner_indices.sort_unstable();
        corner_indices.dedup();
    }

    // 7. Pass D: Span straightness locking + angle snap + intersection
    let mut num_spans = corner_indices.len();
    let mut span_chains: Vec<Vec<[f64; 2]>> = Vec::with_capacity(num_spans);
    let mut span_is_straight = vec![false; num_spans];
    let mut span_lines: Vec<Option<([f64; 2], [f64; 2])>> = vec![None; num_spans];
    let corner_pts: Vec<[f64; 2]> = corner_indices.iter().map(|&ci| poly[ci]).collect();

    for k in 0..num_spans {
        let ci = corner_indices[k];
        let cj = corner_indices[(k + 1) % num_spans];
        let mut raw_chain = slice_cyclic(&smooth_pts, raw_idx[ci], raw_idx[cj]);
        let p0 = corner_pts[k];
        let p1 = corner_pts[(k + 1) % num_spans];
        if let Some(first) = raw_chain.first_mut() { *first = p0; }
        if let Some(last) = raw_chain.last_mut() { *last = p1; }

        let chord = dist2(p0, p1);
        let straight_tol = (eff_line_tol * 1.02).max((eff_line_tol * 1.42).min(chord * 0.0055));
        let (center, mut d) = fit_line_pca(&raw_chain, p0, p1);
        let seg_err = point_to_segment_max_dist(&raw_chain, p0, p1);
        let arc_len = chain_arc_length(&raw_chain);
        let mut is_str = false;

        if seg_err <= straight_tol && arc_len <= (chord * 1.45).max(4.0 * local_scale) {
            is_str = true;
            // Reject false straight-line lock on genuine one-sided organic arcs & small rounded fillets
            if raw_chain.len() >= 6 {
                let bow_err_floor = if chord < 14.0 * local_scale {
                    (0.32 * local_scale.min(1.05)).max(chord * 0.08)
                } else {
                    (eff_line_tol * 0.62).max(0.45 * local_scale.min(1.1))
                };
                if seg_err > bow_err_floor {
                    let ux = (p1[0] - p0[0]) / chord.max(1e-6);
                    let uy = (p1[1] - p0[1]) / chord.max(1e-6);
                    let inner = &raw_chain[1..raw_chain.len() - 1];
                    let mean_signed: f64 = inner
                        .iter()
                        .map(|pt| (pt[0] - p0[0]) * uy - (pt[1] - p0[1]) * ux)
                        .sum::<f64>()
                        / (inner.len() as f64);
                    let bow_ratio = if chord < 14.0 * local_scale { 0.52 } else { 0.58 };
                    if mean_signed.abs() >= seg_err * bow_ratio {
                        is_str = false;
                    }
                }
            }
        } else if raw_chain.len() >= 12 && chord >= 10.0 * local_scale && arc_len <= chord * 1.25 {
            let trim = (raw_chain.len() / 10).min(6);
            let core = &raw_chain[trim..raw_chain.len() - trim];
            let signed_d: Vec<f64> = core
                .iter()
                .map(|pt| (pt[0] - center[0]) * d[1] - (pt[1] - center[1]) * d[0])
                .collect();
            let mut max_pca = 0.0f64;
            let mut sum_sq = 0.0f64;
            for &sd in &signed_d {
                let a = sd.abs();
                if a > max_pca { max_pca = a; }
                sum_sq += a * a;
            }
            let rms_pca = (sum_sq / (signed_d.len() as f64)).sqrt();
            if max_pca <= straight_tol * 1.18 && rms_pca <= eff_line_tol * 0.52 {
                let n_c = signed_d.len();
                let mid_slice = &signed_d[(n_c / 4)..((3 * n_c) / 4).max(n_c / 4 + 1)];
                let mid_mean = mid_slice.iter().sum::<f64>() / (mid_slice.len() as f64);
                let end_k = (n_c / 5).max(1);
                let s_mean = signed_d[..end_k].iter().sum::<f64>() / (end_k as f64);
                let e_mean = signed_d[n_c - end_k..].iter().sum::<f64>() / (end_k as f64);
                let end_mean = 0.5 * (s_mean + e_mean);
                if (mid_mean - end_mean).abs() <= eff_line_tol * 0.78 {
                    is_str = true;
                }
            }
        }

        if is_str {
            span_is_straight[k] = true;
            if params.angle_snap_deg > 0.0 && chord >= 4.0 * local_scale {
                let ang = d[1].atan2(d[0]).to_degrees();
                let nearest_45 = (ang / 45.0).round() * 45.0;
                if (ang - nearest_45).abs() <= params.angle_snap_deg {
                    let rad = nearest_45.to_radians();
                    let d_snap = [rad.cos(), rad.sin()];
                    let snap_tol = (eff_line_tol * 0.65).max(0.55).min(0.85);
                    if point_to_line_max_dist(&raw_chain, center, d_snap) <= snap_tol {
                        d = d_snap;
                    }
                }
            }
            span_lines[k] = Some((center, d));
        }
        span_chains.push(raw_chain);
    }

    // Refine corner intersections
    let mut refined_corners = corner_pts.clone();
    let max_shift = 2.6 * local_scale;
    for k in 0..num_spans {
        let prev_s = (k + num_spans - 1) % num_spans;
        let curr_s = k;
        match (span_lines[prev_s], span_lines[curr_s]) {
            (Some((c1, d1)), Some((c2, d2))) => {
                if let Some(inter) = line_intersection(c1, d1, c2, d2) {
                    let prev_pt = corner_pts[prev_s];
                    let next_pt = corner_pts[(k + 1) % num_spans];
                    let turn_k = turn_angle_deg(prev_pt, corner_pts[k], next_pt);
                    let adj_min_len = dist2(prev_pt, corner_pts[k]).min(dist2(corner_pts[k], next_pt));
                    let max_shift_k = if turn_k <= 115.0 {
                        max_shift.min((adj_min_len * 0.42).max(0.8))
                    } else if turn_k <= 135.0 {
                        max_shift.min(1.1 * local_scale).min((adj_min_len * 0.35).max(0.6))
                    } else {
                        max_shift.min(0.65 * local_scale.min(1.0)).min((adj_min_len * 0.30).max(0.5))
                    };
                    if dist2(inter, corner_pts[k]) <= max_shift_k {
                        refined_corners[k] = inter;
                    }
                }
            }
            (Some((c0, d0)), None) | (None, Some((c0, d0))) => {
                let dot = (corner_pts[k][0] - c0[0]) * d0[0] + (corner_pts[k][1] - c0[1]) * d0[1];
                let proj = [c0[0] + dot * d0[0], c0[1] + dot * d0[1]];
                if dist2(proj, corner_pts[k]) <= 1.2 * local_scale {
                    refined_corners[k] = proj;
                }
            }
            (None, None) => {}
        }
    }

    // 7.5 Post-intersection cleanup (with thin-drip anti-parallel end-cap guard)
    let mut prune_guard = 0usize;
    while refined_corners.len() > 3 && prune_guard < 24 {
        prune_guard += 1;
        let mut pruned = false;
        let n_rc = refined_corners.len();
        for k in 0..n_rc {
            let nxt = (k + 1) % n_rc;
            let prev_k = (k + n_rc - 1) % n_rc;
            let p_k = refined_corners[k];
            let p_nxt = refined_corners[nxt];
            let seg_len = dist2(p_k, p_nxt);

            if eff_bevel_max > 0.5
                && seg_len < (4.2 * local_scale).min(eff_bevel_max)
                && span_is_straight[k]
                && span_is_straight[prev_k]
                && span_is_straight[nxt]
            {
                if let (Some((c1, d1)), Some((c2, d2))) = (span_lines[prev_k], span_lines[nxt]) {
                    let p_prev_s = refined_corners[prev_k];
                    let p_nxt2 = refined_corners[(nxt + 1) % n_rc];
                    let l_prev_s = dist2(p_prev_s, p_k);
                    let l_nxt_s = dist2(p_nxt, p_nxt2);
                    let v_in = unit_tangent([p_k[0] - p_prev_s[0], p_k[1] - p_prev_s[1]]);
                    let v_out = unit_tangent([p_nxt2[0] - p_nxt[0], p_nxt2[1] - p_nxt[1]]);
                    let overall_turn = (v_in[0] * v_out[0] + v_in[1] * v_out[1]).clamp(-1.0, 1.0).acos().to_degrees();
                    if (20.0..=140.0).contains(&overall_turn)
                        && l_prev_s > seg_len * 1.4
                        && l_nxt_s > seg_len * 1.4
                    {
                        if let Some(inter) = line_intersection(c1, d1, c2, d2) {
                            let mid_k = [0.5 * (p_k[0] + p_nxt[0]), 0.5 * (p_k[1] + p_nxt[1])];
                            if dist2(inter, mid_k) <= (4.5 * local_scale).max(seg_len * 1.6)
                                && !(params.strat_rounded_fillet
                                    && is_real_rounded_fillet(&span_chains[k], p_k, p_nxt, inter, local_scale))
                            {
                                if nxt == 0 {
                                    refined_corners[0] = inter;
                                    refined_corners.remove(k);
                                    corner_indices.remove(k);
                                } else {
                                    refined_corners[k] = inter;
                                    refined_corners.remove(nxt);
                                    corner_indices.remove(nxt);
                                }
                                span_chains.remove(k);
                                span_is_straight.remove(k);
                                span_lines.remove(k);
                                num_spans = refined_corners.len();
                                pruned = true;
                                break;
                            }
                        }
                    }
                }
            }

            if seg_len < (2.2 * local_scale).min((eff_bevel_max * 0.85).max(1.2)) && span_is_straight[k] {
                let p_prev_s = refined_corners[prev_k];
                let p_nxt2 = refined_corners[(nxt + 1) % n_rc];
                let t_here = turn_angle_deg(p_prev_s, p_k, p_nxt);
                let t_nxt = turn_angle_deg(p_k, p_nxt, p_nxt2);
                let v_in = unit_tangent([p_k[0] - p_prev_s[0], p_k[1] - p_prev_s[1]]);
                let v_out = unit_tangent([p_nxt2[0] - p_nxt[0], p_nxt2[1] - p_nxt[1]]);
                let cap_turn = (v_in[0] * v_out[0] + v_in[1] * v_out[1]).clamp(-1.0, 1.0).acos().to_degrees();
                if cap_turn < 125.0
                    && t_here < 120.0
                    && t_nxt < 120.0
                    && point_to_segment_max_dist(&span_chains[k], p_k, p_nxt) <= eff_line_tol * 1.4
                {
                    let mid_pt = [0.5 * (p_k[0] + p_nxt[0]), 0.5 * (p_k[1] + p_nxt[1])];
                    if nxt == 0 {
                        refined_corners[0] = mid_pt;
                        refined_corners.remove(k);
                        corner_indices.remove(k);
                    } else {
                        refined_corners[k] = mid_pt;
                        refined_corners.remove(nxt);
                        corner_indices.remove(nxt);
                    }
                    span_chains.remove(k);
                    span_is_straight.remove(k);
                    span_lines.remove(k);
                    num_spans = refined_corners.len();
                    pruned = true;
                    break;
                }
            }

            if span_is_straight[prev_k] && span_is_straight[k] {
                let turn_k = turn_angle_deg(refined_corners[prev_k], p_k, p_nxt);
                if turn_k <= 6.5 {
                    let mut merged_chain = Vec::with_capacity(span_chains[prev_k].len() + span_chains[k].len());
                    if span_chains[prev_k].len() > 1 {
                        merged_chain.extend_from_slice(&span_chains[prev_k][..span_chains[prev_k].len() - 1]);
                    }
                    merged_chain.extend_from_slice(&span_chains[k]);
                    let chord_m = dist2(refined_corners[prev_k], p_nxt);
                    let tol_m = (eff_line_tol * 1.02).max((eff_line_tol * 1.42).min(chord_m * 0.0055));
                    if point_to_segment_max_dist(&merged_chain, refined_corners[prev_k], p_nxt) <= tol_m {
                        let new_line = fit_line_pca(&merged_chain, refined_corners[prev_k], p_nxt);
                        span_chains[prev_k] = merged_chain;
                        span_lines[prev_k] = Some(new_line);
                        refined_corners.remove(k);
                        corner_indices.remove(k);
                        span_chains.remove(k);
                        span_is_straight.remove(k);
                        span_lines.remove(k);
                        num_spans = refined_corners.len();
                        pruned = true;
                        break;
                    }
                }
            }
        }
        if !pruned {
            break;
        }
    }

    // 8. Generate minimal segment sequence
    let mut segments_out: Vec<(SegCmd, &'static str)> = Vec::new();
    let mut n_lines = 0usize;
    let mut n_curves = 0usize;
    let mut n_arcs = 0usize;
    let n_fillets = pinned_fillet_pairs.len();

    for k in 0..num_spans {
        let p_start = refined_corners[k];
        let p_end = refined_corners[(k + 1) % num_spans];
        let cj = corner_indices[(k + 1) % num_spans];

        if span_is_straight[k] {
            let end_kind = if is_fillet_anchor[cj] { "smooth" } else { "corner" };
            segments_out.push((SegCmd::Line(p_end), end_kind));
            n_lines += 1;
            continue;
        }

        let mut raw_chain = span_chains[k].clone();
        if let Some(first) = raw_chain.first_mut() { *first = p_start; }
        if let Some(last) = raw_chain.last_mut() { *last = p_end; }

        let ci_cur = corner_indices[k];
        let start_smooth = all_smooth_loop || !is_corner[ci_cur];
        let end_smooth = all_smooth_loop || !is_corner[cj];

        let prev_s = (k + num_spans - 1) % num_spans;
        let next_s = (k + 1) % num_spans;
        let pinned_cap = pinned_cap_pairs
            .iter()
            .find(|&&(cs, ce, _, _, _)| cs == ci_cur && ce == cj)
            .copied();

        let is_fillet_span = pinned_cap.is_none()
            && params.strat_rounded_fillet
            && span_is_straight[prev_s]
            && span_is_straight[next_s]
            && dist2(p_start, p_end) <= 48.0 * local_scale;

        let fitted = if let Some((_, _, cap_cx, cap_cy, cap_r)) = pinned_cap {
            // Exact 180° semicircular capsule end-cap (2 smooth 90° circular Bezier cubics)
            let raw_angs: Vec<f64> = raw_chain
                .iter()
                .map(|p| (p[1] - cap_cy).atan2(p[0] - cap_cx))
                .collect();
            let angs = unwrap_angles(&raw_angs);
            let sgn = if angs.last().copied().unwrap_or(0.0) >= angs.first().copied().unwrap_or(0.0) {
                1.0
            } else {
                -1.0
            };
            let cubics = arc_chain_to_cubics(cap_cx, cap_cy, cap_r, p_start, p_end, sgn);
            if !cubics.is_empty() {
                Some(
                    cubics
                        .into_iter()
                        .map(|(c1, c2, p3)| SegCmd::Cubic(c1, c2, p3))
                        .collect(),
                )
            } else {
                None
            }
        } else if params.strat_precision_arc && !all_smooth_loop && !is_fillet_span {
            try_fit_circular_arc_with_fillets(
                &raw_chain,
                p_start,
                p_end,
                eff_curve_tol,
                eff_line_tol,
                params.angle_snap_deg,
            )
        } else {
            None
        };

        let segs = match fitted {
            Some(arc_segs) => {
                n_arcs += 1;
                arc_segs
            }
            None => {
                let (mut t1, mut t2) = estimate_end_tangents(&raw_chain);
                let w_t = ((2.4 * local_scale)
                    .max(1.3 * local_scale * pts_per_px.min(4.0))
                    .round() as usize)
                    .min(n_sm / 10)
                    .max(2);
                if start_smooth {
                    let r_s = raw_idx[ci_cur];
                    let p_f = smooth_pts[(r_s + w_t) % n_sm];
                    let p_b = smooth_pts[(r_s + n_sm - w_t) % n_sm];
                    let t1_sym = unit_tangent([p_f[0] - p_b[0], p_f[1] - p_b[1]]);
                    if t1_sym[0] * t1[0] + t1_sym[1] * t1[1] > 0.25 {
                        t1 = t1_sym;
                    }
                }
                if end_smooth {
                    let r_e = raw_idx[cj];
                    let p_b = smooth_pts[(r_e + n_sm - w_t) % n_sm];
                    let p_f = smooth_pts[(r_e + w_t) % n_sm];
                    let t2_sym = unit_tangent([p_b[0] - p_f[0], p_b[1] - p_f[1]]);
                    if t2_sym[0] * t2[0] + t2_sym[1] * t2[1] > 0.25 {
                        t2 = t2_sym;
                    }
                }
                // G1 tangent lock for rounded corners (圆角) bridging two straight edges
                let mut enforce_t1 = all_smooth_loop;
                let mut enforce_t2 = all_smooth_loop;
                if is_fillet_span {
                    let p_prev = refined_corners[prev_s];
                    let p_next = refined_corners[(next_s + 1) % num_spans];
                    let d_in = unit_tangent([p_start[0] - p_prev[0], p_start[1] - p_prev[1]]);
                    let d_out = unit_tangent([p_end[0] - p_next[0], p_end[1] - p_next[1]]);
                    let chord_u = unit_tangent([p_end[0] - p_start[0], p_end[1] - p_start[1]]);
                    if d_in[0] * chord_u[0] + d_in[1] * chord_u[1] > 0.35 {
                        t1 = d_in;
                        enforce_t1 = true;
                    }
                    if d_out[0] * (-chord_u[0]) + d_out[1] * (-chord_u[1]) > 0.35 {
                        t2 = d_out;
                        enforce_t2 = true;
                    }
                }
                fit_cubic_chain(
                    &raw_chain,
                    t1,
                    t2,
                    eff_curve_tol,
                    eff_line_tol,
                    0,
                    enforce_t1,
                    enforce_t2,
                    params.strat_precision_arc,
                )
            }
        };

        let last_f = segs.len().saturating_sub(1);
        for (idx_f, seg) in segs.into_iter().enumerate() {
            let atype = if idx_f == last_f && is_corner[cj] && !is_fillet_anchor[cj] {
                "corner"
            } else {
                "smooth"
            };
            match seg {
                SegCmd::Line(_) => n_lines += 1,
                SegCmd::Cubic(_, _, _) => n_curves += 1,
            }
            segments_out.push((seg, atype));
        }
    }

    // 9. Assemble compact SVG path
    let start_pt = refined_corners[0];
    let mut path_d = format!("M{} {}", fmt_num(start_pt[0]), fmt_num(start_pt[1]));
    let mut curr_pt = start_pt;
    let mut anchors = vec![AnchorPoint {
        x: round2(start_pt[0]),
        y: round2(start_pt[1]),
        kind: if is_corner[corner_indices[0]] && !is_fillet_anchor[corner_indices[0]] { "corner" } else { "smooth" }.into(),
        r: None,
    }];

    let last_s = segments_out.len().saturating_sub(1);
    for (idx_s, (cmd, atype)) in segments_out.into_iter().enumerate() {
        let is_closing = idx_s == last_s;
        match cmd {
            SegCmd::Line(end_p) => {
                if !is_closing {
                    if (end_p[1] - curr_pt[1]).abs() < 0.025 {
                        path_d.push_str(&format!("H{}", fmt_num(end_p[0])));
                    } else if (end_p[0] - curr_pt[0]).abs() < 0.025 {
                        path_d.push_str(&format!("V{}", fmt_num(end_p[1])));
                    } else {
                        path_d.push_str(&format!("L{} {}", fmt_num(end_p[0]), fmt_num(end_p[1])));
                    }
                    anchors.push(AnchorPoint {
                        x: round2(end_p[0]),
                        y: round2(end_p[1]),
                        kind: atype.into(),
                        r: None,
                    });
                }
                curr_pt = end_p;
            }
            SegCmd::Cubic(c1, c2, end_p) => {
                path_d.push_str(&format!(
                    "C{} {} {} {} {} {}",
                    fmt_num(c1[0]), fmt_num(c1[1]),
                    fmt_num(c2[0]), fmt_num(c2[1]),
                    fmt_num(end_p[0]), fmt_num(end_p[1]),
                ));
                if !is_closing {
                    anchors.push(AnchorPoint {
                        x: round2(end_p[0]),
                        y: round2(end_p[1]),
                        kind: atype.into(),
                        r: None,
                    });
                }
                curr_pt = end_p;
            }
        }
    }
    path_d.push('Z');
    let anchor_count = anchors.len();
    Some(GeomFitResult {
        path_d,
        anchors,
        anchor_count,
        lines: n_lines,
        curves: n_curves,
        fillet_count: n_fillets,
        arc_count: n_arcs,
    })
}
