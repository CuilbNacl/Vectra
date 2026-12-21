use crate::engine::math_utils::*;
use crate::engine::LatticeStats;
use std::f64::consts::PI;

#[derive(Debug, Clone)]
pub enum HalftoneItem {
    Circle {
        idx: Option<usize>,
        cx: f64,
        cy: f64,
        r: f64,
        is_hole: bool,
        parent: Option<usize>,
        forced: bool,
    },
    Square {
        idx: Option<usize>,
        cx: f64,
        cy: f64,
        w: f64,
        h: f64,
        angle: f64,
        is_hole: bool,
        parent: Option<usize>,
        forced: bool,
    },
    ConcaveStar {
        idx: usize,
        cx: f64,
        cy: f64,
        r: f64,
        parent: Option<usize>,
    },
    ClippedCircle {
        idx: usize,
        path_d: String,
        cx: f64,
        cy: f64,
        anchors: usize,
    },
}

impl HalftoneItem {
    pub fn center(&self) -> [f64; 2] {
        match *self {
            HalftoneItem::Circle { cx, cy, .. }
            | HalftoneItem::Square { cx, cy, .. }
            | HalftoneItem::ConcaveStar { cx, cy, .. }
            | HalftoneItem::ClippedCircle { cx, cy, .. } => [cx, cy],
        }
    }

    pub fn set_center(&mut self, nx: f64, ny: f64) {
        match self {
            HalftoneItem::Circle { cx, cy, .. }
            | HalftoneItem::Square { cx, cy, .. }
            | HalftoneItem::ConcaveStar { cx, cy, .. }
            | HalftoneItem::ClippedCircle { cx, cy, .. } => {
                *cx = nx;
                *cy = ny;
            }
        }
    }

    pub fn eff_radius(&self) -> f64 {
        match *self {
            HalftoneItem::Circle { r, .. } | HalftoneItem::ConcaveStar { r, .. } => r,
            HalftoneItem::Square { w, .. } => w * 0.5,
            HalftoneItem::ClippedCircle { .. } => 4.0,
        }
    }

    pub fn is_forced(&self) -> bool {
        match *self {
            HalftoneItem::Circle { forced, .. } | HalftoneItem::Square { forced, .. } => forced,
            _ => false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct LatticeParams {
    pub pitch: f64,
    pub angle_deg: f64,
    pub e1: [f64; 2],
    pub e2: [f64; 2],
    pub u0: f64,
    pub v0: f64,
    pub inlier_ratio: f64,
}

pub fn estimate_lattice_params(centers: &[[f64; 2]], res_scale: f64) -> Option<LatticeParams> {
    let n = centers.len();
    if n < 8 {
        return None;
    }

    let cloud = PointCloud2D::new(centers.to_vec());

    let k = 5usize.min(n);
    let min_d = 2.0 * res_scale;
    let max_d = 65.0 * res_scale;
    let mut vecs: Vec<[f64; 2]> = Vec::new();
    let mut nn_dists: Vec<f64> = Vec::new();

    for (i, c) in centers.iter().enumerate() {
        let nbrs = cloud.nearest_k(*c, k);
        for &(d, j) in nbrs.iter().skip(1) {
            if d >= min_d && d <= max_d {
                vecs.push([centers[j][0] - centers[i][0], centers[j][1] - centers[i][1]]);
                nn_dists.push(d);
            }
        }
    }

    if nn_dists.len() < 6 {
        return None;
    }

    let p_est = percentile_f64(&nn_dists, 25.0);
    let tol_p = (1.2 * res_scale).max(p_est * 0.16);
    let mut sel_dists = Vec::new();
    let mut sel_vecs = Vec::new();
    for (d, v) in nn_dists.iter().zip(vecs.iter()) {
        if (*d - p_est).abs() <= tol_p {
            sel_dists.push(*d);
            sel_vecs.push(*v);
        }
    }
    if sel_dists.len() < 6 {
        return None;
    }

    let mut pitch = median_f64(&sel_dists);
    let mut sum_sin = 0.0;
    let mut sum_cos = 0.0;
    for v in &sel_vecs {
        let ang = v[1].atan2(v[0]).to_degrees().rem_euclid(90.0);
        let rad4 = (ang * 4.0).to_radians();
        sum_sin += rad4.sin();
        sum_cos += rad4.cos();
    }
    let mut mean_ang = ((sum_sin / sel_vecs.len() as f64)
        .atan2(sum_cos / sel_vecs.len() as f64)
        .to_degrees()
        / 4.0)
        .rem_euclid(90.0);
    if mean_ang.min(90.0 - mean_ang) < 2.2 {
        mean_ang = 0.0;
    } else if (mean_ang - 45.0).abs() < 2.2 {
        mean_ang = 45.0;
    }

    let rad = mean_ang.to_radians();
    let mut e1 = [rad.cos(), rad.sin()];
    let mut e2 = [-rad.sin(), rad.cos()];

    let mut su_s = 0.0;
    let mut su_c = 0.0;
    let mut sv_s = 0.0;
    let mut sv_c = 0.0;
    for c in centers {
        let uc = (c[0] * e1[0] + c[1] * e1[1]) / pitch;
        let vc = (c[0] * e2[0] + c[1] * e2[1]) / pitch;
        let uf = uc - uc.floor();
        let vf = vc - vc.floor();
        su_s += (2.0 * PI * uf).sin();
        su_c += (2.0 * PI * uf).cos();
        sv_s += (2.0 * PI * vf).sin();
        sv_c += (2.0 * PI * vf).cos();
    }
    let mut u0 = ((su_s / n as f64).atan2(su_c / n as f64) / (2.0 * PI)).rem_euclid(1.0);
    let mut v0 = ((sv_s / n as f64).atan2(sv_c / n as f64) / (2.0 * PI)).rem_euclid(1.0);

    let mut origin_est = [
        (u0 * pitch) * e1[0] + (v0 * pitch) * e2[0],
        (u0 * pitch) * e1[1] + (v0 * pitch) * e2[1],
    ];
    let mut inlier_ratio = 0.0;
    let mut inlier_rms = 999.0;

    for _ in 0..4 {
        let mut in_c = Vec::new();
        let mut in_u = Vec::new();
        let mut in_v = Vec::new();
        let inlier_tol = (1.8 * res_scale).max(pitch * 0.14);

        for c in centers {
            let rx = c[0] - origin_est[0];
            let ry = c[1] - origin_est[1];
            let iu = ((rx * e1[0] + ry * e1[1]) / pitch).round();
            let iv = ((rx * e2[0] + ry * e2[1]) / pitch).round();
            let px = origin_est[0] + (iu * pitch) * e1[0] + (iv * pitch) * e2[0];
            let py = origin_est[1] + (iu * pitch) * e1[1] + (iv * pitch) * e2[1];
            if (c[0] - px).hypot(c[1] - py) <= inlier_tol {
                in_c.push(*c);
                in_u.push(iu);
                in_v.push(iv);
            }
        }

        let n_in = in_c.len();
        if n_in < 8 {
            break;
        }
        let nf = n_in as f64;
        let mean_u = in_u.iter().sum::<f64>() / nf;
        let mean_v = in_v.iter().sum::<f64>() / nf;
        let mean_x = in_c.iter().map(|p| p[0]).sum::<f64>() / nf;
        let mean_y = in_c.iter().map(|p| p[1]).sum::<f64>() / nf;

        let mut den = 0.0;
        let mut num_a = 0.0;
        let mut num_b = 0.0;
        for k_i in 0..n_in {
            let du = in_u[k_i] - mean_u;
            let dv = in_v[k_i] - mean_v;
            let dx = in_c[k_i][0] - mean_x;
            let dy = in_c[k_i][1] - mean_y;
            den += du * du + dv * dv;
            num_a += du * dx + dv * dy;
            num_b += du * dy - dv * dx;
        }
        if den < 1e-6 {
            break;
        }
        let a = num_a / den;
        let b = num_b / den;
        let pitch_new = a.hypot(b);
        if !(pitch * 0.90 <= pitch_new && pitch_new <= pitch * 1.10) {
            break;
        }
        let mut ang_new = b.atan2(a).to_degrees().rem_euclid(90.0);
        if ang_new.min(90.0 - ang_new) < 0.8 {
            ang_new = 0.0;
        } else if (ang_new - 45.0).abs() < 0.8 {
            ang_new = 45.0;
        }
        let rad_n = ang_new.to_radians();
        e1 = [rad_n.cos(), rad_n.sin()];
        e2 = [-rad_n.sin(), rad_n.cos()];
        pitch = pitch_new;
        mean_ang = ang_new;

        let mut ou = 0.0;
        let mut ov = 0.0;
        for k_i in 0..n_in {
            ou += (in_c[k_i][0] * e1[0] + in_c[k_i][1] * e1[1]) - pitch * in_u[k_i];
            ov += (in_c[k_i][0] * e2[0] + in_c[k_i][1] * e2[1]) - pitch * in_v[k_i];
        }
        ou /= nf;
        ov /= nf;
        u0 = (ou / pitch).rem_euclid(1.0);
        v0 = (ov / pitch).rem_euclid(1.0);
        origin_est = [
            (u0 * pitch) * e1[0] + (v0 * pitch) * e2[0],
            (u0 * pitch) * e1[1] + (v0 * pitch) * e2[1],
        ];

        let mut e2_sum = 0.0;
        for k_i in 0..n_in {
            let px = origin_est[0] + (in_u[k_i] * pitch) * e1[0] + (in_v[k_i] * pitch) * e2[0];
            let py = origin_est[1] + (in_u[k_i] * pitch) * e1[1] + (in_v[k_i] * pitch) * e2[1];
            let err = (in_c[k_i][0] - px).hypot(in_c[k_i][1] - py);
            e2_sum += err * err;
        }
        inlier_ratio = (n_in as f64) / (n as f64);
        inlier_rms = (e2_sum / nf).sqrt();
    }

    if inlier_ratio < 0.62 || inlier_rms > (1.8 * res_scale).min(pitch * 0.065) {
        return None;
    }

    Some(LatticeParams {
        pitch,
        angle_deg: mean_ang,
        e1,
        e2,
        u0,
        v0,
        inlier_ratio,
    })
}

pub fn snap_halftone_lattice(
    dots: &mut [&mut HalftoneItem],
    res_scale: f64,
    existing_lat: Option<&LatticeParams>,
) -> Option<LatticeStats> {
    let owned_lat;
    let lat = match existing_lat {
        Some(l) => l,
        None => {
            let centers: Vec<[f64; 2]> = dots.iter().map(|d| d.center()).collect();
            owned_lat = estimate_lattice_params(&centers, res_scale)?;
            &owned_lat
        }
    };

    let pitch = lat.pitch;
    let e1 = lat.e1;
    let e2 = lat.e2;
    let u0 = lat.u0;
    let v0 = lat.v0;
    let max_snap = (2.0 * res_scale).min(pitch * 0.10);

    let mut snapped = 0usize;
    let mut err_sum = 0.0;
    for d in dots.iter_mut() {
        let c = d.center();
        let uc = (c[0] * e1[0] + c[1] * e1[1]) / pitch;
        let vc = (c[0] * e2[0] + c[1] * e2[1]) / pitch;
        let ui = (uc - u0).round() + u0;
        let vi = (vc - v0).round() + v0;
        let tx = (ui * pitch) * e1[0] + (vi * pitch) * e2[0];
        let ty = (ui * pitch) * e1[1] + (vi * pitch) * e2[1];
        let shift = (tx - c[0]).hypot(ty - c[1]);
        if shift <= max_snap {
            d.set_center(tx, ty);
            snapped += 1;
            err_sum += shift;
        }
    }

    Some(LatticeStats {
        pitch: round2(pitch),
        angle_deg: round2(lat.angle_deg),
        snapped_count: snapped,
        avg_error_px: if snapped > 0 { round2(err_sum / snapped as f64) } else { 0.0 },
    })
}

pub fn concave_star_to_path_d(cx: f64, cy: f64, r: f64, lat: &LatticeParams) -> String {
    let pitch = lat.pitch;
    let e1 = lat.e1;
    let e2 = lat.e2;
    let d = pitch / 2.0_f64.sqrt();
    let half_p = pitch * 0.5;
    if r <= half_p + 0.15 || r >= d - 0.15 {
        return String::new();
    }
    let t = half_p - (r * r - half_p * half_p).max(0.0).sqrt();
    if t <= 0.35 {
        return String::new();
    }
    let inv_s2 = 1.0 / 2.0_f64.sqrt();
    let u_vecs = [
        [(e1[0] + e2[0]) * inv_s2, (e1[1] + e2[1]) * inv_s2],
        [(-e1[0] + e2[0]) * inv_s2, (-e1[1] + e2[1]) * inv_s2],
        [(-e1[0] - e2[0]) * inv_s2, (-e1[1] - e2[1]) * inv_s2],
        [(e1[0] - e2[0]) * inv_s2, (e1[1] - e2[1]) * inv_s2],
    ];
    let m_vecs = [e2, [-e1[0], -e1[1]], [-e2[0], -e2[1]], e1];
    let p_centers: [[f64; 2]; 4] = std::array::from_fn(|k| {
        [cx + d * u_vecs[k][0], cy + d * u_vecs[k][1]]
    });
    let verts: [[f64; 2]; 4] = std::array::from_fn(|k| {
        [cx + t * m_vecs[k][0], cy + t * m_vecs[k][1]]
    });

    let mut out = format!("M{} {}", fmt_num(verts[3][0]), fmt_num(verts[3][1]));
    for k in 0..4 {
        let v_prev = verts[(k + 3) % 4];
        let v_curr = verts[k];
        let pc = p_centers[k];
        let (c1, c2, pend) = arc_to_cubic(pc[0], pc[1], r, v_prev, v_curr);
        out.push_str(&format!(
            "C{} {} {} {} {} {}",
            fmt_num(c1[0]), fmt_num(c1[1]),
            fmt_num(c2[0]), fmt_num(c2[1]),
            fmt_num(pend[0]), fmt_num(pend[1]),
        ));
    }
    out.push('Z');
    out
}

pub fn fit_dual_concave_star(
    pts: &[[f64; 2]],
    cx_dual: f64,
    cy_dual: f64,
    lat: &LatticeParams,
    res_scale: f64,
) -> Option<(f64, f64)> {
    let pitch = lat.pitch;
    let e1 = lat.e1;
    let e2 = lat.e2;
    let d = pitch / 2.0_f64.sqrt();
    let half_p = pitch * 0.5;
    let inv_s2 = 1.0 / 2.0_f64.sqrt();
    let p_centers = [
        [cx_dual + d * (e1[0] + e2[0]) * inv_s2, cy_dual + d * (e1[1] + e2[1]) * inv_s2],
        [cx_dual + d * (-e1[0] + e2[0]) * inv_s2, cy_dual + d * (-e1[1] + e2[1]) * inv_s2],
        [cx_dual + d * (-e1[0] - e2[0]) * inv_s2, cy_dual + d * (-e1[1] - e2[1]) * inv_s2],
        [cx_dual + d * (e1[0] - e2[0]) * inv_s2, cy_dual + d * (e1[1] - e2[1]) * inv_s2],
    ];

    let mut min_d = Vec::with_capacity(pts.len());
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for p in pts {
        if p[0] < min_x { min_x = p[0]; }
        if p[0] > max_x { max_x = p[0]; }
        if p[1] < min_y { min_y = p[1]; }
        if p[1] > max_y { max_y = p[1]; }
        let mut md = f64::INFINITY;
        for pc in &p_centers {
            let dd = (p[0] - pc[0]).hypot(p[1] - pc[1]);
            if dd < md { md = dd; }
        }
        min_d.push(md);
    }

    let r_est = median_f64(&min_d);
    if !(half_p + 0.2 <= r_est && r_est <= d - 0.35) {
        return None;
    }

    let min_dim = (max_x - min_x).min(max_y - min_y);
    if min_dim < 4.5 {
        return None;
    }

    let abs_errs: Vec<f64> = min_d.iter().map(|&v| (v - r_est).abs()).collect();
    let rmse = (abs_errs.iter().map(|e| e * e).sum::<f64>() / abs_errs.len() as f64).sqrt();
    let max_err = percentile_f64(&abs_errs, 92.0);
    let tol_rmse = (1.5 * res_scale).max(pitch * 0.036).min(min_dim * 0.19);
    let tol_max = (2.6 * res_scale).max(pitch * 0.065).min(min_dim * 0.34);
    if rmse > tol_rmse || max_err > tol_max {
        return None;
    }

    let (area_s, perim_s) = polygon_area_perimeter(pts);
    let circ_s = (4.0 * PI * area_s) / (perim_s * perim_s).max(1e-8);
    let (_, _, cr_s, c_rel_rmse, _) = fit_circle_kasa(pts);
    let c_rmse = c_rel_rmse * cr_s;
    if circ_s >= 0.83 && c_rmse < rmse * 0.92 && min_dim < pitch * 0.35 {
        return None;
    }

    Some((r_est, rmse))
}

pub fn fit_clipped_halftone_dot(
    pts: &[[f64; 2]],
    lat: &LatticeParams,
    pos_dots: &[(f64, f64, f64)], // (cx, cy, r)
    pos_cloud: &PointCloud2D,
    res_scale: f64,
    angle_snap_deg: f64,
) -> Option<(String, f64, f64, usize)> {
    let n = pts.len();
    if n < 8 || pos_dots.is_empty() {
        return None;
    }
    let pitch = lat.pitch;
    let e1 = lat.e1;
    let e2 = lat.e2;
    let u0 = lat.u0;
    let v0 = lat.v0;

    let cx_m = pts.iter().map(|p| p[0]).sum::<f64>() / n as f64;
    let cy_m = pts.iter().map(|p| p[1]).sum::<f64>() / n as f64;
    let u_c = (cx_m * e1[0] + cy_m * e1[1]) / pitch;
    let v_c = (cx_m * e2[0] + cy_m * e2[1]) / pitch;
    let ui0 = (u_c - u0).floor() + u0;
    let vi0 = (v_c - v0).floor() + v0;

    let mut best_site: Option<([f64; 2], f64)> = None;
    let mut best_score = 1e9;
    let k_q = 6usize.min(pos_dots.len());

    for du in [0.0, 1.0] {
        for dv in [0.0, 1.0] {
            let cand = [
                ((ui0 + du) * pitch) * e1[0] + ((vi0 + dv) * pitch) * e2[0],
                ((ui0 + du) * pitch) * e1[1] + ((vi0 + dv) * pitch) * e2[1],
            ];
            let nbrs = pos_cloud.nearest_k(cand, k_q);
            if nbrs[0].0 > pitch * 2.15 {
                continue;
            }
            let mut w_sum = 0.0;
            let mut r_sum = 0.0;
            for &(dist, item_idx) in &nbrs {
                let d = dist.max(1.0);
                let w = 1.0 / d;
                w_sum += w;
                r_sum += w * pos_dots[item_idx].2;
            }
            let r_local = r_sum / w_sum;
            if r_local < 2.0 {
                continue;
            }

            let p_dists: Vec<f64> = pts.iter().map(|p| dist2(*p, cand)).collect();
            let rad_tol = (2.2 * res_scale).max(r_local * 0.085);
            if percentile_f64(&p_dists, 96.0) > r_local + rad_tol {
                continue;
            }
            let on_arc_dists: Vec<f64> = p_dists
                .iter()
                .copied()
                .filter(|&d| (d - r_local).abs() <= rad_tol)
                .collect();
            if (on_arc_dists.len() as f64) / (n as f64) < 0.22 || on_arc_dists.len() < 5 {
                continue;
            }
            let r_fit = median_f64(&on_arc_dists);
            if (r_fit - r_local).abs() > (2.8 * res_scale).max(r_local * 0.14) {
                continue;
            }
            let err = (on_arc_dists.iter().map(|&d| (d - r_fit).powi(2)).sum::<f64>()
                / on_arc_dists.len() as f64)
                .sqrt();
            if err < best_score {
                best_score = err;
                best_site = Some((cand, r_fit));
            }
        }
    }

    let (center, r_fit) = best_site?;
    let (cx, cy) = (center[0], center[1]);
    let cut_tol = (1.6 * res_scale).max(r_fit * 0.065);
    let is_arc: Vec<bool> = pts.iter().map(|p| dist2(*p, center) >= r_fit - cut_tol).collect();
    let arc_cnt = is_arc.iter().filter(|&&b| b).count();
    let cut_cnt = n - arc_cnt;
    if arc_cnt < 5 || cut_cnt < 3 {
        return None;
    }

    let mut best_len = 0usize;
    let mut best_start = 0usize;
    let mut cur_len = 0usize;
    for idx in 0..(2 * n) {
        if is_arc[idx % n] {
            cur_len += 1;
            if cur_len > best_len && cur_len <= n {
                best_len = cur_len;
                best_start = idx + 1 - cur_len;
            }
        } else {
            cur_len = 0;
        }
    }
    if best_len < 5 || best_len >= n - 2 {
        return None;
    }

    let arc_start_i = best_start % n;
    let arc_end_i = (best_start + best_len - 1) % n;
    let mut cut_pts = Vec::new();
    let mut cur = arc_end_i;
    loop {
        cut_pts.push(pts[cur]);
        if cur == arc_start_i {
            break;
        }
        cur = (cur + 1) % n;
    }
    if cut_pts.len() < 3 {
        return None;
    }

    let arc_angs_raw: Vec<f64> = (0..best_len)
        .map(|k| {
            let p = pts[(best_start + k) % n];
            (p[1] - cy).atan2(p[0] - cx)
        })
        .collect();
    let arc_angs = unwrap_angles(&arc_angs_raw);
    let arc_dth = arc_angs[arc_angs.len() - 1] - arc_angs[0];
    if arc_dth.abs() < 15.0_f64.to_radians() {
        return None;
    }
    let ccw_dir = if arc_dth > 0.0 { 1.0 } else { -1.0 };

    let snap_line = |c_l: [f64; 2], mut d_l: [f64; 2]| -> ([f64; 2], [f64; 2]) {
        let ang = d_l[1].atan2(d_l[0]).to_degrees();
        let n45 = (ang / 45.0).round() * 45.0;
        if (ang - n45).abs() <= angle_snap_deg.max(2.5) {
            let rad = n45.to_radians();
            d_l = [rad.cos(), rad.sin()];
        }
        (c_l, d_l)
    };

    let intersect_line_circle = |c_l: [f64; 2], d_l: [f64; 2], ref_pt: [f64; 2]| -> Option<[f64; 2]> {
        let oc = [c_l[0] - cx, c_l[1] - cy];
        let b = 2.0 * (oc[0] * d_l[0] + oc[1] * d_l[1]);
        let c_val = (oc[0] * oc[0] + oc[1] * oc[1]) - r_fit * r_fit;
        let disc = b * b - 4.0 * c_val;
        if disc < 0.0 {
            return None;
        }
        let sq = disc.sqrt();
        let t1 = (-b - sq) * 0.5;
        let t2 = (-b + sq) * 0.5;
        let q1 = [c_l[0] + t1 * d_l[0], c_l[1] + t1 * d_l[1]];
        let q2 = [c_l[0] + t2 * d_l[0], c_l[1] + t2 * d_l[1]];
        if dist2(q1, ref_pt) <= dist2(q2, ref_pt) { Some(q1) } else { Some(q2) }
    };

    let cut_tol_line = (1.5 * res_scale).max(r_fit * 0.055);
    let cp_first = cut_pts[0];
    let cp_last = cut_pts[cut_pts.len() - 1];
    if point_to_segment_max_dist(&cut_pts, cp_first, cp_last) <= cut_tol_line {
        let (c_l, d_l) = fit_line_pca(&cut_pts, cp_first, cp_last);
        let (c_l, d_l) = snap_line(c_l, d_l);
        if let (Some(p_b), Some(p_a)) = (
            intersect_line_circle(c_l, d_l, cp_first),
            intersect_line_circle(c_l, d_l, cp_last),
        ) {
            if dist2(p_a, p_b) > 1.5 {
                let cubics = arc_chain_to_cubics(cx, cy, r_fit, p_a, p_b, ccw_dir);
                if !cubics.is_empty() {
                    let mut out = format!("M{} {}", fmt_num(p_a[0]), fmt_num(p_a[1]));
                    for &(c1, c2, pend) in &cubics {
                        out.push_str(&format!(
                            "C{} {} {} {} {} {}",
                            fmt_num(c1[0]), fmt_num(c1[1]),
                            fmt_num(c2[0]), fmt_num(c2[1]),
                            fmt_num(pend[0]), fmt_num(pend[1]),
                        ));
                    }
                    out.push('Z');
                    return Some((out, cx, cy, cubics.len() + 1));
                }
            }
        }
    }

    // Try 2-line L-corner cut
    let vx = cp_last[0] - cp_first[0];
    let vy = cp_last[1] - cp_first[1];
    let l2 = vx * vx + vy * vy;
    if l2 > 4.0 && cut_pts.len() >= 5 {
        let mut k_corner = 0usize;
        let mut best_d = -1.0;
        for (idx, p) in cut_pts.iter().enumerate() {
            let t = (((p[0] - cp_first[0]) * vx + (p[1] - cp_first[1]) * vy) / l2).clamp(0.0, 1.0);
            let px = cp_first[0] + t * vx;
            let py = cp_first[1] + t * vy;
            let d = (p[0] - px).hypot(p[1] - py);
            if d > best_d {
                best_d = d;
                k_corner = idx;
            }
        }
        if k_corner >= 1 && k_corner <= cut_pts.len() - 2 {
            let seg1 = &cut_pts[..=k_corner];
            let seg2 = &cut_pts[k_corner..];
            if point_to_segment_max_dist(seg1, seg1[0], seg1[seg1.len() - 1]) <= cut_tol_line * 1.2
                && point_to_segment_max_dist(seg2, seg2[0], seg2[seg2.len() - 1]) <= cut_tol_line * 1.2
            {
                let (c1_l, d1_l) = fit_line_pca(seg1, seg1[0], seg1[seg1.len() - 1]);
                let (c1_l, d1_l) = snap_line(c1_l, d1_l);
                let (c2_l, d2_l) = fit_line_pca(seg2, seg2[0], seg2[seg2.len() - 1]);
                let (c2_l, d2_l) = snap_line(c2_l, d2_l);
                if let (Some(v_corner), Some(p_b), Some(p_a)) = (
                    line_intersection(c1_l, d1_l, c2_l, d2_l),
                    intersect_line_circle(c1_l, d1_l, seg1[0]),
                    intersect_line_circle(c2_l, d2_l, seg2[seg2.len() - 1]),
                ) {
                    if dist2(v_corner, cut_pts[k_corner]) <= (4.5 * res_scale).max(r_fit * 0.25) {
                        let cubics = arc_chain_to_cubics(cx, cy, r_fit, p_a, p_b, ccw_dir);
                        if !cubics.is_empty() {
                            let mut out = format!("M{} {}", fmt_num(p_a[0]), fmt_num(p_a[1]));
                            for &(c1, c2, pend) in &cubics {
                                out.push_str(&format!(
                                    "C{} {} {} {} {} {}",
                                    fmt_num(c1[0]), fmt_num(c1[1]),
                                    fmt_num(c2[0]), fmt_num(c2[1]),
                                    fmt_num(pend[0]), fmt_num(pend[1]),
                                ));
                            }
                            if (v_corner[1] - p_b[1]).abs() < 0.025 {
                                out.push_str(&format!("H{}", fmt_num(v_corner[0])));
                            } else if (v_corner[0] - p_b[0]).abs() < 0.025 {
                                out.push_str(&format!("V{}", fmt_num(v_corner[1])));
                            } else {
                                out.push_str(&format!("L{} {}", fmt_num(v_corner[0]), fmt_num(v_corner[1])));
                            }
                            out.push('Z');
                            return Some((out, cx, cy, cubics.len() + 2));
                        }
                    }
                }
            }
        }
    }

    None
}
