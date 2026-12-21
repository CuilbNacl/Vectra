use std::f64::consts::PI;

#[inline]
pub fn fmt_num(v: f64) -> String {
    let mut s = format!("{:.2}", v);
    if s.contains('.') {
        while s.ends_with('0') {
            s.pop();
        }
        if s.ends_with('.') {
            s.pop();
        }
    }
    if s == "-0" || s.is_empty() {
        "0".to_string()
    } else {
        s
    }
}

#[inline]
pub fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

#[inline]
pub fn hypot2(dx: f64, dy: f64) -> f64 {
    dx.hypot(dy)
}

#[inline]
pub fn dist2(a: [f64; 2], b: [f64; 2]) -> f64 {
    (b[0] - a[0]).hypot(b[1] - a[1])
}

#[inline]
pub fn unit_tangent(v: [f64; 2]) -> [f64; 2] {
    let n = v[0].hypot(v[1]);
    if n < 1e-10 {
        [1.0, 0.0]
    } else {
        [v[0] / n, v[1] / n]
    }
}

#[inline]
pub fn turn_angle_deg(p_prev: [f64; 2], p_curr: [f64; 2], p_next: [f64; 2]) -> f64 {
    let v1 = unit_tangent([p_curr[0] - p_prev[0], p_curr[1] - p_prev[1]]);
    let v2 = unit_tangent([p_next[0] - p_curr[0], p_next[1] - p_curr[1]]);
    let dot = (v1[0] * v2[0] + v1[1] * v2[1]).clamp(-1.0, 1.0);
    dot.acos().to_degrees()
}

pub fn polygon_area_perimeter(pts: &[[f64; 2]]) -> (f64, f64) {
    let n = pts.len();
    if n < 2 {
        return (0.0, 0.0);
    }
    let mut cross_sum = 0.0;
    let mut perim = 0.0;
    for i in 0..n {
        let p0 = pts[i];
        let p1 = pts[(i + 1) % n];
        cross_sum += p0[0] * p1[1] - p0[1] * p1[0];
        perim += (p1[0] - p0[0]).hypot(p1[1] - p0[1]);
    }
    (0.5 * cross_sum.abs(), perim)
}

pub fn chain_arc_length(pts: &[[f64; 2]]) -> f64 {
    if pts.len() < 2 {
        return 0.0;
    }
    let mut total = 0.0;
    for w in pts.windows(2) {
        total += (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]);
    }
    total
}

/// Andrew's monotone chain 2D convex hull (CCW, without duplicated endpoint)
pub fn convex_hull(pts: &[[f64; 2]]) -> Vec<[f64; 2]> {
    let n = pts.len();
    if n <= 3 {
        return pts.to_vec();
    }
    let mut sorted = pts.to_vec();
    sorted.sort_by(|a, b| {
        a[0].partial_cmp(&b[0])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a[1].partial_cmp(&b[1]).unwrap_or(std::cmp::Ordering::Equal))
    });
    sorted.dedup_by(|a, b| (a[0] - b[0]).abs() < 1e-12 && (a[1] - b[1]).abs() < 1e-12);
    if sorted.len() <= 2 {
        return sorted;
    }

    let cross = |o: [f64; 2], a: [f64; 2], b: [f64; 2]| -> f64 {
        (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    };

    let mut lower: Vec<[f64; 2]> = Vec::with_capacity(sorted.len());
    for &p in &sorted {
        while lower.len() >= 2 && cross(lower[lower.len() - 2], lower[lower.len() - 1], p) <= 0.0 {
            lower.pop();
        }
        lower.push(p);
    }

    let mut upper: Vec<[f64; 2]> = Vec::with_capacity(sorted.len());
    for &p in sorted.iter().rev() {
        while upper.len() >= 2 && cross(upper[upper.len() - 2], upper[upper.len() - 1], p) <= 0.0 {
            upper.pop();
        }
        upper.push(p);
    }

    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

pub fn polygon_solidity(pts: &[[f64; 2]], area: f64) -> f64 {
    if pts.len() < 4 {
        return 1.0;
    }
    let hull = convex_hull(pts);
    let (h_area, _) = polygon_area_perimeter(&hull);
    area / h_area.max(1e-6)
}

/// Minimum-area bounding rectangle via convex hull edge orientations:
/// returns (cx, cy, width, height, angle_deg).
pub fn min_area_rect(pts: &[[f64; 2]]) -> (f64, f64, f64, f64, f64) {
    let hull = convex_hull(pts);
    let m = hull.len();
    if m == 0 {
        return (0.0, 0.0, 0.0, 0.0, 0.0);
    }
    if m == 1 {
        return (hull[0][0], hull[0][1], 0.0, 0.0, 0.0);
    }
    if m == 2 {
        let cx = 0.5 * (hull[0][0] + hull[1][0]);
        let cy = 0.5 * (hull[0][1] + hull[1][1]);
        let dx = hull[1][0] - hull[0][0];
        let dy = hull[1][1] - hull[0][1];
        return (cx, cy, dx.hypot(dy), 0.0, dy.atan2(dx).to_degrees());
    }

    let mut best_area = f64::INFINITY;
    let mut best = (0.0, 0.0, 0.0, 0.0, 0.0);

    for i in 0..m {
        let p0 = hull[i];
        let p1 = hull[(i + 1) % m];
        let dx = p1[0] - p0[0];
        let dy = p1[1] - p0[1];
        let len = dx.hypot(dy);
        if len < 1e-10 {
            continue;
        }
        let ux = dx / len;
        let uy = dy / len;
        let vx = -uy;
        let vy = ux;

        let mut min_u = f64::INFINITY;
        let mut max_u = f64::NEG_INFINITY;
        let mut min_v = f64::INFINITY;
        let mut max_v = f64::NEG_INFINITY;
        for &p in &hull {
            let u = p[0] * ux + p[1] * uy;
            let v = p[0] * vx + p[1] * vy;
            if u < min_u { min_u = u; }
            if u > max_u { max_u = u; }
            if v < min_v { min_v = v; }
            if v > max_v { max_v = v; }
        }
        let rw = max_u - min_u;
        let rh = max_v - min_v;
        let area = rw * rh;
        if area < best_area {
            best_area = area;
            let cu = 0.5 * (min_u + max_u);
            let cv = 0.5 * (min_v + max_v);
            let cx = cu * ux + cv * vx;
            let cy = cu * uy + cv * vy;
            let (rw, rh, ang) = fold_rect_angle(rw, rh, uy.atan2(ux).to_degrees());
            best = (cx, cy, rw, rh, ang);
        }
    }
    best
}

pub(super) fn fold_rect_angle(w: f64, h: f64, angle: f64) -> (f64, f64, f64) {
    let turns = (angle / 90.0).floor() as i32;
    let (w, h) = if turns % 2 == 0 { (w, h) } else { (h, w) };
    (w, h, angle.rem_euclid(90.0))
}

/// Closed-contour Douglas-Peucker matching OpenCV's cv2.approxPolyDP(..., closed=True),
/// returning both simplified vertices and their exact ascending indices in `pts`.
pub fn approx_poly_dp_closed_with_indices(pts: &[[f64; 2]], epsilon: f64) -> (Vec<[f64; 2]>, Vec<usize>) {
    let n = pts.len();
    if n <= 3 || epsilon <= 0.0 {
        return (pts.to_vec(), (0..n).collect());
    }

    let mut a = 0usize;
    let mut b = 0usize;
    let mut max_d2 = -1.0;
    for i in 0..n {
        let d2 = (pts[i][0] - pts[0][0]).powi(2) + (pts[i][1] - pts[0][1]).powi(2);
        if d2 > max_d2 {
            max_d2 = d2;
            a = i;
        }
    }
    max_d2 = -1.0;
    for i in 0..n {
        let d2 = (pts[i][0] - pts[a][0]).powi(2) + (pts[i][1] - pts[a][1]).powi(2);
        if d2 > max_d2 {
            max_d2 = d2;
            b = i;
        }
    }
    if a == b {
        return (vec![pts[0]], vec![0]);
    }

    let eps2 = epsilon * epsilon;
    let mut keep = vec![false; n];
    keep[a] = true;
    keep[b] = true;

    let mut stack: Vec<(usize, usize)> = vec![(a, b), (b, a)];
    while let Some((i0, i1)) = stack.pop() {
        let p0 = pts[i0];
        let p1 = pts[i1];
        let dx = p1[0] - p0[0];
        let dy = p1[1] - p0[1];
        let l2 = dx * dx + dy * dy;

        let mut best_idx = i0;
        let mut best_d2 = -1.0;
        let mut cur = (i0 + 1) % n;
        while cur != i1 {
            let p = pts[cur];
            let d2 = if l2 < 1e-12 {
                (p[0] - p0[0]).powi(2) + (p[1] - p0[1]).powi(2)
            } else {
                let cross = (p[0] - p0[0]) * dy - (p[1] - p0[1]) * dx;
                (cross * cross) / l2
            };
            if d2 > best_d2 {
                best_d2 = d2;
                best_idx = cur;
            }
            cur = (cur + 1) % n;
        }

        if best_d2 > eps2 && best_idx != i0 && best_idx != i1 {
            keep[best_idx] = true;
            stack.push((i0, best_idx));
            stack.push((best_idx, i1));
        }
    }

    let mut out_pts = Vec::new();
    let mut out_idx = Vec::new();
    for i in 0..n {
        if keep[i] {
            out_pts.push(pts[i]);
            out_idx.push(i);
        }
    }
    (out_pts, out_idx)
}

pub fn approx_poly_dp_closed(pts: &[[f64; 2]], epsilon: f64) -> Vec<[f64; 2]> {
    approx_poly_dp_closed_with_indices(pts, epsilon).0
}

/// Zero-panic 2D point cloud queries (handles arbitrarily many collinear/duplicate points safely)
#[derive(Debug, Clone)]
pub struct PointCloud2D {
    pts: Vec<[f64; 2]>,
}

impl PointCloud2D {
    pub fn new(pts: Vec<[f64; 2]>) -> Self {
        Self { pts }
    }

    pub fn nearest_one(&self, q: [f64; 2]) -> Option<(f64, usize)> {
        let mut best_d2 = f64::INFINITY;
        let mut best_i = 0usize;
        for (i, p) in self.pts.iter().enumerate() {
            let dx = p[0] - q[0];
            let dy = p[1] - q[1];
            let d2 = dx * dx + dy * dy;
            if d2 < best_d2 {
                best_d2 = d2;
                best_i = i;
            }
        }
        if self.pts.is_empty() {
            None
        } else {
            Some((best_d2.sqrt(), best_i))
        }
    }

    pub fn nearest_k(&self, q: [f64; 2], k: usize) -> Vec<(f64, usize)> {
        let k = k.min(self.pts.len());
        if k == 0 {
            return Vec::new();
        }
        let mut buf: Vec<(f64, usize)> = Vec::with_capacity(k + 1);
        for (i, p) in self.pts.iter().enumerate() {
            let dx = p[0] - q[0];
            let dy = p[1] - q[1];
            let d2 = dx * dx + dy * dy;
            if buf.len() < k || d2 < buf[buf.len() - 1].0 {
                let pos = buf
                    .binary_search_by(|a| a.0.partial_cmp(&d2).unwrap_or(std::cmp::Ordering::Equal))
                    .unwrap_or_else(|e| e);
                buf.insert(pos, (d2, i));
                if buf.len() > k {
                    buf.pop();
                }
            }
        }
        for item in &mut buf {
            item.0 = item.0.sqrt();
        }
        buf
    }

    pub fn count_within_radius(&self, q: [f64; 2], radius: f64) -> usize {
        let r2 = radius * radius;
        let mut cnt = 0usize;
        for p in &self.pts {
            let dx = p[0] - q[0];
            let dy = p[1] - q[1];
            if dx * dx + dy * dy <= r2 {
                cnt += 1;
            }
        }
        cnt
    }
}

/// Kasa algebraic circle fit: returns (cx, cy, r, rel_rmse, rel_max)
pub fn fit_circle_kasa(pts: &[[f64; 2]]) -> (f64, f64, f64, f64, f64) {
    let n = pts.len();
    if n == 0 {
        return (0.0, 0.0, 0.0, 999.0, 999.0);
    }
    let nf = n as f64;
    let mut mx = 0.0;
    let mut my = 0.0;
    for p in pts {
        mx += p[0];
        my += p[1];
    }
    mx /= nf;
    my /= nf;

    let mut suu = 0.0;
    let mut suv = 0.0;
    let mut svv = 0.0;
    let mut suuu_suvv = 0.0;
    let mut svvv_svuu = 0.0;
    for p in pts {
        let u = p[0] - mx;
        let v = p[1] - my;
        let z = u * u + v * v;
        suu += u * u;
        suv += u * v;
        svv += v * v;
        suuu_suvv += u * z;
        svvv_svuu += v * z;
    }

    let det = suu * svv - suv * suv;
    let (cx, cy) = if det.abs() < 1e-10 {
        (mx, my)
    } else {
        let uc = 0.5 * (suuu_suvv * svv - svvv_svuu * suv) / det;
        let vc = 0.5 * (svvv_svuu * suu - suuu_suvv * suv) / det;
        (mx + uc, my + vc)
    };

    let mut sum_d = 0.0;
    for p in pts {
        sum_d += (p[0] - cx).hypot(p[1] - cy);
    }
    let r = sum_d / nf;
    if r < 1e-6 {
        return (cx, cy, 0.0, 999.0, 999.0);
    }

    let mut err_sq = 0.0;
    let mut max_err = 0.0f64;
    for p in pts {
        let err = ((p[0] - cx).hypot(p[1] - cy) - r).abs();
        err_sq += err * err;
        if err > max_err {
            max_err = err;
        }
    }
    let rel_rmse = (err_sq / nf).sqrt() / r;
    let rel_max = max_err / r;
    (cx, cy, r, rel_rmse, rel_max)
}

pub fn circle_to_bezier4_d(cx: f64, cy: f64, r: f64, ccw: bool) -> String {
    let k = 0.5522847498 * r;
    if !ccw {
        format!(
            "M{} {}C{} {} {} {} {} {}C{} {} {} {} {} {}C{} {} {} {} {} {}C{} {} {} {} {} {}Z",
            fmt_num(cx + r), fmt_num(cy),
            fmt_num(cx + r), fmt_num(cy + k), fmt_num(cx + k), fmt_num(cy + r), fmt_num(cx), fmt_num(cy + r),
            fmt_num(cx - k), fmt_num(cy + r), fmt_num(cx - r), fmt_num(cy + k), fmt_num(cx - r), fmt_num(cy),
            fmt_num(cx - r), fmt_num(cy - k), fmt_num(cx - k), fmt_num(cy - r), fmt_num(cx), fmt_num(cy - r),
            fmt_num(cx + k), fmt_num(cy - r), fmt_num(cx + r), fmt_num(cy - k), fmt_num(cx + r), fmt_num(cy),
        )
    } else {
        format!(
            "M{} {}C{} {} {} {} {} {}C{} {} {} {} {} {}C{} {} {} {} {} {}C{} {} {} {} {} {}Z",
            fmt_num(cx + r), fmt_num(cy),
            fmt_num(cx + r), fmt_num(cy - k), fmt_num(cx + k), fmt_num(cy - r), fmt_num(cx), fmt_num(cy - r),
            fmt_num(cx - k), fmt_num(cy - r), fmt_num(cx - r), fmt_num(cy - k), fmt_num(cx - r), fmt_num(cy),
            fmt_num(cx - r), fmt_num(cy + k), fmt_num(cx - k), fmt_num(cy + r), fmt_num(cx), fmt_num(cy + r),
            fmt_num(cx + k), fmt_num(cy + r), fmt_num(cx + r), fmt_num(cy + k), fmt_num(cx + r), fmt_num(cy),
        )
    }
}

pub fn rect_to_path_d(cx: f64, cy: f64, w: f64, h: f64, angle_deg: f64) -> String {
    let rad = angle_deg.to_radians();
    let (sa, ca) = rad.sin_cos();
    let hw = w * 0.5;
    let hh = h * 0.5;
    let corners = [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)];
    let pts: Vec<[f64; 2]> = corners
        .iter()
        .map(|&(x, y)| [cx + x * ca - y * sa, cy + x * sa + y * ca])
        .collect();
    let mut out = format!("M{} {}", fmt_num(pts[0][0]), fmt_num(pts[0][1]));
    for i in 1..4 {
        let p0 = pts[i - 1];
        let p1 = pts[i];
        if (p1[1] - p0[1]).abs() < 0.015 {
            out.push_str(&format!("H{}", fmt_num(p1[0])));
        } else if (p1[0] - p0[0]).abs() < 0.015 {
            out.push_str(&format!("V{}", fmt_num(p1[1])));
        } else {
            out.push_str(&format!("L{} {}", fmt_num(p1[0]), fmt_num(p1[1])));
        }
    }
    out.push('Z');
    out
}

pub fn point_to_segment_max_dist(pts: &[[f64; 2]], p0: [f64; 2], p1: [f64; 2]) -> f64 {
    if pts.is_empty() {
        return 0.0;
    }
    let vx = p1[0] - p0[0];
    let vy = p1[1] - p0[1];
    let l2 = vx * vx + vy * vy;
    let mut max_d = 0.0f64;
    if l2 < 1e-10 {
        for p in pts {
            let d = (p[0] - p0[0]).hypot(p[1] - p0[1]);
            if d > max_d { max_d = d; }
        }
        return max_d;
    }
    for p in pts {
        let wx = p[0] - p0[0];
        let wy = p[1] - p0[1];
        let t = ((wx * vx + wy * vy) / l2).clamp(0.0, 1.0);
        let px = p0[0] + t * vx;
        let py = p0[1] + t * vy;
        let d = (p[0] - px).hypot(p[1] - py);
        if d > max_d { max_d = d; }
    }
    max_d
}

pub fn point_to_line_max_dist(pts: &[[f64; 2]], center: [f64; 2], d: [f64; 2]) -> f64 {
    let mut max_d = 0.0f64;
    for p in pts {
        let wx = p[0] - center[0];
        let wy = p[1] - center[1];
        let cross = (wx * d[1] - wy * d[0]).abs();
        if cross > max_d { max_d = cross; }
    }
    max_d
}

pub fn line_intersection(p1: [f64; 2], d1: [f64; 2], p2: [f64; 2], d2: [f64; 2]) -> Option<[f64; 2]> {
    let cross = d1[0] * d2[1] - d1[1] * d2[0];
    if cross.abs() < 1e-5 {
        return None;
    }
    let diff = [p2[0] - p1[0], p2[1] - p1[1]];
    let t = (diff[0] * d2[1] - diff[1] * d2[0]) / cross;
    Some([p1[0] + t * d1[0], p1[1] + t * d1[1]])
}

/// Exact analytical eigenvectors of 2x2 symmetric matrix [[a, b], [b, c]].
/// Returns (eigvec_minor, eigvec_major) corresponding to (lambda_min, lambda_max).
pub fn symmetric_2x2_eigvecs(a: f64, b: f64, c: f64) -> ([f64; 2], [f64; 2]) {
    let tr = a + c;
    let diff = a - c;
    let disc = (diff * diff + 4.0 * b * b).sqrt();
    let lam_max = 0.5 * (tr + disc);
    let u_maj = if b.abs() > 1e-12 {
        unit_tangent([lam_max - c, b])
    } else if a >= c {
        [1.0, 0.0]
    } else {
        [0.0, 1.0]
    };
    let u_min = [-u_maj[1], u_maj[0]];
    (u_min, u_maj)
}

pub fn fit_line_pca(pts: &[[f64; 2]], p_start: [f64; 2], p_end: [f64; 2]) -> ([f64; 2], [f64; 2]) {
    let n = pts.len();
    if n < 4 {
        return (
            [0.5 * (p_start[0] + p_end[0]), 0.5 * (p_start[1] + p_end[1])],
            unit_tangent([p_end[0] - p_start[0], p_end[1] - p_start[1]]),
        );
    }
    let trim = (n / 8).min(6);
    let core = if n >= 2 * trim + 4 {
        &pts[trim..n - trim]
    } else {
        pts
    };
    let cf = core.len() as f64;
    let mut cx = 0.0;
    let mut cy = 0.0;
    for p in core {
        cx += p[0];
        cy += p[1];
    }
    cx /= cf;
    cy /= cf;

    let mut sxx = 0.0;
    let mut sxy = 0.0;
    let mut syy = 0.0;
    for p in core {
        let dx = p[0] - cx;
        let dy = p[1] - cy;
        sxx += dx * dx;
        sxy += dx * dy;
        syy += dy * dy;
    }
    let (_, mut d) = symmetric_2x2_eigvecs(sxx, sxy, syy);
    let seg = [p_end[0] - p_start[0], p_end[1] - p_start[1]];
    if d[0] * seg[0] + d[1] * seg[1] < 0.0 {
        d = [-d[0], -d[1]];
    }
    ([cx, cy], unit_tangent(d))
}

pub fn arc_to_cubic(cx: f64, cy: f64, r: f64, p_start: [f64; 2], p_end: [f64; 2]) -> ([f64; 2], [f64; 2], [f64; 2]) {
    let th1 = (p_start[1] - cy).atan2(p_start[0] - cx);
    let th2 = (p_end[1] - cy).atan2(p_end[0] - cx);
    let dth = (th2 - th1 + PI).rem_euclid(2.0 * PI) - PI;
    let h = (4.0 / 3.0) * r * (dth.abs() * 0.25).tan();
    let sgn = if dth >= 0.0 { 1.0 } else { -1.0 };
    let t0 = [-th1.sin() * sgn, th1.cos() * sgn];
    let t3 = [-th2.sin() * sgn, th2.cos() * sgn];
    let c1 = [p_start[0] + t0[0] * h, p_start[1] + t0[1] * h];
    let c2 = [p_end[0] - t3[0] * h, p_end[1] - t3[1] * h];
    (c1, c2, p_end)
}

pub fn arc_chain_to_cubics(
    cx: f64,
    cy: f64,
    r: f64,
    p_start: [f64; 2],
    p_end: [f64; 2],
    ccw_dir: f64,
) -> Vec<([f64; 2], [f64; 2], [f64; 2])> {
    let th1 = (p_start[1] - cy).atan2(p_start[0] - cx);
    let th2 = (p_end[1] - cy).atan2(p_end[0] - cx);
    let dth = if ccw_dir >= 0.0 {
        (th2 - th1).rem_euclid(2.0 * PI)
    } else {
        -((th1 - th2).rem_euclid(2.0 * PI))
    };
    if dth.abs() < 1e-4 {
        return Vec::new();
    }
    let n_seg = ((dth.abs() / (PI * 0.52)).ceil() as usize).max(1);
    let step = dth / (n_seg as f64);
    let mut cubics = Vec::with_capacity(n_seg);
    for k in 0..n_seg {
        let a0 = th1 + (k as f64) * step;
        let a1 = th1 + ((k + 1) as f64) * step;
        let q0 = if k == 0 {
            p_start
        } else {
            [cx + r * a0.cos(), cy + r * a0.sin()]
        };
        let q3 = if k == n_seg - 1 {
            p_end
        } else {
            [cx + r * a1.cos(), cy + r * a1.sin()]
        };
        let h = (4.0 / 3.0) * r * (step.abs() * 0.25).tan();
        let sgn = if step >= 0.0 { 1.0 } else { -1.0 };
        let t0 = [-a0.sin() * sgn, a0.cos() * sgn];
        let t3 = [-a1.sin() * sgn, a1.cos() * sgn];
        cubics.push((
            [q0[0] + t0[0] * h, q0[1] + t0[1] * h],
            [q3[0] - t3[0] * h, q3[1] - t3[1] * h],
            q3,
        ));
    }
    cubics
}

pub fn unwrap_angles(angs: &[f64]) -> Vec<f64> {
    if angs.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(angs.len());
    out.push(angs[0]);
    for i in 1..angs.len() {
        let mut d = angs[i] - angs[i - 1];
        d = (d + PI).rem_euclid(2.0 * PI) - PI;
        out.push(out[i - 1] + d);
    }
    out
}

pub fn contour_ortho_ratio(pts: &[[f64; 2]], tol_deg: f64) -> f64 {
    let n = pts.len();
    if n < 4 {
        return 0.0;
    }
    let step = (n / 12).clamp(1, 3);
    let mut total = 0.0;
    let mut ortho_len = 0.0;
    for i in 0..n {
        let p0 = pts[i];
        let p1 = pts[(i + step) % n];
        let dx = p1[0] - p0[0];
        let dy = p1[1] - p0[1];
        let len = dx.hypot(dy);
        total += len;
        let ang = dy.atan2(dx).to_degrees().abs() % 90.0;
        let dev = ang.min(90.0 - ang);
        if dev <= tol_deg {
            ortho_len += len;
        }
    }
    if total < 1e-6 {
        0.0
    } else {
        ortho_len / total
    }
}

pub fn count_rectilinear_runs(pts: &[[f64; 2]], tol_deg: f64, min_run_px: f64) -> usize {
    let approx = approx_poly_dp_closed(pts, (min_run_px * 0.35).max(0.8));
    let m = approx.len();
    if m < 4 {
        return 0;
    }
    let mut runs = 0;
    for i in 0..m {
        let p0 = approx[i];
        let p1 = approx[(i + 1) % m];
        let dx = p1[0] - p0[0];
        let dy = p1[1] - p0[1];
        let seg = dx.hypot(dy);
        if seg < min_run_px {
            continue;
        }
        let ang = dy.atan2(dx).to_degrees().abs() % 90.0;
        if ang.min(90.0 - ang) <= tol_deg {
            runs += 1;
        }
    }
    runs
}

pub fn percentile_f64(vals: &[f64], p: f64) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    let mut sorted = vals.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = sorted.len();
    if n == 1 {
        return sorted[0];
    }
    let pos = (p.clamp(0.0, 100.0) / 100.0) * ((n - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - (lo as f64);
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

pub fn median_f64(vals: &[f64]) -> f64 {
    percentile_f64(vals, 50.0)
}


#[cfg(test)]
mod rect_tests {
    use super::*;

    #[test]
    fn halftone_rectangle_angle_folding_preserves_axes() {
        assert_eq!(fold_rect_angle(12.0, 3.0, 90.0), (3.0, 12.0, 0.0));
        assert_eq!(fold_rect_angle(12.0, 3.0, -45.0), (3.0, 12.0, 45.0));
        assert_eq!(fold_rect_angle(12.0, 3.0, 180.0), (12.0, 3.0, 0.0));

        let (_, _, w, h, angle) = min_area_rect(&[[0.0, 0.0], [3.0, 0.0], [3.0, 12.0], [0.0, 12.0]]);
        assert_eq!((w, h, angle), (3.0, 12.0, 0.0));
    }
}
