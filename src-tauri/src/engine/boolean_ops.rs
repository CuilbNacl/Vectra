use crate::engine::ai_export::{parse_svg_path_ops_with_arc_parts, PathOp};
use crate::engine::math_utils::dist2;
use i_overlay::core::fill_rule::FillRule;
use i_overlay::core::overlay_rule::OverlayRule;
use i_overlay::float::overlay::FloatOverlay;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Deserialize)]
pub struct BooleanOpRequest {
    /// Subject SVG path `d` strings (typically bottom/first selected shape)
    pub subject_paths: Vec<String>,
    /// Clip SVG path `d` strings (remaining selected shapes)
    pub clip_paths: Vec<String>,
    /// "unite" | "subtract" | "intersect" | "exclude"
    pub op: String,
    #[serde(default = "default_flatness")]
    pub flatness: f64,
}

fn default_flatness() -> f64 {
    0.15
}

#[derive(Debug, Clone, Serialize)]
pub struct BooleanOpResult {
    /// Compound SVG `d` string (evenodd outer + holes)
    pub path_d: String,
    pub shape_count: usize,
    pub contour_count: usize,
}

fn eval_cubic(p0: [f64; 2], c1: [f64; 2], c2: [f64; 2], p3: [f64; 2], t: f64) -> [f64; 2] {
    let mt = 1.0 - t;
    let mt2 = mt * mt;
    let t2 = t * t;
    [
        mt2 * mt * p0[0] + 3.0 * mt2 * t * c1[0] + 3.0 * mt * t2 * c2[0] + t2 * t * p3[0],
        mt2 * mt * p0[1] + 3.0 * mt2 * t * c1[1] + 3.0 * mt * t2 * c2[1] + t2 * t * p3[1],
    ]
}

fn flatten_cubic_adaptive(
    p0: [f64; 2],
    c1: [f64; 2],
    c2: [f64; 2],
    p3: [f64; 2],
    tol: f64,
    depth: u32,
    out: &mut Vec<[f64; 2]>,
) {
    // Wang / De Casteljau flatness test
    let ux = (3.0 * c1[0] - 2.0 * p0[0] - p3[0]).abs();
    let uy = (3.0 * c1[1] - 2.0 * p0[1] - p3[1]).abs();
    let vx = (3.0 * c2[0] - 2.0 * p3[0] - p0[0]).abs();
    let vy = (3.0 * c2[1] - 2.0 * p3[1] - p0[1]).abs();
    let err = (ux.max(vx)).hypot(uy.max(vy)) / 4.0;

    if err <= tol || depth >= 10 {
        out.push(p3);
        return;
    }

    let m01 = [(p0[0] + c1[0]) * 0.5, (p0[1] + c1[1]) * 0.5];
    let m12 = [(c1[0] + c2[0]) * 0.5, (c1[1] + c2[1]) * 0.5];
    let m23 = [(c2[0] + p3[0]) * 0.5, (c2[1] + p3[1]) * 0.5];
    let m012 = [(m01[0] + m12[0]) * 0.5, (m01[1] + m12[1]) * 0.5];
    let m123 = [(m12[0] + m23[0]) * 0.5, (m12[1] + m23[1]) * 0.5];
    let mid = [(m012[0] + m123[0]) * 0.5, (m012[1] + m123[1]) * 0.5];

    flatten_cubic_adaptive(p0, m01, m012, mid, tol, depth + 1, out);
    flatten_cubic_adaptive(mid, m123, m23, p3, tol, depth + 1, out);
}

fn path_d_to_contours(d: &str, flatness: f64) -> Result<Vec<Vec<[f64; 2]>>, String> {
    let mut continuations = Vec::new();
    let ops = parse_svg_path_ops_with_arc_parts(d, |i| continuations.push(i));
    let mut continuations = continuations.into_iter().peekable();
    let mut contours: Vec<Vec<[f64; 2]>> = Vec::new();
    let mut cur: Vec<[f64; 2]> = Vec::new();
    let mut pt = [0.0f64; 2];
    let mut start = pt;
    let mut segments = 0;

    let flush = |cur: &mut Vec<[f64; 2]>, contours: &mut Vec<Vec<[f64; 2]>>| {
        if cur.len() >= 3 {
            // Remove consecutive near-duplicates
            let mut clean: Vec<[f64; 2]> = Vec::with_capacity(cur.len());
            for &p in cur.iter() {
                if clean.last().map(|&q| dist2(p, q) > 1e-4).unwrap_or(true) {
                    clean.push(p);
                }
            }
            if clean.len() >= 3 && dist2(clean[0], *clean.last().unwrap()) <= 1e-4 {
                clean.pop();
            }
            if clean.len() >= 3 {
                contours.push(clean);
            }
        }
        cur.clear();
    };

    let flush_unmarked = |cur: &mut Vec<[f64; 2]>, contours: &mut Vec<Vec<[f64; 2]>>, segments, start, end| {
        if dist2(start, end) <= 1e-4 {
            flush(cur, contours);
        } else if segments >= 2 {
            return Err("布尔运算不支持未闭合的子路径".to_string());
        } else {
            cur.clear();
        }
        Ok(())
    };

    for (i, op) in ops.into_iter().enumerate() {
        let new_segment = if continuations.peek() == Some(&i) {
            continuations.next();
            0
        } else {
            1
        };
        match op {
            PathOp::MoveTo(x, y) => {
                flush_unmarked(&mut cur, &mut contours, segments, start, pt)?;
                pt = [x, y];
                start = pt;
                segments = 0;
                cur.push(pt);
            }
            PathOp::LineTo(x, y) => {
                segments += new_segment;
                pt = [x, y];
                cur.push(pt);
            }
            PathOp::CubicTo(x1, y1, x2, y2, x, y) => {
                segments += new_segment;
                let end = [x, y];
                flatten_cubic_adaptive(pt, [x1, y1], [x2, y2], end, flatness, 0, &mut cur);
                pt = end;
            }
            PathOp::Close => {
                flush(&mut cur, &mut contours);
                pt = start;
                cur.push(start);
                segments = 0;
            }
        }
    }
    flush_unmarked(&mut cur, &mut contours, segments, start, pt)?;
    Ok(contours)
}

fn fmt_n(v: f64) -> String {
    let r = (v * 100.0).round() / 100.0;
    if (r - r.round()).abs() < 1e-6 {
        format!("{}", r.round() as i64)
    } else {
        let s = format!("{:.2}", r);
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

/// Fit a single cubic Bezier to a sequence of points with chord-length parameterization & least squares.
fn fit_single_cubic(pts: &[[f64; 2]]) -> ([f64; 2], [f64; 2], f64) {
    let n = pts.len();
    let p0 = pts[0];
    let p3 = pts[n - 1];
    if n <= 2 {
        let c1 = [p0[0] + (p3[0] - p0[0]) / 3.0, p0[1] + (p3[1] - p0[1]) / 3.0];
        let c2 = [p0[0] + 2.0 * (p3[0] - p0[0]) / 3.0, p0[1] + 2.0 * (p3[1] - p0[1]) / 3.0];
        return (c1, c2, 0.0);
    }

    // Chord-length parameterization
    let mut u = vec![0.0f64; n];
    let mut total = 0.0;
    for i in 1..n {
        total += dist2(pts[i - 1], pts[i]);
        u[i] = total;
    }
    if total < 1e-8 {
        return (p0, p3, 0.0);
    }
    for v in &mut u {
        *v /= total;
    }

    // Solve 2x2 least squares for c1, c2 directly (free-endpoint cubic)
    let mut a11 = 0.0;
    let mut a12 = 0.0;
    let mut a22 = 0.0;
    let mut bx1 = 0.0;
    let mut by1 = 0.0;
    let mut bx2 = 0.0;
    let mut by2 = 0.0;

    for i in 1..n - 1 {
        let t = u[i];
        let mt = 1.0 - t;
        let b0 = mt * mt * mt;
        let b1 = 3.0 * mt * mt * t;
        let b2 = 3.0 * mt * t * t;
        let b3 = t * t * t;

        let rx = pts[i][0] - b0 * p0[0] - b3 * p3[0];
        let ry = pts[i][1] - b0 * p0[1] - b3 * p3[1];

        a11 += b1 * b1;
        a12 += b1 * b2;
        a22 += b2 * b2;
        bx1 += b1 * rx;
        by1 += b1 * ry;
        bx2 += b2 * rx;
        by2 += b2 * ry;
    }

    let det = a11 * a22 - a12 * a12;
    let (c1, c2) = if det.abs() > 1e-9 {
        (
            [(a22 * bx1 - a12 * bx2) / det, (a22 * by1 - a12 * by2) / det],
            [(a11 * bx2 - a12 * bx1) / det, (a11 * by2 - a12 * by1) / det],
        )
    } else {
        (
            [p0[0] + (p3[0] - p0[0]) / 3.0, p0[1] + (p3[1] - p0[1]) / 3.0],
            [p0[0] + 2.0 * (p3[0] - p0[0]) / 3.0, p0[1] + 2.0 * (p3[1] - p0[1]) / 3.0],
        )
    };

    let mut max_err = 0.0f64;
    for i in 1..n - 1 {
        let ev = eval_cubic(p0, c1, c2, p3, u[i]);
        let e = dist2(ev, pts[i]);
        if e > max_err {
            max_err = e;
        }
    }
    (c1, c2, max_err)
}

fn fit_curve_run(pts: &[[f64; 2]], tol: f64, out: &mut Vec<PathOp>) {
    let n = pts.len();
    if n < 2 {
        return;
    }
    if n == 2 {
        out.push(PathOp::LineTo(pts[1][0], pts[1][1]));
        return;
    }
    // Check if straight line fits within tolerance
    let p0 = pts[0];
    let p1 = pts[n - 1];
    let dx = p1[0] - p0[0];
    let dy = p1[1] - p0[1];
    let len = dx.hypot(dy);
    if len > 1e-8 {
        let mut max_line_err = 0.0f64;
        for &p in &pts[1..n - 1] {
            let d = ((p[0] - p0[0]) * dy - (p[1] - p0[1]) * dx).abs() / len;
            if d > max_line_err {
                max_line_err = d;
            }
        }
        if max_line_err <= tol * 0.55 {
            out.push(PathOp::LineTo(p1[0], p1[1]));
            return;
        }
    }

    let (c1, c2, err) = fit_single_cubic(pts);
    // Reject wild control points (overshoot guard)
    let chord = dist2(p0, p1).max(1.0);
    let h_ok = dist2(p0, c1) <= chord * 1.5 && dist2(p1, c2) <= chord * 1.5;
    if err <= tol && h_ok {
        out.push(PathOp::CubicTo(c1[0], c1[1], c2[0], c2[1], p1[0], p1[1]));
        return;
    }

    if n <= 4 {
        for &p in &pts[1..] {
            out.push(PathOp::LineTo(p[0], p[1]));
        }
        return;
    }

    // Split at point of worst error (or midpoint if near ends)
    let mut split = n / 2;
    let mut best_d = -1.0;
    for i in 1..n - 1 {
        let t = i as f64 / (n - 1) as f64;
        let ev = eval_cubic(p0, c1, c2, p3_of(pts), t);
        let d = dist2(ev, pts[i]);
        if d > best_d {
            best_d = d;
            split = i;
        }
    }
    split = split.clamp(1, n - 2);
    fit_curve_run(&pts[..=split], tol, out);
    fit_curve_run(&pts[split..], tol, out);
}

#[inline]
fn p3_of(pts: &[[f64; 2]]) -> [f64; 2] {
    pts[pts.len() - 1]
}

/// Convert a closed polygon contour from `i_overlay` back into crisp minimal-anchor
/// `M / L / C / Z` SVG commands (preserving exact corners and refitting smooth curves).
fn contour_to_svg_d(pts: &[[f64; 2]], curve_tol: f64) -> String {
    let n = pts.len();
    if n < 3 {
        return String::new();
    }

    // Identify sharp corners (angle change > 28° or long straight edges)
    let mut corners = Vec::new();
    for i in 0..n {
        let prev = pts[(i + n - 1) % n];
        let curr = pts[i];
        let next = pts[(i + 1) % n];
        let v1 = [curr[0] - prev[0], curr[1] - prev[1]];
        let v2 = [next[0] - curr[0], next[1] - curr[1]];
        let l1 = v1[0].hypot(v1[1]);
        let l2 = v2[0].hypot(v2[1]);
        if l1 < 1e-6 || l2 < 1e-6 {
            continue;
        }
        let cos_a = ((v1[0] * v2[0] + v1[1] * v2[1]) / (l1 * l2)).clamp(-1.0, 1.0);
        let turn_deg = cos_a.acos().to_degrees();
        if turn_deg >= 26.0 || (l1 > 18.0 && turn_deg >= 4.0) || (l2 > 18.0 && turn_deg >= 4.0) {
            corners.push(i);
        }
    }

    let mut ops: Vec<PathOp> = Vec::new();
    if corners.is_empty() {
        // Pure smooth closed loop (e.g., circle / oval): split into 4 quarters for clean 4-anchor Bezier
        let step = (n / 4).max(1);
        let splits = [0, step.min(n - 1), (step * 2).min(n - 1), (step * 3).min(n - 1)];
        ops.push(PathOp::MoveTo(pts[0][0], pts[0][1]));
        for s in 0..4 {
            let a = splits[s];
            let b = if s < 3 { splits[s + 1] } else { 0 };
            let mut seg = Vec::new();
            let mut idx = a;
            loop {
                seg.push(pts[idx]);
                if idx == b && seg.len() > 1 {
                    break;
                }
                idx = (idx + 1) % n;
                if seg.len() > n + 1 {
                    break;
                }
            }
            fit_curve_run(&seg, curve_tol, &mut ops);
        }
        ops.push(PathOp::Close);
    } else {
        let start = corners[0];
        ops.push(PathOp::MoveTo(pts[start][0], pts[start][1]));
        let m = corners.len();
        for c in 0..m {
            let a = corners[c];
            let b = corners[(c + 1) % m];
            let mut seg = Vec::new();
            let mut idx = a;
            loop {
                seg.push(pts[idx]);
                if idx == b && seg.len() > 1 {
                    break;
                }
                idx = (idx + 1) % n;
                if seg.len() > n + 1 {
                    break;
                }
            }
            fit_curve_run(&seg, curve_tol, &mut ops);
        }
        ops.push(PathOp::Close);
    }

    let mut d = String::new();
    for op in ops {
        match op {
            PathOp::MoveTo(x, y) => {
                if !d.is_empty() {
                    d.push(' ');
                }
                d.push_str(&format!("M {} {}", fmt_n(x), fmt_n(y)));
            }
            PathOp::LineTo(x, y) => {
                d.push_str(&format!(" L {} {}", fmt_n(x), fmt_n(y)));
            }
            PathOp::CubicTo(x1, y1, x2, y2, x, y) => {
                d.push_str(&format!(
                    " C {} {} {} {} {} {}",
                    fmt_n(x1),
                    fmt_n(y1),
                    fmt_n(x2),
                    fmt_n(y2),
                    fmt_n(x),
                    fmt_n(y)
                ));
            }
            PathOp::Close => d.push_str(" Z"),
        }
    }
    d
}

fn union_path_regions(paths: &[String], flatness: f64) -> Result<Vec<Vec<[f64; 2]>>, String> {
    let mut regions = Vec::new();
    let empty: Vec<Vec<[f64; 2]>> = Vec::new();
    for d in paths {
        let contours = path_d_to_contours(d, flatness)?;
        if !contours.is_empty() {
            // Normalize each object's even-odd region and its ring orientations.
            let region = FloatOverlay::with_subj_and_clip(&contours, &empty)
                .overlay(OverlayRule::Subject, FillRule::EvenOdd);
            regions.extend(region.into_iter().flatten());
        }
    }
    if regions.is_empty() {
        return Ok(regions);
    }
    // Canonically oriented outer rings add coverage where objects overlap.
    Ok(FloatOverlay::with_subj_and_clip(&regions, &empty)
        .overlay(OverlayRule::Subject, FillRule::NonZero)
        .into_iter()
        .flatten()
        .collect())
}

pub fn boolean_op_paths(req: &BooleanOpRequest) -> Result<BooleanOpResult, String> {
    let flatness = req.flatness.clamp(0.05, 1.5);
    let subj = union_path_regions(&req.subject_paths, flatness)?;
    let clip = union_path_regions(&req.clip_paths, flatness)?;

    if subj.is_empty() {
        return Err("主体图形不包含有效的闭合矢量路径".into());
    }
    if clip.is_empty() {
        return Err("需要至少选择两个有效矢量图形进行布尔运算".into());
    }

    let rule = match req.op.to_lowercase().as_str() {
        "unite" | "union" => OverlayRule::Union,
        "subtract" | "difference" | "minus_front" => OverlayRule::Difference,
        "intersect" | "intersection" => OverlayRule::Intersect,
        "exclude" | "xor" => OverlayRule::Xor,
        other => return Err(format!("不支持的布尔运算类型: {other}")),
    };

    let shapes = FloatOverlay::with_subj_and_clip(&subj, &clip).overlay(rule, FillRule::EvenOdd);

    let mut full_d = String::new();
    let mut contour_count = 0usize;
    let curve_tol = (flatness * 2.2).clamp(0.25, 0.75);

    for shape in &shapes {
        for contour in shape {
            let sub_d = contour_to_svg_d(contour, curve_tol);
            if !sub_d.is_empty() {
                if !full_d.is_empty() {
                    full_d.push(' ');
                }
                full_d.push_str(&sub_d);
                contour_count += 1;
            }
        }
    }

    Ok(BooleanOpResult {
        path_d: full_d,
        shape_count: shapes.len(),
        contour_count,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_boolean_ops_rect_union_subtract_intersect_xor() {
        let a = "M 0 0 L 100 0 L 100 100 L 0 100 Z".to_string();
        let b = "M 50 0 L 150 0 L 150 100 L 50 100 Z".to_string();

        let u = boolean_op_paths(&BooleanOpRequest {
            subject_paths: vec![a.clone()],
            clip_paths: vec![b.clone()],
            op: "unite".into(),
            flatness: 0.15,
        })
        .unwrap();
        assert_eq!(u.shape_count, 1);
        assert!(u.path_d.contains("150"));

        let s = boolean_op_paths(&BooleanOpRequest {
            subject_paths: vec![a.clone()],
            clip_paths: vec![b.clone()],
            op: "subtract".into(),
            flatness: 0.15,
        })
        .unwrap();
        assert_eq!(s.shape_count, 1);
        assert!(!s.path_d.contains("150"));

        let i = boolean_op_paths(&BooleanOpRequest {
            subject_paths: vec![a.clone()],
            clip_paths: vec![b.clone()],
            op: "intersect".into(),
            flatness: 0.15,
        })
        .unwrap();
        assert_eq!(i.shape_count, 1);

        let x = boolean_op_paths(&BooleanOpRequest {
            subject_paths: vec![a],
            clip_paths: vec![b],
            op: "exclude".into(),
            flatness: 0.15,
        })
        .unwrap();
        assert_eq!(x.shape_count, 2);
    }
}


#[cfg(test)]
mod region_tests {
    use super::*;

    #[test]
    fn subtract_unions_overlapping_clip_objects() {
        let req = BooleanOpRequest {
            subject_paths: vec!["M 0 0 L 100 0 L 100 100 L 0 100 Z".into()],
            clip_paths: vec![
                "M 10 20 L 60 20 L 60 80 L 10 80 Z".into(),
                "M 90 20 L 40 20 L 40 80 L 90 80 Z".into(),
            ],
            op: "subtract".into(),
            flatness: 0.15,
        };
        let result = boolean_op_paths(&req).unwrap();
        assert_eq!(result.shape_count, 1, "{}", result.path_d);
        assert_eq!(result.contour_count, 2, "{}", result.path_d);
    }

    #[test]
    fn reject_open_subpaths_and_accept_matching_endpoints() {
        let mut req = BooleanOpRequest {
            subject_paths: vec!["M 0 0 L 100 0 L 100 100 L 0 100 M 1 1 Z".into()],
            clip_paths: vec!["M 10 10 L 20 10 L 20 20 Z".into()],
            op: "subtract".into(),
            flatness: 0.15,
        };
        assert!(boolean_op_paths(&req).unwrap_err().contains("未闭合"));
        req.subject_paths[0] = "M 0 0 L 100 0 L 100 100 L 0 100 L 0 0 M 150 50 A 20 20 0 1 1 160 50".into();
        assert_eq!(boolean_op_paths(&req).unwrap().contour_count, 2);
    }
}
