use serde::Deserialize;
use std::collections::HashMap;
use std::f64::consts::PI;

#[derive(Debug, Clone, Deserialize)]
pub struct AiPathItem {
    pub d: String,
    #[serde(default)]
    pub fill: Option<String>,
    #[serde(default)]
    pub fill_rule: Option<String>,
    #[serde(default)]
    pub stroke: Option<String>,
    #[serde(default)]
    pub stroke_width: Option<f64>,
    #[serde(default)]
    pub opacity: Option<f64>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct AiLayer {
    pub id: String,
    pub name: String,
    #[serde(default = "default_true")]
    pub visible: bool,
    #[serde(default)]
    pub items: Vec<AiPathItem>,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone)]
pub enum PathOp {
    MoveTo(f64, f64),
    LineTo(f64, f64),
    CubicTo(f64, f64, f64, f64, f64, f64),
    Close,
}

/// Complete SVG path `d` parser supporting M/m/L/l/H/h/V/v/C/c/S/s/Q/q/T/t/A/a/Z/z
/// Outputs normalized absolute MoveTo / LineTo / CubicTo / Close operations.
pub fn parse_svg_path_ops(d: &str) -> Vec<PathOp> {
    parse_svg_path_ops_with_arc_parts(d, |_| {})
}

pub(super) fn parse_svg_path_ops_with_arc_parts(
    d: &str,
    mut on_arc_continuation: impl FnMut(usize),
) -> Vec<PathOp> {
    let bytes = d.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;

    let skip_sep = |idx: &mut usize| {
        while *idx < n {
            let b = bytes[*idx];
            if b == b' ' || b == b',' || b == b'\t' || b == b'\r' || b == b'\n' {
                *idx += 1;
            } else {
                break;
            }
        }
    };

    let parse_num = |idx: &mut usize| -> Option<f64> {
        skip_sep(idx);
        if *idx >= n {
            return None;
        }
        let start = *idx;
        if bytes[*idx] == b'+' || bytes[*idx] == b'-' {
            *idx += 1;
        }
        let mut has_digit = false;
        while *idx < n && bytes[*idx].is_ascii_digit() {
            has_digit = true;
            *idx += 1;
        }
        if *idx < n && bytes[*idx] == b'.' {
            *idx += 1;
            while *idx < n && bytes[*idx].is_ascii_digit() {
                has_digit = true;
                *idx += 1;
            }
        }
        if !has_digit {
            *idx = start;
            return None;
        }
        if *idx < n && (bytes[*idx] == b'e' || bytes[*idx] == b'E') {
            let exp_pos = *idx;
            *idx += 1;
            if *idx < n && (bytes[*idx] == b'+' || bytes[*idx] == b'-') {
                *idx += 1;
            }
            let mut exp_digits = false;
            while *idx < n && bytes[*idx].is_ascii_digit() {
                exp_digits = true;
                *idx += 1;
            }
            if !exp_digits {
                *idx = exp_pos;
            }
        }
        d[start..*idx].parse::<f64>().ok()
    };

    let parse_flag = |idx: &mut usize| -> Option<bool> {
        skip_sep(idx);
        if *idx >= n {
            return None;
        }
        match bytes[*idx] {
            b'0' => {
                *idx += 1;
                Some(false)
            }
            b'1' => {
                *idx += 1;
                Some(true)
            }
            _ => None,
        }
    };

    let mut ops = Vec::new();
    let mut cmd: u8 = 0;
    let mut cx = 0.0f64;
    let mut cy = 0.0f64;
    let mut sx = 0.0f64;
    let mut sy = 0.0f64;
    let mut last_ctrl: Option<(f64, f64)> = None;
    let mut last_quad: Option<(f64, f64)> = None;

    loop {
        skip_sep(&mut i);
        if i >= n {
            break;
        }
        let b = bytes[i];
        if b.is_ascii_alphabetic() {
            cmd = b;
            i += 1;
        } else if cmd == 0 {
            break;
        }

        match cmd {
            b'M' | b'm' => {
                let Some(x) = parse_num(&mut i) else { break };
                let Some(y) = parse_num(&mut i) else { break };
                if cmd == b'm' {
                    cx += x;
                    cy += y;
                } else {
                    cx = x;
                    cy = y;
                }
                sx = cx;
                sy = cy;
                ops.push(PathOp::MoveTo(cx, cy));
                last_ctrl = None;
                last_quad = None;
                cmd = if cmd == b'm' { b'l' } else { b'L' };
            }
            b'L' | b'l' => {
                let Some(x) = parse_num(&mut i) else { break };
                let Some(y) = parse_num(&mut i) else { break };
                if cmd == b'l' {
                    cx += x;
                    cy += y;
                } else {
                    cx = x;
                    cy = y;
                }
                ops.push(PathOp::LineTo(cx, cy));
                last_ctrl = None;
                last_quad = None;
            }
            b'H' | b'h' => {
                let Some(x) = parse_num(&mut i) else { break };
                cx = if cmd == b'h' { cx + x } else { x };
                ops.push(PathOp::LineTo(cx, cy));
                last_ctrl = None;
                last_quad = None;
            }
            b'V' | b'v' => {
                let Some(y) = parse_num(&mut i) else { break };
                cy = if cmd == b'v' { cy + y } else { y };
                ops.push(PathOp::LineTo(cx, cy));
                last_ctrl = None;
                last_quad = None;
            }
            b'C' | b'c' => {
                let (Some(x1), Some(y1), Some(x2), Some(y2), Some(x), Some(y)) = (
                    parse_num(&mut i),
                    parse_num(&mut i),
                    parse_num(&mut i),
                    parse_num(&mut i),
                    parse_num(&mut i),
                    parse_num(&mut i),
                ) else {
                    break;
                };
                let (ax1, ay1, ax2, ay2, ax, ay) = if cmd == b'c' {
                    (cx + x1, cy + y1, cx + x2, cy + y2, cx + x, cy + y)
                } else {
                    (x1, y1, x2, y2, x, y)
                };
                ops.push(PathOp::CubicTo(ax1, ay1, ax2, ay2, ax, ay));
                last_ctrl = Some((ax2, ay2));
                last_quad = None;
                cx = ax;
                cy = ay;
            }
            b'S' | b's' => {
                let (Some(x2), Some(y2), Some(x), Some(y)) = (
                    parse_num(&mut i),
                    parse_num(&mut i),
                    parse_num(&mut i),
                    parse_num(&mut i),
                ) else {
                    break;
                };
                let (ax1, ay1) = match last_ctrl {
                    Some((px, py)) => (2.0 * cx - px, 2.0 * cy - py),
                    None => (cx, cy),
                };
                let (ax2, ay2, ax, ay) = if cmd == b's' {
                    (cx + x2, cy + y2, cx + x, cy + y)
                } else {
                    (x2, y2, x, y)
                };
                ops.push(PathOp::CubicTo(ax1, ay1, ax2, ay2, ax, ay));
                last_ctrl = Some((ax2, ay2));
                last_quad = None;
                cx = ax;
                cy = ay;
            }
            b'Q' | b'q' => {
                let (Some(x1), Some(y1), Some(x), Some(y)) = (
                    parse_num(&mut i),
                    parse_num(&mut i),
                    parse_num(&mut i),
                    parse_num(&mut i),
                ) else {
                    break;
                };
                let (qx, qy, ax, ay) = if cmd == b'q' {
                    (cx + x1, cy + y1, cx + x, cy + y)
                } else {
                    (x1, y1, x, y)
                };
                let c1x = cx + (2.0 / 3.0) * (qx - cx);
                let c1y = cy + (2.0 / 3.0) * (qy - cy);
                let c2x = ax + (2.0 / 3.0) * (qx - ax);
                let c2y = ay + (2.0 / 3.0) * (qy - ay);
                ops.push(PathOp::CubicTo(c1x, c1y, c2x, c2y, ax, ay));
                last_quad = Some((qx, qy));
                last_ctrl = None;
                cx = ax;
                cy = ay;
            }
            b'T' | b't' => {
                let (Some(x), Some(y)) = (parse_num(&mut i), parse_num(&mut i)) else {
                    break;
                };
                let (qx, qy) = match last_quad {
                    Some((px, py)) => (2.0 * cx - px, 2.0 * cy - py),
                    None => (cx, cy),
                };
                let (ax, ay) = if cmd == b't' { (cx + x, cy + y) } else { (x, y) };
                let c1x = cx + (2.0 / 3.0) * (qx - cx);
                let c1y = cy + (2.0 / 3.0) * (qy - cy);
                let c2x = ax + (2.0 / 3.0) * (qx - ax);
                let c2y = ay + (2.0 / 3.0) * (qy - ay);
                ops.push(PathOp::CubicTo(c1x, c1y, c2x, c2y, ax, ay));
                last_quad = Some((qx, qy));
                last_ctrl = None;
                cx = ax;
                cy = ay;
            }
            b'A' | b'a' => {
                let (Some(rx), Some(ry), Some(rot), Some(large), Some(sweep), Some(x), Some(y)) = (
                    parse_num(&mut i),
                    parse_num(&mut i),
                    parse_num(&mut i),
                    parse_flag(&mut i),
                    parse_flag(&mut i),
                    parse_num(&mut i),
                    parse_num(&mut i),
                ) else {
                    break;
                };
                let (ax, ay) = if cmd == b'a' { (cx + x, cy + y) } else { (x, y) };
                for (part, seg) in svg_arc_to_cubics(cx, cy, rx, ry, rot, large, sweep, ax, ay)
                    .into_iter().enumerate()
                {
                    if part > 0 {
                        on_arc_continuation(ops.len());
                    }
                    ops.push(seg);
                }
                cx = ax;
                cy = ay;
                last_ctrl = None;
                last_quad = None;
            }
            b'Z' | b'z' => {
                ops.push(PathOp::Close);
                cx = sx;
                cy = sy;
                last_ctrl = None;
                last_quad = None;
                cmd = 0;
            }
            _ => {
                cmd = 0;
            }
        }
    }

    ops
}

fn svg_arc_to_cubics(
    x1: f64,
    y1: f64,
    rx_in: f64,
    ry_in: f64,
    phi_deg: f64,
    large_arc: bool,
    sweep: bool,
    x2: f64,
    y2: f64,
) -> Vec<PathOp> {
    let mut rx = rx_in.abs();
    let mut ry = ry_in.abs();
    if rx < 1e-6 || ry < 1e-6 || ((x1 - x2).abs() < 1e-6 && (y1 - y2).abs() < 1e-6) {
        return vec![PathOp::LineTo(x2, y2)];
    }

    let phi = phi_deg.to_radians();
    let cos_p = phi.cos();
    let sin_p = phi.sin();
    let dx2 = (x1 - x2) * 0.5;
    let dy2 = (y1 - y2) * 0.5;
    let x1p = cos_p * dx2 + sin_p * dy2;
    let y1p = -sin_p * dx2 + cos_p * dy2;

    let lam = (x1p * x1p) / (rx * rx) + (y1p * y1p) / (ry * ry);
    if lam > 1.0 {
        let s = lam.sqrt();
        rx *= s;
        ry *= s;
    }

    let rx2 = rx * rx;
    let ry2 = ry * ry;
    let num = (rx2 * ry2 - rx2 * y1p * y1p - ry2 * x1p * x1p).max(0.0);
    let den = (rx2 * y1p * y1p + ry2 * x1p * x1p).max(1e-12);
    let coef = (num / den).sqrt() * if large_arc == sweep { -1.0 } else { 1.0 };
    let cxp = coef * (rx * y1p / ry);
    let cyp = coef * (-ry * x1p / rx);

    let cx = cos_p * cxp - sin_p * cyp + (x1 + x2) * 0.5;
    let cy = sin_p * cxp + cos_p * cyp + (y1 + y2) * 0.5;

    let angle = |ux: f64, uy: f64, vx: f64, vy: f64| -> f64 {
        let dot = ux * vx + uy * vy;
        let len = (ux * ux + uy * uy).sqrt() * (vx * vx + vy * vy).sqrt();
        let c = (dot / len.max(1e-12)).clamp(-1.0, 1.0).acos();
        if ux * vy - uy * vx < 0.0 { -c } else { c }
    };

    let ux = (x1p - cxp) / rx;
    let uy = (y1p - cyp) / ry;
    let vx = (-x1p - cxp) / rx;
    let vy = (-y1p - cyp) / ry;

    let theta1 = angle(1.0, 0.0, ux, uy);
    let mut dtheta = angle(ux, uy, vx, vy);
    if !sweep && dtheta > 0.0 {
        dtheta -= 2.0 * PI;
    } else if sweep && dtheta < 0.0 {
        dtheta += 2.0 * PI;
    }

    let segs = ((dtheta.abs() / (PI * 0.5)).ceil() as usize).max(1);
    let dt = dtheta / segs as f64;
    let alpha = (4.0 / 3.0) * (dt * 0.25).tan();

    let mut out = Vec::with_capacity(segs);
    let map_pt = |px: f64, py: f64| -> (f64, f64) {
        (
            cx + cos_p * (rx * px) - sin_p * (ry * py),
            cy + sin_p * (rx * px) + cos_p * (ry * py),
        )
    };

    for s in 0..segs {
        let t1 = theta1 + s as f64 * dt;
        let t2 = t1 + dt;
        let (ct1, st1) = (t1.cos(), t1.sin());
        let (ct2, st2) = (t2.cos(), t2.sin());
        let (c1x, c1y) = map_pt(ct1 - alpha * st1, st1 + alpha * ct1);
        let (c2x, c2y) = map_pt(ct2 + alpha * st2, st2 - alpha * ct2);
        let (ex, ey) = map_pt(ct2, st2);
        out.push(PathOp::CubicTo(c1x, c1y, c2x, c2y, ex, ey));
    }
    out
}

fn parse_hex_rgb(color: &str) -> Option<(f64, f64, f64)> {
    let s = color.trim();
    if s.eq_ignore_ascii_case("none") || s.eq_ignore_ascii_case("transparent") || s.is_empty() {
        return None;
    }
    if let Some(hex) = s.strip_prefix('#') {
        if !hex.is_ascii() || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Some((0.0, 0.0, 0.0));
        }
        if hex.len() == 6 {
            let r = u8::from_str_radix(&hex[0..2], 16).ok()?;
            let g = u8::from_str_radix(&hex[2..4], 16).ok()?;
            let b = u8::from_str_radix(&hex[4..6], 16).ok()?;
            return Some((r as f64 / 255.0, g as f64 / 255.0, b as f64 / 255.0));
        } else if hex.len() == 3 {
            let r = u8::from_str_radix(&hex[0..1], 16).ok()? * 17;
            let g = u8::from_str_radix(&hex[1..2], 16).ok()? * 17;
            let b = u8::from_str_radix(&hex[2..3], 16).ok()? * 17;
            return Some((r as f64 / 255.0, g as f64 / 255.0, b as f64 / 255.0));
        }
    }
    if s.eq_ignore_ascii_case("black") {
        return Some((0.0, 0.0, 0.0));
    }
    if s.eq_ignore_ascii_case("white") {
        return Some((1.0, 1.0, 1.0));
    }
    Some((0.0, 0.0, 0.0))
}

fn pdf_text_string(s: &str) -> String {
    if !s.is_ascii() {
        use std::fmt::Write;
        let mut out = String::from("<FEFF");
        for unit in s.encode_utf16() {
            let _ = write!(out, "{unit:04X}");
        }
        out.push('>');
        return out;
    }
    let mut out = String::with_capacity(s.len() + 2);
    out.push('(');
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '(' => out.push_str("\\("),
            ')' => out.push_str("\\)"),
            c if c.is_ascii() && (c as u32) >= 32 && (c as u32) <= 126 => out.push(c),
            _ => out.push('_'),
        }
    }
    out.push(')');
    out
}

fn fmt_f(v: f64) -> String {
    let r = (v * 1000.0).round() / 1000.0;
    if (r - r.round()).abs() < 1e-6 {
        format!("{}", r.round() as i64)
    } else {
        let s = format!("{:.3}", r);
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

/// Generate a PDF 1.5 / Adobe Illustrator-compatible `.ai` file with named OCG layers
/// and exact cubic Bezier paths (`m`, `l`, `c`, `h`, `f*`, `S`).
pub fn generate_ai_pdf_bytes(width: f64, height: f64, layers: &[AiLayer]) -> Vec<u8> {
    let w = width.max(1.0);
    let h = height.max(1.0);

    // Collect distinct opacity ExtGState values
    let mut gs_map: HashMap<i32, String> = HashMap::new();
    let mut gs_list: Vec<(String, f64)> = Vec::new();
    for layer in layers {
        for item in &layer.items {
            if let Some(op) = item.opacity {
                if (op - 1.0).abs() > 0.005 {
                    let key = (op.clamp(0.0, 1.0) * 1000.0).round() as i32;
                    if !gs_map.contains_key(&key) {
                        let name = format!("GS{}", gs_list.len() + 1);
                        gs_map.insert(key, name.clone());
                        gs_list.push((name, key as f64 / 1000.0));
                    }
                }
            }
        }
    }

    // Build page vector content stream
    let mut stream = String::with_capacity(4096);
    stream.push_str("1 J 1 j\n");

    for (li, layer) in layers.iter().enumerate() {
        stream.push_str(&format!("/OC /L{li} BDC\n"));
        for item in &layer.items {
            let ops = parse_svg_path_ops(&item.d);
            if ops.is_empty() {
                continue;
            }
            let fill_rgb = item.fill.as_deref().and_then(parse_hex_rgb);
            let stroke_rgb = item.stroke.as_deref().and_then(parse_hex_rgb);
            if fill_rgb.is_none() && stroke_rgb.is_none() {
                continue;
            }

            stream.push_str("q\n");
            if let Some(op) = item.opacity {
                let key = (op.clamp(0.0, 1.0) * 1000.0).round() as i32;
                if let Some(gs_name) = gs_map.get(&key) {
                    stream.push_str(&format!("/{gs_name} gs\n"));
                }
            }
            if let Some((r, g, b)) = fill_rgb {
                stream.push_str(&format!("{} {} {} rg\n", fmt_f(r), fmt_f(g), fmt_f(b)));
            }
            if let Some((r, g, b)) = stroke_rgb {
                stream.push_str(&format!("{} {} {} RG\n", fmt_f(r), fmt_f(g), fmt_f(b)));
                let sw = item.stroke_width.unwrap_or(1.0).max(0.05);
                stream.push_str(&format!("{} w\n", fmt_f(sw)));
            }

            for op in &ops {
                match *op {
                    PathOp::MoveTo(x, y) => {
                        stream.push_str(&format!("{} {} m\n", fmt_f(x), fmt_f(h - y)));
                    }
                    PathOp::LineTo(x, y) => {
                        stream.push_str(&format!("{} {} l\n", fmt_f(x), fmt_f(h - y)));
                    }
                    PathOp::CubicTo(x1, y1, x2, y2, x, y) => {
                        stream.push_str(&format!(
                            "{} {} {} {} {} {} c\n",
                            fmt_f(x1),
                            fmt_f(h - y1),
                            fmt_f(x2),
                            fmt_f(h - y2),
                            fmt_f(x),
                            fmt_f(h - y)
                        ));
                    }
                    PathOp::Close => {
                        stream.push_str("h\n");
                    }
                }
            }

            let evenodd = item
                .fill_rule
                .as_deref()
                .map(|r| r.eq_ignore_ascii_case("evenodd"))
                .unwrap_or(true);
            let paint = match (fill_rgb.is_some(), stroke_rgb.is_some()) {
                (true, true) => {
                    if evenodd {
                        "B*"
                    } else {
                        "B"
                    }
                }
                (true, false) => {
                    if evenodd {
                        "f*"
                    } else {
                        "f"
                    }
                }
                (false, true) => "S",
                (false, false) => "n",
            };
            stream.push_str(&format!("{paint}\nQ\n"));
        }
        stream.push_str("EMC\n");
    }

    // Assemble PDF objects:
    // 1: Catalog
    // 2: Pages
    // 3: Page
    // 4: Content Stream
    // 5: Info
    // 6..(6+layers): OCG layer objects
    // next..(next+gs): ExtGState objects
    let first_ocg_id = 6usize;
    let first_gs_id = first_ocg_id + layers.len();

    let mut ocg_refs = Vec::new();
    let mut on_refs = Vec::new();
    let mut off_refs = Vec::new();
    let mut prop_entries = Vec::new();
    for (li, layer) in layers.iter().enumerate() {
        let id = first_ocg_id + li;
        let r = format!("{id} 0 R");
        ocg_refs.push(r.clone());
        if layer.visible {
            on_refs.push(r.clone());
        } else {
            off_refs.push(r.clone());
        }
        prop_entries.push(format!("/L{li} {id} 0 R"));
    }

    let mut gs_entries = Vec::new();
    for (gi, (name, _)) in gs_list.iter().enumerate() {
        let id = first_gs_id + gi;
        gs_entries.push(format!("/{name} {id} 0 R"));
    }

    let mut objects: Vec<Vec<u8>> = Vec::new();

    // Obj 1: Catalog
    let oc_props = if layers.is_empty() {
        String::new()
    } else {
        format!(
            " /OCProperties << /OCGs [{}] /D << /Name (Default) /Order [{}] /ON [{}] /OFF [{}] >> >>",
            ocg_refs.join(" "),
            ocg_refs.join(" "),
            on_refs.join(" "),
            off_refs.join(" ")
        )
    };
    objects.push(format!("<< /Type /Catalog /Pages 2 0 R{oc_props} >>").into_bytes());

    // Obj 2: Pages
    objects.push(b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec());

    // Obj 3: Page
    let mut res_parts = Vec::new();
    if !prop_entries.is_empty() {
        res_parts.push(format!("/Properties << {} >>", prop_entries.join(" ")));
    }
    if !gs_entries.is_empty() {
        res_parts.push(format!("/ExtGState << {} >>", gs_entries.join(" ")));
    }
    let res_str = if res_parts.is_empty() {
        "<< >>".to_string()
    } else {
        format!("<< {} >>", res_parts.join(" "))
    };
    objects.push(
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {} {}] /CropBox [0 0 {} {}] /ArtBox [0 0 {} {}] /Resources {} /Contents 4 0 R >>",
            fmt_f(w), fmt_f(h), fmt_f(w), fmt_f(h), fmt_f(w), fmt_f(h), res_str
        )
        .into_bytes(),
    );

    // Obj 4: Contents
    let stream_bytes = stream.as_bytes();
    let mut obj4 = format!("<< /Length {} >>\nstream\n", stream_bytes.len()).into_bytes();
    obj4.extend_from_slice(stream_bytes);
    obj4.extend_from_slice(b"endstream");
    objects.push(obj4);

    // Obj 5: Info
    objects.push(
        format!(
            "<< /Title (Vectra Export) /Creator (Adobe Illustrator / Vectra v{}) /Producer (Vectra Rust Exporter) >>",
            env!("CARGO_PKG_VERSION")
        )
        .into_bytes(),
    );

    // OCG objects
    for layer in layers {
        let lname = pdf_text_string(if layer.name.is_empty() { &layer.id } else { &layer.name });
        objects.push(
            format!(
                "<< /Type /OCG /Name {lname} /Usage << /CreatorInfo << /Creator (Adobe Illustrator) /Subtype /Artwork >> >> >>"
            )
            .into_bytes(),
        );
    }

    // ExtGState objects
    for (_, op) in &gs_list {
        objects.push(
            format!(
                "<< /Type /ExtGState /ca {} /CA {} >>",
                fmt_f(*op),
                fmt_f(*op)
            )
            .into_bytes(),
        );
    }

    // Serialize full PDF
    let mut out = Vec::with_capacity(stream_bytes.len() + 2048);
    out.extend_from_slice(b"%PDF-1.5\n%\xE2\xE3\xCF\xD3\n");

    let mut offsets = Vec::with_capacity(objects.len() + 1);
    offsets.push(0usize); // Obj 0 free entry

    for (idx, body) in objects.iter().enumerate() {
        let obj_num = idx + 1;
        offsets.push(out.len());
        out.extend_from_slice(format!("{obj_num} 0 obj\n").as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }

    let xref_offset = out.len();
    let total_objs = objects.len() + 1;
    out.extend_from_slice(format!("xref\n0 {total_objs}\n").as_bytes());
    out.extend_from_slice(b"0000000000 65535 f \n");
    for off in offsets.iter().skip(1) {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }

    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {total_objs} /Root 1 0 R /Info 5 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n"
        )
        .as_bytes(),
    );

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_generate_ai_pdf_valid() {
        let layers = vec![
            AiLayer {
                id: "Layer_Main_Geometry".into(),
                name: "Layer_Main_Geometry".into(),
                visible: true,
                items: vec![AiPathItem {
                    d: "M 10 10 L 110 10 C 130 10 140 30 140 50 L 140 110 L 10 110 Z".into(),
                    fill: Some("#000000".into()),
                    fill_rule: Some("evenodd".into()),
                    stroke: None,
                    stroke_width: None,
                    opacity: Some(1.0),
                }],
            },
            AiLayer {
                id: "Layer_Custom_Edit".into(),
                name: "Layer_Custom_Edit".into(),
                visible: true,
                items: vec![AiPathItem {
                    d: "M 40 40 L 80 40 L 80 80 L 40 80 Z".into(),
                    fill: Some("#2563eb".into()),
                    fill_rule: Some("nonzero".into()),
                    stroke: Some("#ffffff".into()),
                    stroke_width: Some(2.0),
                    opacity: Some(0.8),
                }],
            },
        ];
        let bytes = generate_ai_pdf_bytes(512.0, 512.0, &layers);
        let text = String::from_utf8_lossy(&bytes);
        assert!(text.starts_with("%PDF-1.5"));
        assert!(text.contains("/OCProperties"));
        assert!(text.contains("/Name (Layer_Main_Geometry)"));
        assert!(text.contains("/Name (Layer_Custom_Edit)"));
        assert!(text.contains("/MediaBox [0 0 512 512]"));
        assert!(text.contains(" c\n"));
        assert!(text.contains("f*\n"));
        assert!(text.contains("%%EOF"));
    }
}
