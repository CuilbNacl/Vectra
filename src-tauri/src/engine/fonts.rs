use fontdb::{Database, Family, Query, Style, Weight};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::OnceLock;
use ttf_parser::OutlineBuilder;

static FONT_DB: OnceLock<Database> = OnceLock::new();

fn get_font_db() -> &'static Database {
    FONT_DB.get_or_init(|| {
        let mut db = Database::new();
        db.load_system_fonts();
        db
    })
}

#[derive(Debug, Clone, Serialize)]
pub struct SystemFontInfo {
    pub family: String,
    pub display_name: String,
    pub has_bold: bool,
    pub has_italic: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TextOutlineRequest {
    pub text: String,
    pub font_family: String,
    pub font_size: f64,
    #[serde(default)]
    pub bold: bool,
    #[serde(default)]
    pub italic: bool,
    #[serde(default)]
    pub letter_spacing: f64,
    #[serde(default = "default_line_height")]
    pub line_height: f64,
    #[serde(default)]
    pub x: f64,
    #[serde(default)]
    pub y: f64,
}

fn default_line_height() -> f64 {
    1.25
}

#[derive(Debug, Clone, Serialize)]
pub struct TextOutlineResult {
    pub path_d: String,
    pub font_used: String,
    pub width: f64,
    pub height: f64,
    pub min_x: f64,
    pub min_y: f64,
    pub max_x: f64,
    pub max_y: f64,
    pub glyph_count: usize,
}

fn is_cjk_or_non_ascii(s: &str) -> bool {
    s.chars().any(|c| c as u32 > 0x7F)
}

pub fn list_system_fonts() -> Vec<SystemFontInfo> {
    let db = get_font_db();
    let mut by_family: BTreeMap<String, SystemFontInfo> = BTreeMap::new();

    for face in db.faces() {
        if face.families.is_empty() {
            continue;
        }
        // Prefer primary English/canonical family name as key, and localized Chinese name as display if available
        let canonical = face.families[0].0.trim().to_string();
        if canonical.is_empty() {
            continue;
        }
        let localized = face
            .families
            .iter()
            .find(|(name, _)| is_cjk_or_non_ascii(name))
            .map(|(name, _)| name.trim().to_string());

        let display_name = match localized {
            Some(loc) if loc != canonical => format!("{loc} ({canonical})"),
            _ => canonical.clone(),
        };

        let entry = by_family
            .entry(canonical.clone())
            .or_insert_with(|| SystemFontInfo {
                family: canonical,
                display_name,
                has_bold: false,
                has_italic: false,
            });
        if face.weight.0 >= 600 {
            entry.has_bold = true;
        }
        if matches!(face.style, Style::Italic | Style::Oblique) {
            entry.has_italic = true;
        }
    }

    let mut list: Vec<SystemFontInfo> = by_family.into_values().collect();
    list.sort_by(|a, b| {
        let a_cjk = is_cjk_or_non_ascii(&a.display_name);
        let b_cjk = is_cjk_or_non_ascii(&b.display_name);
        b_cjk
            .cmp(&a_cjk)
            .then_with(|| a.display_name.to_lowercase().cmp(&b.display_name.to_lowercase()))
    });
    list
}

fn find_face_id(db: &Database, family_name: &str, bold: bool, italic: bool) -> Option<(fontdb::ID, String)> {
    let weight = if bold { Weight::BOLD } else { Weight::NORMAL };
    let style = if italic { Style::Italic } else { Style::Normal };

    let families = [Family::Name(family_name)];
    let q = Query {
        families: &families,
        weight,
        style,
        ..Default::default()
    };
    if let Some(id) = db.query(&q) {
        let used = db
            .face(id)
            .and_then(|f| f.families.first())
            .map(|(n, _)| n.clone())
            .unwrap_or_else(|| family_name.to_string());
        return Some((id, used));
    }

    // Case-insensitive search across all localized & canonical names
    let target = family_name.trim().to_lowercase();
    let mut best: Option<(fontdb::ID, i32, String)> = None;
    for face in db.faces() {
        let matched = face
            .families
            .iter()
            .any(|(n, _)| n.trim().to_lowercase() == target);
        if matched {
            let w_diff = (face.weight.0 as i32 - weight.0 as i32).abs();
            let s_diff = if face.style == style { 0 } else { 100 };
            let score = w_diff + s_diff;
            if best.as_ref().map(|b| score < b.1).unwrap_or(true) {
                let used = face
                    .families
                    .first()
                    .map(|(n, _)| n.clone())
                    .unwrap_or_else(|| family_name.to_string());
                best = Some((face.id, score, used));
            }
        }
    }
    if let Some((id, _, used)) = best {
        return Some((id, used));
    }

    // Fallback to common Windows fonts
    for fb in [
        "Microsoft YaHei",
        "SimHei",
        "Segoe UI",
        "Arial",
        "DengXian",
        "SimSun",
    ] {
        let fams = [Family::Name(fb)];
        let fq = Query {
            families: &fams,
            weight,
            style,
            ..Default::default()
        };
        if let Some(id) = db.query(&fq) {
            return Some((id, fb.to_string()));
        }
    }

    db.faces().next().map(|f| {
        let used = f
            .families
            .first()
            .map(|(n, _)| n.clone())
            .unwrap_or_else(|| "System".into());
        (f.id, used)
    })
}

fn find_cjk_fallback_id(db: &Database, bold: bool, italic: bool) -> Option<fontdb::ID> {
    let weight = if bold { Weight::BOLD } else { Weight::NORMAL };
    let style = if italic { Style::Italic } else { Style::Normal };
    for fb in [
        "Microsoft YaHei",
        "Microsoft YaHei UI",
        "SimHei",
        "DengXian",
        "SimSun",
        "Noto Sans SC",
        "Source Han Sans SC",
    ] {
        let fams = [Family::Name(fb)];
        let q = Query {
            families: &fams,
            weight,
            style,
            ..Default::default()
        };
        if let Some(id) = db.query(&q) {
            return Some(id);
        }
    }
    None
}

fn fmt_num(v: f64) -> String {
    let r = (v * 100.0).round() / 100.0;
    if (r - r.round()).abs() < 1e-6 {
        format!("{}", r.round() as i64)
    } else {
        let s = format!("{:.2}", r);
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

struct SvgGlyphBuilder {
    scale: f64,
    offset_x: f64,
    baseline_y: f64,
    cur_x: f64,
    cur_y: f64,
    out: String,
    min_x: f64,
    min_y: f64,
    max_x: f64,
    max_y: f64,
    has_pts: bool,
}

impl SvgGlyphBuilder {
    fn new(scale: f64, offset_x: f64, baseline_y: f64) -> Self {
        Self {
            scale,
            offset_x,
            baseline_y,
            cur_x: 0.0,
            cur_y: 0.0,
            out: String::new(),
            min_x: f64::INFINITY,
            min_y: f64::INFINITY,
            max_x: f64::NEG_INFINITY,
            max_y: f64::NEG_INFINITY,
            has_pts: false,
        }
    }

    fn tx(&mut self, gx: f32, gy: f32) -> (f64, f64) {
        let x = self.offset_x + gx as f64 * self.scale;
        let y = self.baseline_y - gy as f64 * self.scale;
        self.min_x = self.min_x.min(x);
        self.min_y = self.min_y.min(y);
        self.max_x = self.max_x.max(x);
        self.max_y = self.max_y.max(y);
        self.has_pts = true;
        (x, y)
    }
}

impl OutlineBuilder for SvgGlyphBuilder {
    fn move_to(&mut self, x: f32, y: f32) {
        let (sx, sy) = self.tx(x, y);
        if !self.out.is_empty() {
            self.out.push(' ');
        }
        self.out.push_str(&format!("M {} {}", fmt_num(sx), fmt_num(sy)));
        self.cur_x = sx;
        self.cur_y = sy;
    }

    fn line_to(&mut self, x: f32, y: f32) {
        let (sx, sy) = self.tx(x, y);
        self.out.push_str(&format!(" L {} {}", fmt_num(sx), fmt_num(sy)));
        self.cur_x = sx;
        self.cur_y = sy;
    }

    fn quad_to(&mut self, x1: f32, y1: f32, x: f32, y: f32) {
        let (qx, qy) = self.tx(x1, y1);
        let (ex, ey) = self.tx(x, y);
        // Exact degree elevation: quadratic (p0, q, p2) -> cubic (p0, c1, c2, p2)
        let c1x = self.cur_x + (2.0 / 3.0) * (qx - self.cur_x);
        let c1y = self.cur_y + (2.0 / 3.0) * (qy - self.cur_y);
        let c2x = ex + (2.0 / 3.0) * (qx - ex);
        let c2y = ey + (2.0 / 3.0) * (qy - ey);
        self.out.push_str(&format!(
            " C {} {} {} {} {} {}",
            fmt_num(c1x),
            fmt_num(c1y),
            fmt_num(c2x),
            fmt_num(c2y),
            fmt_num(ex),
            fmt_num(ey)
        ));
        self.cur_x = ex;
        self.cur_y = ey;
    }

    fn curve_to(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, x: f32, y: f32) {
        let (c1x, c1y) = self.tx(x1, y1);
        let (c2x, c2y) = self.tx(x2, y2);
        let (ex, ey) = self.tx(x, y);
        self.out.push_str(&format!(
            " C {} {} {} {} {} {}",
            fmt_num(c1x),
            fmt_num(c1y),
            fmt_num(c2x),
            fmt_num(c2y),
            fmt_num(ex),
            fmt_num(ey)
        ));
        self.cur_x = ex;
        self.cur_y = ey;
    }

    fn close(&mut self) {
        self.out.push_str(" Z");
    }
}

fn outline_char_with_face(
    db: &Database,
    face_id: fontdb::ID,
    ch: char,
    prev_gid: Option<ttf_parser::GlyphId>,
    font_size: f64,
    cursor_x: f64,
    baseline_y: f64,
) -> Option<(String, f64, Option<ttf_parser::GlyphId>, (f64, f64, f64, f64), bool)> {
    db.with_face_data(face_id, |data, face_index| {
        let face = ttf_parser::Face::parse(data, face_index).ok()?;
        let upem = face.units_per_em().max(1) as f64;
        let scale = font_size / upem;
        let gid = face.glyph_index(ch)?;

        let mut kern_x = 0.0;
        if let Some(prev) = prev_gid {
            if let Some(kern) = face.tables().kern {
                for sub in kern.subtables {
                    if sub.horizontal && !sub.variable {
                        if let Some(k) = sub.glyphs_kerning(prev, gid) {
                            kern_x += k as f64 * scale;
                            break;
                        }
                    }
                }
            }
        }

        let draw_x = cursor_x + kern_x;
        let mut builder = SvgGlyphBuilder::new(scale, draw_x, baseline_y);
        let _ = face.outline_glyph(gid, &mut builder);
        let adv = face
            .glyph_hor_advance(gid)
            .map(|a| a as f64 * scale)
            .unwrap_or(font_size * 0.5);
        Some((
            builder.out,
            kern_x + adv,
            Some(gid),
            (builder.min_x, builder.min_y, builder.max_x, builder.max_y),
            builder.has_pts,
        ))
    })
    .flatten()
}

pub fn text_to_vector_paths(req: &TextOutlineRequest) -> Result<TextOutlineResult, String> {
    if req.text.trim().is_empty() {
        return Err("请输入文字内容".into());
    }
    let font_size = req.font_size.clamp(4.0, 2000.0);
    let line_height = req.line_height.clamp(0.7, 3.0);
    let db = get_font_db();

    let (primary_id, font_used) = find_face_id(db, &req.font_family, req.bold, req.italic)
        .ok_or_else(|| "未在本机找到可用系统字体".to_string())?;
    let cjk_fallback = find_cjk_fallback_id(db, req.bold, req.italic);

    let ascender_px = db
        .with_face_data(primary_id, |data, idx| {
            let face = ttf_parser::Face::parse(data, idx).ok()?;
            let upem = face.units_per_em().max(1) as f64;
            Some(face.ascender() as f64 * (font_size / upem))
        })
        .flatten()
        .unwrap_or(font_size * 0.85);

    let mut all_d = String::new();
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    let mut glyph_count = 0usize;

    let normalized_text = req.text.replace("\r\n", "\n");
    let lines: Vec<&str> = normalized_text.split('\n').collect();
    let line_step = font_size * line_height;

    for (line_idx, line) in lines.iter().enumerate() {
        let mut cursor_x = req.x;
        let baseline_y = req.y + ascender_px + line_idx as f64 * line_step;
        let mut prev_gid: Option<ttf_parser::GlyphId> = None;

        for ch in line.chars() {
            if ch == ' ' || ch == '\t' {
                let space_adv = outline_char_with_face(
                    db,
                    primary_id,
                    ' ',
                    None,
                    font_size,
                    cursor_x,
                    baseline_y,
                )
                .map(|r| r.1)
                .unwrap_or(font_size * 0.33);
                cursor_x += if ch == '\t' { space_adv * 4.0 } else { space_adv } + req.letter_spacing;
                prev_gid = None;
                continue;
            }

            let res = outline_char_with_face(
                db,
                primary_id,
                ch,
                prev_gid,
                font_size,
                cursor_x,
                baseline_y,
            )
            .or_else(|| {
                cjk_fallback.and_then(|fb| {
                    outline_char_with_face(db, fb, ch, None, font_size, cursor_x, baseline_y)
                })
            });

            if let Some((d, adv, gid, bbox, has_pts)) = res {
                if !d.is_empty() {
                    if !all_d.is_empty() {
                        all_d.push(' ');
                    }
                    all_d.push_str(&d);
                    glyph_count += 1;
                }
                if has_pts {
                    min_x = min_x.min(bbox.0);
                    min_y = min_y.min(bbox.1);
                    max_x = max_x.max(bbox.2);
                    max_y = max_y.max(bbox.3);
                }
                cursor_x += adv + req.letter_spacing;
                prev_gid = gid;
            } else {
                cursor_x += font_size * 0.5 + req.letter_spacing;
                prev_gid = None;
            }
        }
    }

    if all_d.is_empty() || !min_x.is_finite() {
        return Err("未能从当前字体提取有效字形轮廓（请尝试更换字体）".into());
    }

    Ok(TextOutlineResult {
        path_d: all_d,
        font_used,
        width: (max_x - min_x).max(0.0),
        height: (max_y - min_y).max(0.0),
        min_x,
        min_y,
        max_x,
        max_y,
        glyph_count,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_system_fonts_and_outline() {
        let fonts = list_system_fonts();
        assert!(!fonts.is_empty(), "Expected system fonts on Windows");
        let req = TextOutlineRequest {
            text: "VECTRA".into(),
            font_family: "Arial".into(),
            font_size: 72.0,
            bold: true,
            italic: false,
            letter_spacing: 2.0,
            line_height: 1.2,
            x: 100.0,
            y: 100.0,
        };
        let out = text_to_vector_paths(&req).expect("Should outline text");
        assert!(out.glyph_count >= 5);
        assert!(out.path_d.contains('M'));
        assert!(out.width > 50.0);
    }
}
