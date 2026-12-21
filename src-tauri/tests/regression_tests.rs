use std::fs;
use std::path::Path;
use std::time::Instant;
use vectra_lib::engine::contours::find_contours_tree;
use vectra_lib::engine::preprocess::distance_transform_edt;
use vectra_lib::engine::presets::preset_definitions;
use vectra_lib::engine::{vectorize_image, VectorizeParams};

const SAMPLES_DIR: &str = r"D:\Agent SharedProjects\VectorCraft_Pro_v2\samples";
const BENCH_OUT: &str = r"D:\Agent SharedProjects\vectra\bench_out";

#[test]
fn test_edt_exactness() {
    // 5x5 with single false pixel at center (2, 2)
    let w = 5usize;
    let h = 5usize;
    let mut mask = vec![true; w * h];
    mask[2 * w + 2] = false;
    let edt = distance_transform_edt(&mask, w, h);
    assert!((edt[2 * w + 2] - 0.0).abs() < 1e-5);
    assert!((edt[2 * w + 3] - 1.0).abs() < 1e-5);
    assert!((edt[0] - (8.0_f32).sqrt()).abs() < 1e-4);
    assert!((edt[1 * w + 0] - (5.0_f32).sqrt()).abs() < 1e-4);
}

#[test]
fn test_suzuki_abe_nested_hierarchy() {
    // Concentric squares: outer (2..18), hole (5..15), inner island (8..12)
    let w = 20usize;
    let h = 20usize;
    let mut mask = vec![0u8; w * h];
    for y in 2..18 {
        for x in 2..18 {
            mask[y * w + x] = 255;
        }
    }
    for y in 5..15 {
        for x in 5..15 {
            mask[y * w + x] = 0;
        }
    }
    for y in 8..12 {
        for x in 8..12 {
            mask[y * w + x] = 255;
        }
    }
    let tree = find_contours_tree(&mask, w, h);
    assert_eq!(tree.len(), 3, "Expected 3 nested contours, got {}", tree.len());
    assert_eq!(tree[0].depth, 0);
    assert!(!tree[0].is_hole);
    assert_eq!(tree[1].depth, 1);
    assert!(tree[1].is_hole);
    assert_eq!(tree[1].parent, Some(0));
    assert_eq!(tree[2].depth, 2);
    assert!(!tree[2].is_hole);
    assert_eq!(tree[2].parent, Some(1));
}

#[test]
fn test_all_presets_valid() {
    let presets = preset_definitions();
    assert_eq!(presets.len(), 8);
    assert_eq!(presets[0].id, "universal_auto");
    for p in &presets {
        let vp = VectorizeParams::from_preset(&p.id, None);
        assert_eq!(vp.hole_mode, "cutout");
    }
}

#[test]
fn test_rounded_corner_preservation_and_calligraphy() {
    use image::{ImageBuffer, Rgba};
    use std::io::Cursor;

    // 1. Synthetic 600x300 bar with subtle 7px circular fillets (exact geometry of number "3" bar)
    let w = 600u32;
    let h = 300u32;
    let x0 = 80.0f64;
    let y0 = 90.0f64;
    let x1 = 520.0f64;
    let y1 = 210.0f64;
    let r = 7.5f64;
    let mut img = ImageBuffer::<Rgba<u8>, Vec<u8>>::from_pixel(w, h, Rgba([0, 0, 0, 0]));
    for py in 0..h {
        for px in 0..w {
            let x = px as f64 + 0.5;
            let y = py as f64 + 0.5;
            let cx = x.clamp(x0 + r, x1 - r);
            let cy = y.clamp(y0 + r, y1 - r);
            let d = (x - cx).hypot(y - cy) - r;
            let alpha = ((0.5 - d).clamp(0.0, 1.0) * 255.0).round() as u8;
            if alpha > 0 {
                img.put_pixel(px, py, Rgba([0, 0, 0, alpha]));
            }
        }
    }
    let mut png_bytes = Vec::new();
    img.write_to(&mut Cursor::new(&mut png_bytes), image::ImageFormat::Png).unwrap();

    // Even under DEFAULT auto_balanced preset (bevel_max = 5.5), ALL 4 rounded corners must be preserved!
    let p_def = VectorizeParams::from_preset("auto_balanced", None);
    let res = vectorize_image(&png_bytes, &p_def).expect("vectorize rounded rect");
    println!(
        "[rounded_rect_r7.5_default] anchors={} lines={} curves={} | svg={}",
        res.stats.total_anchors, res.stats.lines, res.stats.curves, res.svg
    );
    assert!(res.stats.curves >= 4, "Expected all 4 rounded corners as curves, got {}", res.stats.curves);
    // No anchor should collapse onto the sharp unrounded square corners (80,90), (520,90), (520,210), (80,210)
    for (sx, sy) in [(x0, y0), (x1, y0), (x1, y1), (x0, y1)] {
        let min_d = res
            .anchors
            .iter()
            .map(|a| (a.x - sx).hypot(a.y - sy))
            .fold(f64::INFINITY, f64::min);
        assert!(
            min_d >= 2.2,
            "Rounded corner ({sx},{sy}) was wrongly collapsed to sharp corner (min_d={min_d:.2})"
        );
    }

    // 2. Real calligraphy sample if present
    let callig_path = Path::new(r"C:\Users\Cuilb\.gemini\antigravity\brain\8e8d27b0-802d-49fb-bfb1-518fdbb5c4a1\.user_uploaded\media_1797311312445_902c2dfe.png");
    if callig_path.exists() {
        fs::create_dir_all(BENCH_OUT).ok();
        let bytes = fs::read(callig_path).unwrap();
        let mut auto_curves = 0usize;
        for preset in ["auto_balanced", "calligraphy_ink"] {
            let vp = VectorizeParams::from_preset(preset, None);
            let t0 = Instant::now();
            let r_c = vectorize_image(&bytes, &vp).unwrap();
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            fs::write(Path::new(BENCH_OUT).join(format!("wandering_earth_{preset}.svg")), r_c.svg.as_bytes()).ok();
            println!(
                "[wandering_earth_{preset}] {}x{} | time={:.1}ms | anchors={} | lines={} curves={} | kb={:.2}",
                r_c.width, r_c.height, ms, r_c.stats.total_anchors, r_c.stats.lines, r_c.stats.curves, r_c.stats.svg_kb
            );
            if preset == "auto_balanced" {
                auto_curves = r_c.stats.curves;
                assert!(
                    auto_curves >= 800,
                    "Unified adaptive engine should auto-preserve rich organic calligraphy curves even in default mode (got {})",
                    auto_curves
                );
            } else if preset == "calligraphy_ink" {
                assert!(
                    r_c.stats.curves >= 900 && r_c.stats.curves >= auto_curves,
                    "Calligraphy preset should preserve rich organic Bezier curves (curves={} vs auto={})",
                    r_c.stats.curves,
                    auto_curves
                );
            }
        }
    }
}

#[test]
fn test_real_samples_regression_and_benchmark() {
    fs::create_dir_all(BENCH_OUT).ok();

    let cases: &[(&str, &str, &str)] = &[
        ("sample1_rhodes_default", "罗德岛-精英干员.png", "auto_balanced"),
        ("sample1_rhodes_grunge", "罗德岛-精英干员.png", "halftone_grunge"),
        ("sample2_brand19_default", "brand19.png", "auto_balanced"),
        ("sample2_brand19_serif", "brand19.png", "serif_tilted"),
        ("sample3_brand06_default", "brand06_lowres.png", "auto_balanced"),
        ("sample3_brand06_guilloche", "brand06_lowres.png", "fine_guilloche"),
        ("sample4_brand13_default", "brand13_lowres.png", "auto_balanced"),
        ("sample4_brand13_liquid", "brand13_lowres.png", "liquid_splatter"),
    ];

    for &(tag, filename, preset_id) in cases {
        let path = Path::new(SAMPLES_DIR).join(filename);
        if !path.exists() {
            panic!("Missing sample: {}", path.display());
        }
        let bytes = fs::read(&path).expect("read sample");
        let params = VectorizeParams::from_preset(preset_id, None);
        let t0 = Instant::now();
        let res = vectorize_image(&bytes, &params).expect("vectorize failed");
        let ms = t0.elapsed().as_secs_f64() * 1000.0;

        let out_svg = Path::new(BENCH_OUT).join(format!("{tag}.svg"));
        fs::write(&out_svg, res.svg.as_bytes()).expect("write svg");

        println!(
            "[{tag}] {}x{} | time={:.1}ms | anchors={} (geom={} ht={} grid={}) | circ={} sq={} lines={} curves={} | kb={:.2} | grid_paths={} | lat={:?}",
            res.width,
            res.height,
            ms,
            res.stats.total_anchors,
            res.stats.geom_anchors,
            res.stats.halftone_anchors,
            res.stats.grid_anchors,
            res.stats.circles,
            res.stats.squares,
            res.stats.lines,
            res.stats.curves,
            res.stats.svg_kb,
            res.stats.grid_paths,
            res.stats.lattice,
        );

        assert!(!res.stats.has_white_fill, "{tag}: must be 100% transparent cutout");
        assert!(res.svg.contains("Layer_Main_Geometry"));
        assert!(res.svg.contains("Layer_Halftone_Dots"));
        assert!(res.svg.contains("Layer_Halftone_Holes"));
        assert!(res.svg.contains("Layer_Texture_Grid"));

        match tag {
            "sample1_rhodes_default" => {
                assert!(res.stats.total_anchors < 3600, "too many anchors: {}", res.stats.total_anchors);
                assert!(res.stats.circles >= 70, "expected halftone circles: {}", res.stats.circles);
                let lat = res.stats.lattice.as_ref().expect("expected 45 deg lattice");
                assert!((lat.angle_deg - 45.0).abs() < 1.5, "angle={}", lat.angle_deg);
                assert!((lat.pitch - 82.0).abs() < 3.0, "pitch={}", lat.pitch);
            }
            "sample2_brand19_default" | "sample2_brand19_serif" => {
                assert_eq!(res.stats.grid_paths, 0, "brand19 must have 0 false ortho-grid paths");
                assert!(res.stats.circles >= 200, "expected brand19 halftone circles: {}", res.stats.circles);
            }
            "sample3_brand06_default" | "sample3_brand06_guilloche" => {
                assert_eq!(res.stats.grid_paths, 0, "brand06 must have 0 false ortho-grid paths");
                assert_eq!(res.stats.circles, 0, "brand06 must have 0 false circles");
                assert!(res.stats.total_anchors < 3400, "brand06 anchors={}", res.stats.total_anchors);
            }
            "sample4_brand13_default" | "sample4_brand13_liquid" => {
                assert_eq!(res.stats.grid_paths, 0, "brand13 must have 0 false ortho-grid paths");
                assert_eq!(res.stats.circles, 0, "brand13 must have 0 false circles");
                assert!(res.stats.total_anchors < 1500, "brand13 anchors={}", res.stats.total_anchors);
                assert!(res.stats.svg_kb < 40.0, "brand13 kb={}", res.stats.svg_kb);
            }
            _ => {}
        }
    }
}

#[test]
fn test_concentric_c_arc_minimal_anchors() {
    use image::{ImageBuffer, Rgba};
    use std::io::Cursor;

    // High-res 2x anti-aliased concentric C-arc matching the user's 2x '3' (r_in=170, r_out=250, sweep=218°)
    let w = 700u32;
    let h = 700u32;
    let cx = 350.0f64;
    let cy = 350.0f64;
    let r_in = 170.0f64;
    let r_out = 250.0f64;
    let a0 = -50.0_f64.to_radians();
    let a1 = 168.0_f64.to_radians();
    let mut img = ImageBuffer::<Rgba<u8>, Vec<u8>>::from_pixel(w, h, Rgba([0, 0, 0, 0]));
    for py in 0..h {
        for px in 0..w {
            // 4x4 subpixel anti-aliasing (matches real rasterized vector PNGs)
            let mut hits = 0u32;
            for sy in 0..4 {
                for sx in 0..4 {
                    let x = px as f64 + (sx as f64 + 0.5) * 0.25 - cx;
                    let y = py as f64 + (sy as f64 + 0.5) * 0.25 - cy;
                    let r = x.hypot(y);
                    let a = y.atan2(x);
                    if a >= a0 && a <= a1 && r >= r_in && r <= r_out {
                        hits += 1;
                    }
                }
            }
            if hits > 0 {
                let alpha = ((hits * 255 + 8) / 16).min(255) as u8;
                img.put_pixel(px, py, Rgba([0, 0, 0, alpha]));
            }
        }
    }
    let mut png_bytes = Vec::new();
    img.write_to(&mut Cursor::new(&mut png_bytes), image::ImageFormat::Png).unwrap();

    for preset in ["auto_balanced", "calligraphy_ink"] {
        let vp = VectorizeParams::from_preset(preset, None);
        let res = vectorize_image(&png_bytes, &vp).unwrap();
        println!(
            "[c_arc_2x_aa_{preset}] anchors={} lines={} curves={} | svg={}",
            res.stats.total_anchors, res.stats.lines, res.stats.curves, res.svg
        );
        assert!(
            res.stats.total_anchors <= 16,
            "c_arc_2x_aa_{preset} should fit cleanly with minimal circular Bezier anchors (got {})",
            res.stats.total_anchors
        );
        assert!(
            res.stats.curves >= 4 && res.stats.curves <= 10,
            "c_arc_2x_aa_{preset} curves should be 6..8 exact circular cubics (got {})",
            res.stats.curves
        );
    }

    // Also test 2x-upscaled real '流浪地球 3' PNG (1528x2048) matching user's high-res screenshot
    let real_png = Path::new(
        r"C:\Users\Cuilb\.gemini\antigravity\brain\8e8d27b0-802d-49fb-bfb1-518fdbb5c4a1\.user_uploaded\media_1797311312445_902c2dfe.png",
    );
    if real_png.exists() {
        let dyn_img = image::open(real_png).expect("open real png");
        let up = dyn_img.resize_exact(
            dyn_img.width() * 2,
            dyn_img.height() * 2,
            image::imageops::FilterType::Lanczos3,
        );
        let mut up_bytes = Vec::new();
        up.write_to(&mut Cursor::new(&mut up_bytes), image::ImageFormat::Png).unwrap();
        let vp = VectorizeParams::from_preset("calligraphy_ink", None);
        let res = vectorize_image(&up_bytes, &vp).unwrap();
        // Extract the lower '3' path (last path in Layer_Main_Geometry, y > 1600)
        let lower3_line = res
            .svg
            .lines()
            .filter(|l| l.contains("<path ") && (l.contains(" 16") || l.contains(" 17") || l.contains(" 18") || l.contains(" 19") || l.contains(" 20")))
            .last()
            .unwrap_or("");
        let seg_count = lower3_line.matches('C').count()
            + lower3_line.matches('L').count()
            + lower3_line.matches('H').count()
            + lower3_line.matches('V').count();
        println!(
            "[wandering_earth_2x_calligraphy] {}x{} | total_anchors={} | lower3_segs={} | lower3={}",
            res.width, res.height, res.stats.total_anchors, seg_count, lower3_line
        );
        assert!(
            seg_count > 0 && seg_count <= 20,
            "2x lower '3' path should have clean minimal circular arcs (got seg_count={})",
            seg_count
        );
    }
}

#[test]
fn test_universal_auto_all_scenarios() {
    let params = VectorizeParams::from_preset("universal_auto", None);

    // 1. All 4 Arknights benchmark samples under ONE single universal_auto preset!
    let samples: &[(&str, &str)] = &[
        ("uni_sample1_rhodes", "罗德岛-精英干员.png"),
        ("uni_sample2_brand19", "brand19.png"),
        ("uni_sample3_brand06", "brand06_lowres.png"),
        ("uni_sample4_brand13", "brand13_lowres.png"),
    ];
    for &(tag, filename) in samples {
        let bytes = fs::read(Path::new(SAMPLES_DIR).join(filename)).expect("read sample");
        let res = vectorize_image(&bytes, &params).expect("vectorize");
        println!(
            "[{tag}] anchors={} lines={} curves={} circ={} grid={} kb={:.2} | tags={:?}",
            res.stats.total_anchors,
            res.stats.lines,
            res.stats.curves,
            res.stats.circles,
            res.stats.grid_paths,
            res.stats.svg_kb,
            res.stats.strategy.active_tags,
        );
        match tag {
            "uni_sample1_rhodes" => {
                assert!(res.stats.circles >= 70);
                assert!(res.stats.grid_paths >= 1);
                assert!(res.stats.total_anchors < 3600);
            }
            "uni_sample2_brand19" => {
                assert!(res.stats.circles >= 200);
                assert_eq!(res.stats.grid_paths, 0);
            }
            "uni_sample3_brand06" => {
                assert_eq!(res.stats.circles, 0);
                assert_eq!(res.stats.grid_paths, 0);
                assert!(res.stats.total_anchors < 3600);
            }
            "uni_sample4_brand13" => {
                assert_eq!(res.stats.circles, 0);
                assert_eq!(res.stats.grid_paths, 0);
                assert!(res.stats.total_anchors < 1600);
            }
            _ => {}
        }
    }

    // 2. Mixed image: '流浪地球 3' (top dry-brush calligraphy + bottom geometric rounded-corner concentric-arc '3')
    // Under ONE SINGLE universal_auto preset, BOTH calligraphy AND geometric '3' must be optimal simultaneously!
    let real_png = Path::new(
        r"C:\Users\Cuilb\.gemini\antigravity\brain\8e8d27b0-802d-49fb-bfb1-518fdbb5c4a1\.user_uploaded\media_1797311312445_902c2dfe.png",
    );
    if real_png.exists() {
        let bytes = fs::read(real_png).expect("read wandering_earth");
        let res = vectorize_image(&bytes, &params).expect("vectorize wandering_earth");
        let lower3_line = res
            .svg
            .lines()
            .filter(|l| l.contains("<path ") && (l.contains(" 8") || l.contains(" 9") || l.contains(" 10")))
            .last()
            .unwrap_or("");
        let seg_count = lower3_line.matches('C').count()
            + lower3_line.matches('L').count()
            + lower3_line.matches('H').count()
            + lower3_line.matches('V').count();
        println!(
            "[uni_wandering_earth] anchors={} lines={} curves={} kb={:.2} | lower3_segs={} | tags={:?}\n  lower3={}",
            res.stats.total_anchors,
            res.stats.lines,
            res.stats.curves,
            res.stats.svg_kb,
            seg_count,
            res.stats.strategy.active_tags,
            lower3_line,
        );
        assert!(
            res.stats.strategy.organic_brush_count >= 5,
            "universal_auto should auto-detect calligraphy contours as OrganicBrush (got {})",
            res.stats.strategy.organic_brush_count
        );
        assert!(
            res.stats.strategy.macro_arc_count >= 2,
            "universal_auto should auto-fit '3' inner & outer circular arcs (got {})",
            res.stats.strategy.macro_arc_count
        );
        assert!(
            res.stats.curves >= 850,
            "universal_auto should preserve rich calligraphy curves on top half (got {})",
            res.stats.curves
        );
        assert!(
            seg_count > 0 && seg_count <= 14,
            "universal_auto should keep lower '3' ultra-clean <=14 segs (got {})",
            seg_count
        );
    }
}

#[test]
fn test_lowres_capsule_and_teardrop_rhine_lab() {
    let rhine_png = Path::new(
        r"C:\Users\Cuilb\.gemini\antigravity\brain\8e8d27b0-802d-49fb-bfb1-518fdbb5c4a1\.user_uploaded\media_1797318394721_63045fdb.png",
    );
    if !rhine_png.exists() {
        return;
    }
    let bytes = fs::read(rhine_png).expect("read rhine_lab");
    let params = VectorizeParams::from_preset("universal_auto", None);
    let res = vectorize_image(&bytes, &params).expect("vectorize rhine_lab");
    println!(
        "[rhine_lab_510] anchors={} lines={} curves={} kb={:.2} | tags={:?}",
        res.stats.total_anchors, res.stats.lines, res.stats.curves, res.stats.svg_kb, res.stats.strategy.active_tags
    );
    // Print the main graphic paths (top 4 paths above y=360)
    let mut main_paths: Vec<&str> = res
        .svg
        .lines()
        .filter(|l| l.contains("<path "))
        .collect();
    main_paths.sort_by_key(|l| std::cmp::Reverse(l.len()));
    for (idx, p) in main_paths.iter().take(4).enumerate() {
        let n_c = p.matches('C').count();
        let n_l = p.matches('L').count() + p.matches('H').count() + p.matches('V').count();
        println!("  path#{idx}: lines={n_l} curves={n_c} | {p}");
    }
    let corner_anchors_top: Vec<_> = res
        .anchors
        .iter()
        .filter(|a| a.y < 355.0 && a.kind == "corner")
        .collect();
    println!(
        "  top_corners_count={} | corners={:?}",
        corner_anchors_top.len(),
        corner_anchors_top
            .iter()
            .map(|a| (a.x, a.y))
            .collect::<Vec<_>>()
    );
    assert!(
        corner_anchors_top.len() <= 10,
        "Rhine Lab 510px main graphic should have <=10 hard corners (got {})",
        corner_anchors_top.len()
    );

    // Verify pure-Rust lowres_deblur mode works cleanly
    let mut p_deblur = params.clone();
    p_deblur.lowres_deblur = true;
    let res_db = vectorize_image(&bytes, &p_deblur).expect("vectorize with lowres_deblur");
    println!(
        "[rhine_lab_510_deblur] anchors={} lines={} curves={} | tags={:?}",
        res_db.stats.total_anchors, res_db.stats.lines, res_db.stats.curves, res_db.stats.strategy.active_tags
    );
    assert!(res_db.stats.strategy.active_tags.iter().any(|t| t.contains("低清冲击去糊")));

    // Verify dual-engine detection (Real-ESRGAN Anime 4x + VOSR 2.0) and live end-to-end runs
    let all = vectra_lib::engine::upscale::detect_all_engines(None, None, None, None);
    println!(
        "[ai_engines_detect] storage={} | realesrgan(ready={}, model={}, exe={}) | vosr2(ready={}, weights={}, py={}, cuda={}, gpu={})",
        all.storage_dir,
        all.realesrgan.ready,
        all.realesrgan.model_name,
        all.realesrgan.exe_path,
        all.vosr2.ready,
        all.vosr2.weights_ready,
        all.vosr2.python_ready,
        all.vosr2.cuda_available,
        all.vosr2.gpu_name
    );

    if all.realesrgan.ready {
        let cfg = vectra_lib::engine::upscale::AiUpscaleConfig {
            enabled: true,
            engine: vectra_lib::engine::upscale::ENGINE_REALESRGAN.into(),
            realesrgan_exe_path: all.realesrgan.exe_path.clone(),
            scale: 4,
            max_input_dim: 1024,
            ..Default::default()
        };
        let up1 = vectra_lib::engine::upscale::run_ai_upscale_cached(&bytes, &cfg)
            .expect("realesrgan upscale run 1")
            .expect("should upscale 510px");
        assert!(!up1.from_cache);
        assert!(up1.out_w >= 2000 && up1.out_h >= 2000);
        let up2 = vectra_lib::engine::upscale::run_ai_upscale_cached(&bytes, &cfg)
            .expect("realesrgan upscale run 2")
            .expect("should hit cache");
        assert!(up2.from_cache, "second Real-ESRGAN call must hit cache");

        let res_ai = vectorize_image(&up1.png_bytes, &params).expect("vectorize realesrgan rhine_lab");
        let ai_corners_top: Vec<_> = res_ai
            .anchors
            .iter()
            .filter(|a| a.y < 1420.0 && a.kind == "corner")
            .collect();
        println!(
            "[rhine_lab_RealESRGAN_4x] {}x{} ai_ms={:.1} | anchors={} lines={} curves={} | top_corners={} | tags={:?}",
            up1.out_w, up1.out_h, up1.elapsed_ms,
            res_ai.stats.total_anchors, res_ai.stats.lines, res_ai.stats.curves,
            ai_corners_top.len(), res_ai.stats.strategy.active_tags
        );
        assert!(ai_corners_top.len() <= 10);
    }

    if all.vosr2.ready {
        let cfg_v2 = vectra_lib::engine::upscale::AiUpscaleConfig {
            enabled: true,
            engine: vectra_lib::engine::upscale::ENGINE_VOSR2.into(),
            vosr2_root_dir: all.vosr2.root_dir.clone(),
            vosr2_python_path: all.vosr2.python_path.clone(),
            vosr2_keep_loaded: false,
            scale: 4,
            max_input_dim: 1024,
            ..Default::default()
        };
        let v1 = vectra_lib::engine::upscale::run_ai_upscale_cached(&bytes, &cfg_v2)
            .expect("vosr2 upscale run 1")
            .expect("should upscale 510px with VOSR 2.0");
        assert!(!v1.from_cache);
        assert_eq!(v1.out_w, 2040);
        assert_eq!(v1.out_h, 2040);
        let v2 = vectra_lib::engine::upscale::run_ai_upscale_cached(&bytes, &cfg_v2)
            .expect("vosr2 upscale run 2")
            .expect("should hit cache");
        assert!(v2.from_cache, "second VOSR 2.0 call must hit cache");

        let res_v2 = vectorize_image(&v1.png_bytes, &params).expect("vectorize vosr2 rhine_lab");
        let v2_corners_top: Vec<_> = res_v2
            .anchors
            .iter()
            .filter(|a| a.y < 1420.0 && a.kind == "corner")
            .collect();
        println!(
            "[rhine_lab_VOSR2_4x] {}x{} ai_ms={:.1} | anchors={} lines={} curves={} | top_corners={} | tags={:?}",
            v1.out_w, v1.out_h, v1.elapsed_ms,
            res_v2.stats.total_anchors, res_v2.stats.lines, res_v2.stats.curves,
            v2_corners_top.len(), res_v2.stats.strategy.active_tags
        );
        assert!(v2_corners_top.len() <= 10, "VOSR 2.0 4x should keep <=10 top corners");
    }
}


#[test]
fn ai_export_preserves_chinese_layer_with_invalid_utf8_hex_color() {
    use vectra_lib::engine::ai_export::{generate_ai_pdf_bytes, AiLayer};

    let layer: AiLayer = serde_json::from_value(serde_json::json!({
        "id": "mask",
        "name": "图层",
        "items": [{"d": "M 0 0 L 10 0 L 0 10 Z", "fill": "#中abc", "stroke": "#中"}]
    })).unwrap();
    let pdf = generate_ai_pdf_bytes(10.0, 10.0, &[layer]);
    let text = String::from_utf8_lossy(&pdf);
    assert!(text.contains("/Name <FEFF56FE5C42>"));
    assert!(text.contains("0 0 0 rg"));
}

#[test]
fn independent_hole_layer_contains_geometric_inner_ring() {
    use image::{DynamicImage, ImageFormat, Rgba, RgbaImage};
    use std::io::Cursor;

    let image = RgbaImage::from_fn(96, 96, |x, y| {
        let outer = (8..88).contains(&x) && (8..88).contains(&y);
        let inner = (30..66).contains(&x) && (30..66).contains(&y);
        Rgba([0, 0, 0, if outer && !inner { 255 } else { 0 }])
    });
    let mut bytes = Cursor::new(Vec::new());
    DynamicImage::ImageRgba8(image).write_to(&mut bytes, ImageFormat::Png).unwrap();
    let mut params = VectorizeParams {
        hole_mode: "layer".into(),
        hole_color: "#ffffff".into(),
        alpha_mode: "alpha".into(),
        upscale: 1,
        auto_strategy: false,
        enable_halftone: false,
        enable_square_halftone: false,
        ..VectorizeParams::default()
    };
    let svg = vectorize_image(bytes.get_ref(), &params).unwrap().svg;
    let read_layer = |svg: &str, id: &str| -> String {
        svg.split_once(&format!("<g id=\"{id}\"")).unwrap().1
            .split_once("</g>").unwrap().0.to_string()
    };
    let main = read_layer(&svg, "Layer_Main_Geometry");
    let holes = read_layer(&svg, "Layer_Halftone_Holes");
    assert_eq!(main.matches('M').count(), 1, "{main}");
    assert_eq!(holes.matches('M').count(), 1, "{holes}");
    assert!(holes.contains("fill=\"#ffffff\""));

    params.hole_mode = "cutout".into();
    let svg = vectorize_image(bytes.get_ref(), &params).unwrap().svg;
    let main = read_layer(&svg, "Layer_Main_Geometry");
    assert_eq!(main.matches('M').count(), 2, "{main}");
}

#[test]
fn preset_override_retains_valid_fields_with_invalid_types_present() {
    let base = VectorizeParams::from_preset("universal_auto", None);
    let params = VectorizeParams::from_preset("universal_auto", Some(&serde_json::json!({
        "threshold": "invalid",
        "upscale": 2
    })));
    assert_eq!(params.threshold, base.threshold);
    assert_eq!(params.upscale, 2);
}
