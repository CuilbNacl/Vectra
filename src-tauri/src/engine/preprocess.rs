use crate::engine::VectorizeParams;
use rayon::prelude::*;

pub struct WorkingField {
    pub width: usize,
    pub height: usize,
    pub scale: i32,
    pub pad: usize,
    pub mask_up: Vec<u8>,
    pub signed_up: Vec<f32>,
    pub gx: Vec<f32>,
    pub gy: Vec<f32>,
    pub orig_w: u32,
    pub orig_h: u32,
    pub detected_mode: String,
    pub hairline_boosted: bool,
    pub deblurred: bool,
}

pub(super) fn decode_bounded_image(img_bytes: &[u8]) -> Result<image::DynamicImage, String> {
    let (w, h) = image::ImageReader::new(std::io::Cursor::new(img_bytes))
        .with_guessed_format()
        .map_err(|e| format!("识别图片格式失败: {e}"))?
        .into_dimensions()
        .map_err(|e| format!("读取图片尺寸失败: {e}"))?;
    if u64::from(w) * u64::from(h) > 100_000_000 {
        return Err("图片超过 1 亿像素，无法安全处理，请缩小后重试".into());
    }
    image::load_from_memory(img_bytes).map_err(|e| format!("图片解码失败: {e}"))
}

pub fn extract_continuous_field(
    img_bytes: &[u8],
    params: &VectorizeParams,
) -> Result<(Vec<f32>, usize, usize, String), String> {
    extract_continuous_field_with_alpha_luma(img_bytes, params, false)
}

fn extract_continuous_field_with_alpha_luma(
    img_bytes: &[u8],
    params: &VectorizeParams,
    alpha_luma: bool,
) -> Result<(Vec<f32>, usize, usize, String), String> {
    let dyn_img = decode_bounded_image(img_bytes)?;
    let rgba = dyn_img.into_rgba8();
    let w = rgba.width() as usize;
    let h = rgba.height() as usize;
    let n = w * h;
    if n == 0 {
        return Err("图片尺寸为空".into());
    }

    let raw = rgba.as_raw();
    let mut alpha = vec![0.0f32; n];
    let mut luma = vec![0.0f32; n];
    for i in 0..n {
        let base = i * 4;
        let r = raw[base] as f32;
        let g = raw[base + 1] as f32;
        let b = raw[base + 2] as f32;
        let a = raw[base + 3] as f32;
        alpha[i] = a / 255.0;
        luma[i] = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0;
    }

    let border_mean_luma = || -> f64 {
        let mut sum = 0.0f64;
        let mut cnt = 0usize;
        for x in 0..w {
            sum += luma[x] as f64;
            sum += luma[(h - 1) * w + x] as f64;
            cnt += 2;
        }
        for y in 0..h {
            sum += luma[y * w] as f64;
            sum += luma[y * w + (w - 1)] as f64;
            cnt += 2;
        }
        sum / (cnt.max(1) as f64)
    };

    let mut detected_mode = params.alpha_mode.clone();
    let mut field_val = vec![0.0f32; n];

    if alpha_luma {
        detected_mode = "luma".into();
        field_val.copy_from_slice(&luma);
    } else if params.alpha_mode == "alpha" {
        field_val.copy_from_slice(&alpha);
    } else if params.alpha_mode == "luma" {
        let light_bg = border_mean_luma() >= 0.5;
        for i in 0..n {
            field_val[i] = if light_bg { 1.0 - luma[i] } else { luma[i] };
        }
    } else {
        let trans_cnt = alpha.iter().filter(|&&a| a < 0.90).count();
        let trans_ratio = (trans_cnt as f64) / (n as f64);
        if trans_ratio > 0.02 {
            let mut sum = 0.0f64;
            let mut sum2 = 0.0f64;
            let mut ocnt = 0usize;
            for i in 0..n {
                if alpha[i] > 0.5 {
                    let v = luma[i] as f64;
                    sum += v;
                    sum2 += v * v;
                    ocnt += 1;
                }
            }
            let std_luma = if ocnt > 0 {
                let m = sum / (ocnt as f64);
                (sum2 / (ocnt as f64) - m * m).max(0.0).sqrt()
            } else {
                1.0
            };
            if ocnt > 0 && std_luma < 0.18 {
                field_val.copy_from_slice(&alpha);
                detected_mode = "auto->alpha".into();
            } else {
                for i in 0..n {
                    let comp = luma[i] * alpha[i] + (1.0 - alpha[i]);
                    field_val[i] = 1.0 - comp;
                }
                detected_mode = "auto->rgba_luma".into();
            }
        } else if border_mean_luma() >= 0.5 {
            for i in 0..n {
                field_val[i] = 1.0 - luma[i];
            }
            detected_mode = "auto->dark_on_light".into();
        } else {
            field_val.copy_from_slice(&luma);
            detected_mode = "auto->light_on_dark".into();
        }
    }

    if params.invert {
        for v in &mut field_val {
            *v = 1.0 - *v;
        }
    }

    Ok((field_val, w, h, detected_mode))
}

fn preserve_subpixel_thin_ridges(
    field_val: &[f32],
    w: usize,
    h: usize,
    threshold: f32,
) -> (Vec<f32>, Vec<f32>) {
    let n = w * h;
    if h < 16 || w < 16 {
        return (field_val.to_vec(), vec![0.0f32; n]);
    }

    let pw = w + 4;
    let ph = h + 4;
    let mut p = vec![0.0f32; pw * ph];
    for y in 0..h {
        let src_row = &field_val[y * w..(y + 1) * w];
        let dst_row = &mut p[(y + 2) * pw + 2..(y + 2) * pw + 2 + w];
        dst_row.copy_from_slice(src_row);
    }

    let dirs: [(isize, isize); 4] = [(0, 1), (1, 0), (1, 1), (1, -1)];
    let mut ridge_mask = vec![0.0f32; n];
    let mut ridge_count = 0usize;

    for y in 0..h {
        let py = (y + 2) as isize;
        for x in 0..w {
            let px = (x + 2) as isize;
            let c = p[(py as usize) * pw + (px as usize)];
            if !(c >= 0.13 && c < threshold + 0.25) {
                continue;
            }
            let mut score = 0.0f32;
            for &(dy, dx) in &dirs {
                let n1 = p[((py + dy) as usize) * pw + ((px + dx) as usize)];
                let n2 = p[((py - dy) as usize) * pw + ((px - dx) as usize)];
                let f1 = p[((py + 2 * dy) as usize) * pw + ((px + 2 * dx) as usize)];
                let f2 = p[((py - 2 * dy) as usize) * pw + ((px - 2 * dx) as usize)];

                let drop_1 = (c - n1).min(c - n2);
                let s1 = if drop_1 >= 0.045 && n1.max(n2) < 0.68 {
                    drop_1 * 1.6
                } else {
                    0.0
                };

                let is_peak = c >= n1 - 0.04 && c >= n2 - 0.04;
                let drop_2 = (c - f1).min(c - f2);
                let s2 = if is_peak && f1.max(f2) < 0.68 && drop_2 >= 0.07 {
                    drop_2
                } else {
                    0.0
                };

                score = score.max(s1.max(s2));
            }
            if score >= 0.07 {
                ridge_mask[y * w + x] = 1.0;
                ridge_count += 1;
            }
        }
    }

    if ridge_count < 8 {
        return (field_val.to_vec(), ridge_mask);
    }

    let denom = (threshold - 0.13).max(0.15);
    let mut boosted = field_val.to_vec();
    for i in 0..n {
        if ridge_mask[i] > 0.5 {
            let c = field_val[i];
            let t_norm = ((c - 0.13) / denom).clamp(0.0, 1.0);
            let target = threshold + 0.03 + 0.19 * t_norm.powf(0.75);
            boosted[i] = c.max(target);
        }
    }
    (boosted, ridge_mask)
}

#[inline]
fn cubic_weights_opencv(t: f64) -> [f64; 4] {
    // OpenCV INTER_CUBIC uses A = -0.75
    const A: f64 = -0.75;
    let w0 = ((A * (t + 1.0) - 5.0 * A) * (t + 1.0) + 8.0 * A) * (t + 1.0) - 4.0 * A;
    let w1 = ((A + 2.0) * t - (A + 3.0)) * t * t + 1.0;
    let t1 = 1.0 - t;
    let w2 = ((A + 2.0) * t1 - (A + 3.0)) * t1 * t1 + 1.0;
    let w3 = 1.0 - w0 - w1 - w2;
    [w0, w1, w2, w3]
}

fn resize_bicubic(src: &[f32], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<f32> {
    // Separable horizontal -> vertical pass matching OpenCV INTER_CUBIC
    let scale_x = (sw as f64) / (dw as f64);
    let scale_y = (sh as f64) / (dh as f64);

    let x_taps: Vec<([usize; 4], [f32; 4])> = (0..dw)
        .map(|dx| {
            let fx = (dx as f64 + 0.5) * scale_x - 0.5;
            let ix = fx.floor() as isize;
            let t = fx - (ix as f64);
            let w = cubic_weights_opencv(t);
            let idx = [
                (ix - 1).clamp(0, (sw - 1) as isize) as usize,
                ix.clamp(0, (sw - 1) as isize) as usize,
                (ix + 1).clamp(0, (sw - 1) as isize) as usize,
                (ix + 2).clamp(0, (sw - 1) as isize) as usize,
            ];
            (idx, [w[0] as f32, w[1] as f32, w[2] as f32, w[3] as f32])
        })
        .collect();

    let mut tmp = vec![0.0f32; sh * dw];
    tmp.par_chunks_mut(dw).enumerate().for_each(|(sy, row_out)| {
        let row_in = &src[sy * sw..(sy + 1) * sw];
        for (dx, &(idx, w)) in x_taps.iter().enumerate() {
            row_out[dx] = row_in[idx[0]] * w[0]
                + row_in[idx[1]] * w[1]
                + row_in[idx[2]] * w[2]
                + row_in[idx[3]] * w[3];
        }
    });

    let mut dst = vec![0.0f32; dh * dw];
    dst.par_chunks_mut(dw).enumerate().for_each(|(dy, row_out)| {
        let fy = (dy as f64 + 0.5) * scale_y - 0.5;
        let iy = fy.floor() as isize;
        let t = fy - (iy as f64);
        let w = cubic_weights_opencv(t);
        let y0 = (iy - 1).clamp(0, (sh - 1) as isize) as usize;
        let y1 = iy.clamp(0, (sh - 1) as isize) as usize;
        let y2 = (iy + 1).clamp(0, (sh - 1) as isize) as usize;
        let y3 = (iy + 2).clamp(0, (sh - 1) as isize) as usize;
        let r0 = &tmp[y0 * dw..(y0 + 1) * dw];
        let r1 = &tmp[y1 * dw..(y1 + 1) * dw];
        let r2 = &tmp[y2 * dw..(y2 + 1) * dw];
        let r3 = &tmp[y3 * dw..(y3 + 1) * dw];
        let (w0, w1, w2, w3) = (w[0] as f32, w[1] as f32, w[2] as f32, w[3] as f32);
        for dx in 0..dw {
            row_out[dx] = r0[dx] * w0 + r1[dx] * w1 + r2[dx] * w2 + r3[dx] * w3;
        }
    });
    dst
}

fn resize_bilinear(src: &[f32], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<f32> {
    let scale_x = (sw as f64) / (dw as f64);
    let scale_y = (sh as f64) / (dh as f64);
    let mut dst = vec![0.0f32; dh * dw];
    dst.par_chunks_mut(dw).enumerate().for_each(|(dy, row_out)| {
        let fy = ((dy as f64 + 0.5) * scale_y - 0.5).clamp(0.0, (sh - 1) as f64);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let wy = (fy - y0 as f64) as f32;
        let r0 = &src[y0 * sw..(y0 + 1) * sw];
        let r1 = &src[y1 * sw..(y1 + 1) * sw];
        for dx in 0..dw {
            let fx = ((dx as f64 + 0.5) * scale_x - 0.5).clamp(0.0, (sw - 1) as f64);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let wx = (fx - x0 as f64) as f32;
            let v0 = r0[x0] * (1.0 - wx) + r0[x1] * wx;
            let v1 = r1[x0] * (1.0 - wx) + r1[x1] * wx;
            row_out[dx] = v0 * (1.0 - wy) + v1 * wy;
        }
    });
    dst
}

fn dilate_3x3(src: &[f32], w: usize, h: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; w * h];
    for y in 0..h {
        let y0 = y.saturating_sub(1);
        let y1 = (y + 1).min(h - 1);
        for x in 0..w {
            let x0 = x.saturating_sub(1);
            let x1 = (x + 1).min(w - 1);
            let mut m = 0.0f32;
            for ny in y0..=y1 {
                for nx in x0..=x1 {
                    let v = src[ny * w + nx];
                    if v > m { m = v; }
                }
            }
            out[y * w + x] = m;
        }
    }
    out
}

fn gaussian_blur_f32(src: &[f32], w: usize, h: usize, sigma: f64) -> Vec<f32> {
    let radius = (sigma * 3.0).ceil().max(1.0) as isize;
    let ksize = (2 * radius + 1) as usize;
    let mut kernel = vec![0.0f32; ksize];
    let mut sum = 0.0f64;
    for i in -radius..=radius {
        let v = (-(i * i) as f64 / (2.0 * sigma * sigma)).exp();
        kernel[(i + radius) as usize] = v as f32;
        sum += v;
    }
    for k in &mut kernel {
        *k = (*k as f64 / sum) as f32;
    }

    let mut tmp = vec![0.0f32; w * h];
    tmp.par_chunks_mut(w).enumerate().for_each(|(y, row_out)| {
        let row_in = &src[y * w..(y + 1) * w];
        for x in 0..w {
            let mut acc = 0.0f32;
            for r in -radius..=radius {
                let sx = (x as isize + r).clamp(0, (w - 1) as isize) as usize;
                acc += row_in[sx] * kernel[(r + radius) as usize];
            }
            row_out[x] = acc;
        }
    });

    let mut dst = vec![0.0f32; w * h];
    dst.par_chunks_mut(w).enumerate().for_each(|(y, row_out)| {
        for x in 0..w {
            let mut acc = 0.0f32;
            for r in -radius..=radius {
                let sy = (y as isize + r).clamp(0, (h - 1) as isize) as usize;
                acc += tmp[sy * w + x] * kernel[(r + radius) as usize];
            }
            row_out[x] = acc;
        }
    });
    dst
}

/// Exact linear-time 1D squared Euclidean Distance Transform (Felzenszwalb & Huttenlocher 2012)
fn edt_1d_squared(f: &[f32], d: &mut [f32], v: &mut [usize], z: &mut [f32]) {
    let n = f.len();
    if n == 0 {
        return;
    }
    let mut k: usize = 0;
    v[0] = 0;
    z[0] = f32::NEG_INFINITY;
    z[1] = f32::INFINITY;

    for q in 1..n {
        let fq = f[q];
        if fq >= 1e18 {
            continue;
        }
        let qf = q as f32;
        loop {
            let vk = v[k];
            let vkf = vk as f32;
            let s = ((fq + qf * qf) - (f[vk] + vkf * vkf)) / (2.0 * (qf - vkf));
            if s <= z[k] {
                if k == 0 {
                    v[0] = q;
                    z[0] = f32::NEG_INFINITY;
                    z[1] = f32::INFINITY;
                    break;
                }
                k -= 1;
            } else {
                k += 1;
                v[k] = q;
                z[k] = s;
                z[k + 1] = f32::INFINITY;
                break;
            }
        }
    }

    let mut k_scan: usize = 0;
    for q in 0..n {
        let qf = q as f32;
        while z[k_scan + 1] < qf {
            k_scan += 1;
        }
        let diff = qf - (v[k_scan] as f32);
        d[q] = diff * diff + f[v[k_scan]];
    }
}

/// Exact 2D Euclidean Distance Transform matching scipy.ndimage.distance_transform_edt(mask):
/// distance from each `true` pixel to the nearest `false` pixel.
pub fn distance_transform_edt(mask: &[bool], w: usize, h: usize) -> Vec<f32> {
    const INF: f32 = 1e20;
    let n = w * h;
    let has_zero = mask.iter().any(|&m| !m);
    if !has_zero {
        return vec![0.0f32; n];
    }

    let mut tmp = vec![0.0f32; n];
    // Pass 1: along rows (x)
    tmp.par_chunks_mut(w).enumerate().for_each(|(y, row_out)| {
        let mut f = vec![INF; w];
        let mut v = vec![0usize; w];
        let mut z = vec![0.0f32; w + 1];
        let base = y * w;
        for x in 0..w {
            if !mask[base + x] {
                f[x] = 0.0;
            }
        }
        edt_1d_squared(&f, row_out, &mut v, &mut z);
    });

    // Pass 2: along columns (y)
    let mut col_results: Vec<Vec<f32>> = (0..w)
        .into_par_iter()
        .map(|x| {
            let mut f = vec![0.0f32; h];
            let mut d = vec![0.0f32; h];
            let mut v = vec![0usize; h];
            let mut z = vec![0.0f32; h + 1];
            for y in 0..h {
                f[y] = tmp[y * w + x];
            }
            edt_1d_squared(&f, &mut d, &mut v, &mut z);
            for val in &mut d {
                *val = val.max(0.0).sqrt();
            }
            d
        })
        .collect();

    let mut out = vec![0.0f32; n];
    for x in 0..w {
        let col = &mut col_results[x];
        for y in 0..h {
            out[y * w + x] = col[y];
        }
    }
    out
}

fn sobel_3x3_div8(src: &[f32], w: usize, h: usize) -> (Vec<f32>, Vec<f32>) {
    let mut gx = vec![0.0f32; w * h];
    let mut gy = vec![0.0f32; w * h];

    let sample = |y: isize, x: isize| -> f32 {
        let cy = y.clamp(0, (h - 1) as isize) as usize;
        let cx = x.clamp(0, (w - 1) as isize) as usize;
        src[cy * w + cx]
    };

    gx.par_chunks_mut(w)
        .zip(gy.par_chunks_mut(w))
        .enumerate()
        .for_each(|(y, (gx_row, gy_row))| {
            let yi = y as isize;
            for x in 0..w {
                let xi = x as isize;
                let tl = sample(yi - 1, xi - 1);
                let tc = sample(yi - 1, xi);
                let tr = sample(yi - 1, xi + 1);
                let ml = sample(yi, xi - 1);
                let mr = sample(yi, xi + 1);
                let bl = sample(yi + 1, xi - 1);
                let bc = sample(yi + 1, xi);
                let br = sample(yi + 1, xi + 1);

                gx_row[x] = (-tl + tr - 2.0 * ml + 2.0 * mr - bl + br) * 0.125;
                gy_row[x] = (-tl - 2.0 * tc - tr + bl + 2.0 * bc + br) * 0.125;
            }
        });

    (gx, gy)
}

/// Pure-Rust low-resolution monochrome edge reconstruction:
/// 1) Mild edge-preserving bilateral denoise to strip JPEG ringing/mosquito noise;
/// 2) 3-iteration Kramer-Bruckner shock filter to compress blurry 3~4px anti-aliased ramps
///    back into crisp 1px edges without Unsharp-Mask halo overshoot.
fn apply_lowres_shock_deblur(field: &[f32], w: usize, h: usize, threshold: f32) -> Vec<f32> {
    if w < 12 || h < 12 {
        return field.to_vec();
    }
    let n = w * h;
    // Step 1: 3x3 edge-preserving bilateral denoise (sigma_r = 0.14)
    let inv_2sr2 = 1.0f32 / (2.0 * 0.14 * 0.14);
    let mut cur = vec![0.0f32; n];
    cur.par_chunks_mut(w).enumerate().for_each(|(y, row_out)| {
        let y0 = y.saturating_sub(1);
        let y1 = (y + 1).min(h - 1);
        for x in 0..w {
            let x0 = x.saturating_sub(1);
            let x1 = (x + 1).min(w - 1);
            let c = field[y * w + x];
            let mut acc = 0.0f32;
            let mut wsum = 0.0f32;
            for ny in y0..=y1 {
                for nx in x0..=x1 {
                    let v = field[ny * w + nx];
                    let dv = v - c;
                    let wr = (-dv * dv * inv_2sr2).exp();
                    let ws = if ny == y && nx == x { 1.0f32 } else { 0.65f32 };
                    let wt = wr * ws;
                    acc += v * wt;
                    wsum += wt;
                }
            }
            row_out[x] = (acc / wsum.max(1e-6)).clamp(0.0, 1.0);
        }
    });

    // Step 2: 3-iteration Kramer-Bruckner shock filter
    let mut next = vec![0.0f32; n];
    for _ in 0..3 {
        next.par_chunks_mut(w).enumerate().for_each(|(y, row_out)| {
            let y0 = y.saturating_sub(1);
            let y1 = (y + 1).min(h - 1);
            for x in 0..w {
                let x0 = x.saturating_sub(1);
                let x1 = (x + 1).min(w - 1);
                let c = cur[y * w + x];
                let l = cur[y * w + x0];
                let r = cur[y * w + x1];
                let u = cur[y0 * w + x];
                let d = cur[y1 * w + x];
                let lap = (l + r + u + d) - 4.0 * c;
                let mut mn = c;
                let mut mx = c;
                for ny in y0..=y1 {
                    for nx in x0..=x1 {
                        let v = cur[ny * w + nx];
                        if v < mn { mn = v; }
                        if v > mx { mx = v; }
                    }
                }
                let updated = if lap < -0.008 {
                    c + 0.28 * (mx - c)
                } else if lap > 0.008 {
                    c - 0.28 * (c - mn)
                } else {
                    c
                };
                row_out[x] = updated.clamp(0.0, 1.0);
            }
        });
        std::mem::swap(&mut cur, &mut next);
    }

    // Step 3: Gentle S-curve contrast tightening centered at `threshold`
    let gain = 6.0f32;
    let s0 = 1.0 / (1.0 + (gain * threshold).exp());
    let s1 = 1.0 / (1.0 + (-gain * (1.0 - threshold)).exp());
    let inv_span = 1.0 / (s1 - s0).max(1e-5);
    for v in &mut cur {
        let s = 1.0 / (1.0 + (-gain * (*v - threshold)).exp());
        let stretched = ((s - s0) * inv_span).clamp(0.0, 1.0);
        *v = 0.45 * *v + 0.55 * stretched;
    }
    cur
}

fn working_scale(w: usize, h: usize, requested: i32) -> i32 {
    let max_dim = w.max(h);
    let mut scale = if matches!(requested, 1 | 2 | 4) {
        requested
    } else if max_dim <= 900 {
        4
    } else if max_dim <= 1800 {
        2
    } else {
        1
    };

    while scale > 1 {
        let s = scale as u64;
        let pixels = w as u64 * h as u64 * s * s;
        let padded_pixels = (w as u64 + 8) * (h as u64 + 8) * s * s;
        // Allow for four simultaneous upscale planes, source scratch buffers,
        // and the padded signed field, mask, and gradients.
        let source_bytes = w as u64 * h as u64 * 32;
        let peak_bytes = source_bytes + (pixels * 16).max(pixels * 4 + padded_pixels * 13);
        if pixels <= 25_000_000 && peak_bytes <= 512 * 1024 * 1024 {
            break;
        }
        scale /= 2;
    }
    scale
}

pub fn build_working_field(
    img_bytes: &[u8],
    params: &VectorizeParams,
) -> Result<WorkingField, String> {
    build_working_field_with_alpha_luma(img_bytes, params, false)
}

pub(super) fn build_working_field_with_alpha_luma(
    img_bytes: &[u8],
    params: &VectorizeParams,
    alpha_luma: bool,
) -> Result<WorkingField, String> {
    let (mut field_val, w, h, detected_mode) =
        extract_continuous_field_with_alpha_luma(img_bytes, params, alpha_luma)?;
    let max_dim = w.max(h);
    let mut deblurred = false;
    if params.lowres_deblur && max_dim <= 1600 {
        field_val = apply_lowres_shock_deblur(&field_val, w, h, params.threshold as f32);
        deblurred = true;
    }
    let scale = working_scale(w, h, params.upscale);

    let pad = (4 * scale) as usize;
    let mut th = params.threshold as f32;
    let su = scale as usize;
    let uw = w * su;
    let uh = h * su;
    let mut hairline_boosted = false;

    let combined: Vec<f32> = if scale == 1 {
        let aa_cnt = field_val.iter().filter(|&&v| v > 0.05 && v < 0.95).count();
        let aa_frac = (aa_cnt as f64) / ((w * h) as f64);
        let f_clean = if params.smooth_strength > 0.05 && aa_frac < 0.004 {
            let sigma = 0.18 + 0.18 * params.smooth_strength.clamp(0.0, 1.0);
            gaussian_blur_f32(&field_val, w, h, sigma)
        } else {
            field_val
        };
        f_clean.into_iter().map(|v| v - th).collect()
    } else {
        let (mut work_field, mut ridge_mask) = if params.strat_hairline_boost {
            preserve_subpixel_thin_ridges(&field_val, w, h, th)
        } else {
            (field_val.clone(), vec![0.0f32; w * h])
        };
        let ridge_count = ridge_mask.iter().filter(|&&v| v > 0.5).count();
        let fg_count = field_val.iter().filter(|&&v| v >= th).count().max(1);
        let ridge_ratio = (ridge_count as f64) / (fg_count as f64);
        let mut eff_sdf_blend = params.sdf_blend;
        if params.auto_strategy
            && params.strat_hairline_boost
            && max_dim <= 700
            && ridge_count >= 120
            && ridge_ratio >= 0.045
        {
            hairline_boosted = true;
            eff_sdf_blend = eff_sdf_blend.min(0.18);
            if (params.threshold - 0.50).abs() <= 0.02 {
                th = 0.42;
                let (wf2, rm2) = preserve_subpixel_thin_ridges(&field_val, w, h, th);
                work_field = wf2;
                ridge_mask = rm2;
            }
        }
        let up_aa = resize_bicubic(&work_field, w, h, uw, uh);
        if eff_sdf_blend > 0.01 {
            let hard_fg: Vec<bool> = work_field.iter().map(|&v| v >= th).collect();
            let hard_bg: Vec<bool> = hard_fg.iter().map(|&b| !b).collect();
            let d_in = distance_transform_edt(&hard_fg, w, h);
            let d_out = distance_transform_edt(&hard_bg, w, h);
            let sdf: Vec<f32> = d_in
                .iter()
                .zip(d_out.iter())
                .map(|(&a, &b)| ((a - b) * 0.5).clamp(-1.0, 1.0))
                .collect();
            let up_sdf = resize_bicubic(&sdf, w, h, uw, uh);
            let w_sdf = eff_sdf_blend.clamp(0.0, 0.85) as f32;
            let has_ridge = ridge_mask.iter().any(|&v| v > 0.5);
            if has_ridge {
                let ridge_zone = dilate_3x3(&ridge_mask, w, h);
                let up_ridge = resize_bilinear(&ridge_zone, w, h, uw, uh);
                (0..uw * uh)
                    .into_par_iter()
                    .map(|i| {
                        let w_loc = w_sdf * (1.0 - up_ridge[i]).clamp(0.0, 1.0);
                        (1.0 - w_loc) * (up_aa[i] - th) + w_loc * up_sdf[i]
                    })
                    .collect()
            } else {
                (0..uw * uh)
                    .into_par_iter()
                    .map(|i| (1.0 - w_sdf) * (up_aa[i] - th) + w_sdf * up_sdf[i])
                    .collect()
            }
        } else {
            up_aa.into_iter().map(|v| v - th).collect()
        }
    };

    let pw = uw + 2 * pad;
    let ph = uh + 2 * pad;
    let mut signed_up = vec![-1.0f32; pw * ph];
    for y in 0..uh {
        let src_row = &combined[y * uw..(y + 1) * uw];
        let dst_row = &mut signed_up[(y + pad) * pw + pad..(y + pad) * pw + pad + uw];
        dst_row.copy_from_slice(src_row);
    }

    drop(combined);
    let mask_up: Vec<u8> = signed_up
        .iter()
        .map(|&v| if v >= 0.0 { 255u8 } else { 0u8 })
        .collect();

    let (gx, gy) = sobel_3x3_div8(&signed_up, pw, ph);

    Ok(WorkingField {
        width: pw,
        height: ph,
        scale,
        pad,
        mask_up,
        signed_up,
        gx,
        gy,
        orig_w: w as u32,
        orig_h: h as u32,
        detected_mode,
        hairline_boosted,
        deblurred,
    })
}

#[inline]
fn bilinear_sample(grid: &[f32], w: usize, h: usize, x: f64, y: f64) -> f64 {
    let xc = x.clamp(0.0, (w as f64) - 1.001);
    let yc = y.clamp(0.0, (h as f64) - 1.001);
    let x0 = xc.floor() as usize;
    let y0 = yc.floor() as usize;
    let x1 = x0 + 1;
    let y1 = y0 + 1;
    let fx = xc - (x0 as f64);
    let fy = yc - (y0 as f64);
    let v00 = grid[y0 * w + x0] as f64;
    let v01 = grid[y0 * w + x1] as f64;
    let v10 = grid[y1 * w + x0] as f64;
    let v11 = grid[y1 * w + x1] as f64;
    v00 * (1.0 - fx) * (1.0 - fy)
        + v01 * fx * (1.0 - fy)
        + v10 * (1.0 - fx) * fy
        + v11 * fx * fy
}

pub fn project_contour_subpixel(
    pts_up: &[[f64; 2]],
    signed_up: &[f32],
    gx: &[f32],
    gy: &[f32],
    w: usize,
    h: usize,
    iters: usize,
) -> Vec<[f64; 2]> {
    let mut p = pts_up.to_vec();
    for _ in 0..iters {
        let mut any_valid = false;
        for (i, pt) in p.iter_mut().enumerate() {
            let val = bilinear_sample(signed_up, w, h, pt[0], pt[1]);
            let dx = bilinear_sample(gx, w, h, pt[0], pt[1]);
            let dy = bilinear_sample(gy, w, h, pt[0], pt[1]);
            let grad_sq = dx * dx + dy * dy;
            if grad_sq > 1e-5 {
                any_valid = true;
                let step = (val / grad_sq).clamp(-0.45, 0.45);
                pt[0] -= step * dx;
                pt[1] -= step * dy;

                let ox = pts_up[i][0];
                let oy = pts_up[i][1];
                let ddx = pt[0] - ox;
                let ddy = pt[1] - oy;
                let dist = ddx.hypot(ddy);
                if dist > 0.75 {
                    let s = 0.75 / dist;
                    pt[0] = ox + ddx * s;
                    pt[1] = oy + ddy * s;
                }
            }
        }
        if !any_valid {
            break;
        }
    }
    p
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn large_working_planes_reduce_upscale_before_allocation() {
        assert_eq!(working_scale(900, 900, 4), 4);
        assert_eq!(working_scale(2100, 2100, 4), 2);
        assert_eq!(working_scale(5000, 5000, 4), 1);
    }

    #[test]
    fn upscaled_alpha_luma_keeps_white_foreground_even_at_the_border() {
        let img = image::GrayImage::from_fn(5, 5, |x, y| {
            image::Luma([if (x, y) == (2, 2) { 0 } else { 255 }])
        });
        let mut bytes = std::io::Cursor::new(Vec::new());
        img.write_to(&mut bytes, image::ImageFormat::Png).unwrap();
        let params = VectorizeParams { alpha_mode: "alpha".into(), ..VectorizeParams::default() };
        let (field, _, _, _) =
            extract_continuous_field_with_alpha_luma(bytes.get_ref(), &params, true).unwrap();
        assert_eq!(field[0], 1.0);
        assert_eq!(field[12], 0.0);
    }
}
