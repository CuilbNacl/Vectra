pub mod engine;

use base64::Engine as _;
use engine::ai_export::{generate_ai_pdf_bytes, AiLayer};
use engine::boolean_ops::{boolean_op_paths as run_boolean_op, BooleanOpRequest, BooleanOpResult};
use engine::fonts::{
    list_system_fonts as query_system_fonts, text_to_vector_paths as outline_text_paths,
    SystemFontInfo, TextOutlineRequest, TextOutlineResult,
};
use engine::presets::{preset_definitions, PresetDefinition};
use engine::upscale::{
    cancel_active_download, clear_python_probe_cache, clear_vosr2_run_progress, detect_all_engines,
    get_download_progress, get_vosr2_run_progress, inspect_realesrgan_exe, run_ai_upscale_cached_with_options,
    start_model_download, unload_vosr2_worker, AiEnginesStatus, AiUpscaleConfig, DownloadProgress,
    RealEsrganStatus, Vosr2RunProgress, ENGINE_VOSR2,
};
use engine::{vectorize_image, vectorize_image_with_alpha_luma, VectorizeParams, VectorizeResult};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashSet;
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Instant;

#[derive(Debug, Clone, Serialize)]
pub struct HealthResponse {
    pub status: String,
    pub version: String,
    pub engine: String,
    pub threads: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct PresetsResponse {
    pub presets: Vec<PresetDefinition>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct VectorizeBase64Request {
    pub image_base64: String,
    pub params: Option<Value>,
    #[serde(default)]
    pub ai_upscale: Option<AiUpscaleConfig>,
}

#[derive(Debug, Clone, Serialize)]
pub struct SaveDialogResponse {
    pub saved: bool,
    pub path: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct BatchItemResult {
    pub input_path: String,
    pub output_path: Option<String>,
    pub ok: bool,
    pub anchors: usize,
    pub svg_kb: f64,
    pub elapsed_ms: f64,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct BatchVectorizeResponse {
    pub total: usize,
    pub succeeded: usize,
    pub failed: usize,
    pub total_elapsed_ms: f64,
    pub items: Vec<BatchItemResult>,
}

fn parse_params(raw: Option<Value>) -> VectorizeParams {
    match raw {
        Some(v) => {
            if let Some(preset_id) = v.get("preset").and_then(|p| p.as_str()) {
                VectorizeParams::from_preset(preset_id, Some(&v))
            } else {
                VectorizeParams::from_preset("", Some(&v))
            }
        }
        None => VectorizeParams::default(),
    }
}

#[tauri::command]
fn health_check() -> HealthResponse {
    HealthResponse {
        status: "ok".into(),
        version: env!("CARGO_PKG_VERSION").into(),
        engine: "Rust Native + Rayon".into(),
        threads: rayon::current_num_threads(),
    }
}

#[tauri::command]
fn list_presets() -> PresetsResponse {
    PresetsResponse {
        presets: preset_definitions(),
    }
}

#[tauri::command]
async fn detect_ai_upscaler(
    storage_dir: Option<String>,
    preferred_realesrgan_exe: Option<String>,
    preferred_vosr2_root: Option<String>,
    preferred_vosr2_python: Option<String>,
    refresh_python: Option<bool>,
) -> Result<AiEnginesStatus, String> {
    tauri::async_runtime::spawn_blocking(move || {
        if refresh_python.unwrap_or(false) {
            clear_python_probe_cache();
        }
        detect_all_engines(
            storage_dir.as_deref(),
            preferred_realesrgan_exe.as_deref(),
            preferred_vosr2_root.as_deref(),
            preferred_vosr2_python.as_deref(),
        )
    })
    .await
    .map_err(|e| format!("检测 AI 超分引擎失败: {e}"))
}

#[tauri::command]
async fn pick_ai_storage_dir() -> Result<Option<String>, String> {
    tauri::async_runtime::spawn_blocking(|| {
        let picked = rfd::FileDialog::new()
            .set_title("选择 AI 超分模型与环境存储目录")
            .pick_folder();
        Ok(picked.map(|p| p.to_string_lossy().to_string()))
    })
    .await
    .map_err(|e| format!("选择存储目录失败: {e}"))?
}

#[tauri::command]
async fn pick_ai_upscaler_exe() -> Result<Option<RealEsrganStatus>, String> {
    tauri::async_runtime::spawn_blocking(|| {
        let picked = rfd::FileDialog::new()
            .set_title("选择 Real-ESRGAN 可执行文件 (realesrgan-ncnn-vulkan.exe)")
            .add_filter("可执行程序", &["exe"])
            .pick_file();
        Ok(picked.map(|p| inspect_realesrgan_exe(&p)))
    })
    .await
    .map_err(|e| format!("选择超分程序失败: {e}"))?
}

#[tauri::command]
async fn pick_vosr2_root_dir() -> Result<Option<String>, String> {
    tauri::async_runtime::spawn_blocking(|| {
        let picked = rfd::FileDialog::new()
            .set_title("选择 VOSR 2.0 / AlphaKeep 目录（含 models 文件夹）")
            .pick_folder();
        Ok(picked.map(|p| p.to_string_lossy().to_string()))
    })
    .await
    .map_err(|e| format!("选择 VOSR 2.0 目录失败: {e}"))?
}

#[tauri::command]
fn start_ai_model_download(
    target: String,
    storage_dir: Option<String>,
    mirror: Option<String>,
) -> Result<(), String> {
    start_model_download(
        target,
        storage_dir.unwrap_or_default(),
        mirror.unwrap_or_else(|| "cn".into()),
    )
}

#[tauri::command]
fn get_ai_download_progress() -> DownloadProgress {
    get_download_progress()
}

#[tauri::command]
fn cancel_ai_model_download() -> bool {
    cancel_active_download()
}

#[tauri::command]
fn get_vosr2_progress() -> Vosr2RunProgress {
    get_vosr2_run_progress()
}

#[tauri::command]
async fn unload_vosr2_vram() -> Result<bool, String> {
    tauri::async_runtime::spawn_blocking(unload_vosr2_worker)
        .await
        .map_err(|e| format!("释放显存失败: {e}"))
}

fn vectorize_with_optional_ai(
    img_bytes: &[u8],
    params: &VectorizeParams,
    ai_cfg: Option<&AiUpscaleConfig>,
    report_progress: bool,
) -> Result<VectorizeResult, String> {
    if let Some(cfg) = ai_cfg {
        if cfg.enabled {
            let up_opt = run_ai_upscale_cached_with_options(img_bytes, cfg, &params.alpha_mode, report_progress)?;
            if let Some(up) = up_opt {
                let res = vectorize_image_with_alpha_luma(&up.png_bytes, params, up.force_luma);
                if report_progress && up.engine_used == ENGINE_VOSR2 {
                    clear_vosr2_run_progress();
                }
                let mut res = res?;
                let eng_label = if up.engine_used == ENGINE_VOSR2 {
                    "VOSR2"
                } else {
                    "Anime4×"
                };
                let tag = if up.from_cache {
                    format!("{eng_label}·{}×({}×{}·缓存)", up.scale_used, up.out_w, up.out_h)
                } else {
                    format!("{eng_label}·{}×({}×{})", up.scale_used, up.out_w, up.out_h)
                };
                res.stats.strategy.active_tags.insert(0, tag);
                return Ok(res);
            }
        }
    }
    vectorize_image(img_bytes, params)
}

#[tauri::command]
async fn vectorize_base64(req: VectorizeBase64Request) -> Result<VectorizeResult, String> {
    let params = parse_params(req.params);
    let b64 = req.image_base64;
    let ai_cfg = req.ai_upscale;
    tauri::async_runtime::spawn_blocking(move || {
        let t0 = Instant::now();
        let clean = b64
            .split_once(',')
            .map(|(_, rhs)| rhs)
            .unwrap_or(b64.as_str());
        let img_bytes = base64::engine::general_purpose::STANDARD
            .decode(clean)
            .map_err(|e| format!("Base64 解码失败: {e}"))?;
        let mut res = vectorize_with_optional_ai(&img_bytes, &params, ai_cfg.as_ref(), true)?;
        res.elapsed_ms = (t0.elapsed().as_secs_f64() * 10000.0).round() / 10.0;
        Ok(res)
    })
    .await
    .map_err(|e| format!("任务调度失败: {e}"))?
}

#[tauri::command]
async fn save_svg_dialog(default_name: String, svg_content: String) -> Result<SaveDialogResponse, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let picked = rfd::FileDialog::new()
            .set_title("导出 AI 分层 SVG")
            .set_file_name(&default_name)
            .add_filter("SVG 矢量图", &["svg"])
            .save_file();
        match picked {
            Some(path) => {
                fs::write(&path, svg_content.as_bytes())
                    .map_err(|e| format!("写入文件失败: {e}"))?;
                Ok(SaveDialogResponse {
                    saved: true,
                    path: Some(path.to_string_lossy().to_string()),
                })
            }
            None => Ok(SaveDialogResponse {
                saved: false,
                path: None,
            }),
        }
    })
    .await
    .map_err(|e| format!("对话框调用失败: {e}"))?
}

#[tauri::command]
async fn pick_batch_files() -> Result<Vec<String>, String> {
    tauri::async_runtime::spawn_blocking(|| {
        let files = rfd::FileDialog::new()
            .set_title("选择要批量矢量化的图片")
            .add_filter("图片文件", &["png", "jpg", "jpeg", "webp", "bmp"])
            .pick_files()
            .unwrap_or_default();
        Ok(files
            .into_iter()
            .map(|p| p.to_string_lossy().to_string())
            .collect())
    })
    .await
    .map_err(|e| format!("选择文件失败: {e}"))?
}

#[tauri::command]
async fn pick_output_folder() -> Result<Option<String>, String> {
    tauri::async_runtime::spawn_blocking(|| {
        let folder = rfd::FileDialog::new()
            .set_title("选择批量导出目录")
            .pick_folder();
        Ok(folder.map(|p| p.to_string_lossy().to_string()))
    })
    .await
    .map_err(|e| format!("选择目录失败: {e}"))?
}

fn output_name_key(name: &str) -> String {
    if cfg!(windows) {
        name.to_lowercase()
    } else {
        name.to_owned()
    }
}

fn batch_output_stem(input: &Path) -> &str {
    input.file_stem().and_then(|s| s.to_str()).unwrap_or("logo")
}

fn allocate_batch_output(out_dir: &Path, stem: &str, used: &mut HashSet<String>) -> PathBuf {
    for n in 1.. {
        let name = if n == 1 {
            format!("{stem}_vectra.svg")
        } else {
            format!("{stem}_vectra_{n}.svg")
        };
        if used.insert(output_name_key(&name)) {
            return out_dir.join(name);
        }
    }
    unreachable!()
}

fn write_batch_output(
    mut path: PathBuf,
    out_dir: &Path,
    stem: &str,
    used: &Mutex<HashSet<String>>,
    bytes: &[u8],
) -> io::Result<PathBuf> {
    loop {
        match OpenOptions::new().write(true).create_new(true).open(&path) {
            Ok(mut file) => {
                if let Err(err) = file.write_all(bytes) {
                    drop(file);
                    let _ = fs::remove_file(&path);
                    return Err(err);
                }
                return Ok(path);
            }
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {
                path = allocate_batch_output(out_dir, stem, &mut used.lock().unwrap());
            }
            Err(err) => return Err(err),
        }
    }
}

#[tauri::command]
async fn batch_vectorize_files(
    input_paths: Vec<String>,
    output_dir: String,
    params: Option<Value>,
    ai_upscale: Option<AiUpscaleConfig>,
) -> Result<BatchVectorizeResponse, String> {
    let parsed_params = parse_params(params);
    tauri::async_runtime::spawn_blocking(move || {
        let t_all = Instant::now();
        let out_dir = PathBuf::from(&output_dir);
        fs::create_dir_all(&out_dir).map_err(|e| format!("创建输出目录失败: {e}"))?;

        let mut used = HashSet::new();
        for entry in fs::read_dir(&out_dir).map_err(|e| format!("读取输出目录失败: {e}"))? {
            let entry = entry.map_err(|e| format!("读取输出目录条目失败: {e}"))?;
            used.insert(output_name_key(&entry.file_name().to_string_lossy()));
        }
        let output_paths: Vec<_> = input_paths.iter().map(|input| {
            allocate_batch_output(&out_dir, batch_output_stem(Path::new(input)), &mut used)
        }).collect();
        let used = Mutex::new(used);
        let items: Vec<BatchItemResult> = input_paths
            .par_iter()
            .zip(output_paths.into_par_iter())
            .map(|(in_path_str, out_path)| {
                let t0 = Instant::now();
                let in_path = Path::new(in_path_str);

                match fs::read(in_path)
                    .map_err(|e| format!("读取失败: {e}"))
                    .and_then(|bytes| vectorize_with_optional_ai(&bytes, &parsed_params, ai_upscale.as_ref(), false))
                {
                    Ok(res) => match write_batch_output(
                        out_path, &out_dir, batch_output_stem(in_path), &used, res.svg.as_bytes(),
                    ) {
                        Ok(out_path) => BatchItemResult {
                            input_path: in_path_str.clone(),
                            output_path: Some(out_path.to_string_lossy().to_string()),
                            ok: true,
                            anchors: res.stats.total_anchors,
                            svg_kb: res.stats.svg_kb,
                            elapsed_ms: (t0.elapsed().as_secs_f64() * 10000.0).round() / 10.0,
                            error: None,
                        },
                        Err(e) => BatchItemResult {
                            input_path: in_path_str.clone(),
                            output_path: None,
                            ok: false,
                            anchors: 0,
                            svg_kb: 0.0,
                            elapsed_ms: (t0.elapsed().as_secs_f64() * 10000.0).round() / 10.0,
                            error: Some(format!("写出失败: {e}")),
                        },
                    },
                    Err(err) => BatchItemResult {
                        input_path: in_path_str.clone(),
                        output_path: None,
                        ok: false,
                        anchors: 0,
                        svg_kb: 0.0,
                        elapsed_ms: (t0.elapsed().as_secs_f64() * 10000.0).round() / 10.0,
                        error: Some(err),
                    },
                }
            })
            .collect();

        let succeeded = items.iter().filter(|i| i.ok).count();
        let failed = items.len() - succeeded;
        Ok(BatchVectorizeResponse {
            total: items.len(),
            succeeded,
            failed,
            total_elapsed_ms: (t_all.elapsed().as_secs_f64() * 10000.0).round() / 10.0,
            items,
        })
    })
    .await
    .map_err(|e| format!("批量任务调度失败: {e}"))?
}

#[tauri::command]
async fn list_system_fonts() -> Result<Vec<SystemFontInfo>, String> {
    tauri::async_runtime::spawn_blocking(query_system_fonts)
        .await
        .map_err(|e| format!("读取系统字体失败: {e}"))
}

#[tauri::command]
async fn text_to_vector_paths(req: TextOutlineRequest) -> Result<TextOutlineResult, String> {
    tauri::async_runtime::spawn_blocking(move || outline_text_paths(&req))
        .await
        .map_err(|e| format!("文字转曲任务失败: {e}"))?
}

#[tauri::command]
async fn boolean_op_paths(req: BooleanOpRequest) -> Result<BooleanOpResult, String> {
    tauri::async_runtime::spawn_blocking(move || run_boolean_op(&req))
        .await
        .map_err(|e| format!("布尔运算任务失败: {e}"))?
}

#[tauri::command]
async fn save_ai_dialog(
    default_name: String,
    width: f64,
    height: f64,
    layers: Vec<AiLayer>,
) -> Result<SaveDialogResponse, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let bytes = generate_ai_pdf_bytes(width, height, &layers);
        let picked = rfd::FileDialog::new()
            .set_title("导出 Adobe Illustrator (.ai) 文件")
            .set_file_name(&default_name)
            .add_filter("Adobe Illustrator (*.ai)", &["ai"])
            .save_file();
        match picked {
            Some(path) => {
                fs::write(&path, &bytes).map_err(|e| format!("写入 .ai 文件失败: {e}"))?;
                Ok(SaveDialogResponse {
                    saved: true,
                    path: Some(path.to_string_lossy().to_string()),
                })
            }
            None => Ok(SaveDialogResponse {
                saved: false,
                path: None,
            }),
        }
    })
    .await
    .map_err(|e| format!("导出 .ai 对话框失败: {e}"))?
}

#[tauri::command]
async fn generate_ai_base64(
    width: f64,
    height: f64,
    layers: Vec<AiLayer>,
) -> Result<String, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let bytes = generate_ai_pdf_bytes(width, height, &layers);
        base64::engine::general_purpose::STANDARD.encode(bytes)
    })
    .await
    .map_err(|e| format!("生成 .ai 数据失败: {e}"))
}

#[cfg(target_os = "windows")]
mod win_shortcuts {
    use std::ffi::c_void;
    use std::sync::atomic::{AtomicIsize, Ordering};

    const GWLP_WNDPROC: i32 = -4;
    const WM_SYSCOMMAND: u32 = 0x0112;
    const SC_KEYMENU: usize = 0xF100;

    static ORIG_WNDPROC: AtomicIsize = AtomicIsize::new(0);

    #[link(name = "user32")]
    extern "system" {
        fn SetWindowLongPtrW(hwnd: *mut c_void, n_index: i32, dw_new_long: isize) -> isize;
        fn CallWindowProcW(
            lp_prev_wnd_func: isize,
            hwnd: *mut c_void,
            msg: u32,
            wparam: usize,
            lparam: isize,
        ) -> isize;
    }

    unsafe extern "system" fn subclass_wndproc(
        hwnd: *mut c_void,
        msg: u32,
        wparam: usize,
        lparam: isize,
    ) -> isize {
        // Suppress keyboard-activated Windows system menu (Alt+Space / Alt / F10),
        // while preserving Alt+F4 (SC_CLOSE) and mouse titlebar interactions.
        if msg == WM_SYSCOMMAND && (wparam & 0xFFF0) == SC_KEYMENU {
            return 0;
        }
        let orig = ORIG_WNDPROC.load(Ordering::Relaxed);
        if orig != 0 {
            CallWindowProcW(orig, hwnd, msg, wparam, lparam)
        } else {
            0
        }
    }

    pub fn install(hwnd: *mut c_void) {
        unsafe {
            let prev = SetWindowLongPtrW(hwnd, GWLP_WNDPROC, subclass_wndproc as *const () as isize);
            if prev != 0 {
                ORIG_WNDPROC.store(prev, Ordering::Relaxed);
            }
        }
    }
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .setup(|app| {
            #[cfg(target_os = "windows")]
            {
                use tauri::Manager;
                if let Some(win) = app.get_webview_window("main") {
                    if let Ok(hwnd) = win.hwnd() {
                        win_shortcuts::install(hwnd.0 as *mut std::ffi::c_void);
                    }
                }
            }
            Ok(())
        })
        .on_window_event(|_window, event| {
            if let tauri::WindowEvent::Destroyed = event {
                engine::upscale::shutdown_vosr2();
                cancel_active_download();
            }
        })
        .invoke_handler(tauri::generate_handler![
            health_check,
            list_presets,
            detect_ai_upscaler,
            pick_ai_storage_dir,
            pick_ai_upscaler_exe,
            pick_vosr2_root_dir,
            start_ai_model_download,
            get_ai_download_progress,
            cancel_ai_model_download,
            get_vosr2_progress,
            unload_vosr2_vram,
            vectorize_base64,
            save_svg_dialog,
            save_ai_dialog,
            generate_ai_base64,
            list_system_fonts,
            text_to_vector_paths,
            boolean_op_paths,
            pick_batch_files,
            pick_output_folder,
            batch_vectorize_files,
        ])
        .run(tauri::generate_context!())
        .expect("error while running Vectra");
}


#[cfg(test)]
mod batch_tests {
    use super::*;

    #[test]
    fn batch_output_allocation_reserves_names_and_avoids_race_overwrites() {
        let out_dir = std::env::temp_dir().join(format!("vectra_batch_test_{}", std::process::id()));
        fs::create_dir(&out_dir).unwrap();
        let existing = "logo_vectra.svg";
        fs::write(out_dir.join(existing), b"existing").unwrap();
        let mut used = HashSet::from([output_name_key(existing)]);
        let first = allocate_batch_output(&out_dir, "logo", &mut used);
        assert_eq!(first, out_dir.join("logo_vectra_2.svg"));
        let second = allocate_batch_output(&out_dir, "logo", &mut used);
        assert_eq!(second, out_dir.join("logo_vectra_3.svg"));
        if cfg!(windows) {
            assert_eq!(allocate_batch_output(&out_dir, "LOGO", &mut used), out_dir.join("LOGO_vectra_4.svg"));
        }
        fs::write(&first, b"racer").unwrap();
        let output = write_batch_output(first.clone(), &out_dir, "logo", &Mutex::new(used), b"new").unwrap();
        assert_ne!(output, second);
        assert_eq!(fs::read(&first).unwrap(), b"racer");
        assert_eq!(fs::read(out_dir.join(existing)).unwrap(), b"existing");
        assert_eq!(fs::read(&output).unwrap(), b"new");
        for path in [output, first, out_dir.join(existing)] {
            fs::remove_file(path).unwrap();
        }
        fs::remove_dir(out_dir).unwrap();
    }
}
