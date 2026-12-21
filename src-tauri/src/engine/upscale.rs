use image::ImageFormat;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::{BufRead, BufReader, Cursor, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex, OnceLock, Weak};
use std::time::{Duration, Instant};

#[cfg(target_os = "windows")]
use std::os::windows::process::CommandExt;

#[cfg(target_os = "windows")]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

const VOSR2_STANDALONE_PY: &str = include_str!("vosr2_standalone.py");
const VOSR2_WORKER_PY: &str = include_str!("vosr2_worker.py");
const VOSR2_ENV_SETUP_PY: &str = include_str!("vosr2_env_setup.py");

pub const ENGINE_REALESRGAN: &str = "realesrgan_anime";
pub const ENGINE_VOSR2: &str = "vosr2";

pub const REALESRGAN_ZIP_GITHUB: &str =
    "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesrgan-ncnn-vulkan-20220424-windows.zip";
pub const REALESRGAN_ZIP_MIRROR: &str =
    "https://gh-proxy.com/https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesrgan-ncnn-vulkan-20220424-windows.zip";

const PYTHON_EMBED_OFFICIAL: &str =
    "https://www.python.org/ftp/python/3.11.9/python-3.11.9-embed-amd64.zip";
const PYTHON_EMBED_MIRROR: &str =
    "https://mirrors.huaweicloud.com/python/3.11.9/python-3.11.9-embed-amd64.zip";

const VOSR2_MS_BASE: &str =
    "https://modelscope.cn/api/v1/models/LULALULALU/VOSR_CKPT/repo?Revision=master&FilePath=";
const VOSR2_HF_BASE: &str = "https://huggingface.co/CSWRY/VOSR/resolve/main/";

/// Exact 5 official VOSR 2.0 weight files (total 6,972,392,281 bytes ≈ 6.49 GB).
pub const VOSR2_FILES: &[(&str, u64)] = &[
    ("Qwen-Image-vae-2d/config.json", 754),
    (
        "Qwen-Image-vae-2d/diffusion_pytorch_model.safetensors",
        178_418_892,
    ),
    ("VOSR2/args.json", 816),
    ("VOSR2/checkpoints/ema_model.safetensors", 5_576_385_424),
    (
        "torch_cache/checkpoints/dinov2_vitl14_pretrain.pth",
        1_217_586_395,
    ),
];

/// Curated Real-ESRGAN anime-4x model stems (byte-identical official weights).
const CURATED_ANIME_MODELS: &[&str] = &[
    "realesrgan-x4plus-anime",
    "models-Real-ESRGAN-anime-x4",
];

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default)]
pub struct AiUpscaleConfig {
    pub enabled: bool,
    /// "realesrgan_anime" | "vosr2"
    pub engine: String,
    /// Base directory for downloaded models/runtimes (defaults to %LOCALAPPDATA%\Vectra\ai-models)
    pub storage_dir: String,
    /// Optional explicit path to realesrgan-ncnn-vulkan.exe
    pub realesrgan_exe_path: String,
    /// Optional explicit path to VOSR 2.0 root (e.g. D:\AlphaKeep-便携版 or custom folder)
    pub vosr2_root_dir: String,
    /// Optional explicit path to python.exe with torch+CUDA
    pub vosr2_python_path: String,
    /// Keep VOSR 2.0 loaded in VRAM across runs (default false)
    pub vosr2_keep_loaded: bool,
    /// "auto" | "low" | "high"
    pub vosr2_low_vram: String,
    /// 4 (recommended) or 2
    pub scale: u32,
    /// Only trigger AI upscale when max(w, h) <= max_input_dim (0 = always)
    pub max_input_dim: u32,
    /// Legacy back-compat fields
    pub exe_path: String,
    pub model_name: String,
}

impl Default for AiUpscaleConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            engine: ENGINE_REALESRGAN.into(),
            storage_dir: String::new(),
            realesrgan_exe_path: String::new(),
            vosr2_root_dir: String::new(),
            vosr2_python_path: String::new(),
            vosr2_keep_loaded: false,
            vosr2_low_vram: "auto".into(),
            scale: 4,
            max_input_dim: 1024,
            exe_path: String::new(),
            model_name: "realesrgan-x4plus-anime".into(),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct RealEsrganStatus {
    pub ready: bool,
    pub exe_path: String,
    pub models_dir: String,
    pub model_name: String,
    pub has_anime_model: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct Vosr2Status {
    pub ready: bool,
    pub weights_ready: bool,
    pub python_ready: bool,
    pub root_dir: String,
    pub models_dir: String,
    pub python_path: String,
    pub missing_files: Vec<String>,
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
    pub gpu_name: String,
    pub cuda_available: bool,
    pub worker_loaded: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct AiEnginesStatus {
    pub storage_dir: String,
    pub realesrgan: RealEsrganStatus,
    pub vosr2: Vosr2Status,
}

#[derive(Debug, Clone, Serialize)]
pub struct DownloadProgress {
    pub active: bool,
    pub target: String,
    pub stage: String,
    pub current_file: String,
    pub percent: f64,
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
    pub speed_mbps: f64,
    pub done: bool,
    pub cancelled: bool,
    pub error: Option<String>,
}

impl Default for DownloadProgress {
    fn default() -> Self {
        Self {
            active: false,
            target: String::new(),
            stage: String::new(),
            current_file: String::new(),
            percent: 0.0,
            downloaded_bytes: 0,
            total_bytes: 0,
            speed_mbps: 0.0,
            done: false,
            cancelled: false,
            error: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct Vosr2RunProgress {
    pub active: bool,
    /// "load" | "encode" | "infer" | "decode" | "vectorize" | "done"
    pub stage: String,
    pub stage_label: String,
    pub done: u32,
    pub total: u32,
    pub percent: f64,
    pub detail: String,
}

#[derive(Debug, Clone)]
pub struct AiUpscaledOutput {
    pub png_bytes: Vec<u8>,
    pub orig_w: u32,
    pub orig_h: u32,
    pub out_w: u32,
    pub out_h: u32,
    pub scale_used: u32,
    pub engine_used: String,
    pub model_used: String,
    pub force_luma: bool,
    pub elapsed_ms: f64,
    pub from_cache: bool,
}

#[derive(Clone)]
struct CachedEntry {
    key: u64,
    engine: String,
    backend_id: String,
    model_name: String,
    runtime_path: String,
    low_vram: String,
    alpha_only: bool,
    scale: u32,
    output: AiUpscaledOutput,
}

#[derive(Clone)]
struct PythonProbeCache {
    ok: bool,
    cuda_available: bool,
    gpu_name: String,
}

struct PersistentVosr2Worker {
    python_path: String,
    process: Arc<Mutex<VosrProcess>>,
    stdin: mpsc::Sender<String>,
    stdout: mpsc::Receiver<String>,
    stderr: StderrTail,
}

static UPSCALE_CACHE: OnceLock<Mutex<Option<CachedEntry>>> = OnceLock::new();
static PYTHON_PROBE_CACHE: OnceLock<Mutex<HashMap<String, PythonProbeCache>>> = OnceLock::new();
static VOSR2_WORKER: OnceLock<Mutex<Option<PersistentVosr2Worker>>> = OnceLock::new();
type VosrProcessList = Vec<(bool, Weak<Mutex<VosrProcess>>)>;
static VOSR_PROCESSES: Mutex<VosrProcessList> = Mutex::new(Vec::new());
static VOSR_SHUTDOWN: AtomicBool = AtomicBool::new(false);
static VOSR2_RUN_PROGRESS: OnceLock<Mutex<Vosr2RunProgress>> = OnceLock::new();
static DOWNLOAD_PROGRESS: OnceLock<Mutex<DownloadProgress>> = OnceLock::new();
static DOWNLOAD_CANCEL: AtomicBool = AtomicBool::new(false);
static ACTIVE_DL_PID: AtomicU32 = AtomicU32::new(0);
static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

pub fn default_storage_dir() -> PathBuf {
    if let Ok(local_app) = std::env::var("LOCALAPPDATA") {
        let p = PathBuf::from(local_app).join("Vectra").join("ai-models");
        return p;
    }
    if let Ok(cur) = std::env::current_exe() {
        if let Some(dir) = cur.parent() {
            return dir.join("ai-models");
        }
    }
    std::env::temp_dir().join("Vectra").join("ai-models")
}

pub fn resolve_storage_dir(preferred: Option<&str>) -> PathBuf {
    if let Some(s) = preferred {
        let t = s.trim();
        if !t.is_empty() {
            return PathBuf::from(t);
        }
    }
    default_storage_dir()
}

fn find_realesrgan_models_dir(exe_path: &Path) -> Option<PathBuf> {
    let parent = exe_path.parent()?;
    let candidates = [
        parent.join("models"),
        parent.parent().map(|p| p.join("models")).unwrap_or_default(),
        parent.join("models-pro"),
        parent.parent().map(|p| p.join("models-pro")).unwrap_or_default(),
    ];
    for c in candidates {
        if find_curated_anime_model(&c).is_some() {
            return std::path::absolute(c).ok();
        }
    }
    None
}

fn find_curated_anime_model(models_dir: &Path) -> Option<String> {
    let Ok(rd) = fs::read_dir(models_dir) else {
        return None;
    };
    let mut params = HashSet::new();
    let mut bins = HashSet::new();
    for entry in rd.flatten() {
        let p = entry.path();
        if !p.is_file() {
            continue;
        }
        let Some(ext) = p.extension().and_then(|e| e.to_str()) else {
            continue;
        };
        let Some(stem) = p.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        if ext.eq_ignore_ascii_case("param") {
            params.insert(stem.to_string());
        } else if ext.eq_ignore_ascii_case("bin") {
            bins.insert(stem.to_string());
        }
    }
    let available: HashSet<String> = params.intersection(&bins).cloned().collect();
    for &wanted in CURATED_ANIME_MODELS {
        if let Some(found) = available
            .iter()
            .find(|m| m.eq_ignore_ascii_case(wanted))
        {
            return Some(found.clone());
        }
    }
    None
}

pub fn inspect_realesrgan_exe(exe_path: &Path) -> RealEsrganStatus {
    let absolute_exe = std::path::absolute(exe_path).ok();
    let exe_path = absolute_exe.as_deref().unwrap_or(exe_path);
    if !exe_path.is_file() {
        return RealEsrganStatus {
            ready: false,
            exe_path: String::new(),
            models_dir: String::new(),
            model_name: "realesrgan-x4plus-anime".into(),
            has_anime_model: false,
        };
    }
    let models_dir = find_realesrgan_models_dir(exe_path);
    let matched = models_dir
        .as_deref()
        .and_then(find_curated_anime_model);
    let has_anime_model = matched.is_some();
    RealEsrganStatus {
        ready: has_anime_model,
        exe_path: exe_path.to_string_lossy().to_string(),
        models_dir: models_dir
            .map(|p| p.to_string_lossy().to_string())
            .unwrap_or_default(),
        model_name: matched.unwrap_or_else(|| "realesrgan-x4plus-anime".into()),
        has_anime_model,
    }
}

pub fn detect_realesrgan(storage_dir: &Path, preferred_exe: Option<&str>) -> RealEsrganStatus {
    if let Some(p) = preferred_exe {
        let trimmed = p.trim();
        if !trimmed.is_empty() {
            let st = inspect_realesrgan_exe(Path::new(trimmed));
            if st.ready {
                return st;
            }
        }
    }

    let mut candidates: Vec<PathBuf> = Vec::new();
    // 1. Vectra managed download location
    candidates.push(
        storage_dir
            .join("realesrgan")
            .join("realesrgan-ncnn-vulkan.exe"),
    );
    // 2. Exe sibling folders
    if let Ok(cur) = std::env::current_exe() {
        if let Some(dir) = cur.parent() {
            candidates.push(dir.join("realesrgan-ncnn-vulkan.exe"));
            candidates.push(dir.join("realesrgan").join("realesrgan-ncnn-vulkan.exe"));
            candidates.push(
                dir.join("ai-models")
                    .join("realesrgan")
                    .join("realesrgan-ncnn-vulkan.exe"),
            );
            candidates.push(dir.join("tools").join("realesrgan-ncnn-vulkan.exe"));
        }
    }
    // 3. Common user folders on E:/D:/C:
    for root in ["E:\\Real-ESRGAN", "D:\\Real-ESRGAN", "C:\\Real-ESRGAN"] {
        let rp = Path::new(root);
        if rp.is_dir() {
            candidates.push(rp.join("realesrgan-ncnn-vulkan.exe"));
            if let Ok(rd) = fs::read_dir(rp) {
                for entry in rd.flatten() {
                    let sub = entry.path();
                    if sub.is_dir() {
                        candidates.push(sub.join("realesrgan-ncnn-vulkan.exe"));
                    }
                }
            }
        }
    }
    if let Ok(local_app) = std::env::var("LOCALAPPDATA") {
        let up = Path::new(&local_app)
            .join("Programs")
            .join("Upscayl")
            .join("resources")
            .join("bin");
        candidates.push(up.join("upscayl-bin.exe"));
        candidates.push(up.join("realesrgan-ncnn-vulkan.exe"));
    }
    if let Ok(path_env) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_env) {
            candidates.push(dir.join("realesrgan-ncnn-vulkan.exe"));
        }
    }

    let mut first_exe_without_model: Option<RealEsrganStatus> = None;
    for cand in candidates {
        if cand.is_file() {
            let st = inspect_realesrgan_exe(&cand);
            if st.ready {
                return st;
            }
            if first_exe_without_model.is_none() && !st.exe_path.is_empty() {
                first_exe_without_model = Some(st);
            }
        }
    }

    first_exe_without_model.unwrap_or(RealEsrganStatus {
        ready: false,
        exe_path: String::new(),
        models_dir: String::new(),
        model_name: "realesrgan-x4plus-anime".into(),
        has_anime_model: false,
    })
}

fn read_alphakeep_settings_path(root: &Path, key: &str) -> Option<PathBuf> {
    for rel in ["data/settings.json", "settings.json"] {
        let path = root.join(rel);
        let Ok(raw) = fs::read_to_string(&path) else {
            continue;
        };
        let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) else {
            continue;
        };
        if let Some(s) = val.get(key).and_then(|v| v.as_str()) {
            let trimmed = s.trim();
            if !trimmed.is_empty() {
                return Some(PathBuf::from(trimmed));
            }
        }
    }
    None
}

fn collect_alphakeep_runtime_pythons(base: &Path, out: &mut Vec<PathBuf>) {
    if !base.is_dir() {
        return;
    }
    let mut cuda_first = Vec::new();
    let mut others = Vec::new();
    if let Ok(rd) = fs::read_dir(base) {
        for entry in rd.flatten() {
            let sub = entry.path();
            if !sub.is_dir() {
                continue;
            }
            let name = entry.file_name().to_string_lossy().to_lowercase();
            if name == "runtime" || name.starts_with("runtime-") {
                let py = sub.join("python.exe");
                if py.is_file() {
                    if name.contains("cu") {
                        cuda_first.push(py);
                    } else {
                        others.push(py);
                    }
                }
            }
        }
    }
    cuda_first.sort();
    others.sort();
    out.extend(cuda_first);
    out.extend(others);
}

fn resolve_vosr2_models_dir(root: &Path) -> PathBuf {
    let mut candidates = vec![root.join("models"), root.join("data").join("models")];
    if let Some(configured) = read_alphakeep_settings_path(root, "models") {
        candidates.push(configured);
    }
    candidates.push(root.to_path_buf());

    let mut best_dir = root.join("models");
    let mut best_bytes = 0u64;
    let mut has_best = false;
    let mut seen = HashSet::new();

    for cand in candidates {
        let norm = cand.to_string_lossy().to_lowercase();
        if !seen.insert(norm) {
            continue;
        }
        let check = check_vosr2_weights(&cand);
        if check.0 {
            return cand;
        }
        if !has_best || check.2 > best_bytes {
            best_dir = cand;
            best_bytes = check.2;
            has_best = true;
        }
    }
    best_dir
}

fn check_vosr2_weights(models_dir: &Path) -> (bool, Vec<String>, u64, u64) {
    let mut missing = Vec::new();
    let mut downloaded = 0u64;
    let mut total = 0u64;
    for &(rel, expected_size) in VOSR2_FILES {
        total += expected_size;
        let full = models_dir.join(rel);
        let part = PathBuf::from(format!("{}.part", full.to_string_lossy()));
        let full_len = fs::metadata(&full).map(|m| m.len()).unwrap_or(0);
        if full_len == expected_size {
            downloaded += expected_size;
        } else {
            let part_len = fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
            if part_len <= expected_size {
                downloaded += part_len;
            }
            missing.push(rel.to_string());
        }
    }
    (missing.is_empty(), missing, downloaded, total)
}

fn probe_python_for_vosr2(py_path: &Path) -> PythonProbeCache {
    if !py_path.is_file() {
        return PythonProbeCache {
            ok: false,
            cuda_available: false,
            gpu_name: String::new(),
        };
    }
    let key = py_path.to_string_lossy().to_string();
    let cache = PYTHON_PROBE_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock() {
        if let Some(hit) = guard.get(&key) {
            return hit.clone();
        }
    }

    let mut cmd = Command::new(py_path);
    cmd.arg("-c").arg(
        "import torch, numpy, PIL, safetensors; \
         c=torch.cuda.is_available(); \
         g=torch.cuda.get_device_name(0) if c else ''; \
         print('OK|' + ('1' if c else '0') + '|' + g)",
    );
    let mut res = PythonProbeCache {
        ok: false,
        cuda_available: false,
        gpu_name: String::new(),
    };
    let status = wait_vosr_process(&mut cmd, Duration::from_secs(60), || false, |line| {
        if let Some((cuda, gpu)) = line.strip_prefix("OK|").and_then(|line| line.split_once('|')) {
            res.ok = true;
            res.cuda_available = cuda == "1";
            res.gpu_name = gpu.trim().to_string();
        }
    });
    if !matches!(status, Ok((status, _)) if status.success()) {
        res.ok = false;
        res.cuda_available = false;
        res.gpu_name.clear();
    }

    if let Ok(mut guard) = cache.lock() {
        guard.insert(key, res.clone());
    }
    res
}

pub fn clear_python_probe_cache() {
    if let Some(cache) = PYTHON_PROBE_CACHE.get() {
        if let Ok(mut g) = cache.lock() {
            g.clear();
        }
    }
}

pub fn detect_vosr2(
    storage_dir: &Path,
    preferred_root: Option<&str>,
    preferred_python: Option<&str>,
) -> Vosr2Status {
    let mut root_candidates: Vec<PathBuf> = Vec::new();
    if let Some(r) = preferred_root {
        let t = r.trim();
        if !t.is_empty() {
            root_candidates.push(PathBuf::from(t));
        }
    }
    root_candidates.push(storage_dir.join("vosr2"));
    if let Ok(cur) = std::env::current_exe() {
        if let Some(dir) = cur.parent() {
            root_candidates.push(dir.join("ai-models").join("vosr2"));
            root_candidates.push(dir.join("vosr2"));
        }
    }
    for common in [
        "D:\\AlphaKeep",
        "E:\\AlphaKeep",
        "C:\\AlphaKeep",
        "D:\\AlphaKeep-便携版",
        "E:\\AlphaKeep-便携版",
        "C:\\AlphaKeep-便携版",
        "D:\\VOSR2",
        "E:\\VOSR2",
    ] {
        root_candidates.push(PathBuf::from(common));
    }

    let mut chosen_root = storage_dir.join("vosr2");
    let mut chosen_models_dir = chosen_root.join("models");
    let mut best_weights = check_vosr2_weights(&chosen_models_dir);

    for cand in &root_candidates {
        if !cand.is_dir() {
            continue;
        }
        let mdir = resolve_vosr2_models_dir(cand);
        let check = check_vosr2_weights(&mdir);
        if check.0 {
            chosen_root = if mdir == *cand && cand.file_name().is_some_and(|name| name.eq_ignore_ascii_case("models")) {
                cand.parent().unwrap_or(cand).to_path_buf()
            } else {
                cand.clone()
            };
            chosen_models_dir = mdir;
            best_weights = check;
            break;
        }
        if check.2 > best_weights.2 {
            chosen_root = cand.clone();
            chosen_models_dir = mdir;
            best_weights = check;
        }
    }

    // Detect Python + PyTorch runtime
    let mut py_candidates: Vec<PathBuf> = Vec::new();
    if let Some(py) = preferred_python {
        let t = py.trim();
        if !t.is_empty() {
            py_candidates.push(PathBuf::from(t));
        }
    }
    py_candidates.push(chosen_root.join("python").join("python.exe"));
    py_candidates.push(chosen_root.join(".venv").join("Scripts").join("python.exe"));
    if let Some(rt) = read_alphakeep_settings_path(&chosen_root, "runtime") {
        py_candidates.push(rt.join("python.exe"));
    }
    collect_alphakeep_runtime_pythons(&chosen_root, &mut py_candidates);
    collect_alphakeep_runtime_pythons(&chosen_root.join("data"), &mut py_candidates);
    if let Some(models_parent) = chosen_models_dir.parent() {
        collect_alphakeep_runtime_pythons(models_parent, &mut py_candidates);
    }
    py_candidates.push(storage_dir.join("vosr2").join("python").join("python.exe"));
    for common in [
        "D:\\AlphaKeep",
        "E:\\AlphaKeep",
        "C:\\AlphaKeep",
    ] {
        let root = Path::new(common);
        if let Some(rt) = read_alphakeep_settings_path(root, "runtime") {
            py_candidates.push(rt.join("python.exe"));
        }
        collect_alphakeep_runtime_pythons(&root.join("data"), &mut py_candidates);
        collect_alphakeep_runtime_pythons(root, &mut py_candidates);
    }
    for common in [
        "D:\\AlphaKeep-便携版\\python\\python.exe",
        "E:\\AlphaKeep-便携版\\python\\python.exe",
        "C:\\AlphaKeep-便携版\\python\\python.exe",
    ] {
        py_candidates.push(PathBuf::from(common));
    }
    if let Ok(path_env) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_env) {
            let p = dir.join("python.exe");
            // Skip WindowsApps 0-byte store stub
            if !p.to_string_lossy().to_lowercase().contains("windowsapps") {
                py_candidates.push(p);
            }
        }
    }

    let mut python_ready = false;
    let mut python_path = String::new();
    let mut gpu_name = String::new();
    let mut cuda_available = false;
    let mut seen = HashSet::new();

    for cand in py_candidates {
        let norm = cand.to_string_lossy().to_lowercase();
        if !seen.insert(norm) || !cand.is_file() {
            continue;
        }
        let probe = probe_python_for_vosr2(&cand);
        if probe.ok {
            python_ready = true;
            python_path = cand.to_string_lossy().to_string();
            cuda_available = probe.cuda_available;
            gpu_name = probe.gpu_name;
            if cuda_available {
                break;
            }
        }
    }

    let worker_loaded = active_vosr_processes(true).into_iter().any(|process| {
        let mut process = process.lock().unwrap();
        !process.terminated && matches!(process.child.try_wait(), Ok(None))
    });

    Vosr2Status {
        ready: best_weights.0 && python_ready,
        weights_ready: best_weights.0,
        python_ready,
        root_dir: chosen_root.to_string_lossy().to_string(),
        models_dir: chosen_models_dir.to_string_lossy().to_string(),
        python_path,
        missing_files: best_weights.1,
        downloaded_bytes: best_weights.2,
        total_bytes: best_weights.3,
        gpu_name,
        cuda_available,
        worker_loaded,
    }
}

pub fn detect_all_engines(
    storage_dir: Option<&str>,
    preferred_realesrgan_exe: Option<&str>,
    preferred_vosr2_root: Option<&str>,
    preferred_vosr2_python: Option<&str>,
) -> AiEnginesStatus {
    let storage = resolve_storage_dir(storage_dir);
    let realesrgan = detect_realesrgan(&storage, preferred_realesrgan_exe);
    let vosr2 = detect_vosr2(&storage, preferred_vosr2_root, preferred_vosr2_python);
    AiEnginesStatus {
        storage_dir: storage.to_string_lossy().to_string(),
        realesrgan,
        vosr2,
    }
}

fn ensure_vosr2_scripts() -> Result<PathBuf, String> {
    static SCRIPT_LOCK: Mutex<()> = Mutex::new(());
    let _guard = SCRIPT_LOCK.lock().unwrap();
    let dir = std::env::temp_dir().join("vectra_vosr2_scripts_v25");
    fs::create_dir_all(&dir).map_err(|e| format!("创建 VOSR2 脚本目录失败: {e}"))?;
    let standalone_p = dir.join("vosr2_standalone.py");
    let worker_p = dir.join("vosr2_worker.py");
    if fs::metadata(&standalone_p).map(|m| m.len()).unwrap_or(0)
        != VOSR2_STANDALONE_PY.len() as u64
    {
        fs::write(&standalone_p, VOSR2_STANDALONE_PY)
            .map_err(|e| format!("写入 vosr2_standalone.py 失败: {e}"))?;
    }
    if fs::read_to_string(&worker_p).ok().as_deref() != Some(VOSR2_WORKER_PY) {
        fs::write(&worker_p, VOSR2_WORKER_PY)
            .map_err(|e| format!("写入 vosr2_worker.py 失败: {e}"))?;
    }
    Ok(worker_p)
}

pub fn get_vosr2_run_progress() -> Vosr2RunProgress {
    let lock = VOSR2_RUN_PROGRESS.get_or_init(|| Mutex::new(Vosr2RunProgress::default()));
    lock.lock().map(|g| g.clone()).unwrap_or_default()
}

pub fn set_vosr2_run_progress(p: Vosr2RunProgress) {
    let lock = VOSR2_RUN_PROGRESS.get_or_init(|| Mutex::new(Vosr2RunProgress::default()));
    if let Ok(mut g) = lock.lock() {
        *g = p;
    }
}

pub fn clear_vosr2_run_progress() {
    set_vosr2_run_progress(Vosr2RunProgress::default());
}

fn handle_vosr2_progress_line(trimmed: &str) -> bool {
    if !trimmed.starts_with('{') || !trimmed.contains("\"progress\"") {
        return false;
    }
    let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) else {
        return false;
    };
    if val.get("progress").and_then(|v| v.as_bool()) != Some(true) {
        return false;
    }
    let raw_stage = val.get("stage").and_then(|v| v.as_str()).unwrap_or("");
    let done = val.get("done").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
    let total = val.get("total").and_then(|v| v.as_u64()).unwrap_or(1).max(1) as u32;
    let frac = (done as f64 / total as f64).clamp(0.0, 1.0);

    let (stage, stage_label, percent, detail) = match raw_stage {
        "load" => {
            if done == 0 {
                ("load", "加载模型", 4.0, "正在将 VOSR 2.0 权重加载至显存…".to_string())
            } else {
                ("encode", "编码", 15.0, "模型加载完成，开始 VAE 编码…".to_string())
            }
        }
        "vae_encode" => {
            let pct = 15.0 + frac * 17.0; // 15% -> 32%
            let det = if done == 0 {
                "正在进行 VAE 编码…".to_string()
            } else if done >= total {
                format!("编码完成 ({done}/{total})，准备扩散推理…")
            } else {
                format!("VAE 编码分块 {done}/{total}")
            };
            ("encode", "编码", pct, det)
        }
        "dino" => (
            "infer",
            "推理",
            35.0,
            "正在提取 DINOv2 语义特征…".to_string(),
        ),
        "dit" => {
            let pct = 32.0 + frac * 46.0; // 32% -> 78%
            let det = if done >= total {
                format!("推理完成 ({done}/{total})，进入 VAE 解码…")
            } else {
                format!("DiT 扩散推理分块 {done}/{total}")
            };
            ("infer", "推理", pct, det)
        }
        "vae_decode" => {
            let pct = 78.0 + frac * 18.0; // 78% -> 96%
            let det = if done >= total {
                format!("解码完成 ({done}/{total})，色彩对齐中…")
            } else {
                format!("VAE 解码分块 {done}/{total}")
            };
            ("decode", "解码", pct, det)
        }
        "align" | "save" => (
            "vectorize",
            "矢量化",
            98.0,
            "VOSR 2.0 超分完成，正在矢量化…".to_string(),
        ),
        _ => return true,
    };

    set_vosr2_run_progress(Vosr2RunProgress {
        active: true,
        stage: stage.to_string(),
        stage_label: stage_label.to_string(),
        done,
        total,
        percent: (percent * 10.0).round() / 10.0,
        detail,
    });
    true
}

const INFERENCE_TIMEOUT: Duration = Duration::from_secs(15 * 60);
const SETUP_TIMEOUT: Duration = Duration::from_secs(90 * 60);

#[cfg(windows)]
mod process_job {
    use std::ffi::c_void;
    use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
    use std::process::Child;
    use std::ptr;

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateJobObjectW(attributes: *const c_void, name: *const u16) -> *mut c_void;
        fn AssignProcessToJobObject(job: *mut c_void, process: *mut c_void) -> i32;
        fn TerminateJobObject(job: *mut c_void, code: u32) -> i32;
    }

    pub(super) fn attach(child: &Child) -> Option<OwnedHandle> {
        unsafe {
            let job = CreateJobObjectW(ptr::null(), ptr::null());
            if job.is_null() {
                return None;
            }
            let job = OwnedHandle::from_raw_handle(job);
            (AssignProcessToJobObject(job.as_raw_handle(), child.as_raw_handle()) != 0)
                .then_some(job)
        }
    }

    pub(super) fn terminate(job: &OwnedHandle) -> bool {
        unsafe { TerminateJobObject(job.as_raw_handle(), 1) != 0 }
    }
}

struct VosrProcess {
    child: Child,
    terminated: bool,
    #[cfg(windows)]
    job: Option<std::os::windows::io::OwnedHandle>,
}

impl VosrProcess {
    fn terminate(&mut self, _deadline: Instant) -> bool {
        if self.terminated {
            return false;
        }
        self.terminated = true;
        let running = !matches!(self.child.try_wait(), Ok(Some(_)));
        #[cfg(windows)]
        {
            if let Some(job) = &self.job {
                if process_job::terminate(job) {
                    return running;
                }
            }
            if running {
                kill_windows_tree(self.child.id(), _deadline);
            }
        }
        #[cfg(unix)]
        {
            extern "C" {
                fn kill(pid: i32, sig: i32) -> i32;
            }
            unsafe { kill(-(self.child.id() as i32), 9) };
        }
        if running {
            let _ = self.child.kill();
        }
        running
    }
}

impl Drop for VosrProcess {
    fn drop(&mut self) {
        self.terminate(Instant::now() + Duration::from_secs(2));
        let _ = self.child.try_wait();
    }
}

#[cfg(windows)]
fn kill_windows_tree(pid: u32, deadline: Instant) {
    if let Ok(mut killer) = Command::new("taskkill")
        .args(["/PID", &pid.to_string(), "/T", "/F"])
        .creation_flags(CREATE_NO_WINDOW)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
    {
        while matches!(killer.try_wait(), Ok(None)) {
            if Instant::now() >= deadline {
                break;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
    }
}

#[derive(Default)]
struct StderrCapture {
    bytes: Mutex<Vec<u8>>,
    finished: AtomicBool,
}

type StderrTail = Arc<StderrCapture>;

fn drain_stderr(mut pipe: impl Read + Send + 'static) -> StderrTail {
    const TAIL_BYTES: usize = 8192;
    let tail = Arc::new(StderrCapture::default());
    let shared = Arc::clone(&tail);
    std::thread::spawn(move || {
        let mut chunk = [0; 4096];
        while let Ok(n) = pipe.read(&mut chunk) {
            if n == 0 {
                break;
            }
            let mut tail = shared.bytes.lock().unwrap();
            let discard = (tail.len() + n).saturating_sub(TAIL_BYTES);
            tail.drain(..discard);
            tail.extend_from_slice(&chunk[..n]);
        }
        shared.finished.store(true, Ordering::Release);
    });
    tail
}

fn stderr_detail(tail: &StderrTail) -> String {
    let tail = tail.bytes.lock().unwrap();
    let text = String::from_utf8_lossy(&tail);
    text.trim().lines().rev().find(|line| !line.trim().is_empty())
        .unwrap_or_default().chars().take(240).collect()
}

fn drain_stdout(pipe: ChildStdout) -> mpsc::Receiver<String> {
    let (send, recv) = mpsc::sync_channel(32);
    std::thread::spawn(move || {
        let mut reader = BufReader::new(pipe);
        let mut buf = Vec::new();
        while let Ok(n) = reader.read_until(b'\n', &mut buf) {
            if n == 0 || send.send(String::from_utf8_lossy(&buf).into_owned()).is_err() {
                break;
            }
            buf.clear();
        }
    });
    recv
}

fn write_worker_requests(mut pipe: ChildStdin) -> mpsc::Sender<String> {
    let (send, recv) = mpsc::channel::<String>();
    std::thread::spawn(move || {
        for request in recv {
            if writeln!(pipe, "{request}").and_then(|_| pipe.flush()).is_err() {
                break;
            }
        }
    });
    send
}

fn spawn_vosr_process(
    cmd: &mut Command,
    persistent: bool,
) -> Result<(Arc<Mutex<VosrProcess>>, mpsc::Receiver<String>, StderrTail, Option<ChildStdin>), String> {
    if VOSR_SHUTDOWN.load(Ordering::Acquire) {
        return Err("应用正在退出".into());
    }
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);
    #[cfg(unix)]
    std::os::unix::process::CommandExt::process_group(cmd, 0);
    let mut child = cmd.spawn().map_err(|e| format!("启动 VOSR 2.0 子进程失败: {e}"))?;
    #[cfg(windows)]
    let job = process_job::attach(&child);
    let stdin = child.stdin.take();
    let stdout = drain_stdout(child.stdout.take().unwrap());
    let stderr = drain_stderr(child.stderr.take().unwrap());
    let process = Arc::new(Mutex::new(VosrProcess {
        child,
        terminated: false,
        #[cfg(windows)]
        job,
    }));
    {
        let mut processes = VOSR_PROCESSES.lock().unwrap();
        if VOSR_SHUTDOWN.load(Ordering::Acquire) {
            return Err("应用正在退出".into());
        }
        processes.retain(|(_, p)| p.strong_count() != 0);
        processes.push((persistent, Arc::downgrade(&process)));
    }
    Ok((process, stdout, stderr, stdin))
}

fn active_vosr_processes(persistent_only: bool) -> Vec<Arc<Mutex<VosrProcess>>> {
    VOSR_PROCESSES.lock().unwrap().iter()
        .filter(|(persistent, _)| !persistent_only || *persistent)
        .filter_map(|(_, p)| p.upgrade())
        .collect()
}

fn terminate_vosr_processes(persistent_only: bool) -> bool {
    let mut killed = false;
    let deadline = Instant::now() + Duration::from_secs(2);
    for process in active_vosr_processes(persistent_only) {
        killed |= process.lock().unwrap().terminate(deadline);
    }
    killed
}

pub fn unload_vosr2_worker() -> bool {
    terminate_vosr_processes(true)
}

pub fn shutdown_vosr2() {
    VOSR_SHUTDOWN.store(true, Ordering::Release);
    terminate_vosr_processes(false);
}

fn wait_vosr_process(
    cmd: &mut Command,
    timeout: Duration,
    cancelled: impl Fn() -> bool,
    mut on_line: impl FnMut(&str),
) -> Result<(ExitStatus, StderrTail), String> {
    let (process, stdout, stderr, _) = spawn_vosr_process(cmd, false)?;
    let deadline = Instant::now() + timeout;
    let mut exited = None;
    let mut stdout_closed = false;
    loop {
        if cancelled() {
            return Err("已取消下载".into());
        }
        if Instant::now() >= deadline {
            return Err(format!("VOSR 2.0 子进程超时（{} 秒）: {}", timeout.as_secs(), stderr_detail(&stderr)));
        }
        if exited.is_none() {
            let status = process.lock().unwrap().child.try_wait()
                .map_err(|e| format!("等待 VOSR 2.0 子进程失败: {e}"))?;
            exited = status.map(|status| (status, Instant::now()));
        }
        if let Some((status, since)) = exited {
            if (stdout_closed && stderr.finished.load(Ordering::Acquire))
                || since.elapsed() >= Duration::from_secs(2)
            {
                return Ok((status, stderr));
            }
        }
        if stdout_closed {
            std::thread::sleep(Duration::from_millis(50));
        } else {
            match stdout.recv_timeout(Duration::from_millis(50)) {
                Ok(line) => on_line(line.trim()),
                Err(mpsc::RecvTimeoutError::Disconnected) => stdout_closed = true,
                Err(mpsc::RecvTimeoutError::Timeout) => {}
            }
        }
    }
}

fn read_worker_line(
    stdout: &mpsc::Receiver<String>,
    stderr: &StderrTail,
    deadline: Instant,
) -> Result<String, String> {
    if let Some(remaining) = deadline.checked_duration_since(Instant::now()) {
        match stdout.recv_timeout(remaining) {
            Ok(line) => return Ok(line),
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                return Err(format!("VOSR 2.0 常驻进程意外退出: {}", stderr_detail(stderr)));
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
        }
    }
    Err(format!("等待 VOSR 2.0 常驻进程响应超时: {}", stderr_detail(stderr)))
}

fn run_vosr2_inference(
    python_path: &str,
    models_root: &str,
    in_path: &Path,
    out_path: &Path,
    scale: u32,
    low_vram: &str,
    keep_loaded: bool,
    report_progress: bool,
) -> Result<(), String> {
    if report_progress {
        set_vosr2_run_progress(Vosr2RunProgress {
            active: true,
            stage: "load".into(),
            stage_label: "准备中".into(),
            done: 0,
            total: 1,
            percent: 2.0,
            detail: "启动 VOSR 2.0 推理引擎…".into(),
        });
    }
    let worker_py = ensure_vosr2_scripts()?;
    if !keep_loaded {
        let mut cmd = Command::new(python_path);
        cmd.arg(&worker_py)
            .arg("-i").arg(in_path)
            .arg("-o").arg(out_path)
            .arg("-m").arg(models_root)
            .arg("-u").arg(scale.to_string())
            .arg("--low-vram").arg(low_vram);
        let mut last_error = String::new();
        let (status, stderr) = wait_vosr_process(&mut cmd, INFERENCE_TIMEOUT, || false, |line| {
            if report_progress {
                handle_vosr2_progress_line(line);
            }
            if line.contains("\"error\"") {
                last_error = line.chars().take(240).collect();
            }
        })?;
        if !status.success() || !out_path.is_file() {
            let detail = if last_error.is_empty() { stderr_detail(&stderr) } else { last_error };
            return Err(format!("VOSR 2.0 推理失败 (exit {:?}): {detail}", status.code()));
        }
        return Ok(());
    }

    let lock = VOSR2_WORKER.get_or_init(|| Mutex::new(None));
    let mut guard = lock.lock().map_err(|_| "VOSR 2.0 工作进程锁异常")?;
    let need_spawn = guard.as_ref().map_or(true, |w| {
        let mut process = w.process.lock().unwrap();
        w.python_path != python_path || process.terminated
            || !matches!(process.child.try_wait(), Ok(None))
    });
    if need_spawn {
        *guard = None;
        let mut cmd = Command::new(python_path);
        cmd.arg(&worker_py).arg("--serve").stdin(Stdio::piped());
        let (process, stdout, stderr, stdin) = spawn_vosr_process(&mut cmd, true)?;
        let hello = read_worker_line(&stdout, &stderr, Instant::now() + Duration::from_secs(60))?;
        if !hello.contains("\"ready\"") {
            return Err(format!("VOSR 2.0 常驻进程启动异常: {}", hello.trim()));
        }
        *guard = Some(PersistentVosr2Worker {
            python_path: python_path.to_string(),
            process,
            stdin: write_worker_requests(stdin.unwrap()),
            stdout,
            stderr,
        });
    }

    let worker = guard.as_mut().unwrap();
    let req = serde_json::json!({
        "cmd": "upscale",
        "in_path": in_path.to_string_lossy(),
        "out_path": out_path.to_string_lossy(),
        "models_root": models_root,
        "upscale": scale,
        "low_vram": low_vram,
    });
    let response = (|| {
        worker.stdin.send(req.to_string())
            .map_err(|_| "写入 VOSR 2.0 请求失败".to_string())?;
        let deadline = Instant::now() + INFERENCE_TIMEOUT;
        loop {
            let line = read_worker_line(&worker.stdout, &worker.stderr, deadline)?;
            let trimmed = line.trim();
            if report_progress && handle_vosr2_progress_line(trimmed) {
                continue;
            }
            if trimmed.starts_with('{') && trimmed.contains("\"ok\"") {
                return serde_json::from_str::<serde_json::Value>(trimmed)
                    .map_err(|e| format!("解析 VOSR 2.0 响应失败: {e}"));
            }
        }
    })();
    let response = match response {
        Ok(response) => response,
        Err(err) => {
            *guard = None;
            return Err(err);
        }
    };
    if response.get("ok").and_then(|v| v.as_bool()) == Some(true) && out_path.is_file() {
        return Ok(());
    }
    let err = response.get("error").and_then(|v| v.as_str()).unwrap_or("未知推理错误");
    Err(format!("VOSR 2.0 推理失败: {err}"))
}

/// Prepare a clean 24-bit RGB PNG from RGBA bytes.
/// For monochrome transparent logo PNGs (shape lives in alpha), converts alpha into crisp
/// white-on-black grayscale so BOTH Real-ESRGAN and VOSR 2.0 reconstruct true silhouette edges!
fn prepare_rgb_input(rgba: &image::RgbaImage, alpha_only: bool) -> (image::RgbImage, bool) {
    let (orig_w, orig_h) = (rgba.width(), rgba.height());
    let raw = rgba.as_raw();
    let n = (orig_w as usize) * (orig_h as usize);
    let mut trans_cnt = 0usize;
    let mut sum_l = 0.0f64;
    let mut sum_l2 = 0.0f64;
    let mut ocnt = 0usize;
    for i in 0..n {
        let base = i * 4;
        let a = raw[base + 3];
        if a < 230 {
            trans_cnt += 1;
        }
        if a > 128 {
            let l = (0.299 * raw[base] as f64
                + 0.587 * raw[base + 1] as f64
                + 0.114 * raw[base + 2] as f64)
                / 255.0;
            sum_l += l;
            sum_l2 += l * l;
            ocnt += 1;
        }
    }
    let trans_ratio = (trans_cnt as f64) / (n.max(1) as f64);
    let std_luma = if ocnt > 0 {
        let m = sum_l / (ocnt as f64);
        (sum_l2 / (ocnt as f64) - m * m).max(0.0).sqrt()
    } else {
        1.0
    };
    let use_alpha_luma = alpha_only || trans_ratio > 0.02 && ocnt > 0 && std_luma < 0.18;

    let mut rgb_buf = image::RgbImage::new(orig_w, orig_h);
    if use_alpha_luma {
        for (i, px) in rgb_buf.pixels_mut().enumerate() {
            let a = raw[i * 4 + 3];
            px.0 = [a, a, a];
        }
    } else {
        for (i, px) in rgb_buf.pixels_mut().enumerate() {
            let base = i * 4;
            let a = raw[base + 3] as f32 / 255.0;
            let r = (raw[base] as f32 * a + 255.0 * (1.0 - a)).round() as u8;
            let g = (raw[base + 1] as f32 * a + 255.0 * (1.0 - a)).round() as u8;
            let b = (raw[base + 2] as f32 * a + 255.0 * (1.0 - a)).round() as u8;
            px.0 = [r, g, b];
        }
    }
    (rgb_buf, use_alpha_luma)
}

/// Optionally upscale a low-resolution raster image using either Real-ESRGAN Anime 4x
/// or VOSR 2.0 (CUDA). Results are cached in memory so slider tweaks cost 0 ms.
pub fn run_ai_upscale_cached(
    img_bytes: &[u8],
    cfg: &AiUpscaleConfig,
) -> Result<Option<AiUpscaledOutput>, String> {
    run_ai_upscale_cached_with_options(img_bytes, cfg, "auto", true)
}

pub(crate) fn run_ai_upscale_cached_with_options(
    img_bytes: &[u8],
    cfg: &AiUpscaleConfig,
    alpha_mode: &str,
    report_progress: bool,
) -> Result<Option<AiUpscaledOutput>, String> {
    if !cfg.enabled {
        return Ok(None);
    }
    let alpha_only = alpha_mode == "alpha";

    let dyn_img = super::preprocess::decode_bounded_image(img_bytes)?;
    let rgba = dyn_img.into_rgba8();
    let (orig_w, orig_h) = (rgba.width(), rgba.height());
    if orig_w == 0 || orig_h == 0 {
        return Ok(None);
    }
    let max_dim = orig_w.max(orig_h);
    if cfg.max_input_dim > 0 && max_dim > cfg.max_input_dim {
        return Ok(None);
    }

    let engine = if cfg.engine.eq_ignore_ascii_case(ENGINE_VOSR2) {
        ENGINE_VOSR2
    } else {
        ENGINE_REALESRGAN
    };
    let scale = if cfg.scale == 2 { 2 } else { 4 };
    let storage = resolve_storage_dir(if cfg.storage_dir.trim().is_empty() {
        None
    } else {
        Some(cfg.storage_dir.as_str())
    });
    let key = fnv1a_64(img_bytes);

    if engine == ENGINE_VOSR2 {
        if !cfg.vosr2_keep_loaded {
            // Let an in-flight request finish before releasing its worker.
            let lock = VOSR2_WORKER.get_or_init(|| Mutex::new(None));
            *lock.lock().map_err(|_| "VOSR 2.0 工作进程锁异常")? = None;
        }
        let st = detect_vosr2(
            &storage,
            if cfg.vosr2_root_dir.trim().is_empty() {
                None
            } else {
                Some(cfg.vosr2_root_dir.as_str())
            },
            if cfg.vosr2_python_path.trim().is_empty() {
                None
            } else {
                Some(cfg.vosr2_python_path.as_str())
            },
        );
        if !st.weights_ready {
            return Err("VOSR 2.0 模型权重未就绪，请在「AI 超分配置」中一键下载或指定本地目录".into());
        }
        if !st.python_ready {
            return Err("未找到支持 PyTorch 的 Python 运行环境，请在「AI 超分配置」中一键部署或指定 AlphaKeep 目录".into());
        }

        let cache_lock = UPSCALE_CACHE.get_or_init(|| Mutex::new(None));
        if let Ok(guard) = cache_lock.lock() {
            if let Some(entry) = guard.as_ref() {
                if entry.key == key
                    && entry.engine == ENGINE_VOSR2
                    && entry.backend_id == st.models_dir
                    && entry.runtime_path == st.python_path
                    && entry.low_vram == cfg.vosr2_low_vram
                    && entry.alpha_only == alpha_only
                    && entry.scale == scale
                {
                    let mut hit = entry.output.clone();
                    hit.from_cache = true;
                    hit.elapsed_ms = 0.0;
                    return Ok(Some(hit));
                }
            }
        }

        let t0 = Instant::now();
        let (rgb_buf, use_alpha_luma) = prepare_rgb_input(&rgba, alpha_only);
        let tmp_dir = std::env::temp_dir();
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let in_path = tmp_dir.join(format!("vectra_vosr2_{pid}_{seq}_in.png"));
        let out_path = tmp_dir.join(format!("vectra_vosr2_{pid}_{seq}_out.png"));

        let mut enc_buf = Cursor::new(Vec::new());
        image::DynamicImage::ImageRgb8(rgb_buf)
            .write_to(&mut enc_buf, ImageFormat::Png)
            .map_err(|e| format!("编码临时 PNG 失败: {e}"))?;
        fs::write(&in_path, enc_buf.into_inner())
            .map_err(|e| format!("写出临时文件失败: {e}"))?;

        let run_res = run_vosr2_inference(
            &st.python_path,
            &st.models_dir,
            &in_path,
            &out_path,
            scale,
            &cfg.vosr2_low_vram,
            cfg.vosr2_keep_loaded,
            report_progress,
        );
        let _ = fs::remove_file(&in_path);
        if let Err(err) = run_res {
            if report_progress {
                clear_vosr2_run_progress();
            }
            let _ = fs::remove_file(&out_path);
            return Err(err);
        }

        let png_bytes = fs::read(&out_path);
        let _ = fs::remove_file(&out_path);
        let png_bytes = png_bytes.map_err(|e| {
            if report_progress {
                clear_vosr2_run_progress();
            }
            format!("读取 VOSR 2.0 输出失败: {e}")
        })?;
        let out_dim = image::load_from_memory(&png_bytes)
            .map(|im| (im.width(), im.height()))
            .unwrap_or((orig_w * scale, orig_h * scale));
        let elapsed_ms = (t0.elapsed().as_secs_f64() * 10000.0).round() / 10.0;

        let result = AiUpscaledOutput {
            png_bytes,
            orig_w,
            orig_h,
            out_w: out_dim.0,
            out_h: out_dim.1,
            scale_used: scale,
            engine_used: ENGINE_VOSR2.into(),
            model_used: "VOSR 2.0".into(),
            force_luma: use_alpha_luma,
            elapsed_ms,
            from_cache: false,
        };
        if let Ok(mut guard) = cache_lock.lock() {
            *guard = Some(CachedEntry {
                key,
                engine: ENGINE_VOSR2.into(),
                backend_id: st.models_dir,
                runtime_path: st.python_path,
                low_vram: cfg.vosr2_low_vram.clone(),
                alpha_only,
                model_name: "VOSR 2.0".into(),
                scale,
                output: result.clone(),
            });
        }
        return Ok(Some(result));
    }

    // Engine 1: Real-ESRGAN Anime 4x (NCNN Vulkan)
    let pref_exe = if !cfg.realesrgan_exe_path.trim().is_empty() {
        Some(cfg.realesrgan_exe_path.as_str())
    } else if !cfg.exe_path.trim().is_empty() {
        Some(cfg.exe_path.as_str())
    } else {
        None
    };
    let status = detect_realesrgan(&storage, pref_exe);
    if !status.ready {
        return Err(
            "Real-ESRGAN Anime 4× 尚未就绪，请在「AI 超分配置」中点击一键下载或指定本地程序"
                .into(),
        );
    }

    let model_name = status.model_name.clone();
    let cache_lock = UPSCALE_CACHE.get_or_init(|| Mutex::new(None));
    if let Ok(guard) = cache_lock.lock() {
        if let Some(entry) = guard.as_ref() {
            if entry.key == key
                && entry.engine == ENGINE_REALESRGAN
                && entry.backend_id == status.exe_path
                && entry.runtime_path == status.models_dir
                && entry.alpha_only == alpha_only
                && entry.model_name == model_name
                && entry.scale == scale
            {
                let mut hit = entry.output.clone();
                hit.from_cache = true;
                hit.elapsed_ms = 0.0;
                return Ok(Some(hit));
            }
        }
    }

    let t0 = Instant::now();
    let (rgb_buf, use_alpha_luma) = prepare_rgb_input(&rgba, alpha_only);

    let tmp_dir = std::env::temp_dir();
    let exe_dir = Path::new(&status.exe_path)
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| tmp_dir.clone());
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let in_path = tmp_dir.join(format!("vectra_sr_{pid}_{seq}_in.png"));
    let out_name = format!("_vectra_sr_{pid}_{seq}_out.png");
    let work_dir = {
        let probe = exe_dir.join(format!("_vectra_probe_{pid}_{seq}.tmp"));
        if fs::write(&probe, b"").is_ok() {
            let _ = fs::remove_file(&probe);
            exe_dir.clone()
        } else {
            tmp_dir.clone()
        }
    };
    let out_path = work_dir.join(&out_name);

    let mut enc_buf = Cursor::new(Vec::new());
    image::DynamicImage::ImageRgb8(rgb_buf)
        .write_to(&mut enc_buf, ImageFormat::Png)
        .map_err(|e| format!("编码临时 PNG 失败: {e}"))?;
    fs::write(&in_path, enc_buf.into_inner()).map_err(|e| format!("写出临时文件失败: {e}"))?;

    let mut cmd = Command::new(&status.exe_path);
    // realesrgan-x4plus-anime is natively a 4x model; always pass -s 4 to NCNN and
    // cleanly Lanczos3-downsample to 2x if the user chose 2x.
    cmd.current_dir(&work_dir)
        .arg("-i")
        .arg(&in_path)
        .arg("-o")
        .arg(&out_name)
        .arg("-s")
        .arg("4")
        .arg("-n")
        .arg(&model_name)
        .arg("-m")
        .arg(&status.models_dir);
    #[cfg(target_os = "windows")]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let run_res = cmd.output();
    let _ = fs::remove_file(&in_path);

    let out = match run_res {
        Ok(o) => o,
        Err(e) => {
            let _ = fs::remove_file(&out_path);
            return Err(format!("启动超分程序失败: {e}"));
        }
    };

    if !out.status.success() || !out_path.is_file() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        let _ = fs::remove_file(&out_path);
        return Err(format!(
            "Real-ESRGAN 执行失败 (exit {:?}): {}",
            out.status.code(),
            stderr.trim().chars().take(180).collect::<String>()
        ));
    }

    let raw_png_bytes = fs::read(&out_path).map_err(|e| format!("读取超分输出失败: {e}"))?;
    let _ = fs::remove_file(&out_path);

    let (png_bytes, out_dim) = if scale == 2 {
        if let Ok(im) = image::load_from_memory(&raw_png_bytes) {
            let tw = (orig_w * 2).max(1);
            let th = (orig_h * 2).max(1);
            let resized = im.resize_exact(tw, th, image::imageops::FilterType::Lanczos3);
            let mut buf = Cursor::new(Vec::new());
            if resized.write_to(&mut buf, ImageFormat::Png).is_ok() {
                (buf.into_inner(), (tw, th))
            } else {
                let d = (im.width(), im.height());
                (raw_png_bytes, d)
            }
        } else {
            (raw_png_bytes, (orig_w * 4, orig_h * 4))
        }
    } else {
        let d = image::load_from_memory(&raw_png_bytes)
            .map(|im| (im.width(), im.height()))
            .unwrap_or((orig_w * 4, orig_h * 4));
        (raw_png_bytes, d)
    };
    let elapsed_ms = (t0.elapsed().as_secs_f64() * 10000.0).round() / 10.0;

    let result = AiUpscaledOutput {
        png_bytes,
        orig_w,
        orig_h,
        out_w: out_dim.0,
        out_h: out_dim.1,
        scale_used: scale,
        engine_used: ENGINE_REALESRGAN.into(),
        model_used: "Real-ESRGAN Anime 4×".into(),
        force_luma: use_alpha_luma,
        elapsed_ms,
        from_cache: false,
    };

    if let Ok(mut guard) = cache_lock.lock() {
        *guard = Some(CachedEntry {
            key,
            engine: ENGINE_REALESRGAN.into(),
            backend_id: status.exe_path,
            runtime_path: status.models_dir,
            low_vram: String::new(),
            alpha_only,
            model_name,
            scale,
            output: result.clone(),
        });
    }

    Ok(Some(result))
}

// ===========================================================================
// Built-in One-Click Model & Runtime Downloader (Resume + Progress + Cancel)
// ===========================================================================

fn update_dl_progress(f: impl FnOnce(&mut DownloadProgress)) {
    let lock = DOWNLOAD_PROGRESS.get_or_init(|| Mutex::new(DownloadProgress::default()));
    if let Ok(mut g) = lock.lock() {
        f(&mut g);
    }
}

pub fn get_download_progress() -> DownloadProgress {
    let lock = DOWNLOAD_PROGRESS.get_or_init(|| Mutex::new(DownloadProgress::default()));
    lock.lock().map(|g| g.clone()).unwrap_or_default()
}

pub fn cancel_active_download() -> bool {
    DOWNLOAD_CANCEL.store(true, Ordering::SeqCst);
    let pid = ACTIVE_DL_PID.swap(0, Ordering::SeqCst);
    if pid > 0 {
        #[cfg(windows)]
        kill_windows_tree(pid, Instant::now() + Duration::from_secs(2));
        return true;
    }
    false
}

fn detect_windows_proxy() -> Option<String> {
    if std::env::var("HTTPS_PROXY").is_ok()
        || std::env::var("https_proxy").is_ok()
        || std::env::var("ALL_PROXY").is_ok()
    {
        return None;
    }
    #[cfg(target_os = "windows")]
    {
        let mut cmd = Command::new("reg");
        cmd.args([
            "query",
            r"HKCU\Software\Microsoft\Windows\CurrentVersion\Internet Settings",
            "/v",
            "ProxyEnable",
        ])
        .creation_flags(CREATE_NO_WINDOW);
        let en = cmd.output().ok()?;
        let en_s = String::from_utf8_lossy(&en.stdout);
        if !en_s.contains("0x1") {
            return None;
        }
        let mut cmd2 = Command::new("reg");
        cmd2.args([
            "query",
            r"HKCU\Software\Microsoft\Windows\CurrentVersion\Internet Settings",
            "/v",
            "ProxyServer",
        ])
        .creation_flags(CREATE_NO_WINDOW);
        let srv = cmd2.output().ok()?;
        let srv_s = String::from_utf8_lossy(&srv.stdout);
        for line in srv_s.lines() {
            if line.contains("ProxyServer") {
                if let Some(val) = line.split_whitespace().last() {
                    let v = val.trim();
                    if !v.is_empty() && !v.contains('=') {
                        return Some(if v.starts_with("http") {
                            v.to_string()
                        } else {
                            format!("http://{v}")
                        });
                    }
                }
            }
        }
    }
    None
}

fn curl_download_with_progress(
    url: &str,
    part_path: &Path,
    base_done: u64,
    total_bytes: u64,
    file_expected: u64,
    label: &str,
) -> Result<(), String> {
    if DOWNLOAD_CANCEL.load(Ordering::SeqCst) {
        return Err("已取消下载".into());
    }
    if let Some(parent) = part_path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("创建目录失败: {e}"))?;
    }

    let mut cmd = Command::new("curl.exe");
    cmd.args([
        "-L",
        "-C",
        "-",
        "--fail",
        "--retry",
        "2",
        "--retry-delay",
        "2",
        "--connect-timeout",
        "20",
        "--silent",
        "--show-error",
        "-A",
        "Vectra/2.5",
        "-o",
    ])
    .arg(part_path)
    .arg(url)
    .stdout(Stdio::null())
    .stderr(Stdio::piped());

    if let Some(proxy) = detect_windows_proxy() {
        cmd.arg("-x").arg(proxy);
    }
    #[cfg(target_os = "windows")]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("无法启动 Windows curl.exe: {e}"))?;
    let stderr = drain_stderr(child.stderr.take().unwrap());
    ACTIVE_DL_PID.store(child.id(), Ordering::SeqCst);

    let mut last_size = fs::metadata(part_path).map(|m| m.len()).unwrap_or(0);
    let mut last_tick = Instant::now();

    loop {
        if DOWNLOAD_CANCEL.load(Ordering::SeqCst) {
            let _ = child.kill();
            let _ = child.wait();
            ACTIVE_DL_PID.store(0, Ordering::SeqCst);
            return Err("已取消下载".into());
        }
        match child.try_wait() {
            Ok(Some(status)) => {
                ACTIVE_DL_PID.store(0, Ordering::SeqCst);
                let cur_size = fs::metadata(part_path).map(|m| m.len()).unwrap_or(0);
                let overall_done = base_done + cur_size.min(file_expected.max(cur_size));
                let pct = if total_bytes > 0 {
                    (overall_done as f64 / total_bytes as f64 * 100.0).min(99.5)
                } else {
                    0.0
                };
                update_dl_progress(|p| {
                    p.current_file = label.to_string();
                    p.downloaded_bytes = overall_done;
                    p.total_bytes = total_bytes;
                    p.percent = (pct * 10.0).round() / 10.0;
                });
                if status.success() {
                    return Ok(());
                }
                return Err(format!("下载失败 ({label}): {}", stderr_detail(&stderr)));
            }
            Ok(None) => {
                std::thread::sleep(Duration::from_millis(250));
                let cur_size = fs::metadata(part_path).map(|m| m.len()).unwrap_or(0);
                let dt = last_tick.elapsed().as_secs_f64().max(0.05);
                let speed = if cur_size >= last_size {
                    (cur_size - last_size) as f64 / (1024.0 * 1024.0) / dt
                } else {
                    0.0
                };
                last_size = cur_size;
                last_tick = Instant::now();
                let overall_done = base_done + cur_size;
                let denom = total_bytes.max(overall_done.max(1));
                let pct = (overall_done as f64 / denom as f64 * 100.0).min(99.0);
                update_dl_progress(|p| {
                    p.current_file = label.to_string();
                    p.downloaded_bytes = overall_done;
                    p.total_bytes = total_bytes;
                    p.percent = (pct * 10.0).round() / 10.0;
                    p.speed_mbps = (speed * 10.0).round() / 10.0;
                });
            }
            Err(e) => {
                ACTIVE_DL_PID.store(0, Ordering::SeqCst);
                return Err(format!("监控下载进程失败: {e}"));
            }
        }
    }
}

fn extract_realesrgan_anime_zip(zip_path: &Path, dest_dir: &Path) -> Result<(), String> {
    fs::create_dir_all(dest_dir.join("models")).map_err(|e| format!("创建解压目录失败: {e}"))?;
    let script = r#"
Add-Type -AssemblyName System.IO.Compression.FileSystem
$zip = [System.IO.Compression.ZipFile]::OpenRead($env:VECTRA_ZIP)
try {
  $dest = $env:VECTRA_DEST
  foreach ($e in $zip.Entries) {
    $norm = $e.FullName -replace '\\','/'
    $name = $e.Name
    if ([string]::IsNullOrEmpty($name)) { continue }
    $target = $null
    if ($name -ieq 'realesrgan-ncnn-vulkan.exe' -or $name -ieq 'vcomp140.dll' -or $name -ieq 'vcomp140d.dll') {
      $target = Join-Path $dest $name
    } elseif ($name -ieq 'realesrgan-x4plus-anime.param' -or $name -ieq 'realesrgan-x4plus-anime.bin') {
      $target = Join-Path (Join-Path $dest 'models') $name
    }
    if ($target) {
      [System.IO.Compression.ZipFileExtensions]::ExtractToFile($e, $target, $true)
    }
  }
} finally {
  $zip.Dispose()
}
"#;
    let mut cmd = Command::new("powershell");
    cmd.args(["-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", script])
        .env("VECTRA_ZIP", zip_path)
        .env("VECTRA_DEST", dest_dir);
    #[cfg(target_os = "windows")]
    cmd.creation_flags(CREATE_NO_WINDOW);
    let out = cmd
        .output()
        .map_err(|e| format!("调用 PowerShell 解压失败: {e}"))?;
    if !out.status.success() {
        let se = String::from_utf8_lossy(&out.stderr);
        return Err(format!(
            "解压 Real-ESRGAN 失败: {}",
            se.trim().chars().take(180).collect::<String>()
        ));
    }
    Ok(())
}

fn extract_full_zip(zip_path: &Path, dest_dir: &Path) -> Result<(), String> {
    fs::create_dir_all(dest_dir).map_err(|e| format!("创建目录失败: {e}"))?;
    let script = r#"
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.IO.Compression.FileSystem
$root = [IO.Path]::GetFullPath($env:VECTRA_DEST)
$prefix = $root.TrimEnd([char[]]@('/', '\')) + [IO.Path]::DirectorySeparatorChar
$zip = [IO.Compression.ZipFile]::OpenRead($env:VECTRA_ZIP)
try {
  $targets = @{}
  foreach ($e in $zip.Entries) {
    $name = $e.FullName.Replace('\', '/')
    $parts = $name.TrimEnd('/').Split('/')
    foreach ($part in $parts) {
      if (!$part -or $part -match '[. ]$' -or
          $part.IndexOfAny([IO.Path]::GetInvalidFileNameChars()) -ge 0 -or
          $part -match '^(CON|PRN|AUX|NUL|COM[1-9\u00B9\u00B2\u00B3]|LPT[1-9\u00B9\u00B2\u00B3])(?:[.]|$)') {
        throw "Invalid ZIP entry: $($e.FullName)"
      }
    }
    $target = [IO.Path]::GetFullPath([IO.Path]::Combine($root, ($parts -join '/')))
    if (!$target.StartsWith($prefix, [StringComparison]::OrdinalIgnoreCase)) {
      throw "ZIP entry escapes extraction root: $($e.FullName)"
    }
    $check = $target
    while ($true) {
      $item = Get-Item -LiteralPath $check -Force -ErrorAction SilentlyContinue
      if ($item -and ($item.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
        throw "ZIP entry targets a reparse point: $($e.FullName)"
      }
      if ($check.TrimEnd([char[]]@('/', '\')) -eq $root.TrimEnd([char[]]@('/', '\'))) { break }
      $check = [IO.Path]::GetDirectoryName($check)
    }
    $targets[$e] = $target
  }

  foreach ($e in $zip.Entries) {
    if (!$e.Name -or $e.FullName.EndsWith('/') -or $e.FullName.EndsWith('\')) { continue }
    $target = $targets[$e]
    [IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($target)) | Out-Null
    [IO.Compression.ZipFileExtensions]::ExtractToFile($e, $target, $true)
  }
} finally {
  $zip.Dispose()
}
"#;
    let mut cmd = Command::new("powershell");
    cmd.args(["-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", script])
        .env("VECTRA_ZIP", zip_path)
        .env("VECTRA_DEST", dest_dir);
    #[cfg(target_os = "windows")]
    cmd.creation_flags(CREATE_NO_WINDOW);
    let out = cmd.output().map_err(|e| format!("解压失败: {e}"))?;
    if !out.status.success() {
        let se = String::from_utf8_lossy(&out.stderr);
        return Err(format!(
            "解压失败: {}",
            se.trim().chars().take(180).collect::<String>()
        ));
    }
    Ok(())
}

/// Starts a background download for:
/// - "realesrgan_anime": downloads official realesrgan-ncnn-vulkan zip and keeps ONLY exe + anime-4x model
/// - "vosr2_weights": downloads all 5 official VOSR 2.0 weight files (6.49 GB, ModelScope or HuggingFace)
/// - "vosr2_runtime": installs portable Python 3.11 + auto-matched CUDA PyTorch + numpy/Pillow/safetensors
pub fn start_model_download(
    target: String,
    storage_dir: String,
    mirror: String,
) -> Result<(), String> {
    {
        let lock = DOWNLOAD_PROGRESS.get_or_init(|| Mutex::new(DownloadProgress::default()));
        let mut g = lock.lock().map_err(|_| "下载状态锁异常".to_string())?;
        if g.active {
            return Err("当前已有下载任务在进行中，请等待完成或先取消".into());
        }
        DOWNLOAD_CANCEL.store(false, Ordering::SeqCst);
        *g = DownloadProgress {
            active: true,
            target: target.clone(),
            stage: "准备下载...".into(),
            current_file: String::new(),
            percent: 0.0,
            downloaded_bytes: 0,
            total_bytes: 0,
            speed_mbps: 0.0,
            done: false,
            cancelled: false,
            error: None,
        };
    }

    let storage = resolve_storage_dir(if storage_dir.trim().is_empty() {
        None
    } else {
        Some(storage_dir.as_str())
    });

    std::thread::spawn(move || {
        let res = match target.as_str() {
            "realesrgan_anime" => do_download_realesrgan(&storage, &mirror),
            "vosr2_weights" => do_download_vosr2_weights(&storage, &mirror),
            "vosr2_runtime" => do_download_vosr2_runtime(&storage, &mirror),
            other => Err(format!("未知下载目标: {other}")),
        };
        match res {
            Ok(()) => {
                clear_python_probe_cache();
                update_dl_progress(|p| {
                    p.active = false;
                    p.done = true;
                    p.percent = 100.0;
                    p.speed_mbps = 0.0;
                    p.stage = "下载并配置完成".into();
                    p.error = None;
                });
            }
            Err(err) => {
                let cancelled = DOWNLOAD_CANCEL.load(Ordering::SeqCst) || err.contains("已取消");
                update_dl_progress(|p| {
                    p.active = false;
                    p.done = false;
                    p.cancelled = cancelled;
                    p.speed_mbps = 0.0;
                    p.stage = if cancelled {
                        "已取消下载".into()
                    } else {
                        "下载失败".into()
                    };
                    p.error = if cancelled { None } else { Some(err) };
                });
            }
        }
    });

    Ok(())
}

fn do_download_realesrgan(storage: &Path, mirror: &str) -> Result<(), String> {
    let dest_dir = storage.join("realesrgan");
    fs::create_dir_all(&dest_dir).map_err(|e| format!("创建目录失败: {e}"))?;
    let zip_part = dest_dir.join("_realesrgan_download.zip.part");
    let expected_zip: u64 = 47_500_000;

    update_dl_progress(|p| {
        p.stage = "正在下载 Real-ESRGAN Anime 4× (约 45 MB)...".into();
        p.total_bytes = expected_zip;
    });

    let urls: Vec<&str> = if mirror == "global" {
        vec![REALESRGAN_ZIP_GITHUB, REALESRGAN_ZIP_MIRROR]
    } else {
        vec![REALESRGAN_ZIP_MIRROR, REALESRGAN_ZIP_GITHUB]
    };

    let mut last_err = String::new();
    let mut ok = false;
    for url in urls {
        match curl_download_with_progress(
            url,
            &zip_part,
            0,
            expected_zip,
            expected_zip,
            "realesrgan-ncnn-vulkan-20220424-windows.zip",
        ) {
            Ok(()) => {
                ok = true;
                break;
            }
            Err(e) => {
                last_err = e;
                if DOWNLOAD_CANCEL.load(Ordering::SeqCst) {
                    return Err("已取消下载".into());
                }
                let _ = fs::remove_file(&zip_part);
            }
        }
    }
    if !ok {
        return Err(last_err);
    }

    update_dl_progress(|p| {
        p.stage = "正在提取 realesrgan-ncnn-vulkan.exe 与 Anime 4× 权重...".into();
        p.percent = 95.0;
    });
    extract_realesrgan_anime_zip(&zip_part, &dest_dir)?;
    let _ = fs::remove_file(&zip_part);

    let st = inspect_realesrgan_exe(&dest_dir.join("realesrgan-ncnn-vulkan.exe"));
    if !st.ready {
        return Err("解压完成但未找到 realesrgan-x4plus-anime 权重文件".into());
    }
    Ok(())
}

fn do_download_vosr2_weights(storage: &Path, mirror: &str) -> Result<(), String> {
    let models_dir = storage.join("vosr2").join("models");
    fs::create_dir_all(&models_dir).map_err(|e| format!("创建 VOSR 2.0 权重目录失败: {e}"))?;

    let total_bytes: u64 = VOSR2_FILES.iter().map(|(_, s)| *s).sum();
    let use_hf = mirror.eq_ignore_ascii_case("hf") || mirror.eq_ignore_ascii_case("global");

    let mut done_bytes = 0u64;
    for &(rel, expected) in VOSR2_FILES {
        if fs::metadata(models_dir.join(rel))
            .map(|m| m.len())
            .unwrap_or(0)
            == expected
        {
            done_bytes += expected;
        }
    }

    update_dl_progress(|p| {
        p.stage = if use_hf {
            "正在从 HuggingFace 下载 VOSR 2.0 权重 (共 6.49 GB)...".into()
        } else {
            "正在从 ModelScope 国内镜像下载 VOSR 2.0 权重 (共 6.49 GB)...".into()
        };
        p.downloaded_bytes = done_bytes;
        p.total_bytes = total_bytes;
        p.percent = (done_bytes as f64 / total_bytes as f64 * 1000.0).round() / 10.0;
    });

    for (idx, &(rel, expected)) in VOSR2_FILES.iter().enumerate() {
        if DOWNLOAD_CANCEL.load(Ordering::SeqCst) {
            return Err("已取消下载".into());
        }
        let dst = models_dir.join(rel);
        if fs::metadata(&dst).map(|m| m.len()).unwrap_or(0) == expected {
            continue;
        }
        let part = PathBuf::from(format!("{}.part", dst.to_string_lossy()));
        let url = if use_hf {
            format!("{VOSR2_HF_BASE}{rel}?download=true")
        } else {
            format!("{VOSR2_MS_BASE}{rel}")
        };
        let label = format!("({}/{}) {}", idx + 1, VOSR2_FILES.len(), rel);
        let source = part.with_extension("part.source");
        let part_size = fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
        if part.exists() && (part_size > expected || fs::read_to_string(&source).as_deref().ok() != Some(&url)) {
            fs::remove_file(&part).map_err(|e| format!("重置权重续传文件失败 ({rel}): {e}"))?;
        }
        if let Some(parent) = part.parent() {
            fs::create_dir_all(parent).map_err(|e| format!("创建权重目录失败: {e}"))?;
        }
        fs::write(&source, &url).map_err(|e| format!("记录权重下载源失败 ({rel}): {e}"))?;
        if fs::metadata(&part).map(|m| m.len()).unwrap_or(0) != expected {
            if let Err(err) = curl_download_with_progress(&url, &part, done_bytes, total_bytes, expected, &label) {
                if !DOWNLOAD_CANCEL.load(Ordering::SeqCst)
                    || fs::metadata(&part).map(|m| m.len()).unwrap_or(0) > expected
                {
                    let _ = fs::remove_file(&part);
                    let _ = fs::remove_file(&source);
                }
                return Err(err);
            }
        }

        let got = fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
        if got != expected {
            let _ = fs::remove_file(&part);
            let _ = fs::remove_file(&source);
            return Err(format!(
                "文件大小校验不匹配 ({rel}): 期望 {expected} B，实际 {got} B，请重新下载"
            ));
        }
        if dst.exists() {
            let _ = fs::remove_file(&dst);
        }
        fs::rename(&part, &dst).map_err(|e| format!("保存权重文件失败 ({rel}): {e}"))?;
        let _ = fs::remove_file(&source);
        done_bytes += expected;
    }

    Ok(())
}

fn do_download_vosr2_runtime(storage: &Path, mirror: &str) -> Result<(), String> {
    let py_dir = storage.join("vosr2").join("python");
    fs::create_dir_all(&py_dir).map_err(|e| format!("创建 Python 目录失败: {e}"))?;

    let py_exe = py_dir.join("python.exe");
    if !py_exe.is_file() {
        let zip_part = py_dir.join("_python_embed.zip.part");
        let expected: u64 = 10_800_000;
        update_dl_progress(|p| {
            p.stage = "步骤 1/3：下载便携 Python 3.11.9 (约 10 MB)...".into();
            p.total_bytes = expected;
        });
        let urls: Vec<&str> = if mirror == "global" || mirror == "hf" {
            vec![PYTHON_EMBED_OFFICIAL, PYTHON_EMBED_MIRROR]
        } else {
            vec![PYTHON_EMBED_MIRROR, PYTHON_EMBED_OFFICIAL]
        };
        let mut ok = false;
        let mut last_err = String::new();
        for url in urls {
            match curl_download_with_progress(
                url,
                &zip_part,
                0,
                expected,
                expected,
                "python-3.11.9-embed-amd64.zip",
            ) {
                Ok(()) => {
                    ok = true;
                    break;
                }
                Err(e) => {
                    last_err = e;
                    let _ = fs::remove_file(&zip_part);
                }
            }
        }
        if !ok {
            return Err(last_err);
        }
        update_dl_progress(|p| {
            p.stage = "步骤 2/3：解压便携 Python...".into();
            p.percent = 15.0;
        });
        extract_full_zip(&zip_part, &py_dir)?;
        let _ = fs::remove_file(&zip_part);
    }

    let setup_py = std::env::temp_dir().join("vectra_vosr2_env_setup.py");
    fs::write(&setup_py, VOSR2_ENV_SETUP_PY)
        .map_err(|e| format!("写出环境部署脚本失败: {e}"))?;

    let mirror_arg = if mirror == "global" || mirror == "hf" {
        "global"
    } else {
        "cn"
    };
    update_dl_progress(|p| {
        p.stage = "步骤 3/3：安装 PyTorch CUDA 与依赖（约 2.8 GB，请耐心等待）...".into();
        p.current_file = "torch + numpy + Pillow + safetensors".into();
        p.percent = 20.0;
        p.downloaded_bytes = 0;
        p.total_bytes = 0;
    });

    let mut cmd = Command::new(&py_exe);
    cmd.arg(&setup_py)
        .arg("--python-dir")
        .arg(&py_dir)
        .arg("--mirror")
        .arg(mirror_arg)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(target_os = "windows")]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let result = wait_vosr_process(
        &mut cmd,
        SETUP_TIMEOUT,
        || DOWNLOAD_CANCEL.load(Ordering::SeqCst),
        |line| {
            if let Some((pct, msg)) = line.strip_prefix("VECTRA_ENV_PROGRESS|")
                .and_then(|rest| rest.split_once('|'))
            {
                update_dl_progress(|p| {
                    p.percent = pct.parse::<f64>().unwrap_or(50.0);
                    p.stage = msg.to_string();
                });
            }
        },
    );
    let _ = fs::remove_file(&setup_py);
    let (status, stderr) = result?;
    if !status.success() {
        return Err(format!(
            "Python + PyTorch CUDA 部署失败 (exit {:?}): {}",
            status.code(),
            stderr_detail(&stderr)
        ));
    }
    Ok(())
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_alpha_upscale_uses_alpha_for_multicolor_input() {
        let rgba = image::RgbaImage::from_raw(3, 1, vec![
            0, 0, 0, 255, 255, 255, 255, 255, 10, 20, 30, 37,
        ]).unwrap();
        assert!(!prepare_rgb_input(&rgba, false).1);
        let (rgb, force_luma) = prepare_rgb_input(&rgba, true);
        assert!(force_luma);
        assert_eq!(rgb.into_raw(), [255, 255, 255, 255, 255, 255, 37, 37, 37]);
    }

    #[cfg(windows)]
    #[test]
    fn portable_zip_rejects_unsafe_entries_before_extracting() {
        let temp = std::env::temp_dir().join(format!("vectra_zip_test_{}", std::process::id()));
        fs::create_dir(&temp).unwrap();
        let dest = temp.join("extract");
        let zip = temp.join("runtime.zip");
        for name in ["../outside.txt", r"folder\..\outside.txt", "/absolute.txt", "C:/drive.txt", "runtime.txt"] {
            let result = Command::new("powershell")
                .args(["-NoProfile", "-Command", r#"
                    $ErrorActionPreference = 'Stop'
                    Add-Type -AssemblyName System.IO.Compression.FileSystem
                    $zip = [IO.Compression.ZipFile]::Open($env:VECTRA_TEST_ZIP, 'Create')
                    try {
                      $zip.CreateEntry('first.txt') | Out-Null
                      $zip.CreateEntry($env:VECTRA_TEST_ENTRY) | Out-Null
                    } finally {
                      $zip.Dispose()
                    }
                "#])
                .env("VECTRA_TEST_ZIP", &zip)
                .env("VECTRA_TEST_ENTRY", name)
                .output().unwrap();
            assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
            let result = extract_full_zip(&zip, &dest);
            if name == "runtime.txt" {
                result.unwrap();
                fs::remove_file(dest.join("first.txt")).unwrap();
                fs::remove_file(dest.join(name)).unwrap();
            } else {
                assert!(result.is_err(), "{name}");
                assert!(!dest.join("first.txt").exists(), "{name}");
                assert!(!temp.join("outside.txt").exists(), "{name}");
            }
            fs::remove_file(&zip).unwrap();
        }
        fs::remove_dir(dest).unwrap();
        fs::remove_dir(temp).unwrap();
    }

    #[cfg(windows)]
    #[test]
    fn unload_can_kill_worker_while_request_lock_is_held() {
        let request_lock = VOSR2_WORKER.get_or_init(|| Mutex::new(None)).lock().unwrap();
        let mut cmd = Command::new("powershell");
        cmd.args(["-NoProfile", "-Command", "Start-Sleep -Seconds 60"]);
        let (process, _, _, _) = spawn_vosr_process(&mut cmd, true).unwrap();
        let (send, recv) = mpsc::channel();
        std::thread::spawn(move || {
            let _ = send.send(unload_vosr2_worker());
        });
        let unloaded = recv.recv_timeout(Duration::from_secs(5));
        drop(request_lock);
        assert!(unloaded.unwrap());
        assert!(process.lock().unwrap().terminated);
    }

    #[cfg(windows)]
    #[test]
    fn vosr_subprocess_drains_stderr_and_times_out() {
        let mut cmd = Command::new("powershell");
        cmd.args(["-NoProfile", "-Command", "[Console]::Error.WriteLine('x' * 131072); [Console]::Error.WriteLine('stderr tail'); [Console]::WriteLine('done')"]);
        let mut lines = Vec::new();
        let (status, tail) = wait_vosr_process(&mut cmd, Duration::from_secs(15), || false, |line| {
            lines.push(line.to_owned());
        }).unwrap();
        assert!(status.success());
        assert_eq!(lines, ["done"]);
        assert!(stderr_detail(&tail).ends_with("stderr tail"));
        assert!(tail.bytes.lock().unwrap().len() <= 8192);

        let mut cmd = Command::new("powershell");
        cmd.args(["-NoProfile", "-Command", "Start-Sleep -Seconds 60"]);
        let start = Instant::now();
        let error = wait_vosr_process(&mut cmd, Duration::from_millis(250), || false, |_| {})
            .err().unwrap();
        assert!(error.contains("超时"));
        assert!(start.elapsed() < Duration::from_secs(5));
    }

    #[test]
    fn resolve_vosr2_models_dir_supports_alphakeep_data_layout() {
        let temp = std::env::temp_dir().join(format!("vectra_ak_layout_{}", std::process::id()));
        let _ = fs::remove_dir_all(&temp);
        let data_models = temp.join("data").join("models");
        let rt_cpu = temp.join("data").join("runtime-cpu-aaaa");
        let rt_cu = temp.join("data").join("runtime-cu128-bbbb");
        fs::create_dir_all(&rt_cpu).unwrap();
        fs::create_dir_all(&rt_cu).unwrap();
        fs::write(rt_cpu.join("python.exe"), b"").unwrap();
        fs::write(rt_cu.join("python.exe"), b"").unwrap();

        let partial = data_models.join("Qwen-Image-vae-2d");
        fs::create_dir_all(&partial).unwrap();
        fs::write(partial.join("config.json"), vec![0u8; 754]).unwrap();
        assert_eq!(resolve_vosr2_models_dir(&temp), data_models);

        let mut pys = Vec::new();
        collect_alphakeep_runtime_pythons(&temp.join("data"), &mut pys);
        assert_eq!(pys, vec![rt_cu.join("python.exe"), rt_cpu.join("python.exe")]);

        let custom_models = temp.join("custom_models");
        let custom_partial = custom_models.join("VOSR2");
        fs::create_dir_all(&custom_partial).unwrap();
        fs::write(custom_partial.join("args.json"), vec![0u8; 816]).unwrap();
        let settings = serde_json::json!({
            "models": custom_models.to_string_lossy(),
            "runtime": rt_cu.to_string_lossy(),
        });
        fs::write(temp.join("data").join("settings.json"), settings.to_string()).unwrap();
        assert_eq!(resolve_vosr2_models_dir(&temp), custom_models);
        assert_eq!(read_alphakeep_settings_path(&temp, "runtime"), Some(rt_cu));

        let _ = fs::remove_dir_all(&temp);
    }
}
