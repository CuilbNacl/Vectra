# Vectra（拓径） v1.0

**本地位图矢量化与贝塞尔路径编辑器（Rust + Tauri v2）**
**Local raster-to-vector reconstruction & Bézier path editor powered by Rust + Tauri v2.**

[中文说明](#中文说明) | [English](#english) | [Releases](https://github.com/CuilbNacl/Vectra/releases/tag/v1.0.0)

---

## 中文说明

**Vectra（拓径）** 是一款本地运行的桌面端位图矢量化与路径精修工具，基于 **Rust + Tauri v2** 构建。它专注于将单色或高对比度徽标、标志、书法字样与图形位图重建为干净、少锚点、可直接进入 Adobe Illustrator 等专业软件继续编辑的矢量文件（`.svg` / `.ai`）。

### 核心特性

- **统一自适应矢量化引擎**：基于逐轮廓特征自动分流，可在同一张图像中协同处理：
  - 硬边几何与 `0° / 45° / 90°` 角度吸附
  - 同心大圆弧（`> 180°`）三段贝塞尔拟合
  - 设计圆角（G1 相切保护）
  - 书法枯笔、飞白与液体飞溅等高曲率有机轮廓
  - 低清发丝细线亚像素脊线增强
  - 规则圆点 / 方形半调点阵、反白凹四角星与边缘裁切点
  - 像素做旧纹理正交方格（纯 `H / V` 路径）
- **6 项策略自由组合**：各算法模块可独立开关，支持局部区域覆写笔刷与自定义预设保存。
- **内置矢量精修工作台**：
  - 选择与变换、直接拖拽曲线变形、智能锚点与手柄编辑
  - 智能曲率钢笔、经典增强钢笔与基础几何绘制
  - Rust 原生布尔路径查找器（并集 / 减去顶层 / 交集 / 差集）
  - 本机已安装字体调用与字形一键转曲
  - 动态像素标尺、可拖出参考线与边缘 / 锚点吸附
  - 图层管理（重算矢量化时可保留手工叠层）
- **低清增强与双引擎 AI 超分**：
  - 内置纯 Rust **低清冲击去糊滤波**（零外部依赖）及 **180° 胶囊半圆端帽 / 切线大圆弧** 几何重构。
  - 安装包保持约 `10.8 MB` 轻量体积，界面内置一键下载（支持断点续传、国内/全球源切换与自定义存储目录），精选两款引擎：
    1. **Real-ESRGAN Anime 4×**（`realesrgan-x4plus-anime`，约 45 MB，通用 Vulkan 显卡，适合常规低清徽标与硬边几何）；
    2. **VOSR 2.0**（6.49 GB 扩散大模型，NVIDIA CUDA ≥ 6 GB，支持 ModelScope 国内镜像 / HuggingFace 全球源及便携 Python+CUDA 部署，**自动兼容识别本机 [`AlphaKeep`](https://github.com/CuilbNacl/AlphaKeep) / `AlphaKeep-便携版` 目录**，适合极低清、高糊与复杂字形精修）。
  - 支持透明单色徽标 Alpha 轮廓无损保真、结果内存缓存、VOSR 2.0 五阶段实时进度条、可选显存常驻与一键释放显存。
- **多格式导出与批处理**：支持真透明镂空分层 `.svg`、PDF 1.5 分层 `.ai` 导出，以及基于 Rayon 的多核并发批量转换。
- **双色主题与离线字体**：工业风暗色 / 亮色扁平界面，内置小米 `MiSans` 可变字体，完全离线可用。

### 下载与安装

前往 [Releases (`v1.0.0`)](https://github.com/CuilbNacl/Vectra/releases/tag/v1.0.0) 下载 Windows 安装包 `Vectra_1.0.0_x64-setup.exe` 直接安装运行（需要 Windows WebView2 Runtime）。

### 本地开发与构建

环境要求：
- [Rust](https://www.rust-lang.org/)（stable + MSVC toolchain）
- [Node.js](https://nodejs.org/) 与 `pnpm`
- Windows WebView2 Runtime

```powershell
# 安装前端 CLI 依赖
pnpm install

# 运行 Rust 单元测试与回归测试
cd src-tauri
cargo test --release

# 打包 Windows NSIS 安装程序
cd ..
pnpm tauri build --bundles nsis
```

### 字体与致谢

- UI 内置小米 **MiSans** 可变字体（`ui/fonts/MiSansVF.woff2`），遵循 MiSans 字体知识产权许可协议免费使用。
- 布尔运算基于 [`i_overlay`](https://crates.io/crates/i_overlay)，字体解析基于 [`fontdb`](https://crates.io/crates/fontdb) 与 [`ttf-parser`](https://crates.io/crates/ttf-parser)。
- 可选 AI 超分预处理兼容 [`Real-ESRGAN-ncnn-vulkan`](https://github.com/xinntao/Real-ESRGAN)（BSD-3-Clause）与 [`ComfyUI-VOSR2` / `VOSR`](https://github.com/ylchen333/ComfyUI-VOSR2)（Apache-2.0，独立推理模块 `vosr2_standalone.py` 保留完整开源声明，权重按需在线下载）。

---

## English

**Vectra** is a local desktop raster-to-vector reconstruction tool and Bézier path editor built with **Rust + Tauri v2**. It converts monochrome or high-contrast logos, emblems, calligraphy, and graphic bitmaps into clean, low-anchor vector files (`.svg` / `.ai`) ready for further editing in Adobe Illustrator or similar tools.

### Key Features

- **Unified Adaptive Vectorization Engine**: Classifies each contour automatically so a single image can combine:
  - Hard-edge geometry with `0° / 45° / 90°` angle snapping
  - Concentric large-arc (`> 180°`) 3-segment Bézier fitting
  - Designed rounded corners with G1 tangent preservation
  - High-curvature organic strokes such as dry-brush calligraphy and liquid splashes
  - Sub-pixel ridge enhancement for low-res hairline details
  - Regular circular / rectangular halftone grids, concave four-point cutouts, and edge-clipped dots
  - Orthogonal pixel-grunge squares (pure `H / V` commands)
- **6 Composable Strategies**: Toggle individual algorithmic modules independently, paint local region overrides, and save custom presets.
- **Built-in Vector Refinement Workbench**:
  - Select & transform, direct curve pulling, smart anchor & handle editing
  - Smart-curvature pen, enhanced classic pen, and basic shape tools
  - Native Rust Boolean Pathfinder (Union / Subtract / Intersect / Exclude)
  - System font browser and one-click text-to-outline conversion
  - Dynamic HiDPI rulers, draggable guides, and edge / anchor snapping
  - Layer panel (preserves manual overlays when re-vectorizing)
- **Low-Res Enhancement & Dual-Engine AI Upscaling**:
  - Built-in pure-Rust **shock deblur filter** (zero external dependencies) and **180° capsule end-cap / tangent large-arc** geometric reconstruction.
  - Keeps the main installer lightweight (~10.8 MB) with an in-app **one-click downloader** (resumable, mirror selection, custom storage folder) for two curated engines:
    1. **Real-ESRGAN Anime 4×** (`realesrgan-x4plus-anime`, ~45 MB, Vulkan GPU, fast general-purpose logo & hard-edge upscaling);
    2. **VOSR 2.0** (6.49 GB diffusion model, NVIDIA CUDA ≥ 6 GB, ModelScope / HuggingFace download & portable Python+CUDA setup, **auto-detects local [`AlphaKeep`](https://github.com/CuilbNacl/AlphaKeep) / `AlphaKeep-便携版` installations**, ideal for heavily blurred or ultra-low-res emblems).
  - Preserves true alpha silhouettes for monochrome transparent logos, caches upscaled results in memory, and offers live 5-stage VOSR 2.0 progress tracking plus optional VRAM keep-loaded / one-click unload.
- **Multi-Format Export & Batch Mode**: True-cutout layered `.svg`, PDF 1.5 layered `.ai` export, and Rayon multi-core batch conversion.
- **Dual Theme & Offline Font**: Dark / light flat industrial UI with bundled `MiSans` variable font for offline use.

### Download & Install

Grab `Vectra_1.0.0_x64-setup.exe` from [Releases (`v1.0.0`)](https://github.com/CuilbNacl/Vectra/releases/tag/v1.0.0) (requires Windows WebView2 Runtime).

### Build from Source

Prerequisites:
- [Rust](https://www.rust-lang.org/) (stable + MSVC toolchain)
- [Node.js](https://nodejs.org/) & `pnpm`
- Windows WebView2 Runtime

```powershell
# Install Tauri CLI dependencies
pnpm install

# Run Rust unit and regression tests
cd src-tauri
cargo test --release

# Build Windows NSIS installer
cd ..
pnpm tauri build --bundles nsis
```

### Credits & Third-Party Notices

- UI bundles Xiaomi **MiSans** variable font (`ui/fonts/MiSansVF.woff2`) under the MiSans Font License.
- Boolean path operations use [`i_overlay`](https://crates.io/crates/i_overlay); font parsing uses [`fontdb`](https://crates.io/crates/fontdb) and [`ttf-parser`](https://crates.io/crates/ttf-parser).
- Optional AI upscaling integrates with [`Real-ESRGAN-ncnn-vulkan`](https://github.com/xinntao/Real-ESRGAN) (BSD-3-Clause) and [`ComfyUI-VOSR2` / `VOSR`](https://github.com/ylchen333/ComfyUI-VOSR2) (Apache-2.0; `vosr2_standalone.py` keeps full upstream notices and weights are downloaded on demand).
