# Building InfiniteMath `v1.2.0` for Windows (`.exe` + Installer)

This guide builds **InfiniteMath `v1.2.0`** as a standalone, 100%-offline-capable Windows desktop app (`dist\InfiniteMath\InfiniteMath.exe`) and a per-user installer (`Output\InfiniteMath-Setup.exe`) with **no pre-bundled models**, **no Ollama**, **no Gemini**, and **no Admin/UAC prompt** during install.

> Note: First launch automatically opens the **Offline Models** manager so you can download models directly into `%LOCALAPPDATA%\InfiniteMath\models\`. Offline assets (`static\vendor\katex\` and `static\assets\infinitemath.ico`) are already tracked in the repository.

---

## Prerequisites

- **Windows 10/11 (x64)**
- **Python 3.11 (x64)**
- **Microsoft Edge WebView2 Runtime** (pre-installed on Windows 11 and most Windows 10 systems)
- **Inno Setup 6** (for compiling `installer.iss`): install from https://jrsoftware.org/isdl.php or via `winget install JRSoftware.InnoSetup`

---

## Step 1: Download & Place `llama-server.exe` + Vulkan DLLs into `bin\llama\`

Optional for **TexTeller 3.0 (ONNX)**; required for **Qwen3.5 0.8B Vision (GGUF)**, **Qwen Math Repair (GGUF)**, and **GLM-OCR Vision (GGUF)**.

```powershell
New-Item -ItemType Directory -Force -Path ".\bin\llama" | Out-Null

$release = Invoke-RestMethod "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10"
$asset = $release |
  ForEach-Object { $_.assets } |
  Where-Object { $_.name -match '^llama-b\d+-bin-win-vulkan-x64\.zip$' } |
  Select-Object -First 1

if (-not $asset) {
  throw "Could not find a win-vulkan-x64 release zip. Download it manually from https://github.com/ggml-org/llama.cpp/releases"
}

$zipPath = Join-Path $env:TEMP $asset.name
Invoke-WebRequest -Uri $asset.browser_download_url -OutFile $zipPath

$extractDir = Join-Path $env:TEMP "llama_extract"
if (Test-Path $extractDir) { Remove-Item -Recurse -Force $extractDir }
Expand-Archive -Path $zipPath -DestinationPath $extractDir -Force

Get-ChildItem -Path $extractDir -Recurse -File |
  Where-Object { $_.Name -eq "llama-server.exe" -or $_.Extension -eq ".dll" } |
  Copy-Item -Destination ".\bin\llama" -Force

Get-ChildItem ".\bin\llama"
```

---

## Step 2: Create a Clean Virtual Environment & Install Dependencies

```powershell
python -m venv .venv-desktop
.\.venv-desktop\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements-desktop.txt
pip install pyinstaller
```

---

## Step 3: Generate Windows `.ico` & Build `dist\InfiniteMath\InfiniteMath.exe`

```powershell
# Generate multi-size icon (16, 32, 48, 64, 128, 256)
python build_icon.py

# Clean previous build outputs (optional)
if (Test-Path ".\build") { Remove-Item -Recurse -Force ".\build" }
if (Test-Path ".\dist")  { Remove-Item -Recurse -Force ".\dist" }

# Build InfiniteMath --onedir bundle
pyinstaller InfiniteMath.spec --noconfirm
```

### Low `C:` Disk Space Tip

PyInstaller caches and temp extraction can consume several gigabytes on `C:`. If `C:` space is tight, redirect temp/cache directories to `E:\mathocrllm\.build-tmp` (or another drive with free space) and pass explicit `--workpath` and `--distpath` flags matching `InfiniteMath.spec`:

```powershell
$buildTmp = "E:\mathocrllm\.build-tmp"
New-Item -ItemType Directory -Force -Path "$buildTmp\tmp", "$buildTmp\pyinstaller", "$buildTmp\work" | Out-Null

$env:TMP = "$buildTmp\tmp"
$env:TEMP = "$buildTmp\tmp"
$env:PYINSTALLER_CONFIG_DIR = "$buildTmp\pyinstaller"

pyinstaller InfiniteMath.spec --noconfirm --workpath "$buildTmp\work" --distpath "E:\mathocrllm\dist"
```

> Keeping `--distpath` at `.\dist` ensures `installer.iss` finds `dist\InfiniteMath\*` without edits. `.build-tmp/` is git-ignored.

Verify the bundle (confirm launch and zero bundled `.gguf` weights):

```powershell
.\dist\InfiniteMath\InfiniteMath.exe
Get-ChildItem -Path ".\dist\InfiniteMath" -Recurse -Filter "*.gguf"
```

`InfiniteMath.spec` automatically bundles `static/` (including vendored KaTeX and `infinitemath.ico`), `bin\llama\` (if present), `sympy` ANTLR grammar files, `texteller` package data and `texteller.paddleocr.*` modules, `optimum.onnxruntime`, and `torchvision` `.pyd`/`.dll` extensions, while excluding `models/`, `llama.cpp/`, `*.gguf`, `*.mp4`, loose test PNGs, `ollama`, `gradio`, and `google.genai`.

---

## Step 4: Compile `Output\InfiniteMath-Setup.exe` with Inno Setup

```powershell
$iscc = @(
  "$env:ProgramFiles(x86)\Inno Setup 6\ISCC.exe",
  "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe"
) | Where-Object { Test-Path $_ } | Select-Object -First 1

if (-not $iscc) {
  throw "ISCC.exe not found. Install Inno Setup 6 from https://jrsoftware.org/isdl.php"
}

& $iscc ".\installer.iss"
Get-Item ".\Output\InfiniteMath-Setup.exe"
```

Run `.\Output\InfiniteMath-Setup.exe` to install **InfiniteMath** into `%LOCALAPPDATA%\Programs\InfiniteMath` with zero Admin/UAC prompt.

---

## Downloadable Models (Installed In-App)

Stored under `%LOCALAPPDATA%\InfiniteMath\models\`:

| Model | Role | Approx. Download Size | RAM Note | Runtime |
| --- | --- | --- | --- | --- |
| **Qwen3.5 0.8B Vision** (`Q8_0` GGUF + mmproj) | Most capable OCR (equations + shapes) | ~906 MB | ~1.6 GB RAM | Embedded `llama-server.exe` |
| **TexTeller 3.0** (`OleehyO/TexTeller`) | Lightweight CPU OCR | ~1.25 GB | ~1.5 GB RAM | In-process ONNX |
| **Qwen Math Repair** (`Q4_K_M` GGUF) | Optional LaTeX repair | ~986 MB | ~1.8 GB RAM | Embedded `llama-server.exe` |
| **GLM-OCR Vision** (`Q8_0` GGUF + mmproj) | Optional multimodal OCR | ~1.43 GB | ~2.5 GB RAM | Embedded `llama-server.exe` |
