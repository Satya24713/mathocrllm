# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller --onedir build spec for InfiniteMath (Windows desktop app).

Explicitly excludes:
  - models/ and *.gguf (models are downloaded in-app into %LOCALAPPDATA%\\InfiniteMath\\models)
  - llama.cpp/ source tree
  - test PNGs and screen recordings
  - ollama, gradio, google-genai, ray, streamlit
"""

from pathlib import Path
import torchvision as _tv
from PyInstaller.utils.hooks import collect_data_files, collect_submodules

block_cipher = None
SPEC_DIR = Path(SPECPATH).resolve()
ICON_PATH = SPEC_DIR / "static" / "assets" / "infinitemath.ico"

# Bundle read-only static assets (including offline vendored KaTeX, SVG logo, and .ico)
datas = [
    (str(SPEC_DIR / "static"), "static"),
]

# Bundle embedded llama-server.exe + Vulkan DLLs if present
llama_bin_dir = SPEC_DIR / "bin" / "llama"
if llama_bin_dir.is_dir():
    for item in llama_bin_dir.rglob("*"):
        if item.is_file() and item.suffix.lower() not in (".gguf", ".md", ".txt"):
            rel_parent = item.relative_to(SPEC_DIR).parent
            datas.append((str(item), str(rel_parent)))

# Collect required ANTLR grammar files and TexTeller package data
datas += collect_data_files("sympy", includes=["parsing/latex/*"])
datas += collect_data_files("texteller", excludes=["**/__pycache__/*"])

# Explicitly bundle torchvision's stable-ABI native extensions (.pyd + .dll)
# PyInstaller's default hook misses _C_stable.pyd / image_stable.pyd in torchvision 0.29+,
# causing "operator torchvision::nms does not exist" when optimum.onnxruntime imports.
binaries = []
_tv_dir = Path(_tv.__file__).resolve().parent
for _item in _tv_dir.rglob("*"):
    if _item.is_file() and _item.suffix.lower() in (".pyd", ".dll"):
        _rel_dir = Path("torchvision") / _item.relative_to(_tv_dir).parent
        binaries.append((str(_item), str(_rel_dir)))

hiddenimports = [
    "uvicorn",
    "uvicorn.logging",
    "uvicorn.loops",
    "uvicorn.loops.auto",
    "uvicorn.protocols",
    "uvicorn.protocols.http",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.http.h11_impl",
    "uvicorn.protocols.websockets",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.lifespan",
    "uvicorn.lifespan.on",
    "sympy.parsing.latex",
    "sympy.parsing.latex._parse_latex_antlr",
    "antlr4",
    "onnxruntime",
    "texteller",
    "texteller.paddleocr.utility",
    "texteller.paddleocr.CTCLabelDecode",
    "texteller.paddleocr.DBPostProcess",
    "texteller.paddleocr.operators",
    "texteller.paddleocr.predict_det",
    "texteller.paddleocr.predict_rec",
    "optimum.onnxruntime",
    "torchvision.extension",
    "torchvision.ops",
    "cv2",
    "httpx",
    "webview",
    "webview.platforms.edgechromium",
    "clr",
    "pythonnet",
    "paths",
    "model_catalog",
    "llama_runtime",
    "math_engine",
    "server",
]
hiddenimports += collect_submodules("sympy.parsing.latex._antlr")
hiddenimports += collect_submodules("optimum.onnxruntime")

excludes = [
    "ollama",
    "gradio",
    "gradio_client",
    "google.genai",
    "ray",
    "streamlit",
    "streamlit_paste_button",
    "pytest",
    "tkinter",
    "matplotlib",
    "IPython",
    "notebook",
    "jupyter",
]

a = Analysis(
    [str(SPEC_DIR / "desktop_app.py")],
    pathex=[str(SPEC_DIR)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

# Guardrail: drop any accidentally collected GGUF weights, models/, llama.cpp/, or loose PNGs/MP4s
def _keep_toc_entry(entry):
    dest = str(entry[0]).replace("\\", "/").lower()
    if dest.endswith((".gguf", ".mp4")):
        return False
    if dest.startswith(("models/", "llama.cpp/")):
        return False
    if dest in ("temp_canvas.png", "temp_equation.png", "test_math.png"):
        return False
    return True

a.datas = [e for e in a.datas if _keep_toc_entry(e)]

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="InfiniteMath",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=str(ICON_PATH) if ICON_PATH.is_file() else None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="InfiniteMath",
)
