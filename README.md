# InfiniteMath `v1.3.0`

A standalone, **100% offline** Windows desktop precision math workstation powered by local handwriting OCR and a deterministic **SymPy** symbolic engine. No Ollama, no Gemini, no Gradio, no cloud APIs, and no pre-bundled model weights.

Write naturally on digital paper, highlight the exact step you want to check with **Solve** (`M`), and get a handwritten answer right next to your work without leaving the canvas.

---

## Key Features

- **Infinite Board & Scratchpad Tabs**: Switch between freeform infinite canvases and row-by-row lined Scratchpad sheets. Double-click any tab to rename, save/open projects as JSON, import images, export PNGs, and cycle paper styles (Engineering Grid, Ruled Lines, Blank).
- **Obsidian Studio (Dark) & Drafting Paper (Light)**: Purpose-built dark and light workspace themes that adapt grid lines, ink defaults, and UI chrome cleanly.
- **Sculpted Left Tool Rail**: Pen (`P`), Eraser (`E`), Lasso / Select (`S`), Pan (`H` or hold `Space`), Geometric Shapes (`G` — rectangle, circle/ellipse, line, arrow, triangle, and 2D coordinate axes with `Shift` snapping), and Solve Region (`M`).
- **12-Swatch + Hue Ink Picker**: Adaptive black/white ink plus 11 preset swatches, continuous Hue spectrum slider, custom color picker, and stroke width presets/slider (`1–14px`).
- **Handwritten 2D KaTeX Native Canvas Answers**: Solved results are rendered directly on the canvas using vendored offline KaTeX so they zoom (`50–250%`), pan, move, resize, erase, and undo like ink.
- **Resizable Math Tape & Inspector Drawer**: Drag the drawer edge (`260–580px`) to inspect a reverse-chronological history tape, step-by-step SymPy derivations, editable LaTeX re-solve, optional Qwen LaTeX repair, copy actions, and entry deletion.
- **Hardware-Aware Offline Models Modal**: Detects your system RAM and GPU/VRAM to recommend the best model tier, with resumable downloads, live progress streaming, one-click engine switching, and deletion.
- **Tabbed Guide (`?`)**: Built-in **How to Use**, **Why I Built This**, and **Shortcuts & Tips** modal accessible anytime with `?`.

---

## Downloadable Offline Models

Models are **not** bundled with the installer. Download only what you need from the in-app **Offline Models** manager; files are stored locally in:

```text
%LOCALAPPDATA%\InfiniteMath\models\
```

| Model | Role | Source Repo | Approx. Download | RAM Note | Runtime |
| --- | --- | --- | --- | --- | --- |
| **TexTeller 3.0** | Best for math equations — purpose-trained formula OCR | `OleehyO/TexTeller` | ~1.25 GB | ~1.5 GB RAM | In-process ONNX |
| **GLM-OCR Vision** | Optional dedicated OCR for dense formulas, integrals, and matrices (`Q8_0` GGUF + mmproj) | `ggml-org/GLM-OCR-GGUF` | ~1.43 GB | ~2.5 GB RAM | Embedded `llama-server.exe` |
| **Qwen3.5 0.8B Vision** | Optional general vision model for labeled shapes & diagrams (`Q8_0` GGUF + mmproj) | `ggml-org/Qwen3.5-0.8B-GGUF` | ~906 MB | ~1.6 GB RAM | Embedded `llama-server.exe` |
| **Qwen3.5 2B Repair** | Optional LaTeX proofreader/repair helper (`Q4_K_M` GGUF) | `unsloth/Qwen3.5-2B-GGUF` | ~1.28 GB | ~2.0 GB RAM | Embedded `llama-server.exe` |

> **Note:** TexTeller 3.0 runs directly in-process via ONNX Runtime. Qwen3.5 0.8B Vision, Qwen Math Repair, and GLM-OCR Vision use the embedded `llama-server.exe` runtime (placed in `bin\llama\` during packaging — see [BUILD_WINDOWS.md](BUILD_WINDOWS.md)). When using Qwen3.5 0.8B Vision, any shape reasoning is shown in a collapsible **Vision reasoning** accordion in the Inspector drawer.

---

## Supported Mathematical Capabilities

Powered by the deterministic SymPy engine in `math_engine.py`:

- **Arithmetic & Algebraic Evaluation**: Exact symbolic simplification and safely formatted real or complex numeric approximations.
- **Equations & Quadratics**: Linear, quadratic (including complex roots with discriminant & quadratic formula steps), polynomial, transcendental, and integral equations (`=` with optional solve target hint).
- **Systems of Equations**: Linear and nonlinear multi-variable systems separated by `\\`, `\newline`, commas, or `\begin{cases}...\end{cases}` (with matrix form and determinant steps for linear systems).
- **Matrices & Linear Algebra**: Real and complex matrices (`pmatrix`, `bmatrix`, `vmatrix`, `Vmatrix`, `matrix`, `array`), determinants, inverses (including complex inverses), transposes, Hermitian/conjugate transposes, conjugates, eigenvalues, dimensions, trace, matrix powers, addition/subtraction, and multiplication.
- **Complex Numbers**: Imaginary unit `i`, conjugates, `Re`/`Im`, `arg`, and complex expansion/simplification (while keeping `i` as a bound variable in sums, products, limits, integrals, and derivatives when appropriate).
- **Calculus**: Definite and indefinite single and double integrals (with rule extraction from SymPy's `manualintegrate`), multi-integral sums, products of independent 1D integrals, and spherical octant triple integrals.
- **Higher-Order & Partial Derivatives**: First- and $n$-th order derivatives (`\frac{d^n}{dx^n}`, `\partial`, prime notation) without double-differentiating parsed `Derivative` nodes.
- **Limits**: Finite-point and infinity limits (`\lim_{x \to a}`, `\lim_{x \to \infty}`).
- **Series Summations & Products**: Finite and infinite closed-form summations (`\sum`) and products (`\prod` via SymPy evaluation).
- **Trigonometric & Hyperbolic Simplification**: Simplification via `trigsimp` (e.g., $\sin^2 x + \cos^2 x = 1$).
- **Partial Fraction Decomposition**: Rational decomposition via `apart` when hinted (`apart` / `partial`).
- **Polynomial Factoring & Expansion**: Symbolic `factor` and `expand` operations.
- **Jacobians**: Coordinate transformation Jacobian matrices and determinants with partial-derivative steps and OCR LHS auto-healing.

---

## Running from Source

Requires **Python 3.11 (x64)** on Windows 10/11 (with Microsoft Edge WebView2 Runtime for the desktop window).

```powershell
python -m venv .venv-desktop
.\.venv-desktop\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements-desktop.txt
```

Launch the standalone desktop window (FastAPI + pywebview / Edge WebView2):

```powershell
python desktop_app.py
```

Or run the FastAPI backend directly in browser mode:

```powershell
uvicorn server:app --host 127.0.0.1 --port 8765
```

Then open `http://127.0.0.1:8765` in your browser. (Running `python server.py` directly binds to port `8000` with reload enabled.)

---

## Building the Windows `.exe` & Installer

See [BUILD_WINDOWS.md](BUILD_WINDOWS.md) for step-by-step instructions to bundle `dist\InfiniteMath\InfiniteMath.exe` with PyInstaller (`InfiniteMath.spec`) and compile the per-user, no-Admin/UAC installer (`Output\InfiniteMath-Setup.exe`) with Inno Setup 6 (`installer.iss`).

---

## Privacy & Offline Operation

- No accounts, no telemetry, no API keys, and no cloud inference.
- Internet access is used **only** when you explicitly click **Download** in the Offline Models manager (fetching model files directly from Hugging Face into `%LOCALAPPDATA%\InfiniteMath\models\`).
- Once downloaded, recognition, optional LaTeX repair, SymPy solving, and KaTeX rendering all run **100% offline** on your machine.
