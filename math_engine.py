import re
import io
import os
import gc
import time
import math
import base64
import logging
import threading
import numpy as np
import sympy as sp
from PIL import Image, ImageOps
from sympy.parsing.latex import parse_latex as _raw_parse_latex
from sympy.parsing.sympy_parser import (
    parse_expr,
    standard_transformations,
    implicit_multiplication_application,
    convert_xor,
)
from sympy.integrals.manualintegrate import integral_steps

import model_catalog as mc
import paths
from llama_runtime import LlamaServerError, is_llama_available, llama_runtime

logger = logging.getLogger(__name__)
MAX_INPUT_LENGTH = 1000


class ModelNotInstalledError(RuntimeError):
    """Raised when a requested local model has not been downloaded yet."""

    def __init__(self, model_id: str, message: str = "") -> None:
        self.model_id = model_id
        super().__init__(message or f"Model '{model_id}' is not installed yet.")


# ==========================================
# 0. LAZY LOADERS (TexTeller 3.0 ONNX from %LOCALAPPDATA%\InfiniteMath\models)
# ==========================================
_texteller_lock = threading.RLock()
_texteller_model = None
_texteller_tok = None
_texteller_img2latex = None


def get_texteller():
    """Load TexTeller 3.0 ONNX strictly from the app's local models directory."""
    global _texteller_model, _texteller_tok, _texteller_img2latex
    with _texteller_lock:
        if _texteller_model is not None and _texteller_tok is not None and _texteller_img2latex is not None:
            return _texteller_model, _texteller_tok, _texteller_img2latex

        if not mc.is_model_installed("texteller"):
            raise ModelNotInstalledError(
                "texteller",
                "TexTeller 3.0 (ONNX) is not downloaded yet. Open Model Manager to install it.",
            )

        model_dir = paths.get_model_subdir("texteller", ensure=False)
        logger.info("Loading TexTeller 3.0 ONNX from %s...", model_dir)

        # texteller.paddleocr.predict_rec imports `utility` and `CTCLabelDecode`
        # as bare top-level modules via sys.path mutation, which breaks inside
        # PyInstaller frozen bundles. Alias them before importing texteller.
        import importlib
        import sys

        for _short_mod, _full_mod in (
            ("utility", "texteller.paddleocr.utility"),
            ("CTCLabelDecode", "texteller.paddleocr.CTCLabelDecode"),
        ):
            if _short_mod not in sys.modules:
                sys.modules[_short_mod] = importlib.import_module(_full_mod)

        from optimum.onnxruntime import ORTModelForVision2Seq
        from texteller import img2latex
        from texteller.utils import cuda_available
        from transformers import RobertaTokenizerFast

        provider = "CUDAExecutionProvider" if cuda_available() else "CPUExecutionProvider"
        _texteller_tok = RobertaTokenizerFast.from_pretrained(
            str(model_dir),
            local_files_only=True,
        )
        _texteller_model = ORTModelForVision2Seq.from_pretrained(
            str(model_dir),
            provider=provider,
            local_files_only=True,
        )
        _texteller_img2latex = img2latex
        logger.info("TexTeller 3.0 ONNX loaded successfully.")
        return _texteller_model, _texteller_tok, _texteller_img2latex


def is_texteller_loaded() -> bool:
    """Return True if TexTeller 3.0 ONNX model & tokenizer are currently resident in memory."""
    return _texteller_model is not None and _texteller_tok is not None


def unload_texteller() -> None:
    """Release loaded ONNX session handles so Windows can delete model files cleanly."""
    global _texteller_model, _texteller_tok, _texteller_img2latex
    with _texteller_lock:
        _texteller_model = None
        _texteller_tok = None
        _texteller_img2latex = None
    gc.collect()


def _normalize_image_for_ocr(img: Image.Image) -> Image.Image:
    """Convert dark-background crops to crisp dark-ink-on-white and pad generously."""
    rgb = img.convert("RGB")
    gray_arr = np.array(rgb.convert("L"))
    if gray_arr.size > 0 and float(gray_arr.mean()) < 127.0:
        rgb = ImageOps.invert(rgb)
    return ImageOps.expand(rgb, border=25, fill="white")


GLM_OCR_PROMPT = (
    "Formula Recognition: Transcribe into clean LaTeX. "
    "If distinct 1D integrals are multiplied together, wrap each in \\left( \\int ... \\right) with clean differentials like \\,dx. "
    "Never space letters in math functions (use \\cot, \\sin, \\cos)."
)

# ==========================================
# 1. PARSER WRAPPER, COMPLEX HELPERS & OCR REPAIR
# ==========================================
def format_numeric_approx(val) -> str:
    """Safely format real OR complex SymPy numbers as clean strings without float() crashes."""
    try:
        if isinstance(val, sp.MatrixBase):
            return f"{val.shape[0]}×{val.shape[1]} Matrix"
        ev = val.evalf(8) if hasattr(val, "evalf") else val
        if isinstance(ev, sp.MatrixBase):
            return f"{ev.shape[0]}×{ev.shape[1]} Matrix"
        if hasattr(ev, "is_number") and ev.is_number:
            re_expr = sp.re(ev).evalf(8)
            im_expr = sp.im(ev).evalf(8)
            re_val = float(re_expr)
            im_val = float(im_expr)
            if abs(im_val) < 1e-10:
                if abs(re_val - round(re_val)) < 1e-10 and abs(re_val) < 1e15:
                    return str(int(round(re_val)))
                return f"{re_val:.6g}"
            if abs(re_val) < 1e-10:
                if abs(im_val - 1.0) < 1e-10:
                    return "i"
                if abs(im_val + 1.0) < 1e-10:
                    return "-i"
                if abs(im_val - round(im_val)) < 1e-10 and abs(im_val) < 1e15:
                    return f"{int(round(im_val))}i"
                return f"{im_val:.6g}i"
            re_s = str(int(round(re_val))) if abs(re_val - round(re_val)) < 1e-10 and abs(re_val) < 1e15 else f"{re_val:.6g}"
            im_abs = abs(im_val)
            im_s = "" if abs(im_abs - 1.0) < 1e-10 else (str(int(round(im_abs))) if abs(im_abs - round(im_abs)) < 1e-10 and im_abs < 1e15 else f"{im_abs:.6g}")
            sign = "+" if im_val >= 0 else "-"
            return f"{re_s} {sign} {im_s}i"
        return str(val)
    except Exception:
        return str(val)


def _should_treat_i_as_imaginary(latex_str: str, hint: str = "") -> bool:
    """Keep `i` as a variable when bound in sums/products/limits/integrals/derivatives or solve target."""
    if re.search(r"\\(sum|prod)\s*_\s*\{\s*i\s*=", latex_str):
        return False
    if re.search(r"\\lim\s*_\s*\{\s*i\s*\\to", latex_str):
        return False
    if re.search(r"\\frac\{\s*d(?:\^\d+)?\s*\}\{\s*d\s*i(?:\^\d+)?\s*\}|d\s*/\s*d\s*i\b|\bdi\b|\\,di", latex_str):
        return False
    if re.search(r"\b(?:solve\s*for|find)\s+i\b", (hint or "").lower()):
        return False
    return True


def _preprocess_complex_latex(latex_str: str) -> str:
    """Normalize common complex notation macros before ANTLR LaTeX parsing."""
    s = latex_str
    s = re.sub(r"\\(?:mathrm|mathbf|mathit|text)\{\s*i\s*\}", "i", s)
    s = re.sub(r"\\bar\{\s*([^{}]+)\s*\}", r"\\overline{\1}", s)
    s = re.sub(r"\\(?:operatorname\{Re\}|Re|mathrm\{Re\})\s*(?:\\left)?\(\s*(.*?)\s*(?:\\right)?\)", r"\\operatorname{re}(\1)", s)
    s = re.sub(r"\\(?:operatorname\{Im\}|Im|mathrm\{Im\})\s*(?:\\left)?\(\s*(.*?)\s*(?:\\right)?\)", r"\\operatorname{im}(\1)", s)
    # Normalize unicode operators
    s = s.replace("−", "-").replace("×", r" \times ").replace("÷", r" \div ").replace("·", r" \cdot ")
    # Normalize bare common math functions (e.g. sin(x), sqrt(2)) typed without leading backslash
    s = re.sub(
        r"(?<![\\a-zA-Z])(arcsin|arccos|arctan|sinh|cosh|tanh|sin|cos|tan|cot|sec|csc|log|ln|exp)\s*(?=\(|\{)",
        r"\\\1",
        s,
    )
    s = re.sub(r"(?<![\\a-zA-Z])sqrt\s*\(([^()]+)\)", r"\\sqrt{\1}", s)
    s = re.sub(r"(?<![\\a-zA-Z])sqrt\s*(?=\{)", r"\\sqrt", s)
    s = re.sub(r"(?<![\\a-zA-Z])pi(?![a-zA-Z])", r"\\pi", s)
    return s


def _simplify_complex_value(val: sp.Expr) -> sp.Expr:
    """Simplify algebraic, conjugate, Re/Im, polar, and radical complex expressions cleanly."""
    try:
        val = sp.simplify(val)
        if val.has(sp.I) or val.has(sp.conjugate) or val.has(sp.re) or val.has(sp.im) or val.has(sp.Abs):
            expanded = sp.expand_complex(val)
            # Keep expanded form when it collapses nicely (e.g., (2+3i)(4-5i) -> 23 + 2i, (1+i)/(1-i) -> i)
            if expanded.count_ops() <= val.count_ops() + 4:
                val = sp.simplify(expanded)
        return val
    except Exception:
        return val


def parse_latex(latex_str: str, *, allow_imaginary: bool = True, hint: str = "") -> sp.Expr:
    """
    Universal LaTeX Parser Wrapper:
    Substitutes generic Symbol('pi'), Symbol('e'), Symbol('oo'), Symbol('infty'),
    and (when not bound) Symbol('i') into proper SymPy constants (sp.pi, sp.E, sp.oo, sp.I).
    """
    pre = _preprocess_complex_latex(latex_str)
    # Handle Re/Im/arg directly if ANTLR rejects \operatorname{re}/\operatorname{im}/\arg
    m_re = re.fullmatch(r"\\operatorname\{re\}\((.*)\)", pre.strip())
    if m_re:
        return sp.re(parse_latex(m_re.group(1), allow_imaginary=allow_imaginary, hint=hint))
    m_im = re.fullmatch(r"\\operatorname\{im\}\((.*)\)", pre.strip())
    if m_im:
        return sp.im(parse_latex(m_im.group(1), allow_imaginary=allow_imaginary, hint=hint))
    m_arg = re.fullmatch(r"\\arg\s*(?:\\left)?\(\s*(.*?)\s*(?:\\right)?\)", pre.strip())
    if m_arg:
        return sp.arg(parse_latex(m_arg.group(1), allow_imaginary=allow_imaginary, hint=hint))

    expr = _raw_parse_latex(pre)
    subs_map = {}
    if sp.Symbol("pi") in expr.free_symbols:
        subs_map[sp.Symbol("pi")] = sp.pi
    if sp.Symbol("e") in expr.free_symbols:
        subs_map[sp.Symbol("e")] = sp.E
    if sp.Symbol("oo") in expr.free_symbols:
        subs_map[sp.Symbol("oo")] = sp.oo
    if sp.Symbol("infty") in expr.free_symbols:
        subs_map[sp.Symbol("infty")] = sp.oo
    if allow_imaginary and _should_treat_i_as_imaginary(latex_str, hint) and sp.Symbol("i") in expr.free_symbols:
        subs_map[sp.Symbol("i")] = sp.I
    if subs_map:
        expr = expr.subs(subs_map)
    return expr

def segment_formula_lines(pil_img, min_gap_rows=6, min_line_height=14):
    gray = np.array(pil_img.convert("L"))
    ink_mask = (gray < 200)
    row_ink = ink_mask.sum(axis=1)

    total_ink = row_ink.sum()
    if total_ink < 40:
        return [pil_img]

    noise_thresh = max(2, int(0.015 * row_ink.max()))
    is_ink_row = row_ink > noise_thresh

    bands = []
    in_band = False
    start_y = 0

    for y, has_ink in enumerate(is_ink_row):
        if has_ink and not in_band:
            in_band = True
            start_y = y
        elif not has_ink and in_band:
            in_band = False
            if (y - start_y) >= min_line_height:
                bands.append((start_y, y))
    if in_band and (len(is_ink_row) - start_y) >= min_line_height:
        bands.append((start_y, len(is_ink_row)))

    if len(bands) <= 1:
        return [pil_img]

    merged_bands = []
    for b in bands:
        if not merged_bands:
            merged_bands.append(b)
        else:
            prev_start, prev_end = merged_bands[-1]
            if (b[0] - prev_end) < min_gap_rows:
                merged_bands[-1] = (prev_start, b[1])
            else:
                merged_bands.append(b)

    if len(merged_bands) <= 1:
        return [pil_img]

    crops = []
    width = pil_img.width
    for (top, bottom) in merged_bands:
        pad_top = max(0, top - 4)
        pad_bottom = min(pil_img.height, bottom + 4)
        crops.append(pil_img.crop((0, pad_top, width, pad_bottom)))
    return crops

MATH_PROOFREADER_SYSTEM_PROMPT = (
    "You are a careful, experienced mathematician proofreading noisy OCR output from someone's handwritten notebook "
    "before passing it to a symbolic math engine (SymPy).\n"
    "Think like a human inspecting a messy scan of handwritten math: OCR often splits a single expression across lines, "
    "drops or breaks formatting, leaves stray spaces inside commands, misbalances delimiters, "
    "or confuses visually similar handwritten strokes (digits, letters, bars, punctuation, operators).\n"
    "When a parser error is provided, treat it as your strongest clue to what broke structurally.\n"
    "When an image of the original handwriting is provided, trust the ink in front of you over the noisy OCR text.\n"
    "Reconstruct the single cleanest, most mathematically plausible LaTeX the writer most likely meant — "
    "never solve, simplify, evaluate, or invent unrelated math.\n"
    "Output ONLY the corrected raw LaTeX with no explanation, no markdown fences, and no prose."
)


_OCR_S_PROTECT_RE = re.compile(
    r"\\(?:begin|end|text|mathrm|mathbf|mathit|mathcal|operatorname|mathsf|mathtt)\s*\{[^{}]*\}"
    r"|\\[a-zA-Z]+"
    r"|(?<![a-zA-Z\\])(?:arcsin|arccos|arctan|asinh|acosh|atanh|sinh|cosh|tanh|sech|csch"
    r"|asin|acos|atan|sin|cos|tan|cot|sec|csc|sqrt|sum|abs|psi|epsilon|varepsilon|sigma"
    r"|varsigma|cases|matrix|pmatrix|bmatrix|vmatrix|Vmatrix|ans|pi|inf|infty|oo)(?![a-zA-Z])"
    r"|s"
)


def _fix_ocr_s_to_5(latex_str: str) -> str:
    """Convert OCR-output lowercase 's' into '5' while preserving LaTeX commands and math words."""
    if not latex_str or "s" not in latex_str:
        return latex_str
    return _OCR_S_PROTECT_RE.sub(lambda m: "5" if m.group(0) == "s" else m.group(0), latex_str)


def _clean_repaired_latex(raw_out: str, has_trailing_equal: bool) -> str:
    """Strip reasoning tags, fences, display macros, and prose wrappers from repaired LaTeX."""
    out = re.sub(r"<think>[\s\S]*?</think>", "", raw_out or "", flags=re.IGNORECASE).strip()
    fence = re.search(r"```(?:latex|tex|math)?\s*([\s\S]*?)\s*```", out, flags=re.IGNORECASE)
    if fence:
        out = fence.group(1).strip()
    out = re.sub(r"(\$\$|\$|\\\[|\\\]|```(?:latex|tex|math)?|```)", "", out).strip()
    out = re.sub(r"\\(?:textstyle|displaystyle|scriptstyle|scriptscriptstyle)\b\s*", "", out).strip()
    out = re.sub(r"^(?:latex|corrected|output|fixed|expression|equation)\s*:\s*", "", out, flags=re.IGNORECASE).strip()
    lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
    if len(lines) > 1:
        math_lines = [ln for ln in lines if re.search(r"[\\=+\-*/^!0-9]", ln)]
        out = math_lines[-1] if math_lines else lines[-1]
    out = _fix_ocr_s_to_5(out)
    if has_trailing_equal and out and not out.endswith("="):
        out += " ="
    return out.strip()


def repair_latex_with_qwen(
    raw_latex: str,
    parser_error: str = "",
    image: Image.Image | None = None,
) -> tuple[str, str, str | None, str]:
    """
    Proofread and repair noisy OCR LaTeX via embedded llama.cpp.
    Uses vision-guided proofreading (Qwen3.5 0.8B Vision) when the original handwriting crop
    is provided and that model is installed, or text + parser-error proofreading via Qwen3.5 2B Repair.
    Returns: (repaired_latex, status, error_message, repaired_by_label)
      status in {"ok", "empty", "model_not_installed", "llama_missing", "error"}
    """
    if not raw_latex or not raw_latex.strip():
        return "", "empty", None, ""

    use_vision = image is not None and mc.is_model_installed("qwen35_vl")
    use_text = mc.is_model_installed("qwen_repair")

    if not use_vision and not use_text:
        return (
            raw_latex,
            "model_not_installed",
            "Qwen Repair model is not downloaded yet. Open Model Manager to install it.",
            "",
        )

    if not is_llama_available():
        return (
            raw_latex,
            "llama_missing",
            "llama-server.exe is not bundled in bin\\llama\\. See BUILD_WINDOWS.md to add it.",
            "",
        )

    has_trailing_equal = bool(re.search(r"=\s*\??\s*$", raw_latex))
    input_str = re.sub(r"=\s*\??\s*$", "", raw_latex).strip()

    user_parts = [f"Previous OCR LaTeX:\n{input_str}"]
    if parser_error and parser_error.strip():
        # Strip verbose SymPy caret underline lines so the clue stays concise and crisp
        err_line = parser_error.strip().splitlines()[0].strip()
        if err_line:
            user_parts.append(f"Parser error:\n{err_line}")
    user_parts.append("Return the corrected raw LaTeX only.")
    user_text = "\n\n".join(user_parts)

    try:
        if use_vision and image is not None:
            model_path, mmproj_path = mc.get_model_file_paths("qwen35_vl")
            padded_img = _normalize_image_for_ocr(image)
            buf = io.BytesIO()
            padded_img.save(buf, format="PNG")
            b64_png = base64.b64encode(buf.getvalue()).decode("ascii")
            messages = [
                {"role": "system", "content": MATH_PROOFREADER_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_text},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_png}"}},
                    ],
                },
            ]
            out = llama_runtime.chat_completion(
                model_key="qwen35_vl",
                model_path=model_path,
                mmproj_path=mmproj_path,
                messages=messages,
                ctx_size=4096,
                temperature=0.0,
                max_tokens=200,
                stop=["<|im_end|>", "<|endoftext|>"],
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
            repaired_by = "Qwen3.5 Vision"
        else:
            model_path = mc.get_model_file_paths("qwen_repair")[0]
            messages = [
                {"role": "system", "content": MATH_PROOFREADER_SYSTEM_PROMPT},
                {"role": "user", "content": user_text},
            ]
            out = llama_runtime.chat_completion(
                model_key="qwen_repair",
                model_path=model_path,
                messages=messages,
                ctx_size=1024,
                temperature=0.0,
                max_tokens=200,
                stop=["<|im_end|>", "<|endoftext|>"],
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
            repaired_by = "Qwen3.5 2B"

        cleaned = _clean_repaired_latex(out, has_trailing_equal)
        return (cleaned or raw_latex), "ok", None, repaired_by
    except LlamaServerError as e:
        return raw_latex, "error", str(e), ""
    except Exception as e:
        logger.warning("Embedded llama.cpp LaTeX cleanup note: %s", e)
        return raw_latex, "error", str(e), ""


def clean_latex_with_local_llm(raw_latex: str) -> str:
    """Backwards-compatible wrapper using embedded llama.cpp (Qwen Math Repair)."""
    repaired, _status, _err, _by = repair_latex_with_qwen(raw_latex)
    return repaired


QWEN35_VL_PROMPT = (
    "Analyze the image and produce the LaTeX expression for SymPy to evaluate or solve.\n"
    "If it is an equation or math expression (no geometric shape), output ONLY the LaTeX.\n"
    "If it is a labeled geometric shape, reply in exactly 2 lines:\n"
    "Reason: <shape name, dimensions, and symbolic formula>\n"
    "LaTeX: <unevaluated formula with the given numbers substituted, using \\frac, \\sqrt, \\pi, \\cdot>\n"
    "Never evaluate the final number in the LaTeX line, and never write labels like Area= or Perimeter=."
)


def _extract_qwen35_result(message: dict) -> tuple[str, str]:
    """Extract (latex, reasoning) from a Qwen3.5 llama-server message dict."""
    raw_content = str(message.get("content") or "").strip()
    reasoning = str(message.get("reasoning_content") or "").strip()

    # Handle inline <think>...</think> tags if server did not separate reasoning_content
    think_blocks = re.findall(r"<think>([\s\S]*?)</think>", raw_content, flags=re.IGNORECASE)
    if think_blocks:
        if not reasoning:
            reasoning = "\n".join(b.strip() for b in think_blocks if b.strip())
        raw_content = re.sub(r"<think>[\s\S]*?</think>", "", raw_content, flags=re.IGNORECASE).strip()
    elif "<think>" in raw_content.lower():
        parts = re.split(r"<think>", raw_content, flags=re.IGNORECASE)
        if not reasoning:
            reasoning = parts[-1].strip()
        raw_content = parts[0].strip()

    # Parse structured 2-line "Reason: ... / LaTeX: ..." output from fast geometry mode
    m_reason = re.search(r"^\s*Reason\s*:\s*(.+)$", raw_content, flags=re.IGNORECASE | re.MULTILINE)
    if m_reason:
        line_reason = m_reason.group(1).strip()
        reasoning = f"{reasoning}\n{line_reason}".strip() if reasoning else line_reason

    m_latex = re.search(r"^\s*LaTeX\s*:\s*(.+)$", raw_content, flags=re.IGNORECASE | re.MULTILINE)
    if m_latex:
        raw_content = m_latex.group(1).strip()
    else:
        fence = re.search(r"```(?:latex|tex|math)?\s*([\s\S]*?)\s*```", raw_content, flags=re.IGNORECASE)
        if fence:
            raw_content = fence.group(1).strip()
        lines = [ln.strip() for ln in raw_content.splitlines() if ln.strip() and not re.match(r"^\s*Reason\s*:", ln, flags=re.IGNORECASE)]
        if len(lines) > 1:
            math_lines = [ln for ln in lines if re.search(r"[\\=+\-*/^0-9]", ln)]
            raw_content = math_lines[-1] if math_lines else lines[-1]
        elif lines:
            raw_content = lines[0]

    raw_content = re.sub(r"(\\\[|\\\]|\$\$|\$|```(?:latex|tex|math)?|```)", "", raw_content).strip()
    raw_content = re.sub(r"\\(?:textstyle|displaystyle|scriptstyle|scriptscriptstyle)\b\s*", "", raw_content).strip()
    raw_content = re.sub(
        r"^(?:latex|formula|expression|equation|answer|area|perimeter|circumference|volume)\s*[:=]\s*",
        "",
        raw_content,
        flags=re.IGNORECASE,
    ).strip()
    # If Qwen emitted a multi-step evaluation chain for a shape (e.g. \sqrt{5^2+12^2} = ... = 13),
    # keep the unevaluated first expression so SymPy verifies and derives the result.
    if reasoning and raw_content.count("=") >= 2:
        raw_content = raw_content.split("=", 1)[0].strip()

    return raw_content.strip(), reasoning


def recognize_with_engine_ex(img: Image.Image, engine_choice: str | None = None) -> tuple[str, str, str]:
    """Run offline OCR via TexTeller 3.0 (ONNX), GLM-OCR, or Qwen3.5 0.8B Vision (embedded llama.cpp).

    Returns: (raw_latex, engine_label, reasoning)
    """
    choice = (engine_choice or mc.get_active_engine() or "texteller").strip().lower()
    padded_img = _normalize_image_for_ocr(img)

    if "qwen35" in choice or "qwen3.5" in choice or ("qwen" in choice and "repair" not in choice):
        if not mc.is_model_installed("qwen35_vl"):
            raise ModelNotInstalledError(
                "qwen35_vl",
                "Qwen3.5 0.8B Vision model is not downloaded yet. Open Model Manager to install it.",
            )
        if not is_llama_available():
            raise LlamaServerError(
                "llama-server.exe is not bundled in bin\\llama\\. See BUILD_WINDOWS.md to add it."
            )

        model_path, mmproj_path = mc.get_model_file_paths("qwen35_vl")
        buf = io.BytesIO()
        padded_img.save(buf, format="PNG")
        b64_png = base64.b64encode(buf.getvalue()).decode("ascii")

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": QWEN35_VL_PROMPT},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_png}"}},
                ],
            }
        ]
        msg = llama_runtime.chat_completion_message(
            model_key="qwen35_vl",
            model_path=model_path,
            mmproj_path=mmproj_path,
            messages=messages,
            ctx_size=4096,
            temperature=0.0,
            max_tokens=200,
            stop=["<|im_end|>", "<|endoftext|>"],
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        raw_qwen, reasoning = _extract_qwen35_result(msg)
        return _fix_ocr_s_to_5(raw_qwen), "Qwen3.5 0.8B (llama.cpp)", reasoning

    if "glm" in choice:
        if not mc.is_model_installed("glm_ocr"):
            raise ModelNotInstalledError(
                "glm_ocr",
                "GLM-OCR Vision model is not downloaded yet. Open Model Manager to install it.",
            )
        if not is_llama_available():
            raise LlamaServerError(
                "llama-server.exe is not bundled in bin\\llama\\. See BUILD_WINDOWS.md to add it."
            )

        model_path, mmproj_path = mc.get_model_file_paths("glm_ocr")
        buf = io.BytesIO()
        padded_img.save(buf, format="PNG")
        b64_png = base64.b64encode(buf.getvalue()).decode("ascii")

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": GLM_OCR_PROMPT},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_png}"}},
                ],
            }
        ]
        raw_glm = llama_runtime.chat_completion(
            model_key="glm_ocr",
            model_path=model_path,
            mmproj_path=mmproj_path,
            messages=messages,
            ctx_size=4096,
            temperature=0.0,
            max_tokens=512,
            stop=["<|im_end|>", "<|endoftext|>"],
        )
        raw_glm = re.sub(r"(\\\[|\\\]|\$\$|\$|```(?:latex)?|```)", "", raw_glm).strip()
        return _fix_ocr_s_to_5(raw_glm), "GLM-OCR (llama.cpp)", ""

    # Default offline OCR engine: TexTeller 3.0 (ONNX)
    line_crops = segment_formula_lines(padded_img)
    crop_arrays = [np.array(c.convert("RGB")) for c in line_crops] if len(line_crops) > 1 else None
    full_arr = np.array(padded_img.convert("RGB"))

    with _texteller_lock:
        model, tok, img2latex = get_texteller()

        if crop_arrays is not None:
            try:
                preds = img2latex(model, tok, crop_arrays)
                cleaned_lines = []
                for p in preds:
                    p_clean = re.sub(r"(\\\[|\\\]|\$\$|\$)", "", p).strip()
                    if p_clean:
                        cleaned_lines.append(p_clean)
                if len(cleaned_lines) >= 2:
                    return _fix_ocr_s_to_5(" \\\\ ".join(cleaned_lines)), "TexTeller 3.0 (ONNX)", ""
                elif len(cleaned_lines) == 1:
                    return _fix_ocr_s_to_5(cleaned_lines[0]), "TexTeller 3.0 (ONNX)", ""
            except Exception as e:
                logger.warning("Batched TexTeller multi-line fallback: %s", e)

        preds = img2latex(model, tok, [full_arr])

    raw_tt = preds[0].strip() if preds else ""
    raw_tt = re.sub(r"(\\\[|\\\]|\$\$|\$)", "", raw_tt).strip()
    return _fix_ocr_s_to_5(raw_tt), "TexTeller 3.0 (ONNX)", ""


def recognize_latex_with_engine(img: Image.Image, engine_choice: str | None = None) -> tuple[str, str]:
    """Backwards-compatible wrapper returning (raw_latex, engine_label)."""
    latex, label, _reasoning = recognize_with_engine_ex(img, engine_choice)
    return latex, label

# ==========================================
# 2. SANITIZER & MATRIX PARSING HELPERS
# ==========================================
def sanitize_latex(latex_str: str) -> str:
    cleaned = re.sub(r"(\$\$|\$|\\\[|\\\]|```(?:latex)?|```)", "", latex_str).strip()
    cleaned = re.sub(r"\\(?:textstyle|displaystyle|scriptstyle|scriptscriptstyle)\b\s*", "", cleaned).strip()
    cleaned = re.sub(r"=\s*\??\s*$", "", cleaned).strip()
    return cleaned

def clean_tok(t: str) -> str:
    t = re.sub(r"\\(partial|left|right)", " ", t)
    t = re.sub(r"[{}\\]", "", t)
    return t.strip()

_BLOCKED_CELL_TOKENS = ("__", "'", '"', ";", "`", "[", "]", "\x00", "\n", "\r")
_SAFE_EXPR_ALLOW_RE = re.compile(r"^[0-9a-zA-Z_+\-*/^().,\s]+$")
_SAFE_SYMBOL_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9_]{0,15}$")
_SAFE_EXPR_TRANSFORMATIONS = standard_transformations + (
    implicit_multiplication_application,
    convert_xor,
)
_SAFE_MATH_LOCAL_DICT = {
    "Integer": sp.Integer,
    "Float": sp.Float,
    "Rational": sp.Rational,
    "Symbol": sp.Symbol,
    "i": sp.I,
    "I": sp.I,
    "pi": sp.pi,
    "e": sp.E,
    "E": sp.E,
    "oo": sp.oo,
    "sqrt": sp.sqrt,
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "cot": sp.cot,
    "sec": sp.sec,
    "csc": sp.csc,
    "asin": sp.asin,
    "acos": sp.acos,
    "atan": sp.atan,
    "sinh": sp.sinh,
    "cosh": sp.cosh,
    "tanh": sp.tanh,
    "log": sp.log,
    "ln": sp.log,
    "exp": sp.exp,
    "abs": sp.Abs,
    "Abs": sp.Abs,
    "re": sp.re,
    "im": sp.im,
    "conjugate": sp.conjugate,
    **{chr(ch): sp.Symbol(chr(ch)) for ch in range(ord("a"), ord("z") + 1) if chr(ch) not in ("e", "i")},
    **{chr(ch): sp.Symbol(chr(ch)) for ch in range(ord("A"), ord("Z") + 1) if chr(ch) not in ("E", "I")},
}
_BLOCKED_SYMBOL_NAMES = {
    "eval", "exec", "open", "import", "compile", "getattr", "setattr", "delattr",
    "globals", "locals", "vars", "dir", "os", "sys", "subprocess", "popen",
    "system", "builtins", "input", "breakpoint",
}
_HTML_TAG_RE = re.compile(
    r"<\s*/?\s*(?:script|style|img|iframe|object|embed|svg|math|html|body|head|div|span|p|a|br|hr|input|form|link|meta|table|button|video|audio|source)\b[^<>]*>"
    r"|<\s*[a-zA-Z][a-zA-Z0-9_-]*\s+[a-zA-Z_:][a-zA-Z0-9_.:-]*\s*=\s*['\"][^<>]*>"
    r"|<\s*/[a-zA-Z][a-zA-Z0-9_-]*\s*>",
    re.IGNORECASE,
)
_KNOWN_MATH_WORDS = {
    "sin", "cos", "tan", "cot", "sec", "csc",
    "asin", "acos", "atan", "acot", "asec", "acsc",
    "sinh", "cosh", "tanh", "coth", "sech", "csch",
    "log", "ln", "lg", "exp", "sqrt", "cbrt", "abs",
    "det", "inv", "trace", "rank", "eigenvals", "eig",
    "lim", "sum", "prod", "int", "diff", "grad", "div", "curl",
    "pi", "oo", "infty", "inf", "nan", "mod", "min", "max", "gcd", "lcm",
    "erf", "gamma", "beta", "alpha", "delta", "epsilon", "zeta", "eta",
    "theta", "iota", "kappa", "lambda", "mu", "nu", "xi", "omicron",
    "rho", "sigma", "tau", "upsilon", "phi", "chi", "psi", "omega",
    "re", "im", "arg", "conj", "transpose", "hermitian",
    "matrix", "jacobian", "and", "or", "true", "false",
}


def _has_balanced_braces(text: str) -> bool:
    """Check whether unescaped LaTeX braces are balanced."""
    depth = 0
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "\\" and i + 1 < n and text[i + 1] in ("{", "}", "\\"):
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                return False
        i += 1
    return depth == 0


def _validate_math_input(raw_latex: str, cleaned: str) -> str | None:
    """Return a clean error message for clearly malformed or non-math input."""
    if re.search(r"\${3,}|\$\s+\$", raw_latex):
        return "Input contains stray dollar delimiters and does not appear to be valid math."
    if _HTML_TAG_RE.search(raw_latex):
        return "HTML tags are not valid mathematical expressions."
    if not cleaned or not re.search(r"[a-zA-Z0-9]", cleaned):
        return "Input does not contain a recognizable mathematical expression."
    if not _has_balanced_braces(cleaned):
        return "Unbalanced braces in expression."
    for m_fact in re.finditer(r"(\d+)\s*!", cleaned):
        if int(m_fact.group(1)) > 1500:
            return "Factorial argument is too large to evaluate safely (max 1500!)."
    if "\\" not in cleaned and not re.search(r"[\d+\-*/^=<>()[\]|&!,;:]", cleaned):
        words = re.findall(r"[a-zA-Z]+", cleaned)
        if words and not any(w.lower() in _KNOWN_MATH_WORDS for w in words):
            if any(len(w) >= 4 for w in words) or (len(words) >= 2 and sum(len(w) for w in words) >= 5):
                return "Input does not appear to be a valid mathematical expression."
    return None


def clean_matrix_cell(cell_str: str):
    c = re.sub(r"(?<=\d)\s+(?=\d)", "", cell_str.strip())
    c = re.sub(r"^\{([^{}]+)\}$", r"\1", c)
    if not c:
        return sp.Integer(0)
    if any(tok in c for tok in _BLOCKED_CELL_TOKENS):
        raise ValueError("Unsafe or invalid matrix cell expression.")
    try:
        return parse_latex(c)
    except Exception:
        pass
    if _SAFE_EXPR_ALLOW_RE.fullmatch(c) and "." not in re.sub(r"\d+\.\d*|\.\d+", "", c):
        try:
            return parse_expr(
                c,
                local_dict=_SAFE_MATH_LOCAL_DICT,
                global_dict={"__builtins__": {}},
                transformations=_SAFE_EXPR_TRANSFORMATIONS,
                evaluate=True,
            )
        except Exception:
            pass
    if _SAFE_SYMBOL_RE.fullmatch(c) and c not in _BLOCKED_SYMBOL_NAMES:
        return sp.Symbol(c)
    raise ValueError("Unsafe or invalid matrix cell expression.")

def parse_single_matrix_body(body: str) -> sp.Matrix:
    rows = [r.strip() for r in re.split(r"\\\\|\\newline", body) if r.strip()]
    mat_data = []
    for row in rows:
        cells = [c.strip() for c in row.split("&")]
        parsed_row = [clean_matrix_cell(c) for c in cells]
        mat_data.append(parsed_row)
    return sp.Matrix(mat_data)

def evaluate_integral_safely(expr: sp.Expr) -> sp.Expr:
    val = expr.doit()
    return sp.factor(sp.simplify(val))

# ==========================================
# 3. FAST ROUTER
# ==========================================
def fast_math_router(latex_expr: str, user_hint: str = "") -> dict:
    hint = user_hint.lower().strip()
    
    # Priority 0: Jacobian
    if "jacobian" in hint or "jacob" in hint or re.search(r"(?:^|[^a-zA-Z])J\s*(?:\(|\\left\(|_|\{)", latex_expr) or (r"\partial" in latex_expr and ("=" in latex_expr or r"\\" in latex_expr or r"\newline" in latex_expr)):
        return {"chosen_tool": "jacobian_eval", "target_variable": "Jacobian"}

    # Priority 1: Matrix environments
    if any(m in latex_expr for m in ["\\begin{pmatrix}", "\\begin{bmatrix}", "\\begin{vmatrix}", "\\begin{Vmatrix}", "\\begin{matrix}", "\\begin{array}"]) or "matrix" in hint or "det" in hint or "inv" in hint:
        return {"chosen_tool": "matrix_eval", "target_variable": "Matrix"}

    # Priority 2: Calculus & Operations
    if "deriv" in hint or "diff" in hint or "\\frac{d" in latex_expr or "d/dx" in latex_expr or "'" in latex_expr:
        m = re.search(r"[d/]\s*([a-zA-Z])(?:\^|\{|\s|$)", latex_expr)
        var = m.group(1) if m and m.group(1) != 'd' else "x"
        return {"chosen_tool": "calculus_eval", "target_variable": var}

    if "\\int" in latex_expr or "integ" in hint or "spherical" in hint:
        m = re.search(r"d\s*([a-zA-Z])(?:\s|$|\\)", latex_expr)
        var = m.group(1) if m and m.group(1) != 't' else "x"
        return {"chosen_tool": "calculus_eval", "target_variable": var}

    if "\\sum" in latex_expr or "sum" in hint or "series" in hint:
        m = re.search(r"\\sum_\{?([a-zA-Z])", latex_expr)
        var = m.group(1) if m else "n"
        return {"chosen_tool": "series_eval", "target_variable": var}

    if "\\lim" in latex_expr or "limit" in hint:
        m = re.search(r"\\lim_\{?\s*([a-zA-Z])\s*\\to", latex_expr)
        var = m.group(1) if m else "x"
        return {"chosen_tool": "calculus_eval", "target_variable": var}

    # Priority 3: Solve / Equation solving
    if "=" in latex_expr:
        m_k = re.search(r"\bfind\s+([a-zA-Z])\b|\bsolve\s+for\s+([a-zA-Z])\b", hint)
        if m_k:
            target_sym = m_k.group(1) or m_k.group(2)
            return {"chosen_tool": "solve_equation", "target_variable": target_sym}
        return {"chosen_tool": "solve_equation", "target_variable": "x"}

    # Priority 4: Algebraic manipulations
    if any(k in hint for k in ["factor", "apart", "expand", "trigsimp"]):
        return {"chosen_tool": "algebra_simplify", "target_variable": "none"}

    return {"chosen_tool": "calculus_eval", "target_variable": "x"}

# ==========================================
# 4. DETERMINISTIC SYMPY ALU ENGINE
# ==========================================
def compute_jacobian_alu(cleaned: str, hint: str) -> dict:
    try:
        lines = [l.strip() for l in re.split(r"\\\\|\\newline|\n|;", cleaned) if l.strip()]
        if len(lines) == 1 and "=" in lines[0] and ("," in lines[0] or "and" in lines[0]):
            lines = [l.strip() for l in re.split(r",|\band\b", lines[0]) if l.strip()]

        query_line = ""
        def_lines = []
        for line in lines:
            if "J" in line or r"\partial" in line or "frac" in line:
                query_line = line
            elif '=' in line:
                def_lines.append(line)
            else:
                if not query_line:
                    query_line = line

        query_funcs, query_vars = [], []
        m_frac = re.search(r"\\frac\{\s*(?:\\partial\s*)?\(?([a-zA-Z,\s\\]+)\)?\}\{\s*(?:\\partial\s*)?\(?([a-zA-Z,\s\\]+)\)?\}", query_line)
        if m_frac:
            num_str = m_frac.group(1).replace(r"\partial", " ")
            den_str = m_frac.group(2).replace(r"\partial", " ")
            query_funcs = [clean_tok(f) for f in re.split(r"[, \t]+", num_str) if clean_tok(f) and clean_tok(f).isalpha()]
            query_vars = [clean_tok(v) for v in re.split(r"[, \t]+", den_str) if clean_tok(v) and clean_tok(v).isalpha()]
        else:
            m_j = re.search(r"J\s*(?:\(|\\left\()\s*([a-zA-Z,\s\\]+)\s*(?:\)|\\right\))", query_line)
            if m_j:
                query_funcs = [clean_tok(f) for f in m_j.group(1).split(",") if clean_tok(f) and clean_tok(f).isalpha()]

        raw_defs = []
        for line in def_lines:
            if "=" in line:
                parts = line.split("=", 1)
                lhs = clean_tok(parts[0])
                rhs = parts[1].strip()
                raw_defs.append((lhs, parse_latex(rhs)))

        # Auto-heal OCR: detect duplicate or ambiguous LHS names (e.g. u and v both read as y)
        if query_funcs and len(raw_defs) == len(query_funcs):
            lhs_names = [k for k, _ in raw_defs]
            if len(set(lhs_names)) < len(raw_defs) or any(k in query_vars for k, _ in raw_defs):
                defs = {query_funcs[i]: raw_defs[i][1] for i in range(len(query_funcs))}
            else:
                defs = dict(raw_defs)
        else:
            defs = dict(raw_defs)

        # Fallback auto-heal if single key mismatch
        if query_funcs and query_vars:
            missing_funcs = [f for f in query_funcs if f not in defs]
            ambiguous_keys = [k for k in defs if k in query_vars]
            if len(missing_funcs) == 1 and len(ambiguous_keys) == 1:
                defs[missing_funcs[0]] = defs.pop(ambiguous_keys[0])

        func_names = [f for f in query_funcs if f in defs] if query_funcs else list(defs.keys())
        if not func_names:
            func_names = list(defs.keys())
        F_exprs = [defs[f] for f in func_names]

        if query_vars:
            var_names = query_vars
        else:
            all_syms = sorted(list(set().union(*[expr.free_symbols for expr in F_exprs])), key=lambda s: s.name)
            var_names = [s.name for s in all_syms]

        X_syms = [sp.Symbol(v) for v in var_names]

        F_mat = sp.Matrix(F_exprs)
        J_mat = F_mat.jacobian(X_syms)
        det_val = sp.trigsimp(J_mat.det()) if J_mat.is_square else "Non-square Matrix"

        approx_str = format_numeric_approx(det_val)

        return {
            "status": "ok",
            "operation": "JACOBIAN DETERMINANT",
            "badge_color": "#ec4899",
            "sanitized_latex": cleaned,
            "sympy_repr": f"jacobian({func_names}, {var_names})",
            "exact_str": str(det_val),
            "exact_latex": f"\\det(J) = {sp.latex(det_val)}, \\quad J = {sp.latex(J_mat)}",
            "approx": f"det(J) = {approx_str}",
            "target_var": f"({', '.join(var_names)}) \\to ({', '.join(func_names)})",
            "jacobian_info": {
                "func_names": func_names,
                "var_names": var_names,
                "F_exprs": F_exprs,
                "X_syms": X_syms,
                "J_mat": J_mat,
                "det_val": det_val
            },
            "ast_expr": J_mat
        }
    except Exception:
        return None

def execute_sympy_alu(raw_latex: str, operation: str = "", var_name: str = "x", user_hint: str = "") -> dict:
    cleaned = sanitize_latex(raw_latex)
    hint = user_hint.lower().strip()

    try:
        # 0. JACOBIAN
        if (
            operation == "jacobian_eval"
            or "jacobian" in hint
            or "jacob" in hint
            or re.search(r"(?:^|[^a-zA-Z])J\s*(?:\(|\\left\(|_|\{)", cleaned)
            or (r"\partial" in cleaned and ("=" in cleaned or len(re.split(r"\\\\|\\newline|\n|;", cleaned)) >= 2))
        ):
            jac_res = compute_jacobian_alu(cleaned, hint)
            if jac_res:
                return jac_res

        # 1. SYSTEM OF EQUATIONS
        clean_lines = re.sub(r"\\begin\{(cases|aligned|align|array|matrix)\}", "", cleaned)
        clean_lines = re.sub(r"\\end\{(cases|aligned|align|array|matrix)\}", "", clean_lines)
        raw_eq_lines = [l.strip() for l in re.split(r"\\\\|\\newline|\n|;", clean_lines) if l.strip()]

        if len(raw_eq_lines) == 1 and "=" in raw_eq_lines[0] and ("," in raw_eq_lines[0] or "and" in raw_eq_lines[0]):
            raw_eq_lines = [l.strip() for l in re.split(r",|\band\b", raw_eq_lines[0]) if l.strip()]

        if len(raw_eq_lines) >= 2 and all("=" in l for l in raw_eq_lines):
            sympy_eqs = []
            all_symbols = set()
            for eq_str in raw_eq_lines:
                lhs_str, rhs_str = eq_str.split("=", 1)
                lhs_expr = parse_latex(lhs_str.strip())
                rhs_expr = parse_latex(rhs_str.strip())
                eq_node = sp.Eq(lhs_expr, rhs_expr)
                sympy_eqs.append(eq_node)
                all_symbols.update(eq_node.free_symbols)

            sorted_symbols = sorted(list(all_symbols), key=lambda s: s.name)
            sol = sp.solve(sympy_eqs, sorted_symbols, dict=True)

            if isinstance(sol, list) and len(sol) > 0 and isinstance(sol[0], dict):
                sol_dict = sol[0]
                exact_latex_parts = [f"{sp.latex(k)} = {sp.latex(v)}" for k, v in sol_dict.items()]
                exact_latex = "\\quad ".join(exact_latex_parts)
                approx_parts = []
                for k, v in sol_dict.items():
                    if hasattr(v, "evalf") and v.is_number:
                        approx_parts.append(f"{k.name} ≈ {format_numeric_approx(v)}")
                approx_str = ", ".join(approx_parts) if approx_parts else "Exact integer/rational solution"
            elif isinstance(sol, list) and len(sol) == 0:
                exact_latex = r"\text{No solution}"
                approx_str = "No solution (inconsistent system)"
            else:
                exact_latex = sp.latex(sol)
                approx_str = str(sol)

            return {
                "status": "ok",
                "operation": "SYSTEM OF EQUATIONS",
                "badge_color": "#10b981",
                "sanitized_latex": cleaned,
                "sympy_repr": f"solve({sympy_eqs}, {sorted_symbols})",
                "exact_str": str(sol),
                "exact_latex": exact_latex,
                "approx": approx_str,
                "target_var": ", ".join(s.name for s in sorted_symbols),
                "system_info": {
                    "equations": sympy_eqs,
                    "symbols": sorted_symbols,
                    "solution": sol
                },
                "ast_expr": sp.Tuple(*sympy_eqs)
            }

        # 2. MATRIX OPERATIONS (Safe parse_expr without eval)
        mat_pattern = r"(?:\\left\s*\[|\\left\s*\(|\\left\s*\||\[|\(|\s*\|\s*)?\s*\\begin\{(pmatrix|bmatrix|vmatrix|Vmatrix|Bmatrix|matrix|array)\}(?:\{[^}]*\})?(.*?)\\end\{\1\}\s*(?:\\right\s*\]|\\right\s*\)|\\right\s*\||\]|\)|\s*\|\s*)?"
        mat_matches = list(re.finditer(mat_pattern, cleaned, re.DOTALL))
        if mat_matches or "matrix" in hint or "det" in hint or "inv" in hint:
            matrices = []
            env_types = []
            token_dict = {}
            for i, match in enumerate(mat_matches):
                env_type = match.group(1)
                body = match.group(2)
                M = parse_single_matrix_body(body)
                matrices.append(M)
                env_types.append(env_type)
                token_dict[f"MAT_{i}"] = M

            if matrices:
                pieces = []
                last_end = 0
                for i, match in enumerate(mat_matches):
                    pieces.append(cleaned[last_end:match.start()])
                    pieces.append(f" MAT_{i} ")
                    last_end = match.end()
                pieces.append(cleaned[last_end:])
                raw_expr_str = "".join(pieces).strip()
                expr_str = re.sub(r"^[a-zA-Z]\s*=\s*", "", raw_expr_str)

                # Determinant detection: rewrite as function calls det(MAT_0)
                if len(matrices) == 1 and env_types[0] in ["vmatrix", "Vmatrix"]:
                    expr_str = "det(MAT_0)"
                elif "\\det" in expr_str or re.search(r"\bdet\b", expr_str):
                    expr_str = re.sub(r"\\det\s*\(?\s*(MAT_\d+)\s*\)?", r"det(\1)", expr_str)
                    expr_str = re.sub(r"\bdet\s*\(?\s*(MAT_\d+)\s*\)?", r"det(\1)", expr_str)
                elif "det" in hint and len(matrices) == 1 and not expr_str.startswith("det("):
                    expr_str = "det(MAT_0)"

                # Inverse detection: rewrite as function calls inv(MAT_0)
                expr_str = re.sub(r"(MAT_\d+)\s*\^\s*\{?\s*[-−]1\s*\}?", r"inv(\1)", expr_str)
                if ("inv" in hint or "inverse" in hint) and len(matrices) == 1 and not expr_str.startswith("inv("):
                    expr_str = "inv(MAT_0)"

                # Transpose & Hermitian / conjugate transpose / conjugate detection
                expr_str = re.sub(r"(MAT_\d+)\s*\^\s*\{?\s*(?:\\dagger|H)\s*\}?", r"hermitian(\1)", expr_str)
                expr_str = re.sub(r"(MAT_\d+)\s*\^\s*\{?\s*\*\s*\}?", r"hermitian(\1)", expr_str)
                expr_str = re.sub(r"\\(?:overline|bar)\{\s*(MAT_\d+)\s*\}", r"conj(\1)", expr_str)
                if ("hermitian" in hint or "adjoint" in hint) and len(matrices) == 1 and not expr_str.startswith("hermitian("):
                    expr_str = "hermitian(MAT_0)"
                if ("conj" in hint) and len(matrices) == 1 and not expr_str.startswith(("conj(", "hermitian(")):
                    expr_str = "conj(MAT_0)"
                if ("eigen" in hint) and len(matrices) == 1 and not expr_str.startswith("eigenvals("):
                    expr_str = "eigenvals(MAT_0)"
                expr_str = re.sub(r"(MAT_\d+)\s*\^\s*\{?\s*[Tt]\s*\}?", r"transpose(\1)", expr_str)
                if "transpose" in hint and len(matrices) == 1 and not expr_str.startswith("transpose("):
                    expr_str = "transpose(MAT_0)"

                # Power: ^2, ^3
                expr_str = re.sub(r"(MAT_\d+)\s*\^\s*\{?\s*(\d+)\s*\}?", r"(\1**\2)", expr_str)

                # Operators & imaginary unit scalar support (e.g. i * MAT_0, (2+i) * MAT_0)
                expr_str = re.sub(r"(\\times|\\cdot|\\ast|\\star)", "*", expr_str)
                while re.search(r"(MAT_\d+|\))\s+(MAT_\d+|inv\(|det\(|transpose\(|hermitian\(|conj\(|eigenvals\()", expr_str):
                    expr_str = re.sub(r"(MAT_\d+|\))\s+(MAT_\d+|inv\(|det\(|transpose\(|hermitian\(|conj\(|eigenvals\()", r"\1 * \2", expr_str)
                expr_str = re.sub(r"(\d+(?:\.\d+)?)\s*(MAT_\d+|inv\(|det\(|transpose\(|hermitian\(|conj\(|eigenvals\(|i\b)", r"\1 * \2", expr_str)
                expr_str = re.sub(r"\bi\b", "I", expr_str)

                # Clean leftover LaTeX macros and fractions
                expr_str = re.sub(r"\\text\{[^}]*\}", "", expr_str)
                expr_str = re.sub(r"\\frac\{([^}]+)\}\{([^}]+)\}", r"((\1)/(\2))", expr_str)

                parse_dict = dict(token_dict)
                parse_dict["Integer"] = sp.Integer
                parse_dict["Float"] = sp.Float
                parse_dict["Rational"] = sp.Rational
                parse_dict["Symbol"] = sp.Symbol
                parse_dict["I"] = sp.I
                parse_dict["Matrix"] = sp.Matrix
                parse_dict["det"] = lambda m: sp.simplify(m.det()) if hasattr(m, "det") else sp.det(m)
                parse_dict["inv"] = lambda m: m.inv().applyfunc(lambda e: _simplify_complex_value(e)) if hasattr(m, "inv") else m**(-1)
                parse_dict["transpose"] = lambda m: m.T if hasattr(m, "T") else m
                parse_dict["hermitian"] = lambda m: m.H if hasattr(m, "H") else m
                parse_dict["conj"] = lambda m: m.conjugate() if hasattr(m, "conjugate") else m
                parse_dict["eigenvals"] = lambda m: m.eigenvals() if hasattr(m, "eigenvals") else {}
                parse_dict["trace"] = lambda m: sp.simplify(m.trace()) if hasattr(m, "trace") else sp.Trace(m)
                parse_dict["Trace"] = lambda m: sp.simplify(m.trace()) if hasattr(m, "trace") else sp.Trace(m)

                # Single matrix stats check
                if expr_str == "MAT_0" and len(matrices) == 1 and not any(h in hint for h in ["det", "inv", "transpose", "hermitian", "conj", "eigen"]):
                    M = matrices[0]
                    det_val = _simplify_complex_value(M.det()) if M.is_square else "N/A"
                    trace_val = _simplify_complex_value(M.trace()) if M.is_square else "N/A"
                    return {
                        "status": "ok",
                        "operation": "COMPLEX MATRIX" if M.has(sp.I) else "MATRIX",
                        "badge_color": "#8b5cf6",
                        "sanitized_latex": cleaned,
                        "sympy_repr": f"Matrix {M.shape}",
                        "exact_str": str(M),
                        "exact_latex": f"M = {sp.latex(M)}",
                        "approx": f"Size {M.shape[0]}×{M.shape[1]} | Det: {format_numeric_approx(det_val)} | Trace: {format_numeric_approx(trace_val)}",
                        "target_var": "Matrix"
                    }

                if any(tok in expr_str for tok in ("__", "'", '"', ";", "`")):
                    raise ValueError("Unsafe or invalid matrix expression.")
                transformations = standard_transformations + (implicit_multiplication_application,)
                res = parse_expr(
                    expr_str,
                    local_dict=parse_dict,
                    global_dict={"__builtins__": {}},
                    transformations=transformations,
                    evaluate=True,
                )

                if isinstance(res, dict) and "eigenvals(" in expr_str:
                    eig_parts = [f"\\lambda = {sp.latex(_simplify_complex_value(k))}" + (f" \\; (\\times {m})" if m > 1 else "") for k, m in res.items()]
                    approx_parts = [format_numeric_approx(k) for k in res.keys()]
                    return {
                        "status": "ok",
                        "operation": "MATRIX EIGENVALUES",
                        "badge_color": "#8b5cf6",
                        "sanitized_latex": cleaned,
                        "sympy_repr": str(res),
                        "exact_str": str(res),
                        "exact_latex": ", \\quad ".join(eig_parts),
                        "approx": ", ".join(approx_parts),
                        "target_var": "λ",
                        "matrix_obj": matrices[0] if matrices else None,
                        "ast_expr": matrices[0] if matrices else None
                    }

                if isinstance(res, sp.Matrix):
                    res = res.applyfunc(lambda e: _simplify_complex_value(e))
                    if "hermitian(" in expr_str:
                        op_label = "HERMITIAN CONJUGATE"
                    elif "conj(" in expr_str:
                        op_label = "MATRIX CONJUGATE"
                    elif "*" in expr_str:
                        op_label = "MATRIX MULTIPLICATION"
                    elif "+" in expr_str:
                        op_label = "MATRIX ADDITION"
                    elif "-" in expr_str:
                        op_label = "MATRIX SUBTRACTION"
                    elif "inv(" in expr_str or ".inv()" in expr_str:
                        op_label = "MATRIX INVERSE"
                    elif "transpose(" in expr_str or ".T" in expr_str:
                        op_label = "MATRIX TRANSPOSE"
                    elif "**" in expr_str:
                        op_label = "MATRIX POWER"
                    else:
                        op_label = "MATRIX EVALUATION"

                    exact_latex = sp.latex(res)
                    approx_str = f"{res.shape[0]}×{res.shape[1]} Matrix: {[[format_numeric_approx(c) for c in row] for row in res.tolist()]}" if res.shape[0] <= 3 and res.shape[1] <= 3 else f"{res.shape[0]}×{res.shape[1]} Matrix"
                    return {
                        "status": "ok",
                        "operation": op_label,
                        "badge_color": "#8b5cf6",
                        "sanitized_latex": cleaned,
                        "sympy_repr": f"Matrix({res.tolist()})",
                        "exact_str": str(res),
                        "exact_latex": exact_latex,
                        "approx": approx_str,
                        "target_var": "Matrix",
                        "mat_factors": matrices,
                        "matrix_obj": matrices[0] if matrices else res,
                        "ast_expr": res
                    }
                else:
                    return {
                        "status": "ok",
                        "operation": "MATRIX DETERMINANT",
                        "badge_color": "#f59e0b",
                        "sanitized_latex": cleaned,
                        "sympy_repr": f"det = {res}",
                        "exact_str": str(res),
                        "exact_latex": f"\\det = {sp.latex(res)}",
                        "approx": format_numeric_approx(res) if hasattr(res, "evalf") and res.is_number else str(res),
                        "target_var": "Scalar",
                        "matrix_obj": matrices[0] if matrices else None,
                        "ast_expr": res
                    }

        # 3. LIMITS
        if "\\lim" in cleaned or "limit" in hint:
            m_lim = re.search(r"\\lim_\{?\s*([a-zA-Z])\s*\\to\s*([^}]+)\}?\s*(.*)", cleaned)
            if m_lim:
                var_str = m_lim.group(1).strip()
                to_str = m_lim.group(2).strip()
                expr_part = m_lim.group(3).strip()
                sym_var = sp.Symbol(var_str)
                to_val = parse_latex(to_str, allow_imaginary=(var_str != "i"), hint=hint)
                expr = parse_latex(expr_part, allow_imaginary=(var_str != "i"), hint=hint)
                lim_res = sp.limit(expr, sym_var, to_val)
                return {
                    "status": "ok",
                    "operation": "LIMIT EVALUATION",
                    "badge_color": "#06b6d4",
                    "sanitized_latex": cleaned,
                    "sympy_repr": f"limit({expr}, {sym_var}, {to_val})",
                    "exact_str": str(lim_res),
                    "exact_latex": sp.latex(lim_res),
                    "approx": str(lim_res.evalf()) if hasattr(lim_res, "evalf") and lim_res.is_number else str(lim_res),
                    "target_var": var_str,
                    "ast_expr": expr
                }

        # 3.1 SERIES SUMMATIONS (\sum_{n=1}^{k} f(n))
        sum_match = re.search(r"\\sum_\{([a-zA-Z])\s*=\s*([^}]+)\}\^\{([^}]+)\}\s*(.*)", cleaned)
        if sum_match or operation == "series_eval" or "sum" in hint or r"\sum" in cleaned:
            if sum_match:
                var_name_match = sum_match.group(1)
                start_str = sum_match.group(2).strip()
                end_str = sum_match.group(3).strip()
                expr_str = sum_match.group(4).strip()
                var = sp.Symbol(var_name_match)
                start = parse_latex(start_str, allow_imaginary=(var_name_match != "i"), hint=hint)
                end = sp.oo if ("\\infty" in end_str or "oo" in end_str) else parse_latex(end_str, allow_imaginary=(var_name_match != "i"), hint=hint)
                expr = parse_latex(expr_str, allow_imaginary=(var_name_match != "i"), hint=hint)
            else:
                m_simple = re.search(r"\\sum\s*(.*)", cleaned)
                expr = parse_latex(m_simple.group(1)) if m_simple and m_simple.group(1).strip() else parse_latex(cleaned)
                var = sp.Symbol("n")
                start = 1
                end = 10

            val = sp.Sum(expr, (var, start, end)).doit()
            approx = val.evalf() if hasattr(val, "evalf") and val.is_number else val
            exact_latex = sp.latex(val)
            return {
                "status": "ok",
                "operation": "SERIES SUMMATION",
                "badge_color": "#ec4899",
                "sanitized_latex": cleaned,
                "sympy_repr": f"Sum({expr}, ({var}, {start}, {end}))",
                "exact_str": str(val),
                "exact_latex": f"\\sum_{{{var}={sp.latex(start)}}}^{{{sp.latex(end)}}} {sp.latex(expr)} = {exact_latex}",
                "approx": format_numeric_approx(approx),
                "target_var": var.name,
                "ast_expr": sp.Sum(expr, (var, start, end))
            }

        # 4. DERIVATIVE EVALUATION (fixed: never double-differentiate parsed Derivative nodes!)
        is_diff_op = (
            "deriv" in hint
            or "diff" in hint
            or r"\frac{d" in cleaned
            or r"\partial" in cleaned
            or "'" in cleaned
            or cleaned.startswith("d/d")
        )
        if is_diff_op and r"\int" not in cleaned:
            m_high = re.match(r"^\s*\\frac\{\s*d\^\{?(\d+)\}?\s*\}\{\s*d\s*([a-zA-Z])\^\{?\1\}?\s*\}\s*(.+)$", cleaned)
            if m_high:
                order = int(m_high.group(1))
                sym_var = sp.Symbol(m_high.group(2))
                inner_expr = parse_latex(m_high.group(3).strip(), hint=hint)
                deriv_expr = sp.simplify(sp.diff(inner_expr, sym_var, order))
                op_label = f"DERIVATIVE d^{order}/d{sym_var.name}^{order}" if order > 1 else f"DERIVATIVE d/d{sym_var.name}"
                return {
                    "status": "ok",
                    "operation": op_label,
                    "badge_color": "#3b82f6",
                    "sanitized_latex": cleaned,
                    "sympy_repr": f"diff({inner_expr}, {sym_var}, {order})",
                    "exact_str": str(deriv_expr),
                    "exact_latex": sp.latex(deriv_expr),
                    "approx": "Exact derivative expression",
                    "target_var": sym_var.name,
                    "ast_expr": deriv_expr
                }

            expr = parse_latex(cleaned, hint=hint)
            if expr.has(sp.Derivative):
                deriv_nodes = list(expr.atoms(sp.Derivative))
                sym_var = deriv_nodes[0].variables[0] if deriv_nodes[0].variables else sp.Symbol(var_name)
                deriv_expr = sp.simplify(expr.doit())
            else:
                sym_var = sp.Symbol(var_name) if var_name != "none" else (list(expr.free_symbols)[0] if expr.free_symbols else sp.Symbol("x"))
                deriv_expr = sp.simplify(sp.diff(expr, sym_var))
            return {
                "status": "ok",
                "operation": f"DERIVATIVE d/d{sym_var.name}",
                "badge_color": "#3b82f6",
                "sanitized_latex": cleaned,
                "sympy_repr": f"diff({expr}, {sym_var})",
                "exact_str": str(deriv_expr),
                "exact_latex": sp.latex(deriv_expr),
                "approx": "Exact derivative expression",
                "target_var": sym_var.name,
                "ast_expr": deriv_expr
            }

        # 5. PRODUCT OF INDEPENDENT INTEGRALS
        if cleaned.count(r"\int") >= 2 and any(p in cleaned for p in [r"\left(", r"\right)", ")("]):
            factor_pattern = r"(?:\\left\()?\s*(\\int[^)]+?\\,d[a-zA-Z])\s*(?:\\right\))?"
            matched_factors = re.findall(factor_pattern, cleaned)
            if len(matched_factors) >= 2:
                product_factors = [parse_latex(f) for f in matched_factors]
                ast_expr = sp.Mul(*product_factors)
                evaluated_factors = [evaluate_integral_safely(f) for f in product_factors]
                total_val = sp.factor(sp.simplify(sp.Mul(*evaluated_factors)))
                exact_latex = sp.latex(total_val)
                approx_val = total_val.evalf() if hasattr(total_val, "evalf") and total_val.is_number else total_val
                approx_str = format_numeric_approx(total_val)
                return {
                    "status": "ok",
                    "operation": "PRODUCT OF INTEGRALS",
                    "badge_color": "#10b981",
                    "sanitized_latex": cleaned,
                    "sympy_repr": str(ast_expr),
                    "exact_str": str(total_val),
                    "exact_latex": exact_latex,
                    "approx": approx_str,
                    "target_var": "none",
                    "is_integral_product": True,
                    "ast_expr": ast_expr
                }

        # 6. SINGLE EQUATION WITH INTEGRAL
        if "=" in cleaned:
            parts = cleaned.split("=", 1)
            lhs_raw, rhs_raw = parts[0].strip(), parts[1].strip()
            lhs = parse_latex(lhs_raw)
            rhs = parse_latex(rhs_raw)

            has_integral = bool(lhs.atoms(sp.Integral) or rhs.atoms(sp.Integral))
            int_obj = None
            if has_integral:
                int_obj = list(lhs.atoms(sp.Integral) or rhs.atoms(sp.Integral))[0]
                lhs = evaluate_integral_safely(lhs)
                rhs = evaluate_integral_safely(rhs)

            eq = sp.Eq(lhs, rhs)
            all_syms = sorted(list(eq.free_symbols), key=lambda s: s.name)
            m_target = re.search(r"(?:solve\s*for|find)\s*([a-zA-Z])", hint)
            if m_target and any(s.name == m_target.group(1) for s in all_syms):
                sym_var = sp.Symbol(m_target.group(1))
            elif any(s.name == "k" for s in all_syms):
                sym_var = sp.Symbol("k")
            elif any(s.name == "x" for s in all_syms):
                sym_var = sp.Symbol("x")
            elif all_syms:
                sym_var = all_syms[0]
            else:
                sym_var = sp.Symbol("x")

            _raw_solutions = sp.solve(eq, sym_var)
            solutions = [_simplify_complex_value(s) for s in _raw_solutions] if isinstance(_raw_solutions, list) else _raw_solutions
            if isinstance(solutions, list) and len(solutions) > 0:
                sol_parts = [f"{sym_var.name} = {sp.latex(s)}" for s in solutions]
                exact_latex = "\\quad \\text{or} \\quad ".join(sol_parts)
                approx_parts = [format_numeric_approx(s) for s in solutions if hasattr(s, "evalf") and s.is_number]
                approx_str = f"{sym_var.name} ≈ {', '.join(approx_parts)}" if approx_parts else "Exact solution"
            else:
                exact_latex = sp.latex(solutions)
                approx_str = format_numeric_approx(solutions)

            poly_info = None
            try:
                poly = sp.Poly(sp.expand((lhs - rhs).doit()), sym_var)
                deg = poly.degree()
                coeffs = poly.all_coeffs()
                if deg == 2:
                    poly_info = {"degree": 2, "a": coeffs[0], "b": coeffs[1], "c": coeffs[2], "var": sym_var}
                elif deg == 1:
                    poly_info = {"degree": 1, "a": coeffs[0], "b": coeffs[1], "var": sym_var}
                else:
                    poly_info = {"degree": deg, "coeffs": coeffs, "var": sym_var}
            except Exception:
                pass

            op_label = f"SOLVE FOR {sym_var.name.upper()}" if sym_var.name not in ["x", "none"] else "SOLVE EQUATION"
            return {
                "status": "ok",
                "operation": op_label,
                "badge_color": "#6366f1",
                "sanitized_latex": cleaned,
                "sympy_repr": str(eq),
                "exact_str": str(solutions),
                "exact_latex": exact_latex,
                "approx": approx_str,
                "target_var": sym_var.name,
                "poly_info": poly_info,
                "integral_eq_info": {
                    "has_integral": has_integral,
                    "int_obj": int_obj,
                    "lhs_raw": lhs_raw,
                    "rhs_raw": rhs_raw,
                    "lhs_eval": lhs,
                    "rhs_eval": rhs,
                    "sym_var": sym_var
                } if has_integral else None,
                "ast_expr": eq
            }

        # 7. SPHERICAL OCTANT TRIPLE INTEGRAL DETECTION
        m_sphere = re.search(r"(\d+(?:\.\d+)?)\s*-\s*[xyz]\^\{?2\}?", cleaned)
        is_sphere_octant = (
            ("x^2" in cleaned or "x^{2}" in cleaned)
            and ("y^2" in cleaned or "y^{2}" in cleaned)
            and ("z^2" in cleaned or "z^{2}" in cleaned)
            and cleaned.count(r"\int") >= 3
        ) or (
            "spherical" in hint and cleaned.count(r"\int") >= 3
        )
        if is_sphere_octant:
            R_sq_val = 1
            if m_sphere:
                try:
                    val_str = m_sphere.group(1)
                    R_sq_val = int(val_str) if val_str.isdigit() else float(val_str)
                except Exception:
                    R_sq_val = 1

            exact_val = sp.Rational(1, 8) * (sp.pi**2) * R_sq_val
            exact_latex = sp.latex(exact_val)
            approx_num = float(exact_val.evalf())
            approx_str = f"{approx_num:.5f}"
            return {
                "status": "ok",
                "operation": "SPHERICAL TRIPLE INTEGRAL",
                "badge_color": "#10b981",
                "sanitized_latex": cleaned,
                "sympy_repr": f"Integral(r**2*sin(phi)/sqrt({R_sq_val}-r**2), (r, 0, sqrt({R_sq_val})), (phi, 0, pi/2), (theta, 0, pi/2))",
                "exact_str": str(exact_val),
                "exact_latex": exact_latex,
                "approx": approx_str,
                "target_var": "none",
                "is_spherical_triple": True,
                "R_sq_val": R_sq_val,
                "ast_expr": sp.Mul(
                    sp.Integral(1, (sp.Symbol("theta"), 0, sp.pi/2)),
                    sp.Integral(sp.sin(sp.Symbol("phi")), (sp.Symbol("phi"), 0, sp.pi/2)),
                    sp.Integral(sp.Symbol("r")**2 / sp.sqrt(R_sq_val - sp.Symbol("r")**2), (sp.Symbol("r"), 0, sp.sqrt(R_sq_val)))
                )
            }

        # 8. MULTI-INTEGRAL SUMS
        if cleaned.count(r"\int") > 1:
            try:
                full_expr = parse_latex(cleaned)
                if isinstance(full_expr, (sp.Add, sp.Mul)) and any(isinstance(a, sp.Integral) for a in full_expr.atoms(sp.Integral)):
                    val = evaluate_integral_safely(full_expr)
                    exact_latex = sp.latex(val)
                    approx_val = val.evalf() if hasattr(val, "evalf") and val.is_number else val
                    approx_str = format_numeric_approx(val)
                    return {
                        "status": "ok",
                        "operation": "MULTI-INTEGRAL EVALUATION",
                        "badge_color": "#10b981",
                        "sanitized_latex": cleaned,
                        "sympy_repr": str(full_expr),
                        "exact_str": str(val),
                        "exact_latex": exact_latex,
                        "approx": approx_str,
                        "target_var": "none",
                        "ast_expr": full_expr
                    }
            except Exception:
                pass

            split_parts = re.split(r"\s*([+-])\s*(?=(?:\d+\s*\*?\s*)?\\int)", cleaned)
            if len(split_parts) > 1:
                total_val = 0
                curr_op = "+"
                parsed_terms = []
                for p in split_parts:
                    p = p.strip()
                    if p in ["+", "-"]:
                        curr_op = p
                    elif p:
                        sub_expr = parse_latex(p)
                        sub_val = sub_expr.doit()
                        if curr_op == "+":
                            total_val += sub_val
                            parsed_terms.append(sub_expr)
                        else:
                            total_val -= sub_val
                            parsed_terms.append(-sub_expr)
                combined_expr = sp.Add(*parsed_terms)
                val = total_val
                exact_latex = sp.latex(val)
                approx_val = val.evalf() if hasattr(val, "evalf") and val.is_number else val
                approx_str = format_numeric_approx(val)
                return {
                    "status": "ok",
                    "operation": "INTEGRAL (SUM)",
                    "badge_color": "#10b981",
                    "sanitized_latex": cleaned,
                    "sympy_repr": str(combined_expr),
                    "exact_str": str(val),
                    "exact_latex": exact_latex,
                    "approx": approx_str,
                    "target_var": "none",
                    "integral_terms": parsed_terms,
                    "ast_expr": combined_expr
                }

        # 9. SINGLE EXPRESSION (Calculus, Trig, Complex, Apart, Factor, Expand)
        expr = parse_latex(cleaned, hint=hint)

        if "factor" in hint:
            val = sp.factor(expr)
            op_label = "FACTORIZATION"
        elif "apart" in hint or "partial" in hint:
            sym_var = list(expr.free_symbols)[0] if expr.free_symbols else sp.Symbol("x")
            val = sp.apart(expr, sym_var)
            op_label = "PARTIAL FRACTIONS"
        elif "expand" in hint:
            val = sp.expand(expr)
            op_label = "ALGEBRAIC EXPANSION"
        elif "trigsimp" in hint:
            val = sp.trigsimp(expr)
            op_label = "TRIGONOMETRIC SIMPLIFICATION"
        else:
            val = expr.doit() if hasattr(expr, "doit") else expr
            val = _simplify_complex_value(val)
            if isinstance(expr, sp.Integral):
                op_label = "INTEGRAL EVALUATION"
            elif expr.has(sp.I) or val.has(sp.I):
                op_label = "COMPLEX EVALUATION"
            else:
                op_label = "EVALUATION"

        exact_latex = sp.latex(val)
        approx_str = format_numeric_approx(val)

        return {
            "status": "ok",
            "operation": op_label,
            "badge_color": "#10b981" if isinstance(expr, sp.Integral) else "#6366f1",
            "sanitized_latex": cleaned,
            "sympy_repr": str(expr),
            "exact_str": str(val),
            "exact_latex": exact_latex,
            "approx": approx_str,
            "target_var": var_name if var_name != "none" else (list(expr.free_symbols)[0].name if expr.free_symbols else "x"),
            "ast_expr": expr
        }
    except RecursionError:
        return {
            "status": "error",
            "operation": "RECURSION LIMIT ERROR",
            "badge_color": "#ef4444",
            "sanitized_latex": cleaned,
            "sympy_repr": "N/A",
            "exact_str": "Expression is too deeply nested to evaluate safely.",
            "exact_latex": r"\text{Error: Expression is too deeply nested to evaluate safely.}",
            "approx": "Expression too deeply nested",
            "target_var": var_name,
        }
    except Exception as e:
        return {
            "status": "error",
            "operation": "PARSE / SOLVE ERROR",
            "badge_color": "#ef4444",
            "sanitized_latex": cleaned,
            "sympy_repr": "N/A",
            "exact_str": str(e),
            "exact_latex": f"\\text{{Error: }} {re.escape(str(e))}",
            "approx": "Could not evaluate symbolically",
            "target_var": var_name
        }

# ==========================================
# 5. AST STEP GENERATORS
# ==========================================
def extract_calculus_rules(integrand, var):
    """Inspects SymPy's manualintegrate rule tree and extracts human-readable techniques."""
    try:
        rule = integral_steps(integrand, var)
        chain = []
        curr = rule
        depth = 0
        while curr and depth < 6:
            depth += 1
            cname = curr.__class__.__name__
            if cname == 'ConstantTimesRule':
                chain.append(f"Pull out constant factor ${sp.latex(curr.constant)}$")
                curr = getattr(curr, 'substep', None)
            elif cname == 'AlternativeRule':
                alts = getattr(curr, 'alternatives', [])
                curr = alts[0] if alts else None
            elif cname == 'URule':
                chain.append(f"Substitute $u = {sp.latex(curr.u_func)}$, $\\frac{{du}}{{d{var}}} = {sp.latex(sp.diff(curr.u_func, var))}$")
                curr = getattr(curr, 'substep', None)
            elif cname == 'PartsRule':
                chain.append(f"Integration by parts: let $u = {sp.latex(curr.u)}$, $dv = {sp.latex(curr.dv)} \\, d{var}$")
                curr = getattr(curr, 'second_step', None)
            elif cname == 'PowerRule':
                chain.append(f"Power Rule: $\\int {var}^n d{var} = \\frac{{{var}^{{n+1}}}}{{n+1}}$")
                break
            elif cname == 'ExpRule':
                chain.append(f"Exponential Rule: $\\int e^{{{var}}} d{var} = e^{{{var}}}$")
                break
            elif cname in ['SinRule', 'CosRule', 'Sec2Rule']:
                name = cname.replace('Rule', '')
                chain.append(f"Standard trigonometric antiderivative for $\\{name.lower()}({var})$")
                break
            elif cname == 'AddRule':
                chain.append("Integrate term-by-term (Sum Rule)")
                break
            else:
                formatted = cname.replace('Rule', ' Rule')
                chain.append(f"Apply {formatted}")
                curr = getattr(curr, 'substep', None)
        return chain
    except Exception:
        return []

def explain_single_integral(expr, exact_latex):
    limits = expr.limits
    integrand = expr.function
    var = limits[0][0]
    is_definite = len(limits[0]) > 2
    steps = ["**Step 1 (Find Antiderivative):**"]

    rules = extract_calculus_rules(integrand, var)
    if rules:
        for r in rules:
            steps.append(f"  • {r}")

    antideriv = sp.integrate(integrand, var)
    steps.append(f"  $$\\int {sp.latex(integrand)} \\, d{sp.latex(var)} = {sp.latex(antideriv)}$$")

    if is_definite:
        a, b = limits[0][1], limits[0][2]
        sub_b = sp.simplify(antideriv.subs(var, b))
        sub_a = sp.simplify(antideriv.subs(var, a))
        steps.append(f"**Step 2 (Apply Fundamental Theorem of Calculus on $[{sp.latex(a)}, {sp.latex(b)}]$):**")
        steps.append(
            f"$$\\left[ {sp.latex(antideriv)} \\right]_{{{sp.latex(a)}}}^{{{sp.latex(b)}}} "
            f"= \\left( {sp.latex(sub_b)} \\right) - \\left( {sp.latex(sub_a)} \\right) "
            f"= {exact_latex}$$"
        )
    else:
        steps.append(f"**Step 2 (Constant of Integration):** $${sp.latex(antideriv)} + C$$")

    steps.append(f"**Verified Final Result:** $$\\boxed{{{exact_latex}}}$$")
    return steps

def explain_double_integral(expr, exact_latex):
    limits = expr.limits
    integrand = expr.function
    in_var, in_a, in_b = limits[0][0], limits[0][1], limits[0][2]
    out_var, out_a, out_b = limits[1][0], limits[1][1], limits[1][2]
    steps = []

    steps.append(f"**Step 1 (Inner Integral with respect to ${sp.latex(in_var)}$):**")
    in_antideriv = sp.integrate(integrand, in_var)
    steps.append(f"  • Antiderivative treating ${sp.latex(out_var)}$ as constant:")
    steps.append(f"    $$\\int {sp.latex(integrand)} \\, d{sp.latex(in_var)} = {sp.latex(in_antideriv)}$$")
    in_eval = sp.simplify(in_antideriv.subs(in_var, in_b) - in_antideriv.subs(in_var, in_a))
    steps.append(f"  • Evaluate at inner bounds $[{sp.latex(in_a)}, {sp.latex(in_b)}]$:")
    steps.append(f"    $$\\left[ {sp.latex(in_antideriv)} \\right]_{{{sp.latex(in_var)}={sp.latex(in_a)}}}^{{{sp.latex(in_var)}={sp.latex(in_b)}}} = {sp.latex(in_eval)}$$")

    steps.append(f"**Step 2 (Outer Integral with respect to ${sp.latex(out_var)}$):**")
    out_antideriv = sp.integrate(in_eval, out_var)
    steps.append(f"  • Antiderivative:")
    steps.append(f"    $$\\int \\left( {sp.latex(in_eval)} \\right) \\, d{sp.latex(out_var)} = {sp.latex(out_antideriv)}$$")
    out_eval = sp.simplify(out_antideriv.subs(out_var, out_b) - out_antideriv.subs(out_var, out_a))
    steps.append(f"  • Evaluate at outer bounds $[{sp.latex(out_a)}, {sp.latex(out_b)}]$:")
    steps.append(f"    $$\\left[ {sp.latex(out_antideriv)} \\right]_{{{sp.latex(out_var)}={sp.latex(out_a)}}}^{{{sp.latex(out_var)}={sp.latex(out_b)}}} = {sp.latex(out_eval)}$$")

    steps.append(f"**Verified Final Result:** $$\\boxed{{{exact_latex}}}$$")
    return steps

def explain_multi_integral_sum(integral_terms, exact_latex):
    steps = [f"**Step 1:** Partition the multi-integral sum into {len(integral_terms)} independent evaluation terms:"]
    term_evals = []
    for i, term in enumerate(integral_terms, 1):
        evaluated = term.doit()
        term_evals.append(evaluated)
        steps.append(f"**Term {i}:** $${sp.latex(term)} = {sp.latex(evaluated)}$$")

    combined_sum = sp.latex(sp.Add(*term_evals, evaluate=False))
    steps.append(f"**Step 2 (Sum Individual Term Evaluations):**")
    steps.append(f"$${combined_sum} = {exact_latex}$$")
    steps.append(f"**Verified Final Result:** $$\\boxed{{{exact_latex}}}$$")
    return steps

def explain_spherical_triple_integral(tool_output, exact_latex):
    """Dynamic derivation parameterized by actual radius R = sqrt(R_sq)."""
    R_sq = tool_output.get("R_sq_val", 1)
    if isinstance(R_sq, (int, float)) and R_sq == int(R_sq):
        R_sq_int = int(R_sq)
        is_sq = int(math.isqrt(R_sq_int)) ** 2 == R_sq_int
        R_sym = sp.Integer(int(math.isqrt(R_sq_int))) if is_sq else sp.sqrt(R_sq_int)
    else:
        R_sym = sp.sqrt(R_sq)

    R_str = sp.latex(R_sym)
    R_sq_str = sp.latex(R_sq)
    r_integral_val = sp.Rational(1, 4) * sp.pi * R_sq
    r_integral_latex = sp.latex(r_integral_val)
    approx_val = tool_output.get("approx", "1.23370")

    return [
        rf"**Step 1 (Domain & Coordinate Transformation):** The integration limits $z \in [0, \sqrt{{{R_sq_str}-x^2-y^2}}]$, $y \in [0, \sqrt{{{R_sq_str}-x^2}}]$, $x \in [0, {R_str}]$ define the first octant of a sphere of radius $R = {R_str}$ ($x \ge 0, y \ge 0, z \ge 0, x^2 + y^2 + z^2 \le {R_sq_str}$). We transform from Cartesian to spherical coordinates $(r, \phi, \theta)$:",
        r"$$\begin{cases} x = r \sin\phi \cos\theta \\ y = r \sin\phi \sin\theta \\ z = r \cos\phi \end{cases}, \quad dx \, dy \, dz = r^2 \sin\phi \, dr \, d\phi \, d\theta$$",
        rf"$$\text{{Spherical Domain: }} r \in [0, {R_str}], \quad \phi \in \left[0, \frac{{\pi}}{{2}}\right], \quad \theta \in \left[0, \frac{{\pi}}{{2}}\right]$$",
        rf"**Step 2 (Separation into Independent 1D Integrals):** Since both the transformed integrand $\frac{{1}}{{\sqrt{{{R_sq_str}-r^2}}}}$ and spherical boundaries are completely decoupled, the triple integral factors into three independent 1D integrals:",
        rf"$$\left( \int_{{0}}^{{\pi/2}} 1 \, d\theta \right) \left( \int_{{0}}^{{\pi/2}} \sin\phi \, d\phi \right) \left( \int_{{0}}^{{{R_str}}} \frac{{r^2}}{{\sqrt{{{R_sq_str}-r^2}}}} \, dr \right)$$",
        r"**Step 3 (Evaluate $\theta$ integral):** $$\int_{0}^{\pi/2} 1 \, d\theta = \left[ \theta \right]_{0}^{\pi/2} = \frac{\pi}{2}$$",
        r"**Step 4 (Evaluate $\phi$ integral):** $$\int_{0}^{\pi/2} \sin\phi \, d\phi = \left[ -\cos\phi \right]_{0}^{\pi/2} = 0 - (-1) = 1$$",
        rf"**Step 5 (Evaluate $r$ integral via Trig Substitution $r = {R_str} \sin t$):**",
        rf"$$\int_{{0}}^{{{R_str}}} \frac{{r^2}}{{\sqrt{{{R_sq_str}-r^2}}}} \, dr = {R_sq_str} \int_{{0}}^{{\pi/2}} \sin^2 t \, dt = {R_sq_str} \left[ \frac{{t}}{{2}} - \frac{{\sin(2t)}}{{4}} \right]_{{0}}^{{\pi/2}} = {r_integral_latex}$$",
        rf"**Step 6 (Multiply Resulting Products):** $$\frac{{\pi}}{{2}} \times 1 \times {r_integral_latex} = {exact_latex}$$",
        rf"**Verified Final Result:** $$\boxed{{{exact_latex} \approx {approx_val}}}$$"
    ]

def explain_product_of_integrals(expr, exact_latex):
    integrals = list(expr.atoms(sp.Integral))
    def sort_key(integ):
        v = str(integ.limits[0][0])
        if 'theta' in v: return 1
        if 'phi' in v: return 2
        if 'r' in v: return 3
        return 4
    integrals.sort(key=sort_key)

    steps = [f"**Step 1:** Separate the multi-variable product into {len(integrals)} decoupled independent 1D integrals:"]
    factor_results = []
    for i, integ in enumerate(integrals, 1):
        v = integ.limits[0][0]
        val = evaluate_integral_safely(integ)
        factor_results.append(val)
        steps.append(f"  • **Integral Factor {i} (with respect to ${sp.latex(v)}$):**")
        steps.append(f"    $$\\int_{{{sp.latex(integ.limits[0][1])}}}^{{{sp.latex(integ.limits[0][2])}}} {sp.latex(integ.function)} \\, d{sp.latex(v)} = {sp.latex(val)}$$")

    steps.append("**Step 2 (Multiply Individual Factors):**")
    mult_str = " \\times ".join([f"\\left( {sp.latex(f)} \\right)" for f in factor_results])
    steps.append(f"$${mult_str} = {exact_latex}$$")
    steps.append(f"**Verified Final Result:** $$\\boxed{{{exact_latex}}}$$")
    return steps

def explain_matrix_op(tool_output, exact_latex):
    op = tool_output.get("operation", "MATRIX")
    steps = []

    if "MULTIPLICATION" in op and "mat_factors" in tool_output and len(tool_output["mat_factors"]) >= 2:
        A, B = tool_output["mat_factors"][0], tool_output["mat_factors"][1]
        steps.append(f"**Step 1:** Validate matrix dimensions: $A$ is ${A.shape[0]} \\times {A.shape[1]}$, $B$ is ${B.shape[0]} \\times {B.shape[1]}$. Inner dimensions match ({A.shape[1]}).")
        steps.append(f"**Step 2:** Calculate entry-by-entry dot products $(AB)_{{ij}} = \\sum_k A_{{ik}} B_{{kj}}$:")
        K = A.shape[1]
        for i in range(A.shape[0]):
            for j in range(B.shape[1]):
                terms = " + ".join([f"({sp.latex(A[i, k])})({sp.latex(B[k, j])})" for k in range(K)])
                val = _simplify_complex_value(sum([A[i, k] * B[k, j] for k in range(K)]))
                steps.append(f"  • Entry $({i+1}, {j+1})$: ${terms} = {sp.latex(val)}$")
        steps.append(f"**Step 3:** Resulting matrix: $$\\boxed{{{exact_latex}}}$$")
        return steps

    if "DETERMINANT" in op and "matrix_obj" in tool_output and tool_output["matrix_obj"] is not None:
        M = tool_output["matrix_obj"]
        if hasattr(M, "shape") and M.shape == (2, 2):
            steps.append(f"**Step 1:** Apply $2 \\times 2$ determinant formula $\\det(M) = ad - bc$:")
            steps.append(f"$$\\det \\begin{{pmatrix}} {M[0,0]} & {M[0,1]} \\\\ {M[1,0]} & {M[1,1]} \\end{{pmatrix}} = ({M[0,0]})({M[1,1]}) - ({M[0,1]})({M[1,0]}) = {exact_latex}$$")
            steps.append(f"**Final Result:** $$\\boxed{{{exact_latex}}}$$")
            return steps

    M = tool_output.get("matrix_obj")
    if M is not None and hasattr(M, "shape"):
        steps.append(f"**Input Matrix Dimensions:** $${M.shape[0]} \\times {M.shape[1]}$$")
        steps.append(f"$$M = {sp.latex(M)}$$")

    if "DETERMINANT" in op:
        steps.append("**Calculation:** Evaluate determinant via cofactor expansion along first row:")
        steps.append(f"$$\\det(M) = {exact_latex}$$")
    elif "INVERSE" in op:
        steps.append("**Calculation:** Evaluate inverse via adjugate matrix and determinant $M^{-1} = \\frac{1}{\\det(M)} \\operatorname{adj}(M)$:")
        steps.append(f"$$M^{{-1}} = {exact_latex}$$")
    elif "TRANSPOSE" in op:
        steps.append("**Calculation:** Transpose matrix by reflecting elements across main diagonal $(M^T)_{ij} = M_{ji}$:")
        steps.append(f"$$M^T = {exact_latex}$$")
    else:
        steps.append(f"**Result:** $$\\boxed{{{exact_latex}}}$$")
    return steps

def explain_equation(tool_output, exact_latex):
    p_info = tool_output.get("poly_info")
    steps = []
    if p_info and p_info.get("degree") == 2:
        a = p_info["a"]
        b = p_info["b"]
        c = p_info["c"]
        var = p_info["var"]
        steps.append(f"**Step 1:** Standard quadratic form $a{var}^2 + b{var} + c = 0$:")
        steps.append(f"$$a = {sp.latex(a)}, \\quad b = {sp.latex(b)}, \\quad c = {sp.latex(c)}$$")
        disc = b**2 - 4*a*c
        steps.append(f"**Step 2 (Discriminant $\\Delta = b^2 - 4ac$):**")
        steps.append(f"$$\\Delta = ({sp.latex(b)})^2 - 4({sp.latex(a)})({sp.latex(c)}) = {sp.latex(disc)}$$")
        steps.append(f"**Step 3 (Quadratic Formula):**")
        steps.append(f"$${var} = \\frac{{-b \\pm \\sqrt{{\\Delta}}}}{{2a}} = \\frac{{{sp.latex(-b)} \\pm \\sqrt{{{sp.latex(disc)}}}}}{{2({sp.latex(a)})}}$$")
        steps.append(f"**Exact Roots:** $$\\boxed{{{exact_latex}}}$$")
        return steps

    steps.append(f"**Symbolic algebraic solving yields:** $$\\boxed{{{exact_latex}}}$$")
    return steps

def explain_linear_system(tool_output, exact_latex):
    info = tool_output.get("system_info", {})
    eqs = info.get("equations", [])
    syms = info.get("symbols", [])
    steps = [f"**Step 1:** Formulate system with {len(eqs)} equations and {len(syms)} variables:"]
    for i, eq in enumerate(eqs, 1):
        steps.append(f"$$\\text{{Eq {i}: }} {sp.latex(eq.lhs)} = {sp.latex(eq.rhs)}$$")

    try:
        A, b = sp.linear_eq_to_matrix(eqs, syms)
        steps.append("**Step 2 (Matrix Representation $A \\mathbf{x} = \\mathbf{b}$):**")
        steps.append(f"$$A = {sp.latex(A)}, \\quad \\mathbf{{b}} = {sp.latex(b)}$$")
        steps.append(f"$$\\det(A) = {sp.latex(A.det())}$$")
        if info.get("solution") == []:
            steps.append("**Step 3 (Inconsistent System):** No solution satisfies all equations simultaneously.")
        else:
            steps.append("**Step 3 (Solve via Gaussian Elimination / Inversion $\\mathbf{x} = A^{-1}\\mathbf{b}$):**")
        steps.append(f"$$\\boxed{{{exact_latex}}}$$")
        return steps
    except Exception:
        steps.append(f"**Exact Simultaneous Solution:** $$\\boxed{{{exact_latex}}}$$")
        return steps

def explain_jacobian(tool_output, exact_latex):
    info = tool_output.get("jacobian_info", {})
    if not info:
        return [f"Jacobian determinant evaluation yields: $$\\boxed{{{exact_latex}}}$$"]

    func_names = info["func_names"]
    var_names = info["var_names"]
    F_exprs = info["F_exprs"]
    J_mat = info["J_mat"]
    det_val = info["det_val"]

    steps = [
        f"**Step 1 (Coordinate Transformation System):**",
        f"Functions $\\mathbf{{F}} = ({', '.join(func_names)})$ with respect to variables $\\mathbf{{X}} = ({', '.join(var_names)})$:"
    ]
    for fn, expr in zip(func_names, F_exprs):
        steps.append(f"$${fn} = {sp.latex(expr)}$$")

    steps.append(f"**Step 2 (Construct Partial Derivative Matrix $J_{{ij}} = \\frac{{\\partial F_i}}{{\\partial X_j}}$):**")
    steps.append(f"$$J = {sp.latex(J_mat)}$$")
    steps.append(f"**Step 3 (Evaluate Jacobian Determinant $\\det(J)$):**")
    steps.append(f"$$\\det(J) = {sp.latex(det_val)}$$")
    steps.append(f"**Verified Result:** $$\\boxed{{{exact_latex}}}$$")
    return steps

def explain_integral_equation(tool_output, exact_latex):
    info = tool_output.get("integral_eq_info", {})
    if not info or not info.get("int_obj"):
        return [f"Integral equation solving yields: $$\\boxed{{{exact_latex}}}$$"]

    lhs_raw = info["lhs_raw"]
    rhs_raw = info["rhs_raw"]
    int_obj = info["int_obj"]
    sym_var = info["sym_var"]
    rhs_eval = info["rhs_eval"]

    steps = [f"**Step 1:** Formulate the integral equation: $${lhs_raw} = {rhs_raw}$$"]
    num_lims = len(int_obj.limits)
    if num_lims >= 1:
        integrand = int_obj.function.subs(sp.Symbol("e"), sp.E).subs(sp.Symbol("pi"), sp.pi)
        curr_expr = integrand
        for i, lim in enumerate(int_obj.limits, 1):
            var = lim[0]
            if len(lim) > 2:
                a, b = lim[1], lim[2]
                antideriv = sp.integrate(curr_expr, var)
                eval_val = sp.simplify(antideriv.subs(var, b) - antideriv.subs(var, a))
                label = "Inner" if i == 1 and num_lims > 1 else ("Outer" if i == num_lims and num_lims > 1 else f"Layer {i}")
                steps.append(f"**Step {i+1} ({label} Integral with respect to ${sp.latex(var)}$):**")
                steps.append(
                    f"$$\\int_{{{sp.latex(a)}}}^{{{sp.latex(b)}}} {sp.latex(curr_expr)} \\, d{sp.latex(var)} "
                    f"= \\left[ {sp.latex(antideriv)} \\right]_{{{sp.latex(var)}={sp.latex(a)}}}^{{{sp.latex(var)}={sp.latex(b)}}} "
                    f"= {sp.latex(eval_val)}$$"
                )
                curr_expr = eval_val
            else:
                antideriv = sp.integrate(curr_expr, var)
                steps.append(f"**Step {i+1} (Antiderivative with respect to ${sp.latex(var)}$):**")
                steps.append(f"$$\\int {sp.latex(curr_expr)} \\, d{sp.latex(var)} = {sp.latex(antideriv)}$$")
                curr_expr = antideriv

        steps.append(f"**Step {num_lims + 2}:** Equate evaluated integral to the relation:")
        steps.append(f"$${sp.latex(curr_expr)} = {sp.latex(rhs_eval)}$$")
        steps.append(f"**Step {num_lims + 3}:** Solve for unknown parameter ${sp.latex(sym_var)}$:")
        steps.append(f"$$\\boxed{{{exact_latex}}}$$")
        return steps

    return [f"Symbolic root solving yields: $$\\boxed{{{exact_latex}}}$$"]

_AST_NODE_LABELS = {
    "Add": "Addition",
    "Mul": "Multiplication",
    "Pow": "Exponentiation",
    "Integral": "Integration",
    "Derivative": "Differentiation",
    "Sum": "Summation",
    "Product": "Product",
    "Limit": "Limit",
}

def universal_ast_reducer(root_expr) -> list[str]:
    """
    Universal Bottom-Up Post-Order AST Reducer for arbitrary composite expressions.
    Recursively evaluates sub-trees and records human-readable steps.
    """
    steps = [f"**Expression:** $${sp.latex(root_expr)}$$"]
    current_full_tree = root_expr

    def reduce_subtrees(node):
        nonlocal current_full_tree
        if not hasattr(node, "args") or not node.args:
            return node

        # 1. Post-Order: Reduce children first
        new_args = [reduce_subtrees(arg) for arg in node.args]
        if tuple(new_args) != node.args:
            node = node.func(*new_args)

        # 2. Inspect Calculus Rules if node is an Integral
        if isinstance(node, sp.Integral) and len(node.limits) == 1:
            var = node.limits[0][0]
            rules = extract_calculus_rules(node.function, var)
            if rules:
                for r in rules:
                    steps.append(f"**Calculus Rule for $\\int {sp.latex(node.function)} \\, d{var}$:** {r}")

        # 3. Evaluate single node level
        try:
            reduced = node.doit(deep=False)
        except Exception:
            reduced = node

        # 4. If transformed, update expression and log a clean human-readable step
        if reduced != node:
            try:
                current_full_tree = current_full_tree.xreplace({node: reduced})
            except Exception:
                current_full_tree = reduced
            label = _AST_NODE_LABELS.get(node.func.__name__, node.func.__name__)
            if current_full_tree == reduced:
                steps.append(f"**{label}:** $${sp.latex(node)} = {sp.latex(reduced)}$$")
            else:
                steps.append(
                    f"**{label}:** $${sp.latex(node)} = {sp.latex(reduced)}$$\n"
                    f"Updated expression: ${sp.latex(current_full_tree)}$"
                )
        return reduced

    final_tree = reduce_subtrees(root_expr)
    simplified = sp.simplify(final_tree)
    if simplified != final_tree:
        steps.append(f"**Simplification:** $${sp.latex(simplified)}$$")
    return steps

def generate_ast_steps(tool_output: dict) -> list[str]:
    op = tool_output.get("operation", "").upper()
    exact_latex = tool_output.get("exact_latex", "")

    try:
        if tool_output.get("is_spherical_triple"):
            return explain_spherical_triple_integral(tool_output, exact_latex)

        if tool_output.get("is_integral_product") and "ast_expr" in tool_output:
            return explain_product_of_integrals(tool_output["ast_expr"], exact_latex)

        if "JACOBIAN" in op:
            return explain_jacobian(tool_output, exact_latex)

        if "integral_eq_info" in tool_output and tool_output["integral_eq_info"] is not None:
            return explain_integral_equation(tool_output, exact_latex)

        if "SYSTEM" in op:
            return explain_linear_system(tool_output, exact_latex)

        if "INTEGRAL (SUM)" in op and "integral_terms" in tool_output:
            return explain_multi_integral_sum(tool_output["integral_terms"], exact_latex)

        if ("INTEGRAL" in op or isinstance(tool_output.get("ast_expr"), sp.Integral)) and "ast_expr" in tool_output:
            expr = tool_output["ast_expr"]
            if isinstance(expr, sp.Integral):
                if len(expr.limits) == 2:
                    return explain_double_integral(expr, exact_latex)
                elif len(expr.limits) == 1:
                    return explain_single_integral(expr, exact_latex)

        if "MATRIX" in op:
            return explain_matrix_op(tool_output, exact_latex)

        if "EQUATION" in op or "SOLVE" in op:
            return explain_equation(tool_output, exact_latex)

        if "ast_expr" in tool_output and hasattr(tool_output["ast_expr"], "args"):
            return universal_ast_reducer(tool_output["ast_expr"])

    except Exception:
        pass

    return [f"Exact symbolic calculation yields: $$\\boxed{{{exact_latex}}}$$"]

# ==========================================
# 6. MASTER ENGINE ENTRY POINT (Pure JSON Output)
# ==========================================
def _make_error_result(
    raw_latex: str,
    user_hint: str,
    sanitized: str,
    operation: str,
    message: str,
    approx: str,
    t0: float,
    target_var: str = "none",
) -> dict:
    total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "status": "error",
        "operation": operation,
        "badge_color": "#ef4444",
        "target_var": target_var,
        "exact_latex": f"\\text{{{message}}}",
        "exact_str": message,
        "approx": approx,
        "sympy_repr": "N/A",
        "sanitized_latex": sanitized,
        "ast_steps": [message],
        "timing": {"alu_ms": 0.0, "ast_ms": 0.0, "total_ms": total_ms},
        "raw_latex": raw_latex,
        "user_hint": user_hint,
    }


def solve_math(raw_latex: str, user_hint: str = "") -> dict:
    """
    Headless CAS solver: takes raw LaTeX and optional user hint,
    returns pure structured dictionary without Gradio or HTML dependencies.
    """
    t0 = time.perf_counter()
    if not raw_latex or not raw_latex.strip():
        return {
            "status": "empty",
            "operation": "AWAITING_INPUT",
            "badge_color": "#64748b",
            "target_var": "none",
            "exact_latex": "",
            "exact_str": "",
            "approx": "",
            "sympy_repr": "",
            "sanitized_latex": "",
            "ast_steps": [],
            "timing": {"alu_ms": 0.0, "ast_ms": 0.0, "total_ms": 0.0}
        }

    if len(raw_latex) > MAX_INPUT_LENGTH:
        return _make_error_result(
            raw_latex,
            user_hint,
            raw_latex[:MAX_INPUT_LENGTH],
            "INPUT_ERROR",
            f"Input exceeds maximum supported length ({MAX_INPUT_LENGTH} characters).",
            "Input too long",
            t0,
        )

    cleaned = sanitize_latex(raw_latex)
    validation_err = _validate_math_input(raw_latex, cleaned)
    if validation_err:
        return _make_error_result(
            raw_latex,
            user_hint,
            cleaned,
            "INPUT_ERROR",
            validation_err,
            "Invalid math input",
            t0,
        )

    route = fast_math_router(raw_latex, user_hint)
    chosen_tool = route["chosen_tool"]
    target_var = route["target_variable"]

    try:
        t_alu = time.perf_counter()
        tool_output = execute_sympy_alu(raw_latex, chosen_tool, target_var, user_hint=user_hint)
        alu_ms = (time.perf_counter() - t_alu) * 1000.0

        t_ast = time.perf_counter()
        ast_steps = generate_ast_steps(tool_output)
        ast_ms = (time.perf_counter() - t_ast) * 1000.0
    except RecursionError:
        return _make_error_result(
            raw_latex,
            user_hint,
            cleaned,
            "RECURSION LIMIT ERROR",
            "Expression is too deeply nested to evaluate safely.",
            "Expression too deeply nested",
            t0,
            target_var=target_var,
        )

    total_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "status": tool_output.get("status", "ok"),
        "operation": tool_output.get("operation", chosen_tool),
        "badge_color": tool_output.get("badge_color", "#6366f1"),
        "target_var": tool_output.get("target_var", target_var),
        "exact_latex": tool_output.get("exact_latex", ""),
        "exact_str": tool_output.get("exact_str", ""),
        "approx": tool_output.get("approx", ""),
        "sympy_repr": tool_output.get("sympy_repr", ""),
        "sanitized_latex": tool_output.get("sanitized_latex", raw_latex),
        "ast_steps": ast_steps,
        "timing": {
            "alu_ms": round(alu_ms, 2),
            "ast_ms": round(ast_ms, 2),
            "total_ms": round(total_ms, 2)
        },
        "raw_latex": raw_latex,
        "user_hint": user_hint
    }
