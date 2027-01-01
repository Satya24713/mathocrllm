"""InfiniteMath FastAPI backend (100% offline inference + model downloader)."""

from __future__ import annotations

import asyncio
import base64
import ctypes
import io
import json
import subprocess
import sys
import time
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel

import math_engine as me
import model_catalog as mc
import paths
from llama_runtime import LlamaServerError, is_llama_available, llama_runtime


@asynccontextmanager
async def lifespan(_app: FastAPI):
    paths.get_models_dir(ensure=True)
    try:
        yield
    finally:
        llama_runtime.stop()


app = FastAPI(title="InfiniteMath API", version=paths.APP_VERSION, lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"^https?://(127\.0\.0\.1|localhost)(:\d+)?$",
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type"],
)

MAX_IMAGE_B64_BYTES = 20 * 1024 * 1024
MAX_IMAGE_RAW_BYTES = 15 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000
MAX_LATEX_LENGTH = 4000


class RecognizeRequest(BaseModel):
    image: str  # Base64 data URL or raw base64 string
    engine: str = ""  # Empty => active configured engine (default: texteller)


class SolveRequest(BaseModel):
    latex: str
    hint: str = ""


class RepairRequest(BaseModel):
    latex: str
    hint: str = ""
    error: str = ""
    image: str = ""  # Optional base64 PNG crop for vision-guided proofreading


class ModelDownloadRequest(BaseModel):
    model_id: str


class SetActiveModelRequest(BaseModel):
    model_id: str


class ConfigUpdateRequest(BaseModel):
    gpu_layers: int | None = None
    model_urls: dict[str, dict[str, str]] | None = None


def _decode_image(b64_str: str) -> Image.Image:
    if "," in b64_str:
        b64_str = b64_str.split(",", 1)[1]
    if len(b64_str) > MAX_IMAGE_B64_BYTES:
        raise HTTPException(status_code=400, detail="Image payload exceeds maximum allowed size (20 MB encoded).")
    raw_bytes = base64.b64decode(b64_str)
    if len(raw_bytes) > MAX_IMAGE_RAW_BYTES:
        raise HTTPException(status_code=400, detail="Image payload exceeds maximum allowed size (15 MB decoded).")
    with Image.open(io.BytesIO(raw_bytes)) as opened:
        w, h = opened.size
        if w * h > MAX_IMAGE_PIXELS:
            raise HTTPException(
                status_code=400,
                detail=f"Image dimensions ({w}x{h}) exceed maximum allowed pixel count ({MAX_IMAGE_PIXELS:,}).",
            )
        return opened.convert("RGB")


_cached_system_specs: dict[str, Any] | None = None


def _detect_ram_gb() -> float:
    if sys.platform != "win32":
        return 0.0

    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    try:
        mem = MEMORYSTATUSEX()
        mem.dwLength = ctypes.sizeof(mem)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem))
        return round(mem.ullTotalPhys / (1024**3), 1)
    except Exception:
        return 0.0


def _detect_gpu() -> tuple[str, float, bool]:
    # 1. Try nvidia-smi first for exact dedicated VRAM (no console flash)
    try:
        flags = 0x08000000 if sys.platform == "win32" else 0
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            creationflags=flags,
            timeout=2,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        if out:
            first = out.splitlines()[0]
            parts = [p.strip() for p in first.split(",")]
            if len(parts) >= 2:
                vram_gb = round(float(parts[1]) / 1024.0, 1)
                return parts[0], vram_gb, vram_gb >= 1.5
    except Exception:
        pass

    # 2. Fallback to Windows display adapter registry (64-bit VRAM bytes)
    if sys.platform == "win32":
        try:
            import winreg

            best_name, best_vram = "", 0.0
            base = r"SYSTEM\ControlSet001\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, base) as root:
                for i in range(16):
                    try:
                        sub = winreg.EnumKey(root, i)
                    except OSError:
                        break
                    if not sub.isdigit():
                        continue
                    try:
                        with winreg.OpenKey(root, sub) as key:
                            name, _ = winreg.QueryValueEx(key, "DriverDesc")
                            vram_bytes = 0
                            for vkey in ("HardwareInformation.qwMemorySize", "HardwareInformation.MemorySize"):
                                try:
                                    val, _ = winreg.QueryValueEx(key, vkey)
                                    if isinstance(val, int):
                                        vram_bytes = val
                                        break
                                    if isinstance(val, (bytes, bytearray)):
                                        vram_bytes = int.from_bytes(val, "little")
                                        break
                                except OSError:
                                    pass
                            vram_gb = round(vram_bytes / (1024**3), 1)
                            if vram_gb > best_vram or (not best_name and name):
                                best_name, best_vram = str(name), vram_gb
                    except OSError:
                        pass
            if best_name:
                is_dedicated = best_vram >= 2.0 and not any(
                    ig in best_name.lower() for ig in ("intel(r) uhd", "intel(r) hd", "iris", "basic display")
                )
                return best_name, best_vram, is_dedicated
        except Exception:
            pass

    return "CPU only", 0.0, False


def _get_system_specs() -> dict[str, Any]:
    global _cached_system_specs
    if _cached_system_specs is not None:
        return _cached_system_specs

    ram_gb = _detect_ram_gb()
    gpu_name, vram_gb, is_dedicated = _detect_gpu()

    if is_dedicated and vram_gb >= 1.0:
        gpu_part = f"{gpu_name} ({vram_gb:.1f} GB VRAM)"
    elif gpu_name and gpu_name != "CPU only":
        gpu_part = f"{gpu_name} (Integrated)"
    else:
        gpu_part = "Integrated / CPU"

    ram_part = f"{ram_gb:.1f} GB RAM" if ram_gb > 0 else "RAM detected"
    summary = f"{ram_part} · {gpu_part}"

    if (ram_gb >= 14.0 and vram_gb >= 3.5 and is_dedicated) or ram_gb >= 24.0:
        tier = "high"
        suggested_id = "texteller"
        headline = "Ready for every offline model"
        advice = (
            "Your laptop can run every offline model smoothly. "
            "TexTeller 3.0 is recommended for math equations; add Qwen3.5 0.8B Vision "
            "for labeled shapes/diagrams or GLM-OCR Vision for dense formulas."
        )
    elif ram_gb >= 12.0 or (is_dedicated and vram_gb >= 2.0):
        tier = "balanced"
        suggested_id = "texteller"
        headline = "Best match: TexTeller 3.0"
        advice = (
            "Start with TexTeller 3.0 for fast daily solving without stressing memory. "
            "Add Qwen Math Repair only if you occasionally want messy reads cleaned up."
        )
    else:
        tier = "light"
        suggested_id = "texteller"
        headline = "Recommended: TexTeller 3.0 (lightweight)"
        advice = (
            "TexTeller 3.0 fits your laptop best — it runs fast on CPU with low memory. "
            "Skip the larger optional models unless you need extra accuracy."
        )

    _cached_system_specs = {
        "total_ram_gb": ram_gb,
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "is_dedicated_gpu": is_dedicated,
        "tier": tier,
        "suggested_model_id": suggested_id,
        "summary": summary,
        "headline": headline,
        "advice": advice,
    }
    return _cached_system_specs


def _estimate_model_compat(model_id: str, specs: dict[str, Any]) -> dict[str, Any]:
    ram_gb = float(specs.get("total_ram_gb") or 0.0)
    vram_gb = float(specs.get("vram_gb") or 0.0)
    is_gpu = bool(specs.get("is_dedicated_gpu"))

    if model_id == "texteller":
        return {
            "can_run": ram_gb == 0.0 or ram_gb >= 4.0,
            "level": "ok" if (ram_gb == 0.0 or ram_gb >= 6.0) else "warn",
            "speed": "Fast" if (ram_gb == 0.0 or ram_gb >= 6.0) else "Moderate",
        }
    if model_id == "qwen_repair":
        if is_gpu and vram_gb >= 2.0 and ram_gb >= 8.0:
            return {"can_run": True, "level": "ok", "speed": "Fast (GPU)"}
        if ram_gb >= 12.0:
            return {"can_run": True, "level": "ok", "speed": "Moderate (CPU)"}
        if ram_gb >= 8.0:
            return {"can_run": True, "level": "warn", "speed": "Slow (CPU)"}
        return {"can_run": False, "level": "no", "speed": "Needs more RAM"}
    if model_id == "glm_ocr":
        if is_gpu and vram_gb >= 3.5 and ram_gb >= 10.0:
            return {"can_run": True, "level": "ok", "speed": "Fast (GPU)"}
        if ram_gb >= 14.0:
            return {"can_run": True, "level": "ok", "speed": "Moderate (CPU)"}
        if ram_gb >= 8.0:
            return {"can_run": True, "level": "warn", "speed": "Slow (CPU)"}
        return {"can_run": False, "level": "no", "speed": "Needs more RAM"}
    if model_id == "qwen35_vl":
        if is_gpu and vram_gb >= 2.0 and ram_gb >= 6.0:
            return {"can_run": True, "level": "ok", "speed": "Fast (GPU)"}
        if ram_gb >= 8.0:
            return {"can_run": True, "level": "ok", "speed": "Moderate (CPU)"}
        if ram_gb >= 6.0:
            return {"can_run": True, "level": "warn", "speed": "Slow (CPU)"}
        return {"can_run": False, "level": "no", "speed": "Needs more RAM"}
    return {"can_run": True, "level": "ok", "speed": "Normal"}


def _build_models_status() -> dict[str, Any]:
    cfg = mc.load_config()
    active_engine = str(cfg.get("active_engine", "texteller"))
    llama_ok = is_llama_available()
    running_llama = llama_runtime.running_model_key
    dl = mc.downloader.get_progress()
    specs = _get_system_specs()

    models_list: list[dict[str, Any]] = []
    any_ocr_installed = False

    for model_id, spec in mc.MODEL_SPECS.items():
        installed = mc.is_model_installed(model_id)
        installed_bytes = mc.get_installed_bytes(model_id) if installed else 0
        is_downloading_this = dl.get("status") == "downloading" and dl.get("model_id") == model_id
        is_active = spec.role == "ocr" and active_engine == model_id and installed
        can_activate = (
            spec.role == "ocr"
            and installed
            and (not spec.requires_llama or llama_ok)
        )

        if spec.role == "ocr" and installed and (not spec.requires_llama or llama_ok):
            any_ocr_installed = True

        if is_downloading_this:
            status = "downloading"
        elif is_active:
            status = "active"
        elif installed:
            status = "ready"
        else:
            status = "not_installed"

        models_list.append(
            {
                "id": spec.id,
                "name": spec.name,
                "role": spec.role,
                "recommended": spec.recommended,
                "requires_llama": spec.requires_llama,
                "llama_missing": spec.requires_llama and not llama_ok,
                "format_label": spec.format_label,
                "description": spec.description,
                "ram_note": spec.ram_note,
                "repo_id": spec.repo_id,
                "hf_url": spec.hf_url,
                "total_size_bytes": spec.total_size_bytes,
                "installed": installed,
                "installed_bytes": installed_bytes,
                "active": is_active,
                "can_activate": can_activate,
                "running": running_llama == model_id,
                "status": status,
                "compat": _estimate_model_compat(model_id, specs),
                "files": [
                    {
                        "filename": f.filename,
                        "expected_bytes": f.expected_bytes,
                        "url": mc.resolve_file_url(spec.id, f),
                    }
                    for f in spec.files
                ],
            }
        )

    active_spec = mc.MODEL_SPECS.get(active_engine)
    active_ready = (
        active_spec is not None
        and mc.is_model_installed(active_engine)
        and (not active_spec.requires_llama or llama_ok)
    )
    texteller_loaded = me.is_texteller_loaded()
    active_model_loaded = (
        texteller_loaded if active_engine == "texteller" else (running_llama == active_engine)
    )

    return {
        "models_dir": str(paths.get_models_dir(ensure=False)),
        "active_engine": active_engine,
        "llama_available": llama_ok,
        "llama_exe_path": str(paths.get_llama_server_exe()),
        "running_llama_model": running_llama,
        "texteller_loaded": texteller_loaded,
        "active_model_loaded": active_model_loaded,
        "any_ocr_installed": any_ocr_installed,
        "ready": active_ready or any_ocr_installed,
        "download": dl,
        "system_specs": _get_system_specs(),
        "models": models_list,
    }


@app.post("/api/recognize")
def api_recognize(req: RecognizeRequest):
    if not req.image or not req.image.strip():
        raise HTTPException(status_code=400, detail="Image payload is empty")

    try:
        img = _decode_image(req.image)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Image decode failed: {e}")

    chosen_engine = req.engine.strip() or mc.get_active_engine()
    t0 = time.perf_counter()
    try:
        raw_latex, engine_label, reasoning = me.recognize_with_engine_ex(img, chosen_engine)
    except me.ModelNotInstalledError as e:
        return {
            "status": "model_not_installed",
            "model_id": e.model_id,
            "latex": "",
            "engine_label": chosen_engine,
            "ocr_ms": 0.0,
            "error": str(e),
        }
    except LlamaServerError as e:
        return {
            "status": "llama_missing" if "not found" in str(e).lower() else "error",
            "latex": "",
            "engine_label": chosen_engine,
            "ocr_ms": 0.0,
            "error": str(e),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"OCR error ({chosen_engine}): {e}")

    ocr_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    clean_latex = me.sanitize_latex(raw_latex)

    payload: dict[str, Any] = {
        "status": "ok",
        "latex": clean_latex,
        "raw_latex": raw_latex,
        "engine_label": engine_label,
        "ocr_ms": ocr_ms,
    }
    if reasoning:
        payload["reasoning"] = reasoning
    return payload


@app.post("/api/solve")
def api_solve(req: SolveRequest):
    if len(req.latex) > MAX_LATEX_LENGTH:
        raise HTTPException(
            status_code=400,
            detail=f"LaTeX input exceeds maximum length of {MAX_LATEX_LENGTH} characters.",
        )
    return me.solve_math(req.latex, user_hint=req.hint)


@app.post("/api/repair-qwen")
def api_repair_qwen(req: RepairRequest):
    if len(req.latex) > MAX_LATEX_LENGTH:
        raise HTTPException(
            status_code=400,
            detail=f"LaTeX input exceeds maximum length of {MAX_LATEX_LENGTH} characters.",
        )
    if not req.latex or not req.latex.strip():
        return {
            "status": "empty",
            "repaired_latex": "",
            "solver_result": me.solve_math("", user_hint=req.hint),
        }

    img = None
    if req.image and req.image.strip():
        try:
            img = _decode_image(req.image)
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Image decode failed: {e}")

    t0_repair = time.perf_counter()
    repaired, status, error, repaired_by = me.repair_latex_with_qwen(
        req.latex,
        parser_error=req.error,
        image=img,
    )
    repair_ms = round((time.perf_counter() - t0_repair) * 1000.0, 1)
    solver_res = me.solve_math(repaired, user_hint=req.hint)
    payload: dict[str, Any] = {
        "status": status,
        "repaired_latex": repaired,
        "repaired_by": repaired_by,
        "repair_ms": repair_ms,
        "changed": repaired.strip() != req.latex.strip(),
        "solver_result": solver_res,
    }
    if error:
        payload["error"] = error
    return payload


@app.get("/api/models/status")
def api_models_status():
    return _build_models_status()


@app.get("/api/system-specs")
def api_system_specs():
    return _get_system_specs()


@app.post("/api/models/download")
def api_models_download(req: ModelDownloadRequest):
    if req.model_id not in mc.MODEL_SPECS:
        raise HTTPException(status_code=404, detail=f"Unknown model_id: {req.model_id}")
    try:
        state = mc.downloader.start(req.model_id)
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e))
    return {"status": "started", "download": state}


@app.post("/api/models/download/cancel")
def api_models_download_cancel():
    return {"status": "cancelling", "download": mc.downloader.cancel()}


@app.get("/api/models/download-progress")
async def api_models_download_progress(stream: int = Query(default=0)):
    if not stream:
        return mc.downloader.get_progress()

    async def event_gen():
        while True:
            state = mc.downloader.get_progress()
            yield f"data: {json.dumps(state)}\n\n"
            if state.get("status") != "downloading":
                break
            await asyncio.sleep(0.25)

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/models/active")
def api_models_set_active(req: SetActiveModelRequest):
    spec = mc.MODEL_SPECS.get(req.model_id)
    if spec is None:
        raise HTTPException(status_code=404, detail=f"Unknown model_id: {req.model_id}")
    if spec.role != "ocr":
        raise HTTPException(status_code=400, detail="Only OCR models can be set as the active recognition engine.")
    if not mc.is_model_installed(req.model_id):
        raise HTTPException(status_code=400, detail=f"{spec.name} is not downloaded yet.")
    if spec.requires_llama and not is_llama_available():
        raise HTTPException(status_code=400, detail="llama-server.exe is missing from bin\\llama\\.")

    # Release llama-server when switching back to in-process ONNX to save RAM
    if not spec.requires_llama and llama_runtime.running_model_key in ("glm_ocr", "qwen35_vl"):
        llama_runtime.stop()

    mc.save_config({"active_engine": req.model_id})
    return _build_models_status()


@app.delete("/api/models/{model_id}")
def api_models_delete(model_id: str):
    if model_id not in mc.MODEL_SPECS:
        raise HTTPException(status_code=404, detail=f"Unknown model_id: {model_id}")

    dl = mc.downloader.get_progress()
    if dl.get("status") == "downloading" and dl.get("model_id") == model_id:
        raise HTTPException(status_code=409, detail="Cannot delete a model while it is downloading. Cancel first.")

    if model_id == "texteller":
        me.unload_texteller()
    if llama_runtime.running_model_key == model_id:
        llama_runtime.stop()

    try:
        deleted = mc.delete_model_files(model_id)
    except (PermissionError, OSError) as e:
        raise HTTPException(
            status_code=409,
            detail=(
                f"Could not delete {mc.MODEL_SPECS[model_id].name} files because they are in use or locked ({e}). "
                "Stop any active model operation and try again."
            ),
        )

    # Fall back active engine if we deleted the active one
    if mc.get_active_engine() == model_id:
        fallback = "texteller"
        for candidate_id, spec in mc.MODEL_SPECS.items():
            if spec.role == "ocr" and mc.is_model_installed(candidate_id):
                fallback = candidate_id
                break
        mc.save_config({"active_engine": fallback})

    result = _build_models_status()
    result["deleted"] = deleted
    return result


@app.get("/api/models/config")
def api_get_models_config():
    return mc.load_config()


@app.post("/api/models/config")
def api_update_models_config(req: ConfigUpdateRequest):
    updates: dict[str, Any] = {}
    if req.gpu_layers is not None:
        gpu_layers = int(req.gpu_layers)
        if gpu_layers < 0 or gpu_layers > 999:
            raise HTTPException(status_code=400, detail="gpu_layers must be between 0 and 999.")
        updates["gpu_layers"] = gpu_layers
    if req.model_urls is not None:
        validated_urls: dict[str, dict[str, str]] = {}
        for model_id, file_map in req.model_urls.items():
            spec = mc.MODEL_SPECS.get(model_id)
            if spec is None:
                raise HTTPException(status_code=400, detail=f"Unknown model_id in model_urls: {model_id}")
            valid_filenames = {f.filename for f in spec.files}
            cleaned_map: dict[str, str] = {}
            for filename, url in file_map.items():
                if filename not in valid_filenames:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Unknown filename '{filename}' for model '{model_id}'.",
                    )
                if not url.startswith(("http://", "https://")) or any(
                    ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in url
                ):
                    raise HTTPException(
                        status_code=400,
                        detail=f"Invalid URL for {model_id}/{filename}: must start with http:// or https:// and contain no whitespace or control characters.",
                    )
                cleaned_map[filename] = url
            validated_urls[model_id] = cleaned_map
        updates["model_urls"] = validated_urls
    if updates:
        mc.save_config(updates)
    return mc.load_config()


@app.get("/api/health")
def api_health():
    active_engine = mc.get_active_engine()
    llama_ok = is_llama_available()
    active_spec = mc.MODEL_SPECS.get(active_engine)
    ready = bool(
        active_spec
        and mc.is_model_installed(active_engine)
        and (not active_spec.requires_llama or llama_ok)
    )
    active_model_loaded = (
        me.is_texteller_loaded()
        if active_engine == "texteller"
        else (llama_runtime.running_model_key == active_engine)
    )
    return {
        "status": "ok",
        "service": "InfiniteMath API",
        "version": paths.APP_VERSION,
        "active_engine": active_engine,
        "active_model_loaded": active_model_loaded,
        "ready": ready,
        "llama_available": llama_ok,
    }


# Mount static files from bundled/dev static directory
static_dir = paths.get_static_dir()
app.mount("/", StaticFiles(directory=str(static_dir), html=True), name="static")


if __name__ == "__main__":
    import uvicorn

    print("Launching InfiniteMath API on http://127.0.0.1:8000 ...")
    uvicorn.run("server:app", host="127.0.0.1", port=8000, reload=True)
