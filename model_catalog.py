"""Downloadable offline model catalog, config storage, and resumable downloader."""

from __future__ import annotations

import json
import math
import os
import shutil
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

import paths


@dataclass(frozen=True)
class ModelFileSpec:
    filename: str
    default_url: str
    expected_bytes: int


@dataclass(frozen=True)
class ModelSpec:
    id: str
    name: str
    role: str  # "ocr" or "repair"
    recommended: bool
    requires_llama: bool
    format_label: str
    description: str
    ram_note: str
    repo_id: str
    files: tuple[ModelFileSpec, ...]

    @property
    def total_size_bytes(self) -> int:
        return sum(f.expected_bytes for f in self.files)

    @property
    def hf_url(self) -> str:
        return f"https://huggingface.co/{self.repo_id}"


TEXTELLER_BASE = os.environ.get(
    "INFINITEMATH_TEXTELLER_BASE_URL",
    "https://huggingface.co/OleehyO/TexTeller/resolve/main",
).rstrip("/")

QWEN_URL = os.environ.get(
    "INFINITEMATH_QWEN_URL",
    "https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/main/"
    "Qwen3.5-2B-Q4_K_M.gguf",
)

GLM_OCR_BASE = os.environ.get(
    "INFINITEMATH_GLM_OCR_BASE_URL",
    "https://huggingface.co/ggml-org/GLM-OCR-GGUF/resolve/main",
).rstrip("/")

QWEN35_VL_BASE = os.environ.get(
    "INFINITEMATH_QWEN35_VL_BASE_URL",
    "https://huggingface.co/ggml-org/Qwen3.5-0.8B-GGUF/resolve/main",
).rstrip("/")


MODEL_SPECS: dict[str, ModelSpec] = {
    "texteller": ModelSpec(
        id="texteller",
        name="TexTeller 3.0",
        role="ocr",
        recommended=True,
        requires_llama=False,
        format_label="ONNX",
        description="Purpose-trained for math formula OCR. Best choice for equations, runs fast in-process with no LLM server needed. Required (pick one OCR model).",
        ram_note="~1.5 GB RAM",
        repo_id="OleehyO/TexTeller",
        files=(
            ModelFileSpec("encoder_model.onnx", f"{TEXTELLER_BASE}/encoder_model.onnx", 343_553_824),
            ModelFileSpec("decoder_model_merged.onnx", f"{TEXTELLER_BASE}/decoder_model_merged.onnx", 909_186_959),
            ModelFileSpec("config.json", f"{TEXTELLER_BASE}/config.json", 4_504),
            ModelFileSpec("generation_config.json", f"{TEXTELLER_BASE}/generation_config.json", 154),
            ModelFileSpec("added_tokens.json", f"{TEXTELLER_BASE}/added_tokens.json", 56_003),
            ModelFileSpec("merges.txt", f"{TEXTELLER_BASE}/merges.txt", 70_943),
            ModelFileSpec("special_tokens_map.json", f"{TEXTELLER_BASE}/special_tokens_map.json", 958),
            ModelFileSpec("tokenizer.json", f"{TEXTELLER_BASE}/tokenizer.json", 1_044_328),
            ModelFileSpec("tokenizer_config.json", f"{TEXTELLER_BASE}/tokenizer_config.json", 592_739),
            ModelFileSpec("vocab.json", f"{TEXTELLER_BASE}/vocab.json", 146_663),
        ),
    ),
    "glm_ocr": ModelSpec(
        id="glm_ocr",
        name="GLM-OCR Vision",
        role="ocr",
        recommended=False,
        requires_llama=True,
        format_label="Q8_0 GGUF + mmproj",
        description="Dedicated multimodal OCR for dense formulas, integrals, and matrices. Optional alternative to TexTeller.",
        ram_note="~2.5 GB RAM",
        repo_id="ggml-org/GLM-OCR-GGUF",
        files=(
            ModelFileSpec("GLM-OCR-Q8_0.gguf", f"{GLM_OCR_BASE}/GLM-OCR-Q8_0.gguf", 950_433_408),
            ModelFileSpec("mmproj-GLM-OCR-Q8_0.gguf", f"{GLM_OCR_BASE}/mmproj-GLM-OCR-Q8_0.gguf", 484_403_648),
        ),
    ),
    "qwen35_vl": ModelSpec(
        id="qwen35_vl",
        name="Qwen3.5 0.8B Vision",
        role="ocr",
        recommended=False,
        requires_llama=True,
        format_label="Q8_0 GGUF + mmproj",
        description="Optional general vision model best for labeled shapes and diagrams (triangles, circles, boxes). Less accurate than TexTeller 3.0 on pure math OCR.",
        ram_note="~1.6 GB RAM",
        repo_id="ggml-org/Qwen3.5-0.8B-GGUF",
        files=(
            ModelFileSpec("Qwen3.5-0.8B-Q8_0.gguf", f"{QWEN35_VL_BASE}/Qwen3.5-0.8B-Q8_0.gguf", 833_590_240),
            ModelFileSpec("mmproj-Qwen3.5-0.8B-Q8_0.gguf", f"{QWEN35_VL_BASE}/mmproj-Qwen3.5-0.8B-Q8_0.gguf", 115_923_616),
        ),
    ),
    "qwen_repair": ModelSpec(
        id="qwen_repair",
        name="Qwen3.5 2B Repair",
        role="repair",
        recommended=False,
        requires_llama=True,
        format_label="Q4_K_M GGUF",
        description="Optional helper that proofreads messy or broken LaTeX (and uses Vision when an image is available). Not required to solve math.",
        ram_note="~2.0 GB RAM",
        repo_id="unsloth/Qwen3.5-2B-GGUF",
        files=(
            ModelFileSpec("Qwen3.5-2B-Q4_K_M.gguf", QWEN_URL, 1_280_835_840),
        ),
    ),
}

DEFAULT_CONFIG: dict[str, Any] = {
    "active_engine": "texteller",
    "gpu_layers": None,  # None => auto (99 if Vulkan DLLs present, else 0)
    "model_urls": {},    # Optional { model_id: { filename: custom_url } }
}

_config_lock = threading.Lock()


def load_config() -> dict[str, Any]:
    with _config_lock:
        cfg_path = paths.get_config_path(ensure_parent=False)
        data = dict(DEFAULT_CONFIG)
        if cfg_path.is_file():
            try:
                loaded = json.loads(cfg_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    data.update(loaded)
            except Exception:
                pass
        if data.get("active_engine") not in ("texteller", "glm_ocr", "qwen35_vl"):
            data["active_engine"] = "texteller"
        if not isinstance(data.get("model_urls"), dict):
            data["model_urls"] = {}
        return data


def save_config(updates: dict[str, Any]) -> dict[str, Any]:
    with _config_lock:
        cfg_path = paths.get_config_path(ensure_parent=True)
        current = dict(DEFAULT_CONFIG)
        if cfg_path.is_file():
            try:
                loaded = json.loads(cfg_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    current.update(loaded)
            except Exception:
                pass
        current.update(updates)
        tmp_path = cfg_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(current, indent=2), encoding="utf-8")
        os.replace(tmp_path, cfg_path)
        return current


def get_active_engine() -> str:
    return str(load_config().get("active_engine", "texteller"))


def resolve_file_url(model_id: str, file_spec: ModelFileSpec) -> str:
    cfg = load_config()
    overrides = cfg.get("model_urls", {})
    if isinstance(overrides, dict):
        model_map = overrides.get(model_id, {})
        if isinstance(model_map, dict) and model_map.get(file_spec.filename):
            return str(model_map[file_spec.filename]).strip()
    return file_spec.default_url


def get_model_file_paths(model_id: str) -> list[Path]:
    spec = MODEL_SPECS[model_id]
    subdir = paths.get_model_subdir(model_id, ensure=False)
    return [subdir / f.filename for f in spec.files]


def _is_file_complete(fp: Path, expected_bytes: int) -> bool:
    if not fp.is_file():
        return False
    size = fp.stat().st_size
    if expected_bytes >= 1_000_000:
        return size >= int(expected_bytes * 0.98)
    return size > 0


def is_model_installed(model_id: str) -> bool:
    spec = MODEL_SPECS.get(model_id)
    if spec is None:
        return False
    subdir = paths.get_model_subdir(model_id, ensure=False)
    if not subdir.is_dir():
        return False
    for f in spec.files:
        if not _is_file_complete(subdir / f.filename, f.expected_bytes):
            return False
    return True


def get_installed_bytes(model_id: str) -> int:
    spec = MODEL_SPECS.get(model_id)
    if spec is None:
        return 0
    subdir = paths.get_model_subdir(model_id, ensure=False)
    if not subdir.is_dir():
        return 0
    total = 0
    for f in spec.files:
        fp = subdir / f.filename
        if fp.is_file():
            total += fp.stat().st_size
    return total


def delete_model_files(model_id: str) -> bool:
    if model_id not in MODEL_SPECS:
        raise ValueError(f"Unknown model_id: {model_id}")
    subdir = paths.get_model_subdir(model_id, ensure=False)
    if subdir.exists():
        shutil.rmtree(subdir)
        return True
    return False


class ModelDownloader:
    """Thread-safe sequential downloader with .part atomic rename, resume, and retry."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cancel_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._state: dict[str, Any] = self._idle_state()

    @staticmethod
    def _idle_state() -> dict[str, Any]:
        return {
            "status": "idle",  # idle | downloading | completed | cancelled | error
            "model_id": None,
            "model_name": None,
            "filename": None,
            "file_index": 0,
            "file_count": 0,
            "downloaded_bytes": 0,
            "total_bytes": 0,
            "percent": 0.0,
            "speed_bps": 0,
            "error": None,
            "updated_at": time.time(),
        }

    def get_progress(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._state)

    def is_downloading(self) -> bool:
        with self._lock:
            return self._state.get("status") == "downloading" and bool(
                self._thread and self._thread.is_alive()
            )

    def _update(self, **kwargs: Any) -> None:
        with self._lock:
            self._state.update(kwargs)
            total = self._state.get("total_bytes") or 0
            done = self._state.get("downloaded_bytes") or 0
            if total > 0:
                self._state["percent"] = round(min(100.0, (done / total) * 100.0), 1)
            self._state["updated_at"] = time.time()

    def start(self, model_id: str) -> dict[str, Any]:
        if model_id not in MODEL_SPECS:
            raise ValueError(f"Unknown model_id: {model_id}")

        with self._lock:
            if self._state.get("status") == "downloading" and self._thread and self._thread.is_alive():
                raise RuntimeError("Another model download is already in progress.")
            spec = MODEL_SPECS[model_id]
            self._cancel_event.clear()
            self._state = {
                "status": "downloading",
                "model_id": spec.id,
                "model_name": spec.name,
                "filename": spec.files[0].filename,
                "file_index": 1,
                "file_count": len(spec.files),
                "downloaded_bytes": 0,
                "total_bytes": spec.total_size_bytes,
                "percent": 0.0,
                "speed_bps": 0,
                "error": None,
                "updated_at": time.time(),
            }
            self._thread = threading.Thread(
                target=self._run_download,
                args=(spec,),
                daemon=True,
                name=f"ModelDownloader-{model_id}",
            )
            self._thread.start()
            return dict(self._state)

    def cancel(self) -> dict[str, Any]:
        self._cancel_event.set()
        return self.get_progress()

    def _run_download(self, spec: ModelSpec) -> None:
        subdir = paths.get_model_subdir(spec.id, ensure=True)
        total_expected = spec.total_size_bytes
        completed_bytes_before = 0
        speed_window_start = time.monotonic()
        speed_bytes_window = 0

        try:
            # Account for already completed files inside the model folder
            pending: list[tuple[int, ModelFileSpec]] = []
            for idx, fspec in enumerate(spec.files, start=1):
                final_path = subdir / fspec.filename
                if _is_file_complete(final_path, fspec.expected_bytes):
                    completed_bytes_before += final_path.stat().st_size
                else:
                    pending.append((idx, fspec))

            if pending:
                disk_safety_buffer_bytes = 100 * 1024 * 1024
                remaining_bytes = 0
                for _, fspec in pending:
                    part_path = subdir / f"{fspec.filename}.part"
                    part_bytes = part_path.stat().st_size if part_path.is_file() else 0
                    valid_part = part_bytes if 0 < part_bytes <= fspec.expected_bytes else 0
                    remaining_bytes += max(0, fspec.expected_bytes - valid_part)
                required_bytes = remaining_bytes + disk_safety_buffer_bytes
                free_bytes = shutil.disk_usage(subdir).free
                if free_bytes < required_bytes:
                    need_gb = math.ceil((required_bytes / (1024**3)) * 100) / 100
                    free_gb = math.floor((free_bytes / (1024**3)) * 100) / 100
                    self._update(
                        status="error",
                        speed_bps=0,
                        error=(
                            f"Not enough free disk space to download {spec.name}. "
                            f"Need {need_gb:.2f} GB free (includes a 0.10 GB safety buffer), "
                            f"but only {free_gb:.2f} GB is available."
                        ),
                    )
                    return

            self._update(downloaded_bytes=completed_bytes_before, total_bytes=max(total_expected, completed_bytes_before))

            for idx, fspec in pending:
                if self._cancel_event.is_set():
                    self._update(status="cancelled", speed_bps=0, error="Download cancelled.")
                    return

                url = resolve_file_url(spec.id, fspec)
                final_path = subdir / fspec.filename
                part_path = subdir / f"{fspec.filename}.part"
                self._update(filename=fspec.filename, file_index=idx, file_count=len(spec.files))

                file_done = self._download_single_file(
                    url=url,
                    final_path=final_path,
                    part_path=part_path,
                    expected_bytes=fspec.expected_bytes,
                    completed_before=completed_bytes_before,
                    total_bytes=total_expected,
                    speed_ref=[speed_window_start, speed_bytes_window],
                )
                if file_done is None:
                    self._update(status="cancelled", speed_bps=0, error="Download cancelled.")
                    return

                completed_bytes_before += file_done
                self._update(downloaded_bytes=completed_bytes_before, total_bytes=max(total_expected, completed_bytes_before))

            # If this is an OCR model and no OCR model is currently ready/active, activate it
            if spec.role == "ocr":
                active = get_active_engine()
                if not is_model_installed(active):
                    save_config({"active_engine": spec.id})

            self._update(
                status="completed",
                downloaded_bytes=completed_bytes_before,
                total_bytes=completed_bytes_before,
                percent=100.0,
                speed_bps=0,
                error=None,
            )
        except Exception as exc:
            self._update(status="error", speed_bps=0, error=str(exc))

    def _download_single_file(
        self,
        url: str,
        final_path: Path,
        part_path: Path,
        expected_bytes: int,
        completed_before: int,
        total_bytes: int,
        speed_ref: list[float],
    ) -> int | None:
        max_attempts = 3
        last_err: Exception | None = None

        for attempt in range(1, max_attempts + 1):
            if self._cancel_event.is_set():
                return None

            existing = part_path.stat().st_size if part_path.is_file() else 0
            headers = {"User-Agent": f"InfiniteMath/{paths.APP_VERSION}"}
            if existing > 0:
                headers["Range"] = f"bytes={existing}-"

            try:
                timeout = httpx.Timeout(connect=20.0, read=60.0, write=30.0, pool=20.0)
                with httpx.Client(timeout=timeout, follow_redirects=True) as client:
                    with client.stream("GET", url, headers=headers) as resp:
                        if resp.status_code == 416 and existing > 0:
                            # Range not satisfiable: file may already be complete
                            if expected_bytes > 0 and existing >= expected_bytes:
                                part_path.replace(final_path)
                                return final_path.stat().st_size
                            part_path.unlink(missing_ok=True)
                            existing = 0
                            continue

                        resp.raise_for_status()
                        if resp.status_code == 206 and existing > 0:
                            mode = "ab"
                            written_in_file = existing
                        else:
                            mode = "wb"
                            written_in_file = 0

                        content_len_hdr = resp.headers.get("content-length")
                        file_total = (
                            written_in_file + int(content_len_hdr)
                            if content_len_hdr and content_len_hdr.isdigit()
                            else expected_bytes
                        )
                        dyn_total = max(total_bytes, completed_before + file_total)

                        last_ui_push = 0.0
                        with part_path.open(mode) as fh:
                            for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                                if self._cancel_event.is_set():
                                    return None
                                if not chunk:
                                    continue
                                fh.write(chunk)
                                written_in_file += len(chunk)
                                speed_ref[1] += len(chunk)

                                now = time.monotonic()
                                if now - last_ui_push >= 0.15:
                                    elapsed = max(0.05, now - speed_ref[0])
                                    speed = int(speed_ref[1] / elapsed)
                                    if elapsed >= 2.0:
                                        speed_ref[0] = now
                                        speed_ref[1] = 0
                                    self._update(
                                        downloaded_bytes=completed_before + written_in_file,
                                        total_bytes=dyn_total,
                                        speed_bps=speed,
                                    )
                                    last_ui_push = now

                if part_path.stat().st_size <= 0:
                    raise RuntimeError(f"Downloaded file is empty: {final_path.name}")
                if content_len_hdr and content_len_hdr.isdigit():
                    target_file_size = (existing if mode == "ab" else 0) + int(content_len_hdr)
                    if part_path.stat().st_size < target_file_size:
                        raise RuntimeError(
                            f"Incomplete download for {final_path.name}: "
                            f"{part_path.stat().st_size}/{target_file_size} bytes"
                        )

                # Atomic finalize
                part_path.replace(final_path)
                return final_path.stat().st_size

            except Exception as exc:
                last_err = exc
                if self._cancel_event.is_set():
                    return None
                if attempt < max_attempts:
                    time.sleep(min(4.0, float(2 ** (attempt - 1))))

        raise RuntimeError(f"Failed downloading {final_path.name} after {max_attempts} attempts: {last_err}")


downloader = ModelDownloader()
