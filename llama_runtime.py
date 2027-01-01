"""Embedded llama-server.exe lifecycle manager for InfiniteMath (single process max)."""

from __future__ import annotations

import atexit
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import httpx

import model_catalog as mc
import paths

CREATE_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0
MAX_LOG_BYTES = 5 * 1024 * 1024


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        return int(sock.getsockname()[1])


def is_llama_available() -> bool:
    return paths.get_llama_server_exe().is_file()


def _detect_default_gpu_layers() -> int:
    bin_dir = paths.get_llama_bin_dir()
    if bin_dir.is_dir():
        has_vulkan = any(bin_dir.glob("*vulkan*.dll")) or any(bin_dir.glob("*ggml-vulkan*.dll"))
        has_cuda = any(bin_dir.glob("*cuda*.dll")) or any(bin_dir.glob("cublas*.dll"))
        if has_vulkan or has_cuda:
            return 99
    return 0


def _read_log_tail(log_path: Path, max_lines: int = 18) -> str:
    if not log_path.is_file():
        return ""
    try:
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(lines[-max_lines:])
    except Exception:
        return ""


class LlamaServerError(RuntimeError):
    """Raised when llama-server.exe is missing, fails to start, or errors."""


class LlamaRuntime:
    """Manages at most one silent llama-server.exe subprocess on 127.0.0.1."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._log_file: Any = None
        self._port: int | None = None
        self._active_key: str | None = None
        self._active_model_path: Path | None = None
        self._active_mmproj_path: Path | None = None
        self._log_path = paths.get_logs_dir(ensure=False) / "llama-server.log"

    @property
    def base_url(self) -> str | None:
        with self._lock:
            if self._port is None:
                return None
            return f"http://127.0.0.1:{self._port}"

    @property
    def running_model_key(self) -> str | None:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                return self._active_key
            return None

    def _is_healthy(self, port: int, timeout: float = 1.5) -> bool:
        try:
            r = httpx.get(f"http://127.0.0.1:{port}/health", timeout=timeout)
            return r.status_code == 200
        except Exception:
            return False

    def ensure_running(
        self,
        model_key: str,
        model_path: Path,
        mmproj_path: Path | None = None,
        ctx_size: int = 2048,
        startup_timeout: float = 90.0,
    ) -> str:
        """Start (or swap to) the requested GGUF model and return its base URL."""
        with self._lock:
            exe = paths.get_llama_server_exe()
            if not exe.is_file():
                raise LlamaServerError(
                    f"llama-server binary not found at {exe}. "
                    "Place llama-server.exe and its DLLs in bin\\llama\\ (see BUILD_WINDOWS.md)."
                )
            if not model_path.is_file():
                raise LlamaServerError(f"Model file not found: {model_path}")
            if mmproj_path is not None and not mmproj_path.is_file():
                raise LlamaServerError(f"Multimodal projector file not found: {mmproj_path}")

            resolved_model = model_path.resolve()
            resolved_mmproj = mmproj_path.resolve() if mmproj_path else None

            # Reuse running instance if identical and healthy
            if (
                self._proc is not None
                and self._proc.poll() is None
                and self._port is not None
                and self._active_key == model_key
                and self._active_model_path == resolved_model
                and self._active_mmproj_path == resolved_mmproj
                and self._is_healthy(self._port)
            ):
                return f"http://127.0.0.1:{self._port}"

            # Stop any previous llama-server to keep RAM low (max 1 active process)
            self._stop_locked()

            port = find_free_port()
            cfg = mc.load_config()
            gpu_layers = cfg.get("gpu_layers")
            if gpu_layers is None:
                gpu_layers = _detect_default_gpu_layers()

            cmd = [
                str(exe),
                "-m", str(resolved_model),
                "--host", "127.0.0.1",
                "--port", str(port),
                "-c", str(ctx_size),
                "-ngl", str(int(gpu_layers)),
            ]
            if resolved_mmproj is not None:
                cmd.extend(["--mmproj", str(resolved_mmproj)])

            self._log_path = paths.get_logs_dir(ensure=True) / "llama-server.log"
            mode = "wb" if (
                not self._log_path.is_file() or self._log_path.stat().st_size > MAX_LOG_BYTES
            ) else "ab"
            self._log_file = self._log_path.open(mode)
            header = f"\n=== Starting llama-server [{model_key}] port={port} ===\n".encode("utf-8")
            self._log_file.write(header)
            self._log_file.flush()

            popen_kwargs: dict[str, Any] = {
                "stdout": self._log_file,
                "stderr": subprocess.STDOUT,
                "stdin": subprocess.DEVNULL,
                "cwd": str(exe.parent),
            }
            if sys.platform == "win32":
                popen_kwargs["creationflags"] = CREATE_NO_WINDOW
                startupinfo = subprocess.STARTUPINFO()
                startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
                popen_kwargs["startupinfo"] = startupinfo

            try:
                self._proc = subprocess.Popen(cmd, **popen_kwargs)
            except Exception as exc:
                self._close_log_locked()
                raise LlamaServerError(f"Failed to launch llama-server.exe: {exc}") from exc

            self._port = port
            self._active_key = model_key
            self._active_model_path = resolved_model
            self._active_mmproj_path = resolved_mmproj

            deadline = time.monotonic() + startup_timeout
            while time.monotonic() < deadline:
                code = self._proc.poll()
                if code is not None:
                    tail = _read_log_tail(self._log_path)
                    self._stop_locked()
                    raise LlamaServerError(
                        f"llama-server exited prematurely (code {code}).\n{tail}"
                    )
                if self._is_healthy(port, timeout=1.0):
                    return f"http://127.0.0.1:{port}"
                time.sleep(0.35)

            tail = _read_log_tail(self._log_path)
            self._stop_locked()
            raise LlamaServerError(
                f"Timed out waiting for llama-server ({model_key}) health check after {startup_timeout:.0f}s.\n{tail}"
            )

    def chat_completion_message(
        self,
        model_key: str,
        model_path: Path,
        messages: list[dict[str, Any]],
        *,
        mmproj_path: Path | None = None,
        ctx_size: int = 2048,
        temperature: float = 0.0,
        max_tokens: int = 256,
        stop: list[str] | None = None,
        extra_body: dict[str, Any] | None = None,
        timeout: float = 120.0,
    ) -> dict[str, Any]:
        base_url = self.ensure_running(
            model_key=model_key,
            model_path=model_path,
            mmproj_path=mmproj_path,
            ctx_size=ctx_size,
        )
        payload: dict[str, Any] = {
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if stop:
            payload["stop"] = stop
        if extra_body:
            payload.update(extra_body)

        with httpx.Client(timeout=timeout) as client:
            resp = client.post(f"{base_url}/v1/chat/completions", json=payload)
            resp.raise_for_status()
            data = resp.json()

        choices = data.get("choices") or []
        if not choices:
            raise LlamaServerError("Empty response from llama-server /v1/chat/completions.")
        message = choices[0].get("message") or {}
        return dict(message)

    def chat_completion(
        self,
        model_key: str,
        model_path: Path,
        messages: list[dict[str, Any]],
        *,
        mmproj_path: Path | None = None,
        ctx_size: int = 2048,
        temperature: float = 0.0,
        max_tokens: int = 256,
        stop: list[str] | None = None,
        extra_body: dict[str, Any] | None = None,
        timeout: float = 120.0,
    ) -> str:
        message = self.chat_completion_message(
            model_key=model_key,
            model_path=model_path,
            messages=messages,
            mmproj_path=mmproj_path,
            ctx_size=ctx_size,
            temperature=temperature,
            max_tokens=max_tokens,
            stop=stop,
            extra_body=extra_body,
            timeout=timeout,
        )
        return str(message.get("content", "")).strip()

    def _close_log_locked(self) -> None:
        if self._log_file is not None:
            try:
                self._log_file.close()
            except Exception:
                pass
            self._log_file = None

    def _stop_locked(self) -> None:
        proc = self._proc
        self._proc = None
        self._port = None
        self._active_key = None
        self._active_model_path = None
        self._active_mmproj_path = None

        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=5.0)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=3.0)
                except Exception:
                    pass
        self._close_log_locked()

    def stop(self) -> None:
        with self._lock:
            self._stop_locked()


llama_runtime = LlamaRuntime()
atexit.register(llama_runtime.stop)
