"""Path resolution for dev and PyInstaller-frozen InfiniteMath builds."""

from __future__ import annotations

import os
import sys
from pathlib import Path

APP_NAME = "InfiniteMath"
APP_VERSION = "1.3.0"


def is_frozen() -> bool:
    """Return True when running inside a PyInstaller bundle."""
    return bool(getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"))


def get_bundle_dir() -> Path:
    """Resolve read-only bundled assets root (static/, bin/llama/)."""
    if is_frozen():
        return Path(sys._MEIPASS).resolve()  # type: ignore[attr-defined]
    return Path(__file__).resolve().parent


def get_static_dir() -> Path:
    return get_bundle_dir() / "static"


def get_llama_bin_dir() -> Path:
    return get_bundle_dir() / "bin" / "llama"


def get_llama_server_exe() -> Path:
    exe_name = "llama-server.exe" if sys.platform == "win32" else "llama-server"
    return get_llama_bin_dir() / exe_name


def get_user_data_dir(ensure: bool = False) -> Path:
    """Writable per-user data root (%LOCALAPPDATA%\\InfiniteMath on Windows)."""
    if sys.platform == "win32":
        local_app_data = os.environ.get("LOCALAPPDATA")
        base = Path(local_app_data) if local_app_data else Path.home() / "AppData" / "Local"
    else:
        xdg = os.environ.get("XDG_DATA_HOME")
        base = Path(xdg) if xdg else Path.home() / ".local" / "share"

    data_dir = (base / APP_NAME).resolve()
    if ensure:
        data_dir.mkdir(parents=True, exist_ok=True)
    return data_dir


def get_models_dir(ensure: bool = False) -> Path:
    """Writable directory for downloaded models and user config."""
    models_dir = get_user_data_dir(ensure=ensure) / "models"
    if ensure:
        models_dir.mkdir(parents=True, exist_ok=True)
    return models_dir


def get_logs_dir(ensure: bool = False) -> Path:
    logs_dir = get_user_data_dir(ensure=ensure) / "logs"
    if ensure:
        logs_dir.mkdir(parents=True, exist_ok=True)
    return logs_dir


def get_config_path(ensure_parent: bool = False) -> Path:
    return get_models_dir(ensure=ensure_parent) / "config.json"


def get_model_subdir(model_id: str, ensure: bool = False) -> Path:
    if not model_id or "/" in model_id or "\\" in model_id or ".." in model_id:
        raise ValueError(f"Invalid model_id: {model_id!r}")
    root = get_models_dir(ensure=ensure)
    subdir = (root / model_id).resolve()
    if root not in subdir.parents:
        raise ValueError(f"Model path escapes models directory: {model_id!r}")
    if ensure:
        subdir.mkdir(parents=True, exist_ok=True)
    return subdir
