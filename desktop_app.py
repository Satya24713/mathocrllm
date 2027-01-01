"""InfiniteMath Windows Desktop App launcher (FastAPI + pywebview / Edge WebView2)."""

from __future__ import annotations

import multiprocessing
import socket
import sys
import threading
import time
from typing import Any

import httpx
import uvicorn

from llama_runtime import llama_runtime
import paths
import server


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        return int(sock.getsockname()[1])


def wait_for_server(url: str, timeout: float = 20.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            r = httpx.get(url, timeout=1.0)
            if r.status_code == 200:
                return True
        except Exception:
            pass
        time.sleep(0.15)
    return False


def _show_fatal_error(title: str, message: str) -> None:
    if sys.platform == "win32":
        try:
            import ctypes

            ctypes.windll.user32.MessageBoxW(None, message, title, 0x10)
            return
        except Exception:
            pass
    if sys.stderr is not None:
        print(f"{title}: {message}", file=sys.stderr)


class DesktopApi:
    """JavaScript bridge exposed on window.pywebview.api inside WebView2."""

    def __init__(self) -> None:
        self._window: Any = None
        self._is_fullscreen: bool = False

    def attach_window(self, window: Any) -> None:
        self._window = window

    def toggle_fullscreen(self) -> bool:
        if self._window is None:
            return False
        try:
            current = getattr(self._window, "fullscreen", None)
            if isinstance(current, bool):
                self._is_fullscreen = current
            self._window.toggle_fullscreen()
            after = getattr(self._window, "fullscreen", None)
            if isinstance(after, bool):
                self._is_fullscreen = after
            else:
                self._is_fullscreen = not self._is_fullscreen
        except Exception:
            current = getattr(self._window, "fullscreen", None)
            if isinstance(current, bool):
                self._is_fullscreen = current
        return bool(self._is_fullscreen)


def main() -> int:
    multiprocessing.freeze_support()

    try:
        import webview  # type: ignore[import-not-found]
    except ImportError:
        _show_fatal_error(
            "InfiniteMath — Missing Dependency",
            "pywebview is not installed.\n\n"
            "Install desktop dependencies with:\n"
            "  pip install -r requirements-desktop.txt",
        )
        return 1

    port = find_free_port()
    base_url = f"http://127.0.0.1:{port}"

    # Disable uvicorn log_config/access_log so PyInstaller console=False builds
    # never crash when sys.stdout / sys.stderr are None.
    config = uvicorn.Config(
        app=server.app,
        host="127.0.0.1",
        port=port,
        log_config=None,
        access_log=False,
        lifespan="on",
    )
    uv_server = uvicorn.Server(config)

    server_thread = threading.Thread(
        target=uv_server.run,
        daemon=True,
        name="InfiniteMath-FastAPI",
    )
    server_thread.start()

    if not wait_for_server(f"{base_url}/api/health", timeout=20.0):
        uv_server.should_exit = True
        llama_runtime.stop()
        _show_fatal_error(
            "InfiniteMath — Startup Failed",
            "The local FastAPI backend failed to start in time.",
        )
        return 1

    api = DesktopApi()
    window = webview.create_window(
        title="InfiniteMath",
        url=base_url,
        width=1360,
        height=860,
        min_size=(960, 640),
        background_color="#0f1115",
        text_select=True,
        js_api=api,
    )
    api.attach_window(window)

    def _on_closed(*_args: Any) -> None:
        llama_runtime.stop()
        uv_server.should_exit = True

    window.events.closed += _on_closed

    try:
        start_kwargs: dict[str, Any] = {"debug": False}
        icon_path = paths.get_static_dir() / "assets" / "infinitemath.ico"
        if icon_path.is_file():
            start_kwargs["icon"] = str(icon_path)
        if sys.platform == "win32":
            start_kwargs["gui"] = "edgechromium"
        webview.start(**start_kwargs)
    finally:
        llama_runtime.stop()
        uv_server.should_exit = True
        server_thread.join(timeout=3.0)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
