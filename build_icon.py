"""Generate multi-size Windows icon (static/assets/infinitemath.ico) using Pillow."""

from __future__ import annotations

import math
from pathlib import Path
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
OUT_ICO = ROOT / "static" / "assets" / "infinitemath.ico"
ICON_SIZES = [(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]


def _draw_thick_polyline(
    draw: ImageDraw.ImageDraw,
    pts: list[tuple[float, float]],
    color: tuple[int, int, int, int],
    width: float,
) -> None:
    r = width * 0.5
    draw.line(pts, fill=color, width=max(1, int(round(width))), joint="curve")
    for x, y in pts[:: max(1, len(pts) // 80)] + [pts[0], pts[-1]]:
        draw.ellipse((x - r, y - r, x + r, y + r), fill=color)


def _sample_cubic(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
    steps: int = 80,
) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for i in range(steps + 1):
        t = i / steps
        u = 1.0 - t
        x = u**3 * p0[0] + 3 * u**2 * t * p1[0] + 3 * u * t**2 * p2[0] + t**3 * p3[0]
        y = u**3 * p0[1] + 3 * u**2 * t * p1[1] + 3 * u * t**2 * p2[1] + t**3 * p3[1]
        pts.append((x, y))
    return pts


def render_master_icon(size: int = 1024) -> Image.Image:
    """Render a supersampled 1024x1024 RGBA InfiniteMath icon matching logo.svg."""
    s = size / 256.0
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img, "RGBA")

    # Rounded obsidian tile (#13161c) with subtle hairline border (#262b36)
    pad = 10 * s
    radius = 54 * s
    tile_box = (pad, pad, size - pad, size - pad)
    draw.rounded_rectangle(
        tile_box,
        radius=radius,
        fill=(19, 22, 28, 255),
        outline=(38, 43, 54, 255),
        width=max(1, int(round(5 * s))),
    )

    # Subtle coordinate axis crosshair inside tile
    axis_color = (46, 52, 66, 255)
    axis_w = max(1, int(round(2.5 * s)))
    draw.line([(128 * s, 58 * s), (128 * s, 198 * s)], fill=axis_color, width=axis_w)
    draw.line([(46 * s, 128 * s), (210 * s, 128 * s)], fill=axis_color, width=axis_w)

    # Continuous parametric lemniscate of Bernoulli for crisp mathematical symmetry
    amber = (245, 158, 11, 255)
    a = 72.0 * s
    cx, cy = 128.0 * s, 128.0 * s
    loop_pts: list[tuple[float, float]] = []
    n_samples = 420
    for i in range(n_samples + 1):
        t = (2.0 * math.pi * i) / n_samples
        denom = 1.0 + math.sin(t) ** 2
        x = cx + (a * math.cos(t)) / denom
        y = cy + (a * math.sin(t) * math.cos(t)) / denom * 1.16
        loop_pts.append((x, y))
    _draw_thick_polyline(draw, loop_pts, amber, width=15.0 * s)

    # Subtle integrated integral S-inflection through origin
    integral_overlay = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    idraw = ImageDraw.Draw(integral_overlay, "RGBA")
    amber_soft = (245, 158, 11, 198)
    s_top = _sample_cubic(
        (141 * s, 70 * s),
        (131 * s, 70 * s),
        (129.5 * s, 82 * s),
        (128.5 * s, 102 * s),
        steps=50,
    )
    s_mid = [(128.5 * s, 102 * s), (127.5 * s, 154 * s)]
    s_bot = _sample_cubic(
        (127.5 * s, 154 * s),
        (126.5 * s, 174 * s),
        (125 * s, 186 * s),
        (115 * s, 186 * s),
        steps=50,
    )
    _draw_thick_polyline(idraw, s_top + s_mid + s_bot, amber_soft, width=8.5 * s)
    dot_r = 4.8 * s
    idraw.ellipse((141 * s - dot_r, 70 * s - dot_r, 141 * s + dot_r, 70 * s + dot_r), fill=(245, 158, 11, 225))
    idraw.ellipse((115 * s - dot_r, 186 * s - dot_r, 115 * s + dot_r, 186 * s + dot_r), fill=(245, 158, 11, 225))
    img = Image.alpha_composite(img, integral_overlay)

    return img


def main() -> None:
    OUT_ICO.parent.mkdir(parents=True, exist_ok=True)
    master = render_master_icon(1024)
    master.save(
        OUT_ICO,
        format="ICO",
        sizes=ICON_SIZES,
    )
    print(f"[OK] Generated {OUT_ICO} ({OUT_ICO.stat().st_size:,} bytes) with sizes {ICON_SIZES}")


if __name__ == "__main__":
    main()
