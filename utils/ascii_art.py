"""Real ASCII-art rendering.

Converts an image into a grid of character glyphs selected by cell
luminance. Fully vectorised with NumPy (glyph atlas + fancy indexing,
integer compositing) so it is fast enough for real-time preview and
video frames.

Public API
----------
ASCII_METHODS : list[str]                       – method names, UI order
render_ascii(img, method, cell, ...) -> Image   – rendered ASCII frame
"""

from __future__ import annotations

from functools import lru_cache
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Nominal charsets, dark -> light (bright glyphs on black background).
# The actual luminance order is re-calibrated against the measured ink
# coverage of each rendered glyph (see _glyph_atlas).
ASCII_CHARSETS: dict[str, str] = {
    "ASCII Standard":   " .:-=+*#%@",
    "ASCII Dense":      " .'`^\",:;Il!i><~+_-?][}{1)(|\\/tfjrxnuvczXYUJCLQ0OZmwqpdbkhao*#MW&8%B@$",
    "ASCII Minimal":    " .:*#@",
    "ASCII Blocks":     " \u2591\u2592\u2593\u2588",
    "ASCII Full-Color": " .:-=+*#%@",
}

# Methods that keep the original cell colour instead of palette/foreground.
_FULL_COLOR_METHODS = {"ASCII Full-Color"}

ASCII_METHODS: list[str] = list(ASCII_CHARSETS)

_LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)

# Palette entries whose brightest channel is below this are too dark to be
# readable on the black background.
_MIN_TINT_VALUE = 64

# Shade blocks are drawn procedurally: which pixels of a 2x2 tile are inked.
_BLOCK_PATTERNS: dict[str, tuple] = {
    "\u2591": ((1, 0), (0, 0)),
    "\u2592": ((1, 0), (0, 1)),
    "\u2593": ((1, 1), (0, 1)),
    "\u2588": ((1, 1), (1, 1)),
}

_FONT_CANDIDATES = (
    "consola.ttf",               # Windows (Consolas)
    "cour.ttf",                  # Windows (Courier New)
    "DejaVuSansMono.ttf",        # Linux
    "LiberationMono-Regular.ttf",
    "Menlo.ttc",                 # macOS
)


@lru_cache(maxsize=16)
def _load_font(size: int) -> ImageFont.ImageFont:
    for name in _FONT_CANDIDATES:
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:                # Pillow < 10.1 has no size argument
        return ImageFont.load_default()


def _cell_geometry(cell: int, scale: float = 1.0) -> tuple[int, int]:
    """Cell width/height in pixels. Monospace glyphs are ~0.6x as wide
    as tall, so narrower cells give an authentic text-grid density.

    *scale* is applied after the minimum size and the aspect ratio, so a
    scaled-up frame keeps (nearly) the same character grid."""
    cell_h = max(6, int(cell))
    cell_w = max(4, round(cell_h * 0.6))
    return max(1, round(cell_w * scale)), max(1, round(cell_h * scale))


def _block_glyph(ch: str, cell_w: int, cell_h: int) -> np.ndarray:
    """Shade block filling the whole cell, independent of any font."""
    dot = max(1, cell_h // 8)
    ys = (np.arange(cell_h) // dot) % 2
    xs = (np.arange(cell_w) // dot) % 2
    pattern = np.asarray(_BLOCK_PATTERNS[ch], dtype=np.uint8)
    return pattern[ys[:, None], xs[None, :]] * 255


@lru_cache(maxsize=32)
def _glyph_atlas(charset: str, cell_w: int, cell_h: int) -> np.ndarray:
    """Rendered glyph atlas sorted by measured ink coverage.

    Returns a (n, cell_h, cell_w) uint8 coverage atlas whose rows are
    ordered dark -> light so the luminance ramp is guaranteed monotonic
    for the chosen font.
    """
    font = _load_font(cell_h)
    atlas = np.zeros((len(charset), cell_h, cell_w), dtype=np.uint8)
    for i, ch in enumerate(charset):
        if ch in _BLOCK_PATTERNS:
            atlas[i] = _block_glyph(ch, cell_w, cell_h)
            continue
        img = Image.new("L", (cell_w, cell_h), 0)
        draw = ImageDraw.Draw(img)
        try:
            draw.text((cell_w / 2, cell_h / 2), ch, fill=255,
                      font=font, anchor="mm")
        except (ValueError, TypeError):
            # Bitmap fallback font: no anchor support — centre via bbox.
            bbox = draw.textbbox((0, 0), ch, font=font)
            w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
            draw.text(((cell_w - w) / 2 - bbox[0], (cell_h - h) / 2 - bbox[1]),
                      ch, fill=255, font=font)
        atlas[i] = np.asarray(img, dtype=np.uint8)

    order = np.argsort(atlas.astype(np.float32).mean(axis=(1, 2)), kind="stable")
    return atlas[order]


def _tint_colors(cells: np.ndarray, palette: list[tuple]) -> np.ndarray:
    """Per-cell palette colour matched by hue. cells: (gh, gw, 3) uint8.

    The glyph already encodes luminance, so each cell is brought to full
    brightness before matching and near-black entries are skipped;
    otherwise dark and mid tones would be drawn black on black.
    """
    pal = np.asarray(palette, dtype=np.float32)          # (k, 3)
    visible = pal[pal.max(axis=1) >= _MIN_TINT_VALUE]
    if len(visible):
        pal = visible
    rgb = cells.astype(np.float32)
    peak = rgb.max(axis=-1, keepdims=True)
    bright = np.where(peak > 0, rgb * (255.0 / np.maximum(peak, 1.0)), 255.0)
    dist = ((bright[..., None, :] - pal[None, None]) ** 2).sum(-1)
    return pal[dist.argmin(-1)].astype(np.uint8)         # (gh, gw, 3)


def render_ascii(
    img: Image.Image,
    method: str,
    cell: int,
    threshold: float = 128.0,
    palette: Optional[list[tuple]] = None,
    fg: tuple = (255, 255, 255),
    scale: float = 1.0,
) -> Image.Image:
    """Render *img* as ASCII art on a black background.

    cell       -- nominal cell height in pixels (width derived from it)
    threshold  -- 0-255 luminance bias; >128 darkens, <128 brightens
    palette    -- when given, glyphs are tinted with the palette colour
                  closest in hue to each cell; otherwise the flat *fg*
                  colour is used ("ASCII Full-Color" keeps original cell
                  colours)
    scale      -- resolution factor applied to the cell (video export)
    """
    charset = ASCII_CHARSETS.get(method, ASCII_CHARSETS["ASCII Standard"])
    cell_w, cell_h = _cell_geometry(cell, scale)
    atlas = _glyph_atlas(charset, cell_w, cell_h)

    rgb = img.convert("RGB")
    gw = max(1, rgb.width // cell_w)
    gh = max(1, rgb.height // cell_h)
    small = np.asarray(rgb.resize((gw, gh), Image.BOX))   # (gh, gw, 3) uint8

    # Luminance -> character index; threshold acts as a 0-255 bias.
    lum = small.astype(np.float32) @ _LUMA
    lum = np.clip(lum + (128.0 - float(threshold)), 0.0, 255.0)
    n = len(charset)
    idx = np.clip((lum / 255.0) * (n - 1) + 0.5, 0, n - 1).astype(np.int32)

    # (gh, gw, ch, cw) -> full-resolution glyph coverage (H, W) uint8
    alpha = atlas[idx].transpose(0, 2, 1, 3).reshape(gh * cell_h, gw * cell_w)

    if method in _FULL_COLOR_METHODS:
        cols = small
    elif palette is not None:
        cols = _tint_colors(small, palette)
    else:
        cols = None

    if cols is None:
        # Flat foreground colour: single 256x3 LUT gather, no float math.
        lut = (np.outer(np.arange(256, dtype=np.uint16),
                        np.asarray(fg, dtype=np.uint16)) // 255).astype(np.uint8)
        out = lut[alpha]
    else:
        col_big = np.repeat(np.repeat(cols, cell_h, axis=0), cell_w, axis=1)
        out = ((alpha[..., None].astype(np.uint16) * col_big) // 255).astype(np.uint8)

    return Image.fromarray(out)
