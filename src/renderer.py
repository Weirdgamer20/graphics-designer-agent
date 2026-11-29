"""1280x720 YouTube Thumbnail Renderer using Pillow."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

from src.designer_agent import ThumbnailDesignSpec

CANVAS_WIDTH = 1280
CANVAS_HEIGHT = 720

WINDOWS_FONT_CANDIDATES_BOLD = [
    r"C:\Windows\Fonts\impact.ttf",
    r"C:\Windows\Fonts\ariblk.ttf",
    r"C:\Windows\Fonts\seguibl.ttf",
    r"C:\Windows\Fonts\bahnschrift.ttf",
    r"C:\Windows\Fonts\calibrib.ttf",
    r"C:\Windows\Fonts\arialbd.ttf",
]

WINDOWS_FONT_CANDIDATES_SANS = [
    r"C:\Windows\Fonts\segoeui.ttf",
    r"C:\Windows\Fonts\bahnschrift.ttf",
    r"C:\Windows\Fonts\calibri.ttf",
    r"C:\Windows\Fonts\arial.ttf",
]


def _load_font(candidates: Iterable[str], size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    hex_color = hex_color.lstrip("#")
    return tuple(int(hex_color[i : i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]


def _draw_gradient_bg(
    width: int, height: int, c1: tuple[int, int, int], c2: tuple[int, int, int]
) -> Image.Image:
    """Create a smooth diagonal gradient background."""
    base = Image.new("RGBA", (width, height))
    draw = ImageDraw.Draw(base)
    for y in range(height):
        t = y / max(1, height - 1)
        r = int(c1[0] * (1 - t) + c2[0] * t)
        g = int(c1[1] * (1 - t) + c2[1] * t)
        b = int(c1[2] * (1 - t) + c2[2] * t)
        draw.line([(0, y), (width, y)], fill=(r, g, b, 255))
    return base


def _draw_radial_glow(
    img: Image.Image, center: tuple[int, int], radius: int, color: tuple[int, int, int], alpha: int = 130
) -> None:
    """Composite a soft radial spotlight glow onto the image."""
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    cx, cy = center
    for step in range(12, 0, -1):
        frac = step / 12
        cur_r = int(radius * frac)
        cur_a = int(alpha * (1 - frac) ** 1.4)
        draw.ellipse(
            [cx - cur_r, cy - cur_r, cx + cur_r, cy + cur_r],
            fill=(color[0], color[1], color[2], cur_a),
        )
    blurred = overlay.filter(ImageFilter.GaussianBlur(radius=35))
    img.alpha_composite(blurred)


def _draw_subtle_grid(img: Image.Image, spacing: int = 64, alpha: int = 22) -> None:
    """Draw a Swiss/Modernist structural grid overlay."""
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    for x in range(0, img.width, spacing):
        draw.line([(x, 0), (x, img.height)], fill=(255, 255, 255, alpha), width=1)
    for y in range(0, img.height, spacing):
        draw.line([(0, y), (img.width, y)], fill=(255, 255, 255, alpha), width=1)
    img.alpha_composite(overlay)


def _wrap_text_to_width(
    draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, max_width: int
) -> list[str]:
    words = text.split()
    if not words:
        return []
    lines: list[str] = []
    current = words[0]
    for word in words[1:]:
        candidate = f"{current} {word}"
        bbox = draw.textbbox((0, 0), candidate, font=font)
        if (bbox[2] - bbox[0]) <= max_width:
            current = candidate
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines


def _draw_text_with_shadow(
    img: Image.Image,
    xy: tuple[int, int],
    text: str,
    font: ImageFont.ImageFont,
    fill: tuple[int, int, int, int],
    shadow_offset: tuple[int, int] = (5, 6),
    stroke_width: int = 3,
    stroke_fill: tuple[int, int, int, int] = (0, 0, 0, 220),
) -> None:
    shadow_layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    s_draw = ImageDraw.Draw(shadow_layer)
    s_draw.text(
        (xy[0] + shadow_offset[0], xy[1] + shadow_offset[1]),
        text,
        font=font,
        fill=(0, 0, 0, 190),
    )
    shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(radius=6))
    img.alpha_composite(shadow_layer)

    draw = ImageDraw.Draw(img)
    draw.text(
        xy,
        text,
        font=font,
        fill=fill,
        stroke_width=stroke_width,
        stroke_fill=stroke_fill,
    )


def _composite_subject_image(
    canvas: Image.Image,
    subject_path: Path,
    box: tuple[int, int, int, int],
    accent_rgb: tuple[int, int, int],
) -> None:
    """Place a user-supplied subject/screenshot inside a framed card or cutout."""
    bx, by, bw, bh = box
    src = Image.open(subject_path).convert("RGBA")
    src.thumbnail((bw, bh), Image.Resampling.LANCZOS)
    px = bx + (bw - src.width) // 2
    py = by + (bh - src.height) // 2

    # Drop shadow + accent rim
    card = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    c_draw = ImageDraw.Draw(card)
    pad = 10
    c_draw.rounded_rectangle(
        [px - pad, py - pad, px + src.width + pad, py + src.height + pad],
        radius=22,
        fill=(15, 18, 28, 220),
        outline=(*accent_rgb, 255),
        width=5,
    )
    canvas.alpha_composite(card)
    canvas.alpha_composite(src, dest=(px, py))


def _draw_abstract_focal_graphic(
    canvas: Image.Image,
    center: tuple[int, int],
    accent_rgb: tuple[int, int, int],
    accent_alt_rgb: tuple[int, int, int],
) -> None:
    """Draw a crisp geometric focal emblem when no external subject image is provided."""
    cx, cy = center
    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # Outer concentric rings
    for r, w, col in [
        (190, 4, (*accent_rgb, 110)),
        (150, 8, (*accent_rgb, 200)),
        (110, 3, (*accent_alt_rgb, 180)),
    ]:
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=col, width=w)

    # Dynamic diagonal accent bars (Modernist graphic motif)
    draw.rounded_rectangle(
        [cx - 85, cy - 85, cx + 85, cy + 85],
        radius=28,
        fill=(*accent_rgb, 45),
        outline=(*accent_rgb, 255),
        width=5,
    )
    # Play/arrow focal vector inside
    tri = [(cx - 24, cy - 40), (cx - 24, cy + 40), (cx + 46, cy)]
    draw.polygon(tri, fill=(*accent_alt_rgb, 240))
    canvas.alpha_composite(overlay)


def _prepare_full_bleed_bg(bg_path: Path, width: int, height: int, bright: bool = False) -> Image.Image:
    """Resize/crop a background image to cover 1280x720 and enhance vibrancy."""
    src = Image.open(bg_path).convert("RGBA")
    scale = max(width / src.width, height / src.height)
    resized = src.resize((int(src.width * scale), int(src.height * scale)), Image.Resampling.LANCZOS)
    left = (resized.width - width) // 2
    top = (resized.height - height) // 2
    canvas = resized.crop((left, top, left + width, top + height))

    if bright:
        rgb = ImageEnhance.Color(canvas.convert("RGB")).enhance(1.28)
        rgb = ImageEnhance.Brightness(rgb).enhance(1.04)
        return rgb.convert("RGBA")

    # Left-to-right dark gradient scrim so display typography stays legible over dark scenes
    scrim = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    s_draw = ImageDraw.Draw(scrim)
    scrim_width = int(width * 0.72)
    for x in range(scrim_width):
        t = 1.0 - (x / scrim_width)
        alpha = int(215 * (t ** 1.15))
        s_draw.line([(x, 0), (x, height)], fill=(8, 10, 18, alpha))
    canvas.alpha_composite(scrim)
    return canvas


def render_thumbnail(
    spec: ThumbnailDesignSpec,
    output_path: Path,
    subject_image_path: Path | None = None,
    bg_image_path: Path | None = None,
) -> Path:
    """Render a 1280x720 YouTube thumbnail PNG from a ThumbnailDesignSpec."""
    bg1 = _hex_to_rgb(spec.palette["bg_primary"])
    bg2 = _hex_to_rgb(spec.palette["bg_secondary"])
    accent = _hex_to_rgb(spec.palette["accent"])
    accent_alt = _hex_to_rgb(spec.palette["accent_alt"])
    text_rgb = _hex_to_rgb(spec.palette["text_primary"])
    muted_rgb = _hex_to_rgb(spec.palette["text_muted"])
    badge_bg = _hex_to_rgb(spec.palette["badge_bg"])
    badge_text = _hex_to_rgb(spec.palette["badge_text"])

    is_bright = bool(spec.palette.get("bright", False))
    if bg_image_path and bg_image_path.exists():
        canvas = _prepare_full_bleed_bg(bg_image_path, CANVAS_WIDTH, CANVAS_HEIGHT, bright=is_bright)
    else:
        canvas = _draw_gradient_bg(CANVAS_WIDTH, CANVAS_HEIGHT, bg1, bg2)
        _draw_subtle_grid(canvas, spacing=64, alpha=18)

        if spec.layout == "editorial_bold":
            # Swiss modernist left accent bar + geometric block
            draw = ImageDraw.Draw(canvas)
            draw.rectangle([0, 0, 28, CANVAS_HEIGHT], fill=(*accent, 255))
            draw.rectangle([820, 0, CANVAS_WIDTH, CANVAS_HEIGHT], fill=(*accent, 35))
            _draw_radial_glow(canvas, (980, 320), 340, accent, alpha=110)
        elif spec.layout == "before_after":
            overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
            o_draw = ImageDraw.Draw(overlay)
            o_draw.polygon(
                [(640, 0), (CANVAS_WIDTH, 0), (CANVAS_WIDTH, CANVAS_HEIGHT), (560, CANVAS_HEIGHT)],
                fill=(*accent, 42),
            )
            o_draw.line([(640, 0), (560, CANVAS_HEIGHT)], fill=(*accent_alt, 255), width=8)
            canvas.alpha_composite(overlay)
            _draw_radial_glow(canvas, (940, 340), 320, accent_alt, alpha=110)
        elif spec.layout == "hero_spotlight":
            _draw_radial_glow(canvas, (640, 340), 460, accent, alpha=140)
        else:
            # split_contrast default
            _draw_radial_glow(canvas, (960, 340), 380, accent, alpha=135)
            _draw_radial_glow(canvas, (260, 560), 260, accent_alt, alpha=65)

    # Focal visual on right (skip abstract emblem if a full-bleed AI background is already provided)
    if subject_image_path and subject_image_path.exists():
        _composite_subject_image(canvas, subject_image_path, (720, 100, 490, 490), accent)
    elif not (bg_image_path and bg_image_path.exists()):
        focal_x = 965 if spec.layout != "hero_spotlight" else 980
        _draw_abstract_focal_graphic(canvas, (focal_x, 330), accent, accent_alt)

    # Typography setup
    draw = ImageDraw.Draw(canvas)
    badge_font = _load_font(WINDOWS_FONT_CANDIDATES_BOLD, 30)
    sub_font = _load_font(WINDOWS_FONT_CANDIDATES_SANS, 34)

    # Kicker badge (top-left safe margin)
    margin_x = 72
    cur_y = 78
    if spec.kicker_badge:
        b_bbox = draw.textbbox((0, 0), spec.kicker_badge, font=badge_font)
        bw = (b_bbox[2] - b_bbox[0]) + 36
        bh = (b_bbox[3] - b_bbox[1]) + 22
        draw.rounded_rectangle(
            [margin_x, cur_y, margin_x + bw, cur_y + bh],
            radius=10,
            fill=(*badge_bg, 255),
        )
        draw.text(
            (margin_x + 18, cur_y + 8),
            spec.kicker_badge,
            font=badge_font,
            fill=(*badge_text, 255),
        )
        cur_y += bh + 32

    # Primary Hook Text (auto-fit font size so 2-4 words fill the left/main zone boldly)
    max_text_width = 620 if spec.layout != "hero_spotlight" else 760
    font_size = 118
    lines: list[str] = []
    display_font = _load_font(WINDOWS_FONT_CANDIDATES_BOLD, font_size)
    while font_size >= 62:
        display_font = _load_font(WINDOWS_FONT_CANDIDATES_BOLD, font_size)
        lines = _wrap_text_to_width(draw, spec.hook_text, display_font, max_text_width)
        if len(lines) <= 3:
            break
        font_size -= 8

    line_height = int(font_size * 1.14)
    for idx, line in enumerate(lines):
        # Highlight the last line in accent_alt or keep crisp white for contrast
        color = (*accent, 255) if (idx == len(lines) - 1 and len(lines) > 1) else (*text_rgb, 255)
        _draw_text_with_shadow(
            canvas,
            (margin_x, cur_y),
            line,
            font=display_font,
            fill=color,
            stroke_width=9 if is_bright else 3,
            stroke_fill=(15, 23, 42, 255) if is_bright else (0, 0, 0, 220),
        )
        cur_y += line_height

    # Optional sub-label
    if spec.sub_label:
        cur_y = min(cur_y + 18, CANVAS_HEIGHT - 95)
        _draw_text_with_shadow(
            canvas,
            (margin_x, cur_y),
            spec.sub_label,
            font=sub_font,
            fill=(*muted_rgb, 255),
            shadow_offset=(2, 3),
            stroke_width=1,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(output_path, format="PNG", optimize=True)
    return output_path
