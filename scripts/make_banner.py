"""Draw the README header (docs/banner.png) in the Koru AI Brand System v1.

    uv run python scripts/make_banner.py

Night Green ground, the reversed logo (the only version allowed on dark grounds),
Geist Bold title with tight tracking, Geist Mono label, one pixel field anchored
in the bottom-right corner, away from the logo. No gradients.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "src" / "koru_unfurl" / "static"
OUT = ROOT / "docs" / "banner.png"

W, H = 2400, 760  # shown at half size on GitHub, so it stays sharp
# Forest and Leaf, lifted one step so they read on Night Green.
NIGHT, TEXT, SOFT, FOREST, LEAF = "#071E16", "#F4F5EF", "#BCCDC3", (21, 112, 82), (52, 132, 64)


def font(name: str, size: int, weight: int) -> ImageFont.FreeTypeFont:
    f = ImageFont.truetype(str(STATIC / "fonts" / name), size)
    try:
        f.set_variation_by_axes([weight])
    except OSError:
        pass  # static font: weight is fixed
    return f


def tracked(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, f: ImageFont.FreeTypeFont,
            fill: str, tracking: float) -> int:
    """Draw with letter-spacing (in px); returns the x where the text ends."""
    x, y = xy
    for ch in text:
        draw.text((x, y), ch, font=f, fill=fill)
        x += f.getlength(ch) + tracking
    return int(x - tracking)


def pixel_field(img: Image.Image, right: int, bottom: int, cols: int = 12, rows: int = 6,
                size: int = 34, gap: int = 9) -> None:
    """Squares fading away from the bottom-right corner, blended onto Night Green."""
    draw = ImageDraw.Draw(img)
    bg = (7, 30, 22)
    for r in range(rows):
        for c in range(cols):
            d = (cols - 1 - c) / (cols - 1) + (rows - 1 - r) / (rows - 1) * 0.9
            a = max(0.0, 1 - d / 1.9) ** 1.5
            if a < 0.07:
                continue
            base = LEAF if (r + c) % 5 == 0 else FOREST
            col = tuple(round(bg[i] + (base[i] - bg[i]) * a) for i in range(3))
            x = right - (cols - c) * (size + gap) + gap
            y = bottom - (rows - r) * (size + gap) + gap
            draw.rounded_rectangle((x, y, x + size, y + size), radius=6, fill=col)


def main() -> None:
    img = Image.new("RGB", (W, H), NIGHT)
    pixel_field(img, right=W - 90, bottom=H - 90)
    draw = ImageDraw.Draw(img)

    logo = Image.open(STATIC / "brand" / "koru-ai-reversed.png").convert("RGBA")
    lh = 74
    logo = logo.resize((round(logo.width * lh / logo.height), lh), Image.LANCZOS)
    img.paste(logo, (130, 110), logo)

    mono = font("GeistMono-Variable.woff2", 30, 500)
    tracked(draw, (136, 262), "HANDWRITING · STICKY NOTES · FORMS · BINDERS", mono, SOFT, 30 * 0.12)

    title = font("Geist-Variable.woff2", 190, 700)
    tracked(draw, (124, 300), "Unfurl", title, TEXT, -190 * 0.03)

    body = font("Geist-Variable.woff2", 52, 400)
    draw.text((132, 540), "Paper in. AI-ready out.", font=body, fill=TEXT)
    small = font("Geist-Variable.woff2", 34, 400)
    draw.text((134, 616), "Local document AI. Runs on your machine, and nothing is uploaded.", font=small, fill=SOFT)

    OUT.parent.mkdir(exist_ok=True)
    img.save(OUT, optimize=True)
    print(f"wrote {OUT} ({W}x{H})")


if __name__ == "__main__":
    main()
