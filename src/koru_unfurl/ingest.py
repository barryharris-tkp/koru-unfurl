"""Find input files and turn them into page images."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import pypdfium2 as pdfium
from PIL import Image, ImageOps

try:  # iPhone photos arrive as HEIC.
    from pillow_heif import register_heif_opener

    register_heif_opener()
except ImportError:  # pragma: no cover
    pass

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp", ".heic", ".heif"}
PDF_EXTS = {".pdf"}


@dataclass
class SourcePage:
    source: Path
    page_no: int  # 1-based
    image: Image.Image


def discover(inputs: list[Path], exclude: Path | None = None) -> list[Path]:
    """Every supported file under the given files/folders, in stable order.
    The output folder is skipped so a run never re-reads its own page images."""
    skip = exclude.resolve() if exclude is not None else None

    def wanted(p: Path) -> bool:
        if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS | PDF_EXTS:
            return False
        if p.name.startswith("._"):  # macOS resource-fork files
            return False
        return skip is None or not p.resolve().is_relative_to(skip)

    found: list[Path] = []
    for item in inputs:
        if item.is_dir():
            found.extend(p for p in sorted(item.rglob("*")) if wanted(p))
        elif item.suffix.lower() in IMAGE_EXTS | PDF_EXTS:
            if wanted(item):
                found.append(item)
        else:
            raise ValueError(f"Unsupported file type: {item}")
    return found


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _fit(img: Image.Image, max_side: int) -> Image.Image:
    if max(img.size) <= max_side:
        return img
    scale = max_side / max(img.size)
    return img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS)


def load_pages(path: Path, dpi: int, max_side: int) -> Iterator[SourcePage]:
    if path.suffix.lower() in PDF_EXTS:
        pdf = pdfium.PdfDocument(str(path))
        try:
            for i in range(len(pdf)):
                img = pdf[i].render(scale=dpi / 72).to_pil().convert("RGB")
                yield SourcePage(path, i + 1, _fit(img, max_side))
        finally:
            pdf.close()
        return
    with Image.open(path) as im:
        # Multi-frame TIFFs are common from office scanners.
        for i in range(getattr(im, "n_frames", 1)):
            im.seek(i)
            # Phone photos carry their rotation in EXIF, not in the pixels.
            frame = ImageOps.exif_transpose(im.copy()).convert("RGB")
            yield SourcePage(path, i + 1, _fit(frame, max_side))
