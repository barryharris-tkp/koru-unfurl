"""Image clean-up: find the page in a photo, straighten it, find sticky notes."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image


@dataclass
class StickyNote:
    box: tuple[int, int, int, int]  # x, y, w, h in the page image
    color: str


@dataclass
class Prepared:
    image: Image.Image
    steps: list[str] = field(default_factory=list)
    stickies: list[StickyNote] = field(default_factory=list)
    sticky_coverage: float = 0.0  # share of the image covered by notes
    ink_ratio: float = 0.0  # share of dark pixels; ~0 means a blank page
    sharpness: float = 0.0  # variance of the Laplacian at 1000px; low means blurry


def _to_bgr(img: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


def _to_pil(bgr: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def _hue_name(h: float, s: float, v: float) -> str:
    # OpenCV hue runs 0-179.
    if h < 8 or h >= 165:
        return "pink" if s < 150 and v > 180 else "red"
    if h < 20:
        return "orange"
    if h < 35:
        return "yellow"
    if h < 85:
        return "green"
    if h < 130:
        return "blue"
    return "purple"


def find_stickies(bgr: np.ndarray) -> tuple[list[StickyNote], float]:
    """Saturated, roughly square, solid blobs: sticky notes on a pale wall."""
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = ((hsv[..., 1] > 70) & (hsv[..., 2] > 110)).astype(np.uint8) * 255
    k = max(3, min(h, w) // 150)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    # Handwriting leaves holes inside each note, but external contours ignore
    # holes. Don't close them with a big kernel: that welds neighbouring notes.
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    notes: list[StickyNote] = []
    covered = 0.0
    for c in contours:
        area = cv2.contourArea(c)
        if not (0.002 * h * w <= area <= 0.95 * h * w):
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        if not 0.4 <= bw / bh <= 2.5:
            continue
        hull = cv2.contourArea(cv2.convexHull(c)) or 1
        if area / hull < 0.85 or area / (bw * bh) < 0.70:
            continue
        roi = hsv[y:y + bh, x:x + bw][mask[y:y + bh, x:x + bw] > 0]
        hue, sat, val = (float(np.median(roi[:, i])) for i in range(3))
        notes.append(StickyNote((x, y, bw, bh), _hue_name(hue, sat, val)))
        covered += area
    # Reading order: top-to-bottom in bands, then left-to-right.
    if notes:
        band = int(np.median([n.box[3] for n in notes]) * 0.6) or 1
        notes.sort(key=lambda n: (n.box[1] // band, n.box[0]))
    return notes, covered / (h * w)


def _order_quad(pts: np.ndarray) -> np.ndarray:
    s, d = pts.sum(1), np.diff(pts, axis=1).ravel()
    return np.array([pts[s.argmin()], pts[d.argmin()], pts[s.argmax()], pts[d.argmax()]], dtype=np.float32)


def crop_page(bgr: np.ndarray) -> np.ndarray | None:
    """Perspective-correct a sheet of paper photographed on a darker surface."""
    h, w = bgr.shape[:2]
    scale = 1000 / max(h, w)
    small = cv2.resize(bgr, None, fx=scale, fy=scale) if scale < 1 else bgr.copy()
    scale = min(scale, 1.0)
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    edges = cv2.dilate(cv2.Canny(gray, 50, 150), np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    area_total = small.shape[0] * small.shape[1]
    for c in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
        approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
        if len(approx) == 4 and 0.30 * area_total < cv2.contourArea(approx) < 0.97 * area_total:
            quad = _order_quad(approx.reshape(4, 2).astype(np.float32) / scale)
            tl, tr, br, bl = quad
            out_w = int(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))
            out_h = int(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))
            dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], dtype=np.float32)
            return cv2.warpPerspective(bgr, cv2.getPerspectiveTransform(quad, dst), (out_w, out_h))
    return None


def skew_angle(gray: np.ndarray, limit: float = 8.0, step: float = 0.5) -> float:
    """Angle that makes text rows sharpest (projection-profile search)."""
    scale = 800 / max(gray.shape)
    small = cv2.resize(gray, None, fx=scale, fy=scale) if scale < 1 else gray
    ink = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    center = (ink.shape[1] / 2, ink.shape[0] / 2)
    best, best_score = 0.0, -1.0
    for angle in np.arange(-limit, limit + step, step):
        m = cv2.getRotationMatrix2D(center, angle, 1.0)
        rows = cv2.warpAffine(ink, m, (ink.shape[1], ink.shape[0])).sum(1, dtype=np.float64)
        score = float(np.var(rows))
        if score > best_score:
            best, best_score = float(angle), score
    return best


def rotate(bgr: np.ndarray, angle: float) -> np.ndarray:
    h, w = bgr.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(bgr, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def sharpness(gray: np.ndarray) -> float:
    """Focus measure: variance of the Laplacian, at a fixed 1000px long side so
    the score doesn't depend on camera resolution. Sharp phone photos of notes
    score 45+, the same photos with a 3px blur score under 45."""
    scale = 1000 / max(gray.shape)
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(small, cv2.CV_64F).var())


def prepare(img: Image.Image) -> Prepared:
    bgr = _to_bgr(img)
    steps: list[str] = []
    stickies, coverage = find_stickies(bgr)
    # A wall of notes is not a sheet of paper: don't crop or straighten it.
    if len(stickies) < 2 or coverage < 0.04:
        cropped = crop_page(bgr)
        if cropped is not None:
            bgr = cropped
            steps.append("page-crop")
        angle = skew_angle(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
        if abs(angle) >= 0.5:
            bgr = rotate(bgr, angle)
            steps.append(f"deskew {angle:+.1f}deg")
        if steps:
            # Find the notes again on the final image so their boxes line up.
            stickies, coverage = find_stickies(bgr)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    ink = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 15)
    return Prepared(_to_pil(bgr), steps, stickies, coverage, float((ink > 0).mean()), round(sharpness(gray), 1))


def mark_notes(img: Image.Image, notes: list[StickyNote]) -> Image.Image:
    """Draw a numbered red badge on each note so a vision model can refer to
    notes by number (set-of-mark prompting); models are poor at coordinates."""
    from PIL import ImageDraw, ImageFont

    out = img.copy()
    d = ImageDraw.Draw(out)
    r = max(18, int(np.median([max(n.box[2], n.box[3]) for n in notes]) * 0.09)) if notes else 18
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", int(r * 1.2))
    except OSError:
        font = ImageFont.load_default(int(r * 1.2))
    for i, n in enumerate(notes, 1):
        x, y, w, _ = n.box
        cx, cy = x + w - r, y + r
        d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(220, 20, 20), outline="white", width=3)
        d.text((cx, cy), str(i), fill="white", font=font, anchor="mm")
    return out


def crop_note(img: Image.Image, note: StickyNote, pad: float = 0.06) -> Image.Image:
    x, y, w, h = note.box
    px, py = int(w * pad), int(h * pad)
    return img.crop((max(0, x - px), max(0, y - py), min(img.width, x + w + px), min(img.height, y + h + py)))
