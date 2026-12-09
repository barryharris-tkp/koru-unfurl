"""Decide which route a page takes.

Tesseract is fast and reads printed text with high confidence, but it reads
handwriting poorly and with low confidence. That gap is the signal: many
confident words means printed, ink with few confident words means handwriting.
The confident words are kept and later used to check Granite's output.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

import pytesseract
from PIL import Image

from .config import Settings
from .preprocess import Prepared
from .verify import tokens


class Kind(StrEnum):
    PRINTED = "printed"  # typed/scanned documents -> Granite Docling
    MIXED = "mixed"  # printed form with handwriting -> Granite + vision LLM
    HANDWRITTEN = "handwritten"  # notebook pages, notes -> vision LLM
    STICKY_BOARD = "sticky_board"  # wall/whiteboard of sticky notes -> per-note vision LLM
    STICKY_NOTE = "sticky_note"  # a single sticky note -> vision LLM
    BLANK = "blank"


@dataclass
class PageSignals:
    kind: Kind
    words: int
    strong_words: int
    strong_ratio: float
    ocr_vocab: set[str] = field(default_factory=set)  # confident words, lowercased
    reason: str = ""


def ocr_signals(img: Image.Image, strong_conf: int) -> tuple[int, int, set[str]]:
    small = img.convert("L")
    if max(small.size) > 2000:
        s = 2000 / max(small.size)
        small = small.resize((int(small.width * s), int(small.height * s)))
    data = pytesseract.image_to_data(small, output_type=pytesseract.Output.DICT, config="--psm 3")
    words = strong = 0
    vocab: set[str] = set()
    for text, conf in zip(data["text"], data["conf"]):
        text = text.strip()
        if not text or float(conf) < 0:
            continue
        if not any(ch.isalnum() for ch in text):
            continue
        words += 1
        if float(conf) >= strong_conf:
            strong += 1
            vocab.update(tokens(text))
    return words, strong, vocab


def classify(prep: Prepared, cfg: Settings) -> PageSignals:
    words, strong, vocab = ocr_signals(prep.image, cfg.strong_word_conf)
    ratio = strong / words if words else 0.0

    def sig(kind: Kind, reason: str) -> PageSignals:
        return PageSignals(kind, words, strong, round(ratio, 3), vocab, reason)

    n = len(prep.stickies)
    looks_printed = strong >= cfg.printed_min_strong_words and ratio >= cfg.printed_min_strong_ratio
    # Coloured logos, stamps and highlighted boxes on a printed page look like
    # sticky notes. A page full of confident printed text with only a little
    # colour is a document, not a board.
    if looks_printed and prep.sticky_coverage < 0.25:
        n = 0
    if n == 1 and prep.sticky_coverage > 0.35:
        return sig(Kind.STICKY_NOTE, f"one note covering {prep.sticky_coverage:.0%}")
    if n >= 2 and prep.sticky_coverage >= 0.04:
        return sig(Kind.STICKY_BOARD, f"{n} sticky notes detected")
    if prep.ink_ratio < 0.004 and words < 3:
        return sig(Kind.BLANK, f"ink {prep.ink_ratio:.2%}")
    if looks_printed:
        # Lots of printed text, but a big share of low-confidence words on a
        # printed page usually means someone filled it in by hand.
        if words - strong >= 15 and ratio < 0.8:
            return sig(Kind.MIXED, f"{strong}/{words} confident words; many weak words")
        return sig(Kind.PRINTED, f"{strong}/{words} confident words")
    # A short page (contents, cover, separator title) whose words are nearly all
    # confident is print, however few words it has.
    if strong >= 5 and ratio >= 0.9:
        return sig(Kind.PRINTED, f"{strong}/{words} confident words (short page)")
    if ratio <= cfg.handwritten_max_strong_ratio or strong < 8:
        return sig(Kind.HANDWRITTEN, f"only {strong}/{words} confident words")
    return sig(Kind.MIXED, f"{strong}/{words} confident words (in between)")
