"""Checks that decide whether Granite's output is good enough or must escalate."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

from .config import Settings
from .granite import GraniteResult

BAD_STOPS = {"length", "inference_error", "content_filter", "none"}


@dataclass
class Verdict:
    ok: bool
    coverage: float | None  # share of Tesseract's confident words found in the output
    reasons: list[str] = field(default_factory=list)


def tokens(text: str) -> set[str]:
    """Comparable tokens: words of 4+ letters, and numbers of 3+ digits with the
    punctuation stripped ("$2,422.00" -> "242200"), so numeric pages such as
    invoices and financial tables are checked too."""
    out = {t.lower() for t in re.findall(r"[A-Za-z][A-Za-z'-]{3,}", text)}
    for t in re.findall(r"\d[\d,./:-]*\d", text):
        digits = re.sub(r"\D", "", t)
        if len(digits) >= 3:
            out.add(digits)
    return out


def duplicate_line_ratio(md: str) -> float:
    lines = [ln.strip() for ln in md.splitlines() if ln.strip() and not set(ln.strip()) <= set("|-: ")]
    if len(lines) < 6:
        return 0.0
    counts = Counter(lines)
    return sum(c - 1 for c in counts.values() if c > 1) / len(lines)


def repeated_ngram(md: str, n: int = 8, times: int = 4) -> bool:
    """Decoder loops repeat the same run of words over and over."""
    words = md.split()
    grams = Counter(tuple(words[i:i + n]) for i in range(len(words) - n + 1))
    return bool(grams) and grams.most_common(1)[0][1] >= times


def ragged_tables(md: str) -> int:
    """Markdown tables whose rows have different cell counts."""
    bad, block = 0, []
    for ln in md.splitlines() + [""]:
        if ln.lstrip().startswith("|"):
            block.append(ln.count("|"))
        else:
            if len(block) > 1 and len(set(block)) > 1:
                bad += 1
            block = []
    return bad


def verify_granite(res: GraniteResult, ocr_vocab: set[str], ocr_words: int, cfg: Settings) -> Verdict:
    reasons: list[str] = []
    md = res.markdown.strip()
    if res.error:
        reasons.append(f"docling error: {res.error}")
    if res.stop_reason in BAD_STOPS:
        reasons.append(f"model stopped with '{res.stop_reason}'")
    if len(md) < 20 and ocr_words >= 10:
        reasons.append(f"almost no text, but OCR sees {ocr_words} words")
    dup = duplicate_line_ratio(md)
    if dup > cfg.max_duplicate_line_ratio:
        reasons.append(f"{dup:.0%} of lines repeated")
    if repeated_ngram(md):
        reasons.append("repeating phrase loop")
    coverage = None
    if len(ocr_vocab) >= 8:
        coverage = round(len(ocr_vocab & tokens(md)) / len(ocr_vocab), 3)
        if coverage < cfg.min_ocr_coverage:
            reasons.append(f"only {coverage:.0%} of OCR words found in output")
    if (n := ragged_tables(md)):
        reasons.append(f"{n} table(s) with uneven rows")
    return Verdict(not reasons, coverage, reasons)
