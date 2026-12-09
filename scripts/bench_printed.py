"""Benchmark document parsers on messy printed pages (OmniDocBench sample).

    uv run python scripts/bench_printed.py run granite_500m granite_2b infinity2_flash qwen_doc
    uv run python scripts/bench_printed.py score

Pages: 81 English pages from OmniDocBench (manuals, exam forms, slides,
magazines, a report), in bench/omnidoc/. Licence isn't stated on the dataset
card, so this is for internal benchmarking only: don't redistribute it.

Scores per page:
  text NED   edit distance of all text in reading order / length (lower is better)
  tables     share of ground-truth table cells found as cells in the output
  headings   share of ground-truth titles that came out as markdown headings
"""

from __future__ import annotations

import html
import json
import re
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).resolve().parents[1] / "src")]
import bench  # noqa: E402

DATA = bench.ROOT / "bench" / "omnidoc"
bench.RESULTS = bench.ROOT / "bench" / "results_printed"
SKIP = {"abandon", "page_number", "header", "footer", "figure", "page_footnote"}
PAGES = {Path(x["page_info"]["image_path"]).stem: x for x in json.loads((DATA / "sample.json").read_text())}


def images() -> list[Path]:
    return sorted(p for p in (DATA / "images").iterdir() if p.stem in PAGES)


bench.images = images


def engine_qwen_doc():
    """Qwen with a document-conversion prompt (the pipeline's prompt is for handwriting)."""
    from koru_unfurl.config import Settings
    from koru_unfurl.handwriting import PAGE_SCHEMA, VisionLLM

    prompt = (
        "Convert this document page to markdown. Keep the reading order. Use # headings for "
        "titles and section headings, markdown tables for tables, and lists for lists. "
        "Transcribe text exactly. Leave out page numbers, running headers and footers."
    )
    v = VisionLLM(Settings())
    return lambda p: v._ask(prompt, PAGE_SCHEMA, bench.load(p)).data.get("markdown", "")


bench.ENGINES["qwen_doc"] = engine_qwen_doc


# ---------- ground truth ----------
def _strip_tags(s: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", " ", s))


def truth_text(stem: str) -> str:
    dets = [d for d in PAGES[stem]["layout_dets"] if d["category_type"] not in SKIP and not d["category_type"].endswith("_mask")]
    dets.sort(key=lambda d: (d.get("order") is None, d.get("order") or 0))
    parts = []
    for d in dets:
        if d["category_type"] == "table":
            parts.append(_strip_tags(d.get("html") or ""))
        else:
            parts.append(d.get("text") or d.get("latex") or "")
    return "\n".join(p for p in parts if p.strip())


def truth_cells(stem: str) -> list[str]:
    cells = []
    for d in PAGES[stem]["layout_dets"]:
        if d["category_type"] == "table" and d.get("html"):
            cells += [bench.norm(_strip_tags(c)) for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", d["html"], re.S)]
    return [c for c in cells if c]


def truth_titles(stem: str) -> list[str]:
    return [bench.norm(d["text"]) for d in PAGES[stem]["layout_dets"] if d["category_type"] == "title" and (d.get("text") or "").strip()]


# ---------- output parsing ----------
def out_text(md: str) -> str:
    md = re.sub(r"<!--.*?-->", " ", md, flags=re.S)
    md = re.sub(r"^\s*\|?[\s:|-]+\|?\s*$", " ", md, flags=re.M)  # table separator rows
    return _strip_tags(md)


def out_cells(md: str) -> list[str]:
    cells = [bench.norm(_strip_tags(c)) for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", md, re.S)]
    for line in md.splitlines():
        if line.strip().startswith("|") and not re.fullmatch(r"[\s|:-]+", line):
            cells += [bench.norm(c) for c in line.strip().strip("|").split("|")]
    return [c for c in cells if c]


def out_headings(md: str) -> list[str]:
    return [bench.norm(m) for m in re.findall(r"^\s*#{1,6}\s+(.+)$", md, re.M)]


def _found(items: list[str], pool: list[str], cutoff: float = 85) -> float | None:
    from rapidfuzz import fuzz

    if not items:
        return None
    return sum(any(fuzz.ratio(i, p) >= cutoff for p in pool) for i in items) / len(items)


def score() -> None:
    from statistics import mean

    from rapidfuzz.distance import Levenshtein

    engines = sorted(d.name for d in bench.RESULTS.iterdir() if d.is_dir())
    stems = [p.stem for p in images()]
    print(f"{len(stems)} OmniDocBench pages ({sum(bool(truth_cells(s)) for s in stems)} with tables)\n")
    print(f"{'engine':<18}{'text NED':>9}{'tables':>8}{'headings':>10}{'s/page':>8}{'VRAM GB':>9}")
    for e in engines:
        ned, tab, head = [], [], []
        for s in stems:
            f = bench.RESULTS / e / f"{s}.txt"
            if not f.exists():
                continue
            md = f.read_text()
            r, h = bench.norm(truth_text(s)), bench.norm(out_text(md))
            ned.append(Levenshtein.distance(r, h) / max(len(r), len(h), 1))
            t = _found(truth_cells(s), out_cells(md))
            if t is not None:
                tab.append(t)
            hd = _found(truth_titles(s), out_headings(md), 80)
            if hd is not None:
                head.append(hd)
        if not ned:
            continue
        timing = bench.RESULTS / e / "_timing.json"
        tj = json.loads(timing.read_text()) if timing.exists() else {}
        vram = tj.get("vram_gb")
        print(f"{e:<18}{mean(ned):>9.3f}{mean(tab) if tab else float('nan'):>8.2f}{mean(head) if head else float('nan'):>10.2f}"
              f"{tj.get('seconds_per_page', float('nan')):>8.1f}{vram if vram is not None else float('nan'):>9}  (n={len(ned)})")


if __name__ == "__main__":
    cmd, *rest = sys.argv[1:] or ["score"]
    bench.run(rest) if cmd == "run" else score()
