"""Write per-page benchmark scores to benchmarks/ and print the review catch rates.

    uv run python scripts/export_results.py

Needs the cached engine outputs in bench/results*/ (made by bench.py / bench_printed.py).
Only scores are written, never the datasets' images or text.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path
from statistics import mean

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).resolve().parents[1] / "src")]
import bench  # noqa: E402

from koru_unfurl.second_reader import disagreement  # noqa: E402

OUT = bench.ROOT / "benchmarks"
BAD = 0.15  # a page with more than 15% of characters wrong counts as badly read


def gnhk() -> dict[str, dict[str, str]]:
    names = [p.stem for p in bench.images()]
    texts: dict[str, dict[str, str]] = {}
    rows = []
    for d in sorted(p for p in bench.RESULTS.iterdir() if p.is_dir() and not p.name.startswith("_")):
        for n in names:
            f = d / f"{n}.txt"
            if f.exists():
                hyp, ref = f.read_text(), bench.truth(n)
                texts.setdefault(d.name, {})[n] = hyp
                rows.append([n, d.name, round(bench.cer(ref, hyp), 4), round(bench.word_recall(ref, hyp), 4)])
    with (OUT / "gnhk_per_page.csv").open("w", newline="") as fh:
        csv.writer(fh).writerows([["image", "engine", "cer", "word_recall"], *rows])
    return texts


def catch_rates(texts: dict[str, dict[str, str]]) -> list[str]:
    stacks = [
        ("16 GB", "qwen", "granite_2b_ocr", 0.20),
        ("8 GB", "infinity2_flash", "granite_2b_ocr", 0.20),
        ("8 GB, stricter", "infinity2_flash", "granite_2b_ocr", 0.15),
        ("Granite only", "granite_2b", "granite_500m", 0.20),
    ]
    lines = ["| Setup | Reader | Checker | Threshold | Sent to review | Bad pages caught | CER of pages that pass |",
             "|---|---|---|---|---|---|---|"]
    for label, reader, checker, t in stacks:
        common = sorted(set(texts.get(reader, {})) & set(texts.get(checker, {})))
        if not common:
            continue
        flagged, bad, caught, passed = 0, 0, 0, []
        for n in common:
            err = bench.cer(bench.truth(n), texts[reader][n])
            flag = disagreement(texts[reader][n], texts[checker][n]) > t
            flagged += flag
            bad += err > BAD
            caught += flag and err > BAD
            if not flag:
                passed.append(err)
        lines.append(f"| {label} | {reader} | {checker} | {t:.2f} | {flagged}/{len(common)} | {caught} of {bad} "
                     f"| {mean(passed):.3f} |")
    return lines


def omnidoc() -> None:
    import bench_printed as bp
    from rapidfuzz.distance import Levenshtein

    stems = [p.stem for p in bp.images()]
    rows = []
    for d in sorted(p for p in bench.RESULTS.iterdir() if p.is_dir()):
        for s in stems:
            f = d / f"{s}.txt"
            if not f.exists():
                continue
            md = f.read_text()
            r, h = bench.norm(bp.truth_text(s)), bench.norm(bp.out_text(md))
            ned = Levenshtein.distance(r, h) / max(len(r), len(h), 1)
            tab = bp._found(bp.truth_cells(s), bp.out_cells(md))
            head = bp._found(bp.truth_titles(s), bp.out_headings(md), 80)
            rows.append([s, d.name, round(ned, 4), "" if tab is None else round(tab, 4), "" if head is None else round(head, 4)])
    with (OUT / "omnidoc_per_page.csv").open("w", newline="") as fh:
        csv.writer(fh).writerows([["page", "engine", "text_ned", "table_cells", "headings"], *rows])


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    print("\n".join(catch_rates(gnhk())))
    omnidoc()  # bench_printed swaps bench.RESULTS to the printed results on import
    print(f"wrote {OUT}/gnhk_per_page.csv and omnidoc_per_page.csv")
