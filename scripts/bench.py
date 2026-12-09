"""Benchmark transcription engines on GNHK (real handwritten notes, CC-BY-4.0).

    uv run python scripts/bench.py run  qwen granite_2b granite_500m tesseract
    uv run python scripts/bench.py score

Outputs are cached in bench/results/<engine>/<image>.txt so each engine runs
once; `score` compares them with the ground truth and with each other.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "bench" / "gnhk"
RESULTS = ROOT / "bench" / "results"
SPECIAL = re.compile(r"^%[A-Z]+%$")  # GNHK markers: %math%, %SC%, %NA% ...


# ---------- ground truth ----------
def truth(name: str) -> str:
    words = json.loads((DATA / f"{name}.json").read_text())
    lines: dict[int, list[tuple[float, str]]] = {}
    for w in words:
        t = w["text"].strip()
        if not t or SPECIAL.match(t):
            continue
        p = w["polygon"]
        lines.setdefault(w["line_idx"], []).append(((p["x0"] + p["x3"]) / 2, t))
    return "\n".join(" ".join(t for _, t in sorted(ws)) for _, ws in sorted(lines.items()))


def norm(text: str) -> str:
    text = re.sub(r"[*_#>`|~]|\[illegible\]|\?\]|\[", " ", text)  # markdown and our markers
    return " ".join(text.lower().split())


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", norm(text))


def cer(ref: str, hyp: str) -> float:
    from rapidfuzz.distance import Levenshtein

    r, h = norm(ref), norm(hyp)
    return Levenshtein.distance(r, h) / max(1, len(r))


def word_recall(ref: str, hyp: str) -> float:
    from collections import Counter

    r, h = Counter(words(ref)), Counter(words(hyp))
    return sum((r & h).values()) / max(1, sum(r.values()))


# ---------- engines ----------
def images() -> list[Path]:
    return sorted(DATA.glob("*.jpg"))


def load(p: Path):
    from koru_unfurl.ingest import load_pages

    return next(load_pages(p, 200, 2400)).image


def engine_qwen():
    from koru_unfurl.config import Settings
    from koru_unfurl.handwriting import VisionLLM

    v = VisionLLM(Settings())
    return lambda p: (lambda r: r.data.get("markdown", ""))(v.page(load(p)))


def engine_granite(preset: str, tasks: list[str] | None = None):
    def make():
        from koru_unfurl.config import Settings
        from koru_unfurl.granite import Granite

        g = Granite(preset, Settings(), tasks=tasks)
        tmp = RESULTS / "_tmp.png"

        def run(p: Path) -> str:
            load(p).save(tmp)
            return g.convert(tmp).markdown

        run.close = g.close
        return run

    return make


def engine_tesseract():
    import pytesseract

    return lambda p: pytesseract.image_to_string(load(p).convert("L"))


def engine_hf(repo: str, prompt: str, max_side: int = 2048, max_new_tokens: int = 4096):
    """Qwen3.5-family OCR models (LightOnOCR-3, Infinity-Parser2) via transformers."""

    def make():
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        model = AutoModelForImageTextToText.from_pretrained(repo, dtype=torch.bfloat16, device_map="auto")
        proc = AutoProcessor.from_pretrained(repo)

        def run(p: Path) -> str:
            img = load(p).convert("RGB")
            img.thumbnail((max_side, max_side))
            content = [{"type": "image", "image": img}]
            if prompt:
                content.append({"type": "text", "text": prompt})
            inputs = proc.apply_chat_template(
                [{"role": "user", "content": content}],
                add_generation_prompt=True, tokenize=True, return_dict=True,
                return_tensors="pt", enable_thinking=False,
            ).to(model.device)
            with torch.inference_mode():
                out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, repetition_penalty=1.05)
            return proc.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)

        def close():
            nonlocal model
            del model
            torch.cuda.empty_cache()

        run.close = close
        return run

    return make


ENGINES = {
    "granite_2b_ocr": engine_granite("granite_docling_v2_2b", ["ocr"]),
    "lighton3_0.8b": engine_hf("lightonai/LightOnOCR-3-0.8B", ""),
    "lighton3_4b": engine_hf("lightonai/LightOnOCR-3-4B", ""),
    "infinity2_flash": engine_hf("infly/Infinity-Parser2-Flash", "Please transform the document's contents into Markdown format."),
    "qwen": engine_qwen,
    "granite_2b": engine_granite("granite_docling_v2_2b"),
    "granite_500m": engine_granite("granite_docling_v2_500m"),
    "tesseract": engine_tesseract,
}


def vram_gb(name: str) -> float | None:
    """Peak GPU memory the engine used: torch's peak for in-process models,
    Ollama's reported VRAM for the Ollama model."""
    if name.startswith("qwen"):
        import httpx

        models = httpx.get("http://localhost:11434/api/ps").json().get("models", [])
        return round(max((m.get("size_vram", 0) for m in models), default=0) / 1e9, 1) or None
    if "torch" in sys.modules:
        import torch

        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_reserved() / 1e9, 1)
    return None


def run(names: list[str]) -> None:
    limit = int(os.environ.get("BENCH_LIMIT", "0")) or None
    for name in names:
        out = RESULTS / name
        out.mkdir(parents=True, exist_ok=True)
        todo = [p for p in images() if not (out / f"{p.stem}.txt").exists()][:limit]
        if not todo:
            print(f"{name}: cached")
            continue
        fn = ENGINES[name]()
        t0 = time.perf_counter()
        for i, p in enumerate(todo, 1):
            try:
                text = fn(p)
            except Exception as e:  # keep going; not cached, so a rerun retries it
                print(f"  {p.stem}: {type(e).__name__}: {e}")
                continue
            (out / f"{p.stem}.txt").write_text(text)
            print(f"  {name} {i}/{len(todo)}", end="\r")
        per = (time.perf_counter() - t0) / len(todo)
        (out / "_timing.json").write_text(json.dumps({"seconds_per_page": round(per, 2), "vram_gb": vram_gb(name)}))
        print(f"{name}: {len(todo)} pages, {per:.1f}s/page")
        if hasattr(fn, "close"):
            fn.close()


def score() -> None:
    from statistics import mean, median

    engines = sorted(d.name for d in RESULTS.iterdir() if d.is_dir() and not d.name.startswith("_"))
    names = [p.stem for p in images()]
    print(f"{len(names)} GNHK images\n")
    print(f"{'engine':<22}{'mean CER':>9}{'median':>8}{'word recall':>13}{'s/page':>8}")
    per_engine: dict[str, dict[str, float]] = {}
    for e in engines:
        cers, recs = {}, []
        for n in names:
            f = RESULTS / e / f"{n}.txt"
            if not f.exists():
                continue
            hyp, ref = f.read_text(), truth(n)
            cers[n] = cer(ref, hyp)
            recs.append(word_recall(ref, hyp))
        if not cers:
            continue
        per_engine[e] = cers
        t = RESULTS / e / "_timing.json"
        secs = json.loads(t.read_text())["seconds_per_page"] if t.exists() else float("nan")
        print(f"{e:<22}{mean(cers.values()):>9.3f}{median(cers.values()):>8.3f}{mean(recs):>13.3f}{secs:>8.1f}")

    # Does disagreement between two readers predict the primary reader's real error?
    pairs = [(a, b) for a in per_engine for b in per_engine if a < b]
    if pairs:
        from scipy.stats import spearmanr

        print("\nDisagreement between two readers vs. each reader's true CER (Spearman rho):")
        for a, b in pairs:
            common = [n for n in names if n in per_engine[a] and n in per_engine[b]]
            dis = [cer((RESULTS / a / f"{n}.txt").read_text(), (RESULTS / b / f"{n}.txt").read_text()) for n in common]
            ra = spearmanr(dis, [per_engine[a][n] for n in common]).statistic
            rb = spearmanr(dis, [per_engine[b][n] for n in common]).statistic
            print(f"  {a} vs {b}: predicts {a} error rho={ra:.2f}, {b} error rho={rb:.2f}")


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "src"))
    cmd, *rest = sys.argv[1:] or ["score"]
    run(rest) if cmd == "run" else score()
