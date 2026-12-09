"""A second, independent handwriting reader, used as a check on the first.

Why: a vision model's self-reported confidence is a poor guide to whether it
misread something. Two models from different families that agree are rarely
both wrong in the same way, so where they disagree is where a person should
look (the consensus approach in the OCR-uncertainty research).

Default: Granite Docling V2 2B. On 40 real handwriting photos (GNHK) it was
the reader whose disagreement with Qwen best predicted Qwen's real errors
(Spearman 0.78), and it is already loaded for escalation. A Hugging Face repo
id (e.g. lightonai/LightOnOCR-3-0.8B) uses that model through transformers.
"""

from __future__ import annotations

import re
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from .config import Settings
from .granite import Granite


@dataclass
class Reading:
    text: str
    seconds: float
    error: str | None = None


def comparable(text: str) -> str:
    """Lower-case words only: markdown, our [illegible]/[word?] markers and
    punctuation don't count as disagreement."""
    text = re.sub(r"\[illegible\]|[\[\]?*_#>`|~-]", " ", text.lower())
    return " ".join(re.findall(r"[a-z0-9']+", text))


def disagreement(a: str, b: str) -> float:
    """0 = the two readings say the same thing, 1 = nothing in common."""
    from rapidfuzz.distance import Levenshtein

    a, b = comparable(a), comparable(b)
    if not a and not b:
        return 0.0
    return float(Levenshtein.normalized_distance(a, b))


class SecondReader:
    def __init__(self, cfg: Settings):
        self.repo = cfg.second_reader
        self.max_side = cfg.second_reader_max_side
        self._model = None
        self._proc = None
        self._granite: Granite | None = None
        if self.repo.startswith("granite_"):
            # Text only: otherwise Granite tags a cropped sticky note as a picture
            # and returns "<!-- image -->" plus a picture class instead of its words.
            self._granite = Granite(self.repo, cfg, tasks=["ocr"])

    @property
    def enabled(self) -> bool:
        return bool(self.repo)

    def _load(self) -> None:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self._model = AutoModelForImageTextToText.from_pretrained(self.repo, dtype=torch.bfloat16, device_map="auto")
        self._proc = AutoProcessor.from_pretrained(self.repo)

    def read(self, img: Image.Image) -> Reading:
        """Never raises: a failure comes back as Reading.error."""
        if self._granite is not None:
            return self._read_granite(img)
        t0 = time.perf_counter()
        try:
            import torch

            if self._model is None:
                self._load()
            img = img.convert("RGB")
            img.thumbnail((self.max_side, self.max_side))
            inputs = self._proc.apply_chat_template(
                [{"role": "user", "content": [{"type": "image", "image": img}]}],
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
                enable_thinking=False,
            ).to(self._model.device)
            with torch.inference_mode():
                out = self._model.generate(**inputs, max_new_tokens=2048, do_sample=False, repetition_penalty=1.05)
            text = self._proc.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            return Reading(text, round(time.perf_counter() - t0, 2))
        except Exception as e:  # missing weights, out of memory, ...
            return Reading("", round(time.perf_counter() - t0, 2), f"{type(e).__name__}: {e}"[:300])

    def _read_granite(self, img: Image.Image) -> Reading:
        t0 = time.perf_counter()
        try:
            with tempfile.TemporaryDirectory() as d:
                path = Path(d) / "page.png"
                img.convert("RGB").save(path)
                res = self._granite.convert(path)
            return Reading(res.markdown.strip(), round(time.perf_counter() - t0, 2), res.error)
        except Exception as e:
            return Reading("", round(time.perf_counter() - t0, 2), f"{type(e).__name__}: {e}"[:300])

    def close(self) -> None:
        if self._granite is not None:
            self._granite.close()
        if self._model is None:
            return
        import torch

        self._model = self._proc = None
        torch.cuda.empty_cache()
