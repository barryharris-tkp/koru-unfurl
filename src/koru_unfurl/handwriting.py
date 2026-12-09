"""Handwriting and sticky notes through a local vision LLM (Ollama).

Granite Docling V2's own technical report lists handwriting as a weakness, so
handwritten material goes to a general vision model instead. It runs locally:
client notes never leave the machine.
"""

from __future__ import annotations

import base64
import io
import json
import math
import time
from dataclasses import dataclass, field
from typing import Any

import httpx
from PIL import Image

from .config import Settings

_RULES = (
    "Transcribe exactly what is written. Do not fix spelling, grammar or abbreviations, "
    "and do not add words that are not there. Write [illegible] for words you cannot read "
    "and put a ? after a word you are unsure of, like [Dave?]. If an area is blank, say "
    "nothing about it: never invent content for empty fields or lines."
)

PAGE_PROMPT = (
    "This is a photo or scan of handwritten notes. " + _RULES + " Keep the original line "
    "breaks, bullets, numbering, arrows (write ->) and indentation. Use markdown: '- ' for "
    "bullets, '~~text~~' for crossed-out text, and a markdown table if the notes contain a "
    "table. Give 'confidence' as your honest 0-1 estimate of how accurately you read it."
)

ANNOTATION_PROMPT = (
    "This is a printed document that someone has written on by hand (a filled-in form, "
    "checklist, or marked-up page). Ignore the printed text. List only the handwritten "
    "content: filled-in values, ticks, signatures (write [signature]), margin notes and "
    "corrections. For each, give the printed label or text it sits next to in 'near'. "
    + _RULES + " Give 'confidence' as your honest 0-1 estimate."
)

NOTE_PROMPT = (
    "This is one sticky note. " + _RULES + " Keep its line breaks. Give 'confidence' as "
    "your honest 0-1 estimate. If the note is blank, return empty text."
)

PAGE_SCHEMA = {
    "type": "object",
    "properties": {
        "markdown": {"type": "string"},
        "confidence": {"type": "number"},
    },
    "required": ["markdown", "confidence"],
}

ANNOTATION_SCHEMA = {
    "type": "object",
    "properties": {
        "annotations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"near": {"type": "string"}, "text": {"type": "string"}},
                "required": ["near", "text"],
            },
        },
        "confidence": {"type": "number"},
    },
    "required": ["annotations", "confidence"],
}

BOARD_PROMPT = (
    "This is a photo of a wall, whiteboard or flipchart with sticky notes. Each sticky "
    "note has been marked with a red circle containing a number. First list the "
    "headings or labels written directly on the board (column titles, category names, "
    "section headers), not the text on the notes. Then, for every numbered note, give "
    "the heading it is placed under, or an empty string if it is not under any heading. "
    + _RULES + " If there are no headings, return empty lists."
)

BOARD_SCHEMA = {
    "type": "object",
    "properties": {
        "headings": {"type": "array", "items": {"type": "string"}},
        "placements": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"note": {"type": "integer"}, "heading": {"type": "string"}},
                "required": ["note", "heading"],
            },
        },
        "confidence": {"type": "number"},
    },
    "required": ["headings", "placements", "confidence"],
}

NOTE_SCHEMA = {
    "type": "object",
    "properties": {"text": {"type": "string"}, "confidence": {"type": "number"}},
    "required": ["text", "confidence"],
}


@dataclass
class VisionResult:
    data: dict[str, Any]
    confidence: float
    uncertain_marks: int  # count of [illegible] and [word?] markers
    seconds: float
    model: str
    raw: str = ""
    errors: list[str] = field(default_factory=list)


def _b64(img: Image.Image, max_side: int = 1600) -> str:
    if max(img.size) > max_side:
        s = max_side / max(img.size)
        img = img.resize((int(img.width * s), int(img.height * s)), Image.LANCZOS)
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=92)
    return base64.b64encode(buf.getvalue()).decode()


def parse_confidence(value: Any) -> float:
    """0-1 from whatever the model returned: 0.9, 90, "90%", "high", NaN..."""
    if isinstance(value, str):
        value = {"high": 0.9, "medium": 0.6, "low": 0.3}.get(value.strip().lower(), value.strip().rstrip("%"))
    try:
        conf = float(value)
    except (TypeError, ValueError):
        return 0.0
    if math.isnan(conf):
        return 0.0
    if conf > 1:
        conf /= 100
    return min(max(conf, 0.0), 1.0)


def _count_marks(value: Any) -> int:
    text = json.dumps(value)
    return text.count("[illegible") + text.count("?]")


class VisionLLM:
    def __init__(self, cfg: Settings):
        self.cfg = cfg
        self.client = httpx.Client(base_url=cfg.ollama_url, timeout=cfg.ollama_timeout)

    def check(self) -> str | None:
        """None if the model is available, otherwise what is wrong."""
        try:
            r = self.client.post("/api/show", json={"model": self.cfg.vision_model})
        except httpx.HTTPError as e:
            return f"Ollama not reachable at {self.cfg.ollama_url}: {e}"
        if r.status_code != 200:
            return f"Ollama has no model {self.cfg.vision_model} (ollama pull it)"
        if "vision" not in r.json().get("capabilities", []):
            return f"{self.cfg.vision_model} is not a vision model"
        return None

    def _ask(self, prompt: str, schema: dict, img: Image.Image) -> VisionResult:
        """Never raises: a failed call comes back as a result with errors, which
        sends the page to the review queue instead of losing the whole run."""
        t0 = time.perf_counter()
        model = self.cfg.vision_model
        try:
            r = self.client.post(
                "/api/chat",
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": prompt, "images": [_b64(img)]}],
                    "format": schema,
                    "stream": False,
                    "think": False,
                    "options": {
                        "temperature": 0,
                        "num_ctx": self.cfg.vision_context,
                        "num_predict": self.cfg.vision_max_tokens,
                    },
                },
            )
            r.raise_for_status()
            raw = r.json()["message"]["content"]
        except (httpx.HTTPError, KeyError, ValueError) as e:
            return VisionResult({}, 0.0, 0, round(time.perf_counter() - t0, 2), model, "", [f"vision call failed: {e}"])
        seconds = round(time.perf_counter() - t0, 2)
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            data = None
        if not isinstance(data, dict):
            return VisionResult({}, 0.0, 0, seconds, model, raw, ["unparseable reply"])
        return VisionResult(data, parse_confidence(data.get("confidence")), _count_marks(data), seconds, model, raw)

    def page(self, img: Image.Image) -> VisionResult:
        return self._ask(PAGE_PROMPT, PAGE_SCHEMA, img)

    def annotations(self, img: Image.Image) -> VisionResult:
        return self._ask(ANNOTATION_PROMPT, ANNOTATION_SCHEMA, img)

    def note(self, img: Image.Image) -> VisionResult:
        return self._ask(NOTE_PROMPT, NOTE_SCHEMA, img)

    def board_labels(self, img: Image.Image) -> VisionResult:
        return self._ask(BOARD_PROMPT, BOARD_SCHEMA, img)

    def loaded(self) -> bool:
        try:
            r = self.client.get("/api/ps")
            wanted = {self.cfg.vision_model, self.cfg.synthesis_model}
            wanted |= {w + ":latest" for w in wanted if ":" not in w}
            return any(m.get("name") in wanted for m in r.json().get("models", []))
        except httpx.HTTPError:
            return False

    def unload(self) -> None:
        """Free the GPU memory Ollama holds so Granite has room."""
        for model in {self.cfg.vision_model, self.cfg.synthesis_model}:
            try:
                self.client.post("/api/generate", json={"model": model, "keep_alive": 0})
            except httpx.HTTPError:
                pass

    def text(self, prompt: str, schema: dict) -> dict[str, Any]:
        """Text-only call, used by the workshop synthesis step."""
        r = self.client.post(
            "/api/chat",
            json={
                "model": self.cfg.synthesis_model,
                "messages": [{"role": "user", "content": prompt}],
                "format": schema,
                "stream": False,
                "think": False,
                "options": {"temperature": 0.2, "num_ctx": self.cfg.text_context},
            },
        )
        r.raise_for_status()
        return json.loads(r.json()["message"]["content"])
