"""Settings for a DocScan run, loaded from an optional docscan.yaml."""

from __future__ import annotations

import os
from dataclasses import dataclass, field, fields
from pathlib import Path
from urllib.parse import urlparse

import yaml

PIPELINE_VERSION = "2"


@dataclass
class Settings:
    # Granite Docling presets (docling's built-in preset ids).
    # 2B beat 500M on 81 OmniDocBench pages (tables 0.83 vs 0.77, headings 0.78 vs 0.72)
    # at 10% more time; set both to granite_docling_v2_500m on a 4 GB card.
    default_preset: str = "granite_docling_v2_2b"
    escalation_preset: str = "granite_docling_v2_2b"
    # "transformers" runs in-process on the GPU; "api" calls a vLLM /
    # OpenAI-compatible server at docling_api_url (useful on a shared GPU box).
    docling_engine: str = "transformers"
    docling_api_url: str = "http://localhost:8000/v1/chat/completions"

    # Local vision LLM for handwriting and sticky notes (Ollama).
    ollama_url: str = "http://localhost:11434"
    vision_model: str = "qwen4:35b-a3b-q4_K_M"
    # Text model for the workshop synthesis step (can be the same model).
    synthesis_model: str = "qwen4:35b-a3b-q4_K_M"
    text_context: int = 32768  # Ollama context for text-only calls (binder sections can be long)
    ollama_timeout: float = 600.0
    # Ask for a small context on image calls. A server-wide default such as 64K
    # makes the KV cache crowd the weights off the GPU, and calls then crawl on the CPU.
    vision_context: int = 8192
    vision_max_tokens: int = 3072  # also stops a JSON decoder loop

    # Page classification thresholds (Tesseract word confidence).
    strong_word_conf: int = 80
    printed_min_strong_words: int = 20
    printed_min_strong_ratio: float = 0.55
    handwritten_max_strong_ratio: float = 0.30

    # Verifier thresholds for Granite output.
    min_ocr_coverage: float = 0.60  # share of confident OCR words found in output
    max_duplicate_line_ratio: float = 0.35

    # Handwriting results below this confidence go to the review queue.
    review_confidence: float = 0.75
    min_sharpness: float = 25.0  # below this a photo is flagged as blurry
    # Second, independent reader for handwriting; "" turns it off.
    second_reader: str = "granite_docling_v2_2b"  # or a Hugging Face OCR repo id
    second_reader_max_side: int = 2048
    # Share of characters the two readers may differ on. 0.20 sent 10 of 40 GNHK
    # photos to review and caught 8 of the 9 Qwen misread badly.
    max_disagreement: float = 0.20

    # Files whose name matches any of these globs skip the 500M and go
    # straight to the 2B (high-stakes documents).
    critical_globs: list[str] = field(default_factory=list)

    # Client material must not leave this machine. Endpoints on other hosts are
    # refused unless this is set (e.g. a GPU box you control on Tailscale).
    allow_remote_endpoints: bool = False

    render_dpi: int = 200
    max_image_side: int = 2400

    @classmethod
    def load(cls, path: Path | None) -> "Settings":
        if path is None:
            default = Path("docscan.yaml")
            path = default if default.exists() else None
        data = (yaml.safe_load(path.read_text()) or {}) if path else {}
        known = {f.name: f for f in fields(cls)}
        unknown = set(data) - set(known)
        if unknown:
            raise ValueError(f"Unknown settings in {path}: {sorted(unknown)}")
        # DOCSCAN_<SETTING> environment variables win over the file (handy in Docker).
        for name, f in known.items():
            raw = os.environ.get(f"DOCSCAN_{name.upper()}")
            if raw is not None:
                data[name] = yaml.safe_load(raw) if f.type not in ("str", str) else raw
        cfg = cls(**data)
        cfg.check_local()
        return cfg

    def check_local(self) -> None:
        # host.docker.internal is the machine running the container.
        local = {"localhost", "127.0.0.1", "::1", "host.docker.internal"}
        urls = [self.ollama_url] + ([self.docling_api_url] if self.docling_engine == "api" else [])
        for url in urls:
            host = urlparse(url).hostname or ""
            if host not in local and not self.allow_remote_endpoints:
                raise ValueError(
                    f"{url} is not on this machine, so client images would be sent there. "
                    "Set allow_remote_endpoints: true in docscan.yaml only for a host you control."
                )
