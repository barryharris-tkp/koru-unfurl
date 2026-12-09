"""Granite Docling V2 through docling's VLM pipeline."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import Settings


@dataclass
class GraniteResult:
    preset: str
    markdown: str
    document: dict[str, Any]  # DoclingDocument as JSON
    doclang: str  # raw model output
    stop_reason: str
    seconds: float
    error: str | None = None


class Granite:
    """One loaded model. Built lazily so the 2B only loads if something escalates."""

    def __init__(self, preset: str, cfg: Settings, tasks: list[str] | None = None):
        self.preset = preset
        self.cfg = cfg
        self.tasks = tasks  # DocLang tasks, e.g. ["ocr"] for plain text only; None = everything
        self._converter = None

    def _build(self):
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import DocLangOptions, VlmConvertOptions, VlmPipelineOptions
        from docling.datamodel.vlm_engine_options import (
            ApiVlmEngineOptions,
            TransformersVlmEngineOptions,
        )
        from docling.document_converter import DocumentConverter, ImageFormatOption
        from docling.pipeline.vlm_pipeline import VlmPipeline

        if self.cfg.docling_engine == "api":
            engine = ApiVlmEngineOptions(url=self.cfg.docling_api_url)
            pipeline_options = VlmPipelineOptions(enable_remote_services=True)
        else:
            # bf16 is what IBM ships; 8-bit quantization (docling's default) costs accuracy.
            engine = TransformersVlmEngineOptions(load_in_8bit=False)
            pipeline_options = VlmPipelineOptions()
        extra = {"doclang": DocLangOptions(tasks=self.tasks)} if self.tasks else {}
        pipeline_options.vlm_options = VlmConvertOptions.from_preset(self.preset, engine_options=engine, **extra)
        self._converter = DocumentConverter(
            format_options={
                InputFormat.IMAGE: ImageFormatOption(
                    pipeline_cls=VlmPipeline, pipeline_options=pipeline_options
                )
            }
        )

    def close(self) -> None:
        """Release GPU memory so the vision LLM can use it next."""
        if self._converter is None:
            return
        self._converter = None
        import gc

        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:  # pragma: no cover
            pass

    def convert(self, image_path: Path) -> GraniteResult:
        if self._converter is None:
            self._build()
        t0 = time.perf_counter()
        res = self._converter.convert(source=image_path, raises_on_error=False)
        seconds = time.perf_counter() - t0
        page = res.pages[0] if res.pages else None
        vlm = page.predictions.vlm_response if page is not None else None
        stop = vlm.stop_reason.value if vlm is not None else "none"
        error = "; ".join(e.error_message for e in res.errors) or None
        doc = res.document
        return GraniteResult(
            preset=self.preset,
            # A list item whose text starts with a dash exports as "- - ".
            markdown=re.sub(r"(?m)^(\s*)- - ", r"\1- ", doc.export_to_markdown()) if doc else "",
            document=doc.export_to_dict() if doc else {},
            doclang=(vlm.text if vlm is not None else "") or "",
            stop_reason=stop,
            seconds=round(seconds, 2),
            error=error,
        )
