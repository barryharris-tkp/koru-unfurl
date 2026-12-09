"""Fast tests: no models, no GPU, no Ollama."""

import numpy as np
from PIL import Image, ImageDraw

from koru_unfurl.config import Settings
from koru_unfurl.granite import GraniteResult
from koru_unfurl.outputs import board_markdown, group_notes, split_markdown
from koru_unfurl.preprocess import find_stickies, prepare, skew_angle
from koru_unfurl.verify import duplicate_line_ratio, ragged_tables, repeated_ngram, verify_granite

CFG = Settings()
VOCAB = {"alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliet", "kilo", "lima"}


def result(md: str, stop: str = "end_of_sequence") -> GraniteResult:
    return GraniteResult("granite_docling_v2_500m", md, {}, "", stop, 1.0)


def test_good_output_passes():
    md = " ".join(sorted(VOCAB)) + "\n\nA normal paragraph."
    v = verify_granite(result(md), VOCAB, 30, CFG)
    assert v.ok, v.reasons
    assert v.coverage == 1.0


def test_unspecified_stop_reason_is_fine():
    # Transformers reports 'unspecified' for a normal finish.
    assert verify_granite(result(" ".join(VOCAB), "unspecified"), VOCAB, 30, CFG).ok


def test_truncated_output_escalates():
    v = verify_granite(result(" ".join(VOCAB), "length"), VOCAB, 30, CFG)
    assert not v.ok and any("length" in r for r in v.reasons)


def test_low_coverage_escalates():
    v = verify_granite(result("alpha bravo something else entirely"), VOCAB, 30, CFG)
    assert not v.ok and any("OCR words" in r for r in v.reasons)


def test_decoder_loop_detected():
    loop = "the same eight words over and over again " * 6
    assert repeated_ngram(loop)
    assert duplicate_line_ratio("\n".join(["same line"] * 8 + ["a", "b"])) > 0.5
    assert not verify_granite(result(" ".join(VOCAB) + " " + loop), VOCAB, 30, CFG).ok


def test_ragged_table():
    assert ragged_tables("| a | b |\n|---|---|\n| 1 | 2 | 3 |") == 1
    assert ragged_tables("| a | b |\n|---|---|\n| 1 | 2 |") == 0


def test_split_markdown_keeps_tables_whole_and_respects_limit():
    table = "\n".join(["| a | b |", "|---|---|"] + [f"| {i} | {i} |" for i in range(10)])
    md = "# Title\n\n" + ("para " * 50 + "\n\n") * 10 + table
    chunks = split_markdown(md, limit=600)
    assert any(table in c for c in chunks)
    assert all(len(c) < 1500 for c in chunks)


def _note(i, x, y, text="t"):
    return {"id": i, "text": text, "color": "yellow", "box": [x, y, 100, 100], "confidence": 0.9, "needs_review": False}


def test_group_notes_prefers_headings_then_clusters():
    notes = [_note(1, 0, 0), _note(2, 120, 0), _note(3, 1000, 0), _note(4, 1120, 0)]
    group_notes(notes, {1: "Pain points", 2: "Pain points"})
    assert [n["group"] for n in notes] == ["Pain points", "Pain points", "Group 1", "Group 1"]
    assert "## Pain points" in board_markdown(notes)


def _wall() -> Image.Image:
    img = Image.new("RGB", (1200, 800), (235, 233, 228))
    d = ImageDraw.Draw(img)
    # Three notes, 20 px apart: must stay three, not merge into one.
    for x, color in [(100, (252, 232, 100)), (320, (252, 232, 100)), (540, (120, 190, 245))]:
        d.rectangle((x, 200, x + 200, 400), fill=color)
        d.text((x + 20, 280), "hello", fill=(20, 20, 60))
    return img


def test_adjacent_stickies_stay_separate():
    notes, coverage = find_stickies(np.asarray(_wall())[:, :, ::-1].copy())
    assert [n.color for n in notes] == ["yellow", "yellow", "blue"]
    assert 0.1 < coverage < 0.2


def test_prepare_does_not_crop_or_rotate_a_wall():
    prep = prepare(_wall())
    assert prep.steps == [] and len(prep.stickies) == 3


def test_skew_detected():
    img = Image.new("L", (1000, 1000), 255)
    d = ImageDraw.Draw(img)
    for y in range(100, 900, 40):
        d.rectangle((100, y, 900, y + 12), fill=0)
    rotated = np.asarray(img.rotate(3, fillcolor=255))
    assert abs(skew_angle(rotated) + 3) <= 0.5


def test_numeric_page_is_checked():
    from koru_unfurl.verify import tokens
    vocab = tokens("$2,422.00 $247.04 $2,669.04 NF-20871 12/03/2026 1,520.00 180.00 222.00 500.00")
    assert "242200" in vocab and len(vocab) >= 8
    assert not verify_granite(result("Total due: $9,999.00"), vocab, 30, CFG).ok
    assert verify_granite(result("$2,422.00 $247.04 $2,669.04 NF-20871 12/03/2026 1,520.00 180.00 222.00 500.00"), vocab, 30, CFG).ok


def test_empty_output_on_wordy_page_fails():
    assert not verify_granite(result(""), set(), 40, CFG).ok


def test_logos_on_a_printed_page_are_not_a_board():
    from koru_unfurl.classify import Kind, classify
    from koru_unfurl.preprocess import Prepared, StickyNote

    img = Image.new("RGB", (1700, 2200), "white")
    d = ImageDraw.Draw(img)
    from PIL import ImageFont
    try:
        f = ImageFont.truetype("DejaVuSans.ttf", 28)
    except OSError:
        f = ImageFont.load_default(28)
    for i in range(40):
        d.text((120, 300 + i * 45), "This agreement is made between the parties named below today", font=f, fill="black")
    prep = Prepared(img, [], [StickyNote((100, 50, 150, 150), "blue"), StickyNote((1400, 50, 150, 150), "red")], 0.012, 0.05)
    assert classify(prep, CFG).kind == Kind.PRINTED


def test_discover_skips_output_folder_and_resource_forks(tmp_path):
    from koru_unfurl.ingest import discover
    (tmp_path / "in").mkdir()
    Image.new("RGB", (10, 10)).save(tmp_path / "in" / "a.png")
    Image.new("RGB", (10, 10)).save(tmp_path / "in" / "._a.png")
    (tmp_path / "in" / "out" / "docs" / "x" / "pages").mkdir(parents=True)
    Image.new("RGB", (10, 10)).save(tmp_path / "in" / "out" / "docs" / "x" / "pages" / "page-001.png")
    found = discover([tmp_path / "in"], exclude=tmp_path / "in" / "out")
    assert [p.name for p in found] == ["a.png"]


def test_remote_endpoint_refused():
    import pytest
    cfg = Settings(ollama_url="http://10.0.0.5:11434")
    with pytest.raises(ValueError):
        cfg.check_local()
    Settings(ollama_url="http://10.0.0.5:11434", allow_remote_endpoints=True).check_local()


def test_corrupt_file_is_recorded_not_fatal(tmp_path):
    from koru_unfurl.pipeline import Pipeline
    bad = tmp_path / "broken.pdf"
    bad.write_bytes(b"%PDF-1.4 not really")
    out = tmp_path / "out"
    summary = Pipeline(CFG, out, log=lambda *_: None).run([bad], {"engagement": "T"})
    assert summary["failed_files"] == ["broken.pdf"]
    assert "could not read file" in (out / "review.md").read_text()


def test_newer_version_of_a_source_supersedes_older(tmp_path):
    import json
    from koru_unfurl.outputs import rebuild_indexes
    for slug, stamp in [("a-11111111", "2026-12-01T00:00:00+00:00"), ("a-22222222", "2026-12-02T00:00:00+00:00")]:
        d = tmp_path / "docs" / slug
        d.mkdir(parents=True)
        page = {"page": 1, "image": "page-001.png", "kind": "printed", "engine": "g", "confidence": None,
                "needs_review": False, "review_reasons": [], "notes": [], "markdown": f"text from {slug}"}
        (d / "manifest.json").write_text(json.dumps({"source": "a.pdf", "source_key": "k", "file_name": "a.pdf",
            "sha256": slug, "processed_at": stamp, "pages": [page]}))
    summary = rebuild_indexes(tmp_path)
    assert summary["superseded_versions"] == ["a-11111111"]
    assert "a-22222222" in (tmp_path / "chunks.jsonl").read_text()
    assert "a-11111111" not in (tmp_path / "chunks.jsonl").read_text()


def test_blurry_photo_scores_low():
    from PIL import ImageFilter

    img = Image.new("RGB", (1400, 1000), "white")
    d = ImageDraw.Draw(img)
    for i in range(14):
        d.text((60, 40 + i * 65), "Call Dave about the Q3 budget review " * 2, fill="black", font_size=34)
    sharp = prepare(img).sharpness
    blurry = prepare(img.filter(ImageFilter.GaussianBlur(4))).sharpness
    assert sharp > CFG.min_sharpness > blurry, (sharp, blurry)


def test_disagreement_ignores_markdown_and_markers():
    from koru_unfurl.second_reader import disagreement

    a = "- **Call Dave** about [budget?]\n- Book room"
    b = "Call Dave about budget\nBook room"
    assert disagreement(a, b) == 0.0
    assert disagreement("Call Dave about budget", "Cell Davo abort budgie") > 0.15
    assert disagreement("", "") == 0.0
    assert disagreement("Book the room", "") == 1.0


def test_readers_disagreeing_sends_page_to_review(tmp_path):
    from koru_unfurl.pipeline import Page, Pipeline
    from koru_unfurl.classify import Kind, PageSignals
    from koru_unfurl.second_reader import Reading

    pipe = Pipeline(Settings(), tmp_path, log=lambda _: None)
    sig = PageSignals(kind=Kind.HANDWRITTEN, reason="test", words=10, strong_words=0, strong_ratio=0.0, ocr_vocab=set())
    page = Page(tmp_path, 1, tmp_path / "p.png", sig, [], [], False)
    assert pipe._compare(page, "Call Dave about budget", Reading("Call Dave about budget", 1.0)) == 0.0
    assert not page.review
    pipe._compare(page, "Call Dave about budget", Reading("Hall rental for the Friday picnic", 1.0))
    assert page.review and "disagree" in page.review[0]
    # A second reader that failed is not a reason for review.
    page.review.clear()
    assert pipe._compare(page, "anything", Reading("", 1.0, "OutOfMemoryError")) is None
    assert not page.review


def test_binder_split_uses_blank_pages_and_llm_boundaries(tmp_path):
    import json

    from koru_unfurl.sops import card, split

    def pg(n, md, kind="printed", review=False):
        return {"page": n, "kind": kind, "markdown": md, "needs_review": review}

    doc = tmp_path / "docs" / "binder-1"
    doc.mkdir(parents=True)
    (doc / "manifest.json").write_text(json.dumps({
        "file_name": "binder.pdf", "processed_at": "2026-12-08T00:00:00", "engagement": "X",
        "pages": [pg(1, "# SOP-1 Invoices\n1. Do A"), pg(2, "2. Do B"), pg(3, "", "blank"),
                  pg(4, "# SOP-2 Onboarding\n1. Do C", review=True), pg(5, "# SOP-3 Closeout\n1. Do D")],
    }))

    class FakeLLM:
        def text(self, prompt, schema):
            page = prompt.split("PAGE:\n", 1)[1]
            return {"starts_new": page.startswith("#"), "title": page.splitlines()[0].lstrip("# ") if page.startswith("#") else ""}

    secs = split(tmp_path, CFG, "X", FakeLLM())
    assert [(s.title, s.first, s.last) for s in secs] == [
        ("SOP-1 Invoices", 1, 2), ("SOP-2 Onboarding", 4, 4), ("SOP-3 Closeout", 5, 5)]
    md = card(secs[1], {"title": "SOP-2", "steps": [{"text": "Do C", "role": "", "system": "Gusto", "page": 4}]}, False)
    assert "⚠" in md and "Do C _(Gusto)_" in md and "pages 4–4" in md


def test_short_clean_printed_page_is_printed():
    from koru_unfurl.classify import Kind, classify
    from koru_unfurl.config import Settings
    from koru_unfurl.preprocess import Prepared
    import koru_unfurl.classify as c

    prep = Prepared(Image.new("RGB", (850, 1100), "white"), ink_ratio=0.01, sharpness=300.0)
    orig = c.ocr_signals
    c.ocr_signals = lambda image, conf: (18, 18, set())
    try:
        assert classify(prep, Settings()).kind == Kind.PRINTED
    finally:
        c.ocr_signals = orig


def test_env_overrides_settings(monkeypatch):
    monkeypatch.setenv("UNFURL_OLLAMA_URL", "http://host.docker.internal:11434")
    monkeypatch.setenv("UNFURL_MAX_DISAGREEMENT", "0.3")
    cfg = Settings.load(None)
    assert cfg.ollama_url.startswith("http://host.docker.internal") and cfg.max_disagreement == 0.3
