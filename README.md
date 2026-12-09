<p align="center"><img src="docs/banner.png" alt="Koru Unfurl: paper in, AI-ready out" width="100%"></p>

<p align="center">
  <a href="LICENSE"><img alt="Licence: Apache-2.0" src="https://img.shields.io/badge/licence-Apache--2.0-0F5B43"></a>
  <img alt="Runs locally" src="https://img.shields.io/badge/runs-100%25%20local-296C33">
  <img alt="Python 3.13" src="https://img.shields.io/badge/python-3.13-3F5A4D">
  <a href="BENCHMARKS.md"><img alt="Benchmarks" src="https://img.shields.io/badge/benchmarks-GNHK%20%C2%B7%20OmniDocBench-0C6B7A"></a>
</p>

# Koru Unfurl

**Paper in, AI-ready out. Nothing leaves your machine.**

Unfurl turns scans and phone photos of handwritten notes, sticky-note walls, forms and binders of how-to documents into clean Markdown, structured JSON and chunks ready for search or a chatbot. It also flags every page a person should double-check. Everything runs locally on open models: Granite Docling (Apache-2.0) for printed pages and a local vision model through Ollama for handwriting.

Drop files into the web app, or use the command line. Unfurl picks the outputs from what it finds:

<p align="center"><img src="docs/screenshot.png" alt="The Unfurl web app: drop files, let Unfurl pick the outputs" width="760"></p>


| You give it | You get |
|---|---|
| Any scan, photo or PDF | Clean text (`document.md`), AI-ready chunks (`chunks.jsonl`) with page citations, full structure (JSON) |
| Sticky-note walls, handwritten notes | A **workshop synthesis**: themes, actions, decisions and open questions |
| Binders of procedures | A **procedure catalogue**: one card per SOP with steps, owner, systems, forms, the gaps a new hire would hit, and automation ideas |
| Anything it is unsure of | A **review queue** with the page image next to the transcription |

## Quick start

```bash
git clone https://github.com/barryharris-tkp/koru-unfurl.git && cd koru-unfurl
uv sync
uv run hf download ibm-granite/granite-docling-v2-2b
ollama pull <vision model>          # see "Hardware" below
uv run unfurl doctor               # checks Tesseract, GPU, models
uv run unfurl serve                # open http://127.0.0.1:8484
```

Or with Docker and an NVIDIA GPU (Ollama runs on the host):

```bash
docker build -t koru-unfurl .
docker run --gpus all -p 127.0.0.1:8484:8484 --add-host=host.docker.internal:host-gateway \
  -e UNFURL_OLLAMA_URL=http://host.docker.internal:11434 -v unfurl-data:/data koru-unfurl
```

You also need [Tesseract](https://github.com/tesseract-ocr/tesseract) and [Ollama](https://ollama.com). The web app listens on 127.0.0.1 only and has no login, so expose it only on a network you trust.

## Models

| Job | Model | Licence |
|---|---|---|
| Printed pages, tables, binders; second reader for handwriting | [Granite Docling V2 2B](https://huggingface.co/ibm-granite/granite-docling-v2-2b) (500M on 4 GB cards) | Apache-2.0 |
| Handwriting and sticky notes | Ollama `qwen4:35b-a3b-q4_K_M` (configurable: `vision_model`) | Apache-2.0 |
| Routing pages (not transcription) | Tesseract 5 | Apache-2.0 |

Why these: we tested eight reader setups on real handwriting and four parsers on messy printed pages. Results are summarised below; the full write-up, with exact revisions, per-page scores and end-to-end runs, is in **[BENCHMARKS.md](BENCHMARKS.md)**.

## Hardware

Measured on our benchmarks (below). Both setups use Granite 2B for printed pages.

| | 8 GB GPU | 16 GB GPU + 64 GB RAM |
|---|---|---|
| Handwriting reader | Infinity-Parser2-Flash (measured; not yet selectable as the main reader) | Qwen MoE vision model through Ollama |
| Typical handwritten page, characters wrong | ~11% | ~5% |
| Bad pages caught by the review check | 5 of 10 | 8 of 9 |
| Printed page | 2–12 s | 2–12 s |

CPU-only works but is slow (about a minute per page).

## How it works

```
photos / scans / PDFs
   │
   ▼
1. ingest        EXIF rotation, HEIC, multi-page PDF and TIFF, SHA-256 per file
2. clean up      find the sheet in a photo and flatten it, straighten skew, detect sticky notes by colour,
                 flag blurry photos
3. classify      Tesseract confidence decides the route:
                   printed · mixed (form + handwriting) · handwritten · sticky_board · sticky_note · blank
   │
   ├─ printed / mixed ──► Granite Docling V2 2B ──verify──► pass ──► done
   │                                  │ fail
   │                                  ▼
   │                      retry as handwriting (vision LLM) + flag for review
   │
   ├─ mixed: also ──► vision LLM reads only the handwritten entries (values, ticks, margin notes)
   ├─ handwritten / single note ──► vision LLM transcription, illegible words marked
   ├─ sticky_board ──► every note cropped and read on its own; numbered-badge image tells the
   │                    model which board heading each note sits under
   └─ handwriting and notes are also read by Granite 2B (text only): where the two
                        readings differ by more than 20%, the page or note goes to review
   │
   ▼
4. outputs       document.md · manifest.json · DoclingDocument JSON · chunks.jsonl · review.md
5. synthesize    (optional) affinity themes, actions, decisions, questions, automation ideas
```

**Why two engines.** Granite Docling V2 is excellent on printed pages: tables, headings, formulas and reading order. IBM's own technical report lists handwriting as a weakness, though, so handwriting goes to a local vision LLM (Qwen through Ollama). Our printed benchmark (below) found Granite 2B better than the 500M on tables and headings for only 10% more time, so the 2B is the default, and a verifier still checks every page.

**The verifier** (`verify.py`) fails a page, sending it on to the vision LLM (or to the 2B when the default is set to 500M), when any of these happen:

- the model hit its token limit or errored
- lines or phrases repeat, which is a decoder loop
- fewer than 60% of the words Tesseract read with confidence appear in the output
- a table has uneven rows

Use `--critical "contract*"` to send high-stakes files straight to the 2B.

**The review queue** (`review.md`) lists every page or note that needs a person, with a link to the cleaned image. A page or note goes on it when:

- the vision model and Granite 2B disagree on more than 20% of the text (the strongest signal; see below)
- the photo is blurry
- the vision model's confidence is below 0.75
- it contains `[illegible]` or `[word?]` marks
- Granite failed every check

## Command line

```bash
uv run unfurl run ./scans -o ./out -e project-x     # transcribe a folder
uv run unfurl synthesize -o ./out -e project-x      # workshop synthesis from notes
uv run unfurl sops -o ./out -e project-x            # procedure catalogue from binders
uv run unfurl run whiteboard.jpg -o ./out --kind handwritten   # force a route
```

The old `docscan` command still works as an alias. Re-running is cheap: files already processed with the same settings are skipped. Use `--force` to reprocess after a model upgrade. Settings are in `unfurl.example.yaml`; copy it to `unfurl.yaml` or pass `-c`.

### Output layout

```
out/
  chunks.jsonl     one chunk per paragraph group or sticky-note group, with engagement, client, tags,
                   source file, sha256, page, kind, engine, confidence, needs_review, page_image
  index.jsonl      one line per document
  review.md        what a person must check, with image links
  synthesis-<engagement>.md / .json
  docs/<file>-<hash>/
     document.md   the transcription, page by page
     manifest.json routes, every model attempt with timings and verifier reasons, notes with boxes and colours
     pages/page-001.png            the cleaned image the models saw
     pages/page-001.docling.json   DoclingDocument (Granite pages)
```

To load the chunks into a vector store, read `chunks.jsonl` and upsert using `id`, `text`, and the remaining fields as metadata. Filter on `needs_review == false` if unreviewed handwriting must stay out.

### Safety rails

- **A failure never kills a run.** A corrupt file, an Ollama outage or an odd model reply is recorded on that page or file and shows up in `review.md`. Manifests are written after every pass.
- **Re-runs skip a file only when every option matches,** including engagement, client, tags and `--kind`.
- **Edited files replace their old version.** When a source file changes, only the newest version stays in `chunks.jsonl`. Older ones are listed as `superseded_versions`.
- **A run never re-reads its own output,** even when the output folder sits inside an input folder.
- **`synthesize` will not mix clients.** It requires `-e` when the output folder holds more than one engagement.

## Speed (RTX 4080 SUPER)

| Step | Time |
|---|---|
| Granite 500M, printed page (warm) | 1.2–4.2 s |
| Granite 500M, first page (model load) | ~9 s |
| Granite 2B, invoice page incl. load | ~13 s |
| Qwen vision, handwritten page | ~8 s warm, ~24 s cold |

On the test invoice, which was scanned crooked and has a table, the 500M and 2B gave the same text. The 2B only ordered the header block differently.

## Handwriting benchmark (GNHK, 40 real phone photos)

`scripts/bench.py` scores readers against the GNHK test set (CC-BY-4.0, sample of 40 in `bench/gnhk/`). CER = share of characters wrong.

| Reader | Mean CER | Median CER | Words found | s/page |
|---|---|---|---|---|
| **Qwen (vision LLM, primary)** | **0.151** | **0.050** | 0.90 | 7.9 |
| Infinity-Parser2-Flash | 0.167 | 0.111 | 0.90 | 1.9 |
| Granite 2B (full / text-only) | 0.174 / 0.163 | 0.094 / 0.101 | 0.86 / 0.82 | 4.2 / 3.7 |
| Granite 500M | 0.256 | 0.157 | 0.77 | 5.1 |
| LightOnOCR-3 4B / 0.8B | 0.377 / 0.497 | 0.063 / 0.085 | 0.93 / 0.89 | 15.3 / 7.4 |
| Tesseract | 0.753 | 0.767 | 0.13 | 0.9 |

- **Qwen stays the primary reader.** LightOnOCR has the best median but fails badly on some pages (loops), so its mean is poor.
- **Granite 2B is the checker.** Its disagreement with Qwen tracks Qwen's real error (Spearman 0.74–0.88), better than any other pairing. With a 0.20 threshold, 9 of 40 pages go to review and they include 8 of the 9 pages Qwen misread badly. Re-run `scripts/bench.py score` after changing models.
- **Self-reported confidence is no use** as a review signal (it was 0.95–1.0 on everything).

## Printed-page benchmark (OmniDocBench, 81 pages)

The sample covers exam papers, books, slides, magazines, textbooks and newspapers. Lower NED is better; table cells and headings are recall.

| Engine | Text NED | Table cells | Headings | s/page | VRAM GB |
|---|---|---|---|---|---|
| **Granite 2B** | **0.166** | **0.83** | **0.78** | 12.3 | 6.9 |
| Granite 500M | 0.176 | 0.77 | 0.72 | 11.2 | 2.9 |
| Infinity-Parser2-Flash | 0.197 | 0.70 | 0.57 | 13.5 | 5.8 |
| Qwen (Ollama `qwen4:35b-a3b-q4_K_M`) | 0.253 | 0.78 | 0.70 | 57.9 | 5.0 (+CPU RAM) |

Granite 2B keeps structure best and costs only 10% more time than 500M, so it is now `default_preset`. Use 500M only on 4 GB cards. Qwen is the strongest handwriting reader but the weakest here.

Re-run with `uv run python scripts/bench_printed.py run <engine>`, then `... score`. The benchmark data is not included: `scripts/fetch_bench.sh` downloads it. Full method, per-page scores and end-to-end test results are in [BENCHMARKS.md](BENCHMARKS.md).

## Limits to know

- **Handwriting accuracy is measured on GNHK, not on your material.** Expect ~5% character errors on pages that pass review, and about a quarter of handwritten pages going to review. Check on your own notes before relying on a number.
- **Detection needs real handwriting.** A photo of neat typed or block-capital notes is classified as printed and goes to Granite. That still works.
- **Upside-down or sideways pages** are only fixed when the photo's EXIF says so. Tesseract's orientation detection was tested and is unreliable on handwriting.
- **Sticky-note detection is colour-based.** White notes, notes on a coloured wall, or notes that overlap won't be separated. For those boards use `--kind handwritten`, which reads the whole board as one page.
- **Born-digital PDFs are treated as images too.** For PDFs with a real text layer, docling's standard pipeline is faster and exact.

## Licence

Apache-2.0. The models keep their own licences: Granite Docling is Apache-2.0; check the licence of the vision model you pull into Ollama.

The web app bundles the Geist and Geist Mono fonts (SIL Open Font License 1.1, see `src/koru_unfurl/static/fonts/OFL.txt`). The Koru AI name and logo are trademarks of Koru AI LLC and are not covered by the Apache-2.0 licence: if you fork Unfurl to ship your own product, replace them.
