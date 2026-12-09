# Benchmarks and test results

Measured 2026-12-08 on one workstation. Per-page scores are in [`benchmarks/`](benchmarks/), so every number below can be checked or re-plotted. The datasets themselves are not in this repo; see [Reproduce](#reproduce).

## Setup

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 4080 SUPER, 16 GB, driver 620.85.02 |
| RAM | 64 GB |
| Software | docling 2.157.0 · transformers 5.27.0 · torch 2.15.0 (CUDA 13.2) · Ollama 0.40.21 · Tesseract 5.5.5 · Python 3.13 |
| Note | The GPU was shared with other desktop apps (about 8 GB in use by them), so the speeds are conservative and Qwen ran partly on the CPU. |

## Models

| Role in DocScan | Model | Revision | Licence |
|---|---|---|---|
| **Printed pages (default)** and handwriting checker | [`ibm-granite/granite-docling-v2-2b`](https://huggingface.co/ibm-granite/granite-docling-v2-2b) | `1188de9c73` | Apache-2.0 |
| Printed pages on 4 GB cards | [`ibm-granite/granite-docling-v2-500m`](https://huggingface.co/ibm-granite/granite-docling-v2-500m) | `5c755096c2` | Apache-2.0 |
| **Handwriting reader (default)** | Ollama `qwen4:35b-a3b-q4_K_M` (vision MoE; Ollama reports 56.4B parameters total, Q4_K_M) | Ollama tag | Apache-2.0 (per `ollama show --license`) |
| Page classifier (route, not transcription) | Tesseract 5.5.5 | — | Apache-2.0 |
| Tested, not default | [`infly/Infinity-Parser2-Flash`](https://huggingface.co/infly/Infinity-Parser2-Flash) | `ac393f2af5` | Apache-2.0 |
| Tested, not used | [`lightonai/LightOnOCR-3-4B`](https://huggingface.co/lightonai/LightOnOCR-3-4B), [`LightOnOCR-3-0.8B`](https://huggingface.co/lightonai/LightOnOCR-3-0.8B) | `b71010f095`, `36d8636925` | Apache-2.0 |

All models run locally. Licences are as stated on each model card at the time of testing; check them again before you ship.

## 1. Handwriting: GNHK, 40 real phone photos

Data: 40 images from the [GNHK](https://www.goodnotes.com/gnhk) test set (GoodNotes, CC-BY-4.0): shopping lists, notes and letters photographed on phones. The list is in [`benchmarks/gnhk_images.txt`](benchmarks/gnhk_images.txt).

Metrics:
- **CER** (character error rate): edit distance divided by reference length, after lowercasing and collapsing whitespace. Lower is better.
- **Word recall:** the share of reference words found in the output.

| Reader | Mean CER | Median CER | Word recall | s/page | Pages |
|---|---|---|---|---|---|
| **Qwen (Ollama)** | **0.151** | **0.050** | 0.902 | 7.9 | 40 |
| Infinity-Parser2-Flash | 0.167 | 0.111 | 0.903 | 1.9 | 40 |
| Granite 2B, text-only mode | 0.163 | 0.101 | 0.818 | 3.7 | 40 |
| Granite 2B, full | 0.174 | 0.094 | 0.855 | 4.2 | 40 |
| Granite 500M | 0.256 | 0.157 | 0.766 | 5.1 | 40 |
| LightOnOCR-3 4B | 0.377 | 0.063 | 0.932 | 15.3 | 36 (4 ran out of GPU memory) |
| LightOnOCR-3 0.8B | 0.497 | 0.085 | 0.891 | 7.4 | 40 |
| Tesseract | 0.753 | 0.767 | 0.125 | 0.9 | 40 |

**Takeaways:**
- Qwen is the most accurate reader.
- LightOnOCR has a good median but loops on some pages, which ruins its mean.
- Tesseract is not usable on handwriting.

### Review check: does a second reader catch the bad pages?

DocScan reads handwriting twice and sends a page to review when the two readings differ on more than a set share of characters. In the table below, "bad" means a page with CER above 0.15.

| Setup | Reader | Checker | Threshold | Sent to review | Bad pages caught | CER of pages that pass |
|---|---|---|---|---|---|---|
| **16 GB (default)** | Qwen | Granite 2B text-only | 0.20 | 9/40 | **8 of 9** | **0.051** |
| 8 GB | Infinity-Parser2-Flash | Granite 2B text-only | 0.20 | 9/40 | 5 of 10 | 0.111 |
| 8 GB, stricter | Infinity-Parser2-Flash | Granite 2B text-only | 0.15 | 14/40 | 8 of 10 | 0.100 |
| Granite only | Granite 2B | Granite 500M | 0.20 | 13/40 | 9 of 14 | 0.093 |

- Disagreement between Qwen and Granite 2B tracks Qwen's real error (Spearman ρ 0.74–0.78).
- The models' own confidence scores were useless as a review signal: they were 0.95–1.0 on almost every page.
- The 8 GB setup is measured, but DocScan can't yet use Infinity-Parser as its main reader.

## 2. Printed pages: OmniDocBench, 81 pages

Data: 81 English pages from [OmniDocBench](https://huggingface.co/datasets/opendatalab/OmniDocBench).

| Page type | Pages |
|---|---|
| Exam papers | 21 |
| Books | 19 |
| Slides | 18 |
| Magazines | 13 |
| Textbooks | 5 |
| Newspapers | 3 |
| Notes | 1 |
| Report | 1 |

14 of the pages have tables. 100 pages were picked; 19 failed to download and were dropped. The list is in [`benchmarks/omnidoc_pages.txt`](benchmarks/omnidoc_pages.txt).

Metrics:
- **Text NED:** edit distance over all text in reading order, divided by length. Headers, footers, page numbers and figures are excluded. Lower is better.
- **Table cells:** the share of ground-truth cells found as cells in the output (fuzzy match ≥ 85).
- **Headings:** the share of ground-truth titles output as Markdown headings (fuzzy match ≥ 80).

| Engine | Text NED | Table cells | Headings | s/page | Peak VRAM |
|---|---|---|---|---|---|
| **Granite 2B** | **0.166** | **0.83** | **0.78** | 12.3 | 6.9 GB |
| Granite 500M | 0.176 | 0.77 | 0.72 | 11.2 | 2.9 GB |
| Infinity-Parser2-Flash | 0.197 | 0.70 | 0.57 | 13.5 | 5.8 GB |
| Qwen (Ollama), Markdown prompt | 0.253 | 0.78 | 0.70 | 57.9 | 5.0 GB on GPU + the rest in CPU RAM |

**Takeaways:**
- Granite 2B keeps structure best and costs only about 10% more time than the 500M, so it is the default.
- Qwen is the best handwriting reader but the weakest at printed layout.
- Dense benchmark pages took about 12 s each; ordinary office pages in the end-to-end runs took 2–4 s.

## 3. End-to-end runs (sample files in this repo)

| Run | Input | Result |
|---|---|---|
| `docscan run samples/` | 5 synthetic files: invoice scan, job-folder PDF, interview notes photo, to-do scribbles, sticky-note wall | Every page routed and transcribed. Both handwriting samples passed the two-reader check. |
| `docscan run samples_binder/`, then `docscan sops` | 8-page office binder (generated, crooked scan): cover, contents, two-page SOP with a table, blank separator, two SOPs, a checklist | 0 pages to review. **All 4 procedures split correctly**, including the one spanning two pages. The cover and contents were listed separately, not given cards. Each card has steps with page citations, owner, systems, forms, gaps (for example, it flagged an undefined "as usual") and automation ideas. Granite 2B took 2–4 s per page; the catalogue took about 2 min (Qwen). |
| Web app (`docscan serve`), Auto mode | Binder PDF + sticky-note wall + handwritten to-do list, uploaded together | 10 pages in 257 s. Auto mode picked clean text, chunks, a procedure catalogue and a workshop synthesis, which is all four outputs. 0 pages to review. |

Two bugs these runs found, now fixed:
- A short, clean printed page (a contents page) was sent down the handwriting route.
- Ollama's server-wide 64K context default pushed Qwen off the GPU, so vision calls hit the 10-minute timeout. Vision calls now ask for an 8K context and cap their output length.

## 4. Unit tests

`uv run pytest`: **26 passed** (about 4 s, no GPU needed; models are faked). They cover:
- the verifier: truncation, decoder loops, low coverage, ragged tables
- page classification, including logos, short pages and blur
- sticky-note grouping
- binder splitting
- the two-reader review trigger
- refusing remote model endpoints
- corrupt files, and superseding older versions of a file
- the web app: upload, auto output choice, rejected file types, blocked path traversal

## Reproduce

```bash
scripts/fetch_bench.sh                                     # downloads both samples into bench/ (git-ignored)
uv run python scripts/bench.py run qwen granite_2b granite_2b_ocr granite_500m infinity2_flash tesseract
uv run python scripts/bench.py score
uv run python scripts/bench_printed.py run granite_2b granite_500m infinity2_flash qwen_doc
uv run python scripts/bench_printed.py score
uv run python scripts/export_results.py                    # per-page CSVs + the review table
```

## Limits of these numbers

- **The samples are small** (40 and 81 pages), so treat differences of a point or two as noise.
- **GNHK is English handwriting on phone photos.** Your client's notes, forms and languages may score differently, so check on a sample of their pages first.
- **Speeds were measured on a shared GPU,** and an idle GPU will be faster.
- **The end-to-end samples are synthetic** (generated by `scripts/make_samples.py` and `scripts/make_binder.py`), not real client documents.
