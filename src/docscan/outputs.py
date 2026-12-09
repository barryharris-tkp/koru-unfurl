"""Writing results: per-document files plus run-wide RAG chunks and review queue.

out/
  docs/<name>-<hash>/manifest.json      everything known about the document
  docs/<name>-<hash>/document.md        the transcription, page by page
  docs/<name>-<hash>/pages/page-001.png cleaned page image (what the models saw)
  docs/<name>-<hash>/pages/page-001.docling.json  DoclingDocument (Granite pages)
  chunks.jsonl   RAG-ready chunks with engagement/source/page/review metadata
  index.jsonl    one line per document
  review.md      what a person should check, with links to page images
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

CHUNK_CHARS = 1200


# ---------- sticky-note boards ----------
def _gap(a: list[int], b: list[int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    dx = max(0, max(ax, bx) - min(ax + aw, bx + bw))
    dy = max(0, max(ay, by) - min(ay + ah, by + bh))
    return math.hypot(dx, dy)


def group_notes(notes: list[dict[str, Any]], headings: dict[int, str]) -> None:
    """Give every note a 'group': the board heading the vision model placed it
    under, or else a cluster of notes that sit close together. In place."""
    if not notes:
        return
    sizes = sorted(max(n["box"][2], n["box"][3]) for n in notes)
    m = sizes[len(sizes) // 2]
    parent = list(range(len(notes)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(notes)):
        for j in range(i + 1, len(notes)):
            if _gap(notes[i]["box"], notes[j]["box"]) < 0.6 * m:
                parent[find(i)] = find(j)

    cluster_names: dict[int, str] = {}
    for i, n in enumerate(notes):
        heading = headings.get(n["id"], "").strip()
        if heading:
            n["group"] = heading
        else:
            root = find(i)
            cluster_names.setdefault(root, f"Group {len(cluster_names) + 1}")
            n["group"] = cluster_names[root]


def board_markdown(notes: list[dict[str, Any]]) -> str:
    groups: dict[str, list[dict[str, Any]]] = {}
    for n in notes:
        groups.setdefault(n.get("group", "Notes"), []).append(n)
    parts = []
    for name, members in groups.items():
        parts.append(f"## {name}\n")
        for n in members:
            flag = " ⚠" if n["needs_review"] else ""
            parts.append(f"- {' '.join(n['text'].split())} *({n['color']})*{flag}")
        parts.append("")
    return "\n".join(parts).strip()


# ---------- per document ----------
def write_document(doc_dir: Path, manifest: dict[str, Any], granite_docs: dict[int, dict[str, Any]]) -> None:
    (doc_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    for page_no, doc in granite_docs.items():
        (doc_dir / "pages" / f"page-{page_no:03d}.docling.json").write_text(json.dumps(doc, ensure_ascii=False))
    lines = [f"# {manifest['file_name']}", ""]
    if manifest.get("engagement"):
        lines += [f"Engagement: {manifest['engagement']}", ""]
    for p in manifest["pages"]:
        review = " — needs review" if p["needs_review"] else ""
        lines += [f"<!-- page {p['page']} | {p['kind']} | {p['engine']}{review} -->", "", p["markdown"] or "*(no text)*", ""]
    (doc_dir / "document.md").write_text("\n".join(lines))


# ---------- chunking ----------
def split_markdown(md: str, limit: int = CHUNK_CHARS) -> list[str]:
    """Paragraph-aware chunks. Tables stay whole; headings start a new chunk."""
    blocks, cur = [], []
    for ln in md.splitlines():
        if not ln.strip():
            if cur:
                blocks.append("\n".join(cur))
                cur = []
            continue
        cur.append(ln)
    if cur:
        blocks.append("\n".join(cur))
    chunks, buf = [], ""
    for b in blocks:
        heading = b.lstrip().startswith("#")
        if buf and (len(buf) + len(b) > limit or (heading and len(buf) > limit // 3)):
            chunks.append(buf.strip())
            buf = ""
        buf += b + "\n\n"
    if buf.strip():
        chunks.append(buf.strip())
    return chunks


def _page_chunks(manifest: dict[str, Any], slug: str, page: dict[str, Any]) -> list[dict[str, Any]]:
    base = {
        "engagement": manifest.get("engagement"),
        "client": manifest.get("client"),
        "tags": manifest.get("tags", []),
        "source_file": manifest["file_name"],
        "sha256": manifest["sha256"],
        "document": slug,
        "page": page["page"],
        "kind": page["kind"],
        "engine": page["engine"],
        "page_image": f"docs/{slug}/pages/{page['image']}",
    }
    out = []
    if page["notes"]:
        groups: dict[str, list[dict[str, Any]]] = {}
        for n in page["notes"]:
            groups.setdefault(n.get("group", "Notes"), []).append(n)
        for i, (name, members) in enumerate(groups.items(), 1):
            text = f"{name}\n" + "\n".join(f"- {' '.join(n['text'].split())}" for n in members)
            out.append({
                **base,
                "id": f"{slug}:p{page['page']}:g{i}",
                "group": name,
                "note_ids": [n["id"] for n in members],
                "confidence": min(n["confidence"] for n in members),
                "needs_review": any(n["needs_review"] for n in members),
                "text": text,
            })
        return out
    for i, text in enumerate(split_markdown(page["markdown"]), 1):
        out.append({
            **base,
            "id": f"{slug}:p{page['page']}:c{i}",
            "confidence": page["confidence"],
            "needs_review": page["needs_review"],
            "text": text,
        })
    return out


# ---------- run-wide indexes ----------
def rebuild_indexes(out: Path) -> dict[str, Any]:
    """Rebuild chunks.jsonl, index.jsonl and review.md from every manifest, so
    re-runs and partial runs always leave a consistent set."""
    loaded = []
    for mf in sorted((out / "docs").glob("*/manifest.json")):
        loaded.append((mf, json.loads(mf.read_text())))
    # When a source file changes it gets a new hash and folder; only the newest
    # version of each source is indexed, so RAG never serves both.
    def key(m: dict[str, Any]) -> str:
        return m.get("source_key") or m["source"]

    newest: dict[str, str] = {}
    for mf, m in loaded:
        stamp = m["processed_at"] + mf.parent.name  # tie-break same-second runs
        if stamp >= newest.get(key(m), ""):
            newest[key(m)] = stamp
    manifests = [(mf, m) for mf, m in loaded if m["processed_at"] + mf.parent.name == newest[key(m)]]
    superseded = [mf.parent.name for mf, m in loaded if m["processed_at"] + mf.parent.name != newest[key(m)]]
    chunks, index, review, failed = [], [], [], []
    for mf, m in manifests:
        slug = mf.parent.name
        if m.get("error"):
            failed.append((slug, m["file_name"], m["error"]))
        flagged = [p for p in m["pages"] if p["needs_review"]]
        index.append({
            "document": slug,
            "file_name": m["file_name"],
            "engagement": m.get("engagement"),
            "pages": len(m["pages"]),
            "kinds": sorted({p["kind"] for p in m["pages"]}),
            "pages_needing_review": [p["page"] for p in flagged],
            "processed_at": m["processed_at"],
            "error": m.get("error"),
        })
        for p in m["pages"]:
            chunks.extend(_page_chunks(m, slug, p))
        for p in flagged:
            review.append((slug, m["file_name"], p))

    (out / "chunks.jsonl").write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in chunks))
    (out / "index.jsonl").write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in index))

    lines = ["# Review queue", ""]
    if failed:
        lines += ["## Files that could not be processed", ""]
        lines += [f"- **{name}** ({slug}): {err}" for slug, name, err in failed]
        lines.append("")
    if not review and not failed:
        lines.append("Nothing needs review.")
    for slug, name, p in review:
        lines += [
            f"## {name} — page {p['page']} ({p['kind']})",
            "",
            f"- Image: [docs/{slug}/pages/{p['image']}](docs/{slug}/pages/{p['image']})",
            f"- Transcription: [docs/{slug}/document.md](docs/{slug}/document.md)",
        ]
        lines += [f"- {r}" for r in p["review_reasons"]]
        lines.append("")
    (out / "review.md").write_text("\n".join(lines))
    return {
        "documents": len(manifests),
        "superseded_versions": superseded,
        "pages": sum(i["pages"] for i in index),
        "chunks": len(chunks),
        "pages_needing_review": sum(len(i["pages_needing_review"]) for i in index),
    }
