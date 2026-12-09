"""Workshop synthesis: turn transcribed sticky notes and notes into themes,
decisions, actions and open questions, with every item traced to its sources."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .config import Settings
from .handwriting import VisionLLM

SCHEMA = {
    "type": "object",
    "properties": {
        "themes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "summary": {"type": "string"},
                    "item_ids": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["name", "summary", "item_ids"],
            },
        },
        "actions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "action": {"type": "string"},
                    "owner": {"type": "string"},
                    "item_ids": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["action", "owner", "item_ids"],
            },
        },
        "decisions": {"type": "array", "items": {"type": "string"}},
        "open_questions": {"type": "array", "items": {"type": "string"}},
        "automation_opportunities": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "opportunity": {"type": "string"},
                    "why": {"type": "string"},
                    "item_ids": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["opportunity", "why", "item_ids"],
            },
        },
    },
    "required": ["themes", "actions", "decisions", "open_questions", "automation_opportunities"],
}

PROMPT = """You are helping an AI consultant synthesize the raw output of a client \
discovery workshop. Below are items transcribed from sticky notes, whiteboards and \
handwritten notes. Each has an id, its source and, for sticky notes, the board group \
it was placed in by the participants.

Do an affinity analysis:
- themes: 3-8 themes. Every item id belongs to exactly one theme. Respect the \
participants' own grouping where it makes sense, but merge or split where the content \
says otherwise. Summaries are one or two plain sentences.
- actions: concrete next steps that the items state or clearly imply. owner is a name \
or role if an item gives one, otherwise "unassigned".
- decisions: only decisions the items actually record. Empty if none.
- open_questions: questions the items raise that need an answer from the client.
- automation_opportunities: places where AI or automation could remove the pain the \
items describe, with the reason.

Use only what is in the items. Do not invent facts, numbers or names. Cite item ids.

ITEMS:
{items}
"""


NOTE_KINDS = ("sticky_board", "sticky_note", "handwritten", "mixed")


def collect_items(out: Path, engagement: str | None, include_printed: bool = False) -> list[dict[str, Any]]:
    kinds = NOTE_KINDS + (("printed",) if include_printed else ())
    items = []
    for line in (out / "chunks.jsonl").read_text().splitlines():
        c = json.loads(line)
        if engagement and c.get("engagement") != engagement:
            continue
        if c["kind"] not in kinds:
            continue
        if c.get("group"):
            manifest = json.loads((out / "docs" / c["document"] / "manifest.json").read_text())
            page = next(p for p in manifest["pages"] if p["page"] == c["page"])
            for n in page["notes"]:
                if n["id"] in c["note_ids"]:
                    items.append({
                        "id": f"{c['document']}:p{c['page']}#n{n['id']}",
                        "source": c["source_file"],
                        "group": c["group"],
                        "text": " ".join(n["text"].split()),
                        "needs_review": n["needs_review"],
                    })
        else:
            # One item per line, so each idea can land in its own theme.
            lines = [ln.strip().lstrip("-*•").strip() for ln in c["text"].splitlines()]
            for k, text in enumerate((t for t in lines if t and not t.startswith("#")), 1):
                items.append({
                    "id": f"{c['id']}#l{k}",
                    "source": c["source_file"],
                    "group": None,
                    "text": text,
                    "needs_review": c["needs_review"] or "[illegible" in text or "?]" in text,
                })
    return items


def render(result: dict[str, Any], items: list[dict[str, Any]], engagement: str | None) -> str:
    by_id = {i["id"]: i for i in items}

    def cite(ids: list[str]) -> str:
        known = [i for i in ids if i in by_id]
        return f" <sub>[{', '.join(known)}]</sub>" if known else ""

    lines = [f"# Workshop synthesis{' — ' + engagement if engagement else ''}", ""]
    lines += [
        f"Built from {len(items)} transcribed items. Items marked ⚠ were hard to read: "
        "check them against the photos before sharing this with the client.",
        "",
        "## Themes",
        "",
    ]
    placed: set[str] = set()
    for t in result["themes"]:
        lines += [f"### {t['name']}", "", t["summary"], ""]
        for iid in t["item_ids"]:
            if iid in by_id and iid not in placed:  # each item under one theme only
                placed.add(iid)
                it = by_id[iid]
                lines.append(f"- {it['text']}{' ⚠' if it['needs_review'] else ''}")
        lines.append("")
    lines += ["## Actions", ""]
    lines += [f"- [ ] {a['action']} — **{a['owner']}**{cite(a['item_ids'])}" for a in result["actions"]] or ["- none recorded"]
    lines += ["", "## Decisions", ""]
    lines += [f"- {d}" for d in result["decisions"]] or ["- none recorded"]
    lines += ["", "## Open questions for the client", ""]
    lines += [f"- {q}" for q in result["open_questions"]] or ["- none"]
    lines += ["", "## Automation opportunities", ""]
    lines += [f"- **{o['opportunity']}** — {o['why']}{cite(o['item_ids'])}" for o in result["automation_opportunities"]] or ["- none"]
    missing = set(by_id) - {i for t in result["themes"] for i in t["item_ids"]}
    if missing:
        lines += ["", "## Items not placed in a theme", ""]
        lines += [f"- {by_id[i]['text']}" for i in sorted(missing)]
    return "\n".join(lines) + "\n"


def synthesize(out: Path, cfg: Settings, engagement: str | None, include_printed: bool = False,
               label: str | None = None) -> Path:
    """`label` names the result in its heading; it defaults to the engagement."""
    if engagement is None:
        found = {json.loads(ln).get("engagement") for ln in (out / "chunks.jsonl").read_text().splitlines()}
        if len(found) > 1:
            raise RuntimeError(
                f"This output folder holds several engagements ({sorted(map(str, found))}). "
                "Pass -e so one client's notes are never mixed with another's."
            )
    items = collect_items(out, engagement, include_printed)
    if not items:
        raise RuntimeError("No sticky-note or handwritten items found to synthesize.")
    prompt = PROMPT.format(items=json.dumps(items, ensure_ascii=False, indent=1))
    result = VisionLLM(cfg).text(prompt, SCHEMA)
    safe = re.sub(r"[^A-Za-z0-9._-]+", "-", engagement).strip("-.") if engagement else ""
    name = f"synthesis-{safe}" if safe else "synthesis"
    (out / f"{name}.json").write_text(json.dumps({"items": items, "result": result}, indent=2, ensure_ascii=False))
    path = out / f"{name}.md"
    path.write_text(render(result, items, label or engagement))
    return path
