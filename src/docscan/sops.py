"""Binders of how-to documents -> a catalogue of procedures (SOPs).

A scanned binder is usually one long PDF holding many procedures. This step
works on the output of `docscan run`:

1. split each document into procedures: a blank page is a separator, and a
   small LLM call per page decides whether that page starts a new procedure;
2. extract each procedure's purpose, roles, systems, steps and forms, plus
   where automation could help, citing the source pages;
3. write one markdown card per procedure, sops.jsonl, and sops.md (the index).

Everything runs on the local Ollama text model.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import Settings
from .handwriting import VisionLLM

BOUNDARY_SCHEMA = {
    "type": "object",
    "properties": {"starts_new": {"type": "boolean"}, "title": {"type": "string"}},
    "required": ["starts_new", "title"],
}

BOUNDARY_PROMPT = """These are pages from a scanned binder of company procedures \
(SOPs, work instructions, how-to guides, policies). Decide whether PAGE starts a \
new procedure or continues the one before it. A new procedure usually opens with \
its own title, document number or revision block. A table of contents or a cover \
page counts as its own section. Give the new procedure's title (or the section's \
title), or an empty string if PAGE continues the previous one.

Previous procedure: {prev_title}
Previous page ends with:
{prev_tail}

PAGE:
{page}
"""

SOP_SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "doc_number": {"type": "string"},
        "kind": {"type": "string", "enum": ["procedure", "policy", "checklist", "form", "reference", "table_of_contents", "other"]},
        "purpose": {"type": "string"},
        "owner_role": {"type": "string"},
        "roles": {"type": "array", "items": {"type": "string"}},
        "systems": {"type": "array", "items": {"type": "string"}},
        "trigger": {"type": "string"},
        "frequency": {"type": "string"},
        "revision": {"type": "string"},
        "steps": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "role": {"type": "string"},
                    "system": {"type": "string"},
                    "page": {"type": "integer"},
                },
                "required": ["text", "role", "system", "page"],
            },
        },
        "forms": {"type": "array", "items": {"type": "string"}},
        "automation_opportunities": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "idea": {"type": "string"},
                    "why": {"type": "string"},
                    "steps": {"type": "array", "items": {"type": "integer"}},
                },
                "required": ["idea", "why", "steps"],
            },
        },
        "gaps": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["title", "doc_number", "kind", "purpose", "owner_role", "roles", "systems", "trigger",
                 "frequency", "revision", "steps", "forms", "automation_opportunities", "gaps"],
}

SOP_PROMPT = """Below is the text of one section of a scanned company binder, page by \
page. Extract it as a structured procedure.

- Use only what the text says. Use "" or [] when something is not stated; never guess \
names, numbers, systems or dates.
- steps: the procedure's steps in order, one action each, with the role and system \
(software, form, machine) named in that step, and the page it is on.
- systems: software, tools and equipment the procedure uses.
- forms: forms, templates and documents it references.
- automation_opportunities: steps that are manual re-keying, copying between systems, \
chasing approvals, paper checklists or lookups that software or AI could remove. Cite \
step numbers (1-based). Empty if none.
- gaps: things a new employee could not do from this text alone (missing owner, \
undefined term, step that says "as usual", outdated system names, etc.).
- Text marked [illegible] or [word?] was hard to read: keep it as is.

SECTION (pages {first}-{last} of {source}):
{text}
"""

MAX_SECTION_CHARS = 60_000  # about 15k tokens; longer sections are cut, and the card says so


@dataclass
class Section:
    document: str
    source: str
    title: str
    pages: list[dict[str, Any]] = field(default_factory=list)

    @property
    def first(self) -> int:
        return self.pages[0]["page"]

    @property
    def last(self) -> int:
        return self.pages[-1]["page"]

    @property
    def needs_review(self) -> bool:
        return any(p["needs_review"] for p in self.pages)

    def text(self) -> str:
        return "\n\n".join(f"--- page {p['page']} ---\n{p['markdown']}" for p in self.pages)


def _documents(out: Path, engagement: str | None) -> list[dict[str, Any]]:
    """Newest version of each source document, in a stable order."""
    docs: dict[str, dict[str, Any]] = {}
    for m in sorted((out / "docs").glob("*/manifest.json")):
        d = json.loads(m.read_text())
        if engagement and d.get("engagement") != engagement:
            continue
        d["_dir"] = m.parent.name
        key = d.get("source_key") or d["_dir"]
        if key not in docs or d["processed_at"] > docs[key]["processed_at"]:
            docs[key] = d
    return sorted(docs.values(), key=lambda d: d["file_name"])


def split(out: Path, cfg: Settings, engagement: str | None, llm: VisionLLM | None = None) -> list[Section]:
    llm = llm or VisionLLM(cfg)
    sections: list[Section] = []
    for d in _documents(out, engagement):
        current: Section | None = None
        for p in d["pages"]:
            if p["kind"] == "blank" or not p["markdown"].strip():
                current = None  # separator sheet
                continue
            starts, title = current is None, ""
            if current is not None:
                ans = llm.text(BOUNDARY_PROMPT.format(
                    prev_title=current.title or "(untitled)",
                    prev_tail=current.pages[-1]["markdown"][-600:],
                    page=p["markdown"][:1500],
                ), BOUNDARY_SCHEMA)
                starts, title = bool(ans.get("starts_new")), str(ans.get("title", "")).strip()
            if starts:
                if not title:
                    first = next((ln for ln in p["markdown"].splitlines() if ln.strip()), "")
                    title = first.lstrip("#").strip()[:120] or f"{d['file_name']} p{p['page']}"
                current = Section(d["_dir"], d["file_name"], title)
                sections.append(current)
            current.pages.append(p)
    return sections


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:60] or "section"


def card(sec: Section, sop: dict[str, Any], truncated: bool) -> str:
    def lst(items: list[str]) -> str:
        return ", ".join(i for i in items if i) or "—"

    head = sop.get("title") or sec.title
    lines = [f"# {head}", ""]
    if sec.needs_review or truncated:
        lines += ["> ⚠ " + " ".join(filter(None, [
            "Some source pages were hard to read: check them before relying on this card." if sec.needs_review else "",
            "The section was too long and was cut: later pages are missing here." if truncated else "",
        ])), ""]
    lines += [
        f"- **Source:** {sec.source}, pages {sec.first}–{sec.last}",
        f"- **Number / revision:** {sop.get('doc_number') or '—'} / {sop.get('revision') or '—'}",
        f"- **Type:** {sop.get('kind', '')}",
        f"- **Owner:** {sop.get('owner_role') or '—'}   **Roles:** {lst(sop.get('roles', []))}",
        f"- **Trigger / frequency:** {sop.get('trigger') or '—'} / {sop.get('frequency') or '—'}",
        f"- **Systems:** {lst(sop.get('systems', []))}",
        f"- **Forms:** {lst(sop.get('forms', []))}",
        "",
        f"**Purpose.** {sop.get('purpose') or '—'}",
        "",
        "## Steps",
        "",
    ]
    for i, s in enumerate(sop.get("steps", []), 1):
        who = " · ".join(x for x in (s.get("role"), s.get("system")) if x)
        lines.append(f"{i}. {s['text']}{f' _({who})_' if who else ''} <sub>p{s.get('page', '?')}</sub>")
    if not sop.get("steps"):
        lines.append("- no steps stated")
    lines += ["", "## Automation opportunities", ""]
    lines += [f"- **{o['idea']}** — {o['why']} (steps {', '.join(map(str, o['steps'])) or '—'})"
              for o in sop.get("automation_opportunities", [])] or ["- none spotted"]
    lines += ["", "## Gaps a new hire would hit", ""]
    lines += [f"- {g}" for g in sop.get("gaps", [])] or ["- none spotted"]
    return "\n".join(lines) + "\n"


def build(out: Path, cfg: Settings, engagement: str | None, log=print, label: str | None = None) -> Path:
    if engagement is None:
        found = {json.loads(m.read_text()).get("engagement") for m in (out / "docs").glob("*/manifest.json")}
        if len(found) > 1:
            raise RuntimeError(f"This output folder holds several engagements ({sorted(map(str, found))}). Pass -e.")
    llm = VisionLLM(cfg)
    sections = split(out, cfg, engagement, llm)
    if not sections:
        raise RuntimeError("No transcribed pages found. Run `docscan run` first.")
    log(f"{len(sections)} section(s) found")
    folder = out / "sops"
    folder.mkdir(exist_ok=True)
    records, index, front = [], [], []
    used: set[str] = set()
    for sec in sections:
        text = sec.text()
        truncated = len(text) > MAX_SECTION_CHARS
        try:
            sop = llm.text(SOP_PROMPT.format(first=sec.first, last=sec.last, source=sec.source,
                                             text=text[:MAX_SECTION_CHARS]), SOP_SCHEMA)
        except Exception as e:  # keep going: one bad section must not lose the binder
            log(f"  [red]{sec.title}: extraction failed: {e}[/]")
            sop = {"title": sec.title, "kind": "other", "gaps": [f"extraction failed: {e}"]}
        sop["title"] = " ".join(str(sop.get("title") or sec.title).split())
        if not sop.get("steps") and "extraction failed" not in str(sop.get("gaps")):
            # Cover, contents or divider pages: list them, but they get no card.
            front.append(f"{sop['title']} ({sec.source} p{sec.first}–{sec.last})")
            records.append({"id": None, "document": sec.document, "source_file": sec.source,
                            "pages": [sec.first, sec.last], **sop})
            log(f"  {sec.source} p{sec.first}-{sec.last}: {sop['title']} (no steps: listed, no card)")
            continue
        name = _slug(sop["title"])
        while name in used:
            name += "-x"
        used.add(name)
        (folder / f"{name}.md").write_text(card(sec, sop, truncated))
        records.append({"id": name, "document": sec.document, "source_file": sec.source, "pages": [sec.first, sec.last],
                        "needs_review": sec.needs_review, "truncated": truncated, **sop})
        index.append(sop | {"_name": name, "_pages": f"{sec.first}–{sec.last}", "_src": sec.source, "_review": sec.needs_review})
        log(f"  {sec.source} p{sec.first}-{sec.last}: {sop.get('title') or sec.title} ({len(sop.get('steps', []))} steps)")
    (out / "sops.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
    title = label or engagement
    lines = [f"# Procedure catalogue{' — ' + title if title else ''}", "",
             f"{len(index)} procedures from {len({i['_src'] for i in index})} file(s). ⚠ = some pages need a human check.", "",
             "| Procedure | Type | Owner | Systems | Steps | Automation ideas | Source |", "|---|---|---|---|---|---|---|"]
    for i in index:
        cell = lambda v: str(v).replace("|", "/").replace("\n", " ")  # noqa: E731
        lines.append(
            f"| [{cell(i.get('title') or i['_name'])}](sops/{i['_name']}.md){' ⚠' if i['_review'] else ''} | {i.get('kind', '')} "
            f"| {cell(i.get('owner_role') or '—')} | {cell(', '.join(i.get('systems', [])) or '—')} | {len(i.get('steps', []))} "
            f"| {len(i.get('automation_opportunities', []))} | {cell(i['_src'])} p{i['_pages']} |"
        )
    if front:
        lines += ["", "Pages with no procedure steps (cover, contents, dividers): " + "; ".join(front)]
    path = out / "sops.md"
    path.write_text("\n".join(lines) + "\n")
    return path
