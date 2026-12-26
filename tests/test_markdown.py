"""Unit tests for pcx.markdown."""

from __future__ import annotations

import re
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from pcx.markdown import (
    chunk_markdown,
    compute_content_hash,
    extract_links,
    extract_tags,
    extract_title,
    parse_frontmatter,
    parse_note,
    render_markdown,
    today_iso,
    update_section,
)
from pcx.models import LinkRef, NoteMetadata, SectionOp, Sensitivity


def test_compute_content_hash_normalizes_line_endings_and_unicode() -> None:
    lf = "Merhaba dünya\nİstanbul şğüöçı\n"
    crlf = "Merhaba dünya\r\nİstanbul şğüöçı\r\n"
    nfd = "Merhaba du\u0308nya\nI\u0307stanbul s\u0327g\u0306u\u0308o\u0308c\u0327ı\n"

    h_lf = compute_content_hash(lf)
    assert len(h_lf) == 64
    assert compute_content_hash(crlf) == h_lf
    assert compute_content_hash(nfd) == h_lf
    assert compute_content_hash(lf + "!") != h_lf


def test_today_iso_timezone() -> None:
    result = today_iso("Europe/Istanbul")
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", result)
    expected = datetime.now(ZoneInfo("Europe/Istanbul")).date().isoformat()
    assert result == expected


def test_frontmatter_roundtrip_with_turkish_and_extras() -> None:
    meta = NoteMetadata.model_validate(
        {
            "type": "project",
            "created": "2026-12-26",
            "updated": "2026-12-26",
            "status": "active",
            "sensitivity": Sensitivity.PRIVATE,
            "tags": ["türkçe", "mimari"],
            "owner": "Çağrı",
            "priority": 1,
        }
    )
    body = "# Güneş Enerjisi Projesi\n\nİstanbul ve İzmir sahaları için planlama.\n"
    rendered = render_markdown(meta, body)

    assert "owner: Çağrı" in rendered
    assert "türkçe" in rendered
    assert "\\u" not in rendered

    parsed_meta, parsed_body = parse_frontmatter(rendered)
    assert parsed_meta.type == "project"
    assert parsed_meta.created == "2026-12-26"
    assert parsed_meta.sensitivity == Sensitivity.PRIVATE
    assert parsed_meta.tags == ["türkçe", "mimari"]
    assert parsed_meta.model_extra == {"owner": "Çağrı", "priority": 1}
    assert parsed_body == body


def test_parse_frontmatter_unquoted_dates_and_missing_or_malformed() -> None:
    raw_unquoted_date = "---\ncreated: 2026-12-26\nupdated: 2026-12-27\ntags:\n---\n# Title\n"
    meta, body = parse_frontmatter(raw_unquoted_date)
    assert meta.created == "2026-12-26"
    assert meta.updated == "2026-12-27"
    assert meta.tags == []
    assert body == "# Title\n"

    raw_missing = "# No Frontmatter\n\nJust text.\n"
    meta_missing, body_missing = parse_frontmatter(raw_missing)
    assert meta_missing == NoteMetadata()
    assert body_missing == raw_missing

    raw_malformed = "---\ntype: [broken\n---\n# Recovered Body\n"
    meta_bad, body_bad = parse_frontmatter(raw_malformed)
    assert meta_bad == NoteMetadata()
    assert body_bad == "# Recovered Body\n"

    raw_invalid_sensitivity = "---\nsensitivity: top-secret-invalid\n---\nBody\n"
    meta_inv, body_inv = parse_frontmatter(raw_invalid_sensitivity)
    assert meta_inv == NoteMetadata()
    assert body_inv == "Body\n"


def test_extract_title_h1_and_fallback() -> None:
    assert extract_title("Projects/plan.md", "Intro\n# My Plan\n\n## Sub\n") == "My Plan"
    assert extract_title("Projects/plan.md", "## Only H2\n\nText\n") == "plan"
    assert (
        extract_title("Projects/plan.md", "```md\n# Code Heading\n```\n# Real Title\n")
        == "Real Title"
    )


def test_extract_links_wikilinks_and_markdown_dedup() -> None:
    body = """
See [[Architecture]] and [[Architecture|arch doc]] and [[Architecture#Storage]].
Also check [[People/Ali#Notes|Ali]] and ![[diagram.png]] and ![alt](photo.png).
Relative [Guide](docs/guide.md) and [Guide Again](docs/guide.md#install).
Ignore [Web](https://example.com), [Mail](mailto:a@b.com), [Anchor](#sec).
Ignore [HTTP](http://example.com) too.
Ignore `[[InCode]]` and:
```markdown
[[CodeBlockLink]]
[CodeMd](ignored.md)
```
"""
    links = extract_links(body)
    assert links == [
        LinkRef(target="Architecture", link_type="wikilink"),
        LinkRef(target="People/Ali", link_type="wikilink"),
        LinkRef(target="docs/guide.md", link_type="markdown"),
    ]


def test_extract_tags_filters_headings_hex_and_code() -> None:
    meta = NoteMetadata(tags=["Ops", "#K8s", "ops"])
    body = """
# Heading Should Not Be Tag

Working on #Dev/Backend and #türkçe_notlar and #todo.
Colors #fff, #1a2b3c, #FF00AA80 and issue #42 or #2026 should be ignored.
URL https://example.com#fragment is not a tag.
Inline `#ignored_inline` and fenced:
```python
# #ignored_in_code
```
"""
    tags = extract_tags(meta, body)
    assert tags == ["dev/backend", "k8s", "ops", "todo", "türkçe_notlar"]


def test_chunk_markdown_heading_hierarchy_and_skip_empty() -> None:
    body = """# Root Note

## Empty Section

## Section One

First section content.

### Subsection A

Subsection content.

## Section Two

Second section content.
"""
    chunks = chunk_markdown(body, "Root Note", max_chars=500, overlap_chars=50)
    assert [c.chunk_index for c in chunks] == [0, 1, 2]
    assert chunks[0].heading_path == "Root Note > Section One"
    assert chunks[0].content == "First section content."
    assert chunks[1].heading_path == "Root Note > Section One > Subsection A"
    assert chunks[1].content == "Subsection content."
    assert chunks[2].heading_path == "Root Note > Section Two"
    assert chunks[2].content == "Second section content."


def test_chunk_markdown_no_headings_and_paragraph_overlap() -> None:
    p1 = "Alpha paragraph one with enough words."
    p2 = "Beta paragraph two with enough words."
    p3 = "Gamma paragraph three with enough words."
    p4 = "Delta paragraph four with enough words."
    body = "\n\n".join([p1, p2, p3, p4])

    chunks = chunk_markdown(body, "Plain Note", max_chars=90, overlap_chars=45)
    assert len(chunks) >= 3
    assert all(c.heading_path == "Plain Note" for c in chunks)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert all(len(c.content) <= 90 for c in chunks)
    # Verify overlap: p2 appears at the end of chunk 0 and start of chunk 1
    assert p2 in chunks[0].content
    assert p2 in chunks[1].content


def test_update_section_replace_append_prepend_and_nested() -> None:
    body = """# Note

## Tasks

- Old task

### Subtasks

- Nested subtask

## Notes

Existing note.
"""
    replaced = update_section(body, "tasks", "- New task", operation=SectionOp.REPLACE)
    assert "- Old task" not in replaced
    assert "### Subtasks" not in replaced
    assert "## Tasks\n\n- New task\n\n## Notes\n\nExisting note." in replaced

    appended = update_section(body, "Notes", "Added at end.", operation=SectionOp.APPEND)
    assert appended.index("Existing note.") < appended.index("Added at end.")

    prepended = update_section(body, "## notes", "Added at top.", operation=SectionOp.PREPEND)
    assert prepended.index("Added at top.") < prepended.index("Existing note.")


def test_update_section_missing_and_create_if_missing() -> None:
    body = "# Title\n\n## Intro\n\nHello.\n"
    with pytest.raises(KeyError, match="Heading not found: Missing"):
        update_section(body, "Missing", "Content")

    created = update_section(body, "Summary", "Done.", create_if_missing=True)
    assert created == "# Title\n\n## Intro\n\nHello.\n\n## Summary\n\nDone.\n"

    empty_created = update_section("", "Summary", "Initial.", create_if_missing=True)
    assert empty_created == "## Summary\n\nInitial.\n"


def test_chunk_markdown_oversized_single_paragraph() -> None:
    para = " ".join(["kelime"] * 40)
    chunks = chunk_markdown(para, "Long Para", max_chars=80, overlap_chars=20)
    assert len(chunks) > 1
    assert all(len(c.content) <= 80 for c in chunks)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


def test_parse_note_end_to_end() -> None:
    raw = """---
type: journal
created: 2026-12-26
tags:
  - daily
---

# Günlük Not

Bugün [[Projects/PCX]] üzerinde çalışıldı #verimlilik.

## Yapılanlar

- Tasarım tamamlandı.
"""
    note, chunks = parse_note("Journal/2026-12-26.md", raw)
    assert note.path == "Journal/2026-12-26.md"
    assert note.title == "Günlük Not"
    assert note.metadata.type == "journal"
    assert note.tags == ["daily", "verimlilik"]
    assert note.links == [LinkRef(target="Projects/PCX", link_type="wikilink")]
    assert note.content_hash == compute_content_hash(raw)
    assert len(chunks) == 2
    assert chunks[0].heading_path == "Günlük Not"
    assert chunks[1].heading_path == "Günlük Not > Yapılanlar"
