"""Markdown parsing, frontmatter handling, link/tag extraction, and chunking."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from datetime import date, datetime
from pathlib import PurePosixPath
from zoneinfo import ZoneInfo

import yaml
from pydantic import ValidationError

from pcx.models import DocumentChunk, LinkRef, Note, NoteMetadata, SectionOp

_FENCE_RE = re.compile(r"^\s{0,3}(`{3,}|~{3,})")
_ATX_HEADING_RE = re.compile(r"^\s{0,3}(#{1,6})\s+(.+?)\s*$")
_INLINE_CODE_RE = re.compile(r"(`+)(?:(?!\1).)*?\1", re.DOTALL)
_WIKILINK_RE = re.compile(r"(?<!!)\[\[([^\[\]\n]+?)\]\]")
_MD_LINK_RE = re.compile(r"(?<!!)\[([^\[\]\n]*)\]\(([^()\n]+?)\)")
_URI_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*:")
_INLINE_TAG_RE = re.compile(r"(?<!\S)#([\w][\w/-]*)")
_HEX_COLOR_RE = re.compile(r"(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})")
_HEX4_DIGIT_RE = re.compile(r"(?=.*\d)[0-9a-fA-F]{4}")


def _normalize_text(raw: str) -> str:
    """Normalize line endings and Unicode form (NFC)."""
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    return unicodedata.normalize("NFC", text)


def compute_content_hash(raw: str) -> str:
    """Return SHA-256 hex digest of normalized UTF-8 text."""
    normalized = _normalize_text(raw)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def today_iso(tz_name: str = "Europe/Istanbul") -> str:
    """Return today's date as YYYY-MM-DD in the given IANA timezone."""
    return datetime.now(ZoneInfo(tz_name)).date().isoformat()


def _coerce_frontmatter_dict(raw_data: dict[object, object]) -> dict[str, object]:
    """Normalize YAML-parsed values so NoteMetadata validates cleanly."""
    data: dict[str, object] = {str(k): v for k, v in raw_data.items()}

    for key in ("created", "updated"):
        val = data.get(key)
        if isinstance(val, (datetime, date)):
            data[key] = val.isoformat()

    if "tags" in data:
        tags_val = data["tags"]
        if tags_val is None:
            data["tags"] = []
        elif isinstance(tags_val, str):
            data["tags"] = [tags_val] if tags_val.strip() else []
        elif isinstance(tags_val, list):
            data["tags"] = [str(item) for item in tags_val if item is not None]

    if "sensitivity" in data and isinstance(data["sensitivity"], str):
        data["sensitivity"] = data["sensitivity"].strip().lower()

    for key in ("type", "status"):
        if key in data and data[key] is None:
            data.pop(key)

    return data


def parse_frontmatter(raw: str) -> tuple[NoteMetadata, str]:
    """Parse leading YAML frontmatter if present; fall back gracefully on errors."""
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    if text.startswith("\ufeff"):
        text = text[1:]

    lines = text.split("\n")
    if not lines or lines[0].rstrip() != "---":
        return NoteMetadata(), text

    end_idx: int | None = None
    for idx in range(1, len(lines)):
        if lines[idx].rstrip() == "---":
            end_idx = idx
            break

    if end_idx is None:
        return NoteMetadata(), text

    yaml_block = "\n".join(lines[1:end_idx])
    body = "\n".join(lines[end_idx + 1 :]).lstrip("\n")

    try:
        parsed = yaml.safe_load(yaml_block)
    except yaml.YAMLError:
        return NoteMetadata(), body

    if not isinstance(parsed, dict):
        return NoteMetadata(), body

    coerced = _coerce_frontmatter_dict(parsed)
    try:
        metadata = NoteMetadata.model_validate(coerced)
    except ValidationError:
        return NoteMetadata(), body

    return metadata, body


def render_markdown(metadata: NoteMetadata, body: str) -> str:
    """Serialize NoteMetadata YAML frontmatter and body into Markdown."""
    fm_dict = metadata.to_frontmatter_dict()
    yaml_str = yaml.safe_dump(
        fm_dict,
        sort_keys=False,
        allow_unicode=True,
        default_flow_style=False,
    )
    clean_body = body.replace("\r\n", "\n").replace("\r", "\n").lstrip("\n")
    if clean_body:
        if not clean_body.endswith("\n"):
            clean_body += "\n"
        return f"---\n{yaml_str}---\n\n{clean_body}"
    return f"---\n{yaml_str}---\n"


def _strip_closing_hashes(heading_text: str) -> str:
    """Strip optional ATX closing hashes from a heading title."""
    return re.sub(r"\s+#+$", "", heading_text).strip()


def _iter_non_fenced_lines(text: str) -> list[tuple[int, str, bool]]:
    """Return (line_idx, line, in_fence) for each line in text."""
    result: list[tuple[int, str, bool]] = []
    fence_char: str | None = None
    fence_len = 0

    for idx, line in enumerate(text.replace("\r\n", "\n").replace("\r", "\n").split("\n")):
        fence_match = _FENCE_RE.match(line)
        if fence_match:
            marker = fence_match.group(1)
            if fence_char is None:
                fence_char = marker[0]
                fence_len = len(marker)
                result.append((idx, line, True))
                continue
            if marker[0] == fence_char and len(marker) >= fence_len and line.strip() == marker:
                fence_char = None
                fence_len = 0
                result.append((idx, line, True))
                continue

        result.append((idx, line, fence_char is not None))

    return result


def _strip_code_from_body(body: str) -> str:
    """Remove fenced code blocks and inline code spans for link/tag scanning."""
    non_fenced_lines = [
        "" if in_fence else line for _, line, in_fence in _iter_non_fenced_lines(body)
    ]
    without_fences = "\n".join(non_fenced_lines)
    return _INLINE_CODE_RE.sub(" ", without_fences)


def extract_title(path: str, body: str) -> str:
    """Extract first H1 heading from body, falling back to filename stem."""
    for _, line, in_fence in _iter_non_fenced_lines(body):
        if in_fence:
            continue
        match = _ATX_HEADING_RE.match(line)
        if match and len(match.group(1)) == 1:
            title = _strip_closing_hashes(match.group(2))
            if title:
                return title

    stem = PurePosixPath(path.replace("\\", "/")).stem
    return stem or path


def extract_links(body: str) -> list[LinkRef]:
    """Extract Obsidian wikilinks and relative markdown links, deduplicated in order."""
    cleaned = _strip_code_from_body(body)
    matches: list[tuple[int, LinkRef]] = []

    for match in _WIKILINK_RE.finditer(cleaned):
        inner = match.group(1)
        target = inner.split("|", 1)[0].split("#", 1)[0].strip()
        if target:
            matches.append((match.start(), LinkRef(target=target, link_type="wikilink")))

    for match in _MD_LINK_RE.finditer(cleaned):
        raw_target = match.group(2).strip()
        if not raw_target:
            continue
        if raw_target.startswith("<") and ">" in raw_target:
            raw_target = raw_target[1 : raw_target.index(">")].strip()
        else:
            raw_target = raw_target.split()[0]

        if not raw_target or raw_target.startswith("#"):
            continue
        if _URI_SCHEME_RE.match(raw_target):
            continue

        target = raw_target.split("#", 1)[0].strip()
        if target:
            matches.append((match.start(), LinkRef(target=target, link_type="markdown")))

    matches.sort(key=lambda item: item[0])

    seen: set[tuple[str, str]] = set()
    links: list[LinkRef] = []
    for _, ref in matches:
        key = (ref.target, ref.link_type)
        if key not in seen:
            seen.add(key)
            links.append(ref)

    return links


def extract_tags(metadata: NoteMetadata, body: str) -> list[str]:
    """Combine frontmatter tags and inline #tags; lowercase, deduplicate, and sort."""
    tags: set[str] = set()

    for tag in metadata.tags:
        clean = tag.strip().lstrip("#").lower()
        if clean:
            tags.add(clean)

    cleaned_body = _strip_code_from_body(body)
    for match in _INLINE_TAG_RE.finditer(cleaned_body):
        raw_tag = match.group(1).rstrip("/-")
        if not raw_tag:
            continue
        if raw_tag.isdigit():
            continue
        if _HEX_COLOR_RE.fullmatch(raw_tag) or _HEX4_DIGIT_RE.fullmatch(raw_tag):
            continue
        tags.add(raw_tag.lower())

    return sorted(tags)


def _split_oversized_paragraph(paragraph: str, max_chars: int, overlap_chars: int) -> list[str]:
    """Split a single paragraph exceeding max_chars with overlap."""
    if len(paragraph) <= max_chars:
        return [paragraph]

    eff_overlap = max(0, min(overlap_chars, max_chars - 1))
    pieces: list[str] = []
    start = 0
    length = len(paragraph)

    while start < length:
        end = min(start + max_chars, length)
        if end < length:
            split_at = paragraph.rfind(" ", start + max_chars // 2, end)
            if split_at == -1:
                split_at = paragraph.rfind("\n", start + max_chars // 2, end)
            if split_at > start:
                end = split_at

        piece = paragraph[start:end].strip()
        if piece:
            pieces.append(piece)

        if end >= length:
            break

        next_start = max(start + 1, end - eff_overlap)
        if eff_overlap > 0 and next_start < end:
            word_start = paragraph.find(" ", next_start, end)
            if word_start != -1 and word_start + 1 < end:
                next_start = word_start + 1
        start = next_start

    return pieces


def _tail_overlap(paragraphs: list[str], overlap_chars: int) -> list[str]:
    """Select trailing paragraphs (or tail slice) up to overlap_chars."""
    if overlap_chars <= 0 or not paragraphs:
        return []

    selected: list[str] = []
    total_len = 0
    for para in reversed(paragraphs):
        added = len(para) if not selected else len(para) + 2
        if total_len + added <= overlap_chars:
            selected.append(para)
            total_len += added
        else:
            break

    if selected:
        selected.reverse()
        return selected

    last = paragraphs[-1]
    tail = last[-overlap_chars:]
    space_idx = tail.find(" ")
    if 0 < space_idx < len(tail) // 2:
        trimmed = tail[space_idx + 1 :].strip()
        if trimmed:
            return [trimmed]
    stripped = tail.strip()
    return [stripped] if stripped else []


def _split_section_text(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    """Split section text on paragraph boundaries with overlap_chars overlap."""
    stripped = text.strip()
    if not stripped:
        return []
    if len(stripped) <= max_chars:
        return [stripped]

    raw_paragraphs = [p.strip() for p in re.split(r"\n\s*\n", stripped) if p.strip()]
    units: list[str] = []
    for para in raw_paragraphs:
        units.extend(_split_oversized_paragraph(para, max_chars, overlap_chars))

    eff_overlap = max(0, min(overlap_chars, max_chars - 1))
    chunks: list[str] = []
    current: list[str] = []

    for unit in units:
        if not current:
            current = [unit]
            continue

        candidate_len = sum(len(p) for p in current) + 2 * len(current) + len(unit)
        if candidate_len <= max_chars:
            current.append(unit)
            continue

        chunks.append("\n\n".join(current))
        overlap_units = _tail_overlap(current, eff_overlap)
        while overlap_units:
            combined_len = (
                sum(len(p) for p in overlap_units) + 2 * len(overlap_units) + len(unit)
            )
            if combined_len <= max_chars:
                break
            overlap_units.pop(0)
        current = [*overlap_units, unit]

    if current:
        chunks.append("\n\n".join(current))

    return chunks


def _format_heading_path(stack: list[tuple[int, str]], title: str) -> str:
    """Build 'Title > Section > Subsection' heading path."""
    parts = [text for _, text in stack]
    if not parts:
        return title
    if title and parts[0] != title:
        return " > ".join([title, *parts])
    return " > ".join(parts)


def chunk_markdown(
    body: str,
    title: str,
    *,
    max_chars: int = 1200,
    overlap_chars: int = 150,
) -> list[DocumentChunk]:
    """Split Markdown body into heading-aware chunks with overlap."""
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")

    stack: list[tuple[int, str]] = []
    section_lines: list[str] = []
    chunks: list[DocumentChunk] = []

    def flush_section() -> None:
        section_text = "\n".join(section_lines).strip()
        if not section_text:
            return
        heading_path = _format_heading_path(stack, title)
        for piece in _split_section_text(section_text, max_chars, overlap_chars):
            chunks.append(
                DocumentChunk(
                    chunk_index=len(chunks),
                    heading_path=heading_path,
                    content=piece,
                )
            )

    for _, line, in_fence in _iter_non_fenced_lines(body):
        if not in_fence:
            match = _ATX_HEADING_RE.match(line)
            if match:
                flush_section()
                section_lines = []
                level = len(match.group(1))
                heading_text = _strip_closing_hashes(match.group(2))
                while stack and stack[-1][0] >= level:
                    stack.pop()
                stack.append((level, heading_text))
                continue
        section_lines.append(line)

    flush_section()
    return chunks


def update_section(
    body: str,
    heading: str,
    content: str,
    *,
    operation: SectionOp = SectionOp.REPLACE,
    create_if_missing: bool = False,
) -> str:
    """Update, append to, or prepend to the first matching ATX heading section."""
    clean_heading = re.sub(r"^#+\s*", "", heading.strip())
    clean_heading = _strip_closing_hashes(clean_heading)
    target_lower = clean_heading.lower()

    normalized_body = body.replace("\r\n", "\n").replace("\r", "\n")
    lines = normalized_body.split("\n")
    annotated = _iter_non_fenced_lines(normalized_body)

    heading_idx: int | None = None
    heading_level = 0
    section_end_idx = len(lines)

    for idx, line, in_fence in annotated:
        if in_fence:
            continue
        match = _ATX_HEADING_RE.match(line)
        if not match:
            continue
        level = len(match.group(1))
        text = _strip_closing_hashes(match.group(2))

        if heading_idx is None:
            if text.lower() == target_lower:
                heading_idx = idx
                heading_level = level
        elif level <= heading_level:
            section_end_idx = idx
            break

    new_content = content.replace("\r\n", "\n").replace("\r", "\n").strip("\n")

    if heading_idx is None:
        if not create_if_missing:
            raise KeyError(f"Heading not found: {heading}")
        base = normalized_body.rstrip("\n")
        if base:
            return f"{base}\n\n## {clean_heading}\n\n{new_content}\n"
        return f"## {clean_heading}\n\n{new_content}\n"

    before_str = "\n".join(lines[: heading_idx + 1])
    existing_body = "\n".join(lines[heading_idx + 1 : section_end_idx]).strip("\n")
    after_lines = lines[section_end_idx:]
    while after_lines and not after_lines[-1]:
        after_lines.pop()

    if operation == SectionOp.REPLACE:
        updated_body = new_content
    elif operation == SectionOp.APPEND:
        existing_stripped = existing_body.strip()
        if existing_stripped and new_content:
            updated_body = f"{existing_stripped}\n\n{new_content}"
        else:
            updated_body = existing_stripped or new_content
    elif operation == SectionOp.PREPEND:
        existing_stripped = existing_body.strip()
        if existing_stripped and new_content:
            updated_body = f"{new_content}\n\n{existing_stripped}"
        else:
            updated_body = new_content or existing_stripped
    else:
        raise ValueError(f"Unsupported section operation: {operation}")

    parts = [before_str]
    if updated_body:
        parts.append(updated_body)
    if after_lines:
        parts.append("\n".join(after_lines))

    result = "\n\n".join(parts)
    if not result.endswith("\n"):
        result += "\n"
    return result


def parse_note(
    path: str,
    raw: str,
    *,
    chunk_max_chars: int = 1200,
    chunk_overlap_chars: int = 150,
) -> tuple[Note, list[DocumentChunk]]:
    """Parse a full Markdown note and its heading-aware document chunks."""
    metadata, body = parse_frontmatter(raw)
    title = extract_title(path, body)
    links = extract_links(body)
    tags = extract_tags(metadata, body)
    content_hash = compute_content_hash(raw)
    chunks = chunk_markdown(
        body,
        title,
        max_chars=chunk_max_chars,
        overlap_chars=chunk_overlap_chars,
    )
    note = Note(
        path=path,
        title=title,
        metadata=metadata,
        body=body,
        raw_markdown=raw,
        content_hash=content_hash,
        tags=tags,
        links=links,
    )
    return note, chunks
