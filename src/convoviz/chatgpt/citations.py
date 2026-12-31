r"""Resolve ChatGPT's inline citation markers into neutral source references.

Assistant text carries private-use "widget" markers::

    \ue200 KIND \ue202 PAYLOAD (\ue202 PAYLOAD)* \ue201

``cite`` markers point at search results (``turn0search3``), ``entity`` markers
wrap a JSON ``["type", "name", ...]``, and so on. ``metadata.content_references``
describes most of them positionally (``start_idx``/``end_idx`` + ``matched_text``).
Older messages use ``metadata.citations`` (``start_ix``/``end_ix``) with
``【11†source】`` placeholders.

The output is a :class:`~convoviz.model.TextBlock` whose text contains encoded
references (``CITE_OPEN`` "0,2" ``CITE_CLOSE``) into its ``sources`` tuple. The
renderer turns those into footnotes.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

import orjson

from convoviz.chatgpt.literals import (
    LiteralRanges,
    Pieces,
    expanded,
    hold_literals,
    take_pictures,
    without_strays,
)
from convoviz.markdown import link_url, map_prose, split_fenced
from convoviz.model import CITE_CLOSE, CITE_OPEN, PictureGroup, Source, TextBlock, WebPicture
from convoviz.pictures import is_picture_address

if TYPE_CHECKING:
    from convoviz.diagnostics import Diagnostics

_OPEN, _SEP, _CLOSE = "\ue200", "\ue202", "\ue201"
# Each segment is one separator plus non-separators, so a match splits only one way
# (no catastrophic backtracking on long runs of separators).
_MARKER_RE = re.compile(r"\ue200([A-Za-z_]+)((?:\ue202[^\ue200\ue201\ue202]*)*)\ue201")
_PUA_RE = re.compile(r"[\ue200-\ue2ef]")  # those after it are the marks of ``literals``
_BARE_CITE_RE = re.compile(r"cite(?:turn\d+[a-z_]+\d+(?:L\d+-L\d+)?)+")
# An old marker right after the end of a code block, where it would keep the block open. So
# would the end of a sentence after it, which says nothing by itself.
_AFTER_FENCE_RE = re.compile(
    r"^([ \t]*(?:>[ \t]*)*(?:`{3,}|~{3,}))[ \t]*(?:【\d+†[^】]{0,80}】[ \t]*)+[.,;:]?[ \t\r]*$",
    re.MULTILINE,
)
_LEGACY_PLACEHOLDER_RE = re.compile(r"【\d+(?:†[^】]{0,80})?】")
_ANY_MARKER_RE = re.compile(r"[\ue200-\ue2ff【]")
_CITE_TAG_RE = re.compile(r"<Cite\s+refs?=([^<>]*?)/>")
_TOKEN_RE = re.compile(r"turn\d+[a-z_]+\d+")

# content_references types whose span renders as nothing.
_DROP_TYPES = frozenset(
    {
        "hidden",
        "sources_footnote",
        "nav_list",
        "navigation_list",
        "tldr",
        "attribution",
    }
)
_LINK_TYPES = frozenset(
    {
        "grouped_webpages",
        "webpage",
        "webpage_extended",
        "grouped_webpages_model_predicted_fallback",
    }
)


class _Sources:
    def __init__(self) -> None:
        self.items: list[Source] = []
        self._index: dict[tuple[str | None, str | None], int] = {}

    def add(self, source: Source) -> int:
        key = (source.url, None if source.url else source.title)
        if key not in self._index:
            self._index[key] = len(self.items)
            self.items.append(source)
        return self._index[key]

    def known(self, source: Source) -> bool:
        return (source.url, None if source.url else source.title) in self._index

    def marker(self, sources: list[Source]) -> str:
        ids = sorted({self.add(s) for s in sources if s.url or s.title})
        if not ids:
            return ""
        return CITE_OPEN + ",".join(map(str, ids)) + CITE_CLOSE


_PICTURE_TYPES = ("image_group", "image_v2")
_PICTURE_MARKERS = ("image_group", "i")


def render_text(text: str, meta: dict[str, Any], diagnostics: Diagnostics) -> TextBlock:
    """Replace citation markers in assistant ``text`` using message ``meta``."""
    pieces = Pieces()
    block = resolve_citations(text, meta, diagnostics, pieces)
    text, pictures = take_pictures(expanded(block.text, pieces, as_source=True), pieces, "")
    return TextBlock(text, block.sources, pictures)


def resolve_citations(
    text: str, meta: dict[str, Any], diagnostics: Diagnostics, pieces: Pieces
) -> TextBlock:
    """Like :func:`render_text`, but the code and the web pictures stay in ``pieces``."""
    if not text:
        return TextBlock(text)
    sources = _Sources()
    # The numbers below count from the start of the reply as it was written, so until they
    # are used no character may go, and nothing can be set aside.
    refs = meta.get("content_references")
    if isinstance(refs, list) and refs:
        spans = _content_reference_spans(text, refs, sources, diagnostics, pieces)
        text = _apply_spans(text, spans)
        text = _place_pictures(text, refs, pieces)
        footnote = _footnote_sources(refs)
    else:
        footnote = []

    legacy = meta.get("citations")
    if isinstance(legacy, list) and legacy:
        text = _apply_spans(text, _legacy_spans(text, legacy, sources))

    text = _without_highlights(without_strays(text))
    if _OPEN in text:
        lookup = _search_result_lookup(meta)
        products = _product_lookup(refs if isinstance(refs, list) else [])
        text = _MARKER_RE.sub(lambda m: _render_marker(m, lookup, products, sources), text)

    # A private-use character is never part of code. All that comes after this is about
    # ordinary text only.
    text = _AFTER_FENCE_RE.sub(r"\1", _PUA_RE.sub("", text))
    text = hold_literals(text, pieces)

    if "<Cite" in text:
        lookup = _search_result_lookup(meta)

        def cite(match: re.Match[str]) -> str:
            tokens = _TOKEN_RE.findall(match[1])
            # An unresolved tag stays, and is dropped with the rest of the layout.
            return sources.marker([lookup[t] for t in tokens if t in lookup]) or match[0]

        text = map_prose(text, lambda segment: _CITE_TAG_RE.sub(cite, segment))

    text = map_prose(text, lambda s: _BARE_CITE_RE.sub("", _LEGACY_PLACEHOLDER_RE.sub("", s)))
    text = _tidy_blank_lines(_collapse_repeats(text))
    if uncited := [f for f in footnote if not sources.known(f)]:
        text = text.rstrip() + "\n\nSources: " + sources.marker(uncited)
    return TextBlock(text, tuple(sources.items))


def pages_found(text: str, meta: dict[str, Any]) -> tuple[Source, ...]:
    """The pages of a reply whose ``<Cite>`` tags can't be matched to one of them.

    The 2026 export lists the pages a reply's search found, but no longer says which one
    a tag such as ``turn0search3`` means.
    """
    tags: list[str] = []
    if "<Cite" in text:
        text = hold_literals(without_strays(text), Pieces())
        map_prose(text, lambda prose: tags.extend(_CITE_TAG_RE.findall(prose)) or prose)
    lookup = _search_result_lookup(meta) if tags else {}
    if not any(token not in lookup for tag in tags for token in _TOKEN_RE.findall(tag)):
        return ()
    found: dict[str, Source] = {}
    groups = meta.get("search_result_groups")
    for group in groups if isinstance(groups, list) else ():
        entries = group.get("entries") if isinstance(group, dict) else None
        for entry in entries if isinstance(entries, list) else ():
            source = _source(entry) if isinstance(entry, dict) else None
            if source and source.url:
                found.setdefault(source.url, source)
    return tuple(found.values())


# --------------------------------------------------------------------------- spans


def _apply_spans(text: str, spans: list[tuple[int, int, str]]) -> str:
    """Apply non-overlapping (start, end, replacement) spans right to left."""
    last_start = len(text) + 1
    for start, end, replacement in sorted(spans, key=lambda s: s[0], reverse=True):
        if end > last_start:
            continue  # overlaps an already-applied span
        text = text[:start] + replacement + text[end:]
        last_start = start
    return text


def _without_highlights(text: str) -> str:
    """The text without the two characters that only mark a part of it."""
    return text.replace("\ue203", "").replace("\ue204", "")


def _is_quoted(text: str, span: tuple[int, int], code: LiteralRanges) -> bool:
    """Whether the span is ordinary text in code. A marker there is no part of the code."""
    return span[0] in code and not _ANY_MARKER_RE.search(text, *span)


def _locate(
    text: str, start: Any, end: Any, matched: str | None, taken: set[int], code: LiteralRanges
) -> tuple[int, int] | None:
    """Find a reference's span, tolerating code-point vs UTF-16 index units."""
    if isinstance(start, int) and isinstance(end, int) and 0 <= start <= end:
        if (matched is None or text[start:end] == matched) and end <= len(text):
            return start, end
        cp_start, cp_end = (
            _utf16_to_codepoints(text, start),
            _utf16_to_codepoints(text, end),
        )
        if (
            cp_start is not None
            and cp_end is not None
            and (matched is None or text[cp_start:cp_end] == matched)
        ):
            return cp_start, cp_end
    if matched:
        position = text.find(matched)
        while position >= 0 and (
            position in taken or _is_quoted(text, (position, position + len(matched)), code)
        ):
            position = text.find(matched, position + 1)
        if position >= 0:
            return position, position + len(matched)
    return None


def _utf16_to_codepoints(text: str, index: int) -> int | None:
    units = 0
    for cp_index, char in enumerate(text):
        if units >= index:
            return cp_index if units == index else None
        units += 2 if ord(char) > 0xFFFF else 1
    return len(text) if units == index else None


def _content_reference_spans(
    text: str, refs: list[Any], sources: _Sources, diagnostics: Diagnostics, pieces: Pieces
) -> list[tuple[int, int, str]]:
    code = LiteralRanges(text)
    spans: list[tuple[int, int, str]] = []
    taken: set[int] = set()
    for ref in refs:
        if not isinstance(ref, dict):
            continue
        matched = ref.get("matched_text") if isinstance(ref.get("matched_text"), str) else None
        if not matched and not isinstance(ref.get("start_idx"), int):
            continue
        location = _locate(text, ref.get("start_idx"), ref.get("end_idx"), matched, taken, code)
        if location is None or _is_quoted(text, location, code):
            continue
        replacement = _content_reference_replacement(
            ref, text[location[0] : location[1]], sources, diagnostics, pieces
        )
        if replacement is None:
            continue  # leave the span for the marker pass
        taken.add(location[0])
        spans.append((location[0], location[1], replacement))
    return spans


def _content_reference_replacement(
    ref: dict[str, Any], span: str, sources: _Sources, diagnostics: Diagnostics, pieces: Pieces
) -> str | None:
    raw_kind = ref.get("type")
    kind = raw_kind if isinstance(raw_kind, str) else ""
    if kind in _DROP_TYPES:
        return ""
    if kind in _PICTURE_TYPES:
        return _image_links(ref, pieces)
    if kind == "client_defined_widget":
        data = ref["data"] if isinstance(ref.get("data"), dict) else {}
        if data.get("widget_type") == "charts_widget_v2":
            return chart_table(data.get("content"))
        widget = data.get("widget_type")
        if widget == "code_block":
            return None  # the text already holds the code's Markdown
        diagnostics.unknown_kind(f"widget:{widget if isinstance(widget, str) else '?'}", "")
        return _alt(ref) or ""
    if kind in _LINK_TYPES:
        return sources.marker(_sources_from_items(ref))
    if kind == "file":
        name = ref.get("name")
        return sources.marker([Source(None, name)]) if isinstance(name, str) else ""
    if kind == "entity" or (kind.endswith("entity") and _OPEN in span):
        return _entity_name(span) or _alt(ref) or ""
    if kind in ("products", "product_entity", "alt_text"):
        if alt := _alt(ref):
            return alt
        # A product carousel marker: rendered from its own payload later.
        return None if f"{_OPEN}products{_SEP}" in span else ""
    if kind:
        diagnostics.unknown_kind(f"content_reference:{kind}", "")
    alt = _alt(ref)
    if alt is not None:
        return alt
    if _sources_from_items(ref):
        return sources.marker(_sources_from_items(ref))
    return None


def _sources_from_items(ref: dict[str, Any]) -> list[Source]:
    found: list[Source] = []
    for key in ("items", "sources", "fallback_items"):
        items = ref.get(key)
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict):
                continue
            found.append(_source(item))
            supporting = item.get("supporting_websites")
            if isinstance(supporting, list):
                found.extend(_source(s) for s in supporting if isinstance(s, dict))
        if found:
            break
    if not found and isinstance(ref.get("url"), str):
        found.append(_source(ref))
    found = [s for s in found if s.url or s.title]
    if not found and isinstance(ref.get("safe_urls"), list):
        # Product references keep their links here only.
        found = [Source(url, None) for u in ref["safe_urls"] if (url := clean_url(_text(u)))]
    return found


def _text(value: Any) -> str | None:
    return value.strip() or None if isinstance(value, str) else None


def _footnote_sources(refs: list[Any]) -> list[Source]:
    """The "Sources" list ChatGPT shows under a reply."""
    found: list[Source] = []
    for ref in refs:
        if isinstance(ref, dict) and ref.get("type") == "sources_footnote":
            found.extend(_sources_from_items(ref))
    return found


def _place_pictures(text: str, refs: list[Any], pieces: Pieces) -> str:
    """Put the picture lists that don't say where they belong at the text's picture markers.

    The 2026 export gives no position for them, but has as many as there are markers, in
    the same order. With any other number, none is placed.
    """
    lists = [
        ref
        for ref in refs
        if isinstance(ref, dict)
        and ref.get("type") in _PICTURE_TYPES
        and not ref.get("matched_text")
        and not isinstance(ref.get("start_idx"), int)
    ]
    markers = [m for m in _MARKER_RE.finditer(text) if m[1] in _PICTURE_MARKERS] if lists else []
    if len(markers) != len(lists):
        return text
    pairs = zip(markers, lists, strict=True)
    return _apply_spans(text, [(m.start(), m.end(), _image_links(ref, pieces)) for m, ref in pairs])


def _image_links(ref: dict[str, Any], pieces: Pieces) -> str:
    """Image search results become links to the pages they come from."""
    group = _picture_group(ref)
    return f"\n\n{pieces.named(group)}\n\n" if group.pictures else ""


def _picture_group(ref: dict[str, Any]) -> PictureGroup:
    images = ref.get("images")
    pictures: list[WebPicture] = []
    for entry in images if isinstance(images, list) else ():
        if not isinstance(entry, dict):
            continue
        image = entry.get("image_result") if isinstance(entry.get("image_result"), dict) else entry
        url = clean_url(_text(image.get("url")) or _text(image.get("content_url")))
        if url:
            title = _text(image.get("title")) or "Image"
            # OpenAI's copy, large or else small. The page's own picture is never fetched.
            addresses = (_text(image.get(key)) for key in ("content_url", "thumbnail_url"))
            address = next((a for a in addresses if a and is_picture_address(a)), None)
            link = f"[{_link_text(title)}](<{url}>)"
            pictures.append(WebPicture(address or url, title, link, address))
    return PictureGroup("\n".join(f"- {p.link}" for p in pictures), tuple(pictures))


def _chart_columns(
    chart: dict[str, Any], rows: list[dict[str, Any]]
) -> tuple[str, list[dict[str, Any]]]:
    """What a chart's rows are named by, and its columns of values; empty without any data."""
    keys = list(dict.fromkeys(key for row in rows for key in row if isinstance(key, str)))
    series = chart.get("series")
    columns = [
        s
        for s in (series if isinstance(series, list) else ())
        if isinstance(s, dict) and isinstance(s.get("dataKey"), str)
    ]
    # A pie names its slices and their sizes by other keys, and may do so only there.
    size = chart.get("valueKey")
    if size in keys and all(c["dataKey"] != size for c in columns):
        columns.append({"dataKey": size})
    x_key = next((k for name in ("xKey", "nameKey") if (k := chart.get(name)) in keys), None)
    if x_key is not None and any(c["dataKey"] in keys for c in columns):
        return x_key, columns
    # Any other kind of chart: all the data there is.
    return (keys[0], [{"dataKey": key} for key in keys[1:]]) if keys else ("", [])


def chart_table(chart: Any) -> str:
    """A chart widget becomes its description and a table of its data."""
    if not isinstance(chart, dict) or not isinstance(data := chart.get("data"), list):
        return ""
    rows = [d for d in data if isinstance(d, dict)]
    x_key, columns = _chart_columns(chart, rows)
    if not x_key:
        return ""
    formatted = chart.get("formattedData")
    formatted = formatted if isinstance(formatted, list) else []

    def cell(value: Any) -> str:
        return "" if value is None else " ".join(str(value).split()).replace("|", "\\|")

    def value(index: int, column: dict[str, Any]) -> Any:
        shown = formatted[index] if index < len(formatted) else None
        if isinstance(shown, dict) and shown.get(column["dataKey"]) is not None:
            return shown[column["dataKey"]]
        raw = rows[index].get(column["dataKey"])
        suffix = column.get("valueSuffix") if isinstance(column.get("valueSuffix"), str) else ""
        prefix = column.get("valuePrefix") if isinstance(column.get("valuePrefix"), str) else ""
        return None if raw is None else f"{prefix}{raw}{suffix}"

    header = [x_key] + [_text(c.get("label")) or c["dataKey"] for c in columns]
    lines = [
        "| " + " | ".join(cell(h) for h in header) + " |",
        "|" + " --- |" * len(header),
    ]
    lines += [
        "| " + " | ".join([cell(row.get(x_key))] + [cell(value(i, c)) for c in columns]) + " |"
        for i, row in enumerate(rows)
    ]
    meta = chart.get("meta") if isinstance(chart.get("meta"), dict) else {}
    description = _text(meta.get("description"))
    table = "\n".join(lines)
    return f"\n\n{description}\n\n{table}\n\n" if description else f"\n\n{table}\n\n"


def _link_text(text: str) -> str:
    return " ".join(text.split()).replace("[", "\\[").replace("]", "\\]")


def _source(item: dict[str, Any]) -> Source:
    def text(key: str) -> str | None:
        value = item.get(key)
        return value.strip() or None if isinstance(value, str) else None

    return Source(
        url=clean_url(text("url")),
        title=text("title"),
        attribution=text("attribution"),
    )


def clean_url(url: str | None) -> str | None:
    """A web address without ChatGPT's tracking parameter, or None for anything else."""
    if not url or not url.startswith(("http://", "https://")):
        return None
    # Drop the tracking parameter ChatGPT appends to every cited link.
    url = re.sub(
        r"([?&])utm_source=chatgpt\.com(&|$)",
        lambda m: m.group(1) if m.group(2) else "",
        url,
    )
    return url.rstrip("?&")


def _alt(ref: dict[str, Any]) -> str | None:
    alt = ref.get("alt")
    if not isinstance(alt, str):
        return None
    alt = alt.strip()
    # "[Name]()" (links without targets) become plain names.
    return re.sub(r"\[([^\]]+)\]\(\)", r"\1", alt)


def _legacy_spans(text: str, citations: list[Any], sources: _Sources) -> list[tuple[int, int, str]]:
    code = LiteralRanges(text)
    spans: list[tuple[int, int, str]] = []
    for cit in citations:
        if not isinstance(cit, dict):
            continue
        start, end = cit.get("start_ix"), cit.get("end_ix")
        if not (isinstance(start, int) and isinstance(end, int) and 0 <= start < end <= len(text)):
            continue
        if _is_quoted(text, (start, end), code):
            continue
        meta = cit.get("metadata") if isinstance(cit.get("metadata"), dict) else {}
        spans.append((start, end, sources.marker([_source(meta)])))
    return spans


# --------------------------------------------------------------------------- markers


def _search_result_lookup(meta: dict[str, Any]) -> dict[str, Source]:
    """Map ``turn0search3``-style tokens to sources via ``search_result_groups``."""
    lookup: dict[str, Source] = {}
    groups = meta.get("search_result_groups")
    if not isinstance(groups, list):
        return lookup
    for group in groups:
        entries = group.get("entries") if isinstance(group, dict) else None
        if not isinstance(entries, list):
            continue
        for entry in entries:
            ref_id = entry.get("ref_id") if isinstance(entry, dict) else None
            if not isinstance(ref_id, dict):
                continue
            turn, rtype, index = (
                ref_id.get("turn_index"),
                ref_id.get("ref_type"),
                ref_id.get("ref_index"),
            )
            if isinstance(turn, int) and isinstance(rtype, str) and isinstance(index, int):
                lookup[f"turn{turn}{rtype}{index}"] = _source(entry)
    return lookup


def _render_marker(
    match: re.Match[str],
    lookup: dict[str, Source],
    products: dict[str, dict[str, Any]],
    sources: _Sources,
) -> str:
    kind = match.group(1)
    if kind == "products":
        return _product_list(match.group(2).lstrip(_SEP), products)
    payload = [p for p in match.group(2).split(_SEP) if p]
    if kind == "cite":
        tokens = [t for p in payload for t in _TOKEN_RE.findall(p)]
        return sources.marker([lookup[t] for t in tokens if t in lookup])
    if kind == "entity":
        return _entity_name(match.group(0)) or ""
    if kind in ("url", "link") and payload:
        label = _link_text(payload[0])
        target = payload[-1].strip() if len(payload) > 1 else ""
        url = clean_url(target) or (lookup[target].url if target in lookup else None)
        return f"[{label}]({link_url(url)})" if url else label
    return ""  # navlist, image_group, genui, map...


_PRODUCT_ID_RE = re.compile(r"product\d+$")


def _product_key(cite: str) -> str:
    # The marker says "turn461031product2", the reference "turn1product2".
    match = _PRODUCT_ID_RE.search(cite)
    return match.group(0) if match else cite


def _product_lookup(refs: list[Any]) -> dict[str, dict[str, Any]]:
    """Product details (``title``, ``price``, ``merchants``) by product id."""
    lookup: dict[str, dict[str, Any]] = {}
    for ref in refs:
        products = ref.get("products") if isinstance(ref, dict) else None
        for product in products if isinstance(products, list) else ():
            if isinstance(product, dict) and isinstance(product.get("cite"), str):
                lookup.setdefault(_product_key(product["cite"]), product)
    return lookup


def _product_list(payload: str, products: dict[str, dict[str, Any]]) -> str:
    """A shopping carousel becomes a list of its products' names, prices and shops.

    The payload is ``{"selections": [["turn0product1", "Name"], ...]}``. Images and
    purchase links are not in the export.
    """
    try:
        data = orjson.loads(payload)
    except orjson.JSONDecodeError:
        return ""
    selections = data.get("selections") if isinstance(data, dict) else None
    lines: list[str] = []
    for selection in selections if isinstance(selections, list) else ():
        if not (isinstance(selection, list) and selection and isinstance(selection[0], str)):
            continue
        product = products.get(_product_key(selection[0]), {})
        fallback = selection[1] if len(selection) > 1 and isinstance(selection[1], str) else None
        name = _text(product.get("title")) or _text(fallback)
        if not name:
            continue
        details = [_text(product.get("price")), _text(product.get("featured_tag"))]
        merchants = _text(product.get("merchants"))
        if merchants:
            details.append(merchants.split(" - ")[0])
        extra = " · ".join(d for d in details if d)
        lines.append(f"- **{_link_text(name)}**" + (f" — {extra}" if extra else ""))
    return "\n\n" + "\n".join(lines) + "\n\n" if lines else ""


def _entity_name(span: str) -> str | None:
    match = _MARKER_RE.search(_without_highlights(span))
    if not match or match.group(1) != "entity":
        return None
    payload = match.group(2).lstrip(_SEP)
    try:
        data = orjson.loads(payload)
    except orjson.JSONDecodeError:
        return payload.split(_SEP)[0] or None
    if isinstance(data, list) and len(data) > 1 and isinstance(data[1], str):
        return data[1]
    if isinstance(data, list) and data and isinstance(data[0], str):
        return data[0]
    return None


_REPEAT_RE = re.compile(
    re.escape(CITE_OPEN)
    + r"([\d,]+)"
    + re.escape(CITE_CLOSE)
    + r"(?:\s*"
    + re.escape(CITE_OPEN)
    + r"\1"
    + re.escape(CITE_CLOSE)
    + r")+"
)


_BLANK_RUN_RE = re.compile(r"\n{3,}")


def _tidy_blank_lines(text: str) -> str:
    """Drop the extra blank lines that block replacements (lists, tables) leave in prose."""
    if "\n\n\n" in text:
        text = "".join(
            chunk if code else _BLANK_RUN_RE.sub("\n\n", chunk)
            for code, chunk in split_fenced(text)
        )
    return text.strip("\n")


def _collapse_repeats(text: str) -> str:
    return _REPEAT_RE.sub(lambda m: CITE_OPEN + m.group(1) + CITE_CLOSE, text)
