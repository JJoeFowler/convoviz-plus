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
    hold_literals,
    without_marks_after_code,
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
# ChatGPT's own private-use characters: whatever of them is left once the markers are
# resolved is removed. The range stops at ``\ue2ef`` on purpose.
_PUA_RE = re.compile(r"[\ue200-\ue2ef]")  # those after it are the marks of ``literals``
_BARE_CITE_RE = re.compile(r"cite(?:turn\d+[a-z_]+\d+(?:L\d+-L\d+)?)+")
_LEGACY_PLACEHOLDER_RE = re.compile(r"【\d+(?:†[^】]{0,80})?】")
# Used to tell a span of ordinary words from a marker: ChatGPT's private-use characters,
# those of ``literals``, or the bracket that starts an old ``【11†source】`` placeholder.
_ANY_MARKER_RE = re.compile(r"[\ue200-\ue2ff【]")
# A layout component that cites pages, such as ``<Cite refs={["turn0search3"]}/>``. Group 1
# is everything after the equals sign, from which ``_TOKEN_RE`` takes the tokens.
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
    """The pages cited in one reply, each kept once and numbered in the order it is added.

    The numbers are the ones that the encoded references in the text hold, and they index
    the ``sources`` of the finished block. So a source is never removed or moved once it has
    a number.

    Two sources are the same page if they have the same address. Only sources without an
    address are compared by their title, because two searches can give one page different
    titles.
    """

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
        """Tell whether a source already has a number, without giving it one.

        The "Sources" list under a reply repeats pages that the text cites. This is how the
        caller finds the ones that are left, which would otherwise not be in the note at
        all.

        Args:
            source: The page to look for, compared the way ``add`` compares it.

        Returns:
            True if ``add`` was called with the same page before.
        """
        return (source.url, None if source.url else source.title) in self._index

    def marker(self, sources: list[Source]) -> str:
        ids = sorted({self.add(s) for s in sources if s.url or s.title})
        if not ids:
            return ""
        return CITE_OPEN + ",".join(map(str, ids)) + CITE_CLOSE


# What the export calls a list of web pictures in ``content_references``, and what the
# marker for such a list is called in the text. Both come in two spellings.
_PICTURE_TYPES = ("image_group", "image_v2")
_PICTURE_MARKERS = ("image_group", "i")


def resolve_citations(
    text: str, meta: dict[str, Any], diagnostics: Diagnostics, pieces: Pieces
) -> TextBlock:
    """Replace the citation markers of a reply, and leave its code and pictures set aside.

    The order of the steps is what makes this right:

    1. The positions in the export (``content_references``, in older messages ``citations``,
       or both) are used on the untouched text, and all at once. They count characters from
       the start of the reply, so changing even one character first would move every later
       one to the wrong words.
    2. Characters that could pass for a mark of ``literals`` are removed, and the markers
       that no position covered are resolved by their own content.
    3. The private-use characters that are left are removed, in code too. So are old source
       marks right behind a code block, which would keep it open.
    4. Code blocks and escaped text are set aside, so the later steps can't change them and
       need no list of what counts as code. Inline code stays in its sentence, and
       ``map_prose`` steps around it.
    5. ``<Cite>`` tags and leftover placeholders in ordinary text are dealt with, then
       repeated references and extra blank lines.

    Pages that only the "Sources" list under the reply names are added in a last line. A
    field of ``meta`` that is missing or has an unexpected type is skipped, never an error.

    Args:
        text: The reply as the export has it, untouched.
        meta: The message's ``metadata``.
        diagnostics: Collects the kinds of references that are not known yet.
        pieces: Receives the code, the escaped text and the web pictures. The text only has
            marks for them, so the caller has to put them back with the same object.

    Returns:
        The text with marks and encoded references, and the pages they stand for. Its
        ``pictures`` are empty: ``take_pictures`` finds them at the end, when nothing moves
        any more.
    """
    if not text:
        return TextBlock(text)
    sources = _Sources()
    # The numbers below count from the start of the reply as it was written, so until they
    # are used no character may go, and nothing can be set aside.
    refs = meta.get("content_references")
    refs = refs if isinstance(refs, list) else []
    spans = _content_reference_spans(text, refs, sources, diagnostics, pieces) if refs else []

    # Older messages have this instead of the references above. Should a message have both,
    # the two are applied together, since the positions of each fit only the untouched text.
    legacy = meta.get("citations")
    if isinstance(legacy, list) and legacy:
        spans = _with_legacy_spans(text, legacy, sources, spans)
    text = _apply_spans(text, spans)

    # The lists of pictures without a position go to the markers that are left now.
    text = _place_pictures(text, refs, pieces)
    footnote = _footnote_sources(refs)

    # Only now may characters go: nothing below counts from the start of the reply.
    text = _without_highlights(without_strays(text))
    if _OPEN in text:
        lookup = _search_result_lookup(meta)
        products = _product_lookup(refs)
        text = _MARKER_RE.sub(lambda m: _render_marker(m, lookup, products, sources), text)

    # A reader has no use for ChatGPT's private-use characters, in code either, so these go
    # everywhere. An old placeholder right behind a closing fence would keep the code block
    # open to the end of the reply, so it has to go before the code is looked for. What
    # comes after this leaves code blocks alone.
    text = without_marks_after_code(_PUA_RE.sub("", text))
    text = hold_literals(text, pieces)

    if "<Cite" in text:
        lookup = _search_result_lookup(meta)

        def cite(match: re.Match[str]) -> str:
            """Turn one ``<Cite>`` tag into references to the pages it names.

            The tag stays as it is if none of its tokens is known.
            """
            tokens = _TOKEN_RE.findall(match[1])
            # An unresolved tag stays, and is dropped with the rest of the layout.
            # ``pages_found`` then lists the reply's pages, so they are not lost.
            return sources.marker([lookup[t] for t in tokens if t in lookup]) or match[0]

        text = map_prose(text, lambda segment: _CITE_TAG_RE.sub(cite, segment))

    # What no reference explained. In code, the same characters are what the reply is about,
    # and ``map_prose`` leaves them alone.
    text = map_prose(text, lambda s: _BARE_CITE_RE.sub("", _LEGACY_PLACEHOLDER_RE.sub("", s)))
    text = _tidy_blank_lines(_collapse_repeats(text))
    if uncited := [f for f in footnote if not sources.known(f)]:
        text = text.rstrip() + "\n\nSources: " + sources.marker(uncited)
    return TextBlock(text, tuple(sources.items))


def pages_found(text: str, meta: dict[str, Any]) -> tuple[Source, ...]:
    """List the pages of a reply whose ``<Cite>`` tags can't be matched to one of them.

    The 2026 export lists the pages a reply's search found, but no longer says which one a
    tag such as ``turn0search3`` means. A footnote at the wrong sentence would be worse than
    none, so the reply gets one folded list of all its pages instead.

    There is a list only if at least one tag outside code names a token that can't be looked
    up. If all of them can, the reply has footnotes already.

    Args:
        text: The reply as the export has it, with its tags.
        meta: The message's ``metadata``, with its ``search_result_groups``.

    Returns:
        The pages with an address, each once, in the order the search found them. Empty if
        no list is needed or there are none.
    """
    tags: list[str] = []
    if "<Cite" in text:
        # A tag shown as an example in a code block cites nothing. The pieces are thrown
        # away, since only the tags are wanted here.
        text = hold_literals(without_strays(text), Pieces())
        # ``map_prose`` is used only to visit the text outside inline code. ``extend``
        # returns None, so ``or`` hands the segment back unchanged.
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
    """Replace the parts of a text that spans name, from the last to the first.

    In this order, a replacement moves only text that is already done. Of two spans that
    start at the same place, the longer one comes first: an empty span is an insertion
    before it, and the two don't overlap.

    Args:
        text: The text that the positions count in.
        spans: Start, end and replacement of each, in any order.

    Returns:
        The text with the replacements. A span that reaches into one further on is skipped.
    """
    last_start = len(text) + 1
    for start, end, replacement in sorted(spans, key=lambda s: s[:2], reverse=True):
        if end > last_start:
            continue  # overlaps an already-applied span
        text = text[:start] + replacement + text[end:]
        last_start = start
    return text


def _without_highlights(text: str) -> str:
    """Remove the two characters that ChatGPT puts around a highlighted part of a text.

    They sit inside other markers too, such as the name of an entity, and would keep a
    marker from being recognized. What they surround is ordinary text and stays.

    Args:
        text: Any part of a reply.

    Returns:
        The same text without them.
    """
    return text.replace("\ue203", "").replace("\ue204", "")


def _is_quoted(text: str, span: tuple[int, int], code: LiteralRanges) -> bool:
    """Tell whether a span is ordinary text inside code, which must not be replaced.

    A reference that has lost its position is found by its words, and the same words can
    stand in a code example. A real marker is different: a reader has no use for it in code
    either, so one that ended up there is still replaced.

    Args:
        text: The reply that the span belongs to.
        span: Where it starts and where it ends, the end not included.
        code: The code and escaped parts of the same text.

    Returns:
        True if the span starts in code and has no character of a marker in it.
    """
    return span[0] in code and not _ANY_MARKER_RE.search(text, *span)


def _locate(
    text: str, start: Any, end: Any, matched: str | None, taken: set[int], code: LiteralRanges
) -> tuple[int, int] | None:
    """Find the span of a reference, whatever unit its positions are counted in.

    ChatGPT's page counts in UTF-16 units, where an emoji is two, and Python counts it as
    one. Exports have had both. So the positions are tried as Python's own first and as
    UTF-16 after that, and count only if the text there is the one the reference says, or if
    it says none.

    If neither fits, the text is searched for. The first place counts where no earlier
    reference that was replaced starts, and that is not an ordinary word in code: two
    references with the same text belong to two places, in their order. A text of nothing but
    spaces is not searched for. It stands between all words, so the first place would be a
    wrong one, and two words of the reply would be joined there.

    Args:
        text: The untouched reply.
        start: The position in the export, of any type, since the export is not trusted.
        end: The position just after the span, likewise.
        matched: What the reference says stands there, or None if it doesn't say.
        taken: Where the spans of earlier references start, if they got a replacement.
        code: The code and escaped parts of the text.

    Returns:
        Where the span starts and ends in Python's units, or None if it isn't there.
    """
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
    if matched and matched.strip():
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
    """Find every reference with a position or a text, and what goes in its place.

    All positions belong to the same untouched text, so nothing is replaced here. The caller
    applies the spans together, from the last to the first.

    A picture reference without either is left for ``_place_pictures``.

    Args:
        text: The untouched reply.
        refs: The message's ``content_references``, of any shape.
        sources: Receives the pages that are cited.
        diagnostics: Collects the kinds that are not known.
        pieces: Receives the lists of web pictures.

    Returns:
        Start, end and replacement for each that was found and has a replacement, in the
        order of the export.
    """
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
    """Decide what one reference becomes in the note.

    What a reader would miss is kept: pages become footnotes, pictures and charts become
    links and tables, and names become words. What only controls ChatGPT's page becomes
    nothing. A kind that isn't known is reported, so that a new kind shows up in the
    summary, and then its ``alt`` is used if that is text, even empty, and otherwise its
    links. A widget that isn't known has only its ``alt``.

    Args:
        ref: One entry of ``content_references``.
        span: The text it stands for.
        sources: Receives the pages that are cited.
        diagnostics: Collects the kinds that are not known.
        pieces: Receives the lists of web pictures.

    Returns:
        The replacement, which can be empty. None means that the span stays as it is for
        now: the text there is already right, the marker itself says more and is resolved in
        the next pass, or a kind that isn't known has neither ``alt`` nor links.
    """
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
    """Collect the pages that a reference names, from whichever field has them.

    The export has used several fields for this. Of ``items``, ``sources`` and
    ``fallback_items``, the first that names a page is used, which takes an address or a
    title. One with only empty entries says nothing, so the next one is read: otherwise the
    page that it names would be missing in the note. If none names a page, the reference
    itself may be the page. If that isn't one either, the plain addresses in ``safe_urls``
    are used, which some product references have.

    Args:
        ref: One entry of ``content_references``.

    Returns:
        The pages with an address or a title, each followed by the ones that support it.
        Repeated pages stay in the list: ``_Sources`` gives them one number.
    """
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

        # Entries without address and title must not keep the next field from being read.
        found = [s for s in found if s.url or s.title]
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

    The 2026 export gives no position for them, but normally has as many as there are
    markers, in the same order. With any other number none is placed: a list at the wrong
    place would show pictures of something else.

    This runs after the spans were applied, so the markers of lists that did have a position
    are already gone and are not counted.

    Args:
        text: The reply after its spans were replaced.
        refs: The message's ``content_references``.
        pieces: Receives the lists that are placed.

    Returns:
        The text with the lists in it, or unchanged if the numbers differ.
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
    """Turn a list of web pictures into links to their pages, or to the pictures themselves.

    A picture is linked itself if no page is known. The links are what the note shows if the
    pictures are not wanted or can't be had. They stand between marks, so that the renderer
    knows this exact place later and never has to search for the same words.

    Args:
        ref: A reference to a list of pictures.
        pieces: Receives the pictures and the place of their links.

    Returns:
        The marked links in a paragraph of their own, or nothing if no picture has an
        address.
    """
    group = _picture_group(ref)
    return f"\n\n{pieces.named(group)}\n\n" if group.pictures else ""


def _picture_group(ref: dict[str, Any]) -> PictureGroup:
    """Read the pictures of a reference, with what is needed to show or download them.

    Each is linked to its page, or else to itself if the page has no web address; one
    without any is left out.
    ``key``, which names the saved file, is OpenAI's address if there is one, else the
    linked one.

    Args:
        ref: A reference to a list of pictures, whose ``images`` can have any shape.

    Returns:
        The pictures in their order, and the list of links that stands for them in the text.
    """
    images = ref.get("images")
    pictures: list[WebPicture] = []
    for entry in images if isinstance(images, list) else ():
        if not isinstance(entry, dict):
            continue
        image = entry.get("image_result") if isinstance(entry.get("image_result"), dict) else entry
        # Checked one by one: a page that is no web address must not hide the picture's own.
        url = clean_url(_text(image.get("url"))) or clean_url(_text(image.get("content_url")))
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
    """Find what names a chart's rows, and which of its columns hold values.

    A line or bar chart says so with ``xKey`` and ``series``. A pie chart uses ``nameKey``
    and ``valueKey`` instead. If these don't name a row key and at least one column that the
    data has, every key becomes a column, the first one as the name of the row: a table with
    a column too many is better than one that lost some.

    Args:
        chart: The chart's settings.
        rows: Its data, one dictionary for each row.

    Returns:
        The key of the first column and the other columns, each with at least a ``dataKey``.
        The key is empty if there is no data, and then no table can be made.
    """
    # All keys of all rows, each once and in order: a row may lack a value that others have.
    keys = list(dict.fromkeys(key for row in rows for key in row if isinstance(key, str)))
    series = chart.get("series")
    columns = [
        s
        for s in (series if isinstance(series, list) else ())
        if isinstance(s, dict) and isinstance(s.get("dataKey"), str)
    ]
    # A pie gives the key of its values here, and may have no ``series``.
    size = chart.get("valueKey")
    if size in keys and all(c["dataKey"] != size for c in columns):
        columns.append({"dataKey": size})
    # The first of the two settings that names a key the data really has.
    x_key = next((k for name in ("xKey", "nameKey") if (k := chart.get(name)) in keys), None)
    if x_key is not None and any(c["dataKey"] in keys for c in columns):
        return x_key, columns
    # Any other kind of chart: all the data there is.
    return (keys[0], [{"dataKey": key} for key in keys[1:]]) if keys else ("", [])


def chart_table(chart: Any) -> str:
    """Turn a chart into its description and a Markdown table of its data.

    A note can't show ChatGPT's charts, but the numbers are what makes them worth keeping.
    The table shows them the way the chart did, with "$" or "%", if the export has the
    formatted values or says what goes before and after them.

    Args:
        chart: What the export or a tag says about the chart, of any type.

    Returns:
        The description and the table with blank lines around them. Empty if there is no
        data that can be read, so that a caller can show something else instead.
    """
    if not isinstance(chart, dict) or not isinstance(data := chart.get("data"), list):
        return ""
    rows = [d for d in data if isinstance(d, dict)]
    x_key, columns = _chart_columns(chart, rows)
    if not x_key:
        return ""
    formatted = chart.get("formattedData")
    formatted = formatted if isinstance(formatted, list) else []

    def cell(value: Any) -> str:
        """Write one value on a single line with its pipes escaped.

        A line break or a pipe would end the cell. None gives an empty cell.
        """
        return "" if value is None else " ".join(str(value).split()).replace("|", "\\|")

    def value(index: int, column: dict[str, Any]) -> Any:
        """Find how the chart showed the value of a row in a column.

        That is the text that the export formatted, else the plain value with the column's
        prefix and suffix, or None if the row has no such value.
        """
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
    """Read one search result as a source.

    Args:
        item: An entry of the export, of which any field can be missing or have another
            type.

    Returns:
        The source. Its address is None unless it is a web address, so it can always be
        linked.
    """

    def text(key: str) -> str | None:
        """Read a field that should be text: trimmed, or None if it is empty, missing or no text."""
        value = item.get(key)
        return value.strip() or None if isinstance(value, str) else None

    return Source(
        url=clean_url(text("url")),
        title=text("title"),
        attribution=text("attribution"),
    )


def clean_url(url: str | None) -> str | None:
    """Return a web address without ChatGPT's tracking parameter, or None for anything else.

    ChatGPT adds ``utm_source=chatgpt.com`` to the links it cites. It says where the reader
    came from and nothing about the page. That parameter goes, with what separated it from
    the others, and so does a "?" or "&" at the very end. A "#" and what follows it, which
    name a place on the page, stay.

    Args:
        url: An address from the export or from a tag.

    Returns:
        The address, or None if it is empty or doesn't start with ``http://`` or
        ``https://``. That keeps addresses such as ``javascript:`` out of the note's links.
    """
    if not url or not url.startswith(("http://", "https://")):
        return None
    # Drop the parameter, and keep the "?" or "&" before it only if another one follows. The
    # parameters end at a "#", which is only looked at, so that it stays in the address.
    url = re.sub(
        r"([?&])utm_source=chatgpt\.com(&|(?=#)|$)",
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


def _with_legacy_spans(
    text: str, citations: list[Any], sources: _Sources, spans: list[tuple[int, int, str]]
) -> list[tuple[int, int, str]]:
    """Add the spans of an older export's ``citations`` to those of ``content_references``.

    Unlike ``content_references``, these say nothing about the text at their positions, so
    they can't be checked or searched for. They are taken as Python's own, and not tried as
    UTF-16 like in ``_locate``. One that is out of range or lies in ordinary code is
    skipped.

    Two replacements of the same text would spoil each other, so where one shares a character
    with a span of ``content_references``, only one of the two can count. That is the span
    that is already there, since those say which text they mean. It gives way only if it
    would put nothing in the text, lies wholly in the older one, and the older one names a
    page: otherwise the page would be missing in the note. One that doesn't count is skipped
    before its page is added, or the page would get a number that nothing in the text uses.

    Args:
        text: The untouched reply.
        citations: The message's ``citations``, of any shape.
        sources: Receives the pages that are cited.
        spans: The spans of the message's ``content_references``. The list isn't changed.

    Returns:
        Start, end and replacement for each of both kinds that counts. The replacement is
        empty for an older source that has neither address nor title, so the placeholder
        goes away all the same.
    """
    code = LiteralRanges(text)
    kept = spans
    found: list[tuple[int, int, str]] = []
    for cit in citations:
        if not isinstance(cit, dict):
            continue
        start, end = cit.get("start_ix"), cit.get("end_ix")
        if not (isinstance(start, int) and isinstance(end, int) and 0 <= start < end <= len(text)):
            continue
        if _is_quoted(text, (start, end), code):
            continue
        meta = cit.get("metadata") if isinstance(cit.get("metadata"), dict) else {}
        source = _source(meta)

        # The spans that share a character with this one. They go only if nothing is lost.
        shared = [s for s in kept if start < s[1] and s[0] < end]
        if shared:
            says_nothing = all(not new and start <= a and b <= end for a, b, new in shared)
            if not says_nothing or not (source.url or source.title):
                continue
            kept = [s for s in kept if s not in shared]
        found.append((start, end, sources.marker([source])))
    return kept + found


# --------------------------------------------------------------------------- markers


def _search_result_lookup(meta: dict[str, Any]) -> dict[str, Source]:
    """Map tokens such as ``turn0search3`` to the pages that the searches found.

    A token is put together from the three parts of an entry's ``ref_id``: the turn, the
    kind of result and its number. Of two entries with the same token, the later one counts.
    An entry with neither address nor title is left out, so that it can't replace one that
    names a page, and so that its token counts as unknown: ``pages_found`` then lists the
    pages of the reply instead of showing nothing.

    Args:
        meta: The message's ``metadata``, of which any part can be missing or have another
            shape.

    Returns:
        The sources by their tokens.
    """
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
                source = _source(entry)
                if source.url or source.title:
                    lookup[f"turn{turn}{rtype}{index}"] = source
    return lookup


def _render_marker(
    match: re.Match[str],
    lookup: dict[str, Source],
    products: dict[str, dict[str, Any]],
    sources: _Sources,
) -> str:
    """Turn one inline marker into what the note shows for it.

    These are the markers that no reference in the export replaced. What they say themselves
    is looked up in the search results and the products.

    The payload of ``url`` and ``link`` has several parts. The first is the label, and the
    last is an address or the token of a search result.

    Args:
        match: A match of ``_MARKER_RE``: the kind in group 1, the payload in group 2.
        lookup: The search results by their tokens.
        products: The details of products by their ids.
        sources: Receives the pages that are cited.

    Returns:
        References for ``cite``, the name for ``entity``, a link for ``url`` and ``link``,
        or only its label if there is no web address, and a list for ``products``. Nothing
        for any other kind: those known so far stand for something that ChatGPT's page would
        draw.
    """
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
    """Read the name from an entity marker.

    The payload is JSON such as ``["city", "Paris", ...]``: a type, then the name.

    Args:
        span: The text with the marker in it.

    Returns:
        The name, or the first value if the second is missing or no text. If the payload
        isn't JSON, its first part as it is. None if there is no entity marker or no name in
        it.
    """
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
