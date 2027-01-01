r"""Code-aware Markdown text utilities.

Most transformations (math delimiters, escaping) must never touch code. These
helpers split text into prose and code segments (fenced blocks and inline code
spans) so a transformation can be applied to prose only.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

_FENCE_RE = re.compile(r"^( {0,3})(`{3,}|~{3,})(.*)$")
_FENCE_LINE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})([^\n]*)$", re.MULTILINE)


def split_fenced(text: str) -> list[tuple[bool, str]]:
    """Split into (is_code, chunk) by fenced code blocks; unclosed fences run to the end."""
    if "```" not in text and "~~~" not in text:
        return [(False, text)] if text else []
    chunks: list[tuple[bool, str]] = []
    start = 0
    fence: str | None = None
    for match in _FENCE_LINE_RE.finditer(text):
        marker, info = match.group(1), match.group(2).rstrip("\r")
        if fence is None:
            if marker[0] == "`" and "`" in info:
                continue  # not a fence: backticks in a backtick info string
            if match.start() > start:
                chunks.append((False, text[start : match.start()]))
            start, fence = match.start(), marker
        elif marker[0] == fence[0] and len(marker) >= len(fence) and not info.strip():
            end = match.end() + (1 if text.startswith("\n", match.end()) else 0)
            chunks.append((True, text[start:end]))
            start, fence = end, None
    if start < len(text):
        chunks.append((fence is not None, text[start:]))
    return chunks


def close_fences(text: str) -> str:
    """Close a dangling code fence so it cannot swallow the rest of the document."""
    if "```" not in text and "~~~" not in text:
        return text
    chunks = split_fenced(text)
    if not chunks or not chunks[-1][0]:
        return text
    last = chunks[-1][1]
    match = _FENCE_RE.match(last.splitlines()[0])
    fence = match.group(2) if match else "```"
    lines = last.splitlines()
    closing = _FENCE_RE.match(lines[-1]) if len(lines) > 1 else None
    if (
        closing
        and closing.group(2)[0] == fence[0]
        and len(closing.group(2)) >= len(fence)
        and not closing.group(3).strip()
    ):
        return text
    return text.rstrip("\n") + "\n" + fence


_INLINE_CODE_RE = re.compile(r"(`+)(.+?)(?<!`)\1(?!`)", re.DOTALL)


# What may come before anything on its line: the marks of the lists and quotes it's in, in
# any order and number. It always matches, if only the empty text at the start.
LIST_MARKS_RE = re.compile(r"[ \t]*(?:(?:[-*+]|\d{1,9}[.)])[ \t]+|>[ \t]*)*")


# The line below the head of a table. There is no other sign of a table without outer pipes.
# ``*+`` keeps a long line of dashes or spaces from being tried in many ways.
_TABLE_LINE_RE = re.compile(
    r"[ \t>]*+\|?(?:[ \t]*+:?-+:?[ \t]*+\|)+(?:[ \t]*+:?-+:?)?[ \t]*+\|?\s*"
)


# A line that ends a table without an empty one: a heading, a list or a code block. After
# one of these, a line that has pipes in it is not a row any more.
_NO_ROW_RE = re.compile(r"[ \t>]*+(?:#{1,6}[ \t]|[-*+][ \t]|\d{1,9}[.)][ \t]|```|~~~)")
# Far more than such a table has. The search for its head stops there, so that it can't read
# a long text for every picture.
_MAX_ROWS = 1_000


# What is no paragraph, or ends one without an empty line: a heading, a quote, a table, a
# tag, a code block, or a rule. The last part is a mark of ``literals``, which stands for code
# or the like while that is set aside.
_NO_PARAGRAPH_RE = re.compile(
    r"#{1,6}(?:[ \t]|$)|[>|<]|```|~~~|(?:(?:\*[ \t]*+){3,}|(?:-[ \t]*+){3,}|(?:_[ \t]*+){3,})$"
    r"|\ue2f0\d+\ue2f1"
)


def continues_paragraph(line: str, above: str) -> bool:
    """Tell whether a line at the left edge goes on with the paragraph above it.

    In Markdown, such a line also belongs to a list item if the paragraph does, although it
    isn't indented. So it doesn't end the list, and what is indented below it is still in
    the item.

    Args:
        line: A line that starts with a character, and with no mark of a list.
        above: The line directly above it.

    Returns:
        True if both are words of one paragraph. False if the line above has no words, or if
        either of the two starts something of its own, such as a heading or a code block.
        The marks of a list before the words of the line above don't matter.
    """
    # Only the first match, which is at the start, even if it is empty.
    words = LIST_MARKS_RE.sub("", above, count=1)
    return bool(words.strip()) and not (
        _NO_PARAGRAPH_RE.match(line) or _NO_PARAGRAPH_RE.match(words)
    )


def is_in_table(before: str, after: str) -> bool:
    """Tell whether what stands between two texts is in a row of a table.

    This decides whether pictures have to stay on one line. A row that starts with a pipe is
    easy to tell. Markdown also has tables without outer pipes, where a row is any line
    below the line of dashes, so the lines above are read upward until that one is found or
    something ends the table, but at most ``_MAX_ROWS`` of them.

    What is alone on its line isn't in the table: it was meant to be below it. Markdown
    would still take it for a row, so the caller gives it a paragraph of its own.

    Args:
        before: The text before the place in question, at least from its last empty line on.
        after: The text after it, at least to the end of the next line.

    Returns:
        True if it is in a row. Also in the head of a table, which is known by the line of
        dashes below it.
    """
    *above, line = before.rsplit("\n", 1)
    if line.lstrip().startswith("|"):
        return True
    rest, _, below = after.partition("\n")
    if not (line + rest).strip(" \t\r>"):
        return False
    # The place is in the head, if there is a pipe on its line and the dashes come next.
    if "|" in line + rest and _TABLE_LINE_RE.fullmatch(below.partition("\n")[0]):
        return True
    # Every line from there down to this one is a row, up to the first empty one.
    # ``end`` is where the line above the current one ends; 0 means that there is nothing to
    # look at.
    end = len(above[0]) if above and not _NO_ROW_RE.match(line) else 0
    for _ in range(_MAX_ROWS):
        if end <= 0:
            break
        start = before.rfind("\n", 0, end) + 1
        row = before[start:end]
        if not row.strip(" \t\r>"):
            return False
        if _TABLE_LINE_RE.fullmatch(row):
            return True
        if _NO_ROW_RE.match(row):
            return False
        end = start - 1
    return False


def map_prose(text: str, *transforms: Callable[[str], str]) -> str:
    """Apply ``transforms``, in order, to everything except fenced and inline code.

    The text is split once, so the transforms must not create code (backticks or
    fences) themselves.
    """

    def apply(segment: str) -> str:
        for transform in transforms:
            segment = transform(segment)
        return segment

    out: list[str] = []
    for is_code, chunk in split_fenced(text):
        if is_code:
            out.append(chunk)
            continue
        if "`" not in chunk:
            out.append(apply(chunk))
            continue
        position = 0
        for match in _INLINE_CODE_RE.finditer(chunk):
            out.append(apply(chunk[position : match.start()]))
            out.append(match.group(0))
            position = match.end()
        out.append(apply(chunk[position:]))
    return "".join(out)


# A pipe that isn't escaped: the backslashes before it, if any, escape each other. Group 1
# keeps them.
_BARE_PIPE_RE = re.compile(r"(?<!\\)((?:\\\\)*)\|")


def pipes_escaped(text: str) -> str:
    """Escape a text for a cell of a table, where a pipe would start the next cell.

    In ordinary text, a pipe that has a backslash already stays as it is. In code a
    backslash is part of the code, so there every pipe gets one more, which the table takes
    away again.

    Args:
        text: What is in the cell, on one line.

    Returns:
        The text with every pipe safe, and formulas with double lines still correct.
    """
    out: list[str] = []
    position = 0
    for match in _INLINE_CODE_RE.finditer(text):
        out.append(_prose_pipes_escaped(text[position : match.start()]))
        out.append(match[0].replace("|", "\\|"))
        position = match.end()
    out.append(_prose_pipes_escaped(text[position:]))
    return "".join(out)


def _prose_pipes_escaped(text: str) -> str:
    r"""Escape the pipes of a text that has no inline code in it.

    Args:
        text: A part of a cell between two pieces of code.

    Returns:
        The text with a backslash before each pipe that had none. In math, a double line is
        ``\Vert`` instead.
    """
    # In math, a pipe with a backslash is a double line. The table would take the backslash
    # away, and leave a single one. ``\Vert`` is the same sign without a pipe. The space
    # after it keeps it apart from a letter that follows.
    for math in (_INLINE_MATH_RE, _DISPLAY_MATH_RE, _DOLLARS_RE, _DOLLAR_RE):
        text = math.sub(lambda m: _DOUBLE_LINE_RE.sub(r"\1\\Vert ", m[0]), text)
    return _BARE_PIPE_RE.sub(r"\1\\|", text)


_DISPLAY_MATH_RE = re.compile(r"\\\[(.+?)\\\]", re.DOTALL)
_INLINE_MATH_RE = re.compile(r"\\\((.+?)\\\)", re.DOTALL)
# Math between double dollars, on one line.
_DOLLARS_RE = re.compile(r"(?<![\\$])\$\$(?:\\.|[^\\$\n])+\$\$(?!\$)")
# Between single dollars it is math only without a space at either end, and never with a digit
# or a word right outside or a digit first: "$5 or $6" and "US$5" are about money.
_DOLLAR_RE = re.compile(r"(?<![\\$\w])\$(?![\s$\d])(?:\\.|[^\\$\n])+(?<!\s)\$(?![\w$])")
# A pipe with a backslash that isn't itself escaped. Group 1 keeps the pairs before it.
_DOUBLE_LINE_RE = re.compile(r"(?<!\\)((?:\\\\)*)\\\|")


def math_to_dollars(segment: str) -> str:
    """Prose-level part of :func:`convert_math`."""
    if "\\[" in segment:
        segment = _DISPLAY_MATH_RE.sub(lambda m: f"$${m.group(1)}$$", segment)
    if "\\(" in segment:
        segment = _INLINE_MATH_RE.sub(lambda m: f"${m.group(1).strip()}$", segment)
    return segment


def convert_math(text: str) -> str:
    r"""Rewrite ``\[ … \]`` and ``\( … \)`` to ``$$ … $$`` and ``$ … $``.

    Obsidian and GitHub only understand dollar delimiters.
    """
    return map_prose(text, math_to_dollars)


_CURRENCY_RE = re.compile(r"(?<![\\$\w])\$(?=\d)")


def currency_escaped(segment: str) -> str:
    """Prose-level part of :func:`escape_currency`."""
    return _CURRENCY_RE.sub(r"\\$", segment) if "$" in segment else segment


def escape_currency(text: str) -> str:
    """Escape ``$5``-style amounts so they don't open inline math in Obsidian."""
    if "$" not in text:
        return text
    return map_prose(text, currency_escaped)


_HTML_TAG_RE = re.compile(r"<(?=[A-Za-z/!?])")


def html_escaped(segment: str) -> str:
    """Prose-level part of :func:`escape_html`."""
    return _HTML_TAG_RE.sub("&lt;", segment) if "<" in segment else segment


def escape_html(text: str) -> str:
    """Neutralize raw HTML in user-typed text so it shows literally."""
    if "<" not in text:
        return text
    return map_prose(text, html_escaped)


def link_url(url: str) -> str:
    """A URL that survives as a Markdown link destination."""
    url = url.strip().replace(" ", "%20").replace("<", "%3C").replace(">", "%3E")
    if url.count("(") != url.count(")"):
        url = url.replace("(", "%28").replace(")", "%29")
    return url


def fence_for(content: str, char: str = "`") -> str:
    """A code fence long enough to wrap ``content`` safely."""
    longest = max((len(m) for m in re.findall(re.escape(char) + "{3,}", content)), default=0)
    return char * max(3, longest + 1)


def blockquote(text: str) -> str:
    """Prefix every line with ``> ``."""
    return "\n".join(f"> {line}" if line else ">" for line in text.strip("\n").split("\n"))


def escape_inline(text: str) -> str:
    """Make a short string safe inside link text, headings, or ``<summary>``."""
    text = " ".join(text.split())
    return re.sub(r"([\\`*_\[\]<>#|])", r"\\\1", text)


def escape_words(text: str) -> str:
    """Escape words for text that the renderer still changes.

    This is ``escape_inline`` with one difference. ``math_to_dollars`` would take square
    brackets with a backslash for math, so a picture's title such as "[red]" became a
    formula. These are written as entities instead.

    Args:
        text: Words from an attribute, such as a title.

    Returns:
        The words on one line, with the signs escaped that ``escape_inline`` knows, and
        without brackets that look like math.
    """
    return escape_inline(text).replace(r"\[", "&#91;").replace(r"\]", "&#93;")
