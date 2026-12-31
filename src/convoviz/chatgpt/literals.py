r"""What a reply shows as it is written: code, and text that ChatGPT marked as escaped.

Everything that changes the text of a reply (citations, drafts, layout components, blank
lines) must leave these parts alone. So they are found first and set aside, each with a
short mark in its place, and put back when the rest is done.

A mark is a number between private-use characters from ``\ue2f0`` on. A reply can have such
characters too, so each mark also has a key that is made up anew in every run: nothing in an
export, however it is written there, can pass for a mark.
"""

from __future__ import annotations

import re
import secrets
from bisect import bisect_right
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

import orjson

from convoviz.chatgpt.drawings import DrawingEnds
from convoviz.markdown import LIST_MARKS_RE, fence_for, html_escaped
from convoviz.model import DrawingBlock, PictureGroup

if TYPE_CHECKING:
    from collections.abc import Iterator

    from convoviz.chatgpt.textfix import Directive

# What owns the text up to its end, so that nothing in it is markup of the reply.
_LITERAL_RE = re.compile(
    r"^(?P<indent>[ \t]*(?:(?:[-*+]|\d{1,9}[.)])[ \t]+|>[ \t]*)*)"
    r"(?P<fence>`{3,}|~{3,})(?P<info>[^\n]*)$"
    r"|(?P<ticks>`+)"
    r"|(?P<svg><svg(?=\s+[\w:-]+\s*=))"
    r"|<(?P<tag>CodeBlock|WritingBlock|escape)(?=[\s/>])",
    re.MULTILINE,
)
_ESCAPE_RE = re.compile(r"<escape>(.*?)</escape>", re.DOTALL)
_ATTRIBUTE_RE = re.compile(r"([A-Za-z_][\w-]*)\s*(=?)\s*")

# Code that is only indented. Components indent what is in them too, so it counts only
# where none is open.
_DEEP_RE = re.compile(r" {4}| {0,3}\t")
_MAYBE_DEEP_RE = re.compile(r"(?:\A|\n[ \t]*\n)(?: {4}| {0,3}\t)")
_LIST_ITEM_RE = re.compile(r" {0,3}(?:[-*+]|\d{1,9}[.)])(?:[ \t]|$)")
_NESTING_RE = re.compile(
    r"<[\w-]+(?:\s[^<>]*)?/>"
    r"|<(?P<close>/?)(?P<name>box|card|col|grid|grid-item|row|table|table-\w+|list|list-item"
    r"|text|title|caption|badge|button|checkbox)(?=[\s/>])"
)

_HOLD_OPEN, _HOLD_CLOSE, _HOLD_INLINE = "\ue2f0", "\ue2f1", "\ue2f2"
_PICTURE_OPEN, _PICTURE_TEXT, _PICTURE_CLOSE = "\ue2f3", "\ue2f4", "\ue2f5"
_KEY = f"{secrets.randbelow(10**16):016d}"
_MARKS_RE = re.compile(r"[\ue2f0-\ue2ff]")
# The mark of a code block, a draft or a drawing.
HELD_RE = re.compile(rf"{_HOLD_OPEN}{_KEY}(\d+){_HOLD_CLOSE}")
# The mark of text in the middle of a line.
HELD_INLINE_RE = re.compile(rf"{_HOLD_OPEN}{_KEY}(\d+){_HOLD_INLINE}")
_ANY_HELD_RE = re.compile(rf"{_HOLD_OPEN}{_KEY}(\d+)([{_HOLD_CLOSE}{_HOLD_INLINE}])")
_PICTURE_RE = re.compile(
    rf"{_PICTURE_OPEN}{_KEY}(\d+){_PICTURE_TEXT}([^{_PICTURE_CLOSE}]*){_PICTURE_CLOSE}"
)
_OUR_MARK_RE = re.compile(
    rf"({_PICTURE_RE.pattern}|{_HOLD_OPEN}{_KEY}\d+[{_HOLD_CLOSE}{_HOLD_INLINE}])"
)

# Tags that never close make each look at the rest of the text; after this many, stop.
_MAX_UNCLOSED = 20

_MATH_MARK_RE = re.compile(r"\\[()\[\]]|\$\$")
_MATH_ENDS = {r"\(": r"\)", r"\[": r"\]", "$$": "$$"}


@dataclass(frozen=True, slots=True)
class Held:
    """A piece that is already done, and what it was in the reply."""

    piece: str | DrawingBlock | Directive
    source: str = ""
    indent: int = 0  # how far its lines were indented
    is_markdown: bool = False  # the source can stay as it is
    is_inline: bool = False


@dataclass(slots=True)
class Pieces:
    """What is set aside while the text of one reply is changed."""

    held: list[Held] = field(default_factory=list)
    # The web pictures the text names. A mark on each side of the words carries their
    # place along, so that no one has to look for the same words again.
    pictures: list[PictureGroup] = field(default_factory=list)

    def hold(self, held: Held) -> str:
        """Set a piece aside; returns the mark that stands for it."""
        self.held.append(held)
        close = _HOLD_INLINE if held.is_inline else _HOLD_CLOSE
        return f"{_HOLD_OPEN}{_KEY}{len(self.held) - 1}{close}"

    def named(self, group: PictureGroup) -> str:
        """What the text says about ``group``, between marks."""
        self.pictures.append(group)
        number = len(self.pictures) - 1
        text = without_strays(group.text)  # a title could end the mark too early
        return f"{_PICTURE_OPEN}{_KEY}{number}{_PICTURE_TEXT}{text}{_PICTURE_CLOSE}"

    def in_table(self, text: str) -> None:
        """Remember that the web pictures named in ``text`` are in a cell of a table."""
        for match in _PICTURE_RE.finditer(text):
            number = int(match[1])
            self.pictures[number] = replace(self.pictures[number], in_table=True)


def without_marks(text: str) -> str:
    """The text without the marks of web pictures, or any other character of a mark."""
    return _MARKS_RE.sub("", _PICTURE_RE.sub(r"\2", text))


def without_strays(text: str) -> str:
    """The text without the characters of marks, except in the marks that are ours."""
    if not _MARKS_RE.search(text):
        return text
    out: list[str] = []
    position = 0
    for match in _OUR_MARK_RE.finditer(text):
        out += [_MARKS_RE.sub("", text[position : match.start()]), match[0]]
        position = match.end()
    return "".join(out) + _MARKS_RE.sub("", text[position:])


def shown_length(text: str) -> int:
    """How long the text is without its marks."""
    return len(without_marks(_ANY_HELD_RE.sub("", text)))


# --------------------------------------------------------------------------- setting aside


# An old source mark right after the end of a code block, where it would keep the block open.
# So would the end of a sentence after it, which says nothing by itself.
_AFTER_CODE = r"[ \t]*(?:【\d+†[^】]{0,80}】[ \t]*)+[.,;:]?[ \t\r]*"


def without_marks_after_code(text: str) -> str:
    """The text without the old source marks that stand right after a code block.

    A line in the block that only looks like its end is code, and stays as it is.
    """
    if "【" not in text:
        return text
    marks: list[tuple[int, int]] = []
    for _ in _literals(text, marks=marks):
        pass
    kept: list[str] = []
    position = 0
    for start, end in marks:
        kept.append(text[position:start])
        position = end
    return "".join(kept) + text[position:]


def hold_literals(text: str, pieces: Pieces) -> str:
    """Set aside the code and the escaped text of a reply. Inline code stays in place."""
    out: list[str] = []
    position = 0
    for start, end, held in _literals(text):
        if held is None:
            continue
        out.append(text[position:start])
        position = end
        if held.is_inline or held.is_markdown:
            out.append(pieces.hold(held))
        elif held.piece:  # a component; without any, only its tag goes
            out.append(f"\n\n{pieces.hold(held)}\n\n")
    out.append(text[position:])
    return "".join(out)


class LiteralRanges:
    """Where the code and the escaped text of a reply are, inline code included."""

    def __init__(self, text: str) -> None:
        self._ranges = [(start, end) for start, end, _ in _literals(text)]

    def __contains__(self, position: int) -> bool:
        """Whether the character at ``position`` is in one of them."""
        index = bisect_right(self._ranges, position, key=lambda r: r[0]) - 1
        return index >= 0 and position < self._ranges[index][1]


def unescaped_in_code(text: str) -> str:
    """The text with the ``<escape>`` tags inside its code removed: code needs none."""
    if "<escape>" not in text:
        return text
    out: list[str] = []
    position = 0
    for start, end, held in _literals(text):
        if held is None or held.is_markdown:
            out += [text[position:start], _ESCAPE_RE.sub(r"\1", text[start:end])]
            position = end
    out.append(text[position:])
    return "".join(out)


class InlineCode:
    """Finds where inline code ends in one text, when asked from its start to its end."""

    def __init__(self, text: str) -> None:
        self._text = text
        # The end of the current paragraph. Finding it again for each piece of code would
        # read a long paragraph over and over.
        self._limit = -1

    def end(self, ticks: str, start: int) -> int | None:
        """Just past the code whose opening ``ticks`` end at ``start``, or None."""
        if start > self._limit:
            paragraph = self._text.find("\n\n", start)
            self._limit = len(self._text) if paragraph < 0 else paragraph
        closing = re.compile(rf"(?<!`){ticks}(?!`)").search(self._text, start, self._limit)
        return closing.end() if closing else None


def _literals(
    text: str, *, in_draft: bool = False, marks: list[tuple[int, int]] | None = None
) -> Iterator[tuple[int, int, Held | None]]:
    """Each literal part, in order: its start, its end, and what to set aside.

    Whichever starts first owns all up to its end. Inline code has nothing to set aside,
    and neither has a drawing, which is skipped: what is in one is part of it.

    With ``marks``, old source marks may follow the end of a code block, and where they are
    is added to it.
    """
    if not ("`" in text or "~~~" in text or "<" in text or _MAYBE_DEEP_RE.search(text)):
        return
    deep = [] if in_draft else _indented_code(text)[::-1]
    inline = InlineCode(text)
    drawings = DrawingEnds(text)
    math: _Math | None = None
    unclosed: set[str] = set()
    endless = position = 0
    match = _LITERAL_RE.search(text)
    while match or deep:
        if deep and (match is None or deep[-1][0] < match.start()):
            line, end = deep.pop()
            if line >= position:
                start = line + len(text[line:end]) - len(text[line:end].lstrip(" \t"))
                code = text[start:end]
                yield start, end, Held(code, code, start - line, is_markdown=True)
                position = end
        elif match is not None and match.start() >= position:
            position = match.end()
            if _is_fence(match):
                held = _fence(text, match, marks)
                start, position = match.start("fence"), match.start("fence") + len(held.source)
                yield start, position, held
            elif match["svg"]:
                position = drawings.after(match.start()) or position
            elif tag := match["tag"]:
                if tag in unclosed or endless >= _MAX_UNCLOSED:
                    match = _LITERAL_RE.search(text, position)
                    continue
                opened = tag_end(text, match.end())
                if opened is None:
                    endless += 1
                    match = _LITERAL_RE.search(text, position)
                    continue
                inner = text[match.end() : opened - 1].rstrip()
                closing = None
                if not inner.endswith("/"):
                    closing = re.compile(rf"</{tag}\s*>").search(text, opened)
                    if closing is None:
                        unclosed.add(tag)  # nothing says where it ends
                start, position = match.start(), closing.end() if closing else opened
                body = text[opened : closing.start()] if closing else ""
                if tag == "CodeBlock":
                    attributes = attributes_of(inner.removesuffix("/"))
                    body = body or attributes.get("code", "")
                    piece = _code_block(attributes, body) if body.strip() else ""
                    yield start, position, Held(piece, text[start:position])
                elif tag == "WritingBlock":
                    inside: list[tuple[int, int]] | None = None if marks is None else []
                    for first, last, held in _literals(body, in_draft=True, marks=inside):
                        yield opened + first, opened + last, held
                    _add_marks(marks, inside, opened)
                elif closing:
                    math = math or _Math(text)
                    after = text[position : position + 1]
                    yield start, opened, Held("")
                    inside = None if marks is None else []
                    for first, last, held in _escaped(
                        body, after, in_math=start in math, marks=inside
                    ):
                        yield opened + first, opened + last, held
                    _add_marks(marks, inside, opened)
                    yield closing.start(), position, Held("")
            else:
                # Up to the end of its paragraph; without an end, only the backticks.
                end = inline.end(match["ticks"] or match["fence"], opening := _ticks_end(match))
                position = end or opening
                if end:
                    yield match.start("ticks" if match["ticks"] else "fence"), end, None
        if match is not None and match.start() < position:
            match = _LITERAL_RE.search(text, position)


def _add_marks(
    marks: list[tuple[int, int]] | None, inside: list[tuple[int, int]] | None, offset: int
) -> None:
    """Add those that were found in a part of the text, which starts at ``offset``."""
    if marks is not None and inside:
        marks += [(offset + start, offset + end) for start, end in inside]


def _is_fence(match: re.Match[str]) -> bool:
    """Whether a match with a fence starts a code block. With backticks after it, it's inline."""
    return bool(match["fence"]) and not (match["fence"][0] == "`" and "`" in match["info"])


def _ticks_end(match: re.Match[str]) -> int:
    return match.end("ticks") if match["ticks"] else match.end("fence")


def _fence(text: str, match: re.Match[str], marks: list[tuple[int, int]] | None = None) -> Held:
    """The fenced code block that starts at ``match``, closed if the reply was cut off."""
    fence = match["fence"]
    # One indented by four more is part of the code.
    deepest = len(match["indent"]) + 3
    closing = re.compile(
        rf"^[ \t>]{{0,{deepest}}}{re.escape(fence)}{re.escape(fence[0])}*"
        rf"(?:[ \t]*|(?P<marks>{'(?!)' if marks is None else _AFTER_CODE}))$",
        re.MULTILINE,
    ).search(text, match.end())
    if marks is not None and closing and closing["marks"]:
        marks.append(closing.span("marks"))
    source = code = text[match.start("fence") : closing.end() if closing else len(text)]
    if closing is None:
        below = re.sub(r"[^>\s]", " ", match["indent"])
        code = f"{code.rstrip()}\n{below}{fence}"
    return Held(code, source, len(match["indent"]), is_markdown=True)


def _code_block(attributes: dict[str, str], body: str) -> str:
    language = attributes.get("language", "")
    language = language if re.fullmatch(r"[\w+#.-]*", language) else ""
    code = body.replace("\r\n", "\n").removeprefix("\n").rstrip()
    fence = fence_for(code)
    return f"{fence}{language}\n{code}\n{fence}"


def _indented_code(text: str) -> list[tuple[int, int]]:
    """Where code that is only indented starts and ends, in whole lines."""
    if not _MAYBE_DEEP_RE.search(text):
        return []
    found: list[tuple[int, int]] = []
    offset = depth = 0
    after_blank = True
    in_list = in_code = False
    for line in text.split("\n"):
        start, offset = offset, offset + len(line) + 1
        if not line.strip():
            after_blank = True
            continue
        in_code = bool(_DEEP_RE.match(line)) and (
            in_code or (after_blank and not depth and not in_list)
        )
        after_blank = False
        if in_code:
            if found and not text[found[-1][1] : start].strip():
                start = found.pop()[0]
            found.append((start, offset - 1))
            continue
        if _LIST_ITEM_RE.match(line):
            in_list = True
        elif not line[0].isspace():
            in_list = False
        for tag in _NESTING_RE.finditer(line):
            if tag["name"]:
                depth = max(0, depth + (-1 if tag["close"] else 1))
    return found


class _Math:
    """Where a reply has math, which has its own rules for special characters."""

    def __init__(self, text: str) -> None:
        self._ranges: list[tuple[int, int]] = []
        start, end = 0, ""
        for mark in _MATH_MARK_RE.finditer(text):
            if not end:
                start, end = mark.start(), _MATH_ENDS.get(mark[0], "")
            elif mark[0] == end:
                self._ranges.append((start, mark.end()))
                end = ""

    def __contains__(self, position: int) -> bool:
        index = bisect_right(self._ranges, position, key=lambda r: r[0]) - 1
        return index >= 0 and position < self._ranges[index][1]


def _escaped(
    body: str, after: str, *, in_math: bool, marks: list[tuple[int, int]] | None = None
) -> Iterator[tuple[int, int, Held | None]]:
    """The parts of what is between ``<escape>`` tags, and ``after`` is what comes next.

    The tags keep ChatGPT from reading a component there. It is still Markdown, and can be
    a whole code block, so only the start of a tag needs something done to it.
    """
    position = 0
    for start, end, held in [*_fences_and_code(body, marks), (len(body), len(body), None)]:
        words = body[position:start]
        if words.strip():
            follows = body[start : start + 1] or after
            shown = words if in_math else html_escaped(words + follows).removesuffix(follows)
            yield position, start, Held(shown, words, is_inline=True)
        if end > start:
            yield start, end, held
        position = end


def _fences_and_code(
    body: str, marks: list[tuple[int, int]] | None
) -> Iterator[tuple[int, int, Held | None]]:
    inline = InlineCode(body)
    position = 0
    while match := _LITERAL_RE.search(body, position):
        position = match.end()
        if _is_fence(match):
            held = _fence(body, match, marks)
            position = match.start("fence") + len(held.source)
            yield match.start("fence"), position, held
        elif ticks := match["ticks"] or match["fence"]:
            position = _ticks_end(match)
            if end := inline.end(ticks, position):
                yield position - len(ticks), end, None
                position = end


# --------------------------------------------------------------------------- putting back


def split_held(
    text: str, pieces: Pieces, *, as_source: bool = False
) -> list[str | DrawingBlock | Directive]:
    """The text with its code back in it, split where there is a drawing or a draft.

    With ``as_source``, all is as the reply wrote it.
    """
    out: list[str | DrawingBlock | Directive] = []
    prose: list[str] = []
    position = 0
    for match in _ANY_HELD_RE.finditer(text):
        prose.append(text[position : match.start()])
        position = match.end()
        this = pieces.held[int(match[1])]
        if not isinstance(this.piece, str):
            out += ["".join(prose), this.piece]
            prose = []
            continue
        piece = this.source if as_source else this.piece
        if not this.is_inline:
            # Its first line stands where the marker is, and the others go below it.
            line = text[text.rfind("\n", 0, match.start()) + 1 : match.start()]
            column = len(line) if LIST_MARKS_RE.fullmatch(line) else 0
            piece = _shifted(piece, column - this.indent)
        prose.append(piece)
    out.append("".join(prose) + text[position:])
    return out


def expanded(text: str, pieces: Pieces, *, as_source: bool = False) -> str:
    """The text with its code back in it, without drawings and drafts."""
    parts = split_held(text, pieces, as_source=as_source)
    return "".join(piece for piece in parts if isinstance(piece, str))


def is_markdown(text: str, pieces: Pieces) -> bool:
    """Whether all that was set aside in ``text`` can stay as the reply wrote it."""
    return all(pieces.held[int(match[1])].is_markdown for match in _ANY_HELD_RE.finditer(text))


def take_pictures(text: str, pieces: Pieces, key: str) -> tuple[str, tuple[PictureGroup, ...]]:
    """The text without the marks of web pictures, and the pictures with their places.

    ``key`` tells the pictures apart that have no address.
    """
    out: list[str] = []
    groups: list[PictureGroup] = []
    position = length = unnamed = 0
    for match in _PICTURE_RE.finditer(text):
        before = without_marks(text[position : match.start()])
        position = match.end()
        group = pieces.pictures[int(match[1])]
        pictures = group.pictures
        if not pictures[0].key:
            pictures = (replace(pictures[0], key=f"{key}-{unnamed}"),)
            unnamed += 1
        groups.append(PictureGroup(match[2], pictures, length + len(before), group.in_table))
        length = groups[-1].end
        out += [before, match[2]]
    out.append(without_marks(text[position:]))
    return "".join(out), tuple(groups)


def _shifted(code: str, by: int) -> str:
    """Move every line but the first to the right, or to the left as far as it goes."""
    if not by or "\n" not in code:
        return code
    first, *rest = code.split("\n")
    if by > 0:
        rest = [" " * by + line if line.strip() else line for line in rest]
    else:
        rest = [line[min(-by, len(line) - len(line.lstrip(" \t"))) :] for line in rest]
    return "\n".join([first, *rest])


# --------------------------------------------------------------------------- tags


def balanced(text: str, start: int) -> int | None:
    """Just past the brace that closes the one at ``start``, minding strings."""
    depth = 0
    position = start
    while position < len(text):
        char = text[position]
        if char in "\"'`":
            position = _string_end(text, position)
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if not depth:
                return position + 1
        position += 1
    return None


def _string_end(text: str, start: int) -> int:
    quote = text[start]
    position = start + 1
    while position < len(text) and text[position] != quote:
        position += 2 if text[position] == "\\" else 1
    return position + 1


def tag_end(text: str, position: int) -> int | None:
    """Just past the ``>`` of the tag whose attributes start at ``position``."""
    # A single quote opens a string only after the equals sign, which may have spaces after
    # it: anywhere else it is an apostrophe.
    previous = ""
    while position < len(text):
        char = text[position]
        if char == ">":
            return position + 1
        before, previous = previous, previous if char.isspace() else char
        if char == '"' or (char == "'" and before == "="):
            position = _string_end(text, position)
        elif char == "{":
            end = balanced(text, position)
            if end is None:
                return None
            position = end
        else:
            position += 1
    return None


def attributes_of(source: str) -> dict[str, str]:
    """A tag's attributes; ``x="a"``, ``x={"a"}`` and ``x={a}`` all give ``a``."""
    found: dict[str, str] = {}
    position = 0
    while match := _ATTRIBUTE_RE.search(source, position):
        position = match.end()
        if not match[2]:
            found[match[1]] = ""
            continue
        start = position
        if source.startswith(('"', "'"), start):
            position = _string_end(source, start)
            value = source[start + 1 : position - 1]
        elif source.startswith("{", start):
            position = balanced(source, start) or len(source)
            value = _string(source[start + 1 : position - 1].strip())
        else:
            position = next(
                (i for i in range(start, len(source)) if source[i].isspace()), None
            ) or (len(source))
            value = source[start:position].rstrip("/")
        found[match[1]] = value
    return found


def _string(value: str) -> str:
    """The text of a JavaScript string, or the expression itself."""
    if len(value) < 2 or value[0] != value[-1] or value[0] not in "\"'`":
        return value
    decoded = json_or_none(value) if value[0] == '"' else None
    return decoded if isinstance(decoded, str) else value[1:-1]


def json_or_none(value: str) -> Any:
    """What the JSON says, or None if it isn't JSON."""
    try:
        return orjson.loads(value)
    except orjson.JSONDecodeError:
        return None
