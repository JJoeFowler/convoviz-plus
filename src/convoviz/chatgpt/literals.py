r"""What a reply shows as it is written: code, and text that ChatGPT marked as escaped.

Everything that changes the text of a reply (citations, drafts, layout components, blank
lines) must leave these parts alone. So code blocks and escaped text are set aside, each
with a short mark in its place, and put back when the rest is done. Inline code is only
recognized and stays where it is. Each kind is set aside in this one module, so that no step
can miss one.

Three things come before this: the citations that the export gives as positions, since those
count from the start of the untouched reply; ChatGPT's inline markers and private-use
characters, which are removed in code too; and old source marks right behind a code block,
which would keep it open.

A mark is a number between private-use characters from ``\ue2f0`` on. A reply can have such
characters too, so each mark also has a key that is made up anew in every run: nothing in an
export, however it is written there, can pass for a mark.

Web pictures keep their places with marks as well, one on each side of the words that stand
for them.

The module also reads tags and their attributes, since a ``>`` inside a tag has to be
understood to know where ``<CodeBlock>`` starts. ``layout`` uses the same functions, so that
the two agree about where a tag ends.
"""

from __future__ import annotations

import re
import secrets
from bisect import bisect_right
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

import orjson

from convoviz.chatgpt.drawings import DrawingEnds
from convoviz.markdown import LIST_MARKS_RE, continues_paragraph, fence_for, html_escaped
from convoviz.model import DrawingBlock, PictureGroup

if TYPE_CHECKING:
    from collections.abc import Iterator

    from convoviz.chatgpt.textfix import Directive

# What owns the text up to its end, so that nothing in it is markup of the reply.
# In order of the parts: a fence, also after the marks of lists and quotes; backticks in a
# line; a drawing; and a component that owns what is in it.
_LITERAL_RE = re.compile(
    r"^(?P<indent>[ \t]*(?:(?:[-*+]|\d{1,9}[.)])[ \t]+|>[ \t]*)*)"
    r"(?P<fence>`{3,}|~{3,})(?P<info>[^\n]*)$"
    r"|(?P<ticks>`+)"
    r"|(?P<svg><svg(?=\s+[\w:-]+\s*=))"
    r"|<(?P<tag>CodeBlock|WritingBlock|escape)(?=[\s/>])",
    re.MULTILINE,
)
# ChatGPT's tags around text that it shows as it is, with that text as group 1.
_ESCAPE_RE = re.compile(r"<escape>(.*?)</escape>", re.DOTALL)
# The name of an attribute, and the equals sign if it has a value.
_ATTRIBUTE_RE = re.compile(r"([A-Za-z_][\w-]*)\s*(=?)\s*")

# Code that is only indented. Components indent what is in them too, so it counts only
# where none is open.
# Four spaces or a tab make a line code. The second pattern asks whether a text could have
# such code at all, which must follow a blank line, so that most replies are not read line
# by line.
_DEEP_RE = re.compile(r" {4}| {0,3}\t")
_MAYBE_DEEP_RE = re.compile(r"(?:\A|\n[ \t]*\n)(?: {4}| {0,3}\t)")
# Below an item of a list, the same indentation only means that a line belongs to the item.
_LIST_ITEM_RE = re.compile(r" {0,3}(?:[-*+]|\d{1,9}[.)])(?:[ \t]|$)")
# Components that can have others in them. The first part steps over tags that close
# themselves, since those open nothing.
_NESTING_RE = re.compile(
    r"<[\w-]+(?:\s[^<>]*)?/>"
    r"|<(?P<close>/?)(?P<name>box|card|col|grid|grid-item|row|table|table-\w+|list|list-item"
    r"|text|title|caption|badge|button|checkbox)(?=[\s/>])"
)

# What a mark of a piece starts with, and how it ends for a piece of its own or one in a
# line. The three below stand around the words for a group of web pictures.
_HOLD_OPEN, _HOLD_CLOSE, _HOLD_INLINE = "\ue2f0", "\ue2f1", "\ue2f2"
_PICTURE_OPEN, _PICTURE_TEXT, _PICTURE_CLOSE = "\ue2f3", "\ue2f4", "\ue2f5"
# Made up when the program starts. An export was written before that, so it can't have the
# key, even in a value that is only decoded later.
_KEY = f"{secrets.randbelow(10**16):016d}"
# Any character of a mark, whether it is ours or the reply's.
_MARKS_RE = re.compile(r"[\ue2f0-\ue2ff]")
# The mark of a code block, a draft or a drawing.
HELD_RE = re.compile(rf"{_HOLD_OPEN}{_KEY}(\d+){_HOLD_CLOSE}")
# The mark of text in the middle of a line.
HELD_INLINE_RE = re.compile(rf"{_HOLD_OPEN}{_KEY}(\d+){_HOLD_INLINE}")
# Either of the two above, with the character that tells which in group 2.
_ANY_HELD_RE = re.compile(rf"{_HOLD_OPEN}{_KEY}(\d+)([{_HOLD_CLOSE}{_HOLD_INLINE}])")
_PICTURE_RE = re.compile(
    rf"{_PICTURE_OPEN}{_KEY}(\d+){_PICTURE_TEXT}([^{_PICTURE_CLOSE}]*){_PICTURE_CLOSE}"
)
# A mark that has the key, whole. Everything else that looks like one is the reply's.
_OUR_MARK_RE = re.compile(
    rf"({_PICTURE_RE.pattern}|{_HOLD_OPEN}{_KEY}\d+[{_HOLD_CLOSE}{_HOLD_INLINE}])"
)

# Tags that never close make each look at the rest of the text; after this many, stop.
_MAX_UNCLOSED = 20

# What math starts and ends with in a reply. A single "$" isn't among them, since it is more
# often money.
_MATH_MARK_RE = re.compile(r"\\[()\[\]]|\$\$")
_MATH_ENDS = {r"\(": r"\)", r"\[": r"\]", "$$": "$$"}


@dataclass(frozen=True, slots=True)
class Held:
    """A piece of a reply that is already done, and what it was in the reply.

    Attributes:
        piece: What goes in the note: text, a drawing or a draft. Empty for a tag that just
            goes away.
        source: What the reply had there, for a part that is kept as its source.
        indent: How many characters stood before its first line, such as the marks of a
            list. Its other lines are moved by what this differs from the place it goes back
            to.
        is_markdown: Whether the source is good Markdown already, so that a reply with
            nothing else to translate can stay as it was written.
        is_inline: Whether it stands in the middle of a line, and not on lines of its own.
    """

    piece: str | DrawingBlock | Directive
    source: str = ""
    indent: int = 0
    is_markdown: bool = False
    is_inline: bool = False


@dataclass(slots=True)
class Pieces:
    """What is set aside while one reply is changed.

    A mark holds an index into ``held`` or ``pictures``, so nothing is ever removed from
    them.

    Attributes:
        held: Code, escaped text, drafts and drawings, in the order they were set aside.
        pictures: The groups of web pictures that the text names. A mark on each side of the
            words carries their place along, so that no one has to look for the same words
            again.
    """

    held: list[Held] = field(default_factory=list)
    pictures: list[PictureGroup] = field(default_factory=list)

    def hold(self, held: Held) -> str:
        """Set a piece aside.

        Args:
            held: The piece.

        Returns:
            The mark that has to be put in its place in the text.
        """
        self.held.append(held)
        close = _HOLD_INLINE if held.is_inline else _HOLD_CLOSE
        return f"{_HOLD_OPEN}{_KEY}{len(self.held) - 1}{close}"

    def named(self, group: PictureGroup) -> str:
        """Register a group of web pictures, and mark the words that stand for it.

        The words stay in the text, since they are what the note shows if the pictures can't
        be had.

        Args:
            group: The pictures and what the text says about them.

        Returns:
            The words between their marks, to be put in the text.
        """
        self.pictures.append(group)
        number = len(self.pictures) - 1
        text = without_strays(group.text)  # a title could end the mark too early
        return f"{_PICTURE_OPEN}{_KEY}{number}{_PICTURE_TEXT}{text}{_PICTURE_CLOSE}"

    def in_table(self, text: str) -> None:
        """Remember that the web pictures named in ``text`` are in a cell of a table.

        Several pictures normally go below each other. In a table that would end the table,
        so the renderer has to know.

        Args:
            text: What is in the cell, with its marks.
        """
        for match in _PICTURE_RE.finditer(text):
            number = int(match[1])
            self.pictures[number] = replace(self.pictures[number], in_table=True)


def without_marks(text: str) -> str:
    """Remove every mark of a web picture, and any other character of a mark.

    This is for text that can't show pictures, such as a draft, and for the end of the work.

    Args:
        text: Text whose pieces were put back already. A piece that is still set aside would
            leave its key and number behind.

    Returns:
        The text with the words that stood for the pictures, but no marks.
    """
    return _MARKS_RE.sub("", _PICTURE_RE.sub(r"\2", text))


def without_strays(text: str) -> str:
    """Remove the characters of marks, except in whole marks of this run.

    A stray one could end a mark too early. The marks are safe because of the key, not
    because of this: a value in a tag may be decoded later.

    Args:
        text: Any text of the reply.

    Returns:
        The text with only whole marks of this run in it.
    """
    if not _MARKS_RE.search(text):
        return text
    out: list[str] = []
    position = 0
    for match in _OUR_MARK_RE.finditer(text):
        out += [_MARKS_RE.sub("", text[position : match.start()]), match[0]]
        position = match.end()
    return "".join(out) + _MARKS_RE.sub("", text[position:])


def shown_length(text: str) -> int:
    """Measure how long a text will look, for a decision such as whether it fits in a cell.

    Args:
        text: Text with marks in it.

    Returns:
        Its length without the marks. Pieces that are set aside count as nothing.
    """
    return len(without_marks(_ANY_HELD_RE.sub("", text)))


# --------------------------------------------------------------------------- setting aside


# An old source mark right after the end of a code block, where it would keep the block open.
# So would the end of a sentence after it, which says nothing by itself.
_AFTER_CODE = r"[ \t]*(?:【\d+†[^】]{0,80}】[ \t]*)+[.,;:]?[ \t\r]*"


def without_marks_after_code(text: str) -> str:
    """Remove the old source marks that stand right after a code block.

    Older replies wrote their sources as ``【12†source】``. Right behind the closing fence,
    such a mark keeps the line from ending the block, and the rest of the reply would look
    like code. So these go before the code is set aside, while all others are removed later
    and from ordinary text only.

    A full stop, comma, colon or semicolon right behind the marks goes with them.

    The function that finds the code says where they are. A line in the block that only
    looks like its end, as in a block with a longer fence, is code and stays as it is.

    Args:
        text: The reply after its positions were used.

    Returns:
        The text without those marks and that sign.
    """
    if "【" not in text:
        return text
    marks: list[tuple[int, int]] = []
    # Only ``marks`` is wanted here, which fills up while the parts are found.
    for _ in _literals(text, marks=marks):
        pass
    kept: list[str] = []
    position = 0
    for start, end in marks:
        kept.append(text[position:start])
        position = end
    return "".join(kept) + text[position:]


def hold_literals(text: str, pieces: Pieces) -> str:
    """Set aside the code and the escaped text of a reply.

    Inline code stays in place, since it is part of its sentence. The later steps find it
    there themselves, most of them with ``map_prose``. A ``<CodeBlock>`` gets a blank line
    on both sides, because it becomes a fenced block, which needs lines of its own.

    Args:
        text: The reply after its positions were used.
        pieces: Receives what is set aside.

    Returns:
        The text with marks in place of the code.
    """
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
    """Where the code and the escaped text of a reply are, inline code included.

    It answers the question for one position after another, for text that has to stay
    untouched for now, such as one whose citations are still to be placed.
    """

    def __init__(self, text: str) -> None:
        """Find all of them once, so that the many questions after that are quick.

        Args:
            text: The reply that the positions belong to.
        """
        self._ranges = [(start, end) for start, end, _ in _literals(text)]

    def __contains__(self, position: int) -> bool:
        """Tell whether the character at a position is in one of them.

        Args:
            position: An index into the text.

        Returns:
            True from the first character of such a part up to its last. Escaped text may be
            several parts, one after the other.
        """
        # The last part that starts at the position or before it is the only one that can
        # hold it.
        index = bisect_right(self._ranges, position, key=lambda r: r[0]) - 1
        return index >= 0 and position < self._ranges[index][1]


def unescaped_in_code(text: str) -> str:
    """Remove the ``<escape>`` tags inside the inline code and the Markdown code blocks of a text.

    ChatGPT puts them around a character such as ``<``, also in code, where Markdown needs
    no help and would show the tags. Outside code they stay for now: without them, the text
    they protect could be read as markup.

    Args:
        text: The Markdown version of a reply.

    Returns:
        The text with that code free of the tags. A ``<CodeBlock>`` keeps them.
    """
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
    """Finds where inline code ends in one text, when asked from its start to its end.

    Inline code ends with its paragraph at the latest, so a lone backtick can't take the
    rest of the reply with it. Only two line breaks in a row end a paragraph here: a line
    with nothing but spaces doesn't. Each question has to come from further on than the one
    before, because the end of the paragraph is remembered.
    """

    def __init__(self, text: str) -> None:
        """Remember the text; nothing is read yet.

        Args:
            text: The reply that all later positions belong to.
        """
        self._text = text
        # The end of the current paragraph. Finding it again for each piece of code would
        # read a long paragraph over and over.
        self._limit = -1

    def end(self, ticks: str, start: int) -> int | None:
        """Find the end of one piece of inline code.

        Args:
            ticks: Its opening backticks. Only as many in a row close it again.
            start: Just past them.

        Returns:
            Just past the closing backticks, or None if the paragraph has none.
        """
        if start > self._limit:
            paragraph = self._text.find("\n\n", start)
            self._limit = len(self._text) if paragraph < 0 else paragraph
        closing = re.compile(rf"(?<!`){ticks}(?!`)").search(self._text, start, self._limit)
        return closing.end() if closing else None


def _literals(
    text: str, *, in_draft: bool = False, marks: list[tuple[int, int]] | None = None
) -> Iterator[tuple[int, int, Held | None]]:
    """Find each literal part of a text, in order.

    The text is read once from left to right, and whichever part starts first owns all up to
    its end. Looking for one kind of code after another would let each start in the middle
    of another one's code.

    A fenced block without an end goes to the end of the text, as Markdown reads it. A
    drawing is stepped over, because what is in one is part of it. In a draft, the parts of
    its text are found by calling this again.

    A ``<CodeBlock>`` can have its code between its tags or in an attribute ``code``, and
    may close itself then. Of a component that is never closed, nothing but the tag is
    taken, since nothing says where it ends: the first such ``<CodeBlock>`` tag is replaced
    by its ``code``, which is normally missing. Later ones, ``<WritingBlock>`` and
    ``<escape>`` stay in the text. After ``_MAX_UNCLOSED`` tags without a ``>``, no
    component is looked for any more.

    Args:
        text: The reply, or the text of a draft in it.
        in_draft: Whether it is a draft, where indented text is part of a letter or the like
            and not code.
        marks: If given, old source marks may follow the end of a code block, and where they
            are is added to it. Without it, such a line doesn't end the block.

    Yields:
        Start, end and what to set aside. That is None for inline code, which has nothing to
        set aside, and a piece without text for a tag that just goes away.
    """
    # Most replies have none of these, and are done here.
    if not ("`" in text or "~~~" in text or "<" in text or _MAYBE_DEEP_RE.search(text)):
        return
    # Reversed, so that the next one can be taken off the end.
    deep = [] if in_draft else _indented_code(text)[::-1]
    inline = InlineCode(text)
    drawings = DrawingEnds(text)
    math: _Math | None = None
    unclosed: set[str] = set()
    endless = position = 0
    match = _LITERAL_RE.search(text)
    while match or deep:
        if deep and (match is None or deep[-1][0] < match.start()):
            # Code that is only indented, if it starts before anything else.
            line, end = deep.pop()
            if line >= position:
                # The first line keeps its indentation in the text, and only what follows is
                # set aside.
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
                # A drawing that never ends gives up only its ``<svg``.
                position = drawings.after(match.start()) or position
            elif tag := match["tag"]:
                # A tag of which there is no closing one further on, or too many that don't
                # even end themselves.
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
                    # A ``<CodeBlock code={...}/>`` has its code in an attribute.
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
                    # Math is looked for only once somebody uses ``<escape>``.
                    math = math or _Math(text)
                    after = text[position : position + 1]
                    # Nothing stands in for the two tags, so they are gone from the text.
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
        # ``match`` lies behind the position if this part was not the one it found, or
        # contained it. It is used up only then.
        if match is not None and match.start() < position:
            match = _LITERAL_RE.search(text, position)


def _add_marks(
    marks: list[tuple[int, int]] | None, inside: list[tuple[int, int]] | None, offset: int
) -> None:
    """Add the marks that were found in a part of a text to those of the whole.

    The positions of ``inside`` count from ``offset``. Nothing is done if ``marks`` is None,
    as nobody asked for them then.
    """
    if marks is not None and inside:
        marks += [(offset + start, offset + end) for start, end in inside]


def _is_fence(match: re.Match[str]) -> bool:
    """Tell whether a match with a fence starts a code block.

    Args:
        match: A match of ``_LITERAL_RE``.

    Returns:
        False if there is no fence, or if it is of backticks and more of them follow on the
        line: that is inline code with three or more backticks.
    """
    return bool(match["fence"]) and not (match["fence"][0] == "`" and "`" in match["info"])


def _ticks_end(match: re.Match[str]) -> int:
    """Find the end of the backticks that open inline code.

    ``_LITERAL_RE`` may have matched them as a fence.
    """
    return match.end("ticks") if match["ticks"] else match.end("fence")


def _fence(text: str, match: re.Match[str], marks: list[tuple[int, int]] | None = None) -> Held:
    """Read the fenced code block that starts at a match.

    Its end is a line with the same sign at least as often, as Markdown has it, and not
    indented by four or more characters more than its start. The code is not looked at.

    In a quote, the block also ends where the quote does, which is at the first line with
    fewer ">" than its start. Otherwise a block that is never closed would take the text
    after the quote for code, and the next fence for its end. From there on, code and text
    would be mixed up. Only if that line is itself the end of the block, without its ">", is
    it still taken for that, because replies are written that way too.

    A list isn't treated like this, although Markdown would end the block with the item:
    replies often have code in an item that isn't indented, and it has to stay code.

    Args:
        text: The reply.
        match: A match of ``_LITERAL_RE`` for which ``_is_fence`` is true.
        marks: If given, the end may have old source marks behind it, and where they are is
            added here.

    Returns:
        The block. If the reply was cut off in it, the piece has an end that the source
        lacks, so that what follows in the note isn't taken for code. A block that ended
        with its quote needs none.
    """
    fence = match["fence"]
    # The first line that is no longer in the quote, if the block started in one.
    depth = match["indent"].count(">")
    outside = (
        re.compile(rf"^(?!(?:[ \t]*+>){{{depth}}})", re.MULTILINE).search(text, match.end() + 1)
        if depth
        else None
    )
    # The end is looked for up to that line and no further. Otherwise many open blocks in
    # quotes would each read the rest of the reply.
    line_end = text.find("\n", outside.start()) if outside else -1
    limit = line_end if line_end >= 0 else len(text)

    # One indented by four more is part of the code.
    deepest = len(match["indent"]) + 3
    closing = re.compile(
        rf"^[ \t>]{{0,{deepest}}}{re.escape(fence)}{re.escape(fence[0])}*"
        # ``(?!)`` never matches, so without ``marks`` only spaces may follow.
        rf"(?:[ \t]*|(?P<marks>{'(?!)' if marks is None else _AFTER_CODE}))$",
        re.MULTILINE,
    ).search(text, match.end(), limit)
    if outside and closing is None:
        # The line break before that line belongs to the text.
        code = text[match.start("fence") : outside.start() - 1]
        return Held(code, code, len(match["indent"]), is_markdown=True)

    if marks is not None and closing and closing["marks"]:
        marks.append(closing.span("marks"))
    source = code = text[match.start("fence") : closing.end() if closing else len(text)]
    if closing is None:
        # In a list or a quote, the end needs the same marks or spaces before it. A quote
        # keeps its ">", and the number or dash of a list becomes spaces.
        below = re.sub(r"[^>\s]", " ", match["indent"])
        code = f"{code.rstrip()}\n{below}{fence}"
    return Held(code, source, len(match["indent"]), is_markdown=True)


def _code_block(attributes: dict[str, str], body: str) -> str:
    """Write a ``<CodeBlock>`` component as a fenced code block.

    Args:
        attributes: Its attributes, of which only the language is used.
        body: The code.

    Returns:
        The block, with a fence longer than any in the code. A language that isn't a plain
        word is left out, since it could break the line of the fence.
    """
    language = attributes.get("language", "")
    language = language if re.fullmatch(r"[\w+#.-]*", language) else ""
    code = body.replace("\r\n", "\n").removeprefix("\n").rstrip()
    fence = fence_for(code)
    return f"{fence}{language}\n{code}\n{fence}"


def _indented_code(text: str) -> list[tuple[int, int]]:
    """Find the code that is only indented, by the rules of Markdown.

    Such a line starts with four spaces or a tab and comes after a blank line. In a list the
    same spaces only mean that it belongs to an item. A list ends at text at the left edge,
    unless that goes on with the item's own paragraph. In a component the spaces are the
    component's own layout, so code counts only where none is open.

    It is a heuristic: which component is open is told by counting tags, line by line.

    Args:
        text: The reply.

    Returns:
        Where each such block starts and ends, in whole lines. Two that have only blank
        lines between them are one.
    """
    if not _MAYBE_DEEP_RE.search(text):
        return []
    found: list[tuple[int, int]] = []
    offset = depth = 0
    after_blank = True
    in_list = in_code = False
    above = line = ""
    for following in text.split("\n"):
        above, line = line, following
        start, offset = offset, offset + len(line) + 1
        if not line.strip():
            after_blank = True
            continue
        # The first line needs a blank one before it. After that, each indented line goes
        # on.
        in_code = bool(_DEEP_RE.match(line)) and (
            in_code or (after_blank and not depth and not in_list)
        )
        after_blank = False
        if in_code:
            # Nothing but blank lines since the last one, so it is the same code.
            if found and not text[found[-1][1] : start].strip():
                start = found.pop()[0]
            found.append((start, offset - 1))
            continue
        if _LIST_ITEM_RE.match(line):
            in_list = True
        # Only text at the left edge ends a list. A blank line doesn't, and neither does a
        # line that goes on with the words of an item.
        elif not line[0].isspace() and not continues_paragraph(line, above):
            in_list = False
        for tag in _NESTING_RE.finditer(line):
            if tag["name"]:
                depth = max(0, depth + (-1 if tag["close"] else 1))
    return found


class _Math:
    """Where a reply has math, which has its own rules for special characters.

    In math, a "<" is a sign and must stay one. Writing it for Markdown, as elsewhere in
    escaped text, would spoil the formula.
    """

    def __init__(self, text: str) -> None:
        """Pair up the signs that start and end math, from the front to the back.

        Args:
            text: The whole reply.
        """
        self._ranges: list[tuple[int, int]] = []
        start, end = 0, ""
        for mark in _MATH_MARK_RE.finditer(text):
            if not end:
                # A closing sign without an opening one starts nothing.
                start, end = mark.start(), _MATH_ENDS.get(mark[0], "")
            elif mark[0] == end:
                self._ranges.append((start, mark.end()))
                end = ""

    def __contains__(self, position: int) -> bool:
        """Tell whether the character at a position is in math.

        Args:
            position: An index into the text.

        Returns:
            True between the signs, which are included.
        """
        index = bisect_right(self._ranges, position, key=lambda r: r[0]) - 1
        return index >= 0 and position < self._ranges[index][1]


def _escaped(
    body: str, after: str, *, in_math: bool, marks: list[tuple[int, int]] | None = None
) -> Iterator[tuple[int, int, Held | None]]:
    """Find the parts of what is between ``<escape>`` tags.

    It is still Markdown and can hold code, so only a "<" that could start a tag is changed,
    to ``&lt;``, and not in math.

    Args:
        body: What is between the tags.
        after: The character that comes next in the reply, or nothing at its end. Whether a
            "<" could start a tag depends on what follows it.
        in_math: Whether it is part of a formula, where nothing may be changed.
        marks: As in ``_literals``.

    Yields:
        Start, end and what to set aside, as ``_literals`` does, with positions in ``body``.
    """
    position = 0
    # An empty part at the end, so that the words after the last code are not forgotten.
    for start, end, held in [*_fences_and_code(body, marks), (len(body), len(body), None)]:
        words = body[position:start]
        if words.strip():
            follows = body[start : start + 1] or after
            # The next character is only there to decide about a "<" at the very end, and
            # goes again.
            shown = words if in_math else html_escaped(words + follows).removesuffix(follows)
            yield position, start, Held(shown, words, is_inline=True)
        if end > start:
            yield start, end, held
        position = end


def _fences_and_code(
    body: str, marks: list[tuple[int, int]] | None
) -> Iterator[tuple[int, int, Held | None]]:
    """Find the code in escaped text, where components are not read.

    Args:
        body: What is between the ``<escape>`` tags.
        marks: As in ``_literals``.

    Yields:
        Start, end and what to set aside, which is None for inline code.
    """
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
    """Put the code back into a text, and split it where there is a drawing or a draft.

    Those two become blocks of their own in the note, so they can't be part of a text.

    Args:
        text: The text with marks.
        pieces: What the marks stand for.
        as_source: Whether everything is put back as the reply wrote it, and not as the note
            shows it. Drawings and drafts split the text either way.

    Returns:
        Text, drawings and drafts in their order, starting and ending with text, which may
        be empty.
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
            # Its first line stands where the mark is, and the others go below it. After the
            # mark of a list, that is further to the right; anywhere else, at the left edge.
            line = text[text.rfind("\n", 0, match.start()) + 1 : match.start()]
            column = len(line) if LIST_MARKS_RE.fullmatch(line) else 0
            piece = _shifted(piece, column - this.indent)
        prose.append(piece)
    out.append("".join(prose) + text[position:])
    return out


def expanded(text: str, pieces: Pieces, *, as_source: bool = False) -> str:
    """Put the code back into a text, without drawings and drafts.

    Args:
        text: The text with marks.
        pieces: What the marks stand for.
        as_source: As in ``split_held``.

    Returns:
        The text in one piece. A drawing or draft in it is left out, since text can't hold
        one.
    """
    parts = split_held(text, pieces, as_source=as_source)
    return "".join(piece for piece in parts if isinstance(piece, str))


def is_markdown(text: str, pieces: Pieces) -> bool:
    """Tell whether all that was set aside in a text can stay as the reply wrote it.

    Args:
        text: The text with marks.
        pieces: What the marks stand for.

    Returns:
        True also if nothing was set aside.
    """
    return all(pieces.held[int(match[1])].is_markdown for match in _ANY_HELD_RE.finditer(text))


def take_pictures(text: str, pieces: Pieces, key: str) -> tuple[str, tuple[PictureGroup, ...]]:
    """Turn the marks of web pictures into numbers that say where the pictures are.

    This is the last step for a text. Until here the marks moved along with every change
    around them. From here on nothing moves any more, so a number is enough.

    Args:
        text: A finished part of the reply, with its code back in place.
        pieces: Has the pictures that the marks stand for.
        key: Tells the pictures apart that have no address, and has to be the same in every
            run, because the names of saved files are made from it.

    Returns:
        The text without any marks, and the groups in it, each with where its words start.
    """
    out: list[str] = []
    groups: list[PictureGroup] = []
    position = length = unnamed = 0
    for match in _PICTURE_RE.finditer(text):
        before = without_marks(text[position : match.start()])
        position = match.end()
        group = pieces.pictures[int(match[1])]
        pictures = group.pictures
        # A picture that only a component names. The layout couldn't give it a key, as it
        # doesn't know which message this is.
        if not pictures[0].key:
            pictures = (replace(pictures[0], key=f"{key}-{unnamed}"),)
            unnamed += 1
        groups.append(PictureGroup(match[2], pictures, length + len(before), group.in_table))
        length = groups[-1].end
        out += [before, match[2]]
    out.append(without_marks(text[position:]))
    return "".join(out), tuple(groups)


def _shifted(code: str, by: int) -> str:
    """Move every line but the first to the right, or to the left as far as it goes.

    The first line is put right behind what is on its line already.

    Args:
        code: A code block.
        by: How many spaces to the right, or to the left if negative.

    Returns:
        The moved block. Empty lines get no spaces, and a line with too few of them loses
        only those.
    """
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
    """Find the brace that closes the one at ``start``.

    Braces in a string are text. This knows less than the function for drawings, as
    attributes are simpler: it doesn't read comments or expressions in template strings.

    Args:
        text: The reply or a part of it.
        start: Where the opening brace is.

    Returns:
        Just past the closing one, or None if there is none.
    """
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
    """Find the end of a quoted string, minding escaped characters.

    Args:
        text: The reply or a part of it.
        start: Where its opening quote is.

    Returns:
        Just past the closing quote. Without one, a position beyond the end of the text,
        which stops whoever reads on from there.
    """
    quote = text[start]
    position = start + 1
    while position < len(text) and text[position] != quote:
        position += 2 if text[position] == "\\" else 1
    return position + 1


def tag_end(text: str, position: int) -> int | None:
    """Find the end of a tag, which is not always at the next ``>``.

    An attribute can hold one, in quotes or in braces, as in ``value="A > B"``.

    Args:
        text: The reply.
        position: Just past the name of the tag.

    Returns:
        Just past the closing ``>``, or None if the tag or a brace in it never ends.
    """
    # A single quote opens a string only after the equals sign, which may have spaces after
    # it. Anywhere else it is an apostrophe, and the "string" would go on to the next one.
    # So the last character that is no space is remembered.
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
    """Read a tag's attributes.

    ChatGPT writes a text in several ways: ``x="a"``, ``x={"a"}`` and ``x={a}`` all give
    ``a``.

    Args:
        source: What stands between the name of the tag and its end.

    Returns:
        The values by their names. An attribute without a value is there with an empty one,
        and the last of two with the same name counts. If a brace is never closed, as in a
        reply that was cut off, the value is the whole rest of ``source``.
    """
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
            # Without a closing brace there is nothing to take off at the end, and every
            # character belongs to the value.
            closed = balanced(source, start)
            position = closed or len(source)
            value = _string(source[start + 1 : position - 1 if closed else position].strip())
        else:
            # A value without quotes ends at the next space.
            position = next(
                (i for i in range(start, len(source)) if source[i].isspace()), None
            ) or (len(source))
            value = source[start:position].rstrip("/")
        found[match[1]] = value
    return found


def _string(value: str) -> str:
    r"""Read the text of a JavaScript string.

    Args:
        value: What stood in the braces of an attribute.

    Returns:
        What is in the quotes. Between double quotes, ``\n`` and other escapes are decoded,
        since JSON has the same ones. Anything that isn't a string is returned as it is.
    """
    if len(value) < 2 or value[0] != value[-1] or value[0] not in "\"'`":
        return value
    decoded = json_or_none(value) if value[0] == '"' else None
    return decoded if isinstance(decoded, str) else value[1:-1]


def json_or_none(value: str) -> Any:
    """Read a value as JSON, if it is that.

    Args:
        value: Any text.

    Returns:
        What the JSON says, or None if it isn't JSON. A JSON ``null`` can't be told apart
        from that, and no caller needs to.
    """
    try:
        return orjson.loads(value)
    except orjson.JSONDecodeError:
        return None
