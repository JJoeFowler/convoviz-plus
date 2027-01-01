"""Turn the layout markup of ChatGPT's replies into Markdown.

Since the autumn of 2026 many replies are written with components: ``<box>`` and ``<grid>``
around ``<text>``, ``<table-row>``s, ``<Entity value="…"/>``, and so on. The export has
their source, often without the Markdown version that ChatGPT falls back to. Left as it is,
a note shows the tags, and Markdown inside them isn't rendered.

A reply is read into a small tree and written out again. What a component says is kept, and
what only places or colors it is dropped. Markup in code is not read. A part that computes
what it shows (``{#each …}``, ``{@body const …}``) can't be written out without running it,
so its source is kept in a folded block.
"""

from __future__ import annotations

import itertools
import re
import textwrap
from dataclasses import dataclass, field, replace
from typing import Any

from convoviz.chatgpt.citations import chart_table, clean_url
from convoviz.chatgpt.drawings import DrawingEnds, split_drawings
from convoviz.chatgpt.literals import (
    HELD_INLINE_RE,
    HELD_RE,
    Held,
    InlineCode,
    Pieces,
    attributes_of,
    balanced,
    expanded,
    hold_literals,
    is_markdown,
    json_or_none,
    shown_length,
    split_held,
    tag_end,
    without_marks,
)
from convoviz.chatgpt.textfix import Directive, draft_label
from convoviz.markdown import (
    LIST_MARKS_RE,
    continues_paragraph,
    escape_words,
    fence_for,
    is_in_table,
    link_url,
    pipes_escaped,
)
from convoviz.model import CITE_CLOSE, CITE_OPEN, DrawingBlock, PictureGroup, WebPicture
from convoviz.values import as_dict, as_str

# Components that hold others and say nothing themselves.
_CONTAINERS = frozenset({"box", "card", "col", "grid", "grid-item", "row"})
# Components whose words are shown in a style, and the Markdown for it if they stand on a
# line of their own. Inside a sentence, only bold is kept.
_STYLED = {"text": "", "title": "**", "caption": "*", "badge": "**", "button": "", "checkbox": ""}
_TABLE = frozenset({"table", "table-row", "table-cell", "table-header", "table-body"})
_LISTS = frozenset({"list", "list-item"})
# Decoration, and references to things the export doesn't have.
_SILENT = frozenset({"icon", "favicon", "spacer", "Cite", "FileCite", "MemoryCite"})
# Widgets that show live or interactive content, and what a note says in their place.
_WIDGETS = {
    "MapWidgetV2": "map",
    "MapWidgetV3": "map",
    "UsElectionResults": "table of election results",
    "slider": "slider",
}
# Components with a rule of their own in ``_leaf``, ``_node`` or ``_with_words``.
_OTHERS = frozenset(
    {"AsyncImage", "AsyncImageGroup", "Chart", "Entity", "Link", "Reddit", "divider", "escape"}
    | {"math"}
)
_KNOWN = _CONTAINERS | _STYLED.keys() | _TABLE | _LISTS | _SILENT | _WIDGETS.keys() | _OTHERS
# A paragraph of their own wherever they are written, except for pictures in a list, a quote
# or a table.
_BLOCKS = (
    _CONTAINERS
    | _TABLE
    | _LISTS
    | _WIDGETS.keys()
    | {"AsyncImage", "AsyncImageGroup", "Chart", "Reddit", "divider"}
)
# Names that also turn up in ordinary HTML or in code. They are not read in a reply with an
# HTML table or page, and an unclosed one stays text.
_ALSO_HTML = frozenset({"button", "caption", "list", "table", "title"})

# Addresses that aren't web pages but work as links.
_LINK_SCHEMES = ("mailto:", "tel:")

# A reply uses the markup if one of these is in it, outside code: a name that can only be a
# component's, one with a kind of attribute that HTML doesn't have, or a closing tag. The
# tags ``Vec<box>``, ``List<Entity>`` and ``<caption>`` alone aren't enough. No part reads
# past the next ``<``.
# Names in capitals can't be HTML, so a tag with one needs less proof than ``<box>`` does.
_UPPERCASE = "|".join(sorted(name for name in _KNOWN if name[0].isupper()))
_MARKUP_RE = re.compile(
    rf"<(?:{_UPPERCASE})[\s/][^<]*?>|</(?:{_UPPERCASE})\s*>"
    r"|<(?:table-row|table-cell|grid-item|list-item|divider|spacer|icon|favicon)(?=[\s/>])[^<]*?>"
    r"|<math\s[^<>]*?\bvalue=|<(?:box|card|col|grid|row|text|title|caption)\s[^<>]*?=\{"
    r"|</(?:box|card|col|grid|row|text|badge|escape|caption|title|list|checkbox)\s*>"
)
# Signs of a real HTML table or page in the reply.
_HTML_RE = re.compile(r"<(?:!doctype|html|head|body|tr|td|th)\b", re.IGNORECASE)
# A tag of any kind up to the end of its name.
_NAME_RE = re.compile(r"</?([A-Za-z][\w-]*)(?=[\s/>])")
# Where reading has to stop: a tag, inline code, or a part that computes what it shows.
_NEXT_RE = re.compile(r"<(?=/?[A-Za-z])|`+|\{(?=[#@][a-z])")
# The words that ChatGPT's templates really use. ``{@link Foo}`` in a sentence is none of
# them.
_BLOCK_OPEN_RE = re.compile(r"\{#(each|if|key|await)\s")
_DECLARATION_RE = re.compile(r"\{@(?:body|const|render|html)\s")
_COMPUTED_RE = re.compile(r"\{(?:#(?:each|if|key|await)|@(?:body|const|render|html))\s")
# An expression as an attribute or as content, or a function. After a declaration it may use
# what was declared, which can't be known here.
_EXPRESSION_RE = re.compile(r"[=>\s]\{\s*[A-Za-z_(!][^{}]*\}|=>")
_INLINE_CODE_RE = re.compile(r"(?<!`)(`+)(?!`)[^\n]*?(?<!`)\1(?!`)")
# A name that ChatGPT looks up while it shows the reply, instead of the words themselves.
_LOOKUP_RE = re.compile(r"turn\d+\w+\.\w+")
_PICTURES = ("AsyncImage", "AsyncImageGroup")
# How much of a line is needed to tell the list, the quote or the table it is in.
_BEGINNING = 40
_LONGEST_ITEM = 20_000  # letters between a list mark and what is still in its item
_SEVERAL_PICTURES = "Pictures from the web were"
_CITE_RE = re.compile(re.escape(CITE_OPEN) + r"[\d,]*" + re.escape(CITE_CLOSE))
# A draft, and what could have the word ``<WritingBlock`` in it without starting one. Code
# blocks are set aside already.
_DRAFT_RE = re.compile(r"(?P<ticks>`+)|(?P<svg><svg(?=\s+[\w:-]+\s*=))|<WritingBlock(?=[\s/>])")
_DRAFT_END_RE = re.compile(r"</WritingBlock\s*>")

# Deeper nesting than any reply has is flattened instead of followed.
_MAX_DEPTH = 60
# Tags that never close make each look at the rest of the text; after this many, stop.
_MAX_UNCLOSED = 20
# Longest row or grid item that still reads well on one line.
_SHORT = 100
# The last column to which cells that span columns or rows may push others.
_MAX_COLUMNS = 100


@dataclass(slots=True)
class _Node:
    """A component, or the whole reply, whose name is empty.

    A part that computes what it shows is a node named ``{`` without children: only its
    source is used.

    Attributes:
        name: The name of its tag.
        attributes: What the tag says, by name.
        children: Text and components in their order.
        start: Where its tag starts in the text that was read.
        opened: Just past its opening tag.
        end: Just past its closing tag. For one that is never closed, the same as
            ``opened``.
    """

    name: str
    attributes: dict[str, str] = field(default_factory=dict)
    children: list[_Node | str] = field(default_factory=list)
    start: int = 0
    opened: int = 0
    end: int = 0


def _beginning(line: str, text: str) -> str:
    """Follow how the current line begins, while text is added to it piece by piece.

    Args:
        line: How the line began before.
        text: What is added now.

    Returns:
        The first characters of the line that the text ends on, enough to tell what it is
        part of.
    """
    _, newline, last = text.rpartition("\n")
    return last[:_BEGINNING] if newline else (line + last[:_BEGINNING])[:_BEGINNING]


def _is_in_item(line: str) -> bool:
    """Tell whether a line is in a list, a quote or a table that the reply wrote as Markdown.

    Args:
        line: How the line begins.

    Returns:
        True if it starts with a mark of these. A table without a pipe at the start of its
        lines isn't seen here, but by ``_is_in_row``.
    """
    marks = LIST_MARKS_RE.match(line)
    return line.lstrip().startswith("|") or bool(marks and marks[0].strip())


def _is_below_item(out: list[str], line: str) -> bool:
    """Tell whether an empty line is indented so far that it goes on with a list item above.

    In Markdown, what stands below an item belongs to it if it is indented to where the
    item's words start. Pictures there have to keep that indentation, or they fall out of
    the list.

    Args:
        out: The Markdown that was written so far, in pieces.
        line: The current line, which counts only if it has nothing but spaces.

    Returns:
        True if such an item is found. The search goes up line by line. It ends after
        ``_LONGEST_ITEM`` characters, or at text at the left edge, which closes every list.
        Only text that goes on with the paragraph above it closes none, and is passed.
    """
    column = len(line.expandtabs(4))
    if line.strip() or not column:
        return False
    pieces: list[str] = []
    length = 0
    for piece in reversed(out):
        pieces.append(piece)
        length += len(piece)
        if length > _LONGEST_ITEM:
            break
    # The last piece of the split is the line itself.
    lines = "".join(reversed(pieces)).split("\n")[:-1]
    for number in range(len(lines) - 1, -1, -1):
        above = lines[number]
        if not above.strip():
            continue
        # The current line has no ">", so it is in no quote, and only the marks before the
        # first one can be of an item that it belongs to.
        marks = LIST_MARKS_RE.match(above)
        item = marks[0].partition(">")[0] if marks else ""
        if item.strip():
            if column >= len(item.expandtabs(4)):
                return True
        elif not above[0].isspace() and not (
            number and continues_paragraph(above, lines[number - 1])
        ):
            return False
    return False


def _is_in_row(out: list[str], after: _Node | str) -> bool:
    """Tell whether what comes next is in a table that the reply wrote without outer pipes.

    Args:
        out: The Markdown that was written so far, in pieces.
        after: What follows. If it is another component, nothing is known about it.

    Returns:
        True if it stands in a row of a table.
    """
    pieces: list[str] = []
    for piece in reversed(out):
        pieces.append(piece)
        # A table has no empty line in it, so nothing further up matters.
        if "\n\n" in piece:
            break
    return is_in_table("".join(reversed(pieces)), after if isinstance(after, str) else "")


def split_layout(text: str, pieces: Pieces | None = None) -> list[str | DrawingBlock | Directive]:
    """Split a reply's text into drawings, drafts and the text around them, as Markdown.

    A text without any markup comes back exactly as it was written. So this can be used for
    every reply, also for the many that never had a component.

    Drafts and drawings are set aside first, since they become blocks of their own and the
    markup in them is not the layout of the reply. Then the components are read, if there
    really are some.

    Args:
        text: The reply after its citations were resolved, or a part of it.
        pieces: What was already set aside in ``text``. Without it, that is done here, and
            the text comes back without any marks.

    Returns:
        Text, drawings and drafts in their order. A text can be empty.
    """
    if pieces is None:
        pieces = Pieces()
        parts = split_layout(hold_literals(without_marks(text), pieces), pieces)
        return [without_marks(part) if isinstance(part, str) else part for part in parts]
    if "<" not in text and is_markdown(text, pieces):
        return split_held(text, pieces, as_source=True)

    out: list[str] = []
    for part in split_drawings(_hold_drafts(text, pieces)):
        if isinstance(part, DrawingBlock):
            # Code and escaped text in a drawing belong to its source, so they go back as
            # written.
            source = expanded(part.source, pieces, as_source=True)
            whole = replace(part, source=source, caption=expanded(part.caption, pieces))
            out.append(f"\n\n{pieces.hold(Held(whole))}\n\n")
        else:
            out.append(part)
    text = "".join(out)
    # What is set aside is no sign that the reply uses markup.
    if _MARKUP_RE.search(HELD_RE.sub("", text)):
        text = _Writer(text, pieces).write()
    elif is_markdown(text, pieces):
        return split_held(text, pieces, as_source=True)
    return split_held(text, pieces)


def _hold_drafts(text: str, pieces: Pieces) -> str:
    """Set the reply's ``<WritingBlock>`` drafts aside, already turned into Markdown.

    A draft is an email or the like. It is not rewritten in ChatGPT's older form for drafts,
    which ends at a line ``:::``: a draft can have such a line in it.

    Args:
        text: A part of the reply, whose code is set aside already.
        pieces: Receives the drafts.

    Returns:
        The text with a mark for each draft, on a line of its own. The first draft that is
        never closed loses only its tag, and its words stay part of the reply. Any after it
        are left as they are, and so are all once ``_MAX_UNCLOSED`` tags had no ``>``. One
        without words is left out.
    """
    if "<WritingBlock" not in text:
        return text
    # ``copied`` is how much of the text is in ``out`` already, and ``position`` is where to
    # go on reading.
    out: list[str] = []
    copied = position = endless = 0
    unclosed = False
    inline, drawings = InlineCode(text), DrawingEnds(text)
    while match := _DRAFT_RE.search(text, position):
        position = match.end()
        if ticks := match["ticks"]:
            position = inline.end(ticks, position) or position
            continue
        if match["svg"]:
            position = drawings.after(match.start()) or position
            continue
        if unclosed or endless >= _MAX_UNCLOSED:
            continue
        opened = tag_end(text, position)
        if opened is None:
            endless += 1
            continue
        inner = text[position : opened - 1].rstrip()
        body, position = "", opened
        if not inner.endswith("/"):
            closing = _DRAFT_END_RE.search(text, opened)
            unclosed = closing is None  # nothing says where it ends: only the tag goes
            if closing:
                body, position = text[opened : closing.start()], closing.end()
        out.append(text[copied : match.start()])
        copied = position
        if body.strip():
            draft = _draft(attributes_of(inner.removesuffix("/")), body, pieces)
            out.append(f"\n\n{pieces.hold(Held(draft))}\n\n")
    out.append(text[copied:])
    return "".join(out)


def _draft(attributes: dict[str, str], body: str, pieces: Pieces) -> Directive:
    """Turn one draft into the block that the note shows.

    Its text can have components, drawings and drafts in it, so it goes through the same
    steps as the reply. A document in the note is one text, so what would be a block of its
    own is written into it: a drawing as its source, and a draft as its words.

    Args:
        attributes: Those of its tag: the subject or title, and the kind of draft.
        body: What is between its tags.
        pieces: What is set aside in the reply.

    Returns:
        The draft with its label, title and text.
    """
    parts = split_layout(textwrap.dedent(body).strip("\n"), pieces)
    text = "\n\n".join(
        part if isinstance(part, str) else part.body if isinstance(part, Directive) else part.source
        for part in parts
        if part
    )
    title = attributes.get("subject") or attributes.get("title") or ""
    text = without_marks(text)  # a draft names its web pictures, and can't show them
    return Directive(draft_label(attributes.get("variant", "")), title, text.strip("\n"))


# --------------------------------------------------------------------------- reading


class _Writer:
    """Reads one reply into a tree, and writes the tree as Markdown.

    An object is made for one text and used once. Reading happens at once, so that ``root``
    is there from the start, and ``write`` does the rest.

    Attributes:
        source: The text that was read. Every node knows its place in it.
        pieces: What is set aside in the text.
        computed: Whether there is a part, outside of any component, that declares or
            computes something. Expressions elsewhere may then depend on it.
        below: While a table is written, what its cells had to leave out because it can't be
            on one line. None outside of a table, which is also how a table in a cell is
            recognized.
        known: The components that are read. In a reply with real HTML, names that HTML has
            too are not among them.
        root: The whole reply as a node without a name.
    """

    def __init__(self, text: str, pieces: Pieces) -> None:
        """Read the text into a tree.

        The code, the drafts and the drawings of the reply are set aside already, and
        ``pieces`` has them.
        """
        self.source = text
        self.pieces = pieces
        self.computed = False
        # What can't be in a table, to go after it.
        self.below: list[str] | None = None
        self.known = _KNOWN - _ALSO_HTML if _HTML_RE.search(text) else _KNOWN
        self.root = self._read()

    # ----------------------------------------------------------------- reading

    def _read(self) -> _Node:
        """Read the text once from left to right, and build the tree.

        ``stack`` holds the components that are open, with the whole reply at the bottom. A
        tag opens, closes or stands alone. Everything else is text of the innermost one,
        also tags with names that aren't known: nothing that isn't understood may get lost.

        A tag that never ends makes the search for its end read the rest of the reply. The
        same goes for a brace that starts a computed part outside of any component. After
        ``_MAX_UNCLOSED`` of both together, no more of them are read, so a long reply can't
        take minutes. A ``divider`` never opens, as it has nothing in it. Below
        ``_MAX_DEPTH``, components are no longer nested but follow each other.

        Returns:
            The root, with every component closed.
        """
        text = self.source
        root = _Node("", end=len(text))
        stack = [root]
        inline = InlineCode(text)
        # ``shown`` is how much of the text is in the tree already.
        position = shown = 0
        unclosed = 0
        while match := _NEXT_RE.search(text, position):
            at = match.start()
            if match[0][0] == "`":
                position = inline.end(match[0], match.end()) or match.end()
                continue
            if match[0] == "{":
                end = None
                # A computed part inside a component is found later, by looking at the
                # component's whole source: it can't be cut out of there.
                if len(stack) == 1 and unclosed < _MAX_UNCLOSED:
                    end = self._computed_end(at)
                if end is None:
                    unclosed += len(stack) == 1
                    position = match.end()
                    continue
                self.computed = True
                stack[-1].children += [text[shown:at], _Node("{", start=at, end=end)]
                position = shown = end
                continue
            name = _NAME_RE.match(text, at)
            if name is None or name[1] not in self.known or unclosed >= _MAX_UNCLOSED:
                position = at + 1
                continue
            end = tag_end(text, name.end())
            if end is None:
                unclosed += 1
                position = at + 1
                continue
            if at > shown:
                stack[-1].children.append(text[shown:at])
            position = shown = end
            if text[at + 1] == "/":
                self._close(stack, name[1], at, end)
                continue
            inner = text[name.end() : end - 1]
            node = _Node(name[1], attributes_of(inner.rstrip().removesuffix("/")), [], at, end, end)
            stack[-1].children.append(node)
            if (
                not inner.rstrip().endswith("/")
                # It has nothing in it, whether it closes itself or not.
                and name[1] != "divider"
                and len(stack) < _MAX_DEPTH
            ):
                stack.append(node)
        stack[-1].children.append(text[shown:])
        self._leave_open(stack, len(text))
        return root

    def _computed_end(self, start: int) -> int | None:
        """Find the end of a part that computes what it shows.

        Blocks of one kind can be nested, so those that open and close are counted.

        Args:
            start: Where its opening brace is.

        Returns:
            Just past ``{@body …}``, or past the ``{/each}`` that closes ``{#each …}``. None
            if it never ends or is an ordinary brace.
        """
        opening = _BLOCK_OPEN_RE.match(self.source, start)
        if opening is None:
            declaration = _DECLARATION_RE.match(self.source, start)
            return balanced(self.source, start) if declaration else None
        depth = 0
        for tag in re.compile(rf"\{{([#/]){opening[1]}\b").finditer(self.source, start):
            depth += 1 if tag[1] == "#" else -1
            if not depth:
                return balanced(self.source, tag.start())
        return None

    def _close(self, stack: list[_Node], name: str, at: int, end: int) -> None:
        """Close the innermost open component of a name, and everything in it.

        Args:
            stack: The components that are open. The closed ones are taken off.
            name: The name in the closing tag. If none like it is open, the tag is dropped.
            at: Where the closing tag starts.
            end: Just past it.
        """
        # The search stops before the root, whose index 0 therefore means "none".
        index = next((i for i in range(len(stack) - 1, 0, -1) if stack[i].name == name), 0)
        if index:
            self._leave_open(stack[index:], at)
            stack[index].end = end
            del stack[index:]

    def _leave_open(self, stack: list[_Node], end: int) -> None:
        """Give what follows an unclosed component to the one around it.

        Otherwise a single open ``<Cite>`` would swallow the rest. The tag counts as a
        component only if it has attributes or starts its line, and if its name isn't in
        ``_ALSO_HTML``. Otherwise, as in ``Vec<box>``, it stays text.

        Args:
            stack: The one around them, and the open ones from the outside to the inside.
            end: Where the surroundings end.
        """
        # From the inside out, so that each has everything from further in before it gives
        # it on.
        for parent, node in reversed(list(itertools.pairwise(stack))):
            tag = self.source[node.start : node.opened]
            line = self.source[self.source.rfind("\n", 0, node.start) + 1 : node.start]
            is_markup = "{" in tag or "=" in tag or not line.strip()
            kept: list[_Node | str] = [node] if is_markup and node.name not in _ALSO_HTML else [tag]
            node.end = node.opened
            # The open one is always the last child, and is replaced by itself and what was
            # in it.
            parent.children[-1:] = [*kept, *node.children]
            node.children = []
            parent.end = end

    # ----------------------------------------------------------------- writing

    def write(self) -> str:
        """Write the whole reply as Markdown.

        Computed parts with nothing but space between them are kept together in one folded
        block: a declaration is no use without the part that uses it.

        Returns:
            The Markdown, with marks for what is set aside.
        """
        out: list[str | _Node] = []
        computed: list[_Node] = []

        def flush() -> None:
            """Write the computed parts that were collected so far as one folded block.

            The source is taken from the start of the first to the end of the last, so the
            line breaks between them stay.
            """
            if computed:
                out.append(self._folded(self.source[computed[0].start : computed[-1].end]))
                computed.clear()

        for child in self.root.children:
            if isinstance(child, _Node) and self._is_computed(child):
                computed.append(child)
                continue
            # Only an empty line between two such parts, which doesn't separate them.
            if computed and isinstance(child, str) and not child.strip():
                continue
            flush()
            out.append(child)
        flush()
        self.root.children = out
        text = self._children(self.root)
        return _tidy(text)

    def _is_computed(self, node: _Node) -> bool:
        """Tell whether a component computes what it shows.

        Args:
            node: A direct part of the reply.

        Returns:
            True if its source has a loop, a condition or a declaration outside inline code.
            Also true for a block with an expression in it, if ``computed`` is set. Only
            blocks and styled components are looked into, so ``Entity``, ``Link``, ``math``
            and ``escape`` never count.
        """
        if node.name == "{":
            return True
        if node.name not in _BLOCKS | _STYLED.keys():
            return False
        source = _INLINE_CODE_RE.sub("", self.source[node.start : node.end])
        if _COMPUTED_RE.search(source):
            return True
        # What an expression uses may have been declared in another part, which can't be
        # known here.
        return self.computed and node.name in _BLOCKS and bool(_EXPRESSION_RE.search(source))

    def _folded(self, source: str) -> str:
        """Keep the source of a part in a folded block.

        This is for what can't be written out without running it, and for what isn't
        understood. A reader can at least find what was there.

        Args:
            source: Its source, with marks for what is set aside.

        Returns:
            A mark for the block, in a paragraph of its own. Drawings and drafts in the part
            come after it, since a code block can't hold them.
        """
        after = [
            match[0]
            for match in HELD_RE.finditer(source)
            if not isinstance(self.pieces.held[int(match[1])].piece, str)
        ]
        source = expanded(textwrap.dedent(source).strip("\n"), self.pieces, as_source=True)
        # Footnotes have no meaning in the source, which is shown as code.
        source = _CITE_RE.sub("", source)
        fence = fence_for(source)
        folded = Held(
            "<details>\n<summary>Interactive part (source)</summary>\n\n"
            f"{fence}jsx\n{source}\n{fence}\n\n</details>"
        )
        return "\n\n" + "\n\n".join([self.pieces.hold(folded), *after]) + "\n\n"

    def _children(self, node: _Node, *, apart: bool = False) -> str:
        """Write what is inside a component.

        The main question for each child is whether it is a paragraph of its own or a part
        of a sentence. A layout component is one, except for a picture in a list, a quote or
        a table. A styled piece is one only if it stands alone on its line: ``<title>`` on
        its own line is a heading, and ``<badge>`` in a sentence is a word.

        Args:
            node: The component, or the root.
            apart: Whether each styled piece is a paragraph anyway. In a row, pieces side by
                side are separate things.

        Returns:
            Its Markdown, without the indentation that the markup gave its lines.
        """
        indent = self._indent(node) if node.name else 0
        unindent = re.compile(rf"\n[ \t]{{0,{indent}}}")
        ends_line = self._ends_line(node.children)
        out: list[str] = []
        line_is_empty = True
        begin = ""  # how the current line begins
        for index, child in enumerate(node.children):
            if isinstance(child, str):
                text = unindent.sub("\n", child) if indent else child
                if out and out[-1][-1:] == "*" and text[:1].isalnum():
                    text = " " + text  # or Markdown wouldn't end the emphasis there
                out.append(text)
                line = text.rpartition("\n")[2]
                begin = _beginning(begin, text)
                line_is_empty = not line.strip() and ("\n" in text or line_is_empty)
                continue
            alone = line_is_empty and ends_line[index]
            block = child.name in _BLOCKS or (child.name in _STYLED and (alone or apart))
            if block and child.name in _PICTURES:
                # A paragraph of its own would end the list, quote or table.
                after = node.children[index + 1] if index + 1 < len(node.children) else ""
                block = not (
                    _is_in_item(begin) or _is_below_item(out, begin) or _is_in_row(out, after)
                )
            text = self._node(child, block=block)
            # Math of its own has to be on its own lines. The same goes for everything that
            # is a block.
            if block or (child.name == "math" and text.startswith("$$")):
                out.append(f"\n\n{text}\n\n")
                line_is_empty = True
                begin = ""
                continue
            begin = _beginning(begin, text)
            if text:
                # Two pieces of emphasis that touch would be read as one.
                if out and out[-1][-1:] == "*" and text[0] == "*":
                    text = " " + text
                out.append(text)
                line_is_empty = False
            # Something was left out, such as an icon. The space before it would now be in
            # front of a full stop.
            elif out and self._closes_gap(node.children, index):
                out[-1] = out[-1].rstrip(" \t")
        return "".join(out)

    @staticmethod
    def _closes_gap(children: list[_Node | str], index: int) -> bool:
        """Tell whether the space before something that was left out isn't needed anymore.

        Args:
            children: All that is in the component.
            index: Which of them was left out.

        Returns:
            True if nothing follows, or if what follows starts with a space or a sign that
            ends words. Before another component it stays, because that may start with a
            word.
        """
        after = children[index + 1] if index + 1 < len(children) else " "
        return isinstance(after, str) and (not after or after[0].isspace() or after[0] in ".,;:!?)")

    @staticmethod
    def _ends_line(children: list[_Node | str]) -> list[bool]:
        """Find out for each child whether anything follows it on its line.

        This is worked out for all at once, from the last to the first. Whether a line goes
        on depends on everything behind it, and looking ahead from each child would read the
        rest over and over.

        Args:
            children: All that is in a component.

        Returns:
            True for each child with no text and no inline component (``Entity``, ``Link``,
            ``math``, ``escape``) behind it on its line. Styled and silent pieces are
            skipped, so two of them side by side are each on their own, and a block ends the
            line.
        """
        ends: list[bool] = []
        after = True
        for child in reversed(children):
            ends.append(after)
            if isinstance(child, str):
                line, newline, _ = child.partition("\n")
                after = not line.strip() and (bool(newline) or after)
            elif child.name in _BLOCKS:
                after = True
            elif child.name not in _SILENT and child.name not in _STYLED:
                after = False
        return ends[::-1]

    @staticmethod
    def _indent(node: _Node) -> int:
        """Measure how far the markup indents the lines directly inside a component.

        Components indent what is in them, like code. In Markdown, four spaces would make
        that code.

        Args:
            node: The component.

        Returns:
            The smallest indentation of a line that has something on it. A mark at the left
            edge doesn't count: ``hold_literals`` and ``split_layout`` put the marks of
            components, drawings and drafts there themselves. A mark with spaces before it
            counts like any line.
        """
        widths: list[int] = []
        for index, child in enumerate(node.children):
            if not isinstance(child, str):
                continue
            # The first piece goes on with the line of a tag before it.
            lines = child.split("\n")[1:]
            for number, line in enumerate(lines):
                before_tag = number == len(lines) - 1 and index < len(node.children) - 1
                if (line.strip() and not HELD_RE.fullmatch(line)) or before_tag:
                    widths.append(len(line) - len(line.lstrip(" \t")))
        return min(widths, default=0)

    def _node(self, node: _Node, *, block: bool) -> str:
        """Write one component, by its kind.

        Args:
            node: The component.
            block: Whether it is a paragraph of its own.

        Returns:
            Its Markdown, without blank lines around it unless it is escaped text. A
            ``math`` without a ``value`` stays as its source. Decoration, and tags about
            things that the export doesn't have, leave only the words inside them, which are
            normally none.
        """
        name, attributes = node.name, node.attributes
        if name in ("row", "grid"):
            return self._row(node)
        if name in _CONTAINERS:
            return self._children(node).strip()
        if name in _STYLED:
            return self._styled(node, block=block)
        if name in _TABLE:
            return self._table(node)
        if name in _LISTS:
            return self._list(node)
        if name in _WIDGETS:
            # A map or the like can't be shown, so its title and the places on it are named.
            points = json_or_none(attributes.get("points", ""))
            names = (
                [as_str(as_dict(p).get("name")) for p in points]
                if (isinstance(points, list))
                else []
            )
            title = attributes.get("title", "")
            # A map of one place can have its name as the title.
            places = ", ".join(n for n in names if n and n != title)
            words = ", showing ".join(filter(None, [title, places]))
            note = f"*(A {_WIDGETS[name]} was here{': ' if words else ''}{escape_words(words)}.)*"
            return "\n\n".join(filter(None, [note, self._children(node).strip()]))
        if name == "divider":
            return "---"
        if name == "escape":
            return self._children(node)
        if name == "math" and "value" not in attributes:
            return self.source[node.start : node.end]  # MathML, or about it
        inside = self._children(node).strip()
        leaf = self._leaf(name, attributes, inside, self.source[node.start : node.opened])
        if inside and name in ("AsyncImage", "AsyncImageGroup", "Chart"):
            # The words inside are its caption, and stand below it.
            return f"{leaf}\n\n{inside}"
        # Without anything known in its attributes, the words inside are still shown.
        return leaf or inside

    def _leaf(self, name: str, attributes: dict[str, str], inside: str, source: str) -> str:
        r"""Write a component that is described by its attributes.

        What each one becomes:

        - ``Entity``: its ``value``, or else the words inside. If that is only a name to be
          looked up, such as ``turn0search1.title``, its ``category``.
        - ``Link``: a link to ``url``, with the words inside, its ``title`` or the address
          as its text. If ``url`` is neither a web address nor starts with one of
          ``_LINK_SCHEMES``, only that text.
        - ``math``: its ``value`` without ``String.raw`` and backticks, between ``\(`` and
          ``\)``. If ``block`` is there and isn't "false", between double dollars.
        - ``AsyncImage`` and ``AsyncImageGroup``: a note that names what was searched for,
          marked as the place of web pictures. ``query`` is one text or a JSON list of them.
        - ``Reddit``: every ``quote`` in the JSON list ``quotes``, each as a quote of its
          own.
        - ``Chart``: the table of the JSON in ``content``, with its title and footer. If
          that can't be read, a note and the folded source, or only the note if there is no
          ``content``.

        Args:
            name: Its name.
            attributes: What its tag says.
            inside: The Markdown of what is between its tags, if anything.
            source: Its opening tag, for a chart whose data can't be read.

        Returns:
            Its Markdown, or nothing if the attributes don't say enough. The caller then
            shows ``inside``.
        """
        if name == "Entity":
            value = attributes.get("value") or inside
            # A value that is looked up while the reply is shown isn't in the export. Its
            # kind, such as "company", is at least something.
            return attributes.get("category", "") if _LOOKUP_RE.fullmatch(value) else value
        if name == "Link":
            label = inside or escape_words(attributes.get("title", ""))
            address = attributes.get("url", "")
            url = address if address.startswith(_LINK_SCHEMES) else clean_url(address)
            if not url:
                return label or escape_words(address)
            return f"[{label or escape_words(url)}]({link_url(url)})"
        if name == "math":
            # ``String.raw`` before a text in backticks is JavaScript for "leave the
            # backslashes alone".
            value = attributes.get("value", "").removeprefix("String.raw").strip("`")
            if not value:
                return ""
            # Inline math can start with a digit. The renderer would take a dollar sign
            # before one for money, so it gets the marks that it turns into dollar signs.
            is_block = attributes.get("block", "false") != "false"
            return f"$${value}$$" if is_block else rf"\({value}\)"
        if name in _PICTURES:
            # The query is one text or a JSON list of them. The export has nothing else
            # about the picture.
            query = attributes.get("query", "")
            parsed = json_or_none(query) if query.startswith("[") else query
            queries = [q for q in (parsed if isinstance(parsed, list) else [parsed]) if q]
            title = "; ".join(" ".join(q.split()) for q in queries if isinstance(q, str))
            several = name == "AsyncImageGroup"
            what = _SEVERAL_PICTURES if several else "A picture from the web was"
            words = f"*({what} here{': ' if title else ''}{escape_words(title)}.)*"
            # The title is also the name of a file, so nothing may be left set aside in it.
            # It has no key and no address yet. ``take_pictures`` gives it a key, and a
            # saved chat may have the picture.
            picture = WebPicture("", expanded(title, self.pieces), several=several)
            return self.pieces.named(PictureGroup(words, (picture,)))
        if name == "Reddit":
            quotes = json_or_none(attributes.get("quotes", ""))
            words = (
                [q.get("quote") for q in quotes if isinstance(q, dict)]
                if (isinstance(quotes, list))
                else []
            )
            return "\n\n".join("> " + " ".join(w.split()) for w in words if isinstance(w, str))
        if name == "Chart":
            chart = json_or_none(attributes.get("content", ""))
            if table := chart_table(chart).strip():
                return self._with_words(chart, table)
            note = "*(A chart was here.)*"
            # Its data may be in a form that isn't known here, and the reader should have it.
            return f"{note}{self._folded(source)}" if attributes.get("content") else note
        return ""

    @staticmethod
    def _with_words(chart: dict[str, Any], table: str) -> str:
        """Put a chart's title above its table and its footer below.

        Args:
            chart: What the chart says about itself.
            table: Its data as Markdown.

        Returns:
            All of it, with blank lines in between.
        """
        meta = as_dict(chart.get("meta"))
        title, footer = meta.get("title"), meta.get("footer")
        above = f"**{escape_words(title)}**\n\n" if isinstance(title, str) and title else ""
        below = f"\n\n*{escape_words(footer)}*" if isinstance(footer, str) and footer else ""
        return above + table + below

    def _styled(self, node: _Node, *, block: bool) -> str:
        """Write a component whose words are shown in a style.

        Args:
            node: The component.
            block: Whether it is a paragraph of its own. In a sentence, only bold is kept.

        Returns:
            Its words, or its ``label`` if it has none, with the marks of the style. A
            ``text`` is bold if its ``weight`` is medium, semibold or bold. A checkbox has a
            box instead, ticked if ``checked`` is empty or "true". Without marks if there is
            a line break, a star, or code or a drawing that is set aside in it, where
            Markdown would show the marks instead. Escaped text doesn't matter.
        """
        text = self._children(node).strip() or escape_words(node.attributes.get("label", ""))
        if not text:
            return ""
        if node.name == "checkbox":
            return f"☑ {text}" if node.attributes.get("checked") in ("", "true") else f"☐ {text}"
        mark = _STYLED[node.name]
        if node.name == "text" and node.attributes.get("weight") in ("medium", "semibold", "bold"):
            mark = "**"
        if not (block or mark == "**") or "\n" in text or "*" in text or HELD_RE.search(text):
            return text
        # A reference mark goes after the emphasis, which can't end next to one.
        words = _CITE_RE.sub("", text).strip()
        marks = "".join(_CITE_RE.findall(text))
        return f"{mark}{words}{mark}{marks}" if words else marks

    def _row(self, node: _Node) -> str:
        """Write what stands side by side as one line if it is short, or as a list if it is a grid.

        A note has no columns. A short row reads well with dots between its parts, and a
        longer one gets a paragraph for each. A grid of several parts that are all short
        becomes a list with one line for each.

        Args:
            node: A ``row`` or a ``grid``.

        Returns:
            Its Markdown.
        """
        if node.name == "row":
            text = self._children(node, apart=True).strip()
            items = [item.strip() for item in re.split(r"\n[ \t]*\n", text) if item.strip()]
            return " · ".join(items) if self._fits(items) else "\n\n".join(items)
        groups: list[list[str]] = []
        for child in node.children:
            if isinstance(child, str):
                text = child
            elif child.name == "grid-item":
                text = self._children(child, apart=True)
            else:
                text = self._node(child, block=True)
            if text.strip():
                groups.append(
                    [i.strip() for i in re.split(r"\n[ \t]*\n", text.strip()) if i.strip()]
                )
        if len(groups) > 1 and all(self._fits(items) for items in groups):
            return "\n".join("- " + " · ".join(items) for items in groups)
        return "\n\n".join("\n\n".join(items) for items in groups)

    @staticmethod
    def _fits(items: list[str]) -> bool:
        """Tell whether some pieces read well on one line.

        Args:
            items: The pieces.

        Returns:
            True if they are short together and none needs lines of its own, as code, a list
            or a table does.
        """
        return sum(map(shown_length, items)) <= _SHORT and not any(
            "\n" in item or HELD_RE.search(item) or re.match(r"[-+*>|#] |\||---|\d+[.)] ", item)
            for item in items
        )

    def _list(self, node: _Node) -> str:
        """Write a list, or the words of one item.

        Every child counts as an item, also text that is in none, so that no words get lost.

        Args:
            node: A ``list`` or a ``list-item``.

        Returns:
            The list, with further lines of an item below its words.
        """
        if node.name == "list-item":
            return self._children(node).strip()
        numbered = node.attributes.get("marker") == "number"
        lines: list[str] = []
        for child in node.children:
            text = (child if isinstance(child, str) else self._node(child, block=True)).strip()
            if text:
                mark = f"{len(lines) + 1}. " if numbered else "- "
                lines.append(mark + text.replace("\n", "\n" + " " * len(mark)))
        return "\n".join(lines)

    def _table(self, node: _Node) -> str:
        """Write a table as Markdown.

        A Markdown table has one line for each row, a header, and no cells that cover
        several columns. So each cell is put in its real column, and one that covers more
        leaves the others empty. The first row is the header if the table has a
        ``table-header``, or if there are several rows and columns and its first cell is
        empty. Otherwise the header is empty.

        What can't be on one line goes below the table, and so does everything that is in
        the table but in no cell. If the columns can't be worked out, the table is kept as
        its source: one that looks fine and has a number in the wrong column would be worse.

        Args:
            node: Any part of a table. A row or cell without a table around it is written
                too.

        Returns:
            The table and what belongs below it. For a table inside a cell only the words,
            since Markdown can't nest them.
        """
        if node.name == "table-cell":
            return self._children(node).strip() if self.below is None else self._cell(node)
        if self.below is not None:  # a table in a table's cell
            return self._children(node).strip()
        found: list[list[_Node]] = []
        loose: list[_Node | str] = []
        self._collect_rows(node, found, loose)
        if not found:
            return self._children(node).strip()
        rows = _placed(found)
        if rows is None:
            return self._folded(self.source[node.start : node.end]).strip()
        # From here on, ``_cell`` knows that it is in a table and where to put what doesn't
        # fit.
        self.below = []
        width = 1 + max(column for row in rows for column in row)
        cells = [
            [self._cell(row[i]) if i in row else "" for i in range(1 + max(row, default=-1))]
            for row in rows
        ]
        # Taken out before the loose parts are written, which are not in a cell.
        below, self.below = self.below, None
        # A column with numbers is aligned to the right if any of its cells asks for that.
        ends = [
            any(i in row and row[i].attributes.get("align") in ("end", "right") for row in rows)
            for i in range(width)
        ]
        # A blank first corner means that the row names the columns. Otherwise there is
        # no header, and Markdown needs an empty one.
        named = any(isinstance(c, _Node) and c.name == "table-header" for c in node.children)
        has_header = named or (len(cells) > 1 and width > 1 and not (cells[0] and cells[0][0]))
        header = cells.pop(0) if has_header else []
        lines = [[*header, *[""] * (width - len(header))], ["---:" if e else "---" for e in ends]]
        lines += [[*row, *[""] * (width - len(row))] for row in cells]
        extra = [
            text
            for child in loose
            if (text := (child if isinstance(child, str) else self._node(child, block=True)))
            if (text := text.strip())
        ]
        table = "\n".join("| " + " | ".join(line) + " |" for line in lines)
        return "\n\n".join([table, *below, *extra])

    def _collect_rows(self, node: _Node, rows: list[list[_Node]], loose: list[_Node | str]) -> None:
        """Collect the cells of each row, and what is in the table but in no cell.

        Rows can stand directly in the table or in its header and body, so this goes down
        into them.

        Args:
            node: The table or a part of it.
            rows: Receives the cells of each row.
            loose: Receives everything else, such as a caption, in its order.
        """
        cells = [c for c in node.children if isinstance(c, _Node) and c.name == "table-cell"]
        if node.name == "table-row" and not cells:
            rows.append([node])  # one cell, so that its words aren't lost
            return
        # Cells without a row around them make one together.
        if cells:
            rows.append(cells)
        for child in node.children:
            if isinstance(child, str) or child.name not in _TABLE:
                loose.append(child)
            elif child.name != "table-cell":
                self._collect_rows(child, rows, loose)

    def _cell(self, node: _Node) -> str:
        """Write a cell on one line, as a table needs it.

        Code, drawings and drafts need more, so they go below the table, and the cell says
        which of them is there. Line breaks become ``<br>``.

        Args:
            node: The cell.

        Returns:
            Its Markdown, with the pipes escaped that would start another cell.
        """

        def moved(match: re.Match[str]) -> str:
            """Put a piece that needs lines of its own below the table.

            What is returned are the words that stand for it in the cell.
            """
            if self.below is not None:
                self.below.append(match[0])
            piece = self.pieces.held[int(match[1])].piece
            if isinstance(piece, str):
                return "*(code below)*"
            return "*(draft below)*" if isinstance(piece, Directive) else "*(drawing below)*"

        text = HELD_RE.sub(moved, self._children(node))
        lines = [line.strip() for line in text.split("\n") if line.strip()]
        # Escaped text can stay in the cell. It is put back right here, since its pipes have
        # to be escaped with the others.
        text = HELD_INLINE_RE.sub(
            lambda m: str(self.pieces.held[int(m[1])].piece).strip().replace("\n", "<br>"),
            "<br>".join(lines),
        )
        self.pieces.in_table(text)
        return pipes_escaped(text)


def _placed(rows: list[list[_Node]]) -> list[dict[int, _Node]] | None:
    """Work out in which column each cell of a table is.

    A cell can span columns and rows. Markdown has no such cells: its words go in the first
    place, and the others stay empty, so that every other cell is in its own column.
    Counting the cells alone would move the ones behind it to the left, under the wrong
    heading.

    Args:
        rows: The cells of each row as the reply wrote them.

    Returns:
        The cells of each row by their column, or None if a span is no whole number from 1
        to 9999, or if spans push a cell beyond column ``_MAX_COLUMNS``. A wide table
        without spans is written as it is.
    """
    placed: list[dict[int, _Node]] = []
    # For each column that a cell above reaches into, how many more rows it does so.
    taken: dict[int, int] = {}
    for row in rows:
        cells: dict[int, _Node] = {}
        column = 0
        reaching: dict[int, int] = {}
        for cell in row:
            across, down = _span(cell, "colspan"), _span(cell, "rowspan")
            if across is None or down is None:
                return None
            while column in taken:
                column += 1
            cells[column] = cell
            if across > 1 or down > 1:
                # A cell that covers thousands of columns must not fill memory with them.
                reaching |= dict.fromkeys(range(column, column + min(across, _MAX_COLUMNS)), down)
            column += across
            # Too wide because of spans. The last cell may reach further, as nothing comes
            # after it.
            if (across > 1 or taken) and column > _MAX_COLUMNS and cell is not row[-1]:
                return None
        placed.append(cells)
        # One row further down, each cell from above reaches one row less.
        taken = {c: n - 1 for c, n in taken.items() if n > 1}
        taken |= {c: n - 1 for c, n in reaching.items() if n > 1}
    return placed


def _span(cell: _Node, name: str) -> int | None:
    """Read how many columns or rows a cell covers.

    Args:
        cell: The cell.
        name: The attribute, in small letters. The reply may write ``colSpan``.

    Returns:
        The number, 1 if it says nothing, or None if it isn't a whole number from 1 to 9999.
    """
    value = next((v for k, v in cell.attributes.items() if k.lower() == name), "1").strip()
    return int(value) if re.fullmatch(r"[1-9]\d{0,3}", value) else None


def _tidy(text: str) -> str:
    """Leave at most one blank line between two others.

    Line by line, since a pattern would try a long run of spaces at every position.

    Args:
        text: The written Markdown, with the code still set aside: its blank lines have to
            stay.

    Returns:
        The text without further blank lines, and without any at its start and end.
    """
    out: list[str] = []
    for line in text.split("\n"):
        if line.strip():
            out.append(line)
        elif out and out[-1]:
            out.append("")
    return "\n".join(out).strip("\n")
