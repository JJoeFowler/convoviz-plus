"""Turn the layout markup of ChatGPT's replies into Markdown.

Since the autumn of 2026 many replies are written with components: ``<box>`` and
``<grid>`` around ``<text>``, ``<table-row>``s, ``<Entity value="…"/>``, and so on. The
export has their source, often without the Markdown version that ChatGPT falls back to.
Left as it is, a note shows the tags, and Markdown inside them isn't rendered.

A reply is read into a small tree and written out again. What a component says is kept,
and what only places or colors it is dropped. Code is never touched. A part that computes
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
# Components whose words are shown in a style, and the Markdown for it.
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
_OTHERS = frozenset(
    {"AsyncImage", "AsyncImageGroup", "Chart", "Entity", "Link", "Reddit", "divider", "escape"}
    | {"math"}
)
_KNOWN = _CONTAINERS | _STYLED.keys() | _TABLE | _LISTS | _SILENT | _WIDGETS.keys() | _OTHERS
# Always a paragraph of their own, wherever they are written.
_BLOCKS = (
    _CONTAINERS
    | _TABLE
    | _LISTS
    | _WIDGETS.keys()
    | {"AsyncImage", "AsyncImageGroup", "Chart", "Reddit", "divider"}
)
# Also names of HTML elements. In a reply with an HTML table or page they are left alone.
_ALSO_HTML = frozenset({"button", "caption", "list", "table", "title"})

# Addresses that aren't web pages but work as links.
_LINK_SCHEMES = ("mailto:", "tel:")

# A reply uses the markup if one of these is in it, outside code: a component with
# attributes, one that closes itself, or a closing tag. ``Vec<box>``, ``List<Entity>`` and
# ``<caption>`` in an HTML table aren't enough. No part reads past the next ``<``.
_UPPERCASE = "|".join(sorted(name for name in _KNOWN if name[0].isupper()))
_MARKUP_RE = re.compile(
    rf"<(?:{_UPPERCASE})[\s/][^<]*?>|</(?:{_UPPERCASE})\s*>"
    r"|<(?:table-row|table-cell|grid-item|list-item|divider|spacer|icon|favicon)(?=[\s/>])[^<]*?>"
    r"|<math\s[^<>]*?\bvalue=|<(?:box|card|col|grid|row|text|title|caption)\s[^<>]*?=\{"
    r"|</(?:box|card|col|grid|row|text|badge|escape|caption|title|list|checkbox)\s*>"
)
_HTML_RE = re.compile(r"<(?:!doctype|html|head|body|tr|td|th)\b", re.IGNORECASE)
_NAME_RE = re.compile(r"</?([A-Za-z][\w-]*)(?=[\s/>])")
_NEXT_RE = re.compile(r"<(?=/?[A-Za-z])|`+|\{(?=[#@][a-z])")
_BLOCK_OPEN_RE = re.compile(r"\{#(each|if|key|await)\s")
_DECLARATION_RE = re.compile(r"\{@(?:body|const|render|html)\s")
_COMPUTED_RE = re.compile(r"\{(?:#(?:each|if|key|await)|@(?:body|const|render|html))\s")
_EXPRESSION_RE = re.compile(r"[=>\s]\{\s*[A-Za-z_(!][^{}]*\}|=>")
_INLINE_CODE_RE = re.compile(r"(?<!`)(`+)(?!`)[^\n]*?(?<!`)\1(?!`)")
_LOOKUP_RE = re.compile(r"turn\d+\w+\.\w+")
_PICTURES = ("AsyncImage", "AsyncImageGroup")
# How much of a line is needed to tell the list, the quote or the table it is in.
_BEGINNING = 40
_LONGEST_ITEM = 20_000  # letters between a list mark and what is still in its item
_SEVERAL_PICTURES = "Pictures from the web were"
_CITE_RE = re.compile(re.escape(CITE_OPEN) + r"[\d,]*" + re.escape(CITE_CLOSE))
_DRAFT_RE = re.compile(r"(?P<ticks>`+)|(?P<svg><svg(?=\s+[\w:-]+\s*=))|<WritingBlock(?=[\s/>])")
_DRAFT_END_RE = re.compile(r"</WritingBlock\s*>")

# Deeper nesting than any reply has is flattened instead of followed.
_MAX_DEPTH = 60
# Tags that never close make each look at the rest of the text; after this many, stop.
_MAX_UNCLOSED = 20
# Longest row or grid item that still reads well on one line.
_SHORT = 100
# More columns than a table can have and still be read.
_MAX_COLUMNS = 100


@dataclass(slots=True)
class _Node:
    """A component, or the whole reply, whose name is empty."""

    name: str
    attributes: dict[str, str] = field(default_factory=dict)
    children: list[_Node | str] = field(default_factory=list)
    start: int = 0
    opened: int = 0
    end: int = 0


def _beginning(line: str, text: str) -> str:
    """The first characters of the line that ``text`` ends with, when it goes on ``line``."""
    _, newline, last = text.rpartition("\n")
    return last[:_BEGINNING] if newline else (line + last[:_BEGINNING])[:_BEGINNING]


def _is_in_item(line: str) -> bool:
    """Whether ``line`` is in a list, a quote or a table that the reply wrote as Markdown."""
    marks = LIST_MARKS_RE.match(line)
    return line.lstrip().startswith("|") or bool(marks and marks[0].strip())


def _is_below_item(out: list[str], line: str) -> bool:
    """Whether ``line``, which is empty so far, is indented to go on with a list item above."""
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
    for above in reversed("".join(reversed(pieces)).split("\n")[:-1]):
        if not above.strip():
            continue
        marks = LIST_MARKS_RE.match(above)
        if marks and marks[0].strip():
            if column >= len(marks[0].expandtabs(4)):
                return True
        elif not above[0].isspace():
            return False
    return False


def _is_in_row(out: list[str], after: _Node | str) -> bool:
    """Whether what comes next is in a table that the reply wrote without outer pipes."""
    pieces: list[str] = []
    for piece in reversed(out):
        pieces.append(piece)
        if "\n\n" in piece:
            break
    return is_in_table("".join(reversed(pieces)), after if isinstance(after, str) else "")


def split_layout(text: str, pieces: Pieces | None = None) -> list[str | DrawingBlock | Directive]:
    """Split a reply's text into drawings, drafts and the text around them, as Markdown.

    ``pieces`` has what was already set aside in ``text``; without it, that is done here.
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
            source = expanded(part.source, pieces, as_source=True)
            whole = replace(part, source=source, caption=expanded(part.caption, pieces))
            out.append(f"\n\n{pieces.hold(Held(whole))}\n\n")
        else:
            out.append(part)
    text = "".join(out)
    if _MARKUP_RE.search(HELD_RE.sub("", text)):
        text = _Writer(text, pieces).write()
    elif is_markdown(text, pieces):
        return split_held(text, pieces, as_source=True)
    return split_held(text, pieces)


def _hold_drafts(text: str, pieces: Pieces) -> str:
    """Set the reply's drafts aside, already turned into Markdown."""
    if "<WritingBlock" not in text:
        return text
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
    """Reads one reply into a tree, and writes the tree as Markdown."""

    def __init__(self, text: str, pieces: Pieces) -> None:
        self.source = text
        self.pieces = pieces
        self.computed = False
        # What can't be in a table, to go after it.
        self.below: list[str] | None = None
        self.known = _KNOWN - _ALSO_HTML if _HTML_RE.search(text) else _KNOWN
        self.root = self._read()

    # ----------------------------------------------------------------- reading

    def _read(self) -> _Node:
        text = self.source
        root = _Node("", end=len(text))
        stack = [root]
        inline = InlineCode(text)
        position = shown = 0
        unclosed = 0
        while match := _NEXT_RE.search(text, position):
            at = match.start()
            if match[0][0] == "`":
                position = inline.end(match[0], match.end()) or match.end()
                continue
            if match[0] == "{":
                end = None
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
                and name[1] != "divider"
                and len(stack) < _MAX_DEPTH
            ):
                stack.append(node)
        stack[-1].children.append(text[shown:])
        self._leave_open(stack, len(text))
        return root

    def _computed_end(self, start: int) -> int | None:
        """Just past ``{@body …}``, or past the ``{/each}`` that closes ``{#each …}``."""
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
        """Close the innermost open ``name`` and all in it; a stray closing tag is dropped."""
        index = next((i for i in range(len(stack) - 1, 0, -1) if stack[i].name == name), 0)
        if index:
            self._leave_open(stack[index:], at)
            stack[index].end = end
            del stack[index:]

    def _leave_open(self, stack: list[_Node], end: int) -> None:
        """Give what follows a component that is never closed to the one around it.

        ``Vec<box>`` and ``List<Entity>`` in a sentence are no components either, so such
        a tag stays as text.
        """
        for parent, node in reversed(list(itertools.pairwise(stack))):
            tag = self.source[node.start : node.opened]
            line = self.source[self.source.rfind("\n", 0, node.start) + 1 : node.start]
            is_markup = "{" in tag or "=" in tag or not line.strip()
            kept: list[_Node | str] = [node] if is_markup and node.name not in _ALSO_HTML else [tag]
            node.end = node.opened
            parent.children[-1:] = [*kept, *node.children]
            node.children = []
            parent.end = end

    # ----------------------------------------------------------------- writing

    def write(self) -> str:
        """The whole reply as Markdown."""
        out: list[str | _Node] = []
        computed: list[_Node] = []

        def flush() -> None:
            if computed:
                out.append(self._folded(self.source[computed[0].start : computed[-1].end]))
                computed.clear()

        for child in self.root.children:
            if isinstance(child, _Node) and self._is_computed(child):
                computed.append(child)
                continue
            if computed and isinstance(child, str) and not child.strip():
                continue
            flush()
            out.append(child)
        flush()
        self.root.children = out
        text = self._children(self.root)
        return _tidy(text)

    def _is_computed(self, node: _Node) -> bool:
        if node.name == "{":
            return True
        if node.name not in _BLOCKS | _STYLED.keys():
            return False
        source = _INLINE_CODE_RE.sub("", self.source[node.start : node.end])
        if _COMPUTED_RE.search(source):
            return True
        # After a declaration, an expression may use what was declared.
        return self.computed and node.name in _BLOCKS and bool(_EXPRESSION_RE.search(source))

    def _folded(self, source: str) -> str:
        """The source of a part that computes what it shows. Drawings in it come after it."""
        after = [
            match[0]
            for match in HELD_RE.finditer(source)
            if not isinstance(self.pieces.held[int(match[1])].piece, str)
        ]
        source = expanded(textwrap.dedent(source).strip("\n"), self.pieces, as_source=True)
        source = _CITE_RE.sub("", source)
        fence = fence_for(source)
        folded = Held(
            "<details>\n<summary>Interactive part (source)</summary>\n\n"
            f"{fence}jsx\n{source}\n{fence}\n\n</details>"
        )
        return "\n\n" + "\n\n".join([self.pieces.hold(folded), *after]) + "\n\n"

    def _children(self, node: _Node, *, apart: bool = False) -> str:
        """What is inside ``node``. With ``apart``, each styled piece is a paragraph."""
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
            if block or (child.name == "math" and text.startswith("$$")):
                out.append(f"\n\n{text}\n\n")
                line_is_empty = True
                begin = ""
                continue
            begin = _beginning(begin, text)
            if text:
                if out and out[-1][-1:] == "*" and text[0] == "*":
                    text = " " + text
                out.append(text)
                line_is_empty = False
            elif out and self._closes_gap(node.children, index):
                out[-1] = out[-1].rstrip(" \t")
        return "".join(out)

    @staticmethod
    def _closes_gap(children: list[_Node | str], index: int) -> bool:
        """Whether the space before something that was left out isn't needed anymore."""
        after = children[index + 1] if index + 1 < len(children) else " "
        return isinstance(after, str) and (not after or after[0].isspace() or after[0] in ".,;:!?)")

    @staticmethod
    def _ends_line(children: list[_Node | str]) -> list[bool]:
        """For each child, whether no loose text follows it on its line."""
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
        """How far the lines directly inside ``node`` are indented by the markup."""
        widths: list[int] = []
        for index, child in enumerate(node.children):
            if not isinstance(child, str):
                continue
            lines = child.split("\n")[1:]
            for number, line in enumerate(lines):
                before_tag = number == len(lines) - 1 and index < len(node.children) - 1
                if (line.strip() and not HELD_RE.fullmatch(line)) or before_tag:
                    widths.append(len(line) - len(line.lstrip(" \t")))
        return min(widths, default=0)

    def _node(self, node: _Node, *, block: bool) -> str:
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
            points = json_or_none(attributes.get("points", ""))
            names = (
                [as_str(as_dict(p).get("name")) for p in points]
                if (isinstance(points, list))
                else []
            )
            words = attributes.get("title") or ", ".join(n for n in names if n)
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
            return f"{leaf}\n\n{inside}"  # a caption
        return leaf or inside

    def _leaf(self, name: str, attributes: dict[str, str], inside: str, source: str) -> str:
        """A component that is described by its attributes."""
        if name == "Entity":
            value = attributes.get("value") or inside
            # A value looked up while the reply is shown isn't in the export.
            return attributes.get("category", "") if _LOOKUP_RE.fullmatch(value) else value
        if name == "Link":
            label = inside or escape_words(attributes.get("title", ""))
            address = attributes.get("url", "")
            url = address if address.startswith(_LINK_SCHEMES) else clean_url(address)
            if not url:
                return label or escape_words(address)
            return f"[{label or escape_words(url)}]({link_url(url)})"
        if name == "math":
            value = attributes.get("value", "").removeprefix("String.raw").strip("`")
            if not value:
                return ""
            # Inline math can start with a digit. The renderer would take a dollar sign
            # before one for money, so it gets the marks that it turns into dollar signs.
            is_block = attributes.get("block", "false") != "false"
            return f"$${value}$$" if is_block else rf"\({value}\)"
        if name in _PICTURES:
            query = attributes.get("query", "")
            parsed = json_or_none(query) if query.startswith("[") else query
            queries = [q for q in (parsed if isinstance(parsed, list) else [parsed]) if q]
            title = "; ".join(" ".join(q.split()) for q in queries if isinstance(q, str))
            several = name == "AsyncImageGroup"
            what = _SEVERAL_PICTURES if several else "A picture from the web was"
            words = f"*({what} here{': ' if title else ''}{escape_words(title)}.)*"
            # The title is also the name of a file, so nothing may be left set aside in it.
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
        meta = as_dict(chart.get("meta"))
        title, footer = meta.get("title"), meta.get("footer")
        above = f"**{escape_words(title)}**\n\n" if isinstance(title, str) and title else ""
        below = f"\n\n*{escape_words(footer)}*" if isinstance(footer, str) and footer else ""
        return above + table + below

    def _styled(self, node: _Node, *, block: bool) -> str:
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
        """Side by side becomes one line if it is short, a list if it is a grid."""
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
        return sum(map(shown_length, items)) <= _SHORT and not any(
            "\n" in item or HELD_RE.search(item) or re.match(r"[-+*>|#] |\||---|\d+[.)] ", item)
            for item in items
        )

    def _list(self, node: _Node) -> str:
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
        self.below = []
        width = 1 + max(column for row in rows for column in row)
        cells = [
            [self._cell(row[i]) if i in row else "" for i in range(1 + max(row, default=-1))]
            for row in rows
        ]
        below, self.below = self.below, None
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
        """The cells of each row, and what is in the table but in no cell."""
        cells = [c for c in node.children if isinstance(c, _Node) and c.name == "table-cell"]
        if node.name == "table-row" and not cells:
            rows.append([node])  # one cell, so that its words aren't lost
            return
        if cells:
            rows.append(cells)
        for child in node.children:
            if isinstance(child, str) or child.name not in _TABLE:
                loose.append(child)
            elif child.name != "table-cell":
                self._collect_rows(child, rows, loose)

    def _cell(self, node: _Node) -> str:
        """One line for a table. What needs more goes below it, and is mentioned here."""

        def moved(match: re.Match[str]) -> str:
            if self.below is not None:
                self.below.append(match[0])
            is_code = isinstance(self.pieces.held[int(match[1])].piece, str)
            return "*(code below)*" if is_code else "*(drawing below)*"

        text = HELD_RE.sub(moved, self._children(node))
        lines = [line.strip() for line in text.split("\n") if line.strip()]
        text = HELD_INLINE_RE.sub(
            lambda m: str(self.pieces.held[int(m[1])].piece).strip().replace("\n", "<br>"),
            "<br>".join(lines),
        )
        self.pieces.in_table(text)
        return pipes_escaped(text)


def _placed(rows: list[list[_Node]]) -> list[dict[int, _Node]] | None:
    """The cells of each row by their column, or None if that can't be known.

    A cell can span columns and rows. Markdown has no such cells: its words go in the first
    place, and the others stay empty, so that every other cell is in its own column.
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
                reaching |= dict.fromkeys(range(column, column + min(across, _MAX_COLUMNS)), down)
            column += across
            if (across > 1 or taken) and column > _MAX_COLUMNS and cell is not row[-1]:
                return None
        placed.append(cells)
        taken = {c: n - 1 for c, n in taken.items() if n > 1}
        taken |= {c: n - 1 for c, n in reaching.items() if n > 1}
    return placed


def _span(cell: _Node, name: str) -> int | None:
    value = next((v for k, v in cell.attributes.items() if k.lower() == name), "1").strip()
    return int(value) if re.fullmatch(r"[1-9]\d{0,3}", value) else None


def _tidy(text: str) -> str:
    """The text with one blank line at most between two others."""
    out: list[str] = []
    for line in text.split("\n"):
        if line.strip():
            out.append(line)
        elif out and out[-1]:
            out.append("")
    return "\n".join(out).strip("\n")
