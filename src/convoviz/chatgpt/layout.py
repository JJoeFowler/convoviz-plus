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

import orjson

from convoviz.chatgpt.citations import chart_table, clean_url
from convoviz.chatgpt.drawings import split_drawings
from convoviz.chatgpt.textfix import Directive, draft_label
from convoviz.markdown import escape_inline, fence_for, link_url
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
_ATTRIBUTE_RE = re.compile(r"([A-Za-z_][\w-]*)\s*(=?)\s*")
_COMPUTED_RE = re.compile(r"\{(?:#(?:each|if|key|await)|@(?:body|const|render|html))\s")
_EXPRESSION_RE = re.compile(r"[=>\s]\{\s*[A-Za-z_(!][^{}]*\}|=>")
_INLINE_CODE_RE = re.compile(r"(?<!`)(`+)(?!`)[^\n]*?(?<!`)\1(?!`)")
_LOOKUP_RE = re.compile(r"turn\d+\w+\.\w+")
_PICTURE_NOTE_RE = re.compile(
    r"\*\((?:A picture|(Pictures)) from the web (?:was|were) here(?:: ([^\n]*?))?\.\)\*"
)
_SEVERAL_PICTURES = "Pictures from the web were"
_CITE_RE = re.compile(re.escape(CITE_OPEN) + r"[\d,]*" + re.escape(CITE_CLOSE))

# What owns the text up to its end, so that nothing in it is markup of the reply.
_CODE_RE = re.compile(
    r"^(?P<indent>[ \t]*(?:(?:[-*+]|\d{1,9}[.)])[ \t]+|>[ \t]*)*)"
    r"(?P<fence>`{3,}|~{3,})(?P<info>[^\n]*)$"
    r"|(?P<ticks>`+)"
    r"|<(?P<tag>CodeBlock|WritingBlock)(?=[\s/>])",
    re.MULTILINE,
)

# Stand for a piece that is already done. ChatGPT's own markers use this range too, and
# none is left in the text by now.
_HOLD_OPEN, _HOLD_CLOSE = "\ue2f0", "\ue2f1"
_HELD_RE = re.compile(rf"{_HOLD_OPEN}(\d+){_HOLD_CLOSE}")
# What may come before a code block on its line: the marks of the lists and quotes it's in.
_LIST_MARKS_RE = re.compile(r"[ \t]*(?:(?:[-*+]|\d{1,9}[.)])[ \t]+|>[ \t]*)*")

# Deeper nesting than any reply has is flattened instead of followed.
_MAX_DEPTH = 60
# Tags that never close make each look at the rest of the text; after this many, stop.
_MAX_UNCLOSED = 20
# Longest row or grid item that still reads well on one line.
_SHORT = 100


@dataclass(frozen=True, slots=True)
class _Held:
    """A piece that is already done, and how far its lines were indented."""

    piece: str | DrawingBlock | Directive
    indent: int = 0
    is_fence: bool = False


@dataclass(slots=True)
class _Node:
    """A component, or the whole reply, whose name is empty."""

    name: str
    attributes: dict[str, str] = field(default_factory=dict)
    children: list[_Node | str] = field(default_factory=list)
    start: int = 0
    opened: int = 0
    end: int = 0


def split_layout(text: str) -> list[str | DrawingBlock | Directive]:
    """Split a reply's text into drawings, drafts and the text around them, as Markdown."""
    if "<" not in text:
        return [text]

    held: list[_Held] = []
    original = text
    text = _hold_code(_HELD_RE.sub("", text), held)
    out: list[str] = []
    for part in split_drawings(text):
        if isinstance(part, DrawingBlock):
            source = _expanded(part.source, held)
            held.append(_Held(replace(part, source=source)))
            out.append(f"\n\n{_marker(held)}\n\n")
        else:
            out.append(part)
    if _MARKUP_RE.search("".join(p for p in out if not _HELD_RE.fullmatch(p.strip()))):
        text = _Writer("".join(out), held).write()
    elif any(not h.is_fence for h in held):
        text = "".join(out)
    else:
        return [original]
    return _split_held(text, held)


def _unescaped(text: str) -> str:
    return re.sub(r"\\([^\w\s])", r"\1", text)


def _noted_picture(key: str, match: re.Match[str]) -> WebPicture:
    return WebPicture(key, _unescaped(match[2] or ""), several=match[1] is not None)


def layout_pictures(text: str, key: str) -> tuple[PictureGroup, ...]:
    """The web pictures that ``split_layout`` left a note about. ``key`` tells them apart."""
    return tuple(
        PictureGroup(match[0], (_noted_picture(f"{key}-{index}", match),))
        for index, match in enumerate(_PICTURE_NOTE_RE.finditer(text))
    )


def _marker(held: list[_Held]) -> str:
    return f"{_HOLD_OPEN}{len(held) - 1}{_HOLD_CLOSE}"


def _split_held(text: str, held: list[_Held]) -> list[str | DrawingBlock | Directive]:
    out: list[str | DrawingBlock | Directive] = []
    prose: list[str] = []
    position = 0
    for match in _HELD_RE.finditer(text):
        prose.append(text[position : match.start()])
        position = match.end()
        this = held[int(match[1])]
        if isinstance(this.piece, str):
            # Its first line stands where the marker is, and the others go below it.
            line = text[text.rfind("\n", 0, match.start()) + 1 : match.start()]
            column = len(line) if _LIST_MARKS_RE.fullmatch(line) else 0
            prose.append(_shifted(this.piece, column - this.indent))
        else:
            out += ["".join(prose), this.piece]
            prose = []
    out.append("".join(prose) + text[position:])
    return out


def _expanded(text: str, held: list[_Held]) -> str:
    """The text with its code back in it, without drawings and drafts."""
    return "".join(piece for piece in _split_held(text, held) if isinstance(piece, str))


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


# --------------------------------------------------------------------------- code


def _hold_code(text: str, held: list[_Held]) -> str:
    """Set code blocks and drafts aside. Whichever starts first owns all up to its end."""
    out: list[str] = []
    copied = position = 0
    endless = 0
    unclosed: set[str] = set()
    while match := _CODE_RE.search(text, position):
        position = match.end()
        if match["fence"] and not (match["fence"][0] == "`" and "`" in match["info"]):
            fence = match["fence"]
            # One indented by four more is part of the code.
            deepest = len(match["indent"]) + 3
            closing = re.compile(
                rf"^[ \t>]{{0,{deepest}}}{re.escape(fence)}{re.escape(fence[0])}*[ \t]*$",
                re.MULTILINE,
            ).search(text, match.end())
            position = closing.end() if closing else len(text)
            code = text[match.start("fence") : position]
            if closing is None:
                below = re.sub(r"[^>\s]", " ", match["indent"])
                code = f"{code.rstrip()}\n{below}{fence}"
            held.append(_Held(code, len(match["indent"]), is_fence=True))
            out += [text[copied : match.start("fence")], _marker(held)]
            copied = position
        elif tag := match["tag"]:
            if tag in unclosed or endless >= _MAX_UNCLOSED:
                continue
            opened = _tag_end(text, match.end())
            if opened is None:
                endless += 1
                continue
            inner = text[match.end() : opened - 1]
            attributes = _attributes(inner.rstrip().removesuffix("/"))
            end = opened
            body = attributes.get("code", "")
            if not inner.rstrip().endswith("/"):
                closing = re.compile(rf"</{tag}\s*>").search(text, opened)
                if closing is None:
                    unclosed.add(tag)  # nothing says where it ends: only the tag goes
                body, end = (
                    (text[opened : closing.start()], closing.end()) if closing else ("", end)
                )
            out.append(text[copied : match.start()])
            copied = position = end
            if body.strip():
                held.append(
                    _Held(
                        _code(attributes, body) if tag == "CodeBlock" else _draft(attributes, body)
                    )
                )
                out.append(f"\n\n{_marker(held)}\n\n")
        else:
            # Inline code, up to the end of its paragraph. Nothing in it is a component.
            ticks = match["ticks"] or match["fence"]
            start = match.end("ticks") if match["ticks"] else match.end("fence")
            position = _inline_code_end(text, ticks, start)
    out.append(text[copied:])
    return "".join(out)


def _inline_code_end(text: str, ticks: str, start: int) -> int:
    """Just past the inline code that starts here, or past the backticks if none does."""
    paragraph = text.find("\n\n", start)
    limit = len(text) if paragraph < 0 else paragraph
    closing = re.compile(rf"(?<!`){ticks}(?!`)").search(text, start, limit)
    return closing.end() if closing else start


def _code(attributes: dict[str, str], body: str) -> str:
    language = attributes.get("language", "")
    language = language if re.fullmatch(r"[\w+#.-]*", language) else ""
    code = body.replace("\r\n", "\n").removeprefix("\n").rstrip()
    fence = fence_for(code)
    return f"{fence}{language}\n{code}\n{fence}"


def _draft(attributes: dict[str, str], body: str) -> Directive:
    parts = split_layout(textwrap.dedent(body).strip("\n"))
    text = "\n\n".join(
        part if isinstance(part, str) else part.body if isinstance(part, Directive) else part.source
        for part in parts
        if part
    )
    title = attributes.get("subject") or attributes.get("title") or ""
    return Directive(draft_label(attributes.get("variant", "")), title, text.strip("\n"))


# --------------------------------------------------------------------------- reading


def _balanced(text: str, start: int) -> int | None:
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


def _tag_end(text: str, position: int) -> int | None:
    """Just past the ``>`` of the tag whose attributes start at ``position``."""
    while position < len(text):
        char = text[position]
        if char == ">":
            return position + 1
        if char == '"' or (char == "'" and text[position - 1] == "="):
            position = _string_end(text, position)
        elif char == "{":
            end = _balanced(text, position)
            if end is None:
                return None
            position = end
        else:
            position += 1
    return None


def _attributes(source: str) -> dict[str, str]:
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
            position = _balanced(source, start) or len(source)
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
    decoded = _json(value) if value[0] == '"' else None
    return decoded if isinstance(decoded, str) else value[1:-1]


def _json(value: str) -> Any:
    try:
        return orjson.loads(value)
    except orjson.JSONDecodeError:
        return None


class _Writer:
    """Reads one reply into a tree, and writes the tree as Markdown."""

    def __init__(self, text: str, held: list[_Held]) -> None:
        self.source = text
        self.held = held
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
        position = shown = 0
        unclosed = 0
        while match := _NEXT_RE.search(text, position):
            at = match.start()
            if match[0][0] == "`":
                position = _inline_code_end(text, match[0], match.end())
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
            end = _tag_end(text, name.end())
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
            node = _Node(name[1], _attributes(inner.rstrip().removesuffix("/")), [], at, end, end)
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
            return _balanced(self.source, start) if declaration else None
        depth = 0
        for tag in re.compile(rf"\{{([#/]){opening[1]}\b").finditer(self.source, start):
            depth += 1 if tag[1] == "#" else -1
            if not depth:
                return _balanced(self.source, tag.start())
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
        inside = _HELD_RE.findall(source)
        after = [n for n in inside if not isinstance(self.held[int(n)].piece, str)]
        source = _expanded(textwrap.dedent(source).strip("\n"), self.held)
        source = _CITE_RE.sub("", source)
        fence = fence_for(source)
        self.held.append(
            _Held(
                "<details>\n<summary>Interactive part (source)</summary>\n\n"
                f"{fence}jsx\n{source}\n{fence}\n\n</details>"
            )
        )
        numbers = [str(len(self.held) - 1), *after]
        return "\n\n" + "\n\n".join(f"{_HOLD_OPEN}{n}{_HOLD_CLOSE}" for n in numbers) + "\n\n"

    def _children(self, node: _Node, *, apart: bool = False) -> str:
        """What is inside ``node``. With ``apart``, each styled piece is a paragraph."""
        indent = self._indent(node) if node.name else 0
        unindent = re.compile(rf"\n[ \t]{{0,{indent}}}")
        ends_line = self._ends_line(node.children)
        out: list[str] = []
        line_is_empty = True
        for index, child in enumerate(node.children):
            if isinstance(child, str):
                text = unindent.sub("\n", child) if indent else child
                if out and out[-1][-1:] == "*" and text[:1].isalnum():
                    text = " " + text  # or Markdown wouldn't end the emphasis there
                out.append(text)
                line = text.rpartition("\n")[2]
                line_is_empty = not line.strip() and ("\n" in text or line_is_empty)
                continue
            alone = line_is_empty and ends_line[index]
            block = child.name in _BLOCKS or (child.name in _STYLED and (alone or apart))
            text = self._node(child, block=block)
            if block or (child.name == "math" and text.startswith("$$")):
                out.append(f"\n\n{text}\n\n")
                line_is_empty = True
                continue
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
                if (line.strip() and not _HELD_RE.fullmatch(line)) or before_tag:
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
            points = _json(attributes.get("points", ""))
            names = (
                [as_str(as_dict(p).get("name")) for p in points]
                if (isinstance(points, list))
                else []
            )
            words = attributes.get("title") or ", ".join(n for n in names if n)
            note = f"*(A {_WIDGETS[name]} was here{': ' if words else ''}{escape_inline(words)}.)*"
            return "\n\n".join(filter(None, [note, self._children(node).strip()]))
        if name == "divider":
            return "---"
        if name == "escape":
            return self._children(node)
        if name == "math" and "value" not in attributes:
            return self.source[node.start : node.end]  # MathML, or about it
        inside = self._children(node).strip()
        leaf = self._leaf(name, attributes, inside)
        if inside and name in ("AsyncImage", "AsyncImageGroup", "Chart"):
            return f"{leaf}\n\n{inside}"  # a caption
        return leaf or inside

    def _leaf(self, name: str, attributes: dict[str, str], inside: str) -> str:
        """A component that is described by its attributes."""
        if name == "Entity":
            value = attributes.get("value") or inside
            # A value looked up while the reply is shown isn't in the export.
            return attributes.get("category", "") if _LOOKUP_RE.fullmatch(value) else value
        if name == "Link":
            label = inside or escape_inline(attributes.get("title", ""))
            address = attributes.get("url", "")
            url = address if address.startswith(_LINK_SCHEMES) else clean_url(address)
            if not url:
                return label or escape_inline(address)
            return f"[{label or escape_inline(url)}]({link_url(url)})"
        if name == "math":
            value = attributes.get("value", "").removeprefix("String.raw").strip("`")
            mark = "$$" if attributes.get("block", "false") != "false" else "$"
            return f"{mark}{value}{mark}" if value else ""
        if name in ("AsyncImage", "AsyncImageGroup"):
            query = attributes.get("query", "")
            parsed = _json(query) if query.startswith("[") else query
            queries = [q for q in (parsed if isinstance(parsed, list) else [parsed]) if q]
            words = "; ".join(escape_inline(q) for q in queries if isinstance(q, str))
            what = "A picture from the web was" if name == "AsyncImage" else _SEVERAL_PICTURES
            return f"*({what} here{': ' if words else ''}{words}.)*"
        if name == "Reddit":
            quotes = _json(attributes.get("quotes", ""))
            words = (
                [q.get("quote") for q in quotes if isinstance(q, dict)]
                if (isinstance(quotes, list))
                else []
            )
            return "\n\n".join("> " + " ".join(w.split()) for w in words if isinstance(w, str))
        if name == "Chart":
            chart = _json(attributes.get("content", ""))
            if table := chart_table(chart).strip():
                return self._with_words(chart, table)
            return "*(A chart was here.)*"
        return ""

    @staticmethod
    def _with_words(chart: dict[str, Any], table: str) -> str:
        meta = as_dict(chart.get("meta"))
        title, footer = meta.get("title"), meta.get("footer")
        above = f"**{escape_inline(title)}**\n\n" if isinstance(title, str) and title else ""
        below = f"\n\n*{escape_inline(footer)}*" if isinstance(footer, str) and footer else ""
        return above + table + below

    def _styled(self, node: _Node, *, block: bool) -> str:
        text = self._children(node).strip() or escape_inline(node.attributes.get("label", ""))
        if not text:
            return ""
        if node.name == "checkbox":
            return f"☑ {text}" if node.attributes.get("checked") in ("", "true") else f"☐ {text}"
        mark = _STYLED[node.name]
        if node.name == "text" and node.attributes.get("weight") in ("medium", "semibold", "bold"):
            mark = "**"
        if not (block or mark == "**") or "\n" in text or "*" in text or _HELD_RE.search(text):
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
        return sum(map(len, items)) <= _SHORT and not any(
            "\n" in item or _HELD_RE.search(item) or re.match(r"[-+*>|#] |\||---|\d+[.)] ", item)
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
        rows: list[list[_Node]] = []
        loose: list[_Node | str] = []
        self._collect_rows(node, rows, loose)
        if not rows:
            return self._children(node).strip()
        self.below = []
        cells = [[self._cell(cell) for cell in row] for row in rows]
        below, self.below = self.below, None
        width = max(map(len, cells))
        ends = [
            any(len(row) > i and row[i].attributes.get("align") in ("end", "right") for row in rows)
            for i in range(width)
        ]
        # A blank first corner means that the row names the columns. Otherwise there is
        # no header, and Markdown needs an empty one.
        named = any(isinstance(c, _Node) and c.name == "table-header" for c in node.children)
        has_header = named or (len(cells) > 1 and width > 1 and not cells[0][0])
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
            is_code = isinstance(self.held[int(match[1])].piece, str)
            return "*(code below)*" if is_code else "*(drawing below)*"

        text = _HELD_RE.sub(moved, self._children(node))
        lines = [line.strip() for line in text.split("\n") if line.strip()]
        return "<br>".join(lines).replace("|", "\\|")


def _tidy(text: str) -> str:
    """The text with one blank line at most between two others."""
    out: list[str] = []
    for line in text.split("\n"):
        if line.strip():
            out.append(line)
        elif out and out[-1]:
            out.append("")
    return "\n".join(out).strip("\n")
