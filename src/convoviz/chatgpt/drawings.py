"""Drawings in ChatGPT's interactive replies.

An interactive reply can hold ``<svg>`` drawings in its markup, written as JSX with
Svelte-style blocks (``{#each …}``, ``cx={x}``), often followed by a ``<caption>``. The
page draws them, but ``fallbackMarkdown`` usually leaves them out. Here they are found
in the markup and put back where they were; ``genui-svg-render`` turns each one into
plain SVG.

The markup is written by a model, so the result is untrusted. A drawing is saved as an
``.svg`` only when opening it can't run a script or load anything, and drawing it can't
take a browser forever (:func:`_is_safe`). Any other one is kept as its source.
"""

from __future__ import annotations

import functools
import math
import re
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass
from xml.etree import ElementTree as ET

from genui_svg_render import ExprError, genui_svg_to_svg

from convoviz.markdown import split_fenced
from convoviz.model import DrawingBlock, strip_citations

# Inline code, which ends with its paragraph, a component that shows its text as it is, or
# the start of a drawing. A bare <svg> is someone writing about the tag: a drawing always
# says at least how large it is.
_CODE_OR_SVG_RE = re.compile(
    r"(?<!`)(?P<ticks>`+)(?!`)(?:[^\n]|\n(?![ \t]*\n))+?(?<!`)(?P=ticks)(?!`)"
    r"|<(?P<literal>CodeBlock|escape)(?=[\s/>])"
    r"|<svg(?=\s+[\w:-]+\s*=)"
)
# What matters inside a drawing: where it could end, and what could hide that.
_INSIDE_RE = re.compile(r"<!--|<!\[CDATA\[|</svg\s*>|<[A-Za-z][\w:-]*|\{")
# Something to draw: an element, or an expression that may make some.
_CONTENT_RE = re.compile(r"<[A-Za-z]|\{")
# A caption that never closes ends at the next one, or at the next drawing.
_CAPTION_RE = re.compile(
    r"\s*<caption\b[^<>]*(?<!/)>((?:[^<]|<(?!/?caption\b|svg\b))*+)</caption\s*>"
)
_TAG_RE = re.compile(r"</?[A-Za-z][^<>]*>")
_ESCAPE_TAG_RE = re.compile(r"</?escape>")


@dataclass(frozen=True, slots=True)
class _Found:
    """One drawing in a reply: where it and its caption are, and what they say."""

    start: int
    end: int
    source: str
    caption: str

    @property
    def markup(self) -> str:
        """The drawing and its caption, as a reply writes them."""
        return self.source + (f"\n<caption>{self.caption}</caption>" if self.caption else "")


def split_drawings(text: str) -> list[str | DrawingBlock]:
    """Split a reply's text into its drawings and the text around them, in order."""
    out: list[str | DrawingBlock] = []
    position = 0
    for found in _find(text):
        out.append(text[position : found.start])
        source = strip_citations(found.source)
        out.append(DrawingBlock(source, _to_svg(source), strip_citations(found.caption)))
        position = found.end
    out.append(text[position:])
    return out


def add_missing_drawings(markup: str, fallback: str) -> str:
    """Add the drawings of ``markup`` that its Markdown version leaves out.

    Each goes after the paragraph that came before it, found by its last line that is in
    the Markdown too. A drawing with no such line goes at the end, so none is lost.
    """
    drawings = _find(markup)
    if not drawings:
        return fallback
    # Where each line of the Markdown ends, by its letters and digits: the markup may
    # write the rest of it, such as bold, in another way.
    line_ends: dict[str, list[int]] = {}
    offset = 0
    for line in fallback.splitlines(keepends=True):
        offset += len(line)
        line_ends.setdefault(_letters(_ESCAPE_TAG_RE.sub("", line)), []).append(offset)
    kept: dict[str, list[int]] = {}
    for found in _find(fallback):
        kept.setdefault(_letters(found.source), []).append(found.end)
    fences = _fences(fallback)

    missing: list[tuple[int, str]] = []
    # How far the Markdown has been matched, and where a drawing goes that directly
    # follows another one. That place can be before the end of the matched line, so it
    # can't tell which of two equal lines was already used.
    cursor = place = previous_end = 0
    for found in drawings:
        between = markup[previous_end : found.start]
        previous_end = found.end
        if ends := kept.get(_letters(found.source)):
            cursor = place = max(cursor, ends.pop(0))
            continue
        lines = [key for key in _line_keys(between) if key]
        if lines:
            place = len(fallback)
            for key in reversed(lines):
                ends = line_ends.get(key, [])
                index = bisect_right(ends, cursor)
                if index < len(ends):
                    cursor = ends[index]
                    place = _paragraph_end(fallback, cursor, fences)
                    break
        missing.append((place, found.markup))

    out: list[str] = []
    written = 0
    for at, drawing in sorted(missing, key=lambda item: item[0]):
        out += [fallback[written:at], "\n\n", drawing, "\n\n"]
        written = at
    out.append(fallback[written:])
    return "".join(out).strip("\n") if missing else fallback


def _letters(text: str) -> str:
    return "".join(char for char in text if char.isalnum())


def _line_keys(markup: str) -> list[str]:
    """The letters of each line, and of each piece of a line that has tags in it."""
    keys: list[str] = []
    for line in markup.splitlines():
        pieces = _TAG_RE.split(line)
        if len(pieces) > 1:
            keys += [_letters(piece) for piece in pieces]
        words = _letters("".join(pieces))
        if words and len(pieces) > 1:
            keys.append(_letters(line))  # the words may be about a tag
        keys.append(words)
    return keys


def _paragraph_end(text: str, position: int, fences: list[tuple[int, int]]) -> int:
    """Where the paragraph or code block ends that has a line ending at ``position``."""
    blank = text.find("\n\n", position - 1)
    end = len(text) if blank < 0 else blank
    fence = bisect_right(fences, (end, 0)) - 1
    return max(end, fences[fence][1]) if fence >= 0 else end


# --------------------------------------------------------------------------- finding


def _fences(text: str) -> list[tuple[int, int]]:
    """Where each fenced code block starts and ends."""
    fences: list[tuple[int, int]] = []
    offset = 0
    for is_code, chunk in split_fenced(text):
        if is_code:
            fences.append((offset, offset + len(chunk)))
        offset += len(chunk)
    return fences


def _find(text: str) -> list[_Found]:
    """Every complete top-level drawing in ``text``, outside code."""
    if "<svg" not in text:
        return []
    fences = _fences(text)
    found: list[_Found] = []
    position = 0
    ends = DrawingEnds(text)
    unclosed: set[str] = set()
    while match := _CODE_OR_SVG_RE.search(text, position):
        fence = bisect_right(fences, match.start(), key=lambda f: f[0]) - 1
        if fence >= 0 and match.start() < fences[fence][1]:
            position = fences[fence][1]
            continue
        if match["ticks"]:
            position = match.end()
            continue
        if name := match["literal"]:
            # A drawing in here is an example of the code, not one that the reply shows.
            position = match.end()
            closing = (
                None if name in unclosed else re.compile(rf"</{name}\s*>").search(text, position)
            )
            if closing is None:
                unclosed.add(name)
            else:
                position = closing.end()
            continue
        start = match.start()
        end = ends.after(start)
        if end is None:
            break  # cut off mid-drawing: nothing after it can be told apart
        if text[end - 2] != "/" and not _CONTENT_RE.search(text, start + 1, end):
            position = end  # nothing in it to draw: words between two tags
            continue
        caption = _CAPTION_RE.match(text, end)
        words = " ".join(_TAG_RE.sub(" ", caption[1]).split()) if caption else ""
        position = caption.end() if caption else end
        found.append(_Found(start, position, text[start:end], words))
    return found


class DrawingEnds:
    """Where the drawings of one text end. Reads no part of it over and over."""

    def __init__(self, text: str) -> None:
        self._text = text
        self._braces = True
        self._cut_off = False

    def after(self, start: int) -> int | None:
        """Just past the drawing at ``start``, or None if it or an earlier one never ends."""
        if self._cut_off:
            return None
        end = _drawing_end(self._text, start) if self._braces else None
        if end is None:
            # Without expressions when one never closes, such as a lone brace in its text.
            # That took reading to the end of the text, so it is tried only once.
            self._braces = False
            end = _drawing_end(self._text, start, braces=False)
        self._cut_off = end is None
        return end


def _drawing_end(text: str, start: int, *, braces: bool = True) -> int | None:
    """Just past the ``</svg>`` that closes the drawing at ``start``."""
    depth = 0
    position = start
    while match := _INSIDE_RE.search(text, position):
        piece = match.group()
        if piece.startswith("</"):
            depth -= 1
            position = match.end()
        elif piece in ("<!--", "<![CDATA["):
            close = "-->" if piece == "<!--" else "]]>"
            end = text.find(close, match.end())
            if end < 0:
                return None
            position = end + len(close)
        elif piece == "{" and not braces:
            position = match.end()
        else:
            if piece == "{":
                end = _brace_end(text, match.start())
            else:
                end = _tag_end(text, match.end(), braces=braces)
            if end is None:
                return None
            position = end
            if piece == "<svg" and text[end - 2] != "/":
                depth += 1
        if depth == 0:
            return position
    return None


def _tag_end(text: str, position: int, *, braces: bool) -> int | None:
    """Just past the ``>`` of the tag whose name ends at ``position``."""
    while position < len(text):
        char = text[position]
        if char == ">":
            return position + 1
        if char in "\"'":
            close = text.find(char, position + 1)
            if close < 0:
                return None
            position = close + 1
        elif char == "{" and braces:
            end = _brace_end(text, position)
            if end is None:
                return None
            position = end
        else:
            position += 1
    return None


def _brace_end(text: str, position: int) -> int | None:
    """Just past the ``}`` that closes the ``{`` at ``position``.

    ``stack`` holds what is open: braces, and template literals, whose ``${…}`` can hold
    more of both.
    """
    stack: list[str] = []
    while position < len(text):
        char = text[position]
        if stack and stack[-1] == "`":
            if char == "\\":
                position += 1
            elif char == "`":
                stack.pop()
            elif text.startswith("${", position):
                stack.append("{")
                position += 1
        elif char in "\"'":
            position += 1
            while position < len(text) and text[position] != char:
                position += 2 if text[position] == "\\" else 1
        elif text.startswith("/*", position):
            end = text.find("*/", position + 2)
            if end < 0:
                return None
            position = end + 1
        elif text.startswith("//", position):
            while position < len(text) and text[position] not in "\n\r\u2028\u2029":
                position += 1
        elif char in "`{":
            stack.append(char)
        elif char == "}":
            stack.pop()
            if not stack:
                return position + 1
        position += 1
    return None


# --------------------------------------------------------------------------- converting


def _to_svg(source: str) -> str | None:
    """The drawing as SVG on a white background, or None when it must stay source."""
    try:
        svg = genui_svg_to_svg(source)
    except ExprError:
        return None
    # A document type's entities can grow without limit, and an instruction can load.
    if not svg.startswith("<svg") or "<!DOCTYPE" in svg or "<!ENTITY" in svg or "<?" in svg:
        return None
    if len(svg) > _MAX_LENGTH:
        return None
    try:
        root = ET.fromstring(svg)  # noqa: S314 - no document type, so no entities
        if not _is_safe(root) or _drawn(root) > _MAX_DRAWN:
            return None
    except (ET.ParseError, RecursionError):
        return None
    # Its text is dark, for a white page: a note in a dark theme would hide it.
    style = root.get("style")
    if style is None:
        return svg.replace("<svg", '<svg style="background:#ffffff"', 1)
    if "background" in style:
        return svg
    return _ROOT_STYLE_RE.sub(r"\1background:#ffffff;", svg, count=1)


_ROOT_STYLE_RE = re.compile(r"""^(<svg(?:[^"'>]|"[^"]*"|'[^']*')*?\sstyle\s*=\s*["'])""")

_SVG = "{http://www.w3.org/2000/svg}"
_XLINK_HREF = "{http://www.w3.org/1999/xlink}href"
_XML = "{http://www.w3.org/XML/1998/namespace}"

# Every element a drawing may use. Missing on purpose: script, foreignObject, feImage,
# and what only other kinds of document have. Also image: a few bytes of a picture can
# unpack to gigabytes, or to an animation, and ChatGPT draws with shapes.
_ELEMENTS = frozenset(
    _SVG + name
    for name in (  # noqa: SIM905 - a list would take a line for each
        "a animate animateMotion animateTransform circle clipPath defs desc ellipse filter g"
        " line linearGradient marker mask metadata mpath path pattern polygon polyline"
        " radialGradient rect set stop style svg switch symbol text textPath title tspan use"
        " view feBlend feColorMatrix feComponentTransfer feComposite feConvolveMatrix"
        " feDiffuseLighting feDisplacementMap feDistantLight feDropShadow feFlood feFuncA"
        " feFuncB feFuncG feFuncR feGaussianBlur feMerge feMergeNode feMorphology feOffset"
        " fePointLight feSpecularLighting feSpotLight feTile feTurbulence"
    ).split()
)
# The attributes an animation may change: never a link, a style or a handler.
_ANIMATED = frozenset(
    (  # noqa: SIM905 - a list would take a line for each
        "cx cy d display dx dy fill fill-opacity font-size fx fy gradientTransform height offset"
        " opacity patternTransform points r rotate rx ry startOffset stdDeviation stop-color"
        " stop-opacity stroke stroke-dasharray stroke-dashoffset stroke-linecap stroke-linejoin"
        " stroke-opacity stroke-width transform viewBox"
        " visibility width x x1 x2 y y1 y2"
    ).split()
)
# What a browser skips before an address. Python's own idea of a space is wider: with a
# no-break space before it, "#a" is a file beside the drawing, not a part of the drawing.
_SPACES = " \t\n\r\f"
_LOADS_RE = re.compile(
    rf"\\|@import|image-set|\bsrc\(|url\([{_SPACES}]*+[\"']?+[{_SPACES}]*+(?!#)", re.IGNORECASE
)
# What a style could hide from the count below: variables, and lines drawn by a rule.
_HIDES_RE = re.compile(r"--|\b(?:path|shape)\(", re.IGNORECASE)
_REFERENCE_RE = re.compile(rf"url\([{_SPACES}]*+[\"']?+[{_SPACES}]*+#([^\"'()]*)", re.IGNORECASE)
# A reference written in any other way could mean something else to a browser.
_ID_RE = re.compile(r"[\w.:-]*")
_ANIMATION_VALUES = ("values", "from", "to", "by")


def _is_safe(root: ET.Element) -> bool:
    """Whether opening the SVG runs nothing, loads nothing, and hides nothing."""
    for element in root.iter():
        if element.tag not in _ELEMENTS:
            return False
        if element.tag == f"{_SVG}style" and (len(element) or not _is_plain_css(element.text)):
            return False
        for name, value in element.attrib.items():
            if name in ("href", _XLINK_HREF):
                link = value.strip(_SPACES)
                if not link.startswith("#") or not _ID_RE.fullmatch(link[1:]):
                    return False
                continue
            if name.startswith("aria-"):
                continue  # only ever read out
            if name.lower().startswith("on") or _LOADS_RE.search(value):
                return False
            if name == "style" and not _is_plain_css(value):
                return False
            references = _REFERENCE_RE.findall(value)
            if references and name in _ANIMATION_VALUES:
                return False
            if not all(_ID_RE.fullmatch(reference.strip(_SPACES)) for reference in references):
                return False
            if name.startswith(_XML) and name not in (f"{_XML}space", f"{_XML}lang"):
                return False
            if name == "attributeName" and value.strip(_SPACES) not in _ANIMATED:
                return False
    return True


def _is_plain_css(css: str | None) -> bool:
    css = css or ""
    return not (_LOADS_RE.search(css) or _HIDES_RE.search(css)) and all(
        _ID_RE.fullmatch(reference.strip(_SPACES)) for reference in _REFERENCE_RE.findall(css)
    )


# A few lines can stand for billions of shapes: ten copies of a group that holds ten
# copies of another, and so on. All these numbers were measured without a graphics card, on
# shapes that fill the screen: this many of them take a browser some ten seconds. Small ones
# take it far less. This only has to stop a drawing that would freeze it for minutes.
_MAX_DRAWN = 50_000
# How many shapes take a browser as long as one step of a filter: a blur looks at the
# neighbors of every pixel, and most others only at the pixel itself.
_BLUR_COST = 1_000
_COMPOSITE_COST = 200
_STEP_COST = 50
_BLURS = frozenset(
    _SVG + name
    for name in (  # noqa: SIM905 - a list would take a line for each
        "feConvolveMatrix feDiffuseLighting feDisplacementMap feDropShadow feGaussianBlur"
        " feMorphology feSpecularLighting feTurbulence"
    ).split()
)
_FILTERS_RE = re.compile(
    r"\b(?:(blur|drop-shadow)|brightness|contrast|grayscale|hue-rotate|invert|opacity|saturate"
    r"|sepia)\(",
    re.IGNORECASE,
)
# A group that is see-through or cut out as a whole is drawn apart first, then once more.
# So is anything that mixes its colors with what is behind it.
_LAYER_COST = 10
_LAYER_RE = re.compile(r"(?<![\w-])(?:opacity|mask|clip-path|isolation)\b", re.IGNORECASE)
_BLEND_RE = re.compile(r"\bmix-blend-mode\b", re.IGNORECASE)
# The steps of a filter whose own work grows with a number it is given.
_OCTAVES_RE = re.compile(r"\s*(\d+)\s*")
# This many points of a line, or letters, take a browser as long as one shape.
_POINTS_PER_SHAPE = 10
_DASHES_PER_SHAPE = 2
# Longer than any real drawing: those have some thousands of characters.
_MAX_LENGTH = 2_000_000
# At least one for each point of a line: every number and command of its path.
_POINT_RE = re.compile(r"\d*\.\d+|\d+|[A-Za-z]")
_GRADIENTS = (f"{_SVG}linearGradient", f"{_SVG}radialGradient")
_ANIMATIONS = tuple(
    _SVG + name for name in ("animate", "animateMotion", "animateTransform", "set", "mpath")
)


def _points(element: ET.Element) -> int:
    """The most points any one line that the element describes can have."""
    names = ("d", "points", *_ANIMATION_VALUES)
    return max(len(_POINT_RE.findall(element.get(name, ""))) for name in names)


def _letters_shown(element: ET.Element) -> int:
    """How many letters stand directly in the element, or between its children."""
    return len(element.text or "") + sum(len(child.tail or "") for child in element)


def _filter_cost(used: ET.Element) -> int:
    """How many shapes take a browser as long as the filter does.

    It stops at more than any drawing may have.
    """
    cost = 0
    for step in used.iter():
        if step is used:
            continue
        if step.tag == f"{_SVG}feComposite":
            cost += _COMPOSITE_COST
        else:
            cost += _BLUR_COST if step.tag in _BLURS else _STEP_COST
        if step.tag == f"{_SVG}feTurbulence":
            octaves = _OCTAVES_RE.fullmatch(step.get("numOctaves", ""))
            cost += _BLUR_COST * int(octaves[1][:9]) if octaves else 0
        elif step.tag == f"{_SVG}feConvolveMatrix":
            # It reads this many neighbors of every pixel.
            cost += _BLUR_COST * (len(_POINT_RE.findall(step.get("kernelMatrix", ""))) // 10)
        elif step.tag == f"{_SVG}feMorphology":
            cost += 4 * _BLUR_COST
        if cost > _MAX_DRAWN:
            break
    return cost


# ---- the dashes of dashed lines, each of which is drawn by itself

_NUMBER_RE = re.compile(r"((?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?)(%|[a-z]*)", re.IGNORECASE)
_PATH_NUMBER_RE = re.compile(r"(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?", re.IGNORECASE)
_DASHES_RE = re.compile(r"\bstroke-dasharray\s*:([^;}]*)", re.IGNORECASE)
_CSS_SIZE_RE = re.compile(r"(?<![\w-])(?:r|rx|ry|width|height)\s*:([^;}]*)", re.IGNORECASE)
_PATH_PART_RE = re.compile(r"([MLHVCSQTAZ])([^MLHVCSQTAZ]*)", re.IGNORECASE)
_SIGNED_NUMBER_RE = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?", re.IGNORECASE)
# The seven numbers of an arc. The fourth and the fifth are 0 or 1, and icons often have no
# space after them. Each number takes all the digits it can, as the rules of SVG say. So there
# is one way to read a long row of digits, not one for every place where it could be split.
_ARC_NUMBER = r"([+-]?(?:\d++(?:\.\d*+)?+|\.\d++)(?:e[+-]?\d++)?+)"
_ARC_RE = re.compile(
    r"[\s,]*+" + r"[\s,]*+".join([_ARC_NUMBER] * 3 + ["([01])"] * 2 + [_ARC_NUMBER] * 2),
    re.IGNORECASE,
)
# How many numbers each command of a path takes at a time.
_TAKES = {"M": 2, "L": 2, "T": 2, "H": 1, "V": 1, "S": 4, "Q": 4, "C": 6, "A": 7}
# At the most how long an outline is, for each of the lengths that describe it.
_AROUND = {"width": 2, "height": 2, "r": 7, "rx": 4, "ry": 4}
_LINES = tuple(
    _SVG + name for name in ("path", "line", "rect", "circle", "ellipse", "polyline", "polygon")
)
_PIXELS = {"in": 96, "cm": 38, "mm": 4, "pt": 2, "pc": 16, "em": 16, "rem": 16}


class _Dashes:
    """How many dashes the lines of a drawing can have."""

    def __init__(self, root: ET.Element, css: str) -> None:
        self.size = 0.0  # of the drawing, for lengths in percent
        styles = [css]
        dashes: list[str] = []
        for element in root.iter():
            self.size = max([self.size, *_numbers(element.get("viewBox", ""))])
            styles.append(element.get("style", ""))
            dashes.append(element.get("stroke-dasharray", ""))
            if element.get("attributeName", "").strip(_SPACES) == "stroke-dasharray":
                for name in _ANIMATION_VALUES:
                    dashes += element.get(name, "").split(";")
        self.size = self.size or 1_000
        dashes += (value for style in styles for value in _DASHES_RE.findall(style))
        lengths = [0.0 if "(" in value else self._length(value) for value in set(dashes) if value]
        computed = any("(" in value for value in dashes)
        # The shortest pattern of dashes and gaps, for all lines: a line may inherit it.
        self.shortest = 1e-9 if computed else min(filter(None, lengths), default=0.0)
        self.in_styles = 0.0
        if self.shortest:
            sizes = (size for style in styles for size in _CSS_SIZE_RE.findall(style))
            self.in_styles = 7 * sum(map(self._length, sizes))

    def _length(self, value: str) -> float:
        """All the lengths in ``value`` together."""
        total = 0.0
        for number, unit in _NUMBER_RE.findall(value):
            scale = self.size / 100 if unit == "%" else _PIXELS.get(unit.lower(), 1)
            total += float(number) * scale
        return total

    def of(self, element: ET.Element) -> int:
        """At least as many dashes as the line has."""
        if not self.shortest or element.tag not in _LINES + _ANIMATIONS:
            return 0
        if own := element.get("pathLength"):
            length = self._length(own)  # the dashes are measured in parts of this
        elif element.tag in _ANIMATIONS:
            values = ";".join(element.get(name, "") for name in _ANIMATION_VALUES).split(";")
            shapes = [value for value in values if value.strip(_SPACES)[:1] in ("M", "m")]
            length = max(map(_path_length, shapes), default=0) if shapes else 7 * self._most(values)
        else:
            length = self.in_styles + _path_length(element.get("d", ""))
            length += _path_length("M" + element.get("points", ""))
            for one, other in (("x1", "x2"), ("y1", "y2")):
                length += self._length(element.get(one, "")) + self._length(element.get(other, ""))
            for name, times in _AROUND.items():
                length += times * self._length(element.get(name, ""))
        dashes = length / self.shortest
        return int(min(dashes, 1e9)) if math.isfinite(dashes) else 10**9

    def _most(self, values: list[str]) -> float:
        return max(map(self._length, values), default=0)


def _arc_numbers(text: str) -> list[float] | None:
    """The numbers of the arcs in ``text``, or None if it has anything else."""
    numbers: list[float] = []
    position = 0
    while match := _ARC_RE.match(text, position):
        numbers += map(float, match.groups())
        position = match.end()
    return None if text[position:].strip(" \t\r\n\f,") else numbers


def _path_length(path: str) -> float:
    """At least the length of a path: a curve is never longer than the way by its handles.

    It has no end if an arc in it can't be read.
    """
    length = x = y = start_x = start_y = 0.0
    for command, text in _PATH_PART_RE.findall(path):
        kind = command.upper()
        if kind == "Z":
            length += abs(x - start_x) + abs(y - start_y)
            x, y = start_x, start_y
            continue
        if kind == "A":
            arcs = _arc_numbers(text)
            if arcs is None:
                return math.inf
            numbers = arcs
        else:
            numbers = [float(number) for number in _SIGNED_NUMBER_RE.findall(text)]
        takes = _TAKES[kind]
        for index in range(0, len(numbers) - takes + 1, takes):
            some = numbers[index : index + takes]
            from_x, from_y = (x, y) if command.islower() else (0.0, 0.0)
            if kind == "H":
                steps = [(from_x + some[0], y)]
            elif kind == "V":
                steps = [(x, from_y + some[0])]
            else:
                pairs = some[5:] if kind == "A" else some
                pairs = zip(pairs[::2], pairs[1::2], strict=True)
                steps = [(from_x + dx, from_y + dy) for dx, dy in pairs]
            way = 0.0
            for next_x, next_y in steps:
                way += math.hypot(next_x - x, next_y - y)
                x, y = next_x, next_y
            if kind == "M" and index == 0:
                start_x, start_y = x, y
                continue
            if kind in "ST":
                way *= 3  # the first handle isn't written: it mirrors the last one
            elif kind == "A":
                way = _arc_length(way, *map(abs, some[:2]), is_large=some[3] != 0)
            length += way
    return length


def _arc_length(chord: float, one: float, other: float, *, is_large: bool) -> float:
    """At least the length of an arc between two points, with these radii."""
    if not one or not other:
        return chord  # a straight line
    longest = max(one, other)
    ratio = longest / min(one, other)
    around = 2 * math.pi * max(longest, chord * ratio)
    return around if is_large else min(around, math.pi / 2 * chord * ratio)


def _numbers(text: str) -> list[float]:
    return [float(number) for number in _PATH_NUMBER_RE.findall(text)]


# ---- which rule of a style sheet is for which element

_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_STRING_RE = re.compile(r"\"[^\"\n{}]*\"|'[^'\n{}]*'")
_RULES_RE = re.compile(r"(?:[^{}@;]++\{[^{}]*+\})*+\s*+")
# A rule for a print-out, for dark mode or for an animation, with other rules inside.
_AT_RULE_RE = re.compile(r"@[^{};]*+(?:;|\{(?:[^{}]++|\{[^{}]*+\})*+\})")
# The last part of a plain selector: a name, classes and ids. It says which element is meant.
_SELECTOR_RE = re.compile(r"([A-Za-z][\w-]*)?((?:[.#][\w-]+)*)")
_EVERY = "*"


def _rules(styles: list[str]) -> dict[str, str]:
    """What the style sheets say, by the ``.class``, ``#id`` or name that an element must have.

    What isn't a plain rule is there as :data:`_EVERY`, since it may be for any element.
    """
    rules: dict[str, list[str]] = {}
    for style in styles:
        whole = _COMMENT_RE.sub(" ", style)
        css = _AT_RULE_RE.sub("", whole)
        if set("\"'") & set(_STRING_RE.sub("", css)) or not _RULES_RE.fullmatch(css):
            rules.setdefault(_EVERY, []).append(whole)
            continue
        if css != whole:
            rules.setdefault(_EVERY, []).extend(_AT_RULE_RE.findall(whole))
        for rule in css.split("}")[:-1]:
            selectors, _, body = rule.partition("{")
            for key in {_key(selector) for selector in selectors.split(",")}:
                rules.setdefault(key, []).append(body)
    return {key: ";".join(bodies) for key, bodies in rules.items()}


def _key(selector: str) -> str:
    parts = re.split(r"[\s>+~]+", selector.strip())
    match = _SELECTOR_RE.fullmatch(parts[-1])
    if not match or not match[0]:
        return _EVERY
    return re.findall(r"[.#][\w-]+", match[2])[-1] if match[2] else match[1]


def _drawn(root: ET.Element) -> int:
    """How many shapes a browser may draw, counting every copy; rather too many than too few."""
    by_id: dict[str, ET.Element] = {}
    styles: list[str] = []
    for element in root.iter():
        if name := element.get("id"):
            by_id.setdefault(name, element)
        if element.tag == f"{_SVG}style":
            styles.append(element.text or "")
    rules = _rules(styles)
    for_all = rules.pop(_EVERY, "")
    dashes = _Dashes(root, "\n".join(styles))

    # An animation can stand apart from the line that it changes.
    animated: dict[ET.Element, int] = {}
    for element in root.iter():
        line = by_id.get(_link(element))
        if element.tag in _ANIMATIONS and line is not None:
            animated[line] = max(animated.get(line, 0), _points(element))

    # For each element, how many are drawn and the most points any line of them has.
    # None while it is being counted.
    counts: dict[ET.Element, tuple[int, int] | None] = {}
    # The same for each style, which many elements can share: what its filters cost, and how
    # much is drawn with what it names, all together and at each point of a line.
    painting: dict[tuple[bool, str], tuple[int, int, int] | None] = {}
    # Many elements can share one long filter, which is read only once.
    cost_of = functools.cache(_filter_cost)

    def paint(value: str, *, is_marker: bool) -> tuple[int, int, int]:
        key = (is_marker, value)
        if key in painting:
            # One that is part of itself has no size: refuse it.
            return painting[key] or (_MAX_DRAWN + 1, 0, 0)
        painting[key] = None
        cost = sum(_BLUR_COST if blur else _STEP_COST for blur in _FILTERS_RE.findall(value))
        painted = 0
        for reference, times in Counter(_REFERENCE_RE.findall(value)).items():
            used = by_id.get(reference.strip(_SPACES))
            if used is None or used.tag in _GRADIENTS:
                continue  # a gradient draws nothing
            if used.tag == f"{_SVG}filter":
                cost += times * cost_of(used)
            else:
                painted += count(used)[0]
        painting[key] = result = (cost, painted, painted if is_marker else 0)
        return result

    def count(element: ET.Element | None) -> tuple[int, int]:
        if element is None:
            return (0, 0)
        if element in counts:
            return counts[element] or (_MAX_DRAWN + 1, 0)
        counts[element] = None
        parts = [count(child) for child in element]
        is_copy = element.tag != f"{_SVG}a" and element.tag not in _ANIMATIONS
        if is_copy:
            parts.append(count(by_id.get(_link(element))))
        own = 1 + (_points(element) + _letters_shown(element)) // _POINTS_PER_SHAPE
        own += dashes.of(element) // _DASHES_PER_SHAPE

        keys = [element.tag.removeprefix(_SVG), f"#{element.get('id', '')}"]
        keys += (f".{name}" for name in set(element.get("class", "").split()))
        values = [*element.attrib.items(), *(("style", rules[key]) for key in keys if key in rules)]
        is_group = len(element) > 0 or bool(is_copy and _link(element))
        if _is_layer([*values, ("style", for_all)], is_group=is_group):
            own += _LAYER_COST
        if element.get("attributeName", "").strip(_SPACES) == "opacity":
            own += _LAYER_COST
        painted = 1
        marked = 0
        for name, value in values:
            is_marker = "marker" in (value.lower() if name == "style" else name)
            cost, size, at_points = paint(value, is_marker=is_marker)
            own += cost  # once for all that is inside
            if name in ("clip-path", "mask"):
                own += size  # this too; anything else is passed on to what is inside
            else:
                painted += size
            marked += at_points
        points = max([_points(element), animated.get(element, 0), *(p for _, p in parts)])
        drawn = (own + sum(d for d, _ in parts)) * (painted + marked * points)
        result = (min(drawn, _MAX_DRAWN + 1), points)
        counts[element] = result
        return result

    drawn, points = count(root)
    # What may be for any element: each thing it paints with may be drawn for every one, and
    # a marker at every point.
    if "marker" not in for_all.lower():
        points = 0
    cost = sum(_BLUR_COST if blur else _STEP_COST for blur in _FILTERS_RE.findall(for_all))
    painters = Counter(by_id.get(name.strip(_SPACES)) for name in _REFERENCE_RE.findall(for_all))
    for element, times in painters.items():
        if element is None or element.tag in _GRADIENTS:
            continue
        if element.tag == f"{_SVG}filter":
            cost += times * cost_of(element)
        else:
            drawn *= 1 + count(element)[0] * (1 + points)
    return drawn * (1 + cost)


def _is_layer(values: list[tuple[str, str]], *, is_group: bool) -> bool:
    """Whether attributes and styles make a browser draw something apart first."""
    for name, value in values:
        blends, layers = _layers_in(value if name == "style" else name)
        if blends or (is_group and layers):
            return True
    return False


@functools.lru_cache(maxsize=1_000)
def _layers_in(said: str) -> tuple[bool, bool]:
    return bool(_BLEND_RE.search(said)), bool(_LAYER_RE.search(said))


def _link(element: ET.Element) -> str:
    """The id that the element's link names, or nothing."""
    link = (element.get("href") or element.get(_XLINK_HREF) or "").strip(_SPACES)
    return link[1:] if link.startswith("#") else ""
