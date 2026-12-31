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
# copies of another, and so on. 100,000 take a browser about 1.5 seconds.
_MAX_DRAWN = 100_000
# Each step of a filter, such as a blur, takes a browser as long as this many shapes.
_FILTER_COST = 150
_BLUR_RE = re.compile(r"\b(?:blur|drop-shadow)\(", re.IGNORECASE)
# The steps of a filter whose own work grows with a number it is given.
_OCTAVES_RE = re.compile(r"\s*(\d+)\s*")
# This many points of a line, or letters, take a browser as long as one shape.
_POINTS_PER_SHAPE = 10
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


def _steps(used: ET.Element) -> int:
    """How many steps a filter has, counting a costly one more than once."""
    steps = 0
    for step in used.iter():
        if step is used:
            continue
        steps += 1
        if step.tag == f"{_SVG}feTurbulence":
            octaves = _OCTAVES_RE.fullmatch(step.get("numOctaves", ""))
            steps += int(octaves[1][:9]) if octaves else 0
        elif step.tag == f"{_SVG}feConvolveMatrix":
            # It reads this many neighbors of every pixel.
            steps += len(_POINT_RE.findall(step.get("kernelMatrix", ""))) // 10
    return steps


def _drawn(root: ET.Element) -> int:
    """How many elements a browser may draw, counting every copy; never too few."""
    by_id: dict[str, ET.Element] = {}
    css = ""
    for element in root.iter():
        if name := element.get("id"):
            by_id.setdefault(name, element)
        if element.tag == f"{_SVG}style":
            css += element.text or ""

    # An animation can stand apart from the line that it changes.
    animated: dict[ET.Element, int] = {}
    for element in root.iter():
        line = by_id.get(_link(element))
        if element.tag in _ANIMATIONS and line is not None:
            animated[line] = max(animated.get(line, 0), _points(element))

    # For each element, how many are drawn and the most points any line of them has.
    # None while it is being counted.
    counts: dict[ET.Element, tuple[int, int] | None] = {}

    def count(element: ET.Element | None) -> tuple[int, int]:
        if element is None:
            return (0, 0)
        if element in counts:
            # One that is part of itself has no size: refuse it.
            return counts[element] or (_MAX_DRAWN + 1, 0)
        counts[element] = None
        parts = [count(child) for child in element]
        if element.tag != f"{_SVG}a" and element.tag not in _ANIMATIONS:
            parts.append(count(by_id.get(_link(element))))
        own = 1 + (_points(element) + _letters_shown(element)) // _POINTS_PER_SHAPE
        painted = 1
        marked = 0
        for name, value in element.attrib.items():
            own += _FILTER_COST * len(_BLUR_RE.findall(value))
            for reference in _REFERENCE_RE.findall(value):
                used = by_id.get(reference.strip(_SPACES))
                if used is not None and used.tag == f"{_SVG}filter":
                    own += _FILTER_COST * _steps(used)  # once for all that is inside
                    continue
                size = count(used)[0]
                painted += size
                if "marker" in name or (name == "style" and "marker" in value.lower()):
                    marked += size
        points = max([_points(element), animated.get(element, 0), *(p for _, p in parts)])
        drawn = (own + sum(d for d, _ in parts)) * (painted + marked * points)
        result = (min(drawn, _MAX_DRAWN + 1), points)
        counts[element] = result
        return result

    drawn, points = count(root)
    # A rule of a style sheet may apply anywhere, so each thing it paints with may be
    # drawn for every element, and a marker at every point. A gradient draws nothing.
    if "marker" not in css.lower():
        points = 0
    painters = Counter(by_id.get(name.strip(_SPACES)) for name in _REFERENCE_RE.findall(css))
    steps = len(_BLUR_RE.findall(css))
    for element, times in painters.items():
        if element is None or element.tag in _GRADIENTS:
            continue
        if element.tag == f"{_SVG}filter":
            steps += times * _steps(element)  # a rule can apply the same filter again and again
        else:
            drawn *= 1 + count(element)[0] * (1 + points)
    return drawn * (1 + _FILTER_COST * steps)


def _link(element: ET.Element) -> str:
    """The id that the element's link names, or nothing."""
    link = (element.get("href") or element.get(_XLINK_HREF) or "").strip(_SPACES)
    return link[1:] if link.startswith("#") else ""
