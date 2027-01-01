"""Drawings in ChatGPT's interactive replies.

An interactive reply can hold ``<svg>`` drawings in its markup, written as JSX with
Svelte-style blocks (``{#each …}``, ``cx={x}``), often followed by a ``<caption>``. The page
draws them, but ``fallbackMarkdown`` usually leaves them out. Here they are found in the
markup and put back where they were; ``genui-svg-render`` turns each one into plain SVG
without running it as code.

The markup is written by a model, and a web page it read may have shaped it, so the result
is untrusted. A drawing is saved as an ``.svg`` only when opening it can't run a script or
load anything (:func:`_is_safe`), and when drawing it shouldn't keep a browser busy for long
(:func:`_drawn`). Any other one is kept as its source, so that nothing is lost without a
word.

Both checks have to agree with what a browser does, not with what is usual in SVG. The first
refuses whatever it isn't sure about, and the second is meant to count too much rather than
too little: a drawing shown as its source does no harm.

The estimate of the work is meant to stop drawings that block a browser for minutes. It is
no guarantee, and only knows the costs that were measured.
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
# the start of a drawing. A bare <svg> is someone writing about the tag: a real drawing has
# attributes, such as its size. Whatever starts first wins, so a drawing in inline code is
# taken for code.
_CODE_OR_SVG_RE = re.compile(
    r"(?<!`)(?P<ticks>`+)(?!`)(?:[^\n]|\n(?![ \t]*\n))+?(?<!`)(?P=ticks)(?!`)"
    r"|<(?P<literal>CodeBlock|escape)(?=[\s/>])"
    r"|<svg(?=\s+[\w:-]+\s*=)"
)
# What matters inside a drawing: where it could end, and what could hide that.
_INSIDE_RE = re.compile(r"<!--|<!\[CDATA\[|</svg\s*>|<[A-Za-z][\w:-]*|\{")
# Something to draw: an element, or an expression that may make some.
_CONTENT_RE = re.compile(r"<[A-Za-z]|\{")
# A caption has to close before the next one or the next drawing starts, or it isn't taken
# for one. ``*+`` never gives back what it has read: trying shorter captions would take very
# long when many are open, and could not succeed.
_CAPTION_RE = re.compile(
    r"\s*<caption\b[^<>]*(?<!/)>((?:[^<]|<(?!/?caption\b|svg\b))*+)</caption\s*>"
)
# A plain tag, to be taken out of a caption or a line. It doesn't know ``>`` in an
# attribute.
_TAG_RE = re.compile(r"</?[A-Za-z][^<>]*>")
# ChatGPT's tags around text to be shown as it is. The Markdown version still has them when
# it is compared with the markup, whose words come without them.
_ESCAPE_TAG_RE = re.compile(r"</?escape>")


@dataclass(frozen=True, slots=True)
class _Found:
    """One drawing in a reply: where it and its caption are, and what they say.

    Attributes:
        start: Where its ``<svg`` starts in the text.
        end: Just past its caption, or past ``</svg>`` if it has none.
        source: The markup from ``<svg`` to ``</svg>``, as the reply wrote it.
        caption: The words of the caption on one line, without tags; empty if there is none.
    """

    start: int
    end: int
    source: str
    caption: str

    @property
    def markup(self) -> str:
        """The drawing and its caption, as a reply writes them.

        This is what goes into the Markdown version. The caption there has the plain words
        only, so that ``_find`` reads the same drawing out of it again later.
        """
        return self.source + (f"\n<caption>{self.caption}</caption>" if self.caption else "")


def split_drawings(text: str) -> list[str | DrawingBlock]:
    """Split a reply's text into its drawings and the text around them, in order.

    The result is a list, with no placeholders in the text for the drawings. A reply can
    contain any character, so a plain placeholder could be faked, or be changed by a step
    that cleans up the text.

    Citations have to be resolved before this. The export gives their places as positions in
    the whole text, and those would be wrong as soon as a drawing is taken out.

    Args:
        text: The reply, whose code may be set aside already or not.

    Returns:
        Text and drawings in turn, starting and ending with text, which may be empty. A
        drawing that can't be converted, isn't safe or is too much work for a browser has no
        ``svg``, only its source.
    """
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

    Each goes after the paragraph that came before it in the markup. That paragraph is found
    by its last line that is in the Markdown too, compared by letters and digits only. If
    none of its lines is there, the drawing goes at the end, so it isn't lost. One with no
    words before it goes at the start.

    The drawings are taken in order, and the search goes on after the line that was matched
    last. So if two drawings each follow a line "Here is the drawing:", the second one finds
    the second line. Drawings without any words between them share one place and keep their
    order. One that the Markdown already has is not added again, but moves the search
    forward.

    Args:
        markup: The reply as ChatGPT's page gets it, with all its drawings.
        fallback: The Markdown version of the same reply.

    Returns:
        The Markdown with the missing drawings, each as markup in a paragraph of its own.
        ``fallback`` itself, unchanged, if none is missing.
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
    # The drawings that the Markdown has. Each is used up once, since a reply can show the
    # same drawing twice and have only one of them here.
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
        # A line without letters, such as a rule, would match every other one like it.
        lines = [key for key in _line_keys(between) if key]
        if lines:
            # Unless one of its lines is found below, the drawing goes at the end.
            place = len(fallback)
            # The nearest line first. An earlier one is still a better guess than the end.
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
    # Sorting by the place alone keeps the order of the drawings that share one: Python's
    # sort never swaps equal items.
    for at, drawing in sorted(missing, key=lambda item: item[0]):
        out += [fallback[written:at], "\n\n", drawing, "\n\n"]
        written = at
    out.append(fallback[written:])
    return "".join(out).strip("\n") if missing else fallback


def _letters(text: str) -> str:
    """Reduce a text to its letters and digits, to compare two ways of writing the same words.

    The markup and the Markdown version differ in bold, links, quotes and spaces, but not in
    these.

    Args:
        text: Any text.

    Returns:
        Its letters and digits in any script, in order and with their case. Empty for a line
        of signs only.
    """
    return "".join(char for char in text if char.isalnum())


def _line_keys(markup: str) -> list[str]:
    """List what each line of the markup can be recognized by: the letters in it.

    For a line with tags, that is each piece between them, then the whole line with the
    letters of its tags if it has words, as these may be about a tag, and then its words
    together.

    Args:
        markup: The markup between two drawings.

    Returns:
        The keys in the order of the lines. Some can be empty, for a line without letters.
    """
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
    """Find where the paragraph or code block ends that a matched line belongs to.

    A drawing between two lines of one paragraph would tear it apart, and one inside a code
    block would become part of the code.

    Args:
        text: The Markdown version.
        position: Just past a line and its line break.
        fences: The fenced code blocks of ``text``, in order.

    Returns:
        The next blank line or the end of the text. If that is in a code block, the end of
        the block.
    """
    # From one before, because the line break of the matched line can be the first of the
    # two.
    blank = text.find("\n\n", position - 1)
    end = len(text) if blank < 0 else blank
    fence = bisect_right(fences, (end, 0)) - 1
    return max(end, fences[fence][1]) if fence >= 0 else end


# --------------------------------------------------------------------------- finding


def _fences(text: str) -> list[tuple[int, int]]:
    """Find each fenced code block.

    Args:
        text: A reply or its Markdown version.

    Returns:
        Where each starts and ends, in order, with the lines of its fences.
    """
    fences: list[tuple[int, int]] = []
    offset = 0
    for is_code, chunk in split_fenced(text):
        if is_code:
            fences.append((offset, offset + len(chunk)))
        offset += len(chunk)
    return fences


def _find(text: str) -> list[_Found]:
    """Find every complete drawing in ``text`` that the reply really shows.

    What only looks like one is skipped: a drawing in code of any kind or between
    ``<escape>`` tags is an example, and ``<svg>`` without attributes or with nothing to
    draw in it is somebody writing about the tag. A drawing inside another one is part of
    that one.

    The text is read once from left to right, and whatever starts first owns everything up
    to its end. If a drawing never ends, the reply was cut off there, and the search stops.

    Args:
        text: The markup or the Markdown version of a reply.

    Returns:
        The drawings with their captions, in order.
    """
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
        # In fenced code, a lone backtick is no inline code. That is why fences are looked
        # at first.
        if match["ticks"]:
            position = match.end()
            continue
        if name := match["literal"]:
            # A drawing in here is an example of the code, not one that the reply shows.
            position = match.end()
            closing = (
                # Without an end, only the tag itself is skipped, so a real drawing further
                # down is found. That it has none is remembered, or each tag would read the
                # rest again.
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
        # One that closes itself is not looked into.
        if text[end - 2] != "/" and not _CONTENT_RE.search(text, start + 1, end):
            position = end  # nothing in it to draw: words between two tags
            continue
        caption = _CAPTION_RE.match(text, end)
        words = " ".join(_TAG_RE.sub(" ", caption[1]).split()) if caption else ""
        position = caption.end() if caption else end
        found.append(_Found(start, position, text[start:end], words))
    return found


class DrawingEnds:
    """Finds where drawings end, in one text, asked from front to back.

    A lone brace makes the search read to the end of the reply. So after the first drawing
    that can't be read with its expressions, braces are ordinary characters for all later
    ones, and after the first that never ends, every answer is None.
    """

    def __init__(self, text: str) -> None:
        """Remember the text; nothing is read yet.

        Args:
            text: The reply that all later positions belong to.
        """
        self._text = text
        # Whether braces are still read as expressions.
        self._braces = True
        # Whether a drawing was found that never ends.
        self._cut_off = False

    def after(self, start: int) -> int | None:
        """Find the end of one drawing.

        Args:
            start: Where its ``<svg`` starts.

        Returns:
            Just past its ``</svg>``, or past the tag if it closes itself. None if it or an
            earlier one never ends.
        """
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
    """Find the end of the drawing at ``start`` by reading what is in it.

    Searching for the next ``</svg>`` would be wrong: a drawing can hold another one, and
    the same characters can stand in a comment, in an attribute or in an expression. So all
    of these are stepped over whole, and drawings that open and close are counted.

    Args:
        text: The reply.
        start: Where the ``<svg`` starts.
        braces: Whether ``{`` starts an expression. If not, it is an ordinary character.

    Returns:
        Just past the ``</svg>`` that closes this drawing, or past the tag if it closes
        itself. None if something in it never ends.
    """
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
    """Find the end of a tag inside a drawing.

    A ``>`` in quotes or in an expression belongs to an attribute, as in ``{a > b ? 1 :
    2}``.

    Args:
        text: The reply.
        position: Where the name of the tag ends.
        braces: Whether ``{`` starts an expression.

    Returns:
        Just past the ``>``, or None if the tag, a string or an expression in it never ends.
    """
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
    """Find the end of an expression in a drawing, minding what a brace can be hidden in.

    Quoted strings and comments are skipped. ``stack`` holds what is open: braces, and
    template literals, whose ``${…}`` can hold more of both.

    Args:
        text: The reply.
        position: Where the opening ``{`` is.

    Returns:
        Just past the ``}`` that closes it, or None if there is none or a comment in it
        never ends.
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
    """Turn a drawing into SVG that is safe to open, on a white background.

    The background is white because the text is dark, and a dark note would hide it. A
    drawing whose own ``style`` names a background keeps that.

    Args:
        source: The drawing as the reply wrote it.

    Returns:
        The SVG. None if the converter fails, or if the result has a document type, an
        entity or a processing instruction, is longer than ``_MAX_LENGTH``, can't be parsed,
        isn't safe, or is too much work for a browser.
    """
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


# Up to the opening quote of the drawing's own ``style``, past other attributes with
# whatever is in their quotes. A ``>`` or the word "style" in there is not mistaken for the
# real one.
_ROOT_STYLE_RE = re.compile(r"""^(<svg(?:[^"'>]|"[^"]*"|'[^']*')*?\sstyle\s*=\s*["'])""")

# How ``ElementTree`` writes the names of SVG elements and of attributes with a prefix.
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
# What makes a style or an attribute load something: an import, an image, or an address that
# is not a part of this drawing. A backslash is refused as well, since it can spell any of
# these in another way. ``*+`` and ``?+`` don't step back, or ``url('#a')`` would look like
# an address without "#" once the quote is given back.
_LOADS_RE = re.compile(
    rf"\\|@import|image-set|\bsrc\(|url\([{_SPACES}]*+[\"']?+[{_SPACES}]*+(?!#)", re.IGNORECASE
)
# What a style could hide from the count below: variables, and lines drawn by a rule.
_HIDES_RE = re.compile(r"--|\b(?:path|shape)\(", re.IGNORECASE)
# The parts of the drawing that a style or attribute names. Group 1 is what follows the "#".
_REFERENCE_RE = re.compile(rf"url\([{_SPACES}]*+[\"']?+[{_SPACES}]*+#([^\"'()]*)", re.IGNORECASE)
# A reference written in any other way could mean something else to a browser.
_ID_RE = re.compile(r"[\w.:-]*")
# Where an animation says what a value changes to.
_ANIMATION_VALUES = ("values", "from", "to", "by")


def _is_safe(root: ET.Element) -> bool:
    """Tell whether opening the SVG runs nothing, loads nothing, and hides nothing.

    An element has to be in ``_ELEMENTS``. A list of forbidden ones would only cover what
    somebody thought of, and HTML inside a drawing or a style with elements in it got past
    one. Attributes are judged by what they could do.

    A link has to name a part of the same drawing, by a plain name. A handler such as
    ``onload`` is refused, and so is a style that loads something. An animation may only
    change harmless attributes, since it could otherwise put in a link later. What would
    hide a copy from the count in ``_drawn`` is refused here too, because the count relies
    on seeing every reference.

    Args:
        root: The converted drawing.

    Returns:
        True if nothing in it was refused.
    """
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
            # The name could change while the drawing is shown, and the count wouldn't see
            # it.
            if references and name in _ANIMATION_VALUES:
                return False
            if not all(_ID_RE.fullmatch(reference.strip(_SPACES)) for reference in references):
                return False
            # ``xml:base`` would change what "#a" points to.
            if name.startswith(_XML) and name not in (f"{_XML}space", f"{_XML}lang"):
                return False
            if name == "attributeName" and value.strip(_SPACES) not in _ANIMATED:
                return False
    return True


def _is_plain_css(css: str | None) -> bool:
    """Tell whether a style sheet or a ``style`` loads nothing and hides nothing from the count.

    Args:
        css: The text of it, or None for an empty element.

    Returns:
        True if it has no address outside the drawing, no variables, no drawn shapes, and
        only plain names in its references.
    """
    css = css or ""
    return not (_LOADS_RE.search(css) or _HIDES_RE.search(css)) and all(
        _ID_RE.fullmatch(reference.strip(_SPACES)) for reference in _REFERENCE_RE.findall(css)
    )


# A few lines can stand for billions of shapes: ten copies of a group that holds ten copies
# of another, and so on. So everything a browser has to do is turned into the number of
# shapes that take it as long. All these numbers were measured in one browser without a
# graphics card, on shapes that fill the screen: this many of them take it some ten seconds
# at most. Small ones take far less. This only has to stop a drawing that would freeze it
# for minutes, and has to let ordinary ones pass, such as two dozen cards with a soft
# shadow.
_MAX_DRAWN = 50_000
# How many shapes take a browser as long as one step of a filter: a blur looks at the
# neighbors of every pixel, and most others only at the pixel itself.
_BLUR_COST = 1_000
# What combines two pictures, which was slower than the other simple steps.
_COMPOSITE_COST = 200
_STEP_COST = 50
# The steps that look at neighbors, or compute as much for each pixel.
_BLURS = frozenset(
    _SVG + name
    for name in (  # noqa: SIM905 - a list would take a line for each
        "feConvolveMatrix feDiffuseLighting feDisplacementMap feDropShadow feGaussianBlur"
        " feMorphology feSpecularLighting feTurbulence"
    ).split()
)
# Filters that a style writes as a function. Group 1 is there only for the ones that blur.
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
# How often a texture is computed anew. SVG allows a plus sign and zeros before the number,
# which are left out of group 1. ``*+`` doesn't step back, so a long value is read only once.
_OCTAVES_RE = re.compile(r"\s*+\+?0*+(\d*+)\s*+")
# This many points of a line, or letters, take a browser as long as one shape.
# Lines with very many points that are copied again and again took a browser half a minute,
# although they are few shapes.
_POINTS_PER_SHAPE = 10
# A dash is far more work than a point.
_DASHES_PER_SHAPE = 2
# Far longer than a real drawing: those have some thousands of characters.
_MAX_LENGTH = 2_000_000
# At least one for each point of a line: every number and command of its path.
_POINT_RE = re.compile(r"\d*\.\d+|\d+|[A-Za-z]")
# A gradient is only a color, however often it is named.
_GRADIENTS = (f"{_SVG}linearGradient", f"{_SVG}radialGradient")
# Elements that change others. Their link names what they change and is no copy of it.
_ANIMATIONS = tuple(
    _SVG + name for name in ("animate", "animateMotion", "animateTransform", "set", "mpath")
)


def _points(element: ET.Element) -> int:
    """Count the points of the longest line that an element describes.

    An animation can list several shapes, of which one is shown at a time. They are counted
    together all the same, which is too many rather than too few.

    Args:
        element: Any element of the drawing.

    Returns:
        At least the number of points, since every number and command counts as one.
    """
    names = ("d", "points", *_ANIMATION_VALUES)
    return max(len(_POINT_RE.findall(element.get(name, ""))) for name in names)


def _letters_shown(element: ET.Element) -> int:
    """Count the letters that stand directly in an element, which a browser draws one by one.

    Args:
        element: Any element, also one that shows no text.

    Returns:
        The number of characters in it or between its children, without those inside the
        children.
    """
    return len(element.text or "") + sum(len(child.tail or "") for child in element)


def _filter_cost(used: ET.Element) -> int:
    """Estimate how many shapes take a browser as long as one use of a filter.

    Every step runs over all pixels of what it is used on, so the steps are added up. A blur
    costs many times more than a step that only looks at the pixel itself. The three whose
    work grows with a number they are given, or that were measured to be slower still, cost
    extra.

    Args:
        used: The ``<filter>`` element.

    Returns:
        The cost. Adding up stops at more than any drawing may have, because a filter can
        have very many steps and the drawing is refused already.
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
            # Nine digits are more than enough to refuse it, and keep the number small.
            octaves = _OCTAVES_RE.fullmatch(step.get("numOctaves", ""))
            cost += _BLUR_COST * int(octaves[1][:9] or 0) if octaves else 0
        elif step.tag == f"{_SVG}feConvolveMatrix":
            # It reads a neighbor of every pixel for each number of its matrix. Ten of them
            # count as one more blur.
            cost += _BLUR_COST * (len(_POINT_RE.findall(step.get("kernelMatrix", ""))) // 10)
        elif step.tag == f"{_SVG}feMorphology":
            cost += 4 * _BLUR_COST
        if cost > _MAX_DRAWN:
            break
    return cost


# ---- the dashes of dashed lines, each of which is drawn by itself

# A length and its unit, without a sign: only how large it is matters.
_NUMBER_RE = re.compile(r"((?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?)(%|[a-z]*)", re.IGNORECASE)
_PATH_NUMBER_RE = re.compile(r"(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?", re.IGNORECASE)
# The dashes that a style asks for, and below, the sizes that a style can give a shape.
_DASHES_RE = re.compile(r"\bstroke-dasharray\s*:([^;}]*)", re.IGNORECASE)
_CSS_SIZE_RE = re.compile(r"(?<![\w-])(?:r|rx|ry|width|height)\s*:([^;}]*)", re.IGNORECASE)
# A path is a letter for each command with its numbers behind it.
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
# The shapes whose dashes are counted by their own size, and the elements whose letters can be
# dashed.
_LINES = tuple(
    _SVG + name for name in ("path", "line", "rect", "circle", "ellipse", "polyline", "polygon")
)
_TEXTS = tuple(_SVG + name for name in ("text", "tspan", "textPath", "a"))
# Which curve takes its first handle from which ones before it.
_MIRRORS = {"S": "CS", "T": "QT"}
# Units in pixels, rounded up, for letters of the usual size. Any other unit counts as one
# pixel.
_PIXELS = {"in": 96, "cm": 38, "mm": 4, "pt": 2, "pc": 16, "em": 16, "rem": 16}
# The size of letters that a style asks for. Group 1 is there if it is only the size, and not
# the short form, which can have other numbers in it.
_CSS_FONT_RE = re.compile(r"(?<![\w-])font(-size)?\s*:([^;}]*)", re.IGNORECASE)
# The size of letters if nothing says it, in pixels.
_USUAL_LETTER = 16
# How long the outline of a letter is, compared with its size. In four common fonts, the
# longest outline of an English letter or sign was 9 times the size, and the average 3 times.
# A Chinese one can have up to 17 times.
_LETTER_OUTLINE = 10


class _Dashes:
    """Estimates how many dashes a line has: its length divided by the shortest pattern anywhere.

    A browser draws each dash by itself, so one long line can keep it busy. The shortest
    pattern in the drawing counts for all lines, because a line can inherit it and working
    that out needs a browser's rules.

    The outlines of letters can be dashed too. They count only if a pattern could be meant
    for them, as text beside a dashed line is usual and is filled, not dashed.

    Attributes:
        size: The largest number in any ``viewBox``, which stands for the size of the
            drawing where a length is in percent. 1,000 if there is none.
        shortest: The length of the shortest pattern, or 0 if nothing in the drawing is
            dashed.
        in_styles: The longest outline that sizes in styles could give any one shape.
        letter: How long the outline of one letter is, at most. 0 if no text can be dashed.
    """

    def __init__(self, root: ET.Element, css: str, rules: dict[str, str]) -> None:
        """Collect the dashes and sizes of the whole drawing.

        Args:
            root: The drawing.
            css: The text of all its style sheets.
            rules: The same style sheets, sorted by ``_rules`` into the elements they are
                for.
        """
        self.size = 0.0
        styles = [css]
        dashes: list[str] = []
        for element in root.iter():
            # A ``viewBox`` without numbers adds nothing. Taking the largest of its numbers
            # alone would fail then.
            self.size = max([self.size, *_numbers(element.get("viewBox", ""))])
            styles.append(element.get("style", ""))
            dashes.append(element.get("stroke-dasharray", ""))
            # An animation can make the dashes short later.
            if element.get("attributeName", "").strip(_SPACES) == "stroke-dasharray":
                for name in _ANIMATION_VALUES:
                    dashes += element.get(name, "").split(";")
        self.size = self.size or 1_000
        # A comment can stand between the name of a property and its colon.
        styles = [_COMMENT_RE.sub(" ", style) for style in styles]
        dashes += (value for style in styles for value in _DASHES_RE.findall(style))
        # A pattern is used as a whole: "5 0.01" repeats every 5.01, not every 0.01.
        lengths = [0.0 if "(" in value else self._length(value) for value in set(dashes) if value]
        # A length that is computed can't be known here, so it counts as almost nothing, and
        # any line in the drawing then has far too many dashes.
        computed = any("(" in value for value in dashes)
        self.shortest = 1e-9 if computed else min(filter(None, lengths), default=0.0)
        self.in_styles = 0.0
        if self.shortest:
            sizes = (size for style in styles for size in _CSS_SIZE_RE.findall(style))
            # As if each size were the radius of a circle, whose outline is a little over 6
            # times that.
            self.in_styles = 7 * sum(map(self._length, sizes))
        self.letter = 0.0
        if self.shortest and self._reaches_text(root, rules):
            self.letter = _LETTER_OUTLINE * self._largest_letter(root, styles)

    @staticmethod
    def _reaches_text(root: ET.Element, rules: dict[str, str]) -> bool:
        """Tell whether any pattern of dashes could be for text.

        A pattern on a line is for that line only, whether the line has it itself or a rule
        such as ``.grid{stroke-dasharray:4}`` gives it to lines alone. One on anything else,
        such as a group or a copy, is passed on to what is inside. One in an animation, or in
        a rule that may be for any element, can be for text as well.

        Args:
            root: The drawing.
            rules: What its style sheets say, by the elements it is for, as ``_rules``
                sorts it.

        Returns:
            True if there is a pattern that isn't for lines only.
        """
        dashed = {key for key, said in rules.items() if _DASHES_RE.search(said)}
        return _EVERY in dashed or any(
            element.get("stroke-dasharray")
            or _DASHES_RE.search(_COMMENT_RE.sub(" ", element.get("style", "")))
            or element.get("attributeName", "").strip(_SPACES) == "stroke-dasharray"
            or not dashed.isdisjoint(_keys_of(element))
            for element in root.iter()
            if element.tag not in _LINES
        )

    def _largest_letter(self, root: ET.Element, styles: list[str]) -> float:
        """Find the largest size of letters that the drawing names anywhere.

        It counts for all text, because working out which size a text inherits needs a
        browser's rules. Sizes come from attributes, from animations and from styles, where
        ``font`` can have one among other numbers: only a number with a unit is a size there,
        since the others are a weight or the height of a line.

        A size in percent or ``em`` is taken as a part of the usual size. So one inside
        another, each larger than the one around it, is guessed too low.

        Args:
            root: The drawing.
            styles: Every style sheet and every ``style`` in it.

        Returns:
            The size in pixels, at least the usual one. Infinite if one is computed, since it
            can't be known here.
        """
        # Each value, and whether a number without a unit is a size in it.
        values = [
            (value, bool(size)) for style in styles for size, value in _CSS_FONT_RE.findall(style)
        ]
        for element in root.iter():
            values.append((element.get("font-size", ""), True))
            if element.get("attributeName", "").strip(_SPACES) == "font-size":
                values += ((element.get(name, ""), True) for name in _ANIMATION_VALUES)

        largest = float(_USUAL_LETTER)
        for value, is_size in values:
            if "(" in value:
                return math.inf
            for number, unit in _NUMBER_RE.findall(value):
                if unit or is_size:
                    scale = _USUAL_LETTER / 100 if unit == "%" else _PIXELS.get(unit.lower(), 1)
                    largest = max(largest, float(number) * scale)
        return largest

    def _length(self, value: str) -> float:
        """Add up all the lengths in a value.

        Args:
            value: Lengths such as "5 2px 10%", whatever stands between them.

        Returns:
            Their sum in pixels, or 0 if there is no number in it.
        """
        total = 0.0
        for number, unit in _NUMBER_RE.findall(value):
            scale = self.size / 100 if unit == "%" else _PIXELS.get(unit.lower(), 1)
            total += float(number) * scale
        return total

    def of(self, element: ET.Element) -> int:
        """Estimate how many dashes one element has.

        Args:
            element: Any element. An animation is measured by the longest shape or size it
                changes to.

        Returns:
            The estimate, at most a billion, which is also what an infinite length gives. 0
            if nothing is dashed, or if it is none of ``_LINES`` and ``_TEXTS`` and no
            animation. The letters of an element are only those directly in it.
        """
        if not self.shortest or element.tag not in _LINES + _TEXTS + _ANIMATIONS:
            return 0
        if element.tag in _TEXTS:
            # Without letters it is 0, and not 0 times infinity, which is no number.
            letters = _letters_shown(element)
            length = letters * self.letter if letters else 0.0
        elif own := element.get("pathLength"):
            length = self._length(own)  # the dashes are measured in parts of this
        elif element.tag in _ANIMATIONS:
            values = ";".join(element.get(name, "") for name in _ANIMATION_VALUES).split(";")
            # An animation of a path has whole paths as its values, and any other has sizes.
            shapes = [value for value in values if value.strip(_SPACES)[:1] in ("M", "m")]
            length = max(map(_path_length, shapes), default=0) if shapes else 7 * self._most(values)
        else:
            length = self.in_styles + _path_length(element.get("d", ""))
            # A list of points is a path that starts with a move and goes on with straight
            # lines.
            length += _path_length("M" + element.get("points", ""))
            for one, other in (("x1", "x2"), ("y1", "y2")):
                length += self._length(element.get(one, "")) + self._length(element.get(other, ""))
            # Which shape it is doesn't matter: attributes that it doesn't have add nothing.
            for name, times in _AROUND.items():
                length += times * self._length(element.get(name, ""))
        dashes = length / self.shortest
        return int(min(dashes, 1e9)) if math.isfinite(dashes) else 10**9

    def _most(self, values: list[str]) -> float:
        """Find the largest sum of lengths in any one of an animation's values.

        It is 0 if there are none.
        """
        return max(map(self._length, values), default=0)


def _arc_numbers(text: str) -> list[float] | None:
    """Read a path's arcs one after the other, and make sure that nothing else is there.

    Splitting at spaces doesn't work, since the two flags may have none after them.

    Args:
        text: What follows an ``A`` or ``a`` in a path.

    Returns:
        The numbers, seven for each arc, or None if anything is left that is no arc.
    """
    numbers: list[float] = []
    position = 0
    while match := _ARC_RE.match(text, position):
        numbers += map(float, match.groups())
        position = match.end()
    return None if text[position:].strip(" \t\r\n\f,") else numbers


def _path_length(path: str) -> float:
    """Estimate a path's length, rather too long than too short.

    A curve counts as the way along its handles, which is never shorter. A smooth curve
    doesn't write its first handle: it is the last one of the curve before, mirrored at the
    point where the two meet. So that is worked out, as such a curve can be long even if it
    ends where it starts. After anything but a curve of the same kind there is nothing to
    mirror, and the handle is the starting point. An arc is measured by its radii.

    Args:
        path: The ``d`` of a path.

    Returns:
        The estimate. Infinite if an arc can't be read: a browser may still draw a part of
        it, and it isn't known how long that is.
    """
    length = x = y = start_x = start_y = 0.0
    # The last handle of the last curve, and the command before the current one.
    handle_x = handle_y = 0.0
    previous = "M"
    for command, text in _PATH_PART_RE.findall(path):
        kind = command.upper()
        if kind == "Z":
            previous = kind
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
        # Numbers at the end that don't make a whole command are left out.
        takes = _TAKES[kind]
        for index in range(0, len(numbers) - takes + 1, takes):
            some = numbers[index : index + takes]
            from_x, from_y = (x, y) if command.islower() else (0.0, 0.0)
            if kind == "H":
                steps = [(from_x + some[0], y)]
            elif kind == "V":
                steps = [(x, from_y + some[0])]
            else:
                # The end point of an arc is in its last two numbers. The first five
                # describe the ellipse.
                pairs = some[5:] if kind == "A" else some
                pairs = zip(pairs[::2], pairs[1::2], strict=True)
                steps = [(from_x + dx, from_y + dy) for dx, dy in pairs]

            # The handle that a smooth curve doesn't write.
            if kind in _MIRRORS:
                mirrored = previous in _MIRRORS[kind]
                steps.insert(0, (2 * x - handle_x, 2 * y - handle_y) if mirrored else (x, y))
            if kind in "CSQT":
                handle_x, handle_y = steps[-2]
            previous = kind

            way = 0.0
            for next_x, next_y in steps:
                way += math.hypot(next_x - x, next_y - y)
                x, y = next_x, next_y
            # The first pair moves without drawing. Any further one after "M" is a line.
            if kind == "M" and index == 0:
                start_x, start_y = x, y
                continue
            if kind == "A":
                way = _arc_length(way, *map(abs, some[:2]), is_large=some[3] != 0)
            length += way
    return length


def _arc_length(chord: float, one: float, other: float, *, is_large: bool) -> float:
    """Estimate the length of an arc between two points, never too short.

    It is measured as if the ellipse were stretched to a circle, which makes nothing
    shorter. The part up to half a circle is at most half of pi times the straight way. A
    large arc can be almost the whole circle.

    Args:
        chord: The straight way between the two points.
        one: One radius, not negative.
        other: The other radius, not negative.
        is_large: Whether the path asks for the longer way around.

    Returns:
        At least its length. ``chord`` if a radius is 0, since a browser draws a straight
        line then.
    """
    if not one or not other:
        return chord  # a straight line
    longest = max(one, other)
    ratio = longest / min(one, other)
    # Radii that are too small to reach the other point are enlarged by the browser.
    around = 2 * math.pi * max(longest, chord * ratio)
    return around if is_large else min(around, math.pi / 2 * chord * ratio)


def _numbers(text: str) -> list[float]:
    """Read the numbers of a ``viewBox`` without their signs.

    There are none if the attribute is empty or missing.
    """
    return [float(number) for number in _PATH_NUMBER_RE.findall(text)]


# ---- which rule of a style sheet is for which element

# Enough of CSS to split a plain style sheet into its rules. What these don't fit counts for
# every element.
_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_STRING_RE = re.compile(r"\"[^\"\n{}]*\"|'[^'\n{}]*'")
_RULES_RE = re.compile(r"(?:[^{}@;]++\{[^{}]*+\})*+\s*+")
# A rule for a print-out, for dark mode or for an animation, with other rules inside.
_AT_RULE_RE = re.compile(r"@[^{};]*+(?:;|\{(?:[^{}]++|\{[^{}]*+\})*+\})")
# The last part of a plain selector: a name, classes and ids. It says which element is meant.
_SELECTOR_RE = re.compile(r"([A-Za-z][\w-]*)?((?:[.#][\w-]+)*)")
# The key for rules that may be for any element.
_EVERY = "*"


def _rules(styles: list[str]) -> dict[str, str]:
    """Sort what the style sheets say by the element it is for.

    A rule that applies to one small shape must not be charged to all of them, or ordinary
    drawings would be refused. But working out selectors like a browser does is a lot of
    code. So only the last part of each selector is looked at, which every element it
    matches must have. That may count a rule for too many elements, but not for too few.

    Args:
        styles: The text of each ``<style>`` in the drawing.

    Returns:
        The declarations by the ``.class``, ``#id`` or name that an element must have. What
        isn't a plain rule is under :data:`_EVERY`, since it may be for any element.
    """
    rules: dict[str, list[str]] = {}
    for style in styles:
        whole = _COMMENT_RE.sub(" ", style)
        css = _AT_RULE_RE.sub("", whole)
        # Something here isn't understood, such as an open quote. Then all of it is for
        # everything.
        if set("\"'") & set(_STRING_RE.sub("", css)) or not _RULES_RE.fullmatch(css):
            rules.setdefault(_EVERY, []).append(whole)
            continue
        if css != whole:
            rules.setdefault(_EVERY, []).extend(_AT_RULE_RE.findall(whole))
        for rule in css.split("}")[:-1]:
            selectors, _, body = rule.partition("{")
            # A set, because "a, b a" names the same element twice but styles it once.
            for key in {_key(selector) for selector in selectors.split(",")}:
                rules.setdefault(key, []).append(body)
    return {key: ";".join(bodies) for key, bodies in rules.items()}


def _key(selector: str) -> str:
    """Find what an element must have for a selector to match it.

    Args:
        selector: One selector, without the commas between several.

    Returns:
        The last class or id in its last part, else the name of the element, or
        :data:`_EVERY` if the part is anything more than these.
    """
    parts = re.split(r"[\s>+~]+", selector.strip())
    match = _SELECTOR_RE.fullmatch(parts[-1])
    if not match or not match[0]:
        return _EVERY
    return re.findall(r"[.#][\w-]+", match[2])[-1] if match[2] else match[1]


def _keys_of(element: ET.Element) -> list[str]:
    """List the keys under which ``_rules`` keeps what may be for an element.

    Args:
        element: Any element of the drawing.

    Returns:
        Its name, its id with a "#", and each of its classes once with a dot.
    """
    keys = [element.tag.removeprefix(_SVG), f"#{element.get('id', '')}"]
    return keys + [f".{name}" for name in set(element.get("class", "").split())]


def _drawn(root: ET.Element) -> int:
    """Estimate how many shapes a browser draws, counting every copy.

    A drawing of a thousand characters can stand for billions of shapes, so its length says
    nothing. An element with all that is in it is counted like this:

    1. Its own work. That is 1, and 1 more for every ``_POINTS_PER_SHAPE`` points and
       letters and for every ``_DASHES_PER_SHAPE`` dashes. ``_LAYER_COST`` is added if it
       has to be drawn apart first, or if it animates an opacity. So is the cost of its
       filters, and what its attributes ``mask`` and ``clip-path`` name, since these are
       used once for all that is inside.
    2. Added to that is every element in it, and the one that it copies by a link.
    3. The sum is multiplied by 1 plus the shapes in everything else that it paints with,
       such as a pattern, because each part inside may be painted with it. A marker counts
       there once, and once more for every point of the longest line inside.

    What a style says for an element counts like its attributes, but a mask in a style
    counts in step 3. Rules that may be for any element multiply the total in the end: by 1
    plus the cost of their filters, and by 1 plus the shapes in each thing they name, which
    count for every point as well if a marker is among them. They can also make any group
    one that is drawn apart.

    The result of each element and each style is remembered, so a part that is used a
    thousand times is counted once and then multiplied. An element stops at one more than
    ``_MAX_DRAWN``, and one that contains itself gets that number at once.

    The result is meant to be rather too many than too few, since a drawing that is refused
    still has its source in the note.

    Args:
        root: The drawing, which passed :func:`_is_safe`: only then is every reference plain
            enough to be seen here.

    Returns:
        The estimate, to be compared with ``_MAX_DRAWN``. It can be far above that, and says
        nothing more then.

    Raises:
        RecursionError: If the elements are nested too deeply. The caller keeps the source
            then.
    """
    by_id: dict[str, ET.Element] = {}
    styles: list[str] = []
    for element in root.iter():
        if name := element.get("id"):
            # With two of the same name, a browser takes the first.
            by_id.setdefault(name, element)
        if element.tag == f"{_SVG}style":
            styles.append(element.text or "")
    rules = _rules(styles)
    dashes = _Dashes(root, "\n".join(styles), rules)
    for_all = rules.pop(_EVERY, "")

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
        """Estimate what it costs to paint an element with one style or attribute.

        Args:
            value: The value of any attribute, or the text of a style.
            is_marker: Whether it names an arrowhead or the like, which is drawn at every
                point of a line and not once.

        Returns:
            The cost of its filters, the shapes in everything it names, and how many of
            those shapes are drawn at each point.
        """
        key = (is_marker, value)
        if key in painting:
            # One that is part of itself has no size: refuse it.
            return painting[key] or (_MAX_DRAWN + 1, 0, 0)
        # In case something it names is painted with it in turn.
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
        """Count an element with all that is in it and all that it copies.

        Args:
            element: The element, or None for a link that leads nowhere.

        Returns:
            How many shapes it stands for, at most one more than the limit, and the most
            points of any line in it. A marker on a group is drawn at the points of the
            lines inside.
        """
        if element is None:
            return (0, 0)
        if element in counts:
            return counts[element] or (_MAX_DRAWN + 1, 0)
        counts[element] = None
        parts = [count(child) for child in element]
        # A link on ``<a>`` is only something to click.
        is_copy = element.tag != f"{_SVG}a" and element.tag not in _ANIMATIONS
        if is_copy:
            parts.append(count(by_id.get(_link(element))))
        own = 1 + (_points(element) + _letters_shown(element)) // _POINTS_PER_SHAPE
        own += dashes.of(element) // _DASHES_PER_SHAPE

        said = (("style", rules[key]) for key in _keys_of(element) if key in rules)
        values = [*element.attrib.items(), *said]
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
        # ``painted`` starts at 1 for the element itself, so without any paint nothing
        # changes.
        drawn = (own + sum(d for d, _ in parts)) * (painted + marked * points)
        # Kept just above the limit. Copies of copies would otherwise make numbers of any
        # length.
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
    """Tell whether a browser has to draw an element apart first and then put it in its place.

    Args:
        values: Its attributes and the styles that are for it, as names and values.
        is_group: Whether it has something inside or copies something. A single shape can be
            see-through without being drawn apart.

    Returns:
        True if it is a group with opacity, a mask or the like, or if it blends its colors
        with what is behind it, which costs the same for a single shape.
    """
    for name, value in values:
        blends, layers = _layers_in(value if name == "style" else name)
        if blends or (is_group and layers):
            return True
    return False


@functools.lru_cache(maxsize=1_000)
def _layers_in(said: str) -> tuple[bool, bool]:
    """Look for words in a style or an attribute's name that make a layer.

    The answers are remembered, since a drawing of thousands of shapes repeats a few styles.

    Args:
        said: The text of a style, or the name of an attribute.

    Returns:
        Whether it blends colors, and whether it makes a group see-through or cuts it out.
    """
    return bool(_BLEND_RE.search(said)), bool(_LAYER_RE.search(said))


def _link(element: ET.Element) -> str:
    """Read the id that an element's link names, or nothing if it has no link into the drawing."""
    link = (element.get("href") or element.get(_XLINK_HREF) or "").strip(_SPACES)
    return link[1:] if link.startswith("#") else ""
