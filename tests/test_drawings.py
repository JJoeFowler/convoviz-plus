"""Drawings in ChatGPT's interactive replies (all made up).

They go through three steps, and the tests follow these. A drawing is found in the reply and
put where it was. It is converted, if that is safe. And it is saved beside the note. The
second step has the most cases, because a model wrote the drawings: one that could load a
file or freeze the browser must stay as its source, and an ordinary one must not.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

import pytest
from factory import ConversationBuilder, write_export
from hypothesis import given, settings
from hypothesis import strategies as st

from convoviz.chatgpt.drawings import _path_length, add_missing_drawings, split_drawings
from convoviz.chatgpt.parse import parse_conversation
from convoviz.diagnostics import Diagnostics
from convoviz.load import load_export
from convoviz.model import DocumentBlock, DrawingBlock, TextBlock, strip_citations
from convoviz.render import RenderOptions
from convoviz.source import ExportSource
from convoviz.tree import linearize
from convoviz.writer import Writer

if TYPE_CHECKING:
    from pathlib import Path

# A small drawing that needs converting: a loop makes the two circles, so a copy of its
# source would have none.
DOTS = (
    '<svg viewBox="0 0 30 10" width="100%">'
    '{#each [5, 15] as x}<circle cx={x} cy="5" r="4"/>{/each}</svg>'
)


def _dil(fallback: str) -> dict:
    """Make the metadata of an interactive reply.

    Args:
        fallback: The Markdown version of the reply.

    Returns:
        What the export has for it.
    """
    return {"model_dil_v2": {"fallbackMarkdown": fallback}}


def _blocks(markup: str, fallback: str, diagnostics: Diagnostics | None = None) -> list:
    """Read one reply from a made-up conversation, as a real run does.

    Args:
        markup: The reply as ChatGPT's page gets it.
        fallback: Its Markdown version, which convoviz prefers.
        diagnostics: Given only by a test that looks at what was reported.

    Returns:
        The blocks of the reply.
    """
    builder = ConversationBuilder()
    builder.user("draw")
    builder.assistant(markup, metadata=_dil(fallback))
    conversation = parse_conversation(builder.build(), diagnostics or Diagnostics())
    assert conversation is not None
    return linearize(conversation, include_forks=False).messages()[1].blocks


def test_a_drawing_the_markdown_left_out_goes_back_where_it_was() -> None:
    """The main purpose: a drawing that the Markdown version lacks is shown at its place.

    Such drawings used to be missing without a word, so a note about a circuit had no
    circuit in it. This goes the whole way, from the raw reply to the converted picture.
    """
    # Arrange: a box and a caption around the drawing, as in real replies, and text on both
    # sides to show the place. The box itself must leave nothing behind.
    markup = (
        f"Here it is.\n\n<box gap={{2}}>\n  {DOTS}\n  <caption>Two dots.</caption>\n</box>\n\nDone."
    )
    # Act: read it like any reply of an export.
    diagnostics = Diagnostics()
    before, drawing, after = _blocks(markup, "Here it is.\n\nDone.", diagnostics)
    # Assert: it stands between the two sentences, with its source and its caption.
    assert (before.text.strip(), after.text.strip()) == ("Here it is.", "Done.")
    assert isinstance(drawing, DrawingBlock)
    assert (drawing.source, drawing.caption) == (DOTS, "Two dots.")
    # Assert: it is a picture. Both circles show that the loop was run, which a copy of the
    # source would not have. The white background keeps its dark lines visible in a dark
    # theme.
    assert drawing.svg is not None
    assert '<circle cx="5"' in drawing.svg
    assert '<circle cx="15"' in drawing.svg
    assert 'style="background:#ffffff"' in drawing.svg
    assert diagnostics.counters["drawings"] == 1


# Arrange: each case has its own reason, which is its name. "first" has nothing in front of
# the drawing, "place unknown" has no line in common, "whole lines only" has "A" in another
# line too, and in "written in another way" only the letters are the same.
@pytest.mark.parametrize(
    ("markup", "fallback", "expected"),
    [
        (f"{DOTS}\n\nEnd.", "End.", f"{DOTS}\n\nEnd."),
        (f"A\n\n{DOTS}\n\n{DOTS}\n\nB", "A\n\nB", f"A\n\n{DOTS}\n\n\n\n{DOTS}\n\n\n\nB"),
        (f"Not there\n\n{DOTS}", "Other words", f"Other words\n\n{DOTS}"),
        (
            f"x = 1\n\n{DOTS}",
            "```\nx = 1\n\ny\n```\nEnd",
            f"```\nx = 1\n\ny\n```\n\n\n{DOTS}\n\nEnd",
        ),
        (f"A\n\n{DOTS}", f"A\n\n{DOTS}", f"A\n\n{DOTS}"),
        (f"A\n\n{DOTS}\n\nB", "An intro\n\nA\n\nB", f"An intro\n\nA\n\n{DOTS}\n\n\n\nB"),
        (f"<b>A</b> *b*\n\n{DOTS}\n\nB", "**A** b\n\nB", f"**A** b\n\n{DOTS}\n\n\n\nB"),
        (
            f"The <svg> tag:\n\n{DOTS}\n\nEnd",
            "The <svg> tag:\n\nEnd",
            f"The <svg> tag:\n\n{DOTS}\n\n\n\nEnd",
        ),
    ],
    ids=[
        "first",
        "two in a row",
        "place unknown",
        "never inside code",
        "already there",
        "whole lines only",
        "written in another way",
        "after words about a tag",
    ],
)
def test_where_a_missing_drawing_goes(markup: str, fallback: str, expected: str) -> None:
    """Each drawing goes behind the paragraph that came before it, however that is written.

    The two versions of a reply differ in more than the drawing, and a drawing in the wrong
    place is next to words that don't belong to it. At the end it is at least not wrong, and
    never lost. The exact text is compared, since a missing blank line would join the
    drawing to a paragraph.
    """
    # Act and Assert: the whole new text, with nothing moved but the drawing.
    assert add_missing_drawings(markup, fallback) == expected


def test_a_drawing_that_is_there_or_has_no_place_does_not_move_the_others() -> None:
    """Every drawing is placed by itself, whatever happens to the others.

    Two older mistakes are covered: if the Markdown had one of the drawings, the others were
    not added, and after one without a place, all later ones went to the end too.
    """
    # Arrange: three different drawings. The first is there already, the line before the
    # second is nowhere in the Markdown, and only the third has both a line and a place.
    first, second, third = (DOTS.replace('r="4"', f'r="{n}"') for n in (1, 2, 3))
    markup = f"A\n\n{first}\n\nUnknown\n\n{second}\n\nB\n\n{third}\n\nC"
    # Act
    text = add_missing_drawings(markup, f"A\n\n{first}\n\nB\n\nC")
    # Assert: the first is not there twice, the third is behind its "B", and only the second
    # had to go to the end. The spaces between them are not the point here.
    assert text.split() == f"A {first} B {third} C {second}".split()


def test_drawings_after_the_same_line_each_go_after_their_own() -> None:
    """Two drawings after two equal lines belong to one line each.

    A reply can write "Here is the drawing:" twice. Both drawings once landed behind the
    first of the lines, so the second one announced nothing.
    """
    # Arrange: two drawings that can be told apart, and nothing else that differs.
    one, two = (f'<svg width="{n}" height="9"><g/></svg>' for n in (1, 2))
    text = f"Same\n\n{one}\n\nSame\n\n{two}\n\nEnd"
    # Act and Assert: the order of the reply is back.
    assert add_missing_drawings(text, "Same\n\nSame\n\nEnd").split() == text.split()


def test_a_drawing_shown_as_code_is_not_added_as_a_picture() -> None:
    """An example of a drawing's code must not turn into a picture as well.

    The code once stood in the note twice: as code, and as a picture that the reply never
    showed. Nobody reading it could tell that convoviz had added that.
    """
    # Arrange: the page's version has the example in ``<CodeBlock>`` and the Markdown in a
    # fence, so the same drawing is written in two ways.
    drawing = '<svg width="1" height="9"><g/></svg>'
    shown = f"```xml\n{drawing}\n```"
    code = f'<CodeBlock language="xml">{drawing}</CodeBlock>'
    # Act and Assert: the Markdown is unchanged, since nothing is missing from it.
    assert add_missing_drawings(code, shown) == shown


# Arrange: each has something before its end that looks like the end, or like the start of
# something that never ends: in an attribute, a comment, a string in an expression, or a
# drawing within the drawing. The lone brace is only text, and the last one closes itself.
@pytest.mark.parametrize(
    "drawing",
    [
        '<svg x="1"><title>a</title><g aria-label="</svg>"/></svg>',
        "<svg x='1'>{/* don't </svg> */}<g/></svg>",
        "<svg x={1}>{// can't </svg>\n}<g/></svg>",
        "<svg x={1}><text>{`${'</svg>'}`}</text></svg>",
        '<svg x="1"><!-- </svg> --><g/></svg>',
        '<svg x="1"><svg/><svg><g/></svg></svg>',
        '<svg x="1"><text>a { b</text></svg>',
        '<svg viewBox="0 0 1 1"/>',
    ],
)
def test_a_drawing_ends_at_its_own_closing_tag(drawing: str) -> None:
    """A drawing goes up to the tag that closes it, and not to the first one that looks like it.

    Ending too early leaves a broken drawing and half of its source in the note. Ending too
    late takes the words after it along.
    """
    # Act: words on both sides, right up to the drawing, show where it was cut.
    before, block, after = split_drawings(f"Before {drawing} after")
    # Assert: no character of the words or of the drawing is on the wrong side.
    assert (before, after) == ("Before ", " after")
    assert isinstance(block, DrawingBlock)
    assert block.source == drawing


# Arrange: a drawing in both kinds of code, one that was cut off, another tag with a similar
# name, and two sentences about the tag. One of these even has an attribute, so what counts
# is that there is nothing to draw in it.
@pytest.mark.parametrize(
    "text",
    [
        f"```svg\n{DOTS}\n```",
        f"Write `{DOTS}` here",
        '<svg x="1"><g>cut off',
        "<svgx></svgx>",
        "Put the shapes between <svg> and </svg> in the file.",
        'Start with <svg width="10"> and end with </svg> in the file.',
    ],
)
def test_code_and_words_about_drawings_are_left_alone(text: str) -> None:
    """Only a drawing that the reply really shows becomes one.

    A sentence such as "Put the shapes between <svg> and </svg>" was once shown as a
    picture, and the word "and" was gone.
    """
    # Act and Assert: the text comes back whole, as a single piece.
    assert split_drawings(text) == [text]


def test_marks_of_code_and_a_bare_tag_do_not_hide_a_later_drawing() -> None:
    """What is left alone must not take a real drawing with it.

    This is the other side of the test above. A backtick that is never closed or a tag in a
    sentence could hide everything up to the next one, and the drawing between them.
    """
    # Arrange and Act: a lone backtick on each side, so that they could be taken for a pair,
    # and the bare tag right before the drawing.
    parts = split_drawings(f"A lone ` mark and the <svg> tag.\n\n{DOTS}\n\nAnother ` mark.")
    # Assert: text, drawing, text.
    assert [isinstance(part, DrawingBlock) for part in parts] == [False, True, False]


# Arrange: both ways in which a caption can lack its end.
@pytest.mark.parametrize("caption", ["<caption/>", "<caption>"])
def test_a_caption_that_never_closes_takes_no_text_with_it(caption: str) -> None:
    """A caption without an end once went on to the end of the next caption.

    Everything in between was then one long caption: a sentence of the reply, and a drawing.
    """
    # Act: a sentence and a second drawing follow, whose own caption does have an end.
    parts = split_drawings(f"{DOTS}{caption}\n\nImportant.\n\n{DOTS}<caption>two</caption>")
    # Assert: the first drawing has no caption, the second keeps its own, and the sentence
    # is still text between them.
    assert [p.caption for p in parts if isinstance(p, DrawingBlock)] == ["", "two"]
    assert "Important." in str(parts[2])


# Arrange: the characters once held the place of a drawing, with its number between them.
# The numbers are one that doesn't exist, one that does, and one too long to be read.
@pytest.mark.parametrize(
    "text", ["Hi \x1c5\x1d there", "Hi \x1c0\x1d there", f"Hi \x1c{'9' * 5000}\x1d there"]
)
def test_control_characters_in_a_reply_change_nothing(text: str) -> None:
    """Control characters in a reply can't pass for a drawing.

    Drawings were once replaced by a number between two control characters. A reply that had
    these itself caused an error, and the whole message was lost.
    """
    # Act: read a reply with the characters and with one real drawing.
    diagnostics = Diagnostics()
    blocks = _blocks(f"{text}\n\n{DOTS}", f"{text}\n\n{DOTS}", diagnostics)
    # Assert: no error, the characters are still there, and there is exactly one drawing.
    assert not diagnostics.errors
    assert blocks[0].text.strip() == text
    assert len(blocks) == 2


def test_citations_after_a_drawing_stay_where_they_were() -> None:
    """The positions of citations count from the start of the untouched reply.

    If the drawing is taken out first, every position behind it is wrong: the mark lands at
    other words, and some of them are deleted. The second reply is about the list of sources
    at the end, which once cut off a drawing right before it.
    """
    # Arrange: a citation at a word behind the drawing, found by its position alone. Then a
    # second reply that ends with its drawing and has a list of sources.
    text = f"{DOTS}\n\nkappa lambda mu"
    at = text.index("lambda")
    url = "https://example.org/a"
    builder = ConversationBuilder()
    builder.user("draw")
    citation = {"start_ix": at, "end_ix": at + 7, "metadata": {"url": url, "title": "T"}}
    footnote = {"type": "sources_footnote", "sources": [{"url": f"{url}2", "title": "U"}]}
    builder.assistant(text, metadata={"citations": [citation]})
    builder.assistant(f"Hello.\n\n{DOTS}", metadata={"content_references": [footnote]})
    # Act
    conversation = parse_conversation(builder.build(), Diagnostics())
    assert conversation is not None
    _, cited, footed = linearize(conversation, include_forks=False).messages()
    # Assert: exactly the cited word was replaced, and its neighbors are whole.
    assert isinstance(cited.blocks[0], DrawingBlock)
    assert isinstance(cited.blocks[1], TextBlock)
    assert strip_citations(cited.blocks[1].text).split() == ["kappa", "mu"]
    # Assert: the drawing of the second reply is still there, with the sources behind it.
    assert [type(block) for block in footed.blocks] == [TextBlock, DrawingBlock, TextBlock]


def _svg(inside: str, attributes: str = "") -> str | None:
    """Convert one drawing.

    Args:
        inside: What is in it.
        attributes: More of what its own tag says.

    Returns:
        The finished picture, or None if it has to stay source.
    """
    (_, block, _) = split_drawings(f'<svg viewBox="0 0 9 9" {attributes}>{inside}</svg>')
    assert isinstance(block, DrawingBlock)
    return block.svg


# What makes an element one of HTML, although it stands in a drawing.
_XHTML = 'xmlns="http://www.w3.org/1999/xhtml"'


# Arrange: one way each to run a script or to load a file, most of them hidden from a simple
# search: in an animation that sets the link later, in an escaped letter of a style, in HTML
# inside the drawing, or behind a space that only Python skips. The last one can't be
# converted at all.
@pytest.mark.parametrize(
    "inside",
    [
        "<script>alert(1)</script>",
        '<g onload="alert(1)"/>',
        '<a href="javascript:alert(1)"><g/></a>',
        '<image href="https://example.org/a.png"/>',
        '<image href="data:image/svg+xml;base64,AAAA"/>',
        '<rect fill="url(https://example.org/a.svg#b)"/>',
        "<rect fill=\"url( 'https://example.org/a.svg#b')\"/>",
        "<style>@import 'https://example.org/a.css';</style>",
        "<style><g/>@import 'https://example.org/a.css';</style>",
        r"<style>{`rect {fill: \\75rl(https://example.org/a)}`}</style>",
        "<foreignObject><g/></foreignObject>",
        '<a href="#b"><set attributeName="href" to="javascript:alert(1)"/></a>',
        f'<img {_XHTML} srcset="https://example.org/a.png 1x"/>',
        f'<table {_XHTML} background="https://example.org/a.png"/>',
        '<g xml:base="https://example.org/"/>',
        "<?xml-stylesheet href='https://example.org/a.css'?><g/>",
        # Python takes these spaces away, but a browser reads them as part of a file's name.
        '<use href="&#160;#p"/>',
        '<use href="&#8195;#p"/>',
        '<rect fill="url(\u00a0#p)"/>',
        "<style>{`rect{fill:url(\u3000#p)}`}</style><rect/>",
        "{unknown}",
    ],
)
def test_a_drawing_that_could_run_or_load_something_stays_source(inside: str) -> None:
    """A saved drawing must do nothing when it is opened, without exceptions.

    A model wrote it, and a web page that the model read may have had a say. In a browser, a
    drawing like these could tell a stranger that it was opened, or run a script.
    """
    # Act and Assert: no picture, so that the note shows the source instead.
    assert _svg(inside) is None


# Arrange: the ways in which a color can name a part of the same drawing. With quotes, it
# once looked like a file from outside.
@pytest.mark.parametrize("reference", ["url(#a)", "url('#a')", "url( #a )", "url(&quot;#a&quot;)"])
def test_a_drawing_that_uses_only_itself_is_a_picture(reference: str) -> None:
    """Links within a drawing are ordinary, and must not be refused with the others.

    Without this, a check that refuses every link would pass the test above.
    """
    # Arrange: a copy, a color and an animation, which are the usual reasons for a link.
    inside = (
        f'<defs><g id="a"/></defs><use href="#a"/><rect fill="{reference}"/>'
        '<rect><animate attributeName="x" to="1"/></rect>'
    )
    # Act and Assert: it is a picture.
    assert _svg(inside) is not None


# Arrange: each one looks like something that is refused elsewhere: a link that leads up to
# its own group, an attribute with a backslash, a filter or an arrow that is used, but not
# too often. A link to click on or to an animated shape is no copy.
@pytest.mark.parametrize(
    "inside",
    [
        '<a href="#"><rect/></a>',
        '<g id="t"><a href="#t"><rect/></a></g>',
        '<circle id="c"><animate href="#c" attributeName="r" values="1;2"/></circle>',
        '<g id="my box" aria-label="C:\\files"/>',
        '<rect><animate attributeName="stroke-linecap" to="round"/></rect>',
        (
            "<style>{`.glow{filter:url(#f)} .soft{filter:blur(2px)}`}</style>"
            '<filter id="f"><feGaussianBlur stdDeviation="2"/></filter><path d="M0 0 L9 9"/>'
        ),
        '<marker id="m"><path d="M0 0"/></marker>'
        + '<path marker-end="url(#m)" d="M0 0 9 9"/>' * 99,
    ],
    ids=["empty link", "link up", "animation", "names", "animated style", "glow", "arrows"],
)
def test_a_harmless_drawing_is_a_picture(inside: str) -> None:
    """What only looks dangerous must still be shown.

    The checks refuse whatever they aren't sure about. These keep them from refusing so much
    that hardly any drawing is left.
    """
    # Act and Assert: it is a picture.
    assert _svg(inside) is not None


def _nested(link: str) -> str:
    """Make a drawing of a few lines that stands for a million shapes.

    There are six groups, and each has ten copies of the one before it.

    Args:
        link: How a copy is written, with a place for the number of the group.

    Returns:
        The inside of the drawing.
    """
    groups = "".join(f'<g id="g{n + 1}">' + link.format(n) * 10 + "</g>" for n in range(6))
    return f'<defs><g id="g0"><rect/></g>{groups}</defs><use href="#g6"/>'


# The numbers of a line with some thousands of points.
_LINE = " ".join(["1"] * 6_000)


# Arrange: each stands for far more work than its length shows. Most multiply something:
# copies of copies, or an arrow of a thousand shapes at every point. The others hide it from
# a simple count: in a style, a variable, an animation, an unusual link, a part that
# contains itself, or a picture that could unpack to any size.
@pytest.mark.parametrize(
    "inside",
    [
        _nested('<use href="#g{}"/>'),
        _nested('<use href="#%67{}"/>'),
        '<marker id="m">'
        + "<circle/>" * 1000
        + f'</marker><path marker-mid="url(#m)" d="M{_LINE}"/>',
        '<marker id="m">' + "<circle/>" * 1000 + '</marker><g style="marker:url(#m)">'
        f'<path d="M{_LINE}"/></g>',
        "<style>{`path{marker:url(#m)}`}</style>"
        '<marker id="m">' + "<circle/>" * 1000 + f'</marker><path d="M{_LINE}"/>',
        '<g id="a"><use href="#b"/></g><g id="b"><use href="#a"/></g>',
        _nested('<use href="#g&#10;{}"/>'),
        '<marker id="m">' + "<circle/>" * 1000 + '</marker><path marker-mid="url(#m)"'
        f""" style="d:path('M{_LINE}')"/>""",
        '<marker id="m">' + "<circle/>" * 1000 + '</marker><g style="--m:url(#m)">'
        f'<path style="marker-mid:var(--m)" d="M{_LINE}"/></g>',
        '<marker id="m">' + "<circle/>" * 1000 + '</marker><path id="p" marker-mid="url(#m)"/>'
        f'<animate href="#p" attributeName="d" values="M{_LINE}"/>',
        '<filter id="f"><feGaussianBlur/></filter>' + '<rect filter="url(#f)"/>' * 2_000,
        '<rect style="filter:blur(2px)"/>' * 2_000,
        '<pattern id="a"><rect/></pattern><g><set attributeName="fill" to="url(#a)"/></g>',
        (
            f"<style>{{`rect{{filter:{'url(#f) ' * 500}}}`}}</style>"
            '<filter id="f"><feGaussianBlur stdDeviation="2"/></filter><rect/>'
        ),
        f'<path id="p" d="M{_LINE}"/>' + '<use href="#p"/>' * 1_000,
        '<image href="data:image/gif;base64,AAAA"/>',
        (
            f'<filter id="f"><feMerge>{"<feMergeNode/>" * 5_000}</feMerge></filter>'
            '<rect filter="url(#f)"/>'
        ),
    ],
    ids=[
        *("copies", "encoded links", "marker", "inherited marker", "styled marker", "circle"),
        *("links with a line break", "line in a style", "marker in a variable"),
        *("animated line", "filters", "blurs", "animated paint"),
        *("a filter many times", "copies of a long line", "inline picture", "steps of a filter"),
    ],
)
def test_a_drawing_too_large_to_draw_stays_source(inside: str) -> None:
    """A drawing that would keep a browser busy for minutes stays as its source.

    Whoever opens the note would otherwise have a program that hangs, and no hint why. One
    of these had 1,345 characters and stood for about a million shapes.
    """
    # Act and Assert: no picture.
    assert _svg(inside) is None


# Arrange: no style, a style without a background, and one that sets its own.
@pytest.mark.parametrize(
    ("style", "expected"),
    [
        ("", 'style="background:#ffffff"'),
        ("style={{maxWidth:'100%'}}", 'style="background:#ffffff;max-width:100%"'),
        ('style="background:#000"', 'style="background:#000"'),
    ],
)
def test_a_picture_has_a_white_background_unless_it_sets_its_own(style: str, expected: str) -> None:
    """The drawings are made for a white page, with dark text.

    In a dark theme such text can't be read. The background was once added only if the
    drawing had no style at all, so one that set its width stayed dark on dark.
    """
    # Arrange and Act: another attribute has the text of a style in it, which must not be
    # taken for the real one.
    svg = _svg("<g/>", f"aria-label='a style=\"x\"' {style}")
    # Assert: the right background, once, in the drawing's own style.
    assert svg is not None
    assert expected in svg
    assert svg.count("background") == 1


# Arrange: each repeats something that makes a careless search start over: an opening
# without its end, or a row of signs that can be split in many ways. The names say which.
@pytest.mark.parametrize(
    "text",
    [
        '<svg x="1"><g/></svg><caption>' * 3_000,
        "`" * 20_000 + f" {DOTS}",
        "` `` ``` " * 5_000 + DOTS,
        '<svg x="1">{' * 20_000,
        '<svg x="' * 20_000,
        '<svg a="1"><text>{</text></svg>' * 10_000,
        f"<svg x='1'><style>{'url(#a' * 20_000}</style><g/></svg>",
        "<svg x='1'><style>{`"
        + "a{fill:url(#a)}" * 5_000
        + "`}</style>"
        + "<g/>" * 5_000
        + "</svg>",
        "<svg x='1'><style>{`"
        + "".join(f".a{{fill:url(#p{n});opacity:.5}}" for n in range(9_000))
        + "`}</style>"
        + "".join(f'<g class="a" id="p{n}"/>' for n in range(9_000))
        + "</svg>",
        f"<svg x='1'><path stroke-dasharray='1' d='{'1' * 200_000}{'1e' * 50_000}'/></svg>",
        "<svg x='1'><style>{`" + '"a' * 100_000 + "/*" * 50_000 + "`}</style></svg>",
        "<svg x='1'><style>{`.a{fill:red}" + " " * 200_000 + "`}</style></svg>",
        "<svg x='1'><style>{`" + "@media{a{}" * 30_000 + "`}</style></svg>",
    ],
    ids=[
        "captions",
        "ticks",
        "mixed ticks",
        "braces",
        "quotes",
        "lone braces",
        "references",
        "rules",
        "rules for one class",
        "numbers",
        "strings",
        "spaces in a style",
        "at-rules",
    ],
)
def test_long_input_is_read_quickly(text: str) -> None:
    """No reply may hold up the run, however strange it is.

    20,000 open captions once took 29 seconds. Such text can come from a reply that was cut
    off, and all the chats after it would have to wait.
    """
    # Act: both functions that read whole replies.
    start = time.perf_counter()
    split_drawings(text)
    add_missing_drawings(text, "Nothing.")
    # Assert: a time that even a slow computer keeps. If the work for each piece grew with
    # their number, these would take far longer.
    assert time.perf_counter() - start < 10


# Pieces of replies that are hard to read: marks of code, tags that are half open, and what
# starts a comment or a string. "word " is what is counted.
_PIECES = st.sampled_from(
    [
        *("word ", "\n", "\n\n", "`", "```\n", "{", "}", '"', "'", "<", ">", "/*", "//", "<!--"),
        *("\x1c0\x1d", "<svg", "<svg>", '<svg x="1">', "<svg x={1}>", "</svg>", "<g/>", DOTS),
        *("<caption>", "<caption/>", "</caption>", ":::writing{}\n", ":::\n", "<text>", "{#if"),
    ]
)


@settings(deadline=None)
@given(st.lists(_PIECES, max_size=25), st.lists(_PIECES, max_size=25))
def test_no_word_of_a_reply_is_ever_lost(reply: list[str], fallback: list[str]) -> None:
    """Whatever a reply looks like, none of its words may get lost.

    The other tests have the cases that somebody thought of. This one puts pieces together
    at random, since a lost word leaves no trace in a note.
    """
    # Act: take a random reply apart.
    text = "".join(reply)
    parts = split_drawings(text)
    # Assert: every word is in a text, a drawing or a caption.
    kept = "".join(p if isinstance(p, str) else p.source + p.caption for p in parts)
    assert kept.count("word") == text.count("word")
    # Act and Assert: with a random Markdown version too, no word of it goes away.
    markdown = "".join(fallback)
    added = add_missing_drawings(text, markdown)
    assert added.count("word") >= markdown.count("word")
    # Act and Assert: reading the two as one message causes no error, which would cost all
    # of it.
    diagnostics = Diagnostics()
    builder = ConversationBuilder()
    builder.assistant(text or "x", metadata=_dil(markdown or "x"))
    assert parse_conversation(builder.build(), diagnostics) is not None
    assert not diagnostics.errors


def test_a_drawing_in_a_writing_block_stays_as_written() -> None:
    """A drawing in a draft belongs to the text of the draft.

    A draft is one document, so a picture can't be taken out of its middle.
    """
    # Arrange and Act: a draft with nothing but a drawing in it.
    text = f':::writing{{variant="document"}}\n{DOTS}\n:::'
    (block,) = _blocks(text, text)
    # Assert: one document, with the source of the drawing.
    assert isinstance(block, DocumentBlock)
    assert DOTS in block.content


def test_a_reply_without_drawings_is_unchanged() -> None:
    """Most replies have no drawing, and for them nothing may change.

    Such a reply can have two versions as well, and only the Markdown one belongs in the
    note.
    """
    # Act and Assert: the Markdown version alone, and nothing of the tags.
    assert _blocks("<box>x</box>", "Plain.") == [TextBlock("Plain.")]


# A soft shadow as design programs write it, with all of its steps, and below it a card.
_SHADOW = (
    '<filter id="s"><feGaussianBlur in="SourceAlpha" stdDeviation="3"/><feOffset dy="2"/>'
    '<feComponentTransfer><feFuncA type="linear" slope=".3"/></feComponentTransfer>'
    '<feMerge><feMergeNode/><feMergeNode in="SourceGraphic"/></feMerge></filter>'
)
_CARD = '<g><rect width="80" height="40" rx="6"/><text>Card</text></g>'


# Arrange: what ordinary drawings have in greater number: cards with shadows, dashed lines,
# icons, shapes that are a little see-through, and styles for a few of many elements. Each
# comes close to something that the next test refuses.
@pytest.mark.parametrize(
    "inside",
    [
        _SHADOW + _CARD.replace("<rect", '<rect filter="url(#s)"') * 24,
        f"<style>{{`.card{{filter:url(#s)}}`}}</style>{_SHADOW}{_CARD * 100}"
        + _CARD.replace("<rect", '<rect class="card"') * 24,
        "<style>{`/* a card */ .a, g > .card {filter:drop-shadow(0 1px 2px #000)}`}</style>"
        + _CARD * 100
        + _CARD.replace("<rect", '<rect class="card a"') * 24,
        '<linearGradient id="p"><stop/><stop/><stop/></linearGradient>'
        + _SHADOW
        + '<rect filter="url(#s)" fill="url(#p)"/>' * 24,
        '<g stroke-dasharray="4 4">' + '<path d="M0 300H800"/>' * 50 + "</g>",
        '<rect width="300" height="200" stroke-dasharray="6"/>' * 40,
        '<circle r="100%" stroke-dasharray="2 0"/><path d="M0 0" stroke-dasharray="none"/>',
        '<g fill-opacity=".5"><rect/></g>' * 5_000,
        '<path d="M9 12l2 2 4-4m6 2a9 9 0 11-18 0 9 9 0 0118 0z"/>' * 20
        + '<line x2="200" stroke-dasharray="4 4"/>',
        "<style>{`@media (prefers-color-scheme: dark){.box{fill:#222}} .card{filter:url(#s)}`}"
        f"</style>{_SHADOW}" + _CARD.replace("<rect", '<rect class="card"') * 24,
    ],
    ids=[
        *("shadows", "shadows from a style", "a rule for some", "shadows and gradients"),
        *("dashed grid", "dashed boxes", "dashed circle", "see-through shapes"),
        *("icon beside dashes", "shadows and dark mode"),
    ],
)
def test_what_real_drawings_use_is_a_picture(inside: str) -> None:
    """The estimate of the work must let ordinary drawings pass.

    It was once so strict that 24 cards with a soft shadow were refused. The costs have been
    measured since then, and this keeps them from being guessed too high again.
    """
    # Act and Assert: it is a picture.
    assert _svg(inside) is not None


# Arrange: each has one cost many times over: large shapes, blurs, groups that are drawn
# apart first, or dashes that are extremely short for the length of the line. Several hide
# this in a style, a rule, an animation or in capital letters. The last line but one has no
# end, and the last one goes a long way and back a thousand times.
@pytest.mark.parametrize(
    "inside",
    [
        '<filter id="f"><feGaussianBlur stdDeviation="200"/></filter>'
        + '<rect width="9999" height="9999" filter="url(#f)"/>' * 60,
        '<filter id="f"><feMorphology radius="200"/></filter>'
        + '<rect width="9999" height="9999" filter="url(#f)"/>' * 12,
        '<g opacity=".5"><rect width="9999" height="9999"/><circle r="9"/></g>' * 5_000,
        "<style>{`g{mix-blend-mode:multiply}`}</style>" + "<g><rect/><circle/></g>" * 5_000,
        '<rect width="9999" height="9999" fill-opacity=".5"/>' * 60_000,
        '<g id="a"><rect/><rect/></g>' + '<use href="#a" opacity=".5"/>' * 5_000,
        '<g style="OPACITY:.5"><rect/></g>' * 5_000,
        '<rect style="mix-blend-mode:multiply"/>' * 6_000,
        '<g><rect/><animate attributeName="opacity" values="0;1"/></g>' * 5_000,
        '<g style="filter:brightness(.9)"><rect/></g>' * 2_000,
        "<style>{`.c{opacity:.5}`}</style>" + '<g class="b c"><rect/></g>' * 5_000,
        "<style>{`@media all{.c{filter:blur(2px)}}`}</style>" + '<g class="c"/>' * 60,
        (
            "<style>{`.c{fill:url(#p)}`}</style>"
            '<pattern id="p"><rect class="c"/></pattern><rect class="c"/>'
        ),
        '<path d="M0 500H1600" stroke-dasharray=".002"/>',
        '<path d="M0 500H1600" style="stroke-dasharray:1e-3 1e-3"/>',
        '<path d="M0 0H1000000" stroke-dasharray="4"/>',
        '<path d="M0 500H9" pathLength="1e6" stroke-dasharray="1"/>',
        "<style>{`path{stroke-dasharray:.002px}`}</style>" + '<path d="M0 500H1600"/>',
        '<path d="M0 500H1600" stroke-dasharray="calc(1px/999)"/>',
        '<g stroke-dasharray=".002"><circle r="100"/></g>',
        '<path d="M0 500H1600"><animate attributeName="stroke-dasharray" to=".002"/></path>',
        '<path style="stroke-dasharray/**/:.002" d="M0 500H1600"/>',
        '<path stroke-dasharray="4" d="M1e999 0L1e999 0"/>',
        '<path stroke-dasharray="4" d="M0 0Q1000 0 0 0' + "T0 0" * 1_000 + '"/>',
    ],
    ids=[
        *("blurs", "thick lines", "groups", "groups in a style", "shapes", "copies"),
        *("capital letters", "blending", "animation", "brightness", "class", "media rule"),
        *("a pattern in itself", "dashes", "dashes in a style", "long line", "counted line"),
        *("dashes from a rule", "computed dashes", "inherited dashes", "animated dashes"),
        *("dashes behind a comment", "endless line", "smooth curves"),
    ],
)
def test_a_drawing_that_fills_the_screen_too_often_is_not_a_picture(inside: str) -> None:
    """What fills the screen again and again must not become a picture.

    This is the other side of the test above. A line with very short dashes counted as one
    shape, and took a browser about 30 seconds.
    """
    # Act and Assert: it stays source.
    assert _svg(inside) is None


def test_a_long_filter_that_many_shapes_use_is_read_once() -> None:
    """A filter's cost is worked out once, however many shapes use it.

    It was once added up again for each shape: 200 million steps, only to refuse the
    drawing.
    """
    # Arrange: a filter with many steps, used by many shapes. The time is what this test is
    # about, since a single use is refused already.
    steps = "<feOffset/>" * 10_000
    shapes = '<rect filter="url(#f)"/>' * 20_000
    # Act and Assert: it is refused, and at once.
    start = time.perf_counter()
    assert _svg(f'<filter id="f">{steps}</filter>{shapes}') is None
    assert time.perf_counter() - start < 5


def test_the_note_shows_the_saved_drawing(tmp_path: Path) -> None:
    """The whole way, from an export to a note that shows its pictures.

    The parts can each be right, and the link in the note still lead nowhere.
    """
    # Arrange: a reply that was made twice. The first one is on another branch, whose
    # drawings are in the note too and need files of their own, although the captions are
    # the same.
    builder = ConversationBuilder(conversation_id="1a2b3c4d-0000-4000-8000-000000000001")
    prompt = builder.user("draw")
    markup = f"First.\n\n{DOTS}\n<caption>Two dots</caption>\n\nLast."
    other = markup.replace("[5, 15]", "[7]")
    builder.assistant(other, parent=prompt, metadata=_dil("First.\n\nLast."))
    builder.assistant(markup, parent=prompt, metadata=_dil("First.\n\nLast."))
    # Act: write the archive as a real run does.
    source = ExportSource.open(write_export(tmp_path / "export.zip", [builder.build()]), tmp_path)
    out = tmp_path / "out"
    Writer(out, RenderOptions(), Diagnostics()).write(load_export([source], Diagnostics()))

    # Assert: two files, named by the caption and the chat, so that they can be told apart.
    saved = sorted(p.name for p in (out / "conversations").rglob("*.svg"))
    assert len(saved) == 2
    assert all(n.startswith("Two dots (1a2b3c4d-") and n.endswith(").svg") for n in saved)
    # Assert: the note shows both beside it, where VS Code finds them, with their captions,
    # and no source is left in the text.
    (note,) = (out / "conversations").rglob("*.md")
    text = note.read_text(encoding="utf-8")
    assert text.count("![Two dots](drawings/Two%20dots") == 2
    assert all((note.parent / "drawings" / name).is_file() for name in saved)
    assert text.count("*Two dots*") == 2
    assert "<svg" not in text


# Arrange: a size that is empty, a word, zero, and one with a word among its numbers.
@pytest.mark.parametrize("size", ["", "none", "0 0", "-1 -1 nan 9"])
def test_a_drawing_without_a_real_size_does_not_cost_the_reply(size: str) -> None:
    """A drawing without a usable size once cost the whole reply.

    The estimate for dashed lines takes the largest number of the size. Without any number
    there was an error, which was caught only for the whole message. It happened without any
    dashes, too.
    """
    # Arrange and Act: text on both sides shows that the reply is still there.
    drawing = f'<svg viewBox="{size}"><rect width="3" height="3"/></svg>'
    before, block, after = split_drawings(f"Look.\n\n{drawing}\n\nBye.")
    # Assert: the text and the source are whole. Whether it is a picture is left open, since
    # that depends on what the size is.
    assert isinstance(before, str)
    assert isinstance(after, str)
    assert (before.strip(), after.strip()) == ("Look.", "Bye.")
    assert isinstance(block, DrawingBlock)
    assert block.source == drawing


# Arrange: rows of digits that a careless pattern can split at any place, and one arc that
# is only a little wrong: a 2 where only 0 or 1 is allowed.
@pytest.mark.parametrize("arc", ["9" * 200_000, "1 " * 100_000, "1.1" * 60_000, "5 5 0 2 1 9 9"])
def test_a_broken_arc_is_read_quickly(arc: str) -> None:
    """A broken arc must be found to be broken without trying every way to split its digits.

    One of 40 digits took 1.3 seconds and one of 100 never seemed to end, for a line with
    dashes. How long such a line is can't be known, so it stays source.
    """
    # Act and Assert: refused, and at once, for 200,000 digits as well.
    start = time.perf_counter()
    assert _svg(f'<path stroke-dasharray="4" d="M0 0 A{arc}"/>') is None
    assert time.perf_counter() - start < 5


# Arrange: the short forms that icons use: no space after the two numbers that are 0 or 1, a
# sign or a dot instead of a space, and two arcs in a row.
@pytest.mark.parametrize(
    "arcs", ["5 5 0 0 1 9 9", "5,5,0,01 9,9", "5 5 0 019-9", ".5.5 0 11.5.5 5 5 0 0 1 9 9 "]
)
def test_an_arc_without_all_its_spaces_is_read(arcs: str) -> None:
    """An arc in its short form is a real arc.

    Reading strictly must not go so far that ordinary icons are refused.
    """
    # Act and Assert: with dashes, so that the length of the arc is really worked out, it is
    # a picture.
    assert _svg(f'<path stroke-dasharray="4" d="M0 0 a{arcs}z"/>') is not None


# Arrange: lengths that can be worked out by hand. The handle of the first curve is 1,000 to
# the right, so each smooth curve after it has one 1,000 to the left or right, and goes there
# and back. After a line or a closed path there is nothing to mirror, and the curve is as long
# as the straight way. In the last one, "S" mirrors the second of two handles.
@pytest.mark.parametrize(
    ("path", "length"),
    [
        ("M0 0Q1000 0 0 0T0 0T0 0", 6_000),
        ("M0 0q1000 0 0 0t0 0 0 0", 6_000),
        ("M0 0Q1000 0 0 0L0 0T30 40", 2_050),
        ("M0 0Q1000 0 0 0ZT30 40", 2_050),
        ("M0 0C0 0 1000 0 0 0S0 0 0 0", 4_000),
    ],
)
def test_a_smooth_curve_is_as_long_as_its_mirrored_handle(path: str, length: int) -> None:
    """A smooth curve can be long although it ends where it starts.

    Its first handle isn't written, and the way was guessed from the points that are. For
    ``T0 0`` that gave nothing at all, however long the curve was.
    """
    # Act and Assert
    assert _path_length(path) == length


# Arrange: a texture with a number that SVG allows, written in an unusual way: with a plus
# sign, with more zeros than are looked at, or both with spaces around them.
@pytest.mark.parametrize("octaves", ["500", "+500", "000000000500", " +0500 "])
def test_every_way_to_write_a_number_of_octaves_counts(octaves: str) -> None:
    """A texture is computed anew for each octave, so the number has to be understood.

    One that wasn't counted as no extra work, and the drawing became a picture.
    """
    # Act and Assert: it stays source, and the same drawing with one octave is a picture, so
    # it is the number that decides.
    texture = '<filter id="f"><feTurbulence numOctaves="{}"/></filter><rect filter="url(#f)"/>'
    assert _svg(texture.format(octaves)) is None
    assert _svg(texture.format("+1")) is not None


_WORDS = "Words that are dashed. "


# Arrange: letters whose outlines have very many dashes. The pattern or the size comes from
# each place that can set it: the text, a group, a copy, a style, a rule or an animation.
@pytest.mark.parametrize(
    "inside",
    [
        f'<text stroke-dasharray=".01">{_WORDS}</text>',
        f'<g style="stroke-dasharray:.01"><text>A<tspan>{_WORDS}</tspan></text></g>',
        f"<style>{{`text{{stroke-dasharray:.01}}`}}</style><text>{_WORDS}</text>",
        f'<defs><text id="t">{_WORDS}</text></defs><use href="#t" stroke-dasharray=".01"/>',
        f'<text>{_WORDS}<animate attributeName="stroke-dasharray" to=".01"/></text>',
        f'<text stroke-dasharray="1" font-size="9999">{_WORDS}</text>',
        f'<text stroke-dasharray="1" style="font:bold 9999px Arial">{_WORDS}</text>',
        f'<text stroke-dasharray="1" style="font-size:calc(1px*9999)">{_WORDS}</text>',
        f'<style>{{`.a{{stroke-dasharray:.01}}`}}</style><g class="a"><text>{_WORDS}</text></g>',
    ],
    ids=[
        *("text", "group", "rule", "copy", "animation", "size", "short form", "computed size"),
        "rule for a group",
    ],
)
def test_dashed_text_is_counted(inside: str) -> None:
    """A browser draws every dash of a letter's outline, as it does for a line.

    Only lines were counted, so dashed text could take any time to show.
    """
    # Act and Assert: it stays source.
    assert _svg(inside) is None


# Arrange: much text beside a finely dotted line, which isn't dashed itself, with the pattern
# on the line or in a rule that only lines have; dashed text of an ordinary kind; and a weight
# of 900, which is no size.
@pytest.mark.parametrize(
    "inside",
    [
        '<path d="M0 0H300" stroke-dasharray="1 1"/>' + f"<text>{_WORDS}</text>" * 200,
        "<style>{`.grid{stroke-dasharray:1 1}.big{font-size:40px}`}</style>"
        '<path class="grid" d="M0 0H300"/>' + f"<text>{_WORDS}</text>" * 200,
        f'<g stroke-dasharray="4 4"><text font-size="14">{_WORDS}</text></g>' * 20,
        f'<text stroke-dasharray="4" style="font:900 12px/1.5 Arial">{_WORDS}</text>' * 20,
        '<g stroke-dasharray="4 4" font-size="calc(1px)"><text/><path d="M0 0H9"/></g>',
    ],
    ids=["text beside a line", "rule for lines", "text in a group", "heavy letters", "no letters"],
)
def test_ordinary_text_beside_dashes_is_a_picture(inside: str) -> None:
    """Counting dashed text must not refuse a drawing that only has both, text and dashes."""
    # Act and Assert: it is a picture.
    assert _svg(inside) is not None
