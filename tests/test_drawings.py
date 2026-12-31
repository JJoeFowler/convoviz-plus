"""Drawings in ChatGPT's interactive replies (all made up)."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

import pytest
from factory import ConversationBuilder, write_export
from hypothesis import given, settings
from hypothesis import strategies as st

from convoviz.chatgpt.drawings import add_missing_drawings, split_drawings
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

DOTS = (
    '<svg viewBox="0 0 30 10" width="100%">'
    '{#each [5, 15] as x}<circle cx={x} cy="5" r="4"/>{/each}</svg>'
)


def _dil(fallback: str) -> dict:
    return {"model_dil_v2": {"fallbackMarkdown": fallback}}


def _blocks(markup: str, fallback: str, diagnostics: Diagnostics | None = None) -> list:
    builder = ConversationBuilder()
    builder.user("draw")
    builder.assistant(markup, metadata=_dil(fallback))
    conversation = parse_conversation(builder.build(), diagnostics or Diagnostics())
    assert conversation is not None
    return linearize(conversation, include_forks=False).messages()[1].blocks


def test_a_drawing_the_markdown_left_out_goes_back_where_it_was() -> None:
    markup = (
        f"Here it is.\n\n<box gap={{2}}>\n  {DOTS}\n  <caption>Two dots.</caption>\n</box>\n\nDone."
    )
    diagnostics = Diagnostics()
    before, drawing, after = _blocks(markup, "Here it is.\n\nDone.", diagnostics)
    assert (before.text.strip(), after.text.strip()) == ("Here it is.", "Done.")
    assert isinstance(drawing, DrawingBlock)
    assert (drawing.source, drawing.caption) == (DOTS, "Two dots.")
    assert drawing.svg is not None
    assert '<circle cx="5"' in drawing.svg
    assert '<circle cx="15"' in drawing.svg
    assert 'style="background:#ffffff"' in drawing.svg
    assert diagnostics.counters["drawings"] == 1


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
    assert add_missing_drawings(markup, fallback) == expected


def test_a_drawing_that_is_there_or_has_no_place_does_not_move_the_others() -> None:
    first, second, third = (DOTS.replace('r="4"', f'r="{n}"') for n in (1, 2, 3))
    markup = f"A\n\n{first}\n\nUnknown\n\n{second}\n\nB\n\n{third}\n\nC"
    text = add_missing_drawings(markup, f"A\n\n{first}\n\nB\n\nC")
    assert text.split() == f"A {first} B {third} C {second}".split()


def test_drawings_after_the_same_line_each_go_after_their_own() -> None:
    one, two = (f'<svg width="{n}" height="9"><g/></svg>' for n in (1, 2))
    text = f"Same\n\n{one}\n\nSame\n\n{two}\n\nEnd"
    assert add_missing_drawings(text, "Same\n\nSame\n\nEnd").split() == text.split()


def test_a_drawing_shown_as_code_is_not_added_as_a_picture() -> None:
    drawing = '<svg width="1" height="9"><g/></svg>'
    shown = f"```xml\n{drawing}\n```"
    code = f'<CodeBlock language="xml">{drawing}</CodeBlock>'
    assert add_missing_drawings(code, shown) == shown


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
    before, block, after = split_drawings(f"Before {drawing} after")
    assert (before, after) == ("Before ", " after")
    assert isinstance(block, DrawingBlock)
    assert block.source == drawing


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
    assert split_drawings(text) == [text]


def test_marks_of_code_and_a_bare_tag_do_not_hide_a_later_drawing() -> None:
    parts = split_drawings(f"A lone ` mark and the <svg> tag.\n\n{DOTS}\n\nAnother ` mark.")
    assert [isinstance(part, DrawingBlock) for part in parts] == [False, True, False]


@pytest.mark.parametrize("caption", ["<caption/>", "<caption>"])
def test_a_caption_that_never_closes_takes_no_text_with_it(caption: str) -> None:
    parts = split_drawings(f"{DOTS}{caption}\n\nImportant.\n\n{DOTS}<caption>two</caption>")
    assert [p.caption for p in parts if isinstance(p, DrawingBlock)] == ["", "two"]
    assert "Important." in str(parts[2])


@pytest.mark.parametrize(
    "text", ["Hi \x1c5\x1d there", "Hi \x1c0\x1d there", f"Hi \x1c{'9' * 5000}\x1d there"]
)
def test_control_characters_in_a_reply_change_nothing(text: str) -> None:
    diagnostics = Diagnostics()
    blocks = _blocks(f"{text}\n\n{DOTS}", f"{text}\n\n{DOTS}", diagnostics)
    assert not diagnostics.errors
    assert blocks[0].text.strip() == text
    assert len(blocks) == 2


def test_citations_after_a_drawing_stay_where_they_were() -> None:
    text = f"{DOTS}\n\nkappa lambda mu"
    at = text.index("lambda")
    url = "https://example.org/a"
    builder = ConversationBuilder()
    builder.user("draw")
    citation = {"start_ix": at, "end_ix": at + 7, "metadata": {"url": url, "title": "T"}}
    footnote = {"type": "sources_footnote", "sources": [{"url": f"{url}2", "title": "U"}]}
    builder.assistant(text, metadata={"citations": [citation]})
    builder.assistant(f"Hello.\n\n{DOTS}", metadata={"content_references": [footnote]})
    conversation = parse_conversation(builder.build(), Diagnostics())
    assert conversation is not None
    _, cited, footed = linearize(conversation, include_forks=False).messages()
    assert isinstance(cited.blocks[0], DrawingBlock)
    assert isinstance(cited.blocks[1], TextBlock)
    assert strip_citations(cited.blocks[1].text).split() == ["kappa", "mu"]
    assert [type(block) for block in footed.blocks] == [TextBlock, DrawingBlock, TextBlock]


def _svg(inside: str, attributes: str = "") -> str | None:
    (_, block, _) = split_drawings(f'<svg viewBox="0 0 9 9" {attributes}>{inside}</svg>')
    assert isinstance(block, DrawingBlock)
    return block.svg


_XHTML = 'xmlns="http://www.w3.org/1999/xhtml"'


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
    assert _svg(inside) is None


@pytest.mark.parametrize("reference", ["url(#a)", "url('#a')", "url( #a )", "url(&quot;#a&quot;)"])
def test_a_drawing_that_uses_only_itself_is_a_picture(reference: str) -> None:
    inside = (
        f'<defs><g id="a"/></defs><use href="#a"/><rect fill="{reference}"/>'
        '<rect><animate attributeName="x" to="1"/></rect>'
    )
    assert _svg(inside) is not None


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
    assert _svg(inside) is not None


def _nested(link: str) -> str:
    groups = "".join(f'<g id="g{n + 1}">' + link.format(n) * 10 + "</g>" for n in range(6))
    return f'<defs><g id="g0"><rect/></g>{groups}</defs><use href="#g6"/>'


_LINE = " ".join(["1"] * 6_000)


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
    assert _svg(inside) is None


@pytest.mark.parametrize(
    ("style", "expected"),
    [
        ("", 'style="background:#ffffff"'),
        ("style={{maxWidth:'100%'}}", 'style="background:#ffffff;max-width:100%"'),
        ('style="background:#000"', 'style="background:#000"'),
    ],
)
def test_a_picture_has_a_white_background_unless_it_sets_its_own(style: str, expected: str) -> None:
    svg = _svg("<g/>", f"aria-label='a style=\"x\"' {style}")
    assert svg is not None
    assert expected in svg
    assert svg.count("background") == 1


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
    start = time.perf_counter()
    split_drawings(text)
    add_missing_drawings(text, "Nothing.")
    assert time.perf_counter() - start < 10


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
    text = "".join(reply)
    parts = split_drawings(text)
    kept = "".join(p if isinstance(p, str) else p.source + p.caption for p in parts)
    assert kept.count("word") == text.count("word")
    markdown = "".join(fallback)
    added = add_missing_drawings(text, markdown)
    assert added.count("word") >= markdown.count("word")
    diagnostics = Diagnostics()
    builder = ConversationBuilder()
    builder.assistant(text or "x", metadata=_dil(markdown or "x"))
    assert parse_conversation(builder.build(), diagnostics) is not None
    assert not diagnostics.errors


def test_a_drawing_in_a_writing_block_stays_as_written() -> None:
    text = f':::writing{{variant="document"}}\n{DOTS}\n:::'
    (block,) = _blocks(text, text)
    assert isinstance(block, DocumentBlock)
    assert DOTS in block.content


def test_a_reply_without_drawings_is_unchanged() -> None:
    assert _blocks("<box>x</box>", "Plain.") == [TextBlock("Plain.")]


_SHADOW = (
    '<filter id="s"><feGaussianBlur in="SourceAlpha" stdDeviation="3"/><feOffset dy="2"/>'
    '<feComponentTransfer><feFuncA type="linear" slope=".3"/></feComponentTransfer>'
    '<feMerge><feMergeNode/><feMergeNode in="SourceGraphic"/></feMerge></filter>'
)
_CARD = '<g><rect width="80" height="40" rx="6"/><text>Card</text></g>'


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
    assert _svg(inside) is not None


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
        '<path stroke-dasharray="4" d="M1e999 0L1e999 0"/>',
    ],
    ids=[
        *("blurs", "thick lines", "groups", "groups in a style", "shapes", "copies"),
        *("capital letters", "blending", "animation", "brightness", "class", "media rule"),
        *("a pattern in itself", "dashes", "dashes in a style", "long line", "counted line"),
        *("dashes from a rule", "computed dashes", "inherited dashes", "animated dashes"),
        "endless line",
    ],
)
def test_a_drawing_that_fills_the_screen_too_often_is_not_a_picture(inside: str) -> None:
    assert _svg(inside) is None


def test_a_long_filter_that_many_shapes_use_is_read_once() -> None:
    steps = "<feOffset/>" * 10_000
    shapes = '<rect filter="url(#f)"/>' * 20_000
    start = time.perf_counter()
    assert _svg(f'<filter id="f">{steps}</filter>{shapes}') is None
    assert time.perf_counter() - start < 5


def test_the_note_shows_the_saved_drawing(tmp_path: Path) -> None:
    builder = ConversationBuilder(conversation_id="1a2b3c4d-0000-4000-8000-000000000001")
    prompt = builder.user("draw")
    markup = f"First.\n\n{DOTS}\n<caption>Two dots</caption>\n\nLast."
    # The same reply regenerated: the first one is on another branch of the chat.
    other = markup.replace("[5, 15]", "[7]")
    builder.assistant(other, parent=prompt, metadata=_dil("First.\n\nLast."))
    builder.assistant(markup, parent=prompt, metadata=_dil("First.\n\nLast."))
    source = ExportSource.open(write_export(tmp_path / "export.zip", [builder.build()]), tmp_path)
    out = tmp_path / "out"
    Writer(out, RenderOptions(), Diagnostics()).write(load_export([source], Diagnostics()))

    saved = sorted(p.name for p in (out / "conversations").rglob("*.svg"))
    assert len(saved) == 2
    assert all(n.startswith("Two dots (1a2b3c4d-") and n.endswith(").svg") for n in saved)
    (note,) = (out / "conversations").rglob("*.md")
    text = note.read_text(encoding="utf-8")
    assert text.count("![Two dots](drawings/Two%20dots") == 2
    assert all((note.parent / "drawings" / name).is_file() for name in saved)
    assert text.count("*Two dots*") == 2
    assert "<svg" not in text


@pytest.mark.parametrize("size", ["", "none", "0 0", "-1 -1 nan 9"])
def test_a_drawing_without_a_real_size_does_not_cost_the_reply(size: str) -> None:
    drawing = f'<svg viewBox="{size}"><rect width="3" height="3"/></svg>'
    before, block, after = split_drawings(f"Look.\n\n{drawing}\n\nBye.")
    assert isinstance(before, str)
    assert isinstance(after, str)
    assert (before.strip(), after.strip()) == ("Look.", "Bye.")
    assert isinstance(block, DrawingBlock)
    assert block.source == drawing


@pytest.mark.parametrize("arc", ["9" * 200_000, "1 " * 100_000, "1.1" * 60_000, "5 5 0 2 1 9 9"])
def test_a_broken_arc_is_read_quickly(arc: str) -> None:
    start = time.perf_counter()
    assert _svg(f'<path stroke-dasharray="4" d="M0 0 A{arc}"/>') is None
    assert time.perf_counter() - start < 5


@pytest.mark.parametrize(
    "arcs", ["5 5 0 0 1 9 9", "5,5,0,01 9,9", "5 5 0 019-9", ".5.5 0 11.5.5 5 5 0 0 1 9 9 "]
)
def test_an_arc_without_all_its_spaces_is_read(arcs: str) -> None:
    assert _svg(f'<path stroke-dasharray="4" d="M0 0 a{arcs}z"/>') is not None
