"""Layout components in ChatGPT's replies, turned into Markdown (all made up)."""

from __future__ import annotations

import time

import pytest
from factory import ConversationBuilder
from hypothesis import given, settings
from hypothesis import strategies as st

from convoviz.chatgpt.layout import split_layout
from convoviz.chatgpt.parse import parse_conversation
from convoviz.diagnostics import Diagnostics
from convoviz.model import DocumentBlock, DrawingBlock, PagesBlock, ReasoningBlock, TextBlock
from convoviz.render import RenderOptions, render_conversation
from convoviz.tree import linearize


def _markdown(text: str) -> str:
    (only,) = split_layout(text)
    assert isinstance(only, str)
    return only


def _blocks(markup: str, metadata: dict | None = None) -> list:
    builder = ConversationBuilder()
    builder.user("hello")
    builder.assistant(markup, metadata=metadata or {})
    conversation = parse_conversation(builder.build(), Diagnostics())
    assert conversation is not None
    return linearize(conversation, include_forks=False).messages()[1].blocks


def _note(markup: str, metadata: dict | None = None) -> str:
    """What the reader of the note gets for a reply."""
    builder = ConversationBuilder()
    builder.user("hello")
    builder.assistant(markup, metadata=metadata or {})
    conversation = parse_conversation(builder.build(), Diagnostics())
    assert conversation is not None
    text = render_conversation(conversation, RenderOptions(), lambda _: None).text
    return text.split("ChatGPT", 1)[1].split("\n\n", 1)[1].strip()


@pytest.mark.parametrize(
    ("markup", "markdown"),
    [
        pytest.param("Plain **words**.", "Plain **words**.", id="no-markup"),
        pytest.param(
            '<box border padding={{x:1,y:3}}>\n  <title size="lg">Oats</title>\n'
            '  <text color="secondary">With milk.</text>\n  <caption>Serves one.</caption>\n</box>',
            "**Oats**\n\nWith milk.\n\n*Serves one.*",
            id="styles",
        ),
        pytest.param(
            "<box>\n  <box>\n    ## Head\n\n    - one\n      - two\n  </box>\n</box>",
            "## Head\n\n- one\n  - two",
            id="indentation-of-the-markup-goes-and-of-lists-stays",
        ),
        pytest.param(
            '<row><text>Rice</text><text weight="medium">1 cup</text></row>',
            "Rice · **1 cup**",
            id="short-row",
        ),
        pytest.param(
            "<grid columns={2}>\n  <grid-item><title>7</title><text>days</text></grid-item>\n"
            "  <grid-item><title>4</title><text>weeks</text></grid-item>\n</grid>",
            "- **7** · days\n- **4** · weeks",
            id="short-grid",
        ),
        pytest.param(
            '<Entity category="book" value="Mother of Pearl"/> is by <Entity value="A. Nobody"/>.',
            "Mother of Pearl is by A. Nobody.",
            id="entity",
        ),
        pytest.param(
            'Try <Entity category="product" value={turn1product0.title}/> today.',
            "Try product today.",
            id="entity-looked-up-when-shown",
        ),
        pytest.param(
            '<Link url="https://example.com/a?utm_source=chatgpt.com">the page</Link> and '
            '<Link url="https://example.com/b" title="Page B"/>',
            "[the page](https://example.com/a) and [Page B](https://example.com/b)",
            id="links",
        ),
        pytest.param(
            '<Link url="javascript:alert(1)" title="No"/>', "No", id="link-that-is-not-a-web-page"
        ),
        pytest.param(
            'It is so.<Cite ref="turn0search1"/> <FileCite ref="x"/>Next.',
            "It is so. Next.",
            id="unknown-sources",
        ),
        pytest.param("a\n<divider/>\nb", "a\n\n---\n\nb", id="divider"),
        pytest.param(
            '<list marker="number"><list-item>One</list-item><list-item>Two</list-item></list>',
            "1. One\n2. Two",
            id="numbered-list",
        ),
        pytest.param(
            '<AsyncImage query="a red kite" aspectRatio="4:5"/>',
            "*(A picture from the web was here: a red kite.)*",
            id="picture",
        ),
        pytest.param(
            '<MapWidgetV2 points={[{"name":"Pier"},{"ref":"turn1business0"}]}/>',
            "*(A map was here: Pier.)*",
            id="map",
        ),
        pytest.param(
            "<math block value={String.raw`\\frac{1}{2}`}/>", "$$\\frac{1}{2}$$", id="math"
        ),
        pytest.param('<text note="a > b">5 > 4</text>', "5 > 4", id="greater-than-in-an-attribute"),
        pytest.param(
            'One.<Cite ref="turn0search1"> Two.\n\nThree.', "One. Two.\n\nThree.", id="open-cite"
        ),
        pytest.param('<Entity value="Rome"> is old.', "Rome is old.", id="open-entity"),
        pytest.param("<box gap={2}>\nCut off", "Cut off", id="open-box"),
        pytest.param(
            "<text>x</text>\n\nA Vec<box> or a <list>, see <math><mi>x</mi></math>.",
            "x\n\nA Vec<box> or a <list>, see <math><mi>x</mi></math>.",
            id="names-in-a-sentence",
        ),
        pytest.param(
            "<box><title>Oats</title><text>With milk.</text><text>Hot.</text></box>",
            "**Oats**\n\nWith milk.\n\nHot.",
            id="neighbors-on-one-line",
        ),
        pytest.param(
            'Rate <icon name="s"/><text>five</text> now. See <icon/>**Bold**.',
            "Rate five now. See **Bold**.",
            id="space-before-an-icon",
        ),
        pytest.param(
            '<text>The <text weight="bold">Price:</text>5 dollars</text>',
            "The **Price:** 5 dollars",
            id="emphasis-before-a-letter",
        ),
        pytest.param(
            "<Link url='https://example.com/b' title='Page B'/> <Entity value='A > B'/> z",
            "[Page B](https://example.com/b) A > B z",
            id="single-quotes",
        ),
        pytest.param('<Entity value={"Rock \\"n\\" Roll"}/>', 'Rock "n" Roll', id="escaped-quotes"),
        pytest.param(
            '<math block={false} value={"x^2"}/> is <Link url="mailto:a@example.com"/>',
            "\\(x^2\\) is [mailto:a@example.com](mailto:a@example.com)",
            id="inline-math-and-mail",
        ),
        pytest.param(
            "<text>Use `{#each}` or {@link Foo}.</text>",
            "Use `{#each}` or {@link Foo}.",
            id="talk-about-loops",
        ),
        pytest.param("A <b>bold</b> <br> word", "A <b>bold</b> <br> word", id="html-stays"),
    ],
)
def test_components_become_markdown(markup: str, markdown: str) -> None:
    assert _markdown(markup) == markdown


def test_a_table_keeps_its_columns() -> None:
    markup = (
        "<table>\n"
        "  <table-row><table-cell> </table-cell>"
        '<table-cell align="end">Cost</table-cell></table-row>\n'
        "  <table-row><table-cell>A | B</table-cell><table-cell>$5</table-cell></table-row>\n"
        "</table>"
    )
    assert _markdown(markup) == "|  | Cost |\n| --- | ---: |\n| A \\| B | $5 |"


def test_a_table_without_a_header_gets_an_empty_one() -> None:
    row = "<table-row><table-cell>{}</table-cell><table-cell>{}</table-cell></table-row>"
    markup = f"<table>{row.format('1 hand', '4 fingers')}{row.format('1 arm', '9 hands')}</table>"
    assert _markdown(markup) == (
        "|  |  |\n| --- | --- |\n| 1 hand | 4 fingers |\n| 1 arm | 9 hands |"
    )


@pytest.mark.parametrize(
    "code",
    [
        pytest.param("```html\n<box>\n  <text>hi</text>\n</box>\n```", id="fenced"),
        pytest.param("Write `<text>hi</text>` there.", id="inline"),
    ],
)
def test_code_is_not_touched(code: str) -> None:
    assert _markdown(code) == code
    assert code in _markdown(f"{code}\n\n<box>\n  <text>x</text>\n</box>")


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("<table>\n<tr><td>1</td></tr>\n<caption>x</caption></table>", id="html-table"),
        pytest.param("Add #include <list> at the top.\n\n1. a\n2. b", id="include"),
        pytest.param("Use Vec<box> or List<row>; press <escape>.", id="generics"),
        pytest.param("A List<Entity> holds rows and Array<Link> links.", id="type-names"),
        pytest.param('<button onclick="go()">Go</button>', id="html-button"),
        pytest.param("Write `<CodeBlock language='py'>` and `</CodeBlock>`.", id="code-block"),
        pytest.param("Write `<WritingBlock>` and `</WritingBlock>`.", id="writing-block"),
    ],
)
def test_text_without_the_markup_is_unchanged(text: str) -> None:
    assert split_layout(text) == [text]


def test_a_list_keeps_its_code_and_a_line_its_break() -> None:
    text = "1. One\n\n   ```py\n   x = 1\n   ```\n\n2. Two  \n   more"
    assert _markdown(f"{text}\n\n<text>end</text>") == f"{text}\n\nend"


def test_code_in_a_list_item_stays_in_it() -> None:
    markup = "<list>\n  <list-item>One\n    ```py\n    x = 1\n    ```\n  </list-item>\n</list>"
    assert _markdown(markup) == "- One\n  ```py\n  x = 1\n  ```"


@pytest.mark.parametrize(
    "code",
    [
        "- ```html\n  <box>\n\n\n  <text>hi</text>\n  ```",
        "1. ```py\n   x = 1\n\n\n   y = 2\n   ```",
        "> ```html\n> <text>hi</text>\n> ```",
        "- a\n  - ```py\n    x\n    ```",
        "```md\n    ```\n    <text>hi</text>\n```",
        "- ```py\n  x\n\n  y\n  ```\n- b",
    ],
)
def test_code_is_the_same_wherever_it_starts(code: str) -> None:
    after = 'After **x** <Entity value="y"/> end'
    assert _markdown(f"{code}\n\n{after}") == f"{code}\n\nAfter **x** y end"


@pytest.mark.parametrize(
    ("markup", "expected"),
    [
        pytest.param(
            "<table><table-body><table-row><table-cell>A</table-cell>note words</table-row>"
            "<caption>Below</caption></table-body></table>",
            "|  |\n| --- |\n| A |\n\nnote words\n\n*Below*",
            id="words-in-no-cell",
        ),
        pytest.param("<table-row>words</table-row>", "|  |\n| --- |\n| words |", id="only-a-row"),
        pytest.param(
            "<table-cell>x\n```py\ny = 1\n```\n</table-cell>",
            "x\n```py\ny = 1\n```",
            id="only-a-cell",
        ),
        pytest.param(
            '<AsyncImage query="x">a caption</AsyncImage>',
            "*(A picture from the web was here: x.)*\n\na caption",
            id="caption-of-a-picture",
        ),
        pytest.param(
            '<AsyncImageGroup query={["x","y"]}/>',
            "*(Pictures from the web were here: x; y.)*",
            id="several-pictures",
        ),
        pytest.param(
            '<Entity value="x"/> is in List<Entity> and <Link> too.',
            "x is in List<Entity> and <Link> too.",
            id="names-of-types",
        ),
    ],
)
def test_no_words_are_lost_or_doubled(markup: str, expected: str) -> None:
    assert _markdown(markup) == expected


def test_a_code_block_owns_everything_up_to_its_end() -> None:
    markup = (
        "<CodeBlock>\nrun: |\n    ```\n    a\n    ```\n```py\n</CodeBlock>\n\n<text>After.</text>"
    )
    assert _markdown(markup) == ("````\nrun: |\n    ```\n    a\n    ```\n```py\n````\n\nAfter.")


def test_code_in_a_table_goes_below_it() -> None:
    markup = (
        "<table><table-row><table-cell>A</table-cell><table-cell>\n```py\nx = 1\n```\n"
        "</table-cell></table-row><table-row>All words</table-row></table>"
    )
    assert _markdown(markup) == (
        "|  |  |\n| --- | --- |\n| A | *(code below)* |\n| All words |  |\n\n```py\nx = 1\n```"
    )


def test_code_inside_a_component_is_unindented_and_kept() -> None:
    markup = "<box>\n  ```python\n  if x:\n      <text>\n  ```\n</box>"
    assert _markdown(markup) == "```python\nif x:\n    <text>\n```"


def test_a_code_block_component_becomes_a_fence_longer_than_the_one_inside() -> None:
    markup = '<CodeBlock language="markdown">\n```\nx\n```\n</CodeBlock>'
    assert _markdown(markup).strip() == "````markdown\n```\nx\n```\n````"


def test_a_chart_becomes_a_table() -> None:
    markup = (
        '<Chart content={{"chartType":"bar","meta":{"title":"Sales"},"xKey":"year",'
        '"series":[{"dataKey":"n","label":"Sold","valuePrefix":"$"}],'
        '"data":[{"year":"2025","n":3}]}}/>'
    )
    text = _markdown(markup)
    assert "**Sales**" in text
    assert "| 2025 | $3 |" in text


def test_a_part_that_computes_what_it_shows_is_kept_as_its_source() -> None:
    markup = (
        "Before.\n\n<box>\n  {#each [1, 2] as n}\n    <text>{n}</text>\n  {/each}\n</box>\n\nAfter."
    )
    text = _markdown(markup)
    assert text.startswith("Before.\n\n<details>\n<summary>Interactive part (source)</summary>")
    assert "```jsx\n<box>\n  {#each [1, 2] as n}" in text
    assert text.endswith("</details>\n\nAfter.")


def test_a_drawing_in_a_box_stays_between_its_neighbors() -> None:
    svg = '<svg viewBox="0 0 9 9"><circle cx="4" cy="4" r="3"/></svg>'
    before, drawing, after = split_layout(
        f"<box>\n  <text>One</text>\n  {svg}\n  <text>Two</text>\n</box>"
    )
    assert isinstance(before, str)
    assert isinstance(after, str)
    assert isinstance(drawing, DrawingBlock)
    assert (before.strip(), after.strip()) == ("One", "Two")


def test_a_writing_block_is_a_document() -> None:
    markup = 'Here:\n\n<WritingBlock id="1" variant="email" subject="Hi">\nDear A,\n</WritingBlock>'
    blocks = _blocks(markup)
    document = next(b for b in blocks if isinstance(b, DocumentBlock))
    assert document.content.strip() == "Dear A,"
    assert "<WritingBlock" not in "".join(b.text for b in blocks if isinstance(b, TextBlock))


def test_a_draft_is_markdown_and_ends_where_its_tag_does() -> None:
    markup = (
        '<text>Pre\n<WritingBlock variant=\'email\' subject={"Say \\"hi\\""}>\n'
        '<text>Hi <Entity value="Bob"/></text>\n:::\n```\nx\n</WritingBlock>\nPost</text>'
    )
    before, draft, after = _blocks(markup)
    assert (before.text.strip(), after.text.strip()) == ("Pre", "Post")
    assert isinstance(draft, DocumentBlock)
    assert (draft.kind, draft.title) == ("Email", 'Say "hi"')
    assert draft.content == "Hi Bob\n\n:::\n```\nx\n```"


def test_a_writing_block_in_code_is_left_alone() -> None:
    text = "```\n<WritingBlock>\nx\n</WritingBlock>\n```"
    assert split_layout(text) == [text]


def _groups(ref_id: dict | None) -> dict:
    entry = {"url": "https://example.com/a", "title": "Page A"}
    if ref_id:
        entry["ref_id"] = ref_id
    return {"search_result_groups": [{"domain": "example.com", "entries": [entry]}]}


def test_a_cite_tag_that_can_be_matched_is_a_footnote() -> None:
    ref_id = {"turn_index": 0, "ref_type": "search", "ref_index": 1}
    (block,) = _blocks('So it is.<Cite ref="turn0search1"/>', _groups(ref_id))
    assert isinstance(block, TextBlock)
    assert [s.url for s in block.sources] == ["https://example.com/a"]


def test_pages_are_listed_when_cite_tags_cannot_be_matched() -> None:
    text, pages = _blocks('So it is.<Cite refs={["turn0search1"]}/>', _groups(None))
    assert text.text == "So it is."
    assert isinstance(pages, PagesBlock)
    assert [p.title for p in pages.pages] == ["Page A"]


def test_a_note_in_the_reasoning_panel_is_markdown_too() -> None:
    (block,) = _blocks(
        "<box>\n  <text>Looking.</text>\n</box>", {"is_thinking_preamble_message": True}
    )
    assert block == ReasoningBlock("Looking.")


@pytest.mark.parametrize(
    "markup",
    [
        pytest.param("<box>" * 20_000, id="never-closed"),
        pytest.param("</box>" * 20_000, id="never-opened"),
        pytest.param('<text a="' * 5_000, id="open-strings"),
        pytest.param("<text a={" * 5_000, id="open-braces"),
        pytest.param("<text>`" * 5_000, id="open-backticks"),
        pytest.param("<text/>" + "{#each " * 5_000, id="open-loops"),
        pytest.param("<table><table-row><table-cell>" * 3_000, id="nested-tables"),
        pytest.param("<CodeBlock>" * 10_000, id="code-blocks"),
        pytest.param("<WritingBlock>" * 10_000, id="writing-blocks"),
        pytest.param("<text>x</text>a" + " " * 100_000 + "b", id="spaces"),
        pytest.param(
            "<table><table-cell>a" + " " * 100_000 + "b</table-cell></table>", id="spaces-in-a-cell"
        ),
        pytest.param("<text>x</text>" + "{@const " * 12_000, id="declarations"),
        pytest.param("<icon/>" * 15_000, id="icons"),
        pytest.param("<CodeBlock {" * 8_000, id="unclosed-code-blocks"),
        pytest.param("<math " * 40_000, id="unclosed-math"),
        pytest.param("<box " * 40_000, id="unclosed-boxes"),
        pytest.param("<A " * 40_000, id="unclosed-names"),
        pytest.param("- " * 50_000, id="list-marks"),
        pytest.param("> " * 50_000, id="quote-marks"),
        pytest.param("<WritingBlock>a</WritingBlock>" + " " * 100_000, id="spaces-after-a-draft"),
    ],
)
def test_odd_markup_is_read_quickly(markup: str) -> None:
    start = time.perf_counter()
    split_layout(markup)
    assert time.perf_counter() - start < 2


_PIECES = st.sampled_from(
    [
        "<box>",
        "</box>",
        "<text a={1}>",
        "</text>",
        "<table>",
        "<table-row>",
        "<table-cell>",
        "</table>",
        "<row>",
        "</row>",
        "<grid>",
        "<list>",
        "<Link url='x'>",
        "`",
        "```\n",
        "\n\n",
        "{#each x as y}",
        "{/each}",
        "{@body x}",
        "<svg>",
        "</svg>",
        "<caption>",
        '"',
        "{",
        "}",
        "<WritingBlock",
        ">",
        "<CodeBlock>",
        "</CodeBlock>",
        "<escape>",
        "</escape>",
        "\n\n    ",
        "word",
        "  ",
        "|",
        "*",
        "<",
    ]
)


@settings(max_examples=300, deadline=None)
@given(st.lists(_PIECES, max_size=40).map("".join))
def test_no_markup_raises(markup: str) -> None:
    split_layout(markup)


# ------------------------------------------------------------------- literal text


@pytest.mark.parametrize(
    "code",
    [
        'a\n:::writing{variant="email"}\nHi\n:::\nb',
        'x = """a\n\n\n\nb"""',
        '<Cite ref="turn0search1"/>',
        "<box><Entity value='A'/></box>",
    ],
    ids=["draft", "blank lines", "source", "components"],
)
def test_nothing_in_a_code_block_component_is_changed(code: str) -> None:
    metadata = _groups({"turn_index": 0, "ref_type": "search", "ref_index": 1})
    assert _note(f"<CodeBlock>\n{code}\n</CodeBlock>", metadata) == f"```\n{code}\n```"


def test_indented_code_is_not_read_as_components() -> None:
    code = '    <Entity value="Alice"/>'
    assert _note(f'Write:\n\n{code}\n\nDone <Entity value="B"/>.') == f"Write:\n\n{code}\n\nDone B."


@pytest.mark.parametrize(
    ("markup", "metadata"),
    [
        ('Type <escape><Entity value="Alice"/></escape> now.', {}),
        (
            "x",
            {
                "model_dil_v2": {
                    "fallbackMarkdown": 'Type <escape><</escape>Entity value="Alice"/> now.'
                }
            },
        ),
    ],
    ids=["reply", "markdown version"],
)
def test_escaped_text_is_shown_and_not_read(markup: str, metadata: dict) -> None:
    assert _note(markup, metadata) == 'Type &lt;Entity value="Alice"/> now.'


def test_a_code_block_between_escape_tags_stays_one() -> None:
    code = "```markdown\n# Head\n    <box>\n```"
    assert _note(f"See:\n\n<escape>{code}</escape>\n\nEnd.") == f"See:\n\n{code}\n\nEnd."


def test_a_reply_cannot_forge_the_marks_of_what_is_set_aside() -> None:
    text = "a\ue2f00\ue2f1b \ue2f00\ue2f2 <text>c</text> `d`"
    assert not any("\ue2f0" <= char <= "\ue2ff" for char in _note(text))


@pytest.mark.parametrize("number", [0, 999])
def test_a_mark_that_appears_only_when_a_value_is_read_is_text(number: int) -> None:
    forged = rf"\ue2f3{number}\ue2f4fake\ue2f5 \ue2f0{number}\ue2f1"
    markup = f'Before <Entity value={{"{forged}"}}/> after.\n\n<AsyncImage query="a dog"/>'
    shown = f"Before {number}fake {number} after.\n\n*(A picture from the web was here: a dog.)*"
    assert _note(markup) == shown


def test_code_in_a_caption_or_a_picture_is_put_back() -> None:
    drawing = '<svg viewBox="0 0 9 9"><rect width="3" height="3"/></svg>'
    blocks = _blocks(f"Look.\n\n{drawing}\n<caption>The `x` axis</caption>\n\nBye.")
    (caption,) = [block.caption for block in blocks if isinstance(block, DrawingBlock)]
    assert caption.replace("\\", "") == "The `x` axis"
    shown = _note('Look.\n\n<AsyncImage query="a `b` dog"/>').replace("\\", "")
    assert shown.endswith("*(A picture from the web was here: a `b` dog.)*")


def test_a_double_line_in_the_math_of_a_table_stays_double() -> None:
    row = r"<table-cell>\(\|x\| + |y|\)</table-cell><table-cell>a | b</table-cell>"
    note = _note(f"<table><table-row>{row}</table-row></table>")
    assert r"$\Vert x\Vert  + \|y\|$ | a \| b |" in note


def test_a_mark_in_the_details_of_an_export_is_text() -> None:
    ref = {"type": "alt_text", "matched_text": "HERE", "alt": "\ue2f30\ue2f4x\ue2f5\ue2f00\ue2f1"}
    assert _note("Before HERE after.", {"content_references": [ref]}) == "Before 0x0 after."


# -------------------------------------------------------------------- lost words


def test_a_cell_across_two_columns_does_not_move_the_next() -> None:
    markup = (
        "<table><table-row><table-cell>Product</table-cell><table-cell>Cost</table-cell>"
        "<table-cell>Quantity</table-cell></table-row><table-row>"
        "<table-cell colSpan={2}>Total items</table-cell><table-cell>8</table-cell>"
        "</table-row></table>"
    )
    assert _note(markup).splitlines()[-2:] == [
        "| Product | Cost | Quantity |",
        "| Total items |  | 8 |",
    ]


def test_a_cell_across_two_rows_keeps_its_column() -> None:
    markup = (
        "<table><table-row><table-cell rowSpan={2}>Rice</table-cell><table-cell>1</table-cell>"
        "</table-row><table-row><table-cell>2</table-cell></table-row></table>"
    )
    assert _note(markup).splitlines()[-2:] == ["| Rice | 1 |", "|  | 2 |"]


def test_a_pie_chart_keeps_its_names() -> None:
    markup = (
        '<Chart content={{"chartType":"pie","nameKey":"name","valueKey":"value",'
        '"series":[{"dataKey":"value"}],'
        '"data":[{"name":"Rent","value":1000},{"name":"Food","value":250}]}}/>'
    )
    note = _note(markup)
    assert "| Rent | 1000 |" in note
    assert "| Food | 250 |" in note


def test_math_after_a_price_is_still_math() -> None:
    note = _note('It costs $5 and <math value="2+2=4"/> ok')
    assert note == "It costs \\$5 and $2+2=4$ ok"


@pytest.mark.parametrize("space", ["", " ", "\n  "])
def test_a_greater_than_sign_in_single_quotes(space: str) -> None:
    assert _markdown(f"<Entity value{space}={space}'A > B'/> z") == "A > B z"


def test_a_note_in_the_reasoning_panel_keeps_its_drawing_and_pages() -> None:
    metadata = {**_groups(None), "is_thinking_preamble_message": True}
    drawing = '<svg viewBox="0 0 9 9"><g/></svg>'
    blocks = _blocks(f'First.\n\n{drawing}\n\nThen.<Cite ref="turn9search9"/>', metadata)
    assert [type(block) for block in blocks] == [
        ReasoningBlock,
        DrawingBlock,
        ReasoningBlock,
        PagesBlock,
    ]


def test_many_code_spans_are_read_quickly() -> None:
    start = time.perf_counter()
    split_layout("<text>a</text> " + "`x` " * 100_000)
    assert time.perf_counter() - start < 2


@pytest.mark.parametrize(
    ("cell", "shown"),
    [
        (r"$\|x\| + |y|$", r"$\Vert x\Vert  + \|y\|$"),
        (r"$$\|x\|$$", r"$$\Vert x\Vert $$"),
        (r"$$ \|x\| $$", r"$$ \Vert x\Vert  $$"),
        (r"\[\|x\|\]", r"$$\Vert x\Vert $$"),
        (r"\(a \\| b\)", r"$a \\\| b$"),
        (r"`$\|x\|$`", r"`$\\|x\\|$`"),
    ],
)
def test_every_kind_of_math_in_a_table_keeps_its_lines(cell: str, shown: str) -> None:
    row = f"<table-cell>{cell}</table-cell><table-cell>b</table-cell>"
    assert f"| {shown} | b |" in _note(f"<table><table-row>{row}</table-row></table>")


@pytest.mark.parametrize("cell", [r"$5 \| $6", r"US$5 \| C$", r"$2\|x\|$"])
def test_money_in_a_table_is_no_math(cell: str) -> None:
    row = f"<table-cell>{cell}</table-cell><table-cell>b</table-cell>"
    assert "Vert" not in _note(f"<table><table-row>{row}</table-row></table>")
