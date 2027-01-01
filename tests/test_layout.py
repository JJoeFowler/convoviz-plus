"""Layout components in ChatGPT's replies, turned into Markdown (all made up).

About 1,250 replies of one export were full of tags such as ``<box>``. Most tests here are
about what can go wrong without a notice: a word that is lost, a number in the wrong column,
or code that is changed. A note with such a mistake looks right.
"""

from __future__ import annotations

import time

import pytest
from factory import ConversationBuilder
from hypothesis import given, settings
from hypothesis import strategies as st

from convoviz.chatgpt.layout import split_layout
from convoviz.chatgpt.literals import attributes_of
from convoviz.chatgpt.parse import parse_conversation
from convoviz.chatgpt.textfix import Directive
from convoviz.diagnostics import Diagnostics
from convoviz.model import DocumentBlock, DrawingBlock, PagesBlock, ReasoningBlock, TextBlock
from convoviz.render import RenderOptions, render_conversation
from convoviz.tree import linearize


def _markdown(text: str) -> str:
    """Turn components into Markdown.

    Args:
        text: The reply.

    Returns:
        The Markdown. A test that uses this expects no drawing and no draft, so there must
        be only one piece.
    """
    (only,) = split_layout(text)
    assert isinstance(only, str)
    return only


def _blocks(markup: str, metadata: dict | None = None) -> list:
    """Read one reply from a made-up conversation, as a real run does.

    Args:
        markup: The reply.
        metadata: What the export says about it, such as its sources.

    Returns:
        The blocks of the reply.
    """
    builder = ConversationBuilder()
    builder.user("hello")
    builder.assistant(markup, metadata=metadata or {})
    conversation = parse_conversation(builder.build(), Diagnostics())
    assert conversation is not None
    return linearize(conversation, include_forks=False).messages()[1].blocks


def _note(markup: str, metadata: dict | None = None) -> str:
    """Work out what the reader of the note gets for a reply.

    A test that looks only at one step can't see what the next one does to its result, such
    as a backslash before a dollar sign. This goes through all of them.

    Args:
        markup: The reply.
        metadata: What the export says about it.

    Returns:
        The part of the note below the heading of the reply.
    """
    builder = ConversationBuilder()
    builder.user("hello")
    builder.assistant(markup, metadata=metadata or {})
    conversation = parse_conversation(builder.build(), Diagnostics())
    assert conversation is not None
    text = render_conversation(conversation, RenderOptions(), lambda _: None).text
    return text.split("ChatGPT", 1)[1].split("\n\n", 1)[1].strip()


# Arrange: a case for most kinds of components, and then those that once went wrong: a tag
# that is never closed, a name in angle brackets that is no tag, neighbors on one line, and
# ">" or quotes within an attribute. The names say which. The last one is ordinary HTML,
# which isn't ChatGPT's markup.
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
            '<MapWidgetV3 title="Old [port]" points={[{"name":"Pier"},{"name":"Mill_1"}]}/>',
            "*(A map was here: Old &#91;port&#93;, showing Pier, Mill\\_1.)*",
            id="map-with-a-title",
        ),
        pytest.param(
            '<MapWidgetV3 title="Pier" points={[{"name":"Pier"}]}/>',
            "*(A map was here: Pier.)*",
            id="map-of-one-place",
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
    """Each component becomes the Markdown that a person would have written for it.

    Taking the tags away is not enough: a title would be a word like any other, and
    neighbors would be glued together. The exact result is compared, since one line break
    more or less can change what Markdown makes of it.
    """
    # Act and Assert: the whole Markdown, so nothing can be added or lost either.
    assert _markdown(markup) == markdown


def test_a_table_keeps_its_columns() -> None:
    """A table is a real table, with its numbers on the right if they were."""
    # Arrange: an empty cell first, which must not be left out, or everything after it moves
    # to the left. "A | B" has the sign that ends a cell in Markdown.
    markup = (
        "<table>\n"
        "  <table-row><table-cell> </table-cell>"
        '<table-cell align="end">Cost</table-cell></table-row>\n'
        "  <table-row><table-cell>A | B</table-cell><table-cell>$5</table-cell></table-row>\n"
        "</table>"
    )
    # Act and Assert: two columns in every row, and the "|" of the text with a backslash.
    assert _markdown(markup) == "|  | Cost |\n| --- | ---: |\n| A \\| B | $5 |"


def test_a_table_without_a_header_gets_an_empty_one() -> None:
    """The first row of a table is not always its head.

    Markdown makes the first row bold and calls it the head. Here that would be "1 hand",
    which is as much a value as the one below it.
    """
    # Arrange: two rows of the same kind, with nothing that names the columns.
    row = "<table-row><table-cell>{}</table-cell><table-cell>{}</table-cell></table-row>"
    markup = f"<table>{row.format('1 hand', '4 fingers')}{row.format('1 arm', '9 hands')}</table>"
    # Act and Assert: an empty head, with both rows below it.
    assert _markdown(markup) == (
        "|  |  |\n| --- | --- |\n| 1 hand | 4 fingers |\n| 1 arm | 9 hands |"
    )


# Arrange: an example of the components themselves, as code of its own and in a sentence.
@pytest.mark.parametrize(
    "code",
    [
        pytest.param("```html\n<box>\n  <text>hi</text>\n</box>\n```", id="fenced"),
        pytest.param("Write `<text>hi</text>` there.", id="inline"),
    ],
)
def test_code_is_not_touched(code: str) -> None:
    """Code that shows a component must still show it.

    Somebody who asks how these tags are written needs to see them in the note.
    """
    # Act and Assert: alone, it doesn't count as markup at all.
    assert _markdown(code) == code
    # Act and Assert: with real markup in the same reply, only that is translated. This is
    # the harder case, since the whole reply is read then.
    assert code in _markdown(f"{code}\n\n<box>\n  <text>x</text>\n</box>")


# Arrange: everything that looks like the markup and isn't: HTML with the same tag names, a
# line of C, names of types, and tags that are only mentioned as code.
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
    """A reply that doesn't use the markup is not touched.

    Older replies don't have it, but some have words in angle brackets. Reading these as
    tags once made them disappear.
    """
    # Act and Assert: one piece, the same to the letter.
    assert split_layout(text) == [text]


def test_a_list_keeps_its_code_and_a_line_its_break() -> None:
    """What Markdown itself means by spaces must be kept.

    Two spaces at the end of a line are a line break, and those in front of a line keep it
    in its list. A cleanup that trims every line would destroy both.
    """
    # Arrange: code within a list, and a line that ends with two spaces.
    text = "1. One\n\n   ```py\n   x = 1\n   ```\n\n2. Two  \n   more"
    # Act and Assert: a component after it makes sure that the reply is read as markup.
    assert _markdown(f"{text}\n\n<text>end</text>") == f"{text}\n\nend"


def test_code_in_a_list_item_stays_in_it() -> None:
    """Code in an item of a list moves only as far as the markup was indented.

    Moving it to the left edge, as was once done, ends the list at the code.
    """
    # Arrange: the code is indented by the item, and has its own place in it.
    markup = "<list>\n  <list-item>One\n    ```py\n    x = 1\n    ```\n  </list-item>\n</list>"
    # Act and Assert: two spaces are left, which is what keeps it in the item.
    assert _markdown(markup) == "- One\n  ```py\n  x = 1\n  ```"


# Arrange: code that starts on the line of a list mark, an inner one, or a quote. One starts
# at the left edge and has a line in it that looks like the end but is indented too far, two
# have two blank lines in a row, and one has a list after it.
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
    """Code starts also behind the mark of a list or a quote.

    When that wasn't recognized, tags inside the code were removed, and the rest of the
    reply was taken for code instead.
    """
    # Arrange: a sentence with real markup behind the code.
    after = 'After **x** <Entity value="y"/> end'
    # Act and Assert: the code is the same, and the sentence is read, so the end was found
    # where it is.
    assert _markdown(f"{code}\n\n{after}") == f"{code}\n\nAfter **x** y end"


# Arrange: words in places where the markup has no room for them: behind the last cell of a
# row, in a row without cells or table, in a picture that is described by its attributes, or
# behind the name of a type.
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
    """Words in an unusual place are shown, and only once.

    Each of these was once dropped, or was there twice. Words that are in no cell can't be
    in the table, so they go below it.
    """
    # Act and Assert: the whole result, which shows both.
    assert _markdown(markup) == expected


def test_a_code_block_owns_everything_up_to_its_end() -> None:
    """A code block reaches up to its own end, whatever it has in it.

    The search for the two kinds of code once took two passes, and each could start in the
    middle of the other's code.
    """
    # Arrange: fences inside, one of them opened and never closed. A search that counts
    # fences would take the closing tag for code.
    markup = (
        "<CodeBlock>\nrun: |\n    ```\n    a\n    ```\n```py\n</CodeBlock>\n\n<text>After.</text>"
    )
    # Act and Assert: everything is in one block, whose own fence is longer than those in
    # it. "After." is outside.
    assert _markdown(markup) == ("````\nrun: |\n    ```\n    a\n    ```\n```py\n````\n\nAfter.")


def test_code_in_a_table_goes_below_it() -> None:
    """A cell is a single line, and code is not.

    Code that was squeezed into the cell once lost its end, so the rest of the note was
    shown as code. Here the cell says where it is.
    """
    # Arrange: a cell with code, and a row with only one cell, which must be filled up.
    markup = (
        "<table><table-row><table-cell>A</table-cell><table-cell>\n```py\nx = 1\n```\n"
        "</table-cell></table-row><table-row>All words</table-row></table>"
    )
    # Act and Assert: the table is complete, and the code follows below it.
    assert _markdown(markup) == (
        "|  |  |\n| --- | --- |\n| A | *(code below)* |\n| All words |  |\n\n```py\nx = 1\n```"
    )


def test_code_inside_a_component_is_unindented_and_kept() -> None:
    """Code in a component is indented by the markup, but its own indentation counts.

    If all spaces were taken away, Python code would no longer run. If none were, four of
    them could turn it into code of another kind.
    """
    # Arrange: Python, where the indentation is a part of the code, and with a tag in it.
    markup = "<box>\n  ```python\n  if x:\n      <text>\n  ```\n</box>"
    # Act and Assert: moved to the left by two spaces, the inner line is still four further
    # in.
    assert _markdown(markup) == "```python\nif x:\n    <text>\n```"


def test_a_code_block_component_becomes_a_fence_longer_than_the_one_inside() -> None:
    """A fence ends at the first line with at least as many backticks.

    With three around code that has three in it, the block would end in the middle.
    """
    # Arrange: an example of Markdown with a code block in it.
    markup = '<CodeBlock language="markdown">\n```\nx\n```\n</CodeBlock>'
    # Act and Assert: four backticks around it, and the language is kept.
    assert _markdown(markup).strip() == "````markdown\n```\nx\n```\n````"


def test_a_chart_becomes_a_table() -> None:
    """The note can't draw a chart, but it can have its numbers.

    Those are often all that a reply says about them, since the chart itself is only in
    ChatGPT.
    """
    # Arrange: the data of a small chart, with a sign that belongs in front of its values.
    markup = (
        '<Chart content={{"chartType":"bar","meta":{"title":"Sales"},"xKey":"year",'
        '"series":[{"dataKey":"n","label":"Sold","valuePrefix":"$"}],'
        '"data":[{"year":"2025","n":3}]}}/>'
    )
    # Act
    text = _markdown(markup)
    # Assert: the title, and a row with its name and its value. "$3" shows that the sign was
    # used, and not only the number copied.
    assert "**Sales**" in text
    assert "| 2025 | $3 |" in text


def test_a_part_that_computes_what_it_shows_is_kept_as_its_source() -> None:
    """A part that computes what it shows can't be translated, so it is kept as it is.

    Running it is not possible here, and leaving it out would hide that something is
    missing.
    """
    # Arrange: a loop in a box, with a paragraph before and after it.
    markup = (
        "Before.\n\n<box>\n  {#each [1, 2] as n}\n    <text>{n}</text>\n  {/each}\n</box>\n\nAfter."
    )
    # Act
    text = _markdown(markup)
    # Assert: the whole box is folded with its tags, not only the loop, and the sentences
    # around it are outside.
    assert text.startswith("Before.\n\n<details>\n<summary>Interactive part (source)</summary>")
    assert "```jsx\n<box>\n  {#each [1, 2] as n}" in text
    assert text.endswith("</details>\n\nAfter.")


def test_a_drawing_in_a_box_stays_between_its_neighbors() -> None:
    """A drawing keeps its place between the words around it.

    It is taken out of the markup as a block of its own, so its place could get lost.
    """
    # Arrange and Act: words right before and after the drawing, all in one box.
    svg = '<svg viewBox="0 0 9 9"><circle cx="4" cy="4" r="3"/></svg>'
    before, drawing, after = split_layout(
        f"<box>\n  <text>One</text>\n  {svg}\n  <text>Two</text>\n</box>"
    )
    # Assert: three pieces, in the order of the reply.
    assert isinstance(before, str)
    assert isinstance(after, str)
    assert isinstance(drawing, DrawingBlock)
    assert (before.strip(), after.strip()) == ("One", "Two")


def test_a_writing_block_is_a_document() -> None:
    """A draft, such as an email, is a document of its own in the note."""
    # Arrange: a short email with a sentence before it.
    markup = 'Here:\n\n<WritingBlock id="1" variant="email" subject="Hi">\nDear A,\n</WritingBlock>'
    # Act
    blocks = _blocks(markup)
    # Assert: it has the text of the email, and no tag is left in the rest.
    document = next(b for b in blocks if isinstance(b, DocumentBlock))
    assert document.content.strip() == "Dear A,"
    assert "<WritingBlock" not in "".join(b.text for b in blocks if isinstance(b, TextBlock))


def test_a_draft_is_markdown_and_ends_where_its_tag_does() -> None:
    """A draft ends at its closing tag, and its text is translated like any other.

    It was once rewritten in an older form that ends at a line ":::". A draft with such a
    line in it was cut off there.
    """
    # Arrange: that line, a code block without an end, and a tag, all inside the draft. The
    # subject has quotes in quotes.
    markup = (
        '<text>Pre\n<WritingBlock variant=\'email\' subject={"Say \\"hi\\""}>\n'
        '<text>Hi <Entity value="Bob"/></text>\n:::\n```\nx\n</WritingBlock>\nPost</text>'
    )
    # Act
    before, draft, after = _blocks(markup)
    # Assert: the words around the draft are outside of it.
    assert (before.text.strip(), after.text.strip()) == ("Pre", "Post")
    # Assert: nothing of the draft is missing, the tag in it became text, and its code block
    # is closed, so that it can't swallow what follows in the note.
    assert isinstance(draft, DocumentBlock)
    assert (draft.kind, draft.title) == ("Email", 'Say "hi"')
    assert draft.content == "Hi Bob\n\n:::\n```\nx\n```"


def test_a_writing_block_in_code_is_left_alone() -> None:
    """A draft that is shown as code is an example, and not a draft.

    It would otherwise be torn out of the block and become a document that nobody wrote.
    """
    # Arrange: the tag in an ordinary code block.
    text = "```\n<WritingBlock>\nx\n</WritingBlock>\n```"
    # Act and Assert: nothing has changed.
    assert split_layout(text) == [text]


def _groups(ref_id: dict | None) -> dict:
    """Make the part of an export that lists the pages found for a reply.

    Args:
        ref_id: The number by which a tag can name the page. Newer exports leave it out.

    Returns:
        The metadata of the reply, with one page.
    """
    entry = {"url": "https://example.com/a", "title": "Page A"}
    if ref_id:
        entry["ref_id"] = ref_id
    return {"search_result_groups": [{"domain": "example.com", "entries": [entry]}]}


def test_a_cite_tag_that_can_be_matched_is_a_footnote() -> None:
    """If the export still says which page a tag means, the text has that page as a source."""
    # Arrange: the number of the tag, in the three parts in which the export has it.
    ref_id = {"turn_index": 0, "ref_type": "search", "ref_index": 1}
    # Act: read a reply with that tag.
    (block,) = _blocks('So it is.<Cite ref="turn0search1"/>', _groups(ref_id))
    # Assert: the page is with the text, where the footnotes are made from it.
    assert isinstance(block, TextBlock)
    assert [s.url for s in block.sources] == ["https://example.com/a"]


def test_pages_are_listed_when_cite_tags_cannot_be_matched() -> None:
    """If it doesn't say so, the reply gets a list of its pages instead.

    Guessing the page would put a wrong source behind a sentence. Leaving the pages out
    would lose them.
    """
    # Arrange and Act: the same tag and the same page, but without the number.
    text, pages = _blocks('So it is.<Cite refs={["turn0search1"]}/>', _groups(None))
    # Assert: no trace of the tag is in the sentence, and the page is in a block of its own.
    assert text.text == "So it is."
    assert isinstance(pages, PagesBlock)
    assert [p.title for p in pages.pages] == ["Page A"]


def test_a_note_in_the_reasoning_panel_is_markdown_too() -> None:
    """Notes in the reasoning panel use the same markup, and were read by other code."""
    # Arrange and Act: a box, marked by the export as a note from before the answer.
    (block,) = _blocks(
        "<box>\n  <text>Looking.</text>\n</box>", {"is_thinking_preamble_message": True}
    )
    # Assert: reasoning, and not an answer, without the tags.
    assert block == ReasoningBlock("Looking.")


# Arrange: most repeat something without its end, or many spaces. For each piece, a careless
# search reads everything after it once more. The last ones do that in the search for code,
# in the check for markup, or at the start of a line.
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
    """No reply may hold up the run, however strange it is.

    100,000 spaces once took 28 seconds, and 240,000 characters of open tags took 76. A
    reply that was cut off can look like that.
    """
    # Act: read it. What comes out doesn't matter here.
    start = time.perf_counter()
    split_layout(markup)
    # Assert: far below what it takes if the time grows with the square of the length.
    assert time.perf_counter() - start < 2


# Pieces of replies that are hard to read: tags with and without an end, loops, signs that
# begin code or a value, and what is between them.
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
    """Whatever the markup looks like, reading it causes no error.

    An error costs the whole message. The tests above have the cases that somebody thought
    of, and this one puts pieces together at random.
    """
    # Act and Assert: no exception. What comes out can't be known for random markup.
    split_layout(markup)


# ------------------------------------------------------------------- literal text


# Arrange: what earlier steps look for in the text: a draft in its older form, blank lines
# to shorten, a source, and components.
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
    """Code has to be set aside before the drafts, the blank lines and the tags are dealt with.

    It was once set aside only when the tags were read. By then, a Python text with two
    blank lines had lost one, which changes what the program does.
    """
    # Arrange: a page that fits the source, so that it would really be replaced.
    metadata = _groups({"turn_index": 0, "ref_type": "search", "ref_index": 1})
    # Act and Assert: in the finished note, the code is the same to the letter.
    assert _note(f"<CodeBlock>\n{code}\n</CodeBlock>", metadata) == f"```\n{code}\n```"


def test_indented_code_is_not_read_as_components() -> None:
    """Four spaces make code too, without any fence.

    This kind was forgotten at first, as nothing marks its start or its end but the spaces.
    """
    # Arrange: a tag that would become the word "Alice", as an example of such a tag.
    code = '    <Entity value="Alice"/>'
    # Act and Assert: it is still there, while the tag in the sentence below was read.
    assert _note(f'Write:\n\n{code}\n\nDone <Entity value="B"/>.') == f"Write:\n\n{code}\n\nDone B."


# Arrange: the same example in the reply itself and in its Markdown version, which puts the
# tags around the "<" alone.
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
    """``<escape>`` is ChatGPT's way of saying that a text is not to be read as tags.

    Its own tags were once removed first. What was between them was then read like the rest,
    and only the word "Alice" was left of the example.
    """
    # Act and Assert: the example is visible in the note. The "<" is written so that
    # Markdown shows it, too.
    assert _note(markup, metadata) == 'Type &lt;Entity value="Alice"/> now.'


def test_a_code_block_between_escape_tags_stays_one() -> None:
    """Real replies also put these tags around a whole code block.

    It must stay a code block. If its text were made harmless like the rest, the note would
    show a lot of "&lt;".
    """
    # Arrange: code with a heading and a tag in it, which are only text there.
    code = "```markdown\n# Head\n    <box>\n```"
    # Act and Assert: the block is the same, without the tags around it.
    assert _note(f"See:\n\n<escape>{code}</escape>\n\nEnd.") == f"See:\n\n{code}\n\nEnd."


def test_a_reply_cannot_forge_the_marks_of_what_is_set_aside() -> None:
    """Convoviz marks its places in the text with characters that have no meaning.

    A reply that has these characters itself must not be able to point at such a place.
    """
    # Arrange: what looks like two such marks, and real code and markup, which must come out
    # as always.
    text = "a\ue2f00\ue2f1b \ue2f00\ue2f2 <text>c</text> `d`"
    # Act and Assert: the whole text. Of the forged marks only the numbers are left, and
    # nothing was put in their place.
    assert _note(text) == "a0b 0 c `d`"


# Arrange: the number of a piece that does exist, and one that doesn't.
@pytest.mark.parametrize("number", [0, 999])
def test_a_mark_that_appears_only_when_a_value_is_read_is_text(number: int) -> None:
    r"""A value can contain a mark that isn't visible until the value is decoded.

    It is written as a code such as \ue2f3, so removing the characters at the start misses
    it. Such a mark once led to a picture that didn't exist, and the error cost the whole
    reply. Each real mark now has a random key, which no export can know.
    """
    # Arrange: both kinds of marks in their coded form, and a real picture after them, whose
    # own mark must still work.
    forged = rf"\ue2f3{number}\ue2f4fake\ue2f5 \ue2f0{number}\ue2f1"
    markup = f'Before <Entity value={{"{forged}"}}/> after.\n\n<AsyncImage query="a dog"/>'
    # Act and Assert: the forged marks are nothing but the letters and digits in them, and
    # the real picture is at its place.
    shown = f"Before {number}fake {number} after.\n\n*(A picture from the web was here: a dog.)*"
    assert _note(markup) == shown


def test_code_in_a_caption_or_a_picture_is_put_back() -> None:
    """Code that was set aside must be put back in every place where text can end up.

    A caption and the words for a picture don't go through the text of the reply, so they
    were easy to forget. The note would show a strange mark instead of the code.
    """
    # Arrange and Act: a caption with code in it.
    drawing = '<svg viewBox="0 0 9 9"><rect width="3" height="3"/></svg>'
    blocks = _blocks(f"Look.\n\n{drawing}\n<caption>The `x` axis</caption>\n\nBye.")
    # Assert: the code is back. The backslashes that Markdown needs are not the point here.
    (caption,) = [block.caption for block in blocks if isinstance(block, DrawingBlock)]
    assert caption.replace("\\", "") == "The `x` axis"
    # Act and Assert: the same for the words that stand for a picture.
    shown = _note('Look.\n\n<AsyncImage query="a `b` dog"/>').replace("\\", "")
    assert shown.endswith("*(A picture from the web was here: a `b` dog.)*")


def test_a_double_line_in_the_math_of_a_table_stays_double() -> None:
    """In a formula, a line with a backslash means the double line of a norm.

    In a table every line gets a backslash, and the table takes one away. The double line
    became a single one, which is another formula.
    """
    # Arrange: a double and a single line in the formula, and a line in ordinary text beside
    # it.
    row = r"<table-cell>\(\|x\| + |y|\)</table-cell><table-cell>a | b</table-cell>"
    note = _note(f"<table><table-row>{row}</table-row></table>")
    # Act and Assert: the double line is now a word that has no line in it, and the others
    # have one backslash each.
    assert r"$\Vert x\Vert  + \|y\|$ | a \| b |" in note


def test_a_mark_in_the_details_of_an_export_is_text() -> None:
    """Text also comes from the details of an export, and not only from the reply."""
    # Arrange: a replacement text that has marks in it.
    ref = {"type": "alt_text", "matched_text": "HERE", "alt": "\ue2f30\ue2f4x\ue2f5\ue2f00\ue2f1"}
    # Act and Assert: only the letters and digits between the characters are left of it.
    assert _note("Before HERE after.", {"content_references": [ref]}) == "Before 0x0 after."


# -------------------------------------------------------------------- lost words


def test_a_cell_across_two_columns_does_not_move_the_next() -> None:
    """Markdown has no cells that reach across columns, so the places must be left empty.

    Without that, the next cell moved to the left. The quantity 8 stood under "Cost", and
    the table looked fine.
    """
    # Arrange: a cell across two of three columns, and a number behind it.
    markup = (
        "<table><table-row><table-cell>Product</table-cell><table-cell>Cost</table-cell>"
        "<table-cell>Quantity</table-cell></table-row><table-row>"
        "<table-cell colSpan={2}>Total items</table-cell><table-cell>8</table-cell>"
        "</table-row></table>"
    )
    # Act and Assert: the 8 is in the third column.
    assert _note(markup).splitlines()[-2:] == [
        "| Product | Cost | Quantity |",
        "| Total items |  | 8 |",
    ]


def test_a_cell_across_two_rows_keeps_its_column() -> None:
    """A cell can also reach down into the next row, which then has one cell less."""
    # Arrange: a cell for two rows. The second row has only the value.
    markup = (
        "<table><table-row><table-cell rowSpan={2}>Rice</table-cell><table-cell>1</table-cell>"
        "</table-row><table-row><table-cell>2</table-cell></table-row></table>"
    )
    # Act and Assert: the 2 stays under the 1, and the first place of its row is empty.
    assert _note(markup).splitlines()[-2:] == ["| Rice | 1 |", "|  | 2 |"]


def test_a_pie_chart_keeps_its_names() -> None:
    """A pie chart names its parts by other keys than the other charts.

    Those weren't known, so the note only said that there was a chart, although the export
    had all its numbers.
    """
    # Arrange: the keys of a pie chart, and two parts.
    markup = (
        '<Chart content={{"chartType":"pie","nameKey":"name","valueKey":"value",'
        '"series":[{"dataKey":"value"}],'
        '"data":[{"name":"Rent","value":1000},{"name":"Food","value":250}]}}/>'
    )
    # Act: read it up to the finished note.
    note = _note(markup)
    # Assert: each number is beside its own name.
    assert "| Rent | 1000 |" in note
    assert "| Food | 250 |" in note


def test_math_after_a_price_is_still_math() -> None:
    """A formula that starts with a digit looks like an amount of money.

    A later step puts a backslash before the dollar sign of a price. It once did that to the
    formula as well, which then was no formula any more.
    """
    # Arrange and Act: a price and such a formula in one sentence, up to the finished note.
    note = _note('It costs $5 and <math value="2+2=4"/> ok')
    # Assert: the price has the backslash and the formula doesn't.
    assert note == "It costs \\$5 and $2+2=4$ ok"


# Arrange: no space around the equals sign, one, and a line break.
@pytest.mark.parametrize("space", ["", " ", "\n  "])
def test_a_greater_than_sign_in_single_quotes(space: str) -> None:
    """A ">" in quotes belongs to the value, also if there are spaces before the quote.

    The tag once ended behind the "A" then, and the rest of it stood in the note.
    """
    # Act and Assert: the whole value, and the text goes on behind the tag.
    assert _markdown(f"<Entity value{space}={space}'A > B'/> z") == "A > B z"


def test_a_note_in_the_reasoning_panel_keeps_its_drawing_and_pages() -> None:
    """A progress note keeps its order, and everything that belongs to it.

    All its words were once put first, so a sentence about the drawing above it made no
    sense, and the pages were thrown away.
    """
    # Arrange: a drawing between two sentences, and a source that can't be matched, so that
    # there is a list of pages.
    metadata = {**_groups(None), "is_thinking_preamble_message": True}
    drawing = '<svg viewBox="0 0 9 9"><g/></svg>'
    # Act
    blocks = _blocks(f'First.\n\n{drawing}\n\nThen.<Cite ref="turn9search9"/>', metadata)
    # Assert: the reasoning is closed before the drawing and starts again after it, since a
    # folded part can't hold either of the two.
    assert [type(block) for block in blocks] == [
        ReasoningBlock,
        DrawingBlock,
        ReasoningBlock,
        PagesBlock,
    ]


def test_many_code_spans_are_read_quickly() -> None:
    """The end of the paragraph must not be searched for again at each piece of code.

    With 80,000 pieces that took several seconds, and four times as long for twice as many.
    """
    # Act: read one long paragraph with 100,000 pieces of code.
    start = time.perf_counter()
    split_layout("<text>a</text> " + "`x` " * 100_000)
    # Assert: that is quick. The tag at its start makes sure that it is read as markup at
    # all.
    assert time.perf_counter() - start < 2


# Arrange: the ways to write a formula: in single and double dollar signs, with spaces, and
# with a backslash and a bracket. Then a formula with a backslash of its own before the
# line, and one that is code and therefore none.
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
    r"""The double line must survive in all kinds of formulas, not only in one.

    The first correction covered only those between ``\(`` and ``\)``.
    """
    # Arrange: a second cell, which moves if a line of the formula ends the first one.
    row = f"<table-cell>{cell}</table-cell><table-cell>b</table-cell>"
    # Act and Assert: both cells, with exactly the backslashes that are needed.
    assert f"| {shown} | b |" in _note(f"<table><table-row>{row}</table-row></table>")


# Arrange: two prices with a line between them, with and without letters in front, and a
# pair of dollar signs with a digit right behind the first, which looks like a price.
@pytest.mark.parametrize("cell", [r"$5 \| $6", r"US$5 \| C$", r"$2\|x\|$"])
def test_money_in_a_table_is_no_math(cell: str) -> None:
    """Two prices in a cell are not a formula between two dollar signs.

    Treated as one, the line between them became the word "Vert" in the note. What starts
    with a digit right behind the dollar sign is no formula either.
    """
    # Arrange: the prices in a cell, with a neighbor.
    row = f"<table-cell>{cell}</table-cell><table-cell>b</table-cell>"
    # Act and Assert: nothing was put in place of the line.
    assert "Vert" not in _note(f"<table><table-row>{row}</table-row></table>")


def test_a_cell_says_what_is_below_the_table() -> None:
    """Code, a drawing and a draft all go below the table, and the cell names the right one.

    A draft was announced as a drawing, so a reader would look for a picture.
    """
    # Arrange: a cell for each of the three.
    parts = [
        "\n```\nx = 1\n```\n",
        '<svg viewBox="0 0 9 9"><circle r="4"/></svg>',
        '<WritingBlock variant="email" subject="Kites">See you there.</WritingBlock>',
    ]
    cells = "".join(f"<table-cell>{part}</table-cell>" for part in parts)
    # Act
    table, drawing, _, draft, _ = split_layout(f"<table><table-row>{cells}</table-row></table>")
    # Assert: the words fit, and what they announce is really there, in the same order.
    assert isinstance(table, str)
    assert "| *(code below)* | *(drawing below)* | *(draft below)* |" in table
    assert "x = 1" in table
    assert isinstance(drawing, DrawingBlock)
    assert isinstance(draft, Directive)
    assert draft.body == "See you there."


# Arrange: values in braces that end with the text: words, a number, and a string whose quote
# is open as well. An attribute before them shows that reading still works up to there.
@pytest.mark.parametrize("value", ["Pier", "12", '"Pier'])
def test_a_value_without_its_closing_brace_keeps_its_last_letter(value: str) -> None:
    """A reply that was cut off in a tag still shows all that it has.

    The last character was taken for the closing brace, whatever it was.
    """
    # Act and Assert: the whole value.
    assert attributes_of(f' a="b" value={{{value}') == {"a": "b", "value": value}


_PICTURE = '<AsyncImage query="a kite"/>'
_NAMED = "*(A picture from the web was here: a kite.)*"


# Arrange: an item that goes on at the left edge: in one line, in two, in an inner item, and
# with a number. The picture below it is indented as far as the words of the item.
@pytest.mark.parametrize(
    "item",
    [
        "- Kites fly\nhigh.\n\n  ",
        "- Kites fly\nvery\nhigh.\n\n  ",
        "- Kites\n  - fly\nhigh.\n\n    ",
        "1. Kites fly\nhigh.\n\n   ",
    ],
)
def test_a_picture_stays_in_an_item_that_goes_on_at_the_left_edge(item: str) -> None:
    """In Markdown, a paragraph of an item can go on in a line that isn't indented.

    Such a line was taken for the end of the list. So the picture below it lost its
    indentation, and stood below the list instead of in its item.
    """
    # Act and Assert: the spaces before the picture are still there.
    assert _markdown(f"{item}{_PICTURE}\n- Next") == f"{item}{_NAMED}\n- Next"


# Arrange: text at the left edge that does end the list: after an empty line, as a heading, or
# behind a heading or code.
@pytest.mark.parametrize(
    "above",
    ["- Kites\n\nNew words", "- Kites\n# Heading", "- Kites\n# Heading\nwords", "- # Kites\nwords"],
)
def test_a_picture_below_a_list_that_ended_is_not_in_it(above: str) -> None:
    """Only a line that goes on with the words of an item belongs to it.

    Any other text at the left edge ends the list, and a picture that kept its spaces after
    that could be taken for something else.
    """
    # Act and Assert: the picture is a paragraph of its own, without spaces.
    assert _markdown(f"{above}\n\n  {_PICTURE}") == f"{above}\n\n{_NAMED}"


def test_indented_text_in_an_item_that_goes_on_at_the_left_edge_is_no_code() -> None:
    """What is indented below an item is a part of it, and is read like any other text.

    The line at the left edge was taken for the end of the list, and then the same spaces
    mean code. So the tags in there were shown instead of being read.
    """
    # Arrange: four spaces, which belong to the item in both halves. In the second one, a
    # heading has ended the list, and they do mean code.
    inside = '    <Entity value="Pier"/> is old.'
    # Act and Assert
    assert _markdown(f"- Kites fly\nhigh.\n\n{inside}") == (
        "- Kites fly\nhigh.\n\n    Pier is old."
    )
    ended = f"- Kites\n# Boats\n\n{inside}\n\n<text>End</text>"
    assert inside in _markdown(ended)


# Arrange: a quote, one that goes on in a line without ">", and a list in a quote.
@pytest.mark.parametrize("above", ["> Kites", "> Kites\nfly high.", "> - Kites\nfly high."])
def test_a_picture_below_a_quote_is_not_in_a_list(above: str) -> None:
    """A quote is no list item, and what stands below it without ">" is not in it.

    Its sign was taken for the mark of an item, so the picture kept spaces that mean nothing
    there.
    """
    # Act and Assert: the picture is a paragraph of its own, without spaces.
    assert _markdown(f"{above}\n\n  {_PICTURE}") == f"{above}\n\n{_NAMED}"


def test_a_picture_below_a_quote_in_an_item_stays_in_the_item() -> None:
    """In an item that starts with a quote, only the marks before the quote are the item's."""
    # Arrange: the picture is indented as far as the quote, which is where the item starts.
    item = "- > Kites\n\n  "
    # Act and Assert: the spaces are still there.
    assert _markdown(f"{item}{_PICTURE}") == f"{item}{_NAMED}"
